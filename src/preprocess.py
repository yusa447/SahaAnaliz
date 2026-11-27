"""Shared pre-match table. Run: python src/preprocess.py (no training).

Team aliases are explicit; other stripped source labels are identity mappings.
Dates alone establish availability: all matches on a date are updated together.
League fallback uses ALL strictly earlier valid games, not just the last five.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("home_overall", "away_overall", "home_venue", "away_venue")
FEATURES = [f"{group}_{metric}" for group in GROUPS for metric in ("gf", "ga", "ppg")]
COLUMNS = ["match_id", "Date", "season", "split", "HomeTeam", "AwayTeam", "FTR", *FEATURES]
REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]


def parse_date(value):
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(str(value).strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def counts(frame):
    return {split: {"matches": len(part), **{c: int((part.FTR == c).sum()) for c in "HDA"}}
            for split, part in frame.groupby("split", sort=False)}


def load_matches(root=ROOT):
    config_path = root / "data/splits/seasons.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    alias_path = root / "data/splits/team_aliases.json"
    aliases = json.loads(alias_path.read_text(encoding="utf-8-sig"))
    filenames = [name for names in config.values() for name in names]
    actual = {p.name for p in (root / "data/raw/superlig").glob("*.csv")}
    if len(set(filenames)) != len(filenames) or set(filenames) != actual:
        raise ValueError(f"Season/file mismatch: missing={set(filenames)-actual}, extra={actual-set(filenames)}")
    rows, rejected, inventory, mapping, date_warnings = [], [], [], {}, []
    for split, names in config.items():
        for name in names:
            path = root / "data/raw/superlig" / name
            season = path.stem.removeprefix("SuperLig_")
            start, end = map(int, season.split("-"))
            if end != start + 1:
                raise ValueError(f"Invalid season: {season}")
            raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            if not set(REQUIRED) <= set(raw):
                raise ValueError(f"Missing columns in {name}")
            inventory.append({"file": name, "season": season, "split": split,
                              "raw_rows": len(raw), "raw_classes": raw.FTR.value_counts().to_dict(),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            for index, source in raw.iterrows():
                row = {key: source[key].strip() for key in REQUIRED}
                row.update(source_file=name, source_row=int(index)+2, season=season, split=split)
                reasons = []
                row["Date"] = parse_date(row["Date"])
                if row["Date"] is None:
                    reasons.append("missing_or_invalid_date")
                elif not f"{start}-07-01" <= row["Date"] <= f"{end}-06-30":
                    # Season membership comes from the source file, not a June cutoff.
                    # In particular, the 2019/20 archive continues into July 2020.
                    date_warnings.append({"source_file": name, "source_row": int(index)+2,
                                          "Date": row["Date"], "note": "Outside typical July-June window; source season retained"})
                for key in ("HomeTeam", "AwayTeam"):
                    label = row[key]
                    if not label:
                        reasons.append(f"missing_{key}")
                    else:
                        mapping[label] = aliases.get(label, label)
                        row[key] = mapping[label]
                if row["HomeTeam"] and row["HomeTeam"] == row["AwayTeam"]:
                    reasons.append("same_team")
                if row["FTR"] not in "HDA" or len(row["FTR"]) != 1:
                    reasons.append("missing_or_invalid_FTR")
                for key in ("FTHG", "FTAG"):
                    try:
                        number = float(row[key])
                        if not np.isfinite(number) or number < 0 or not number.is_integer():
                            raise ValueError
                        row[key] = int(number)
                    except ValueError:
                        reasons.append(f"missing_or_invalid_{key}")
                if not reasons:
                    expected = "H" if row["FTHG"] > row["FTAG"] else "A" if row["FTHG"] < row["FTAG"] else "D"
                    if row["FTR"] != expected:
                        reasons.append("score_result_conflict")
                if reasons:
                    rejected.append({**row, "reasons": reasons})
                else:
                    row["match_id"] = "|".join([season, row["Date"], row["HomeTeam"], row["AwayTeam"]])
                    rows.append(row)
    matches = pd.DataFrame(rows)
    duplicates = matches[matches.duplicated("match_id", keep=False)]
    for match_id, group in duplicates.groupby("match_id"):
        if len(group[["FTHG", "FTAG", "FTR"]].drop_duplicates()) > 1:
            raise ValueError(f"Conflicting duplicate requires review: {match_id}\n{group.to_string()}")
        for row in group.iloc[1:].to_dict("records"):
            rejected.append({**row, "reasons": ["duplicate_match"]})
    matches = matches.drop_duplicates("match_id").sort_values(["Date", "match_id"]).reset_index(drop=True)
    # A team cannot complete two league matches on the same date.
    appearances = pd.concat([matches[["Date", "HomeTeam"]].rename(columns={"HomeTeam": "team"}),
                             matches[["Date", "AwayTeam"]].rename(columns={"AwayTeam": "team"})])
    if appearances.duplicated().any():
        raise ValueError("Multiple matches for a team on the same date require review")
    return matches, {"inventory": inventory, "rejected": rejected,
                     "team_mapping": dict(sorted(mapping.items())), "raw_counts": counts(pd.DataFrame(rows)),
                     "date_warnings": date_warnings, "duplicate_rows": len(duplicates),
                     "conflicting_duplicates": 0}


def perspective(row, home):
    gf, ga = (row["FTHG"], row["FTAG"]) if home else (row["FTAG"], row["FTHG"])
    points = 3 if gf > ga else 1 if gf == ga else 0
    return {"match_id": row["match_id"], "Date": row["Date"], "gf": gf, "ga": ga, "points": points}


def build_features(matches):
    histories = defaultdict(lambda: deque(maxlen=5))
    league = {role: np.zeros(4, dtype=float) for role in ("overall", "home", "away")}
    output, provenance, seed = [], [], []
    for date, day in matches.groupby("Date", sort=True):
        for row in day.to_dict("records"):
            if league["overall"][3] == 0:
                seed.append({**row, "reasons": ["archive_first_day_seed_only"]})
                continue
            features, sources = {}, {}
            for prefix, team, role in (("home_overall", row["HomeTeam"], "overall"),
                                       ("away_overall", row["AwayTeam"], "overall"),
                                       ("home_venue", row["HomeTeam"], "home"),
                                       ("away_venue", row["AwayTeam"], "away")):
                history = list(histories[(team, role)])
                if history:
                    values = np.array([[r["gf"], r["ga"], r["points"]] for r in history]).mean(axis=0)
                else:
                    values = league[role][:3] / league[role][3]
                values[2] /= 3
                features.update(zip((f"{prefix}_{metric}" for metric in ("gf", "ga", "ppg")), values))
                sources[prefix] = {"team": team, "role": role, "history": history,
                                   "fallback": not bool(history), "league_sums": league[role].tolist() if not history else None}
            output.append({**{k: row[k] for k in COLUMNS[:7]}, **features})
            provenance.append({"match_id": row["match_id"], "groups": sources})
        # No current-day result is visible until every feature row is complete.
        for row in day.to_dict("records"):
            for home, role, team in ((True, "home", row["HomeTeam"]), (False, "away", row["AwayTeam"])):
                record = perspective(row, home)
                histories[(team, "overall")].append(record)
                histories[(team, role)].append(record)
                stats = np.array([record["gf"], record["ga"], record["points"], 1])
                league[role] += stats
                league["overall"] += stats
    return pd.DataFrame(output, columns=COLUMNS), provenance, seed


def verify(matches, table, provenance):
    """Independent date filtering and arithmetic, without rolling-history state."""
    assert list(table.columns) == COLUMNS
    assert table.match_id.is_unique and table.Date.is_monotonic_increasing
    assert np.isfinite(table[FEATURES].to_numpy()).all()
    assert table.filter(like="_ppg").ge(0).all().all() and table.filter(like="_ppg").le(1).all().all()
    assert len(table) == len(matches) - int((matches.Date == matches.Date.min()).sum())
    raw = matches.to_dict("records")
    records = {r["match_id"]: r for r in raw}
    for row, audit in zip(table.to_dict("records"), provenance):
        assert row["match_id"] == audit["match_id"]
        prior = [r for r in raw if r["Date"] < row["Date"]]
        for prefix in GROUPS:
            detail = audit["groups"][prefix]
            team, role = detail["team"], detail["role"]
            selected = [r for r in prior if (r["HomeTeam"] == team if role == "home" else
                         r["AwayTeam"] == team if role == "away" else team in (r["HomeTeam"], r["AwayTeam"]))][-5:]
            assert [r["match_id"] for r in selected] == [r["match_id"] for r in detail["history"]]
            values = []
            for r in selected or prior:
                sides = [team == r["HomeTeam"]] if selected else ([True, False] if role == "overall" else [role == "home"])
                for home in sides:
                    gf, ga = (r["FTHG"], r["FTAG"]) if home else (r["FTAG"], r["FTHG"])
                    values.append((gf, ga, (3 if gf > ga else 1 if gf == ga else 0) / 3))
            expected = np.mean(values, axis=0)
            np.testing.assert_allclose([row[f"{prefix}_{m}"] for m in ("gf", "ga", "ppg")], expected, atol=1e-12)
            assert all(records[r["match_id"]]["Date"] < row["Date"] for r in detail["history"])
    return {"checked_rows": len(table), "checked_feature_values": len(table)*12,
            "method": "Independent strictly-earlier-date selection and arithmetic for every row and group",
            "passed": True}


def write_report(table, matches, audit, provenance, destination):
    by_id = {r["match_id"]: r for r in provenance}
    normal = table[(table.Date == "2008-09-14") & (table.HomeTeam == "Trabzonspor") & (table.AwayTeam == "Besiktas")].iloc[0]
    opening = table[table.season == "2017-2018"].iloc[0]
    cold_id = next(r["match_id"] for r in provenance if any(r["groups"][g]["fallback"] for g in ("home_overall", "away_overall"))
                   and not r["match_id"].startswith("2008-2009"))
    cold = table[table.match_id == cold_id].iloc[0]
    lines = ["# Ortak tablo doğrulama raporu", "", "Üretim: `python src/preprocess.py`. Model eğitimi veya test skoru hesaplanmadı.", "",
             "18 CSV ve seasons.json bire bir eşleşti. Sayılar aşağıda gerçekten çalıştırılan işlemden alınmıştır.", "",
             "| Bölüm | Ham geçerli maç | Çıktı | H | D | A |", "|---|---:|---:|---:|---:|---:|"]
    for split, c in audit["processed_counts"].items():
        lines.append(f"| {split} | {audit['raw_counts'][split]['matches']} | {c['matches']} | {c['H']} | {c['D']} | {c['A']} |")
    lines += ["", "## Sezon dosyaları", "", "| Dosya | Bölüm | Ham satır | Temiz geçerli | Özellik satırı |", "|---|---|---:|---:|---:|"]
    for item in audit["inventory"]:
        season = item["season"]
        lines.append(f"| {item['file']} | {item['split']} | {item['raw_rows']} | {int((matches.season == season).sum())} | {int((table.season == season).sum())} |")
    lines += ["", "## Elenen kayıtlar", "", f"Geçersiz/yinelenen kayıt: {len(audit['rejected'])}. Başlangıç geçmişi için ayrılan: {len(audit['seed_only'])}.", ""]
    for row in audit["rejected"] + audit["seed_only"]:
        lines.append(f"- {row['source_file']}:{row['source_row']} — {row.get('match_id', '')} — {', '.join(row['reasons'])}")
    lines += ["", "## Denetim", "", f"{audit['verification']['checked_rows']} satırın 12 özelliği bağımsız tarih filtresiyle yeniden hesaplandı ve karşılaştırıldı.",
              f"Yinelenen maç satırı: {audit['duplicate_rows']}; çelişkili maç: {audit['conflicting_duplicates']}.",
              f"Olağan Temmuz–Haziran aralığı dışında {len(audit['date_warnings'])} kayıt var: 2019/20 dosyasındaki Temmuz 2020 maçları. Bunlar kaynak sezonunda korundu; bölüm dosya listesinden atandı.",
              "Maç kimlikleri tekil; sıralama tarih ve maç kimliğine göre; sayısal değerler sonlu; normalize puanlar [0,1] aralığında.",
              "Aynı gün sonuçları dışarıda tutuldu. Sezon ve bölüm sınırlarında geçmiş taşındı. Geçmiş lig ortalaması tüm önceki geçerli maçları kapsar.",
              "Bölüm maç kimlikleri `*_match_ids.json`, tüm satırların geçmişleri `feature_provenance.jsonl`, kaynak SHA256 değerleri ve takım eşlemeleri `audit.json` içinde.",
              "Osmanlispor ve Ankaraspor aynı kulüp kimliğine bağlandı ([kulüp tarihçesi](https://ankaraspor2020.com/tr/kulup/tarihce)); Gaziantep ve Gaziantepspor ayrı tutuldu. Diğer eşlemeler `data/splits/team_aliases.json` içinde, değişmeyen etiketler kimlik eşlemesi kullanır.",
              "En az 30 örnek/sınıf kontrolü: " + str(audit["minimum_30_per_class"]), ""]
    for title, row in (("14 Eylül 2008 Trabzonspor–Beşiktaş", normal), ("Sezon açılışı ve sezonlar arası geçmiş", opening), ("Arşivde takım geçmişi bulunmayan örnek", cold)):
        lines += [f"## {title}", "", f"`{row.match_id}` ({row.split}), etiket: {row.FTR}.", ""]
        for group in GROUPS:
            d = by_id[row.match_id]["groups"][group]
            lines += [f"### {group} — {d['team']}", ""]
            if d["fallback"]:
                gf, ga, pts, n = d["league_sums"]
                lines += [f"Takım geçmişi 0. Önceki lig {d['role']} toplamı: GF={gf:g}, GA={ga:g}, puan={pts:g}, takım-maç={n:g}.",
                          f"Hesap: ({gf:g}/{n:g}, {ga:g}/{n:g}, {pts:g}/({n:g}×3)).", "",
                          "Bu ortalamaya giren tüm maç kimlikleri `examples.json` dosyasındaki `fallback_match_ids` listesinde.", ""]
            else:
                lines += ["| Geçmiş maç kimliği | GF | GA | Puan |", "|---|---:|---:|---:|"]
                for r in d["history"]:
                    escaped_id = r['match_id'].replace('|', '\\|')
                    lines.append(f"| {escaped_id} | {r['gf']} | {r['ga']} | {r['points']} |")
                n = len(d["history"])
                sums = [sum(r[k] for r in d["history"]) for k in ("gf", "ga", "points")]
                lines += ["", f"Hesap: ({sums[0]}/{n}, {sums[1]}/{n}, {sums[2]}/({n}×3)).", ""]
            lines += ["Sonuç (gf, ga, normalize ppg): " + ", ".join(f"{row[f'{group}_{m}']:.10g}" for m in ("gf", "ga", "ppg")) + ".", ""]
    examples = []
    for row in (normal, opening, cold):
        example = {"match": row.to_dict(), **by_id[row.match_id]}
        for d in example["groups"].values():
            if d["fallback"]:
                d["fallback_match_ids"] = matches.loc[matches.Date < row.Date, "match_id"].tolist()
        examples.append(example)
    (destination / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    (destination / "verification.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    matches, audit = load_matches(args.root)
    audit["runtime"] = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__}
    table, provenance, seed = build_features(matches)
    audit.update(processed_counts=counts(table), seed_only=seed,
                 verification=verify(matches, table, provenance))
    audit["minimum_30_per_class"] = {s: all(c[k] >= 30 for k in "HDA") for s, c in audit["processed_counts"].items()}
    destination = args.root / "data/processed"
    destination.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination / "matches.csv", index=False, float_format="%.15g")
    for split, group in table.groupby("split", sort=False):
        (destination / f"{split}_match_ids.json").write_text(json.dumps(group.match_id.tolist(), ensure_ascii=False, indent=2), encoding="utf-8")
    # Save before examples adds fallback ID lists to selected provenance records.
    (destination / "feature_provenance.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in provenance)+"\n", encoding="utf-8")
    (destination / "team_mapping.json").write_text(json.dumps(audit["team_mapping"], ensure_ascii=False, indent=2), encoding="utf-8")
    audit["output_sha256"] = hashlib.sha256((destination / "matches.csv").read_bytes()).hexdigest()
    audit["config_sha256"] = hashlib.sha256((args.root / "data/splits/seasons.json").read_bytes()).hexdigest()
    (destination / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(table, matches, audit, provenance, destination)
    # Confirm CSV serialization preserves the verified numeric values.
    saved = pd.read_csv(destination / "matches.csv")
    assert saved.match_id.tolist() == table.match_id.tolist()
    np.testing.assert_allclose(saved[FEATURES], table[FEATURES], atol=1e-12)
    print(json.dumps({"rows": len(table), "split_counts": audit["processed_counts"],
                      "invalid_or_duplicate": len(audit["rejected"]), "seed_only": len(seed),
                      "verification": audit["verification"], "output": str(destination / "matches.csv")}, indent=2))


if __name__ == "__main__":
    main()
