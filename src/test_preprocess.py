"""Temporal regression checks: python -m unittest discover -s src -v."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import FEATURES, build_features, load_matches, verify


def match(date, home, away, hg, ag, season="2017-2018", split="train"):
    return dict(Date=date, HomeTeam=home, AwayTeam=away, FTHG=hg, FTAG=ag,
                FTR="H" if hg > ag else "A" if hg < ag else "D", season=season,
                split=split, match_id="|".join([season, date, home, away]))


class TemporalChecks(unittest.TestCase):
    def test_same_day_seed_fallback_and_current_future_results(self):
        raw = pd.DataFrame([
            match("2017-08-01", "A", "B", 2, 0),
            match("2017-08-01", "C", "D", 0, 0),
            match("2017-08-02", "New", "A", 9, 0),
            match("2017-08-02", "B", "C", 0, 8),
            match("2017-08-03", "A", "D", 1, 0),
        ])
        table, provenance, seed = build_features(raw)
        self.assertEqual(len(seed), 2)
        first = table.iloc[0]
        self.assertEqual(first.home_overall_gf, 0.5)
        self.assertAlmostEqual(first.home_overall_ppg, 5/12)
        self.assertEqual(first.home_venue_gf, 1)
        self.assertEqual(first.away_venue_gf, 0)
        self.assertEqual(table.iloc[1].away_overall_gf, 0)
        self.assertEqual(len(provenance[2]["groups"]["home_overall"]["history"]), 2)
        changed = raw.copy()
        changed.loc[2:, "FTHG"] = 50
        changed.loc[2:, "FTAG"] = 49
        changed_table, _, _ = build_features(changed)
        pd.testing.assert_frame_equal(table.iloc[:2][FEATURES], changed_table.iloc[:2][FEATURES])
        self.assertTrue(verify(raw, table, provenance)["passed"])

    def test_last_five_survive_season_and_split_boundary(self):
        raw = [match(f"2017-05-{day:02d}", "A", f"B{day}", day, 0) for day in range(1, 8)]
        raw.append(match("2017-08-11", "A", "C", 0, 0, "2017-2018", "validation"))
        for r in raw[:-1]:
            r["season"] = "2016-2017"
            r["split"] = "pretrain"
        table, sources, _ = build_features(pd.DataFrame(raw))
        self.assertEqual(table.iloc[-1].home_overall_gf, 5)
        self.assertEqual([r["gf"] for r in sources[-1]["groups"]["home_overall"]["history"]], [3, 4, 5, 6, 7])

    def test_bom_mixed_years_invalid_duplicate_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/splits").mkdir(parents=True)
            (root / "data/raw/superlig").mkdir(parents=True)
            (root / "data/splits/seasons.json").write_text(json.dumps({"train": ["SuperLig_2019-2020.csv"]}))
            (root / "data/splits/team_aliases.json").write_text(json.dumps({"Alias": "A"}))
            path = root / "data/raw/superlig/SuperLig_2019-2020.csv"
            data = [dict(Date="03/07/20", HomeTeam="Alias", AwayTeam="B", FTHG="1", FTAG="0", FTR="H"),
                    dict(Date="04/07/2020", HomeTeam="C", AwayTeam="D", FTHG="0", FTAG="0", FTR="D")]
            pd.DataFrame([*data, data[0], dict(data[0], Date="bad")]).to_csv(path, index=False, encoding="utf-8-sig")
            matches, audit = load_matches(root)
            self.assertEqual(len(matches), 2)
            self.assertEqual(matches.iloc[0].HomeTeam, "A")
            self.assertEqual(matches.Date.tolist(), ["2020-07-03", "2020-07-04"])
            self.assertEqual(len(audit["rejected"]), 2)
            pd.DataFrame([*data, dict(data[0], FTHG="2")]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                load_matches(root)
            pd.DataFrame(data).to_csv(path, index=False)
            (path.parent / "extra.csv").write_text("")
            with self.assertRaisesRegex(ValueError, "Season/file mismatch"):
                load_matches(root)


if __name__ == "__main__":
    unittest.main()
