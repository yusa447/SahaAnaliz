"""Evaluate the three frozen Model A checkpoints on the held-out 2025/26 season."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader

from model_a import ModelA
from train_model_a import CONFIG, FEATURES, LABELS, ROOT, evaluate, load_data, save_json, tensors

CLASSES = list(LABELS)
SEEDS = (0, 1, 2)


def frozen_model(checkpoint_path, run, metadata, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    for key in ("data_sha256", "feature_order", "label_mapping", "team_to_id",
                "train_match_ids", "validation_match_ids", "config"):
        if checkpoint.get(key) != metadata[key]:
            raise ValueError(f"Checkpoint metadata mismatch: {checkpoint_path.name}: {key}")
    if checkpoint["seed"] != run["seed"] or checkpoint["epoch"] != run["best_epoch"]:
        raise ValueError("Checkpoint differs from the validation-selected run")
    for metric in ("macro_f1", "accuracy", "loss"):
        if not np.isclose(checkpoint["validation"][metric], run[f"validation_{metric}"],
                          rtol=0, atol=1e-10):
            raise ValueError(f"Checkpoint validation summary mismatch: {metric}")
    model = ModelA(len(metadata["team_to_id"]) - 1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if torch.count_nonzero(model.unk).item():
        raise ValueError("UNK vector must remain zero")
    return model


def aggregate(runs, key):
    values = [r[key] for r in runs]
    return float(np.mean(values)), float(np.std(values, ddof=1))


def plot_matrices(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    largest = max(np.max(r["confusion_matrix"]) for r in runs)
    for ax, run in zip(axes, runs):
        matrix = np.asarray(run["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=largest)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > largest / 2 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES,
               yticklabels=CLASSES, xlabel="Tahmin", ylabel="Gerçek",
               title=f"Seed {run['seed']}")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_report(validation, test_runs, metadata, examples, device, environment):
    lines = [
        "# Model A sonuçları", "",
        "## Deney düzeni", "",
        "Model A, 12 maç öncesi form özelliği ve iki 4 boyutlu takım embedding’i "
        "ile 20 → 32 → 16 → 3 MLP mimarisini kullanır. Adam (0,001), batch 32, "
        "CrossEntropyLoss, en fazla 50 epoch ve 10 epoch erken durdurma sabrı uygulanmıştır.",
        "",
        "| Bölüm | Sezon | Maç |", "|---|---|---:|",
        "| Eğitim | 2017/18–2023/24 | 2.440 |",
        "| Doğrulama | 2024/25 | 342 |",
        "| Nihai test | 2025/26 | 306 |", "",
        f"Eğitilebilir parametre: {test_runs[0]['parameters']['trainable']}. "
        f"Eğitim cihazı: {environment.get('gpu') or environment.get('device', 'bilinmiyor')}. "
        f"Test cihazı: {device}. Veri SHA256: `{metadata['data_sha256']}`.", "",
        "## Doğrulama sonuçları ve checkpoint seçimi", "",
        "| Seed | En iyi epoch | Çalışan epoch | Macro F1 | Accuracy | Süre (sn) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for run in validation:
        lines.append(f"| {run['seed']} | {run['best_epoch']} | {run['epochs_run']} | "
                     f"{run['validation_macro_f1']:.4f} | {run['validation_accuracy']:.2%} | {run['training_seconds']:.2f} |")
    vf1, vf1_sd = aggregate(validation, "validation_macro_f1")
    va, va_sd = aggregate(validation, "validation_accuracy")
    lines += ["", f"Macro F1: **{vf1:.4f} ± {vf1_sd:.4f}**. "
              f"Accuracy: **{va:.2%} ± {va_sd * 100:.2f} yüzde puan**.", "",
              "## Bağımsız test sonuçları", "",
              "Test, her seed için doğrulama Macro F1 ile seçilmiş checkpoint ile "
              "yürütüldü. Model ağırlıkları ve takım sözlüğü sabit tutuldu. "
              "Her satırın formu o maçtan önce tamamlanmış maçlardan hesaplanmıştır.", "",
              "| Seed | Checkpoint epoch | Macro F1 | Accuracy | Loss | Doğru / toplam |",
              "|---:|---:|---:|---:|---:|---:|"]
    for run in test_runs:
        lines.append(f"| {run['seed']} | {run['epoch']} | {run['macro_f1']:.4f} | "
                     f"{run['accuracy']:.2%} | {run['loss']:.4f} | {run['correct']}/306 |")
    f1, f1_sd = aggregate(test_runs, "macro_f1")
    acc, acc_sd = aggregate(test_runs, "accuracy")
    lines += ["", f"Macro F1: **{f1:.4f} ± {f1_sd:.4f}**. "
              f"Accuracy: **{acc:.2%} ± {acc_sd * 100:.2f} yüzde puan**.",
              "Standart sapma üç seed’in örneklem standart sapmasıdır (ddof=1).", "",
              f"Doğrulamadan teste Macro F1 farkı: {f1 - vf1:+.4f}. "
              f"Accuracy farkı: {(acc - va) * 100:+.2f} yüzde puan. "
              "Sezon değişimi ve sınıf dağılımı bu farkı etkileyebilir.", "",
              "## Sınıf bazlı hata analizi", "",
              "H: ev sahibi galibiyeti, D: beraberlik, A: deplasman galibiyeti.",
              "Test sınıf sayıları H=129, D=89, A=88.", "",
              "| Seed | Sınıf | Precision | Recall | F1 | Gerçek örnek |",
              "|---:|---|---:|---:|---:|---:|"]
    for run in test_runs:
        for label, scores in run["classes"].items():
            lines.append(f"| {run['seed']} | {label} | {scores['precision']:.4f} | "
                         f"{scores['recall']:.4f} | {scores['f1']:.4f} | {scores['support']} |")
    mean_f1 = {label: np.mean([run["classes"][label]["f1"] for run in test_runs])
               for label in CLASSES}
    weakest = min(CLASSES, key=mean_f1.get)
    lines += ["", f"Ortalama sınıf F1 değerleri: " +
              ", ".join(f"{label}={mean_f1[label]:.4f}" for label in CLASSES) +
              f". En düşük ortalama F1: **{weakest}**.", ""]
    combined = np.sum([run["confusion_matrix"] for run in test_runs], axis=0)
    off_diagonal = combined.copy()
    np.fill_diagonal(off_diagonal, 0)
    true_class, predicted_class = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)
    if off_diagonal[true_class, predicted_class] > 0:
        lines += [f"Üç koşuda en sık görülen hata: gerçek {CLASSES[true_class]} → "
                  f"tahmin {CLASSES[predicted_class]} "
                  f"({off_diagonal[true_class, predicted_class]} tahmin, seed’ler toplamı).", ""]
    for run in test_runs:
        lines += [f"### Seed {run['seed']} karışıklık matrisi", "",
                  "| Gerçek / tahmin | H | D | A |", "|---|---:|---:|---:|"]
        for label, row in zip(CLASSES, run["confusion_matrix"]):
            lines.append(f"| {label} | {row[0]} | {row[1]} | {row[2]} |")
        lines.append("")
    lines += ["### Yanlış tahmin örnekleri (seed 0)", "",
              "| Maç | Gerçek | Tahmin |", "|---|---|---|"]
    for row in examples.itertuples(index=False):
        match = row.match_id.replace("|", "\\|")
        lines.append(f"| {match} | {row.FTR} | {CLASSES[row.prediction]} |")
    lines += ["", "Sınırlılıklar arasında sınıf dengesizliği, yeni takımların UNK "
              "temsili ve sezonlar arası değişim bulunur. Model A/B ve baseline "
              "karşılaştırması aynı test maçları ve sınıf sırası kullanılarak tamamlanacaktır.", "",
              "## Yeniden üretme", "",
              "Mevcut üç eğitim checkpoint’iyle `python src/evaluate_model_a.py` komutunu çalıştır. "
              "Ayrıntılı JSON, tahmin CSV'leri ve karışıklık matrisi grafiği "
              "`outputs/model_a_test/` altında yerel olarak üretilir.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, help="Also save the complete Markdown report to this path")
    args = parser.parse_args()
    checkpoint_dir = args.checkpoints or args.root / "outputs/model_a"
    output = args.output or args.root / "outputs/model_a_test"
    if output.exists():
        raise FileExistsError(f"Choose a new output folder; {output} already exists")
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _, validation_frame, vocab, metadata = load_data(args.root)
    summary = json.loads((checkpoint_dir / "summary.json").read_text(encoding="utf-8"))
    validation = sorted(summary["runs"], key=lambda run: run["seed"])
    if [r["seed"] for r in validation] != list(SEEDS) or any(r["smoke"] for r in validation):
        raise ValueError("Three completed training runs (seeds 0, 1, 2) are required")
    if summary["config"] != CONFIG:
        raise ValueError("Training configuration differs from the agreed Model A configuration")

    frame = pd.read_csv(args.root / "data/processed/matches.csv", keep_default_na=False)
    test = frame.loc[frame.split == "test"].copy()
    if (len(test) != 306 or set(test.season) != {"2025-2026"}
            or test.FTR.value_counts().to_dict() != {"H": 129, "D": 89, "A": 88}
            or validation_frame.Date.max() >= test.Date.min()
            or not np.isfinite(test[FEATURES].to_numpy(dtype=float)).all()):
        raise ValueError("Unexpected test season, distribution, dates or feature values")
    target = test.FTR.map(LABELS).to_numpy()
    loader = DataLoader(tensors(test, vocab), batch_size=CONFIG["batch_size"], shuffle=False)
    runs, prediction_tables = [], []
    for run in validation:
        seed = run["seed"]
        path = checkpoint_dir / f"seed_{seed}" / "best.pt"
        model = frozen_model(path, run, metadata, device)
        scores, predicted, _ = evaluate(model, loader, device)
        precision, recall, f1, support = precision_recall_fscore_support(
            target, predicted, labels=list(LABELS.values()), zero_division=0)
        matrix = confusion_matrix(target, predicted, labels=list(LABELS.values()))
        result = {"seed": seed, "epoch": run["best_epoch"], **scores,
                  "correct": int(np.trace(matrix)), "rows": len(test),
                  "parameters": model.parameter_counts(),
                  "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "confusion_matrix": matrix.tolist(),
                  "classes": {label: {"precision": float(p), "recall": float(r),
                                      "f1": float(f), "support": int(s)}
                              for label, p, r, f, s in zip(CLASSES, precision, recall, f1, support)}}
        predictions = test[["match_id", "FTR"]].copy()
        predictions["target"] = target
        predictions["prediction"] = predicted
        runs.append(result)
        prediction_tables.append(predictions)

    output.mkdir(parents=True, exist_ok=False)
    for run, predictions in zip(runs, prediction_tables):
        seed = run["seed"]
        predictions.to_csv(output / f"seed_{seed}_test_predictions.csv", index=False)
    examples = prediction_tables[0].loc[lambda p: p.target != p.prediction].head(5)
    statistics = {key: dict(zip(("mean", "std"), aggregate(runs, key)), ddof=1)
                  for key in ("macro_f1", "accuracy")}
    save_json(output / "summary.json", {"runs": runs, "statistics": statistics,
              "data_sha256": metadata["data_sha256"], "test_season": "2025-2026",
              "test_match_ids": test.match_id.tolist(), "device": str(device)})
    plot_matrices(runs, output / "confusion_matrices.png")
    report = build_report(validation, runs, metadata, examples, device, summary["environment"])
    (output / "report.md").write_text(report, encoding="utf-8")
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    print(json.dumps(statistics, indent=2))
    print(f"Report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
