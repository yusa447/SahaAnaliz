"""Train/validate Model A only. First --mode smoke, then --mode train.

No form recomputation, feature scaling, pretraining, or test inference is performed.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model_a import ModelA
from preprocess import COLUMNS, FEATURES as SHARED_FEATURES

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "home_overall_gf", "home_overall_ga", "home_overall_ppg",
    "away_overall_gf", "away_overall_ga", "away_overall_ppg",
    "home_venue_gf", "home_venue_ga", "home_venue_ppg",
    "away_venue_gf", "away_venue_ga", "away_venue_ppg",
]
LABELS = {"H": 0, "D": 1, "A": 2}
CONFIG = {"architecture": [20, 32, 16, 3], "embedding_dim": 4,
          "optimizer": "Adam", "learning_rate": 0.001, "batch_size": 32,
          "loss": "CrossEntropyLoss", "max_epochs": 50, "patience": 10,
          "selection": "validation_macro_f1", "ties": "keep earliest epoch",
          "feature_transform": "none; existing normalized ppg retained",
          "seed_list": [0, 1, 2], "std_ddof": 1}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_data(root):
    assert FEATURES == SHARED_FEATURES
    path = root / "data/processed/matches.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    if list(frame.columns) != COLUMNS or not frame.match_id.is_unique:
        raise ValueError("Unexpected shared schema or non-unique match IDs")
    if not frame.Date.is_monotonic_increasing:
        raise ValueError("Shared table must be chronological")
    config = json.loads((root / "data/splits/seasons.json").read_text(encoding="utf-8"))
    if set(frame.split) != set(config):
        raise ValueError("Unexpected split names")
    id_sets = {}
    for split, filenames in config.items():
        part = frame[frame.split == split]
        expected_seasons = {Path(name).stem.removeprefix("SuperLig_") for name in filenames}
        if set(part.season) != expected_seasons:
            raise ValueError(f"Incorrect season membership: {split}")
        saved_ids = json.loads((root / f"data/processed/{split}_match_ids.json").read_text(encoding="utf-8"))
        if saved_ids != part.match_id.tolist():
            raise ValueError(f"Mismatch with shared match IDs: {split}")
        id_sets[split] = set(saved_ids)
    for a, ids in id_sets.items():
        for b, other in id_sets.items():
            if a != b and ids & other:
                raise ValueError(f"Overlapping splits: {a}, {b}")
    train = frame[frame.split == "train"].copy()
    validation = frame[frame.split == "validation"].copy()
    if len(train) != 2440 or len(validation) != 342:
        raise ValueError("Expected 2440 training and 342 validation matches")
    if train.Date.max() >= validation.Date.min():
        raise ValueError("Training/validation dates overlap")
    teams = sorted(set(train.HomeTeam) | set(train.AwayTeam))
    vocab = {"UNK": 0, **{team: i+1 for i, team in enumerate(teams)}}
    for part in (train, validation):
        if not part.FTR.isin(LABELS).all() or not np.isfinite(part[FEATURES].to_numpy(dtype=float)).all():
            raise ValueError("Invalid training/validation inputs or target")
        if (part[["HomeTeam", "AwayTeam"]] == "").any().any():
            raise ValueError("Empty team identity")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    audit_path = root / "data/processed/audit.json"
    if audit_path.exists() and json.loads(audit_path.read_text(encoding="utf-8"))["output_sha256"] != digest:
        raise ValueError("Shared table differs from its verified audit SHA256")
    metadata = {"data_sha256": digest, "feature_order": FEATURES, "label_mapping": LABELS,
                "team_to_id": vocab, "known_teams": len(teams), "config": CONFIG,
                "unique_ids": True, "disjoint_splits": True,
                "train_rows": len(train), "validation_rows": len(validation),
                "train_seasons": sorted(train.season.unique().tolist()),
                "validation_seasons": sorted(validation.season.unique().tolist()),
                "validation_unknown_teams": sorted((set(validation.HomeTeam) | set(validation.AwayTeam))-set(teams)),
                "validation_unknown_home_rows": int((~validation.HomeTeam.isin(teams)).sum()),
                "validation_unknown_away_rows": int((~validation.AwayTeam.isin(teams)).sum()),
                "train_match_ids": train.match_id.tolist(), "validation_match_ids": validation.match_id.tolist()}
    return train, validation, vocab, metadata


def tensors(frame, vocab):
    # Float32 is the model dtype; no re-normalization or feature fitting.
    return TensorDataset(torch.tensor(frame[FEATURES].to_numpy(dtype=np.float32)),
                         torch.tensor(frame.HomeTeam.map(lambda t: vocab.get(t, 0)).to_numpy(), dtype=torch.long),
                         torch.tensor(frame.AwayTeam.map(lambda t: vocab.get(t, 0)).to_numpy(), dtype=torch.long),
                         torch.tensor(frame.FTR.map(LABELS).to_numpy(), dtype=torch.long))


def metrics(target, predicted):
    return {"macro_f1": float(f1_score(target, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(target, predicted))}


def evaluate(model, loader, device):
    model.eval()
    total, targets, predictions, shapes = 0.0, [], [], []
    with torch.no_grad():
        for numeric, home, away, y in loader:
            numeric, home, away, y = [t.to(device) for t in (numeric, home, away, y)]
            logits = model(numeric, home, away)
            assert not model.training and not torch.is_grad_enabled() and not logits.requires_grad
            assert logits.shape == (len(y), 3)
            loss = nn.functional.cross_entropy(logits, y, reduction="sum")
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite evaluation loss")
            total += loss.item()
            targets.extend(y.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            shapes.append(list(logits.shape))
    return {"loss": total/len(targets), **metrics(targets, predictions)}, predictions, {
        "eval_mode": True, "grad_enabled": False, "logits_require_grad": False,
        "batch_count": len(shapes), "logit_shapes": sorted({tuple(s) for s in shapes}),
        "rows": len(targets)}


def plot_history(history, best_epoch, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ("loss", "macro_f1", "accuracy")):
        for split in ("train", "validation"):
            ax.plot(history.epoch, history[f"{split}_{metric}"], label=split)
        ax.axvline(best_epoch, color="gray", linestyle="--", label="best validation F1")
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(seed, train, validation, vocab, metadata, device, directory, smoke=False):
    directory.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ModelA(len(vocab)-1).to(device)
    assert model.parameter_counts()["mlp"] == 1251
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    training = DataLoader(tensors(train, vocab), batch_size=32, shuffle=True, generator=generator, num_workers=0)
    train_eval = DataLoader(tensors(train, vocab), batch_size=32, shuffle=False, num_workers=0)
    validation_loader = DataLoader(tensors(validation, vocab), batch_size=32, shuffle=False, num_workers=0)
    initial_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    best_f1, best_epoch, stale, records = -1.0, 0, 0, []
    training_shapes = set()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    for epoch in range(1, (1 if smoke else 50)+1):
        model.train()
        online_loss = 0.0
        for numeric, home, away, y in training:
            numeric, home, away, y = [t.to(device) for t in (numeric, home, away, y)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(numeric, home, away)
            assert logits.shape == (len(y), 3) and model.training
            training_shapes.add((len(y), numeric.shape[1], *logits.shape))
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            assert torch.count_nonzero(model.unk).item() == 0
            online_loss += loss.item()*len(y)
        train_metrics, _, _ = evaluate(model, train_eval, device)
        val_metrics, _, eval_checks = evaluate(model, validation_loader, device)
        record = {"epoch": epoch, "optimization_loss": online_loss/len(train),
                  **{f"train_{k}": v for k, v in train_metrics.items()},
                  **{f"validation_{k}": v for k, v in val_metrics.items()}}
        records.append(record)
        pd.DataFrame(records).to_csv(directory / "epochs.csv", index=False)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "seed": seed, "epoch": epoch,
                        "validation": val_metrics, "parameter_counts": model.parameter_counts(),
                        **metadata}, directory / "best.pt")
        else:
            stale += 1
        print(f"{'smoke' if smoke else 'train'} seed={seed} epoch={epoch:02d} "
              f"loss={train_metrics['loss']:.5f}/{val_metrics['loss']:.5f} "
              f"val_F1={val_metrics['macro_f1']:.6f} val_acc={val_metrics['accuracy']:.6f} "
              f"best={best_epoch} stale={stale}", flush=True)
        if stale >= 10:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter()-started
    # Reload the actual saved artifact into a new instance before reporting.
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    restored = ModelA(len(vocab)-1).to(device)
    restored.load_state_dict(checkpoint["model_state_dict"])
    final, predictions, final_checks = evaluate(restored, validation_loader, device)
    np.testing.assert_allclose([final[k] for k in ("loss", "macro_f1", "accuracy")],
                               [checkpoint["validation"][k] for k in ("loss", "macro_f1", "accuracy")], atol=1e-10)
    assert torch.count_nonzero(restored.unk).item() == 0
    result = {"seed": seed, "smoke": smoke, "best_epoch": best_epoch,
              "validation_macro_f1": final["macro_f1"], "validation_accuracy": final["accuracy"],
              "validation_loss": final["loss"], "epochs_run": len(records),
              "stop_reason": "smoke_one_epoch" if smoke else "patience" if stale >= 10 else "max_epochs",
              "training_seconds": elapsed, "timing_scope": "epoch loop incl. evaluation and checkpoint/CSV writes; excludes plots",
              "parameters": restored.parameter_counts(), "device": str(device),
              "initial_parameter_sha256": initial_hash, "checkpoint_reloaded": True,
              "training_batch_shapes": sorted(training_shapes),
              "training_batch_shape_columns": ["batch_size", "numeric_width", "logit_batch_size", "logit_classes"],
              "validation_checks": final_checks, "unk_is_fixed_zero": True,
              "all_losses_finite": bool(np.isfinite(pd.DataFrame(records).to_numpy()).all()),
              "checkpoint": str(directory / "best.pt")}
    save_json(directory / "result.json", result)
    plot_history(pd.DataFrame(records), best_epoch, directory / "learning_curves.png")
    prediction_table = validation[["match_id", "FTR"]].copy()
    prediction_table["target"] = validation.FTR.map(LABELS)
    prediction_table["prediction"] = predictions
    prediction_table.to_csv(directory / "validation_predictions.csv", index=False)
    cm = confusion_matrix(prediction_table.target, predictions, labels=[0, 1, 2])
    save_json(directory / "validation_confusion_matrix.json", {"labels": LABELS, "matrix": cm.tolist()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/model_a")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train, validation, vocab, metadata = load_data(args.root)
    environment = {"python_executable": sys.executable, "python": platform.python_version(),
                   "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(), "device": str(device),
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
                   "matplotlib": matplotlib.__version__, "torch_threads": torch.get_num_threads(),
                   "deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                   "started_utc": datetime.now(timezone.utc).isoformat()}
    print(json.dumps(environment, indent=2), flush=True)
    print(f"Train={len(train)} validation={len(validation)} known_teams={len(vocab)-1} UNK={metadata['validation_unknown_teams']}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata["environment"] = environment
    save_json(args.output / f"environment_{args.mode}.json", environment)
    if args.mode == "smoke":
        result = run(0, train, validation, vocab, metadata, device, args.output / "smoke_seed_0", smoke=True)
        save_json(args.output / "smoke_passed.json", {"passed": True, "data_sha256": metadata["data_sha256"],
                  "config": CONFIG, "result": result})
        return
    smoke = json.loads((args.output / "smoke_passed.json").read_text(encoding="utf-8"))
    if not smoke["passed"] or smoke["data_sha256"] != metadata["data_sha256"] or smoke["config"] != CONFIG:
        raise ValueError("A successful matching smoke run is required")
    save_json(args.output / "data_manifest.json", metadata)
    save_json(args.output / "team_vocabulary.json", vocab)
    save_json(args.output / "feature_order.json", FEATURES)
    results = [run(seed, train, validation, vocab, metadata, device, args.output / f"seed_{seed}") for seed in (0, 1, 2)]
    assert len({r["initial_parameter_sha256"] for r in results}) == 3
    summary = {"runs": results, "statistics": {metric: {
        "mean": float(np.mean([r[metric] for r in results])),
        "std": float(np.std([r[metric] for r in results], ddof=1)), "ddof": 1}
        for metric in ("validation_macro_f1", "validation_accuracy")}, "environment": environment,
        "config": CONFIG, "test_evaluated": False}
    save_json(args.output / "summary.json", summary)
    pd.DataFrame([{k: r[k] for k in ("seed", "best_epoch", "epochs_run", "validation_macro_f1", "validation_accuracy", "training_seconds")} for r in results]).to_csv(args.output / "summary.csv", index=False)
    lines = ["# Model A — yerel eğitim ve doğrulama", "", f"Cihaz: {device}; GPU: {environment['gpu']}; PyTorch: {environment['torch']}.",
             "Eğitim: 2440 maç (2017/18–2023/24); doğrulama: 342 maç (2024/25).", "",
             "| Seed | En iyi epoch | Gerçekleşen epoch | Macro F1 | Accuracy | Süre (sn) |", "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['seed']} | {r['best_epoch']} | {r['epochs_run']} | {r['validation_macro_f1']:.6f} | {r['validation_accuracy']:.6f} | {r['training_seconds']:.2f} |")
    lines += ["", "Standart sapma üç koşunun örneklem sapmasıdır (ddof=1)."]
    for metric, stats in summary["statistics"].items():
        lines.append(f"- {metric}: {stats['mean']:.6f} ± {stats['std']:.6f}")
    lines += ["", f"Parametreler: {results[0]['parameters']}.",
              f"Eğitim sözlüğünde {len(vocab)-1} takım; doğrulamada bilinmeyen takımlar: {metadata['validation_unknown_teams']}.",
              "Her epoch eğitim metrikleri güncel ağırlıklarla eval/no_grad modunda tekrar ölçüldü. optimization_loss eğitim güncellemeleri sırasındaki ayrı ortalamadır.",
              "En iyi checkpoint doğrulama Macro F1'e göre seçildi; eşitlikte ilk epoch korundu. Her checkpoint yeniden yüklenerek doğrulandı.",
              "Süre epoch döngüsünü, değerlendirmeleri ve checkpoint/CSV yazımını kapsar; grafik üretimini kapsamaz.",
              "UNK sabit sıfır buffer'ıdır; form değerlerine yeni ölçekleme uygulanmadı. Pretrain ile eğitim ve test değerlendirmesi yapılmadı."]
    (args.output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(summary["statistics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
