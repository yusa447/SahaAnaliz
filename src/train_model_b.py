"""Train/validate Model B (pretraining + B1 head training + B2 fine-tuning).

First run --mode smoke, then --mode train.
No form recomputation, feature scaling, or 2025/26 test inference is performed.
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
from sklearn.metrics import confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader

from model_b import (
    HEAD_LAYER_INDEX,
    TRUNK_LAYER_INDICES,
    build_model,
    freeze_for_b1,
    transfer_pretrained_weights,
    unfreeze_for_b2,
)
from preprocess import COLUMNS, FEATURES as SHARED_FEATURES
from train_model_a import FEATURES, LABELS, evaluate, save_json, tensors

ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = ["H", "D", "A"]
CONFIG = {
    "architecture": [20, 32, 16, 3],
    "embedding_dim": 4,
    "optimizer": "Adam",
    "batch_size": 32,
    "loss": "CrossEntropyLoss",
    "pretrain_epochs": 50,
    "pretrain_learning_rate": 0.001,
    "pretrain_early_stopping": False,
    "b1_epochs": 5,
    "b1_learning_rate": 0.001,
    "b1_early_stopping": False,
    "b2_max_epochs": 45,
    "b2_learning_rate": 0.0001,
    "b2_patience": 10,
    "common_period_max_epochs": 50,
    "selection": "validation_macro_f1",
    "ties": "keep earliest epoch",
    "feature_transform": "none; existing normalized ppg retained",
    "seed_list": [0, 1, 2],
    "std_ddof": 1,
}


def set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def parameter_hash(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def load_data(root: Path):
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

    pretrain = frame[frame.split == "pretrain"].copy()
    train = frame[frame.split == "train"].copy()
    validation = frame[frame.split == "validation"].copy()
    if len(pretrain) != 2715 or len(train) != 2440 or len(validation) != 342:
        raise ValueError("Expected 2715 pretrain, 2440 training, and 342 validation matches")
    if pretrain.Date.max() >= train.Date.min():
        raise ValueError("Pretrain/training dates overlap")
    if train.Date.max() >= validation.Date.min():
        raise ValueError("Training/validation dates overlap")

    pretrain_teams = sorted(set(pretrain.HomeTeam) | set(pretrain.AwayTeam))
    train_teams = sorted(set(train.HomeTeam) | set(train.AwayTeam))
    pretrain_vocab = {"UNK": 0, **{team: i + 1 for i, team in enumerate(pretrain_teams)}}
    train_vocab = {"UNK": 0, **{team: i + 1 for i, team in enumerate(train_teams)}}

    for part in (pretrain, train, validation):
        if not part.FTR.isin(LABELS).all() or not np.isfinite(part[FEATURES].to_numpy(dtype=float)).all():
            raise ValueError("Invalid pretrain/training/validation inputs or target")
        if (part[["HomeTeam", "AwayTeam"]] == "").any().any():
            raise ValueError("Empty team identity")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    audit_path = root / "data/processed/audit.json"
    if audit_path.exists() and json.loads(audit_path.read_text(encoding="utf-8"))["output_sha256"] != digest:
        raise ValueError("Shared table differs from its verified audit SHA256")

    matched_teams = sorted(set(pretrain_teams) & set(train_teams))
    unmatched_train_teams = sorted(set(train_teams) - set(pretrain_teams))
    pretrain_only_teams = sorted(set(pretrain_teams) - set(train_teams))

    metadata = {
        "data_sha256": digest,
        "feature_order": FEATURES,
        "label_mapping": LABELS,
        "pretrain_team_to_id": pretrain_vocab,
        "team_to_id": train_vocab,
        "pretrain_known_teams": len(pretrain_teams),
        "known_teams": len(train_teams),
        "matched_teams": matched_teams,
        "unmatched_train_teams": unmatched_train_teams,
        "pretrain_only_teams": pretrain_only_teams,
        "config": CONFIG,
        "unique_ids": True,
        "disjoint_splits": True,
        "pretrain_rows": len(pretrain),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "pretrain_seasons": sorted(pretrain.season.unique().tolist()),
        "train_seasons": sorted(train.season.unique().tolist()),
        "validation_seasons": sorted(validation.season.unique().tolist()),
        "validation_unknown_teams": sorted((set(validation.HomeTeam) | set(validation.AwayTeam)) - set(train_teams)),
        "validation_unknown_home_rows": int((~validation.HomeTeam.isin(train_teams)).sum()),
        "validation_unknown_away_rows": int((~validation.AwayTeam.isin(train_teams)).sum()),
        "pretrain_match_ids": pretrain.match_id.tolist(),
        "train_match_ids": train.match_id.tolist(),
        "validation_match_ids": validation.match_id.tolist(),
    }
    return pretrain, train, validation, pretrain_vocab, train_vocab, metadata


def plot_pretrain_history(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ("loss", "macro_f1", "accuracy")):
        ax.plot(history.epoch, history[f"pretrain_{metric}"], label="pretrain")
        ax.set(xlabel="Pretrain Epoch", ylabel=metric)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Model B — Ön Eğitim Eğrileri (2008/09–2016/17)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_history(history: pd.DataFrame, b1_epochs: int, best_epoch: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric in zip(axes, ("loss", "macro_f1", "accuracy")):
        for split in ("train", "validation"):
            ax.plot(history.epoch, history[f"{split}_{metric}"], label=split)
        ax.axvline(b1_epochs + 0.5, color="tab:orange", linestyle=":", linewidth=1.5, label="B1 → B2 geçişi")
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"best B2 val F1 (ep {best_epoch})")
        ax.set(xlabel="Epoch (B1 + B2)", ylabel=metric)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Model B — B1 (Başlık) + B2 (İnce Ayar) Öğrenme Eğrileri")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(len(LABEL_NAMES)),
        yticks=range(len(LABEL_NAMES)),
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        xlabel="Tahmin Edilen Sınıf",
        ylabel="Gerçek Sınıf",
        title=title,
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (100.0 * cm[i, j] / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_summary_confusion_matrices(matrices: list[tuple[int, np.ndarray]], stage_label: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.6 * len(matrices), 4.2))
    if len(matrices) == 1:
        axes = [axes]
    for ax, (seed, cm) in zip(axes, matrices):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=range(len(LABEL_NAMES)),
            yticks=range(len(LABEL_NAMES)),
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            xlabel="Tahmin",
            ylabel="Gerçek",
            title=f"Seed {seed}",
        )
        row_sums = cm.sum(axis=1, keepdims=True)
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = (100.0 * cm[i, j] / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8.5,
                )
    fig.suptitle(f"Model B ({stage_label}) — Doğrulama Karışıklık Matrisleri (2024/25)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_one_epoch(model, loader, optimizer, device, training_shapes: set):
    model.train()
    online_loss = 0.0
    total_rows = 0
    for numeric, home, away, y in loader:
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
        online_loss += loss.item() * len(y)
        total_rows += len(y)
    return online_loss / total_rows


def run(
    seed: int,
    pretrain: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pretrain_vocab: dict[str, int],
    train_vocab: dict[str, int],
    metadata: dict,
    device: torch.device,
    directory: Path,
    smoke: bool = False,
):
    directory.mkdir(parents=True, exist_ok=False)

    pretrain_epochs = 1 if smoke else CONFIG["pretrain_epochs"]
    b1_epochs = 1 if smoke else CONFIG["b1_epochs"]
    b2_max_epochs = 1 if smoke else CONFIG["b2_max_epochs"]
    b2_patience = CONFIG["b2_patience"]

    # ------------------------------------------------------------------
    # Stage 0: Supervised Pre-training on 2008/09 - 2016/17 (exact 50 ep)
    # ------------------------------------------------------------------
    set_seed(seed, device)
    pretrain_model = build_model(len(pretrain_vocab) - 1).to(device)
    assert pretrain_model.parameter_counts()["mlp"] == 1251
    pretrain_initial_hash = parameter_hash(pretrain_model)
    pretrain_optimizer = torch.optim.Adam(
        pretrain_model.parameters(), lr=CONFIG["pretrain_learning_rate"]
    )
    pretrain_gen = torch.Generator().manual_seed(seed)
    pretrain_loader = DataLoader(
        tensors(pretrain, pretrain_vocab),
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        generator=pretrain_gen,
        num_workers=0,
    )
    pretrain_eval_loader = DataLoader(
        tensors(pretrain, pretrain_vocab),
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    pretrain_records = []
    pretrain_shapes = set()
    if device.type == "cuda":
        torch.cuda.synchronize()
    pretrain_started = perf_counter()
    for epoch in range(1, pretrain_epochs + 1):
        opt_loss = train_one_epoch(
            pretrain_model, pretrain_loader, pretrain_optimizer, device, pretrain_shapes
        )
        pt_metrics, _, _ = evaluate(pretrain_model, pretrain_eval_loader, device)
        pretrain_records.append(
            {
                "epoch": epoch,
                "optimization_loss": opt_loss,
                **{f"pretrain_{k}": v for k, v in pt_metrics.items()},
            }
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == pretrain_epochs:
            print(
                f"{'smoke' if smoke else 'pretrain'} seed={seed} epoch={epoch:02d}/{pretrain_epochs} "
                f"loss={pt_metrics['loss']:.5f} F1={pt_metrics['macro_f1']:.6f} "
                f"acc={pt_metrics['accuracy']:.6f}",
                flush=True,
            )
    pd.DataFrame(pretrain_records).to_csv(directory / "pretrain_epochs.csv", index=False)
    pretrain_ckpt_path = directory / ("pretrain_smoke.pt" if smoke else "pretrain_epoch50.pt")
    torch.save(
        {
            "model_state_dict": pretrain_model.state_dict(),
            "seed": seed,
            "epoch": pretrain_epochs,
            "stage": "pretrain",
            "pretrain_metrics": pretrain_records[-1],
            "parameter_counts": pretrain_model.parameter_counts(),
            "pretrain_team_to_id": pretrain_vocab,
            "feature_order": FEATURES,
            "label_mapping": LABELS,
            "data_sha256": metadata["data_sha256"],
            "config": CONFIG,
        },
        pretrain_ckpt_path,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    pretrain_seconds = perf_counter() - pretrain_started

    # ------------------------------------------------------------------
    # Weight Transfer into freshly initialized target model (train_vocab)
    # ------------------------------------------------------------------
    set_seed(seed, device)
    model = build_model(len(train_vocab) - 1).to(device)
    assert model.parameter_counts()["mlp"] == 1251
    fresh_head_weight = model.mlp[HEAD_LAYER_INDEX].weight.detach().clone()
    fresh_head_bias = model.mlp[HEAD_LAYER_INDEX].bias.detach().clone()
    transfer_info = transfer_pretrained_weights(
        pretrain_model, model, pretrain_vocab, train_vocab
    )
    assert torch.equal(model.mlp[HEAD_LAYER_INDEX].weight, fresh_head_weight)
    assert torch.equal(model.mlp[HEAD_LAYER_INDEX].bias, fresh_head_bias)
    for idx in TRUNK_LAYER_INDICES:
        assert torch.equal(model.mlp[idx].weight, pretrain_model.mlp[idx].weight)
        assert torch.equal(model.mlp[idx].bias, pretrain_model.mlp[idx].bias)
    post_transfer_hash = parameter_hash(model)

    train_gen = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        tensors(train, train_vocab),
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        generator=train_gen,
        num_workers=0,
    )
    train_eval_loader = DataLoader(
        tensors(train, train_vocab),
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        tensors(validation, train_vocab),
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    records = []
    common_shapes = set()

    # ------------------------------------------------------------------
    # Stage B1: Frozen trunk + embeddings, train output head only (5 ep)
    # ------------------------------------------------------------------
    freeze_for_b1(model)
    b1_params = model.parameter_counts()
    frozen_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    b1_optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=CONFIG["b1_learning_rate"],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    b1_started = perf_counter()
    for b1_step in range(1, b1_epochs + 1):
        opt_loss = train_one_epoch(
            model, training_loader, b1_optimizer, device, common_shapes
        )
        for name, param in model.named_parameters():
            if not param.requires_grad:
                assert torch.equal(param.detach(), frozen_snapshot[name]), f"Frozen param changed in B1: {name}"
        train_metrics, _, _ = evaluate(model, train_eval_loader, device)
        val_metrics, _, _ = evaluate(model, validation_loader, device)
        record = {
            "epoch": b1_step,
            "stage": "B1",
            "stage_epoch": b1_step,
            "learning_rate": CONFIG["b1_learning_rate"],
            "optimization_loss": opt_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"validation_{k}": v for k, v in val_metrics.items()},
        }
        records.append(record)
        pd.DataFrame(records).to_csv(directory / "epochs.csv", index=False)
        print(
            f"{'smoke' if smoke else 'B1'} seed={seed} epoch={b1_step:02d} (B1 {b1_step}/{b1_epochs}) "
            f"loss={train_metrics['loss']:.5f}/{val_metrics['loss']:.5f} "
            f"val_F1={val_metrics['macro_f1']:.6f} val_acc={val_metrics['accuracy']:.6f}",
            flush=True,
        )
    b1_ckpt_path = directory / ("b1_smoke.pt" if smoke else "b1_epoch5.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "epoch": b1_epochs,
            "stage": "B1",
            "validation": val_metrics,
            "parameter_counts": b1_params,
            "transfer_info": transfer_info,
            **metadata,
        },
        b1_ckpt_path,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    b1_seconds = perf_counter() - b1_started

    # Reload and verify B1 final checkpoint
    b1_checkpoint = torch.load(b1_ckpt_path, map_location=device, weights_only=True)
    b1_restored = build_model(len(train_vocab) - 1).to(device)
    b1_restored.load_state_dict(b1_checkpoint["model_state_dict"])
    b1_final, b1_predictions, b1_checks = evaluate(b1_restored, validation_loader, device)
    np.testing.assert_allclose(
        [b1_final[k] for k in ("loss", "macro_f1", "accuracy")],
        [b1_checkpoint["validation"][k] for k in ("loss", "macro_f1", "accuracy")],
        atol=1e-10,
    )
    assert torch.count_nonzero(b1_restored.unk).item() == 0

    # ------------------------------------------------------------------
    # Stage B2: Unfreeze all layers, fine-tune at lr=0.0001 (max 45 ep)
    # ------------------------------------------------------------------
    unfreeze_for_b2(model)
    b2_params = model.parameter_counts()
    b2_optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["b2_learning_rate"])
    b2_best_f1, b2_best_epoch, b2_best_stage_epoch, stale = -1.0, 0, 0, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    b2_started = perf_counter()
    for b2_step in range(1, b2_max_epochs + 1):
        epoch = b1_epochs + b2_step
        opt_loss = train_one_epoch(
            model, training_loader, b2_optimizer, device, common_shapes
        )
        train_metrics, _, _ = evaluate(model, train_eval_loader, device)
        val_metrics, _, _ = evaluate(model, validation_loader, device)
        record = {
            "epoch": epoch,
            "stage": "B2",
            "stage_epoch": b2_step,
            "learning_rate": CONFIG["b2_learning_rate"],
            "optimization_loss": opt_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"validation_{k}": v for k, v in val_metrics.items()},
        }
        records.append(record)
        pd.DataFrame(records).to_csv(directory / "epochs.csv", index=False)
        if val_metrics["macro_f1"] > b2_best_f1:
            b2_best_f1, b2_best_epoch, b2_best_stage_epoch, stale = (
                val_metrics["macro_f1"],
                epoch,
                b2_step,
                0,
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "seed": seed,
                    "epoch": epoch,
                    "stage": "B2",
                    "stage_epoch": b2_step,
                    "validation": val_metrics,
                    "parameter_counts": b2_params,
                    "transfer_info": transfer_info,
                    **metadata,
                },
                directory / "best.pt",
            )
        else:
            stale += 1
        print(
            f"{'smoke' if smoke else 'B2'} seed={seed} epoch={epoch:02d} (B2 {b2_step:02d}/{b2_max_epochs}) "
            f"loss={train_metrics['loss']:.5f}/{val_metrics['loss']:.5f} "
            f"val_F1={val_metrics['macro_f1']:.6f} val_acc={val_metrics['accuracy']:.6f} "
            f"best={b2_best_epoch} stale={stale}",
            flush=True,
        )
        if not smoke and stale >= b2_patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    b2_seconds = perf_counter() - b2_started

    # Reload and verify B2 best checkpoint
    b2_checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    b2_restored = build_model(len(train_vocab) - 1).to(device)
    b2_restored.load_state_dict(b2_checkpoint["model_state_dict"])
    b2_final, b2_predictions, b2_checks = evaluate(b2_restored, validation_loader, device)
    np.testing.assert_allclose(
        [b2_final[k] for k in ("loss", "macro_f1", "accuracy")],
        [b2_checkpoint["validation"][k] for k in ("loss", "macro_f1", "accuracy")],
        atol=1e-10,
    )
    assert torch.count_nonzero(b2_restored.unk).item() == 0

    b2_epochs_run = len(records) - b1_epochs
    assert len(records) <= (2 if smoke else CONFIG["common_period_max_epochs"])

    history_df = pd.DataFrame(records)
    pretrain_df = pd.DataFrame(pretrain_records)
    numeric_history = history_df.drop(columns=["stage"]).to_numpy(dtype=float)

    result = {
        "seed": seed,
        "smoke": smoke,
        "pretrain": {
            "epochs_run": pretrain_epochs,
            "final_loss": pretrain_records[-1]["pretrain_loss"],
            "final_macro_f1": pretrain_records[-1]["pretrain_macro_f1"],
            "final_accuracy": pretrain_records[-1]["pretrain_accuracy"],
            "training_seconds": pretrain_seconds,
            "parameters": pretrain_model.parameter_counts(),
            "initial_parameter_sha256": pretrain_initial_hash,
            "checkpoint": str(pretrain_ckpt_path),
            "all_losses_finite": bool(np.isfinite(pretrain_df.to_numpy(dtype=float)).all()),
        },
        "transfer": transfer_info,
        "b1": {
            "epochs_run": b1_epochs,
            "validation_macro_f1": b1_final["macro_f1"],
            "validation_accuracy": b1_final["accuracy"],
            "validation_loss": b1_final["loss"],
            "training_seconds": b1_seconds,
            "parameters": b1_params,
            "checkpoint": str(b1_ckpt_path),
            "checkpoint_reloaded": True,
            "validation_checks": b1_checks,
        },
        "b2": {
            "best_epoch": b2_best_epoch,
            "best_stage_epoch": b2_best_stage_epoch,
            "epochs_run": b2_epochs_run,
            "validation_macro_f1": b2_final["macro_f1"],
            "validation_accuracy": b2_final["accuracy"],
            "validation_loss": b2_final["loss"],
            "stop_reason": "smoke_one_epoch" if smoke else "patience" if stale >= b2_patience else "max_epochs",
            "training_seconds": b2_seconds,
            "parameters": b2_params,
            "checkpoint": str(directory / "best.pt"),
            "checkpoint_reloaded": True,
            "validation_checks": b2_checks,
        },
        # Top-level summary fields mirrored after train_model_a.py (for B2 best)
        "best_epoch": b2_best_epoch,
        "epochs_run": len(records),
        "validation_macro_f1": b2_final["macro_f1"],
        "validation_accuracy": b2_final["accuracy"],
        "validation_loss": b2_final["loss"],
        "b1_validation_macro_f1": b1_final["macro_f1"],
        "b1_validation_accuracy": b1_final["accuracy"],
        "b1_validation_loss": b1_final["loss"],
        "pretrain_seconds": pretrain_seconds,
        "b1_seconds": b1_seconds,
        "b2_seconds": b2_seconds,
        "common_training_seconds": b1_seconds + b2_seconds,
        "total_seconds": pretrain_seconds + b1_seconds + b2_seconds,
        "timing_scope": "epoch loop incl. evaluation and checkpoint/CSV writes; excludes plots",
        "device": str(device),
        "initial_parameter_sha256": post_transfer_hash,
        "training_batch_shapes": sorted(common_shapes),
        "pretrain_batch_shapes": sorted(pretrain_shapes),
        "training_batch_shape_columns": ["batch_size", "numeric_width", "logit_batch_size", "logit_classes"],
        "unk_is_fixed_zero": True,
        "all_losses_finite": bool(np.isfinite(numeric_history).all()),
        "checkpoint": str(directory / "best.pt"),
    }
    save_json(directory / "result.json", result)

    # Plots
    plot_pretrain_history(pretrain_df, directory / "pretrain_curves.png")
    plot_history(history_df, b1_epochs, b2_best_epoch, directory / "learning_curves.png")

    # Save B1 predictions & confusion matrix
    b1_pred_table = validation[["match_id", "FTR"]].copy()
    b1_pred_table["target"] = validation.FTR.map(LABELS)
    b1_pred_table["prediction"] = b1_predictions
    b1_pred_table.to_csv(directory / "b1_validation_predictions.csv", index=False)
    b1_cm = confusion_matrix(b1_pred_table.target, b1_predictions, labels=[0, 1, 2])
    save_json(
        directory / "b1_validation_confusion_matrix.json",
        {"labels": LABELS, "matrix": b1_cm.tolist()},
    )
    plot_confusion_matrix(
        b1_cm,
        f"Model B (B1, ep {b1_epochs}) — Seed {seed} Doğrulama",
        directory / "b1_validation_confusion_matrix.png",
    )

    # Save B2 predictions & confusion matrix (mirrors train_model_a.py filenames + PNG)
    b2_pred_table = validation[["match_id", "FTR"]].copy()
    b2_pred_table["target"] = validation.FTR.map(LABELS)
    b2_pred_table["prediction"] = b2_predictions
    b2_pred_table.to_csv(directory / "validation_predictions.csv", index=False)
    b2_cm = confusion_matrix(b2_pred_table.target, b2_predictions, labels=[0, 1, 2])
    save_json(
        directory / "validation_confusion_matrix.json",
        {"labels": LABELS, "matrix": b2_cm.tolist()},
    )
    plot_confusion_matrix(
        b2_cm,
        f"Model B (B2, best ep {b2_best_epoch}) — Seed {seed} Doğrulama",
        directory / "validation_confusion_matrix.png",
    )

    return result, b1_cm, b2_cm


def summarize_stats(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "ddof": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/model_b")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pretrain, train, validation, pretrain_vocab, train_vocab, metadata = load_data(args.root)
    environment = {
        "python_executable": sys.executable,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(environment, indent=2), flush=True)
    print(
        f"Pretrain={len(pretrain)} Train={len(train)} Validation={len(validation)} "
        f"pretrain_teams={len(pretrain_vocab)-1} train_teams={len(train_vocab)-1} "
        f"matched={len(metadata['matched_teams'])} unmatched_train={len(metadata['unmatched_train_teams'])} "
        f"val_UNK={metadata['validation_unknown_teams']}",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    metadata["environment"] = environment
    save_json(args.output / f"environment_{args.mode}.json", environment)

    if args.mode == "smoke":
        result, _, _ = run(
            0,
            pretrain,
            train,
            validation,
            pretrain_vocab,
            train_vocab,
            metadata,
            device,
            args.output / "smoke_seed_0",
            smoke=True,
        )
        save_json(
            args.output / "smoke_passed.json",
            {
                "passed": True,
                "data_sha256": metadata["data_sha256"],
                "config": CONFIG,
                "result": result,
            },
        )
        return

    smoke_path = args.output / "smoke_passed.json"
    if not smoke_path.exists():
        raise ValueError("A successful matching smoke run is required before --mode train")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if not smoke["passed"] or smoke["data_sha256"] != metadata["data_sha256"] or smoke["config"] != CONFIG:
        raise ValueError("A successful matching smoke run is required")

    save_json(args.output / "data_manifest.json", metadata)
    save_json(args.output / "pretrain_team_vocabulary.json", pretrain_vocab)
    save_json(args.output / "team_vocabulary.json", train_vocab)
    save_json(
        args.output / "transfer_mapping.json",
        {
            "matched_teams": metadata["matched_teams"],
            "unmatched_train_teams": metadata["unmatched_train_teams"],
            "pretrain_only_teams": metadata["pretrain_only_teams"],
        },
    )
    save_json(args.output / "feature_order.json", FEATURES)

    results = []
    b1_cms = []
    b2_cms = []
    for seed in CONFIG["seed_list"]:
        res, b1_cm, b2_cm = run(
            seed,
            pretrain,
            train,
            validation,
            pretrain_vocab,
            train_vocab,
            metadata,
            device,
            args.output / f"seed_{seed}",
            smoke=False,
        )
        results.append(res)
        b1_cms.append((seed, b1_cm))
        b2_cms.append((seed, b2_cm))

    assert len({r["pretrain"]["initial_parameter_sha256"] for r in results}) == 3
    assert len({r["initial_parameter_sha256"] for r in results}) == 3

    b1_stats = {
        "validation_macro_f1": summarize_stats([r["b1"]["validation_macro_f1"] for r in results]),
        "validation_accuracy": summarize_stats([r["b1"]["validation_accuracy"] for r in results]),
    }
    b2_stats = {
        "validation_macro_f1": summarize_stats([r["b2"]["validation_macro_f1"] for r in results]),
        "validation_accuracy": summarize_stats([r["b2"]["validation_accuracy"] for r in results]),
    }
    selected_stage = (
        "B2"
        if b2_stats["validation_macro_f1"]["mean"] >= b1_stats["validation_macro_f1"]["mean"]
        else "B1"
    )
    timing_stats = {
        "pretrain_seconds": summarize_stats([r["pretrain_seconds"] for r in results]),
        "b1_seconds": summarize_stats([r["b1_seconds"] for r in results]),
        "b2_seconds": summarize_stats([r["b2_seconds"] for r in results]),
        "common_training_seconds": summarize_stats([r["common_training_seconds"] for r in results]),
        "total_seconds": summarize_stats([r["total_seconds"] for r in results]),
    }

    summary = {
        "runs": results,
        "statistics": b2_stats,
        "stage_statistics": {"B1": b1_stats, "B2": b2_stats},
        "selected_stage_for_final_test": selected_stage,
        "selection_criterion": "highest 3-seed mean 2024/25 validation macro_f1",
        "timing_statistics": timing_stats,
        "pretrain_budget": {
            "seasons": metadata["pretrain_seasons"],
            "rows": metadata["pretrain_rows"],
            "epochs_per_seed": CONFIG["pretrain_epochs"],
            "separate_from_common_50_epoch_budget": True,
        },
        "environment": environment,
        "config": CONFIG,
        "test_evaluated": False,
    }
    save_json(args.output / "summary.json", summary)

    plot_summary_confusion_matrices(b1_cms, "B1 — Başlık Eğitimi", args.output / "b1_confusion_matrices.png")
    plot_summary_confusion_matrices(b2_cms, "B2 — İnce Ayar", args.output / "validation_confusion_matrices.png")

    pd.DataFrame(
        [
            {
                "seed": r["seed"],
                "pretrain_epochs": r["pretrain"]["epochs_run"],
                "pretrain_seconds": r["pretrain_seconds"],
                "b1_epochs": r["b1"]["epochs_run"],
                "b1_validation_macro_f1": r["b1"]["validation_macro_f1"],
                "b1_validation_accuracy": r["b1"]["validation_accuracy"],
                "b1_seconds": r["b1_seconds"],
                "b2_best_epoch": r["b2"]["best_epoch"],
                "b2_epochs_run": r["b2"]["epochs_run"],
                "total_common_epochs": r["epochs_run"],
                "b2_validation_macro_f1": r["b2"]["validation_macro_f1"],
                "b2_validation_accuracy": r["b2"]["validation_accuracy"],
                "b2_seconds": r["b2_seconds"],
                "total_seconds": r["total_seconds"],
            }
            for r in results
        ]
    ).to_csv(args.output / "summary.csv", index=False)

    lines = [
        "# Model B — Ön Eğitim ve Aktarım Öğrenmesi (B1 + B2) Yerel Doğrulama Raporu",
        "",
        f"Cihaz: {device}; GPU: {environment['gpu']}; PyTorch: {environment['torch']}.",
        f"Ön eğitim (ayrı bütçe): {metadata['pretrain_rows']} maç (2008/09–2016/17), tam 50 epoch, Adam lr=0.001.",
        f"Ortak eğitim: {metadata['train_rows']} maç (2017/18–2023/24); doğrulama: {metadata['validation_rows']} maç (2024/25).",
        "",
        "## Aşama Özeti (3 Tohum: Ortalama ± Örneklem Standart Sapması, ddof=1)",
        "",
        "| Aşama | Doğrulama Macro F1 | Doğrulama Accuracy | Not |",
        "|---|---:|---:|---|",
        f"| Model B — B1 (Başlık, 5. epoch) | {b1_stats['validation_macro_f1']['mean']:.6f} ± {b1_stats['validation_macro_f1']['std']:.6f} | {b1_stats['validation_accuracy']['mean']:.6f} ± {b1_stats['validation_accuracy']['std']:.6f} | Gövde ve embedding dondurulmuş (51 eğitilebilir parametre) |",
        f"| Model B — B2 (İnce Ayar, en iyi epoch) | {b2_stats['validation_macro_f1']['mean']:.6f} ± {b2_stats['validation_macro_f1']['std']:.6f} | {b2_stats['validation_accuracy']['mean']:.6f} ± {b2_stats['validation_accuracy']['std']:.6f} | Tüm katmanlar açık, lr=0.0001, sabır=10 |",
        "",
        f"Doğrulama Macro F1 ortalamasına göre nihai test için seçilen aşama: **{selected_stage}**.",
        "",
        "## Tohum Bazlı Sonuçlar",
        "",
        "| Seed | Ön Eğitim (ep / sn) | B1 Val F1 | B1 Val Acc | B1 Süre (sn) | B2 En İyi Ep | B2 Gerçekleşen Ep | B2 Val F1 | B2 Val Acc | B2 Süre (sn) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['seed']} | {r['pretrain']['epochs_run']} / {r['pretrain_seconds']:.2f} | "
            f"{r['b1']['validation_macro_f1']:.6f} | {r['b1']['validation_accuracy']:.6f} | {r['b1_seconds']:.2f} | "
            f"{r['b2']['best_epoch']} | {r['b2']['epochs_run']} | "
            f"{r['b2']['validation_macro_f1']:.6f} | {r['b2']['validation_accuracy']:.6f} | {r['b2_seconds']:.2f} |"
        )
    lines += [
        "",
        "## Parametre Sayıları ve Aktarım Özeti",
        "",
        f"- Ön eğitim modeli parametreleri: {results[0]['pretrain']['parameters']}.",
        f"- B1 (başlık) parametreleri: {results[0]['b1']['parameters']}.",
        f"- B2 (ince ayar) parametreleri: {results[0]['b2']['parameters']}.",
        f"- Ön eğitim sözlüğü: {metadata['pretrain_known_teams']} takım; ortak eğitim sözlüğü: {metadata['known_teams']} takım.",
        f"- Embedding aktarılan eşleşen takım sayısı: {len(metadata['matched_teams'])}; ortak eğitimde yeni (rastgele başlatılan) takım sayısı: {len(metadata['unmatched_train_teams'])} ({metadata['unmatched_train_teams']}).",
        f"- Doğrulamada bilinmeyen takımlar (sabit UNK=[0,0,0,0]): {metadata['validation_unknown_teams']}.",
        "",
        "## Denetim Notları",
        "",
        "- Gövde katmanları (`mlp.0`, `mlp.2`) ve yalnızca eşleşen takım embedding satırları 50. ön eğitim epoch'undan aktarıldı; çıkış katmanı (`mlp.4`) ve eşleşmeyen takımlar sıfırdan başlatıldı.",
        "- B1 aşamasında dondurulmuş tüm ağırlıkların değişmediği çalışma zamanında doğrulandı; B2 aşaması B1'in 5. epoch ağırlıklarından yeni Adam(lr=0.0001) ile devam etti.",
        "- En iyi B2 checkpoint'i doğrulama Macro F1'e göre seçildi (eşitlikte ilk epoch korundu) ve yeniden yüklenerek doğrulandı.",
        "- Süreler epoch döngüsünü, değerlendirmeleri ve checkpoint/CSV yazımını kapsar; grafik üretimini kapsamaz.",
        "- 2025/26 test kümesi eğitim, ölçekleme, erken durdurma veya model seçiminde kullanılmadı ve değerlendirilmedi (`test_evaluated: false`).",
    ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "B1": b1_stats,
                "B2": b2_stats,
                "selected_stage_for_final_test": selected_stage,
                "test_evaluated": False,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
