"""Model B helpers: reuse ModelA architecture for pretraining, weight transfer, and B1/B2 stages."""
from __future__ import annotations

import torch

from model_a import ModelA

TRUNK_LAYER_INDICES = (0, 2)
HEAD_LAYER_INDEX = 4
B1_HEAD_PARAMETERS = 51


def build_model(known_teams: int) -> ModelA:
    """Create a 20 -> 32 -> 16 -> 3 MLP with shared 4D team embeddings and fixed zero UNK."""
    return ModelA(known_teams)


def transfer_pretrained_weights(
    pretrained_model: ModelA,
    target_model: ModelA,
    pretrain_vocab: dict[str, int],
    train_vocab: dict[str, int],
) -> dict:
    """Copy pretrained trunk layers and matched team embeddings into a freshly initialized target model.

    Unmatched target teams and the output head (mlp[4]) retain their fresh random initialization.
    The fixed zero UNK buffer is preserved untouched.
    """
    if pretrain_vocab.get("UNK") != 0 or train_vocab.get("UNK") != 0:
        raise ValueError("Both pretrain_vocab and train_vocab must map 'UNK' to index 0")
    if pretrained_model.embedding.num_embeddings != len(pretrain_vocab) - 1:
        raise ValueError("Pretrained model embedding rows do not match pretrain_vocab")
    if target_model.embedding.num_embeddings != len(train_vocab) - 1:
        raise ValueError("Target model embedding rows do not match train_vocab")

    matched_teams: list[str] = []
    unmatched_train_teams: list[str] = []

    with torch.no_grad():
        for idx in TRUNK_LAYER_INDICES:
            target_model.mlp[idx].weight.copy_(pretrained_model.mlp[idx].weight)
            target_model.mlp[idx].bias.copy_(pretrained_model.mlp[idx].bias)

        for team in sorted(t for t in train_vocab if t != "UNK"):
            target_idx = train_vocab[team]
            if target_idx <= 0:
                raise ValueError(f"Invalid train vocabulary index for {team}: {target_idx}")
            if team in pretrain_vocab and pretrain_vocab[team] > 0:
                src_idx = pretrain_vocab[team]
                target_model.embedding.weight[target_idx - 1].copy_(
                    pretrained_model.embedding.weight[src_idx - 1]
                )
                matched_teams.append(team)
            else:
                unmatched_train_teams.append(team)

    if torch.count_nonzero(target_model.unk).item() != 0:
        raise RuntimeError("Target model UNK buffer must remain strictly zero")

    pretrain_only_teams = sorted((set(pretrain_vocab) - {"UNK"}) - (set(train_vocab) - {"UNK"}))
    return {
        "trunk_layers_transferred": [f"mlp.{idx}" for idx in TRUNK_LAYER_INDICES],
        "head_layer_reinitialized": f"mlp.{HEAD_LAYER_INDEX}",
        "pretrain_known_teams": len(pretrain_vocab) - 1,
        "train_known_teams": len(train_vocab) - 1,
        "matched_team_count": len(matched_teams),
        "unmatched_train_team_count": len(unmatched_train_teams),
        "pretrain_only_team_count": len(pretrain_only_teams),
        "matched_teams": matched_teams,
        "unmatched_train_teams": unmatched_train_teams,
        "pretrain_only_teams": pretrain_only_teams,
    }


def freeze_for_b1(model: ModelA) -> ModelA:
    """Freeze embedding and trunk layers; keep only the 16 -> 3 output head trainable (51 params)."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.mlp[HEAD_LAYER_INDEX].parameters():
        param.requires_grad = True
    if model.parameter_counts()["trainable"] != B1_HEAD_PARAMETERS:
        raise RuntimeError(f"Expected {B1_HEAD_PARAMETERS} trainable parameters in B1")
    return model


def unfreeze_for_b2(model: ModelA) -> ModelA:
    """Unfreeze all model parameters for full B2 fine-tuning (UNK remains a fixed zero buffer)."""
    for param in model.parameters():
        param.requires_grad = True
    counts = model.parameter_counts()
    if counts["trainable"] != counts["total"]:
        raise RuntimeError("Expected all parameters to be trainable in B2")
    return model
