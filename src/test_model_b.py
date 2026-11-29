"""Unit checks for Model B weight transfer, B1 freezing, B2 unfreezing, and shared data."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_a import ModelA
from model_b import (
    B1_HEAD_PARAMETERS,
    HEAD_LAYER_INDEX,
    TRUNK_LAYER_INDICES,
    build_model,
    freeze_for_b1,
    transfer_pretrained_weights,
    unfreeze_for_b2,
)
from train_model_b import FEATURES, ROOT, load_data, tensors


class ModelBChecks(unittest.TestCase):
    def _make_pretrained_and_target(self):
        pretrain_vocab = {"UNK": 0, "Alpha": 1, "Beta": 2, "OldOnly": 3}
        train_vocab = {"UNK": 0, "Beta": 1, "Alpha": 2, "NewOnly": 3}

        torch.manual_seed(11)
        pretrained = build_model(len(pretrain_vocab) - 1)
        with torch.no_grad():
            pretrained.embedding.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 2.0, 3.0, 4.0],      # Alpha (pretrain idx 1)
                        [5.0, 6.0, 7.0, 8.0],      # Beta (pretrain idx 2)
                        [9.0, 10.0, 11.0, 12.0],   # OldOnly (pretrain idx 3)
                    ]
                )
            )
            pretrained.mlp[0].bias.add_(0.5)
            pretrained.mlp[2].bias.add_(0.5)
            pretrained.mlp[4].weight.fill_(7.77)
            pretrained.mlp[4].bias.fill_(-3.33)

        torch.manual_seed(29)
        target = build_model(len(train_vocab) - 1)
        return pretrained, target, pretrain_vocab, train_vocab

    def test_reuses_model_a_architecture(self):
        model = build_model(5)
        self.assertIsInstance(model, ModelA)
        self.assertEqual(model.parameter_counts()["mlp"], 1251)
        self.assertEqual(model.parameter_counts()["trainable"], 1251 + 5 * 4)

    def test_trunk_transfer_matched_embeddings_and_fresh_head(self):
        pretrained, target, pretrain_vocab, train_vocab = self._make_pretrained_and_target()
        initial_target_emb = target.embedding.weight.detach().clone()
        initial_target_head_w = target.mlp[HEAD_LAYER_INDEX].weight.detach().clone()
        initial_target_head_b = target.mlp[HEAD_LAYER_INDEX].bias.detach().clone()

        info = transfer_pretrained_weights(pretrained, target, pretrain_vocab, train_vocab)

        # Trunk layers (mlp.0, mlp.2) transferred verbatim
        for idx in TRUNK_LAYER_INDICES:
            self.assertTrue(torch.equal(target.mlp[idx].weight, pretrained.mlp[idx].weight))
            self.assertTrue(torch.equal(target.mlp[idx].bias, pretrained.mlp[idx].bias))

        # Matched teams transferred by name even when vocabulary indices differ
        self.assertTrue(
            torch.equal(
                target.embedding.weight[train_vocab["Alpha"] - 1],
                pretrained.embedding.weight[pretrain_vocab["Alpha"] - 1],
            )
        )
        self.assertTrue(
            torch.equal(
                target.embedding.weight[train_vocab["Beta"] - 1],
                pretrained.embedding.weight[pretrain_vocab["Beta"] - 1],
            )
        )

        # Unmatched new team keeps its fresh random initialization
        new_row = train_vocab["NewOnly"] - 1
        self.assertTrue(torch.equal(target.embedding.weight[new_row], initial_target_emb[new_row]))
        for src_row in range(pretrained.embedding.num_embeddings):
            self.assertFalse(
                torch.equal(target.embedding.weight[new_row], pretrained.embedding.weight[src_row])
            )

        # Output head (mlp.4) starts from scratch, NOT copied from pretrained head
        self.assertTrue(torch.equal(target.mlp[HEAD_LAYER_INDEX].weight, initial_target_head_w))
        self.assertTrue(torch.equal(target.mlp[HEAD_LAYER_INDEX].bias, initial_target_head_b))
        self.assertFalse(
            torch.equal(target.mlp[HEAD_LAYER_INDEX].weight, pretrained.mlp[HEAD_LAYER_INDEX].weight)
        )
        self.assertFalse(
            torch.equal(target.mlp[HEAD_LAYER_INDEX].bias, pretrained.mlp[HEAD_LAYER_INDEX].bias)
        )

        # Fixed zero UNK preserved
        self.assertTrue(torch.equal(target.team_vectors(torch.tensor([0])), torch.zeros(1, 4)))
        self.assertEqual(info["matched_teams"], ["Alpha", "Beta"])
        self.assertEqual(info["unmatched_train_teams"], ["NewOnly"])
        self.assertEqual(info["pretrain_only_teams"], ["OldOnly"])

    def test_b1_only_output_head_receives_gradients_and_updates(self):
        pretrained, target, pretrain_vocab, train_vocab = self._make_pretrained_and_target()
        transfer_pretrained_weights(pretrained, target, pretrain_vocab, train_vocab)
        freeze_for_b1(target)

        self.assertEqual(target.parameter_counts()["trainable"], B1_HEAD_PARAMETERS)
        for name, param in target.named_parameters():
            if name.startswith(f"mlp.{HEAD_LAYER_INDEX}."):
                self.assertTrue(param.requires_grad, f"{name} should be trainable in B1")
            else:
                self.assertFalse(param.requires_grad, f"{name} should be frozen in B1")

        before = {name: p.detach().clone() for name, p in target.named_parameters()}
        optimizer = torch.optim.Adam([p for p in target.parameters() if p.requires_grad], lr=0.001)
        numeric = torch.randn(4, 12)
        home = torch.tensor([1, 2, 3, 0])
        away = torch.tensor([2, 3, 1, 2])
        y = torch.tensor([0, 1, 2, 0])

        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(target(numeric, home, away), y)
        loss.backward()

        for name, param in target.named_parameters():
            if name.startswith(f"mlp.{HEAD_LAYER_INDEX}."):
                self.assertIsNotNone(param.grad, f"{name} must receive gradients in B1")
                self.assertGreater(param.grad.abs().sum().item(), 0.0)
            else:
                self.assertIsNone(param.grad, f"Frozen parameter {name} must not receive gradients in B1")

        optimizer.step()
        for name, param in target.named_parameters():
            if name.startswith(f"mlp.{HEAD_LAYER_INDEX}."):
                self.assertFalse(torch.equal(param.detach(), before[name]))
            else:
                self.assertTrue(torch.equal(param.detach(), before[name]))
        self.assertTrue(torch.equal(target.team_vectors(torch.tensor([0])), torch.zeros(1, 4)))

    def test_b2_unfreezes_all_layers_and_updates_entire_network(self):
        pretrained, target, pretrain_vocab, train_vocab = self._make_pretrained_and_target()
        transfer_pretrained_weights(pretrained, target, pretrain_vocab, train_vocab)
        freeze_for_b1(target)
        unfreeze_for_b2(target)

        counts = target.parameter_counts()
        self.assertEqual(counts["trainable"], counts["total"])
        self.assertEqual(counts["trainable"], 1251 + 3 * 4)
        for name, param in target.named_parameters():
            self.assertTrue(param.requires_grad, f"{name} should be trainable in B2")

        before = {name: p.detach().clone() for name, p in target.named_parameters()}
        optimizer = torch.optim.Adam(target.parameters(), lr=0.0001)
        torch.manual_seed(42)
        numeric = torch.randn(6, 12)
        home = torch.tensor([1, 2, 3, 1, 2, 0])
        away = torch.tensor([2, 3, 1, 3, 1, 2])
        y = torch.tensor([0, 1, 2, 1, 0, 2])

        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(target(numeric, home, away), y)
        loss.backward()

        for name, param in target.named_parameters():
            self.assertIsNotNone(param.grad, f"{name} must receive gradients in B2")
            self.assertGreater(param.grad.abs().sum().item(), 0.0)

        optimizer.step()
        for name, param in target.named_parameters():
            self.assertFalse(torch.equal(param.detach(), before[name]), f"{name} should update in B2")
        self.assertTrue(torch.equal(target.team_vectors(torch.tensor([0])), torch.zeros(1, 4)))

    def test_actual_shared_table_splits_and_vocabularies(self):
        pretrain, train, validation, pretrain_vocab, train_vocab, metadata = load_data(ROOT)
        self.assertEqual((len(pretrain), len(train), len(validation)), (2715, 2440, 342))
        self.assertEqual(set(pretrain_vocab) - {"UNK"}, set(pretrain.HomeTeam) | set(pretrain.AwayTeam))
        self.assertEqual(set(train_vocab) - {"UNK"}, set(train.HomeTeam) | set(train.AwayTeam))
        self.assertTrue(set(pretrain.match_id).isdisjoint(train.match_id))
        self.assertTrue(set(pretrain.match_id).isdisjoint(validation.match_id))
        self.assertTrue(set(train.match_id).isdisjoint(validation.match_id))
        self.assertLess(pretrain.Date.max(), train.Date.min())
        self.assertLess(train.Date.max(), validation.Date.min())
        self.assertEqual(pretrain_vocab["UNK"], 0)
        self.assertEqual(train_vocab["UNK"], 0)
        self.assertGreater(len(metadata["matched_teams"]), 0)
        self.assertGreater(len(metadata["unmatched_train_teams"]), 0)

        dataset = tensors(pretrain, pretrain_vocab)
        np.testing.assert_array_equal(dataset.tensors[0].numpy(), pretrain[FEATURES].to_numpy(dtype=np.float32))
        np.testing.assert_array_equal(dataset.tensors[3].numpy(), pretrain.FTR.map({"H": 0, "D": 1, "A": 2}).to_numpy())
        for team in metadata["validation_unknown_teams"]:
            self.assertNotIn(team, train_vocab)


if __name__ == "__main__":
    unittest.main()
