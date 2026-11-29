"""Checks for fixed UNK, positional embeddings, and shared data consumption."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_a import ModelA
from train_model_a import FEATURES, ROOT, load_data, tensors


class ModelAChecks(unittest.TestCase):
    def test_fixed_unk_with_trainable_shared_embedding(self):
        torch.manual_seed(0)
        model = ModelA(3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = model.embedding.weight.detach().clone()
        ids = torch.tensor([0, 1, 2, 3])
        loss = model.team_vectors(ids).sum()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.equal(model.team_vectors(torch.tensor([0])), torch.zeros(1, 4)))
        self.assertFalse(torch.equal(before, model.embedding.weight))
        self.assertNotIn("unk", dict(model.named_parameters()))
        self.assertEqual(model.parameter_counts()["trainable"], 1251 + 3*4)

    def test_home_away_positions_and_batch_shapes(self):
        model = ModelA(3)
        captured = []
        handle = model.mlp[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
        numeric = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        home, away = torch.tensor([1, 0]), torch.tensor([2, 3])
        logits = model(numeric, home, away)
        handle.remove()
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue(torch.equal(captured[0][:, :12], numeric))
        self.assertTrue(torch.equal(captured[0][:, 12:16], model.team_vectors(home)))
        self.assertTrue(torch.equal(captured[0][:, 16:], model.team_vectors(away)))

    def test_actual_shared_table_values_vocabulary_and_labels(self):
        train, validation, vocab, metadata = load_data(ROOT)
        self.assertEqual(set(vocab)-{"UNK"}, set(train.HomeTeam) | set(train.AwayTeam))
        self.assertTrue(set(train.match_id).isdisjoint(validation.match_id))
        self.assertEqual((len(train), len(validation)), (2440, 342))
        dataset = tensors(train, vocab)
        np.testing.assert_array_equal(dataset.tensors[0].numpy(), train[FEATURES].to_numpy(dtype=np.float32))
        np.testing.assert_array_equal(dataset.tensors[3].numpy(), train.FTR.map({"H": 0, "D": 1, "A": 2}).to_numpy())
        self.assertEqual(vocab["UNK"], 0)
        for team in metadata["validation_unknown_teams"]:
            self.assertNotIn(team, vocab)


if __name__ == "__main__":
    unittest.main()
