"""Model A: shared four-dimensional team embedding and 20 -> 32 -> 16 -> 3 MLP."""
import torch
from torch import nn
from torch.nn import functional as F


class ModelA(nn.Module):
    def __init__(self, known_teams):
        super().__init__()
        # UNK is a buffer, not a trainable padding row: exactly four constants.
        self.register_buffer("unk", torch.zeros(1, 4))
        self.embedding = nn.Embedding(known_teams, 4)
        self.mlp = nn.Sequential(nn.Linear(20, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 3))

    def team_vectors(self, ids):
        return F.embedding(ids, torch.cat((self.unk, self.embedding.weight), dim=0))

    def forward(self, numeric, home, away):
        return self.mlp(torch.cat((numeric, self.team_vectors(home), self.team_vectors(away)), dim=1))

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "mlp": sum(p.numel() for p in self.mlp.parameters()),
                "embedding": self.embedding.weight.numel(), "fixed_unk_values": self.unk.numel()}
