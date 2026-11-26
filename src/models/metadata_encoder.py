"""Tabular metadata MLP encoder."""
from torch import nn

class MetadataEncoder(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden_dims=(128, 64), dropout=.2):
        super().__init__(); layers=[]; previous=input_dim
        if input_dim < 1: raise ValueError("input_dim must be positive")
        for width in hidden_dims:
            layers += [nn.Linear(previous, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            previous=width
        layers.append(nn.Linear(previous, embedding_dim))
        self.network=nn.Sequential(*layers); self.embedding_dim=embedding_dim
    def forward(self, features): return self.network(features.float())
