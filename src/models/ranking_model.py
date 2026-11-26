"""Ranking head and loss for supervised lesion ranking."""
import torch
from torch import nn


class LesionRankingHead(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.2):
        super().__init__()
        hidden = max(1, input_dim // 2)
        self.net = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, lesion_embeddings):
        return self.net(lesion_embeddings).squeeze(-1)


class PairwiseMarginRankingLoss(nn.Module):
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(self, scores: torch.Tensor, relevance: torch.Tensor):
        scores = scores.reshape(-1)
        relevance = relevance.reshape(-1)
        delta = relevance[:, None] - relevance[None, :]
        pairwise = (delta > 0)
        if not pairwise.any():
            return scores.sum() * 0.0
        i, j = torch.where(pairwise)
        return nn.functional.margin_ranking_loss(scores[i], scores[j], torch.ones_like(scores[i]), margin=self.margin)
