"""Temperature calibration and uncertainty metrics."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))

    @property
    def temperature(self):
        return self.log_temperature.exp().clamp(1e-3, 1e3)

    def forward(self, logits):
        return logits / self.temperature

    def fit(self, logits, targets, max_iter=100):
        logits = logits.detach().reshape(-1)
        targets = targets.detach().reshape(-1).float()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=.1, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self(logits), targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self


def expected_calibration_error(y_true, probabilities, bins=15):
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("Aligned non-empty arrays required")
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def brier_score(y_true, probabilities):
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("Aligned non-empty arrays required")
    return float(np.mean((p - y) ** 2))
