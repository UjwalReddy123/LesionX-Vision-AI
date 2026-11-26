"""Temperature scaling and uncertainty utilities."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class TemperatureScaler(nn.Module):
    """Binary logit calibration fitted only on validation data."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(1e-3, 1e3)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 100) -> "TemperatureScaler":
        logits = logits.detach().reshape(-1)
        targets = targets.detach().reshape(-1).float()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self(logits), targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self


@torch.no_grad()
def mc_dropout_predict(model: nn.Module, inputs: torch.Tensor, passes: int = 20) -> dict:
    """Estimate stochastic prediction spread; dropout remains active for requested passes."""
    if passes < 2:
        raise ValueError("At least two MC dropout passes are required")
    was_training = model.training
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    draws = []
    for _ in range(passes):
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        draws.append(torch.sigmoid(logits.reshape(-1)) if logits.numel() == inputs.shape[0] else torch.softmax(logits, dim=-1))
    stack = torch.stack(draws)
    model.train(was_training)
    mean = stack.mean(0)
    return {"mean_probability": mean, "variance": stack.var(0, unbiased=False),
            "predictive_entropy": (-mean.clamp(1e-8, 1 - 1e-8).log() * mean.clamp(1e-8, 1)).sum(-1)}


def expected_calibration_error(y_true, probabilities, bins: int = 15) -> float:
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("y_true and probabilities must be non-empty and aligned")
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def brier_score(y_true, probabilities) -> float:
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("y_true and probabilities must be non-empty and aligned")
    return float(np.mean((p - y) ** 2))
