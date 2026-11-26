"""Ensemble and Monte Carlo uncertainty helpers."""
import torch
from torch import nn


@torch.inference_mode()
def ensemble_predict(models: list[nn.Module], inputs: torch.Tensor, binary=True):
    if not models:
        raise ValueError("At least one checkpoint model is required")
    predictions = []
    for model in models:
        model.eval()
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probability = torch.sigmoid(logits.reshape(-1)) if binary else torch.softmax(logits, dim=-1)
        predictions.append(probability)
    stack = torch.stack(predictions)
    mean = stack.mean(dim=0)
    return {"mean_probability": mean,
            "variance": stack.var(dim=0, unbiased=False),
            "minimum_probability": stack.min(dim=0).values,
            "maximum_probability": stack.max(dim=0).values}
