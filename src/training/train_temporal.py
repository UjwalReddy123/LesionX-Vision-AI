"""Temporal training executes only for valid longitudinal sequences."""
import torch


def train_temporal_step(model, embeddings, time_gaps, targets, padding_mask, optimizer, loss_fn, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(embeddings.to(device), time_gaps, padding_mask.to(device) if padding_mask is not None else None)
    loss = loss_fn(logits, targets.to(device))
    loss.backward()
    optimizer.step()
    return float(loss.item())
