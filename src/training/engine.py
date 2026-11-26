"""Reusable supervised training and validation loops.

These helpers operate on already-audited loaders and do not infer labels or
patient-level outcomes from image-level data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import nn


def _model_input(batch: dict, device: torch.device):
    if "image" not in batch:
        raise KeyError("Each batch must contain an 'image' tensor")
    images = batch["image"].to(device, non_blocking=True)
    metadata = batch.get("metadata")
    if metadata is not None:
        metadata = metadata.to(device, non_blocking=True)
    return images, metadata


def _forward(model: nn.Module, images: torch.Tensor, metadata: torch.Tensor | None):
    if metadata is None:
        return model(images)
    return model(images, metadata)


def _logits(output):
    if isinstance(output, dict):
        if "logits" not in output:
            raise KeyError("Model dictionary output must include 'logits'")
        return output["logits"]
    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("Model returned an empty tuple/list")
        return output[0]
    return output


def train_one_epoch(model: nn.Module, loader, optimizer, loss_fn: Callable,
                    device: torch.device, scaler=None, grad_clip: float | None = None):
    model.train()
    total_loss, total_samples = 0.0, 0
    amp_enabled = device.type == "cuda"
    for batch in loader:
        if "target" not in batch:
            raise KeyError("Training batches must contain audited 'target' labels")
        images, metadata = _model_input(batch, device)
        targets = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = _logits(_forward(model, images, metadata))
            loss = loss_fn(outputs.reshape_as(targets), targets)
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        count = int(targets.shape[0]) if targets.ndim else 1
        total_loss += float(loss.detach()) * count
        total_samples += count
    if total_samples == 0:
        raise ValueError("Training loader yielded no samples")
    return total_loss / total_samples


@torch.inference_mode()
def validate(model: nn.Module, loader, loss_fn: Callable, device: torch.device):
    model.eval()
    losses, logits_all, targets_all = [], [], []
    for batch in loader:
        if "target" not in batch:
            raise KeyError("Validation batches must contain audited 'target' labels")
        images, metadata = _model_input(batch, device)
        targets = batch["target"].to(device, non_blocking=True)
        output = _logits(_forward(model, images, metadata))
        output = output.reshape_as(targets)
        loss = loss_fn(output, targets)
        losses.append(float(loss))
        logits_all.append(output.detach().cpu())
        targets_all.append(targets.detach().cpu())
    if not losses:
        raise ValueError("Validation loader yielded no samples")
    return sum(losses) / len(losses), torch.cat(logits_all), torch.cat(targets_all)


def save_checkpoint(path, model, optimizer=None, epoch=0, metrics=None, extra=None):
    """Atomically persist model state and minimal provenance metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "epoch": int(epoch),
               "metrics": metrics or {}, "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path
