"""Atomic checkpoint save/load helpers."""
from pathlib import Path
import torch


def save_checkpoint(path, model, optimizer=None, epoch=None, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "epoch": epoch, "metadata": metadata or {}}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu", strict=True):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload
