"""Multimodal lesion training loop for visual and metadata tensors."""
import torch


def train_multimodal_step(model, images, metadata, targets, optimizer, loss_fn, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images.to(device), metadata.to(device))
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    loss = loss_fn(logits, targets.to(device))
    loss.backward()
    optimizer.step()
    return float(loss.item())
