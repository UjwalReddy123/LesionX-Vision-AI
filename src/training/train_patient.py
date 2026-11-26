"""Patient-set training loop gated by genuine patient labels."""
import torch


def train_patient_step(model, padded_embeddings, padding_mask, targets, optimizer, loss_fn, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(padded_embeddings.to(device), padding_mask.to(device) if padding_mask is not None else None)
    loss = loss_fn(logits, targets.to(device))
    loss.backward()
    optimizer.step()
    return float(loss.item())
