"""End-to-end lesion trainer orchestration."""
from __future__ import annotations
import torch
from src.training.trainer import train_one_epoch, validate
from src.training.losses import WeightedBinaryLoss
from src.utils.checkpoint import save_checkpoint


def train_binary_lesion_model(model, train_loader, val_loader, device, epochs=50,
                               backbone_lr=1e-5, head_lr=1e-4, weight_decay=1e-4,
                               checkpoint_path="models/checkpoints/lesion_best.pt", pos_weight=None):
    backbone_parameters = list(model.encoder.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_parameters}
    head_parameters = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_parameters, "lr": backbone_lr},
        {"params": head_parameters, "lr": head_lr},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = WeightedBinaryLoss(pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_validation = float("inf")
    history = {"train_loss": [], "validation_loss": []}

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler=scaler)
        val_loss, _, _ = validate(model, val_loader, loss_fn, device)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        if val_loss < best_validation:
            best_validation = val_loss
            save_checkpoint(checkpoint_path, model, optimizer, epoch,
                            {"validation_loss": val_loss, "level": "lesion_binary"})
        yield epoch, train_loss, val_loss, history
