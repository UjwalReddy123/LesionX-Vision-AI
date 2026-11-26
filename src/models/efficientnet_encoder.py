"""EfficientNetV2-S lesion visual encoder."""
import torch
from torch import nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class EfficientNetEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 256, pretrained: bool = True, dropout: float = .2):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_v2_s(weights=weights)
        in_dim = self.backbone.classifier[-1].in_features
        self.backbone.classifier = nn.Identity()
        self.projection = nn.Sequential(nn.Linear(in_dim, embedding_dim), nn.BatchNorm1d(embedding_dim),
                                        nn.SiLU(), nn.Dropout(dropout)); self.embedding_dim = embedding_dim
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(self.backbone(images))
    def freeze_backbone(self, frozen: bool = True):
        for parameter in self.backbone.parameters(): parameter.requires_grad = not frozen
