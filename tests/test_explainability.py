import pytest
import torch
from src.analysis.explainability import GradCAM
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(4, 1)

    def forward(self, x):
        return self.head(self.pool(torch.relu(self.conv(x))).flatten(1))


def test_gradcam_shape_and_normalization():
    model = TinyCNN().eval()
    image = torch.randn(1, 3, 32, 32)
    with GradCAM(model, model.conv) as cam:
        heatmap, logits = cam(image)
    assert heatmap.shape == (1, 1, 32, 32)
    assert logits.shape == (1, 1)
    assert torch.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
