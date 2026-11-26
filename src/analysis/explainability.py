"""LesionX Explainability Engine: Grad-CAM and perturbation analysis."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Generate qualitative Grad-CAM maps for an explicitly identified convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        if target_layer is None:
            target_layer = next((m for m in reversed(list(model.modules()))
                                 if isinstance(m, (nn.Conv2d, nn.Conv3d))), None)
        if target_layer is None:
            raise ValueError("No convolutional layer found; provide target_layer explicitly")
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image: torch.Tensor, class_index: int | None = None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if logits.ndim == 1:
            score = logits.sum()
        elif logits.shape[-1] == 1:
            score = logits[:, 0].sum()
        else:
            score = logits[:, class_index].sum() if class_index is not None else logits.max(1).values.sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam -= cam.amin(dim=(2, 3), keepdim=True)
        cam /= cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        return cam.detach(), logits.detach()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def overlay_heatmap(rgb_image, heatmap, alpha: float = 0.4):
    """Overlay a normalized heatmap. It is visualization only, not diagnostic proof."""
    import cv2
    image = np.asarray(rgb_image).astype(np.uint8)
    hm = np.asarray(heatmap).squeeze()
    hm = cv2.resize(hm, (image.shape[1], image.shape[0]))
    color = cv2.applyColorMap(np.uint8(np.clip(hm, 0, 1) * 255), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * image + alpha * color, 0, 255).astype(np.uint8)


@torch.no_grad()
def metadata_perturbation(model, visual: torch.Tensor, metadata: torch.Tensor,
                         baseline: torch.Tensor, feature_names: list[str] | None = None,
                         occlusion_mode: str = "baseline") -> list[dict]:
    """Custom perturbation/occlusion feature contribution analysis."""
    if occlusion_mode not in {"baseline", "zero"}:
        raise ValueError("occlusion_mode must be 'baseline' or 'zero'")
    if metadata.ndim != 2:
        raise ValueError("metadata must be [batch, features]")
    baseline = torch.as_tensor(baseline, device=metadata.device, dtype=metadata.dtype).reshape(1, -1)
    if baseline.shape[1] != metadata.shape[1]:
        raise ValueError("Baseline and metadata widths differ")
    names = feature_names or [f"feature_{i}" for i in range(metadata.shape[1])]
    if len(names) != metadata.shape[1]:
        raise ValueError("feature_names width differs from metadata")

    base = model(visual, metadata)
    if isinstance(base, (tuple, list)):
        base = base[0]
    base_prob = torch.sigmoid(base).mean(0) if base.shape[-1] == 1 else torch.softmax(base, dim=-1).mean(0)
    contributions = []
    for i, name in enumerate(names):
        changed = metadata.clone()
        changed[:, i] = 0.0 if occlusion_mode == "zero" else baseline[0, i]
        logits = model(visual, changed)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        prob = torch.sigmoid(logits).mean(0) if logits.shape[-1] == 1 else torch.softmax(logits, dim=-1).mean(0)
        difference = prob - base_prob
        contributions.append({"feature": str(name), "mean_signed_change": float(difference.mean().cpu()),
                              "mean_absolute_change": float(difference.abs().mean().cpu())})
    return sorted(contributions, key=lambda x: x["mean_absolute_change"], reverse=True)
