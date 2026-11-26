"""Gated visual and metadata fusion."""
import torch
from torch import nn

class GatedFusion(nn.Module):
    def __init__(self, visual_dim: int, metadata_dim: int, output_dim: int = 256, dropout: float = .2):
        super().__init__()
        if min(visual_dim, metadata_dim, output_dim) < 1:
            raise ValueError("Dimensions must be positive")
        self.visual = nn.Linear(visual_dim, output_dim)
        self.metadata = nn.Linear(metadata_dim, output_dim)
        self.gate = nn.Sequential(nn.Linear(2 * output_dim, output_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_dim = output_dim

    def forward(self, visual, metadata, metadata_available=None, return_gate=False):
        if visual.shape[0] != metadata.shape[0]:
            raise ValueError("Modalities must share batch size")
        v, m = self.visual(visual), self.metadata(metadata)
        gate = self.gate(torch.cat([v, m], dim=-1))
        if metadata_available is not None:
            available = metadata_available.to(device=gate.device, dtype=torch.bool).reshape(-1, 1)
            if available.shape[0] != gate.shape[0]:
                raise ValueError("metadata_available must have one value per sample")
            # Missing metadata must not become an artificial modality; use visual projection only.
            gate = torch.where(available, gate, torch.ones_like(gate))
        fused = self.dropout(self.norm(gate * v + (1 - gate) * m))
        return (fused, gate) if return_gate else fused
