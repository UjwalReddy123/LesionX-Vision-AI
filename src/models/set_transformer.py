"""Permutation-invariant Set Transformer with padding-safe induced attention."""
import torch
from torch import nn

class MAB(nn.Module):
    def __init__(self, dim, heads, ff_dim, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, key_padding_mask=None):
        attended, _ = self.attn(q, k, k, key_padding_mask=key_padding_mask, need_weights=False)
        h = self.norm1(q + self.drop(attended))
        return self.norm2(h + self.drop(self.ff(h)))

class ISAB(nn.Module):
    def __init__(self, dim, heads, ff_dim, num_inducing, dropout):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, num_inducing, dim) * .02)
        self.mab1 = MAB(dim, heads, ff_dim, dropout)
        self.mab2 = MAB(dim, heads, ff_dim, dropout)

    def forward(self, x, mask=None):
        inducing = self.inducing.expand(x.size(0), -1, -1)
        h = self.mab1(inducing, x, key_padding_mask=mask)
        output = self.mab2(x, h)
        if mask is not None:
            output = output.masked_fill(mask.unsqueeze(-1), 0.0)
        return output

class SetTransformer(nn.Module):
    """Maps padded batches of unordered lesion embeddings to patient representations."""
    def __init__(self, input_dim=256, num_heads=4, num_layers=2, ff_dim=512, dropout=.2,
                 num_inducing=16, output_dim=None):
        super().__init__()
        dim = input_dim if output_dim is None else output_dim
        if num_heads < 1 or dim % num_heads:
            raise ValueError("embedding dimension must be divisible by positive num_heads")
        self.input_proj = nn.Identity() if dim == input_dim else nn.Linear(input_dim, dim)
        self.blocks = nn.ModuleList([ISAB(dim, num_heads, ff_dim, num_inducing, dropout) for _ in range(num_layers)])
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.pool = MAB(dim, num_heads, ff_dim, dropout)
        self.output_dim = dim

    def forward(self, lesions, mask=None):
        if lesions.ndim != 3 or lesions.shape[1] == 0:
            raise ValueError("lesions must be [batch, lesion, features] and non-empty")
        if mask is not None:
            if mask.shape != lesions.shape[:2] or mask.dtype != torch.bool:
                raise ValueError("mask must be boolean [batch, lesion]")
            if mask.all(dim=1).any():
                raise ValueError("Each patient needs at least one unmasked lesion")
        x = self.input_proj(lesions)
        for block in self.blocks:
            x = block(x, mask)
        pooled = self.pool(self.seed.expand(x.size(0), -1, -1), x, key_padding_mask=mask)
        return pooled[:, 0, :]
