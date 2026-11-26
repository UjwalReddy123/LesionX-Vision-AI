"""Lesion classifier with frozen/pretrained visual encoder support."""
from torch import nn

class LesionClassifier(nn.Module):
    def __init__(self, encoder, num_classes: int = 1, dropout: float = .2):
        super().__init__(); self.encoder = encoder; dim = encoder.embedding_dim
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(dim // 2, num_classes))
    def forward(self, images, return_embedding: bool = False):
        embedding = self.encoder(images); logits = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits
