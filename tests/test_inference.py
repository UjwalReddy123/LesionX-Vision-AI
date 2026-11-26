"""Synthetic test for end-to-end patient pipeline."""
import torch
from src.inference.patient_pipeline import PatientInferencePipeline
from torch import nn


class TinyLesion(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(3, 1)
        self.embedding = nn.Linear(3, 3)

    def forward(self, images, return_embedding=False):
        embedding = self.embedding(images)
        logits = self.output(embedding)
        return (logits, embedding) if return_embedding else logits


def test_patient_pipeline_handles_variable_count():
    model = TinyLesion()
    pipeline = PatientInferencePipeline(model, torch.device("cpu"), k=5)
    images = [torch.randn(3), torch.randn(3)]
    report = pipeline.analyze(images, ["l1", "l2"])
    assert len(report["lesions"]) == 2
