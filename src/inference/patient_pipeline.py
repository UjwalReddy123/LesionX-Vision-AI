"""Reusable patient inference pipeline."""
from __future__ import annotations
import torch
from src.analysis.outlier_detection import patient_knn_outliers


class PatientInferencePipeline:
    def __init__(self, lesion_model, device=None, outlier_k=5, k=None):
        self.model = lesion_model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.outlier_k = int(outlier_k if k is None else k)

    @torch.inference_mode()
    def analyze(self, image_tensors, lesion_ids, metadata=None):
        if len(image_tensors) != len(lesion_ids):
            raise ValueError("Each lesion image requires one lesion id")
        if len(image_tensors) == 0:
            raise ValueError("At least one lesion is required")
        images = torch.stack(image_tensors).to(self.device)
        logits, embeddings = self.model(images, return_embedding=True)
        probabilities = torch.sigmoid(logits.squeeze(-1)) if logits.shape[-1] == 1 else torch.softmax(logits, dim=-1)
        probs = probabilities.detach().cpu().numpy()
        embeds = embeddings.detach().cpu().numpy()
        outliers = patient_knn_outliers(embeds, lesion_ids, k=self.outlier_k)
        return {
            "lesions": [{"lesion_id": str(lid),
                         "probability": probs[i].tolist() if getattr(probs[i], "tolist", None) else float(probs[i]),
                         "embedding": embeds[i].tolist()} for i, lid in enumerate(lesion_ids)],
            "within_patient_outliers": outliers,
            "patient_risk_status": "Unavailable: no validated patient-level model or genuine patient-level ground truth",
            "metadata_provided": metadata is not None,
        }
