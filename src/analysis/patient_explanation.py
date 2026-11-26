"""Aggregate lesion, patient, and outlier explanations into a structured context."""
from .explainability import metadata_perturbation


def build_patient_context(patient_id, lesion_results, outlier_results,
                          uncertainty=None, data_warnings=None) -> dict:
    return {
        "patient_id": str(patient_id),
        "lesion_count": len(lesion_results),
        "lesion_results": lesion_results,
        "patient_specific_outliers": outlier_results,
        "uncertainty": uncertainty or {},
        "data_warnings": data_warnings or [
            "Outlier scores describe within-patient phenotypic differences, not malignancy.",
            "No patient risk or lesion ranking is validated unless genuine, audited supervision exists.",
        ],
        "summary_type": "descriptive_explanation",
    }
