"""Exploratory lesion prioritization with explicitly labeled unsupported claims."""

def exploratory_priority(scores, uncertainty=None, outlier_scores=None, lesion_ids=None):
    """Combine documented components; this is not a validated clinical ranking score."""
    n = len(scores)
    ids = list(lesion_ids) if lesion_ids is not None else list(range(n))
    uncertainty = uncertainty or [0.0] * n
    outlier_scores = outlier_scores or [0.0] * n
    if len(ids) != n or len(uncertainty) != n or len(outlier_scores) != n:
        raise ValueError("All prioritization components must align")
    return [{"lesion_id": ids[i], "exploratory_score": 0.6 * float(scores[i]) + 0.2 * float(uncertainty[i]) + 0.2 * float(outlier_scores[i]),
             "components": {"individual_prediction": float(scores[i]), "uncertainty": float(uncertainty[i]),
                            "patient_outlier": float(outlier_scores[i])},
             "label": "Exploratory prioritization only; no validated clinical ranking"}
            for i in range(n)]
