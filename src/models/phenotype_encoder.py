"""Lesion phenotype summary vectors for patient sets."""
import numpy as np


def phenotype_summary(embeddings):
    """Return patient-set statistics that remain local to a patient's lesion collection."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected a non-empty 2-D embedding collection")
    mean = x.mean(axis=0)
    centered = x - mean
    dispersion = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    return {"mean_embedding": mean, "dispersion": dispersion,
            "count": int(len(x)), "embedding_dim": int(x.shape[1])}
