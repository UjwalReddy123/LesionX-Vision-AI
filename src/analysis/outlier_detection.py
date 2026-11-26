"""Patient-local k-NN outlier detection."""
import numpy as np
from sklearn.metrics.pairwise import cosine_distances


def patient_knn_outliers(embeddings, lesion_ids=None, k=5):
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("embeddings must be [lesion, dimension]")
    n = len(x)
    ids = list(lesion_ids) if lesion_ids is not None else list(range(n))
    if len(ids) != n:
        raise ValueError("lesion_ids length mismatch")
    if k < 1:
        raise ValueError("k must be positive")
    if n == 0:
        return []
    if n == 1:
        return [{"lesion_id": ids[0], "outlier_score": 0.0, "rank": 1,
                 "neighbors": [], "status": "single lesion; no within-patient comparison"}]
    distances = cosine_distances(x)
    output = []
    for i in range(n):
        peers = [j for j in range(n) if j != i]
        nearest = np.argsort(distances[i, peers])[:min(k, n - 1)]
        chosen = [peers[j] for j in nearest]
        output.append({"lesion_id": ids[i],
                       "outlier_score": float(distances[i, chosen].mean()),
                       "rank": None,
                       "neighbors": [ids[j] for j in chosen],
                       "status": "exploratory morphological/embedding difference, not malignancy probability"})
    for rank, index in enumerate(sorted(range(n), key=lambda i: output[i]["outlier_score"], reverse=True), 1):
        output[index]["rank"] = rank
    return output
