"""Patient-set graph construction utility for GATv2; no cross-patient edges."""
import numpy as np


def cosine_knn_edges(embeddings, k=5):
    """Construct directed similarity edges for one patient-local lesion graph."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected a non-empty 2-D embedding collection")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    normalized = x / np.clip(norms, 1e-12, None)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)
    source = []
    target = []
    for i in range(len(x)):
        if len(x) > 1:
            peers = np.argsort(similarity[i])[::-1][:min(k, len(x) - 1)]
            for j in peers:
                source.extend([i, int(j)])
                target.extend([int(j), i])
    unique = sorted(set(zip(source, target)))
    if not unique:
        return np.empty((2, 0), dtype=np.int64)
    return np.asarray(unique, dtype=np.int64).T
