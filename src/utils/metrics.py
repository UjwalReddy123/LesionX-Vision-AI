"""Ranking metrics for audited ranking relevance labels."""
import numpy as np


def recall_at_k(relevance, ranking, k):
    relevance = np.asarray(relevance).reshape(-1)
    ranking = np.asarray(ranking).reshape(-1)
    if k < 1 or len(relevance) != len(ranking):
        raise ValueError("Invalid ranking input")
    order = np.argsort(ranking)[::-1][:k]
    if relevance.max() <= 0:
        return 0.0
    return float(relevance[order].max() > 0)


def ndcg_at_k(relevance, ranking, k):
    relevance = np.asarray(relevance, dtype=np.float64).reshape(-1)
    ranking = np.asarray(ranking).reshape(-1)
    k = min(k, len(relevance))
    order = np.argsort(ranking)[::-1][:k]
    gains = np.where(relevance[order] > 0, 2 ** relevance[order] - 1, 0.0)
    discounts = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains / discounts))
    ideal_order = np.argsort(relevance)[::-1][:k]
    ideal_gains = np.where(relevance[ideal_order] > 0, 2 ** relevance[ideal_order] - 1, 0.0)
    ideal_dcg = float(np.sum(ideal_gains / discounts[:len(ideal_gains)]))
    return dcg / ideal_dcg if ideal_dcg else 0.0
