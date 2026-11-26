"""Synthetic tests for datasets and ranking metrics."""
import numpy as np
import pytest
from src.utils.metrics import ndcg_at_k


def test_ndcg_perfect_and_zero():
    relevance = np.array([3, 2, 1])
    assert ndcg_at_k(relevance, np.array([3, 2, 1]), 3) == pytest.approx(1.0)
    assert ndcg_at_k(relevance, np.array([1, 2, 3]), 3) <= 1.0
