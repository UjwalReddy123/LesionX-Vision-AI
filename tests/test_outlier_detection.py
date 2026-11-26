import numpy as np
from src.analysis.outlier_detection import patient_knn_outliers


def test_patient_outlier_rank_and_singleton():
    result = patient_knn_outliers(np.eye(3), ["a", "b", "c"], k=5)
    assert len(result) == 3
    assert sorted(r["rank"] for r in result) == [1, 2, 3]
    singleton = patient_knn_outliers(np.ones((1, 4)), ["only"])
    assert singleton[0]["outlier_score"] == 0.0
