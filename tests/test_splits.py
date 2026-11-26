"""Synthetic split and audit regression tests."""
import pandas as pd
import pytest
from src.utils.splits import patient_disjoint_split, assert_patient_disjoint


def test_patient_disjoint_split():
    frame = pd.DataFrame({"patient": [f"p{i}" for i in range(20) for _ in range(2)],
                          "target": [0, 1] * 20})
    result = patient_disjoint_split(frame, "patient", seed=7)
    assert_patient_disjoint(result, "patient")
    assert set(result["split"]) == {"train", "validation", "test"}


def test_patient_overlap_is_detected():
    frame = pd.DataFrame({"patient": ["a", "a"], "split": ["train", "test"]})
    with pytest.raises(ValueError):
        assert_patient_disjoint(frame, "patient")
