"""Grouped patient-disjoint splitting utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def patient_disjoint_split(frame: pd.DataFrame, patient_col: str,
                           train_fraction=.70, val_fraction=.15, seed=42) -> pd.DataFrame:
    if patient_col not in frame:
        raise KeyError(f"Missing patient column: {patient_col}")
    if frame[patient_col].isna().any():
        raise ValueError("Patient identifiers must be complete")
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Invalid split fractions")
    if frame[patient_col].nunique() < 3:
        raise ValueError("At least three unique patients are required")
    index = np.arange(len(frame))
    groups = frame[patient_col].to_numpy()
    train_splitter = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_idx, remaining_idx = next(train_splitter.split(index, groups=groups))
    val_relative = val_fraction / (1.0 - train_fraction)
    val_splitter = GroupShuffleSplit(n_splits=1, train_size=val_relative, random_state=seed + 1)
    rel_val, rel_test = next(val_splitter.split(remaining_idx, groups=groups[remaining_idx]))
    val_idx = remaining_idx[rel_val]
    test_idx = remaining_idx[rel_test]
    result = frame.copy()
    result["split"] = ""
    result.iloc[train_idx, result.columns.get_loc("split")] = "train"
    result.iloc[val_idx, result.columns.get_loc("split")] = "validation"
    result.iloc[test_idx, result.columns.get_loc("split")] = "test"
    assert_patient_disjoint(result, patient_col)
    return result


def assert_patient_disjoint(frame: pd.DataFrame, patient_col: str, split_col="split"):
    if split_col not in frame:
        raise KeyError(f"Missing split column: {split_col}")
    unique_split_counts = frame.groupby(patient_col, dropna=False)[split_col].nunique()
    leaked = unique_split_counts[unique_split_counts > 1]
    if len(leaked):
        raise ValueError(f"Patient leakage detected for {len(leaked)} patients")
