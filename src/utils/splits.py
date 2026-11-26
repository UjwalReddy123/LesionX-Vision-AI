"""Leakage-aware grouped split utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def patient_disjoint_split(frame: pd.DataFrame, patient_col: str, train_fraction: float = .70,
                           val_fraction: float = .15, seed: int = 42) -> pd.DataFrame:
    if patient_col not in frame or frame[patient_col].isna().any():
        raise ValueError("A complete patient identifier column is required")
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Fractions must be positive and sum to less than one")
    idx = np.arange(len(frame)); groups = frame[patient_col].to_numpy()
    first = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_idx, remain_idx = next(first.split(idx, groups=groups))
    val_relative = val_fraction / (1.0 - train_fraction)
    second = GroupShuffleSplit(n_splits=1, train_size=val_relative, random_state=seed + 1)
    rel_val, rel_test = next(second.split(remain_idx, groups=groups[remain_idx]))
    val_idx, test_idx = remain_idx[rel_val], remain_idx[rel_test]
    result = frame.copy(); result["split"] = ""
    result.iloc[train_idx, result.columns.get_loc("split")] = "train"
    result.iloc[val_idx, result.columns.get_loc("split")] = "validation"
    result.iloc[test_idx, result.columns.get_loc("split")] = "test"
    assert_patient_disjoint(result, patient_col)
    return result

def assert_patient_disjoint(frame: pd.DataFrame, patient_col: str, split_col: str = "split") -> None:
    counts = frame.groupby(patient_col, dropna=False)[split_col].nunique()
    leaked = counts[counts > 1]
    if not leaked.empty:
        raise ValueError(f"Patient leakage detected for {len(leaked)} patients")
