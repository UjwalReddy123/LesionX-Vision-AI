"""Paired patient mapping and image/lesion validation."""
from __future__ import annotations
import pandas as pd


def build_patient_lesion_mapping(frame: pd.DataFrame, patient_col: str,
                                 lesion_col: str, image_col: str | None = None) -> dict:
    for column in (patient_col, lesion_col) + ((image_col,) if image_col else ()):
        if column not in frame:
            raise KeyError(f"Missing column: {column}")
    if frame[patient_col].isna().any() or frame[lesion_col].isna().any():
        raise ValueError("Patient and lesion identifiers must be complete")
    result = {}
    for (patient, lesion), rows in frame.groupby([patient_col, lesion_col], sort=False):
        refs = rows[image_col].dropna().astype(str).tolist() if image_col else rows.index.tolist()
        result.setdefault(str(patient), {})[str(lesion)] = refs
    return result
