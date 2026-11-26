"""Validate stable-lesion longitudinal sequences and future leakage boundaries."""
from __future__ import annotations
import pandas as pd


def prepare_longitudinal_data(frame: pd.DataFrame, lesion_col: str,
                              patient_col: str, date_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    for column in (lesion_col, patient_col, date_col):
        if column not in frame:
            raise KeyError(f"Missing longitudinal column: {column}")
    result = frame.copy()
    result["__parsed_date"] = pd.to_datetime(result[date_col], errors="coerce", utc=True)
    result = result.dropna(subset=["__parsed_date", lesion_col, patient_col])
    counts = result.groupby([patient_col, lesion_col], dropna=False)["__parsed_date"].nunique()
    valid_keys = counts[counts >= 2].index
    if len(valid_keys) == 0:
        empty = result.iloc[0:0].copy()
        return empty, pd.DataFrame({"status": ["No genuine repeated stable-lesion observations detected"]})
    keys = pd.MultiIndex.from_frame(result[[patient_col, lesion_col]])
    result = result[keys.isin(valid_keys)].copy()
    result = result.sort_values([patient_col, lesion_col, "__parsed_date"])
    report = pd.DataFrame({"stable_lesion_sequences": [len(valid_keys)],
                           "observation_rows": [len(result)]})
    return result, report
