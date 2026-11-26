"""Error analysis helpers for real held-out predictions."""
import pandas as pd


def summarize_errors(records: pd.DataFrame, target_col="target", pred_col="prediction",
                     uncertainty_col=None) -> pd.DataFrame:
    required = {target_col, pred_col}
    missing = required.difference(records.columns)
    if missing:
        raise KeyError(f"Missing result columns: {sorted(missing)}")
    result = records.copy()
    result["error"] = result[target_col] != result[pred_col]
    columns = [c for c in [target_col, pred_col, uncertainty_col, "patient_id", "lesion_id", "error"]
               if c is not None and c in result.columns]
    return result[columns].loc[result["error"]].copy()
