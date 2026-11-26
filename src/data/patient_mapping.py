"""Patient-to-lesion/image mapping helpers."""
import pandas as pd

def build_patient_lesion_mapping(frame: pd.DataFrame, patient_col: str, lesion_col: str,
                                 image_col: str | None = None) -> dict:
    required = [patient_col, lesion_col] + ([image_col] if image_col else [])
    missing = [c for c in required if c not in frame]
    if missing: raise KeyError(f"Missing columns: {missing}")
    if frame[patient_col].isna().any() or frame[lesion_col].isna().any():
        raise ValueError("Patient and lesion identifiers must be present")
    output = {}
    for (patient, lesion), rows in frame.groupby([patient_col, lesion_col], sort=False):
        images = rows[image_col].dropna().astype(str).tolist() if image_col else rows.index.tolist()
        output.setdefault(str(patient), {})[str(lesion)] = images
    return output
