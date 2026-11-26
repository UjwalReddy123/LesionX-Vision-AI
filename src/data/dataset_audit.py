"""Dataset audit that reports evidence rather than assuming SLICE-3D structure."""
from pathlib import Path
import json
import pandas as pd
from PIL import Image, UnidentifiedImageError
from .dataset_loader import discover_images, discover_metadata, read_table

def _find_column(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    return next((lookup[c.lower()] for c in candidates if c.lower() in lookup), None)

def audit_dataset(root: str | Path, output_dir: str | Path | None = None,
                  patient_candidates=None, lesion_candidates=None, date_candidates=None,
                  image_id_candidates=None, label_candidates=None) -> dict:
    root = Path(root)
    if not root.is_dir(): raise FileNotFoundError(f"Dataset directory not found: {root}")
    patient_candidates = patient_candidates or ["patient_id", "patient", "subject_id", "subject"]
    lesion_candidates = lesion_candidates or ["lesion_id", "lesion", "skin_lesion_id"]
    date_candidates = date_candidates or ["visit_date", "date", "acquisition_date", "timestamp"]
    image_id_candidates = image_id_candidates or ["image_id", "filename", "file_name", "image", "path"]
    label_candidates = label_candidates or ["diagnosis", "diagnosis_label", "target", "label"]
    images, tables = discover_images(root), discover_metadata(root)
    table_info, combined = [], []
    for path in tables:
        try:
            df = read_table(path); combined.append(df)
            table_info.append({"path": str(path.relative_to(root)), "rows": len(df),
                               "columns": list(map(str, df.columns)),
                               "missing_by_column": {str(k): int(v) for k, v in df.isna().sum().items()}})
        except Exception as exc:
            table_info.append({"path": str(path.relative_to(root)), "error": str(exc)})
    readable, corrupt = [], []
    for path in images:
        try:
            with Image.open(path) as im:
                readable.append({"path": str(path.relative_to(root)), "width": im.width, "height": im.height,
                                 "format": im.format, "mode": im.mode})
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            corrupt.append({"path": str(path.relative_to(root)), "error": str(exc)})
    summary = {"root": str(root), "image_count": len(images), "readable_image_count": len(readable),
               "corrupt_image_count": len(corrupt), "metadata_files": table_info,
               "identifier_evidence": [], "label_evidence": [],
               "repeated_observation_evidence": "Not established by file presence alone."}
    if readable:
        summary["image_dimensions"] = pd.DataFrame(readable)[["width", "height"]].describe().to_dict()
    for df in combined:
        pcol = _find_column(df.columns, patient_candidates); lcol = _find_column(df.columns, lesion_candidates)
        dcol = _find_column(df.columns, date_candidates); icol = _find_column(df.columns, image_id_candidates)
        ycol = _find_column(df.columns, label_candidates)
        if pcol: summary["identifier_evidence"].append({"patient_column": str(pcol), "unique_nonmissing_patients": int(df[pcol].nunique(dropna=True))})
        if lcol: summary["identifier_evidence"].append({"lesion_column": str(lcol), "unique_nonmissing_lesions": int(df[lcol].nunique(dropna=True))})
        if dcol: summary["identifier_evidence"].append({"date_column": str(dcol), "parseable_dates": int(pd.to_datetime(df[dcol], errors="coerce").notna().sum())})
        if icol: summary["identifier_evidence"].append({"image_reference_column": str(icol), "nonmissing": int(df[icol].notna().sum())})
        if ycol: summary["label_evidence"].append({"candidate_column": str(ycol), "unique_values": [str(v) for v in df[ycol].dropna().unique()[:100]],
                                                   "counts": {str(k): int(v) for k, v in df[ycol].value_counts(dropna=False).items()}})
    if output_dir:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        (out / "dataset_audit.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        pd.DataFrame(readable).to_csv(out / "image_inventory.csv", index=False)
        pd.DataFrame(corrupt).to_csv(out / "corrupt_images.csv", index=False)
    return summary
