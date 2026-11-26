"""Dataset audit with no guessed identifiers or labels."""
from pathlib import Path
import json
import pandas as pd
from PIL import Image, UnidentifiedImageError
from .dataset_loader import discover_images, discover_metadata, read_table


def _find_column(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def audit_dataset(root: str | Path, output_dir: str | Path | None = None,
                  patient_candidates=None, lesion_candidates=None, date_candidates=None,
                  image_id_candidates=None, label_candidates=None) -> dict:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    patient_candidates = patient_candidates or ["patient_id", "patient", "subject_id", "subject"]
    lesion_candidates = lesion_candidates or ["lesion_id", "lesion", "skin_lesion_id"]
    date_candidates = date_candidates or ["visit_date", "date", "acquisition_date", "timestamp"]
    image_id_candidates = image_id_candidates or ["image_id", "filename", "file_name", "image", "path"]
    label_candidates = label_candidates or ["diagnosis", "diagnosis_label", "target", "label"]
    images = discover_images(root)
    metadata_files = discover_metadata(root)
    table_info, combined = [], []
    for path in metadata_files:
        try:
            frame = read_table(path)
            combined.append(frame)
            table_info.append({"path": str(path.relative_to(root)), "rows": len(frame),
                               "columns": list(map(str, frame.columns)),
                               "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()}})
        except Exception as exc:
            table_info.append({"path": str(path.relative_to(root)), "error": str(exc)})
    readable, corrupt = [], []
    for path in images:
        try:
            with Image.open(path) as image:
                readable.append({"path": str(path.relative_to(root)), "width": image.width,
                                 "height": image.height, "format": image.format, "mode": image.mode})
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            corrupt.append({"path": str(path.relative_to(root)), "error": str(exc)})
    audit = {"root": str(root), "image_count": len(images), "readable_image_count": len(readable),
             "corrupt_image_count": len(corrupt), "metadata_files": table_info,
             "identifier_evidence": [], "label_evidence": [],
             "repeated_observation_evidence": "Not established by file presence alone"}
    if readable:
        audit["image_dimensions"] = pd.DataFrame(readable)[["width", "height"]].describe().to_dict()
    for frame in combined:
        pcol = _find_column(frame.columns, patient_candidates)
        lcol = _find_column(frame.columns, lesion_candidates)
        dcol = _find_column(frame.columns, date_candidates)
        icol = _find_column(frame.columns, image_id_candidates)
        ycol = _find_column(frame.columns, label_candidates)
        if pcol:
            audit["identifier_evidence"].append({"patient_column": str(pcol), "unique_nonmissing_patients": int(frame[pcol].nunique(dropna=True))})
        if lcol:
            audit["identifier_evidence"].append({"lesion_column": str(lcol), "unique_nonmissing_lesions": int(frame[lcol].nunique(dropna=True))})
        if dcol:
            audit["identifier_evidence"].append({"date_column": str(dcol), "parseable_dates": int(pd.to_datetime(frame[dcol], errors="coerce").notna().sum())})
        if icol:
            audit["identifier_evidence"].append({"image_reference_column": str(icol), "nonmissing": int(frame[icol].notna().sum())})
        if ycol:
            audit["label_evidence"].append({"candidate_column": str(ycol),
                                            "unique_values": [str(v) for v in frame[ycol].dropna().unique()[:100]],
                                            "counts": {str(k): int(v) for k, v in frame[ycol].value_counts(dropna=False).items()}})
    if output_dir:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "dataset_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        pd.DataFrame(readable).to_csv(output / "image_inventory.csv", index=False)
        pd.DataFrame(corrupt).to_csv(output / "corrupt_images.csv", index=False)
    return audit
