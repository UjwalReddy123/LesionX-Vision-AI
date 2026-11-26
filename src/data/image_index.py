"""Image-path indexing helpers that avoid guessing filename conventions."""
from pathlib import Path
import pandas as pd


def resolve_image_paths(frame: pd.DataFrame, root, reference_col: str) -> pd.Series:
    if reference_col not in frame:
        raise KeyError(f"Missing image reference column: {reference_col}")
    root = Path(root).resolve()
    resolved = []
    for value in frame[reference_col]:
        if pd.isna(value) or not str(value).strip():
            resolved.append(None)
            continue
        candidate = Path(str(value))
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Image reference escapes dataset root: {value}") from exc
        resolved.append(str(candidate) if candidate.is_file() else None)
    return pd.Series(resolved, index=frame.index, name="resolved_image_path")


def attach_image_paths(frame: pd.DataFrame, root, reference_col: str, require_all=True):
    result = frame.copy()
    result["resolved_image_path"] = resolve_image_paths(result, root, reference_col)
    if require_all and result["resolved_image_path"].isna().any():
        missing = int(result["resolved_image_path"].isna().sum())
        raise FileNotFoundError(f"{missing} image references could not be resolved under dataset root")
    return result
