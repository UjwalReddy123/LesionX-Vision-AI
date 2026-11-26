"""Dataset discovery and metadata/image indexing."""
from pathlib import Path
import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def discover_metadata(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".parquet", ".xlsx", ".xls"})

def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv": return pd.read_csv(path)
    if path.suffix.lower() == ".parquet": return pd.read_parquet(path)
    if path.suffix.lower() in {".xlsx", ".xls"}: return pd.read_excel(path)
    raise ValueError(f"Unsupported metadata format: {path.suffix}")

def discover_images(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists(): raise FileNotFoundError(f"Dataset root not found: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                  and not any(part.startswith(".") for part in p.parts))
