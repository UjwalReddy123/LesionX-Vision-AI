"""Colab Drive and project path setup."""
from pathlib import Path
import os


def mount_drive_if_available():
    try:
        import google.colab
        from google.colab import drive
        drive.mount("/content/drive")
        return True
    except ImportError:
        return False


def configure_project_paths(project_root: str | Path, dataset_root: str | Path | None = None):
    project_root = Path(project_root)
    project_root.mkdir(parents=True, exist_ok=True)
    for name in ["data/raw", "data/processed", "data/metadata", "data/splits", "data/embeddings",
                 "models/checkpoints", "outputs/figures", "outputs/metrics", "outputs/reports", "outputs/logs"]:
        (project_root / name).mkdir(parents=True, exist_ok=True)
    if dataset_root:
        os.environ["LESIONX_DATASET_ROOT"] = str(dataset_root)
    os.environ["LESIONX_PROJECT_ROOT"] = str(project_root)
    return project_root
