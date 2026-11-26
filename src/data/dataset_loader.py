"""Small, auditable patient image/metadata dataset abstraction."""
from __future__ import annotations
from pathlib import Path
from typing import Callable
import pandas as np
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class LesionDataset(Dataset):
    """Index-based lesion dataset. It never joins by assumptions; callers provide audited columns."""

    def __init__(self, frame: pd.DataFrame, image_col: str, target_col: str | None = None,
                 transform: Callable | None = None, metadata_transform: Callable | None = None,
                 metadata_columns: list[str] | None = None):
        if image_col not in frame:
            raise KeyError(f"Missing image column: {image_col}")
        self.frame = frame.reset_index(drop=True)
        self.image_col = image_col
        self.target_col = target_col
        self.transform = transform
        self.metadata_transform = metadata_transform
        self.metadata_columns = metadata_columns or []

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        from PIL import Image
        path = Path(str(row[self.image_col]))
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        output = {"image": image, "index": index}
        if self.target_col:
            if self.target_col not in row or pd.isna(row[self.target_col]):
                raise ValueError(f"Missing target for row {index}")
            output["target"] = torch.tensor(float(row[self.target_col]), dtype=torch.float32)
        if self.metadata_columns:
            if self.metadata_transform is None:
                raise RuntimeError("metadata_columns require a fitted metadata_transform")
            values = np.asarray(self.metadata_transform.transform(self.frame.iloc[[index]][self.metadata_columns]), dtype=np.float32)
            output["metadata"] = torch.from_numpy(values).squeeze(0)
        return output
