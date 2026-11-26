"""Morphological feature extraction from a dermoscopic crop."""
from pathlib import Path
import cv2
import numpy as np


def extract_morphological_features(path: str | Path) -> dict:
    """Extract exploratory contour descriptors from a supplied lesion crop."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"area": 0.0, "perimeter": 0.0, "circularity": 0.0, "aspect_ratio": 1.0}
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    circularity = float(4 * np.pi * area / (perimeter * perimeter)) if perimeter else 0.0
    return {"area": area, "perimeter": perimeter, "circularity": circularity,
            "aspect_ratio": float(w / h) if h else 1.0}
