"""Image quality audit helpers."""
from pathlib import Path
import cv2


def assess_image(path: str | Path) -> dict:
    """Return objective image-quality measurements, never clinical-quality labels."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "mean_brightness": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
    }
