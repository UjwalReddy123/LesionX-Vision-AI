"""Plotting helpers for ROC/PR and calibration curves."""
from pathlib import Path
import matplotlib.pyplot as plt


def save_calibration_or_curve(points_x, points_y, output_path, xlabel, ylabel,
                              title, reference_x=None, reference_y=None):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(points_x, points_y, marker="o")
    if reference_x is not None:
        ax.plot(reference_x, reference_y, linestyle="--", color="gray")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
