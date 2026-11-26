"""Tensorboard-compatible experiment recording."""
import json
from pathlib import Path


class ExperimentLogger:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.history = {"train": [], "validation": []}

    def log(self, phase, epoch, values):
        if phase not in self.history:
            raise ValueError("phase must be train or validation")
        self.history[phase].append({"epoch": int(epoch), **values})

    def save(self, name="history.json"):
        path = self.directory / name
        path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return path
