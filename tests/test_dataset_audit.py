"""Tests for dataset auditing using temporary synthetic fixtures only."""
import json
from PIL import Image

from src.data.dataset_audit import audit_dataset


def test_audit_reports_inventory_and_corrupt_files(tmp_path):
    Image.new("RGB", (12, 9), color="red").save(tmp_path / "sample.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "metadata.csv").write_text("patient_id,lesion_id,diagnosis\np1,l1,benign\n", encoding="utf-8")
    output = tmp_path / "audit-output"
    result = audit_dataset(tmp_path, output)
    assert result["image_count"] == 2
    assert result["readable_image_count"] == 1
    assert result["corrupt_image_count"] == 1
    assert (output / "dataset_audit.json").is_file()
    saved = json.loads((output / "dataset_audit.json").read_text(encoding="utf-8"))
    assert saved["label_evidence"]
