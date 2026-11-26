"""Synthetic test for PDF generation."""
from pathlib import Path
from src.reporting.pdf_generator import generate_patient_pdf


def test_pdf_creates_file(tmp_path):
    report = {"patient_id": "test-patient", "lesions": [{"lesion_id": "l1", "probability": 0.4}],
              "within_patient_outliers": [], "analysis_date": "test-date"}
    path = generate_patient_pdf(report, tmp_path / "report.pdf")
    assert isinstance(path, Path) and path.exists() and path.stat().st_size > 0
