"""Patient report assembly from completed inference components."""
from datetime import datetime


def assemble_patient_report(patient_id, lesion_results, outlier_results=None,
                            patient_status=None, figures=None):
    return {
        "patient_id": str(patient_id),
        "analysis_date": datetime.now().isoformat(timespec="seconds"),
        "lesions": lesion_results,
        "within_patient_outliers": outlier_results or [],
        "patient_risk_status": patient_status or "Not available: supervised patient-level ground truth/model not verified",
        "figures": figures or [],
    }
