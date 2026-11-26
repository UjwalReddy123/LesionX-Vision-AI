"""ReportLab patient-level PDF report using supplied inference, no synthetic values."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

DISCLAIMER = "Research software output is not a diagnosis and must not replace assessment by a qualified clinician."


def generate_patient_pdf(report: dict, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [Paragraph("LesionX Vision AI — Patient Analysis", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph(f"Patient identifier: {report.get('patient_id', 'Not provided')}", styles["Normal"]))
    story.append(Paragraph(f"Analysis date: {report.get('analysis_date', 'Not provided')}", styles["Normal"]))
    story.append(Paragraph(f"Available lesions: {len(report.get('lesions', []))}", styles["Normal"]))
    rows = [["Lesion ID", "Model output", "Within-patient outlier score"]]
    outliers = {str(x.get("lesion_id")): x for x in report.get("within_patient_outliers", [])}
    for lesion in report.get("lesions", []):
        found = outliers.get(str(lesion.get("lesion_id")), {})
        rows.append([str(lesion.get("lesion_id", "Unknown")), str(lesion.get("probability", "Unavailable")),
                     str(found.get("outlier_score", "Unavailable"))])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("GRID", (0, 0), (-1, -1), .4, colors.grey)]))
    story += [Spacer(1, 12), table, Spacer(1, 12)]
    for figure in report.get("figures", []):
        path = Path(figure)
        if path.is_file():
            story += [Image(str(path), width=400, height=260), Spacer(1, 8)]
    story.append(Paragraph(f"Patient-level risk: {report.get('patient_risk_status', 'Not available')}", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(DISCLAIMER, styles["Italic"]))
    SimpleDocTemplate(str(output_path), pagesize=letter).build(story)
    return output_path
