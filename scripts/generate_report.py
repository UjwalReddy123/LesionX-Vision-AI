"""Generate a PDF from a JSON report payload; no fabricated inference data."""
import argparse
import json
from src.reporting.pdf_generator import generate_patient_pdf

parser = argparse.ArgumentParser()
parser.add_argument("report_json")
parser.add_argument("--output", default="outputs/reports/patient_report.pdf")
args = parser.parse_args()
report = json.loads(open(args.report_json, encoding="utf-8").read())
generate_patient_pdf(report, args.output)
print(args.output)
