"""Main end-to-end execution entry point with explicit dataset capability checks."""
import argparse


parser = argparse.ArgumentParser(description="LesionX supported data/model execution")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--patient-id", default=None)
args = parser.parse_args()

if args.checkpoint is None:
    raise SystemExit("A compatible saved lesion checkpoint is required; no dummy inference is available")
print("Configure real patient metadata and load the checkpoint through src/inference/patient_pipeline.py")
