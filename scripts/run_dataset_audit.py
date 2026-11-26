"""Audit one real dataset directory and write its report."""
import argparse
from src.data.dataset_audit import audit_dataset

parser = argparse.ArgumentParser(description="Run the LesionX dataset audit")
parser.add_argument("dataset_root")
parser.add_argument("--output", default="outputs/audit")
args = parser.parse_args()
result = audit_dataset(args.dataset_root, args.output)
print(result)
