"""Command-line dataset audit. Writes evidence only; it does not fabricate a schema."""
import argparse
import json
from pathlib import Path

from src.data.dataset_audit import audit_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    args = parser.parse_args()
    report = audit_dataset(args.dataset_root, args.output_dir)
    print(json.dumps({key: report.get(key) for key in
                      ("root", "image_count", "readable_image_count", "corrupt_image_count",
                       "identifier_evidence", "label_evidence")}, indent=2, default=str))


if __name__ == "__main__":
    main()
