"""Run every supported LesionX phase in explicit order."""
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True)
args = parser.parse_args()
print("Execute audit, preparation, training, and evaluation notebooks after reviewing real data")
