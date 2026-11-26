"""Main evaluation entry point; requires real held-out arrays."""
from src.utils.metrics import classification_metrics


def evaluate_binary_predictions(y_true, probabilities, threshold=0.5):
    return classification_metrics(y_true, probabilities, threshold=threshold)
