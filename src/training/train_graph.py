"""Patient-set graph training placeholder backed by explicit dependency support."""
from src.models.gatv2_model import HAS_PYG


def graph_training_available():
    return HAS_PYG
