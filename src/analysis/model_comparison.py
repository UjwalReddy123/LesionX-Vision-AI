"""Model comparison table for supported experiments only."""
import pandas as pd


def comparison_table(experiment_metrics: dict) -> pd.DataFrame:
    """experiment_metrics: experiment name -> metric dictionary from real execution."""
    if not isinstance(experiment_metrics, dict):
        raise ValueError("experiment_metrics must be a mapping")
    return pd.DataFrame.from_dict(experiment_metrics, orient="index")
