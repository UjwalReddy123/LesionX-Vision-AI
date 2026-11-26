"""Classification metrics including mathematically valid binary ranking metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def classification_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)
    if y_true.size == 0 or y_true.size != y_prob.size:
        raise ValueError("Targets and probabilities must be non-empty and aligned")
    pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    output = {"accuracy": float(accuracy_score(y_true, pred)),
              "precision": float(precision_score(y_true, pred, zero_division=0)),
              "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
              "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
              "f1": float(f1_score(y_true, pred, zero_division=0)),
              "confusion_matrix": cm.tolist()}
    if np.unique(y_true).size == 2:
        output["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        output["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        output["roc_auc"] = None
        output["pr_auc"] = None
    return output
