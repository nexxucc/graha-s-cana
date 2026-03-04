"""
Model Evaluation

Compute classification metrics and performance statistics.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, log_loss, brier_score_loss, confusion_matrix, roc_curve, auc
)


def compute_metrics(y_true, y_probs, models):
    """
    Compute classification metrics for all models.

    Parameters
    ----------
    y_true : array-like
        True labels
    y_probs : dict
        Dictionary mapping model names to probability arrays
    models : dict
        Models dictionary (for names and metadata)

    Returns
    -------
    pd.DataFrame
        Metrics table with ROC-AUC, Accuracy, Precision, Recall, F1, Log-Loss, Brier
    """
    rows = []

    for model_name, m in models.items():
        p = m["prob"]
        pr = (p > 0.5).astype(int)
        pc = np.clip(p, 1e-15, 1 - 1e-15)

        rows.append({
            "Model": f"{model_name}: {m['name']}",
            "ROC-AUC": roc_auc_score(y_true, p),
            "Accuracy": accuracy_score(y_true, pr),
            "Precision": precision_score(y_true, pr, zero_division=0),
            "Recall": recall_score(y_true, pr, zero_division=0),
            "F1": f1_score(y_true, pr, zero_division=0),
            "Log-Loss": log_loss(y_true, pc),
            "Brier": brier_score_loss(y_true, p),
        })

    metrics_df = pd.DataFrame(rows).set_index("Model")
    return metrics_df


def compute_confusion_matrices(y_true, models):
    """
    Compute confusion matrices for all models.

    Parameters
    ----------
    y_true : array-like
        True labels
    models : dict
        Models dictionary

    Returns
    -------
    dict
        Confusion matrices by model name
    """
    cms = {}

    for model_name, m in models.items():
        p = m["prob"]
        pred = (p > 0.5).astype(int)
        cm = confusion_matrix(y_true, pred)
        cms[model_name] = cm

    return cms


def compute_roc_curves(y_true, models):
    """
    Compute ROC curves for all models.

    Parameters
    ----------
    y_true : array-like
        True labels
    models : dict
        Models dictionary

    Returns
    -------
    dict
        Dictionary with (fpr, tpr, auc) for each model
    """
    roc_data = {}

    for model_name, m in models.items():
        fpr, tpr, _ = roc_curve(y_true, m["prob"])
        auc_score = auc(fpr, tpr)
        roc_data[model_name] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc_score,
        }

    return roc_data
