"""Evaluation helpers: metrics, confusion matrix, report, plots."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from . import config as C


def compute_metrics(y_true, y_pred) -> dict:
    m = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        m[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
    return {k: float(round(v, 4)) for k, v in m.items()}


def report_text(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=C.CLASSES, digits=3, zero_division=0)


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=C.CLASSES)


def plot_confusion(cm: np.ndarray, path, title="Confusion matrix (held-out test set)") -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=C.CLASSES,
                yticklabels=C.CLASSES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
