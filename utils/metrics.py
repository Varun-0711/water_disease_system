"""
metrics.py – Model evaluation utilities.

Functions:
    compute_classification_metrics()  : Accuracy, Precision, Recall, F1
    plot_confusion_matrix()           : Matplotlib confusion matrix heatmap
    compute_roc_auc()                 : ROC curve and AUC value
    print_metrics_table()             : Pretty-print metrics to console

Usage:
    from utils.metrics import compute_classification_metrics, plot_confusion_matrix

    metrics = compute_classification_metrics(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred, save_path="models/cm.png")
"""

import os
from typing import List, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Core Metrics Function
# ─────────────────────────────────────────────────────────────────────────────
def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[List[float]] = None,
    labels: Optional[List[str]] = None,
) -> dict:
    """
    Compute standard binary/multi-class classification metrics.

    Args:
        y_true : Ground-truth labels
        y_pred : Predicted labels
        y_prob : Predicted probabilities for positive class (optional, for AUC)
        labels : Class label names for the classification report (optional)

    Returns:
        dict with:
            accuracy, precision, recall, f1_score,
            roc_auc (if y_prob provided), classification_report (str)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc       = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    target_names = labels or ["Low/Medium", "High"]
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        zero_division=0,
    )

    result = {
        "accuracy":               round(acc,       4),
        "precision_weighted":     round(precision, 4),
        "recall_weighted":        round(recall,    4),
        "f1_score_weighted":      round(f1,        4),
        "classification_report":  report,
    }

    # ROC-AUC (binary only)
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
            result["roc_auc"] = round(auc, 4)
        except Exception:
            result["roc_auc"] = None

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Confusion Matrix Plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true:    List[int],
    y_pred:    List[int],
    labels:    Optional[List[str]] = None,
    title:     str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate and optionally save a confusion matrix heatmap.

    Args:
        y_true    : Ground-truth labels
        y_pred    : Predicted labels
        labels    : Display names for classes
        title     : Plot title
        save_path : If provided, saves PNG to this path

    Returns:
        matplotlib Figure object
    """
    cm    = confusion_matrix(y_true, y_pred)
    names = labels or [f"Class {i}" for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=names, yticklabels=names,
        linewidths=0.5, ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"✅ Confusion matrix saved → {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  ROC Curve Plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_roc_curve(
    y_true:    List[int],
    y_prob:    List[float],
    title:     str = "ROC Curve",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot and optionally save an ROC curve with AUC annotation.

    Args:
        y_true    : Ground-truth binary labels (0/1)
        y_prob    : Predicted probabilities for positive class
        title     : Plot title
        save_path : Save PNG to this path if provided

    Returns:
        matplotlib Figure object
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc         = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2980b9", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1, label="Random Baseline")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"✅ ROC curve saved → {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Pretty Print
# ─────────────────────────────────────────────────────────────────────────────
def print_metrics_table(metrics: dict) -> None:
    """
    Print evaluation metrics in a formatted table.

    Args:
        metrics : Dict returned by compute_classification_metrics()
    """
    print("\n" + "=" * 48)
    print("  MODEL EVALUATION METRICS")
    print("=" * 48)
    for key, val in metrics.items():
        if key == "classification_report":
            print(f"\n{val}")
        else:
            print(f"  {key:<28} : {val}")
    print("=" * 48 + "\n")
