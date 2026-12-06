"""
CardioAI - Clinical Evaluation Metrics Suite
============================================
Computes medically vital diagnostic performance metrics:
Sensitivity (Recall of positive MI), Specificity (True Negative Rate),
Precision (PPV), F1-score, ROC-AUC, PR-AUC, and Confusion Matrix breakdown.
"""

from typing import Any, Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes rigorous clinical evaluation metrics for binary classification.
    Target: 1 = Myocardial Infarction (MI), 0 = Non-MI / NORM.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # Extract TN, FP, FN, TP safely
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0  # Recall (True Positive Rate)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0  # True Negative Rate
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    roc_auc = None
    pr_auc = None

    if y_prob is not None:
        try:
            # Handle probability format (binary probability of class 1)
            prob_class_1 = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            if len(np.unique(y_true)) > 1:
                roc_auc = float(roc_auc_score(y_true, prob_class_1))
                pr_auc = float(average_precision_score(y_true, prob_class_1))
        except Exception:
            roc_auc = None
            pr_auc = None

    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
        },
        "sample_counts": {
            "total": len(y_true),
            "actual_mi": int(np.sum(y_true == 1)),
            "actual_non_mi": int(np.sum(y_true == 0)),
        },
    }


def print_clinical_report(
    metrics: Dict[str, Any],
    title: str = "CardioAI Clinical Evaluation Report",
    positive_label: str = "MI",
) -> None:
    """Prints a structured clinical diagnostic performance summary."""
    print("\n" + "=" * 65)
    print(f" {title.upper()}")
    print("=" * 65)

    sc = metrics["sample_counts"]
    print(
        f"Total Evaluated Records: {sc['total']} "
        f"({positive_label}: {sc['actual_mi']}, Non-{positive_label}: {sc['actual_non_mi']})"
    )
    print("-" * 65)

    print(f"[*] Sensitivity ({positive_label} Recall)   : {metrics['sensitivity'] * 100:.2f}%  (Detecting positive {positive_label} cases)")
    print(f"[*] Specificity (Negative TNR) : {metrics['specificity'] * 100:.2f}%  (Preventing false alarms)")
    print(f"[*] Precision (PPV)            : {metrics['precision'] * 100:.2f}%")
    print(f"[*] F1-Score                   : {metrics['f1_score']:.4f}")
    print(f"[*] Overall Accuracy           : {metrics['accuracy'] * 100:.2f}%")

    if metrics.get("roc_auc") is not None:
        print(f"[*] ROC-AUC Score              : {metrics['roc_auc']:.4f}")
    if metrics.get("pr_auc") is not None:
        print(f"[*] PR-AUC Score               : {metrics['pr_auc']:.4f}")

    cm = metrics["confusion_matrix"]
    print("\n--- Diagnostic Confusion Matrix ---")
    print(f"  True Positives (Correct {positive_label:<4}) : {cm['true_positives']:<5} | False Positives (False Alarm) : {cm['false_positives']}")
    print(f"  False Negatives (Missed {positive_label:<4}) : {cm['false_negatives']:<5} | True Negatives (Correct Neg)  : {cm['true_negatives']}")
    print("=" * 65)
