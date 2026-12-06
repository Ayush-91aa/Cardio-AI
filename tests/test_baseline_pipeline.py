"""
CardioAI Test Suite: Baseline Classifier & Clinical Metrics Tests
=================================================================
Verifies clinical metrics calculation (Sensitivity, Specificity, ROC-AUC)
and end-to-end baseline model fitting and prediction.
"""

import numpy as np
import pytest

from cardioai.evaluation.metrics import compute_clinical_metrics
from cardioai.models.baseline import CardioAIBaselineClassifier


def test_compute_clinical_metrics_perfect():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.85, 0.95, 0.1, 0.2, 0.05])

    metrics = compute_clinical_metrics(y_true, y_pred, y_prob)
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_compute_clinical_metrics_with_errors():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])  # 1 TP, 1 FN, 1 FP, 1 TN

    metrics = compute_clinical_metrics(y_true, y_pred)
    assert metrics["sensitivity"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["confusion_matrix"]["true_positives"] == 1
    assert metrics["confusion_matrix"]["false_negatives"] == 1


def test_baseline_classifier_fit_and_predict(tmp_path):
    np.random.seed(42)
    X = np.random.randn(20, 144).astype(np.float32)
    y = np.array([1] * 10 + [0] * 10)

    clf = CardioAIBaselineClassifier(max_iter=100)
    clf.fit(X, y)

    preds = clf.predict(X)
    probs = clf.predict_proba(X)

    assert preds.shape == (20,)
    assert probs.shape == (20, 2)

    # Test save and load
    save_file = tmp_path / "test_model.joblib"
    clf.save(save_file)
    assert save_file.is_file()

    loaded_clf = CardioAIBaselineClassifier.load(save_file)
    loaded_preds = loaded_clf.predict(X)
    np.testing.assert_array_equal(preds, loaded_preds)
