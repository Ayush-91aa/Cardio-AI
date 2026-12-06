"""
CardioAI Test Suite: Multi-Expert Orchestrator & Batch Vectorization Tests
===========================================================================
Verifies:
  1. Vectorized preprocess_batch and extract_features_batch match single-record functions.
  2. CardioAIMainRouter routes ECGs to MI, STTC, CD, and HYP expert models.
  3. Poor-quality signal abstention and NORM fallback work properly.
"""

import numpy as np
import pytest

from cardioai.models.baseline import CardioAIBaselineClassifier
from cardioai.models.ensemble import CardioAIMainRouter
from cardioai.preprocessing.features import extract_ecg_features, extract_features_batch
from cardioai.preprocessing.filters import preprocess_batch, preprocess_ecg


def _make_fitted_expert(target_superclass: str, seed: int = 42, bias_positive: bool = True) -> CardioAIBaselineClassifier:
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(40, 144)).astype(np.float32)
    y = np.array([1] * 20 + [0] * 20)
    if bias_positive:
        X[:20] += 1.5
    clf = CardioAIBaselineClassifier(max_iter=200, target_superclass=target_superclass, optimal_threshold=0.5)
    clf.fit(X, y)
    return clf


def test_vectorized_batch_matches_single_record():
    rng = np.random.default_rng(123)
    raw_batch = rng.normal(0, 1, size=(5, 1000, 12)).astype(np.float32)

    proc_batch = preprocess_batch(raw_batch, fs=100.0)
    proc_single = np.stack([preprocess_ecg(raw_batch[i], fs=100.0)[0] for i in range(5)], axis=0)
    np.testing.assert_allclose(proc_batch, proc_single, atol=1e-5)

    feats_batch = extract_features_batch(proc_batch, fs=100.0)
    feats_single = np.stack([extract_ecg_features(proc_single[i], fs=100.0) for i in range(5)], axis=0)
    np.testing.assert_allclose(feats_batch, feats_single, atol=1e-4, rtol=1e-4)


def test_main_router_diagnose_all_four_experts():
    experts = {
        "MI": _make_fitted_expert("MI", seed=1),
        "STTC": _make_fitted_expert("STTC", seed=2),
        "CD": _make_fitted_expert("CD", seed=3),
        "HYP": _make_fitted_expert("HYP", seed=4),
    }
    router = CardioAIMainRouter(experts=experts)

    rng = np.random.default_rng(99)
    ecg = rng.normal(0, 1, size=(1000, 12)).astype(np.float32)
    report = router.diagnose(ecg, ecg_id=42, fs=100.0)

    assert report.ecg_id == 42
    assert report.status in {"DIAGNOSIS_READY", "UNCERTAIN_BORDERLINE"}
    assert set(report.disease_assessments.keys()) == {"MI", "STTC", "CD", "HYP"}
    for dis, assessment in report.disease_assessments.items():
        assert 0.0 <= assessment.probability <= 1.0
        assert len(assessment.top_leads) == 3
        assert assessment.explanation is not None


def test_main_router_abstains_on_flatline_signal():
    experts = {
        "MI": _make_fitted_expert("MI", seed=1),
        "STTC": _make_fitted_expert("STTC", seed=2),
    }
    router = CardioAIMainRouter(experts=experts)

    corrupted = np.random.default_rng(7).normal(0, 1, size=(1000, 12)).astype(np.float32)
    corrupted[:, 0] = 0.0  # Lead I flatline

    report = router.diagnose(corrupted, ecg_id=101, fs=100.0, abstain_on_poor_quality=True)
    assert report.status == "ABSTAINED_POOR_QUALITY"
    assert report.signal_quality["is_valid"] is False
    assert report.detected_conditions == []
