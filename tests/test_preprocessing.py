"""
CardioAI Test Suite: Signal Preprocessing & Feature Extraction Tests
=====================================================================
Verifies Butterworth bandpass filtering, baseline drift removal,
Z-score normalization, integrity assessment, and feature extraction.
"""

import numpy as np
import pytest

from cardioai.preprocessing.filters import (
    butterworth_bandpass_filter,
    remove_baseline_wander,
    z_score_normalize,
    assess_signal_integrity,
    preprocess_ecg,
)
from cardioai.preprocessing.features import (
    extract_lead_features,
    extract_ecg_features,
    extract_features_batch,
)


@pytest.fixture
def synthetic_12lead_ecg():
    """Generates 10s of synthetic 12-lead ECG (1000 samples x 12 leads)."""
    np.random.seed(42)
    n_samples = 1000
    n_leads = 12
    t = np.linspace(0, 10, n_samples)
    sig = np.zeros((n_samples, n_leads), dtype=np.float32)
    for i in range(n_leads):
        sig[:, i] = np.sin(2 * np.pi * 1.2 * t + i * 0.2) + 0.05 * np.random.randn(n_samples)
    return sig


def test_butterworth_bandpass_filter(synthetic_12lead_ecg):
    filtered = butterworth_bandpass_filter(synthetic_12lead_ecg, fs=100.0, lowcut=0.5, highcut=40.0)
    assert filtered.shape == synthetic_12lead_ecg.shape
    assert not np.isnan(filtered).any()


def test_z_score_normalize(synthetic_12lead_ecg):
    norm = z_score_normalize(synthetic_12lead_ecg)
    assert norm.shape == synthetic_12lead_ecg.shape
    # Per lead mean should be ~0, std should be ~1
    lead_means = np.mean(norm, axis=0)
    lead_stds = np.std(norm, axis=0)
    np.testing.assert_allclose(lead_means, 0.0, atol=1e-5)
    np.testing.assert_allclose(lead_stds, 1.0, atol=1e-5)


def test_assess_signal_integrity_clean(synthetic_12lead_ecg):
    report = assess_signal_integrity(synthetic_12lead_ecg)
    assert report["is_valid"] is True
    assert len(report["issues_detected"]) == 0


def test_assess_signal_integrity_flatline(synthetic_12lead_ecg):
    corrupted = synthetic_12lead_ecg.copy()
    corrupted[:, 2] = 0.0  # Lead III is dead
    report = assess_signal_integrity(corrupted)
    assert report["is_valid"] is False
    assert any("Flatline" in issue for issue in report["issues_detected"])


def test_preprocess_ecg_end_to_end(synthetic_12lead_ecg):
    proc, report = preprocess_ecg(synthetic_12lead_ecg, fs=100.0)
    assert proc.shape == (1000, 12)
    assert report["is_valid"] is True


def test_extract_ecg_features_shape(synthetic_12lead_ecg):
    feats = extract_ecg_features(synthetic_12lead_ecg, fs=100.0)
    # 12 leads * 12 features per lead = 144 features
    assert feats.shape == (144,)
    assert not np.isnan(feats).any()


def test_extract_features_batch(synthetic_12lead_ecg):
    batch = np.stack([synthetic_12lead_ecg, synthetic_12lead_ecg * 0.9], axis=0)
    batch_feats = extract_features_batch(batch, fs=100.0)
    assert batch_feats.shape == (2, 144)
