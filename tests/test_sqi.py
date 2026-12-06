"""
CardioAI Test Suite: Signal Quality Index (SQI) & Noise Assessment Tests
=========================================================================
Verifies that assess_ecg_sqi detects clean signals, flatlines, baseline drift,
high-frequency static/EMG noise, and sudden burst spikes accurately.
"""

import numpy as np
import pytest

from cardioai.preprocessing.sqi import assess_ecg_sqi


def _make_clean_ecg(fs: float = 100.0, duration: float = 10.0) -> np.ndarray:
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    sig = np.zeros((len(t), 12), dtype=np.float32)
    for i in range(12):
        # Clean 60 bpm cardiac-like harmonics (1.2 Hz + 3.6 Hz + 8 Hz QRS proxy)
        sig[:, i] = (
            0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.1)
            + 0.3 * np.sin(2 * np.pi * 3.6 * t)
            + 0.25 * np.sin(2 * np.pi * 8.0 * t)
        )
    return sig


def test_sqi_clean_signal_excellent():
    sig = _make_clean_ecg()
    rep = assess_ecg_sqi(sig, fs=100.0)
    assert rep.is_valid is True
    assert rep.is_usable is True
    assert rep.grade == "EXCELLENT"
    assert rep.sqi_score >= 0.75


def test_sqi_flatline_triggers_abstention():
    sig = _make_clean_ecg()
    sig[:, 0] = 0.0
    sig[:, 1] = 0.0  # Two dead leads
    rep = assess_ecg_sqi(sig, fs=100.0)
    assert rep.is_valid is False
    assert rep.is_usable is False
    assert rep.grade == "POOR_ABSTAIN"
    assert rep.sqi_score == 0.0


def test_sqi_detects_baseline_drift():
    sig = _make_clean_ecg()
    t = np.linspace(0, 10.0, 1000, endpoint=False)
    # Inject massive 0.15 Hz respiratory wander across all leads
    drift = 6.0 * np.sin(2 * np.pi * 0.15 * t)[:, None]
    noisy = sig + drift
    rep = assess_ecg_sqi(noisy, fs=100.0)
    assert rep.metrics["mean_drift_ratio"] > 0.45
    assert any("drift" in w.lower() for w in rep.warnings)
    assert rep.sqi_score < 0.75


def test_sqi_detects_high_frequency_static_noise():
    rng = np.random.default_rng(42)
    t = np.linspace(0, 10.0, 1000, endpoint=False)
    sig = _make_clean_ecg()
    # Inject strong 44 Hz powerline/EMG noise
    hf = 2.5 * np.sin(2 * np.pi * 44.0 * t)[:, None] + 0.3 * rng.normal(0, 1, size=sig.shape)
    noisy = sig + hf
    rep = assess_ecg_sqi(noisy, fs=100.0)
    assert rep.metrics["mean_hf_noise_ratio"] > 0.20
    assert any("high-frequency" in w.lower() for w in rep.warnings)


def test_sqi_detects_burst_spike():
    sig = _make_clean_ecg()
    # Inject huge sudden spike in second 4
    sig[400:415, :] += 15.0
    rep = assess_ecg_sqi(sig, fs=100.0)
    assert rep.metrics["mean_burst_score"] > 0.35
    assert any("burst" in w.lower() for w in rep.warnings)
