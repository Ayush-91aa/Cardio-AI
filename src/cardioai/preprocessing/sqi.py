"""
CardioAI - ECG Signal Quality Index (SQI) & Noise Assessment Engine
====================================================================
Addresses Research Questions #1 & #3:
  1. Detects technical lead failures (flatlines, NaNs, Inf, saturation).
  2. Quantifies baseline wander / respiratory drift (< 0.5 Hz).
  3. Quantifies high-frequency static / electromyographic noise (> 35 Hz).
  4. Quantifies sudden burst / electrode motion artifacts.
  5. Outputs a composite SQI score [0.0 - 1.0], quality grade, and
     an abstention flag when signals are too degraded for safe inference.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List
import numpy as np
from scipy import signal

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS


@dataclass
class SQIReport:
    """Comprehensive Signal Quality Assessment for a 12-lead ECG."""
    sqi_score: float  # Composite quality score in [0.0, 1.0]
    grade: str  # "EXCELLENT", "ACCEPTABLE", "POOR_ABSTAIN"
    is_usable: bool  # False if signal should trigger abstention
    is_valid: bool  # Alias for integrity check compatibility
    issues_detected: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    lead_sqi_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sqi_score": round(self.sqi_score, 4),
            "grade": self.grade,
            "is_usable": self.is_usable,
            "is_valid": self.is_valid,
            "issues_detected": list(self.issues_detected),
            "warnings": list(self.warnings),
            "metrics": self.metrics,
            "lead_sqi_scores": {k: round(v, 4) for k, v in self.lead_sqi_scores.items()},
        }


def _compute_psd_band_ratios(sig_1d: np.ndarray, fs: float) -> tuple[float, float]:
    """
    Computes:
      - drift_ratio: power in [0.0, 0.5) Hz / cardiac power in [0.5, 35.0] Hz
      - hf_noise_ratio: power in (35.0, fs/2] Hz / cardiac power in [0.5, 35.0] Hz
    """
    n_samples = len(sig_1d)
    if n_samples < 16:
        return 0.0, 0.0

    # Subtract median rather than mean to keep baseline wander power visible below 0.5 Hz
    centered = sig_1d - np.median(sig_1d)
    freqs, psd = signal.welch(centered, fs=fs, nperseg=min(256, n_samples))

    cardiac_mask = (freqs >= 0.5) & (freqs <= 35.0)
    drift_mask = freqs < 0.5
    hf_mask = freqs > 35.0

    cardiac_power = float(np.sum(psd[cardiac_mask])) + 1e-12
    drift_power = float(np.sum(psd[drift_mask]))
    hf_power = float(np.sum(psd[hf_mask]))

    drift_ratio = drift_power / (cardiac_power + drift_power + 1e-12)
    hf_ratio = hf_power / (cardiac_power + hf_power + 1e-12)
    return float(drift_ratio), float(hf_ratio)


def _compute_burst_artifact_score(sig_1d: np.ndarray, fs: float) -> float:
    """
    Detects sudden burst / motion / electrode-pop spikes by comparing peak 1-second
    window range against median 1-second window range across the recording.
    """
    win_len = max(int(fs), 10)
    n_windows = len(sig_1d) // win_len
    if n_windows < 3:
        return 0.0

    trimmed = sig_1d[: n_windows * win_len].reshape(n_windows, win_len)
    win_ptp = np.ptp(trimmed, axis=1)
    med_ptp = float(np.median(win_ptp)) + 1e-8
    max_ptp = float(np.max(win_ptp))

    spike_ratio = max_ptp / med_ptp
    # Normal heartbeat rhythm stays ~1.0 - 2.5; burst noise spikes >= 4.0+
    if spike_ratio <= 2.5:
        return 0.0
    return float(min((spike_ratio - 2.5) / 6.0, 1.0))


def assess_ecg_sqi(
    raw_signal: np.ndarray,
    fs: float = 100.0,
    min_std: float = 1e-4,
    abstain_threshold: float = 0.45,
) -> SQIReport:
    """
    Performs comprehensive Signal Quality Index (SQI) assessment on a 12-lead ECG.

    Args:
        raw_signal: Array of shape (n_samples, 12)
        fs: Sampling frequency in Hz
        min_std: Minimum standard deviation below which a lead is flagged as flatline
        abstain_threshold: Composite SQI below which inference is flagged as unusable

    Returns:
        SQIReport with composite score, per-lead breakdown, issues, and warnings.
    """
    arr = np.asarray(raw_signal, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 12:
        return SQIReport(
            sqi_score=0.0,
            grade="POOR_ABSTAIN",
            is_usable=False,
            is_valid=False,
            issues_detected=[f"Invalid signal shape {arr.shape}; expected (n_samples, 12)."],
        )

    issues: List[str] = []
    warnings: List[str] = []

    # 1. NaN / Inf integrity check
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        issues.append(f"Contains {nan_count} NaN and {inf_count} Inf values.")

    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. Per-lead checks
    lead_stds = np.std(clean, axis=0)
    dead_indices = [i for i, s in enumerate(lead_stds) if s < min_std]
    dead_names = [STANDARD_12_LEADS[i] for i in dead_indices]
    if dead_indices:
        issues.append(f"Flatline/disconnected leads detected: {', '.join(dead_names)} (indices {dead_indices})")

    # Extreme saturation check (e.g. > 20 mV is physically implausible for surface ECG)
    max_abs = float(np.max(np.abs(clean)))
    if max_abs > 20.0:
        warnings.append(f"Extreme voltage amplitude ({max_abs:.2f} mV) suggests electrode pop or scaling mismatch.")

    drift_ratios = []
    hf_ratios = []
    burst_scores = []
    lead_sqi_scores: Dict[str, float] = {}

    for idx, lead_name in enumerate(STANDARD_12_LEADS):
        if idx in dead_indices:
            lead_sqi_scores[lead_name] = 0.0
            drift_ratios.append(1.0)
            hf_ratios.append(1.0)
            burst_scores.append(1.0)
            continue

        sig_1d = clean[:, idx]
        d_ratio, hf_ratio = _compute_psd_band_ratios(sig_1d, fs=fs)
        b_score = _compute_burst_artifact_score(sig_1d, fs=fs)

        drift_ratios.append(d_ratio)
        hf_ratios.append(hf_ratio)
        burst_scores.append(b_score)

        # Combine penalties for this lead
        lead_penalty = (0.40 * min(d_ratio / 0.65, 1.0)) + (0.40 * min(hf_ratio / 0.35, 1.0)) + (0.35 * b_score)
        lead_sqi = float(np.clip(1.0 - lead_penalty, 0.0, 1.0))
        lead_sqi_scores[lead_name] = lead_sqi

    mean_drift = float(np.mean(drift_ratios))
    mean_hf = float(np.mean(hf_ratios))
    mean_burst = float(np.mean(burst_scores))

    # Warn on noisy conditions
    if mean_drift > 0.45:
        warnings.append(f"Significant baseline drift detected (drift power ratio {mean_drift:.2f}).")
    if mean_hf > 0.20:
        warnings.append(f"High-frequency static/EMG noise detected (HF ratio {mean_hf:.2f}).")
    if mean_burst > 0.35:
        warnings.append(f"Burst/motion artifact spikes detected (burst index {mean_burst:.2f}).")

    # Overall composite SQI
    if len(dead_indices) >= 2 or nan_count > 0 or inf_count > 0:
        composite_sqi = 0.0
    else:
        alive_scores = [v for k, v in lead_sqi_scores.items() if STANDARD_12_LEADS.index(k) not in dead_indices]
        base_sqi = float(np.mean(alive_scores)) if alive_scores else 0.0
        # Penalize if 1 dead lead or extreme voltage
        dead_penalty = 0.35 * len(dead_indices)
        sat_penalty = 0.25 if max_abs > 20.0 else 0.0
        composite_sqi = float(np.clip(base_sqi - dead_penalty - sat_penalty, 0.0, 1.0))

    integrity_valid = len(issues) == 0
    is_usable = integrity_valid and (composite_sqi >= abstain_threshold)

    if not is_usable:
        grade = "POOR_ABSTAIN"
    elif composite_sqi >= 0.75 and not warnings:
        grade = "EXCELLENT"
    else:
        grade = "ACCEPTABLE"

    return SQIReport(
        sqi_score=composite_sqi,
        grade=grade,
        is_usable=is_usable,
        is_valid=integrity_valid,
        issues_detected=issues,
        warnings=warnings,
        metrics={
            "mean_drift_ratio": round(mean_drift, 4),
            "mean_hf_noise_ratio": round(mean_hf, 4),
            "mean_burst_score": round(mean_burst, 4),
            "dead_lead_count": len(dead_indices),
            "max_abs_amplitude": round(max_abs, 4),
        },
        lead_sqi_scores=lead_sqi_scores,
    )
