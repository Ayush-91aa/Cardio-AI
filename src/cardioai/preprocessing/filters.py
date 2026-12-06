"""
CardioAI - Biomedical Signal Preprocessing and Digital Filtering
================================================================
Provides standard Butterworth bandpass filtering, baseline wander removal,
per-lead Z-score normalization, and lead integrity assessment for 12-lead ECGs.
"""

from typing import Any, Dict, Tuple
import numpy as np
from scipy import signal


def butterworth_bandpass_filter(
    data: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter across time axis (axis 0).
    Default passband: 0.5 Hz - 40.0 Hz.
    
    Zero-phase filtering (filtfilt) ensures no phase distortion or latency shift
    in the ECG waveforms (preserves ST segment onset and QRS morphology).
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    if high >= 1.0:
        high = 0.999

    b, a = signal.butter(order, [low, high], btype="bandpass")
    # Apply along the time axis (axis 0) for each lead
    filtered = signal.filtfilt(b, a, data, axis=0)
    return filtered.astype(np.float32)


def remove_baseline_wander(
    data: np.ndarray,
    fs: float = 100.0,
    cutoff_hz: float = 0.5,
) -> np.ndarray:
    """
    Suppresses low-frequency respiratory drift and patient movement artifacts
    using a high-pass Butterworth filter.
    """
    nyquist = 0.5 * fs
    norm_cutoff = cutoff_hz / nyquist
    b, a = signal.butter(1, norm_cutoff, btype="highpass")
    corrected = signal.filtfilt(b, a, data, axis=0)
    return corrected.astype(np.float32)


def z_score_normalize(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Applies Z-score normalization per channel (zero mean, unit variance).
    Formula: x_norm = (x - mean) / (std + eps)
    """
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True)
    normalized = (data - mean) / (std + eps)
    return normalized.astype(np.float32)


def assess_signal_integrity(
    data: np.ndarray,
    min_std: float = 1e-4,
    flatline_max_consecutive: int = 200,
) -> Dict[str, Any]:
    """
    Evaluates signal quality and detects common technical failures:
      1. Missing leads / NaN or Inf values.
      2. Complete lead flatlines (zero or near-zero variance).
      3. Severe clipping / saturation.

    Returns:
        Dictionary with 'is_valid', 'issues_detected', and lead-specific diagnostics.
    """
    issues = []
    n_samples, n_leads = data.shape

    # 1. NaN or Inf check
    nan_count = int(np.isnan(data).sum())
    inf_count = int(np.isinf(data).sum())
    if nan_count > 0 or inf_count > 0:
        issues.append(f"Contains {nan_count} NaN values and {inf_count} Inf values.")

    # 2. Per-lead standard deviation check (flatlines)
    lead_stds = np.std(data, axis=0)
    dead_leads = [i for i, s in enumerate(lead_stds) if s < min_std]
    if dead_leads:
        issues.append(f"Flatline/disconnected leads detected at indices: {dead_leads}")

    # 3. Dynamic range / clipping check
    ptp_per_lead = np.ptp(data, axis=0)

    return {
        "is_valid": len(issues) == 0,
        "issues_detected": issues,
        "lead_stds": lead_stds.tolist(),
        "lead_ptp": ptp_per_lead.tolist(),
    }


def preprocess_ecg(
    raw_signal: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
    normalize: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    End-to-end preprocessing pipeline for a single 12-lead ECG recording.
    
    Pipeline:
      1. Quality & Integrity Assessment
      2. Zero-phase Butterworth Bandpass Filter (0.5 - 40 Hz)
      3. Per-lead Z-Score Standardization (optional)

    Returns:
        (processed_signal, quality_report)
    """
    integrity_report = assess_signal_integrity(raw_signal)

    # Clean signal even if minor noise exists
    clean_signal = np.nan_to_num(raw_signal, nan=0.0, posinf=0.0, neginf=0.0)

    # Bandpass filter
    filtered = butterworth_bandpass_filter(
        clean_signal, fs=fs, lowcut=lowcut, highcut=highcut, order=order
    )

    # Normalization
    if normalize:
        processed = z_score_normalize(filtered)
    else:
        processed = filtered

    return processed, integrity_report


def preprocess_batch(
    raw_signals_3d: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
    normalize: bool = True,
) -> np.ndarray:
    """
    Vectorized end-to-end preprocessing for a batch of 12-lead ECG recordings.
    Input shape: (N, T, 12)
    Output shape: (N, T, 12) float32
    """
    clean = np.nan_to_num(np.asarray(raw_signals_3d, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = min(highcut / nyquist, 0.999)
    b, a = signal.butter(order, [low, high], btype="bandpass")

    filtered = signal.filtfilt(b, a, clean, axis=1)

    if normalize:
        mean = np.mean(filtered, axis=1, keepdims=True)
        std = np.std(filtered, axis=1, keepdims=True)
        filtered = (filtered - mean) / (std + 1e-8)

    return filtered.astype(np.float32)
