"""
CardioAI - Feature Extraction Engine for Classical ML Baselines
================================================================
Extracts physiologically meaningful time-domain and frequency-domain
statistical features from preprocessed 12-lead ECG signals.
"""

from typing import List
import numpy as np
from scipy import stats


def extract_lead_features(lead_data: np.ndarray, fs: float = 100.0) -> List[float]:
    """
    Extracts statistical & morphological features for a single 1D lead signal.
    Features:
      1. Mean
      2. Standard deviation
      3. Variance
      4. Peak-to-peak amplitude (ptp)
      5. Minimum value
      6. Maximum value
      7. Skewness (asymmetry of cardiac deflections)
      8. Kurtosis (peakedness, sensitive to QRS spikes)
      9. Root Mean Square (RMS energy)
      10. Zero-crossing rate (frequency proxy)
      11. Energy in low-frequency band (0.5 - 5.0 Hz, ST/T region proxy)
      12. Energy in mid-frequency band (5.0 - 25.0 Hz, QRS region proxy)
    """
    n_samples = len(lead_data)

    mean_val = float(np.mean(lead_data))
    std_val = float(np.std(lead_data))
    var_val = float(np.var(lead_data))
    ptp_val = float(np.ptp(lead_data))
    min_val = float(np.min(lead_data))
    max_val = float(np.max(lead_data))

    # Higher moments
    skew_val = float(stats.skew(lead_data))
    kurt_val = float(stats.kurtosis(lead_data))

    # Energy metrics
    rms_val = float(np.sqrt(np.mean(lead_data ** 2)))

    # Zero-crossing rate
    zero_crossings = np.nonzero(np.diff(lead_data > 0))[0]
    zcr = float(len(zero_crossings) / max(n_samples, 1))

    # Spectral approximations via FFT
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    fft_vals = np.abs(np.fft.rfft(lead_data)) ** 2

    low_band_mask = (freqs >= 0.5) & (freqs <= 5.0)
    mid_band_mask = (freqs > 5.0) & (freqs <= 25.0)

    total_power = np.sum(fft_vals) + 1e-10
    low_band_energy = float(np.sum(fft_vals[low_band_mask]) / total_power)
    mid_band_energy = float(np.sum(fft_vals[mid_band_mask]) / total_power)

    return [
        mean_val,
        std_val,
        var_val,
        ptp_val,
        min_val,
        max_val,
        skew_val,
        kurt_val,
        rms_val,
        zcr,
        low_band_energy,
        mid_band_energy,
    ]


def extract_ecg_features(signal_12lead: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """
    Extracts concatenated feature vector for a 12-lead ECG recording.
    Input shape: (1000, 12)
    Output shape: (12 * 12 = 144,)
    """
    n_samples, n_leads = signal_12lead.shape
    all_features = []

    for lead_idx in range(n_leads):
        lead_sig = signal_12lead[:, lead_idx]
        feat = extract_lead_features(lead_sig, fs=fs)
        all_features.extend(feat)

    return np.array(all_features, dtype=np.float32)


def extract_features_batch(signals_3d: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """
    Extracts features for a batch of recordings.
    Input shape: (N, 1000, 12)
    Output shape: (N, 144)
    """
    n_records = signals_3d.shape[0]
    feature_matrix = []

    for i in range(n_records):
        feat = extract_ecg_features(signals_3d[i], fs=fs)
        feature_matrix.append(feat)

    return np.stack(feature_matrix, axis=0)
