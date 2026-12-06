"""
CardioAI Preprocessing & Signal Processing Subpackage
=====================================================
Contains digital filters, baseline wander removal, amplitude scaling,
and lead validation utilities.
"""

from cardioai.preprocessing.filters import (
    butterworth_bandpass_filter,
    remove_baseline_wander,
    z_score_normalize,
    assess_signal_integrity,
    preprocess_ecg,
    preprocess_batch,
)
from cardioai.preprocessing.features import (
    extract_lead_features,
    extract_ecg_features,
    extract_features_batch,
)
from cardioai.preprocessing.sqi import (
    SQIReport,
    assess_ecg_sqi,
)
from cardioai.preprocessing.image_digitizer import (
    ImageDigitizationResult,
    ImageQualityReport,
    assess_ecg_image_quality,
    digitize_ecg_image,
    render_hospital_ecg_printout,
)

__all__ = [
    "butterworth_bandpass_filter",
    "remove_baseline_wander",
    "z_score_normalize",
    "assess_signal_integrity",
    "preprocess_ecg",
    "preprocess_batch",
    "extract_lead_features",
    "extract_ecg_features",
    "extract_features_batch",
    "SQIReport",
    "assess_ecg_sqi",
    "ImageDigitizationResult",
    "ImageQualityReport",
    "assess_ecg_image_quality",
    "digitize_ecg_image",
    "render_hospital_ecg_printout",
]
