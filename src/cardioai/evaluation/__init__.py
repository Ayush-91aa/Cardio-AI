"""
CardioAI Evaluation Subpackage
==============================
Contains robust clinical metrics, lead-level explainability,
and high-resolution diagnostic report visualizers.
"""

from cardioai.evaluation.metrics import (
    compute_clinical_metrics,
    print_clinical_report,
)
from cardioai.evaluation.explain import (
    explain_ecg_prediction,
    PredictionExplanation,
    LeadAttribution,
    CORONARY_TERRITORIES,
)
from cardioai.evaluation.visualizer import (
    plot_ecg_explanation_report,
)

__all__ = [
    "compute_clinical_metrics",
    "print_clinical_report",
    "explain_ecg_prediction",
    "PredictionExplanation",
    "LeadAttribution",
    "CORONARY_TERRITORIES",
    "plot_ecg_explanation_report",
]
