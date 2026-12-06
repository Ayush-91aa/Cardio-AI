"""
CardioAI Models Subpackage
==========================
Contains baseline machine learning estimators, time-series classifiers,
model saving/loading utilities, and model versioning.
"""

from cardioai.models.baseline import (
    CardioAIBaselineClassifier,
    run_baseline_pipeline,
)

__all__ = [
    "CardioAIBaselineClassifier",
    "run_baseline_pipeline",
]
