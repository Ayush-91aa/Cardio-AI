"""
CardioAI Test Suite: Explainability & Lead Attribution Tests
=============================================================
Verifies that lead attributions, coronary vascular mappings,
and report generation execute properly without math or dimensional errors.
"""

from pathlib import Path
import numpy as np
import pytest

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS
from cardioai.evaluation.explain import (
    CORONARY_TERRITORIES,
    explain_ecg_prediction,
)
from cardioai.models.baseline import CardioAIBaselineClassifier


@pytest.fixture
def dummy_fitted_model():
    """Provides a minimal fitted baseline classifier."""
    np.random.seed(42)
    X = np.random.randn(20, 144).astype(np.float32)
    y = np.array([1] * 10 + [0] * 10)
    model = CardioAIBaselineClassifier(max_iter=50)
    model.fit(X, y)
    return model


@pytest.fixture
def dummy_12lead_signal():
    """Provides 10s of synthetic 12-lead ECG."""
    np.random.seed(42)
    return np.random.randn(1000, 12).astype(np.float32)


def test_explain_ecg_prediction_structure(dummy_fitted_model, dummy_12lead_signal):
    explanation = explain_ecg_prediction(
        model=dummy_fitted_model,
        raw_signal=dummy_12lead_signal,
        ecg_id=999,
        fs=100.0,
    )

    assert explanation.ecg_id == 999
    assert 0.0 <= explanation.mi_probability <= 1.0
    assert explanation.predicted_class in [0, 1]
    assert len(explanation.lead_attributions) == 12

    # Verify all 12 standard leads are present
    for l in STANDARD_12_LEADS:
        assert l in explanation.lead_attributions
        attr = explanation.lead_attributions[l]
        assert attr.relative_importance_pct >= 0.0

    # Total importance percentage should sum to approximately 100%
    total_pct = sum(a.relative_importance_pct for a in explanation.lead_attributions.values())
    assert pytest.approx(total_pct, rel=1e-2) == 100.0

    # Territory attribution sum should also sum to approximately 100%
    terr_sum = sum(explanation.territory_attributions.values())
    assert pytest.approx(terr_sum, rel=1e-2) == 100.0


def test_coronary_territory_definitions():
    """Ensure all 12 leads belong to a coronary territory."""
    all_territory_leads = []
    for leads in CORONARY_TERRITORIES.values():
        all_territory_leads.extend(leads)

    assert set(all_territory_leads) == set(STANDARD_12_LEADS)
    assert len(all_territory_leads) == 12
