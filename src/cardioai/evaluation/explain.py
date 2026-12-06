"""
CardioAI - Lead-Level Clinical Explainability Engine
===================================================
Computes feature and lead-level attribution scores for 12-lead ECG predictions,
mapping model decisions back to coronary vascular territories:
  - Anterior Territory: Leads V1, V2, V3, V4 (Left Anterior Descending artery - LAD)
  - Inferior Territory: Leads II, III, aVF (Right Coronary Artery - RCA / LCx)
  - Lateral Territory: Leads I, aVL, V5, V6 (Left Circumflex artery - LCx)
  - Reference Lead: aVR
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS, SUPERCLASS_DESCRIPTIONS
from cardioai.preprocessing.features import extract_ecg_features
from cardioai.preprocessing.filters import preprocess_ecg


# Standard Clinical Coronary Territories
CORONARY_TERRITORIES = {
    "Anterior (LAD)": ["V1", "V2", "V3", "V4"],
    "Inferior (RCA/LCx)": ["II", "III", "aVF"],
    "Lateral (LCx)": ["I", "aVL", "V5", "V6"],
    "Reference": ["aVR"],
}

LEAD_TO_TERRITORY = {}
for terr, leads in CORONARY_TERRITORIES.items():
    for l in leads:
        LEAD_TO_TERRITORY[l] = terr


@dataclass
class LeadAttribution:
    """Attribution metrics for a single ECG lead."""
    lead_name: str
    territory: str
    net_score: float  # Linear contribution to log-odds
    positive_risk_push: float  # Positive push towards MI class
    relative_importance_pct: float  # Proportion of total attribution magnitude


@dataclass
class PredictionExplanation:
    """Comprehensive diagnostic explanation for an individual 12-lead ECG."""
    ecg_id: Optional[int]
    predicted_class: int  # 1 = MI, 0 = NORM / Non-MI
    predicted_label: str  # "Myocardial Infarction (MI)" or "Normal / Non-MI"
    mi_probability: float  # Model's confidence for MI [0.0 - 1.0]
    risk_category: str  # "Low", "Moderate", "High"
    lead_attributions: Dict[str, LeadAttribution]
    territory_attributions: Dict[str, float]  # Territory name -> aggregate relative pct
    top_contributing_leads: List[str]
    dominant_territory: str
    metadata: Dict[str, Any]


def explain_ecg_prediction(
    model: Any,
    raw_signal: np.ndarray,
    ecg_id: Optional[int] = None,
    fs: float = 100.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> PredictionExplanation:
    """
    Deconstructs the baseline model's prediction for a 12-lead ECG signal.
    
    Args:
        model: Fitted CardioAIBaselineClassifier containing StandardScaler and LogisticRegression.
        raw_signal: 2D array of shape (1000, 12).
        ecg_id: Optional record identifier.
        fs: Sampling rate (default 100 Hz).
        metadata: Optional dictionary with ground truth clinical labels.

    Returns:
        PredictionExplanation dataclass instance.
    """
    if metadata is None:
        metadata = {}

    # 1. Preprocess signal matching the model's training setting
    use_norm = getattr(model, "normalize_signals", False)
    clean_signal, _ = preprocess_ecg(raw_signal, fs=fs, normalize=use_norm)

    # 2. Extract features (144 features: 12 features per lead * 12 leads)
    feat_vector = extract_ecg_features(clean_signal, fs=fs).reshape(1, -1)

    # 3. Model prediction & probabilities
    pipeline = model.pipeline
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    scaled_feat = scaler.transform(feat_vector)[0]  # Shape: (144,)
    coefs = clf.coef_[0]  # Shape: (144,)
    intercept = float(clf.intercept_[0])

    target_disease = getattr(model, "target_superclass", "MI")
    threshold = float(getattr(model, "optimal_threshold", 0.5))

    probs = pipeline.predict_proba(feat_vector)[0]
    mi_prob = float(probs[1])
    pred_class = int(mi_prob >= threshold)
    disease_desc = SUPERCLASS_DESCRIPTIONS.get(target_disease, target_disease)
    if target_disease == "MI":
        pred_label = "Myocardial Infarction (MI)" if pred_class == 1 else "Normal / Non-MI"
    else:
        pred_label = f"{target_disease} Positive" if pred_class == 1 else f"Non-{target_disease}"

    # Risk categorization
    if mi_prob >= max(threshold + 0.15, 0.65):
        risk_category = "High Risk"
    elif mi_prob >= min(threshold, 0.40):
        risk_category = "Moderate / Borderline"
    else:
        risk_category = "Low Risk"

    # 4. Feature-level linear contribution: contrib_k = coef_k * scaled_feat_k
    feat_contributions = coefs * scaled_feat
    n_features_per_lead = len(coefs) // 12  # 144 // 12 = 12

    lead_scores = {}
    positive_pushes = {}
    absolute_magnitudes = {}

    for i, lead_name in enumerate(STANDARD_12_LEADS):
        start_idx = i * n_features_per_lead
        end_idx = start_idx + n_features_per_lead
        lead_feat_contrib = feat_contributions[start_idx:end_idx]

        net_val = float(np.sum(lead_feat_contrib))
        pos_val = float(np.sum(np.clip(lead_feat_contrib, 0, None)))
        abs_val = float(np.sum(np.abs(lead_feat_contrib)))

        lead_scores[lead_name] = net_val
        positive_pushes[lead_name] = pos_val
        absolute_magnitudes[lead_name] = abs_val

    # Normalize relative importance percentage across all 12 leads
    total_magnitude = sum(absolute_magnitudes.values()) + 1e-10
    lead_attributions = {}

    for lead_name in STANDARD_12_LEADS:
        pct = (absolute_magnitudes[lead_name] / total_magnitude) * 100.0
        lead_attributions[lead_name] = LeadAttribution(
            lead_name=lead_name,
            territory=LEAD_TO_TERRITORY.get(lead_name, "Other"),
            net_score=lead_scores[lead_name],
            positive_risk_push=positive_pushes[lead_name],
            relative_importance_pct=pct,
        )

    # Aggregate by Coronary Territory
    territory_attributions = {terr: 0.0 for terr in CORONARY_TERRITORIES}
    for lead_name, attr in lead_attributions.items():
        terr = attr.territory
        if terr in territory_attributions:
            territory_attributions[terr] += attr.relative_importance_pct

    # Determine top contributing leads (sorted by relative importance)
    sorted_leads = sorted(
        STANDARD_12_LEADS,
        key=lambda l: lead_attributions[l].relative_importance_pct,
        reverse=True,
    )
    top_contributing = sorted_leads[:3]

    dominant_territory = max(territory_attributions.items(), key=lambda item: item[1])[0]

    return PredictionExplanation(
        ecg_id=ecg_id,
        predicted_class=pred_class,
        predicted_label=pred_label,
        mi_probability=mi_prob,
        risk_category=risk_category,
        lead_attributions=lead_attributions,
        territory_attributions=territory_attributions,
        top_contributing_leads=top_contributing,
        dominant_territory=dominant_territory,
        metadata=metadata,
    )
