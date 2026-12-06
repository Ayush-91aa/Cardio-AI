"""
CardioAI - Main Multi-Expert Orchestrator Model (Router & Aggregator)
====================================================================
Implements the modular multi-disease diagnostic architecture:
  1. Single-pass Signal Integrity & Quality Gate (abstains on flatline/NaN/corrupt ECGs).
  2. Shared preprocessing (0.5 - 40 Hz Butterworth filter + Z-score normalization).
  3. Parallel routing to four specialist disease models:
       - MI Model   (Myocardial Infarction)
       - STTC Model (ST/T Changes)
       - CD Model   (Conduction Disturbance)
       - HYP Model  (Hypertrophy)
  4. Unified Clinical Aggregation:
       - Reports all co-occurring conditions above threshold.
       - Reports NORM (Normal ECG) if all pathologies are clearly low-risk.
       - Flags UNCERTAIN_BORDERLINE when signals fall in ambiguous zones.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from cardioai.data.ptbxl_schema import SUPERCLASS_DESCRIPTIONS
from cardioai.evaluation.explain import PredictionExplanation, explain_ecg_prediction
from cardioai.models.baseline import CardioAIBaselineClassifier, EXPERT_DISEASES
from cardioai.preprocessing.features import extract_ecg_features
from cardioai.preprocessing.filters import assess_signal_integrity, preprocess_ecg


@dataclass
class DiseaseAssessment:
    """Assessment output from a single disease specialist model."""
    disease: str
    description: str
    probability: float
    threshold: float
    is_positive: bool
    risk_category: str
    dominant_territory: str
    top_leads: List[str]
    explanation: Optional[PredictionExplanation] = None


@dataclass
class MainDiagnosisReport:
    """Unified multi-disease diagnostic summary from CardioAIMainRouter."""
    ecg_id: Optional[int]
    status: str  # "DIAGNOSIS_READY", "ABSTAINED_POOR_QUALITY", "UNCERTAIN_BORDERLINE"
    detected_conditions: List[str]  # e.g., ["MI", "STTC"] or ["NORM"]
    primary_summary: str
    disease_assessments: Dict[str, DiseaseAssessment]
    signal_quality: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class CardioAIMainRouter:
    """
    Main Orchestrator ('MAIN MODEL') that coordinates preprocessing,
    signal quality gating, and all four specialist disease models.
    """

    def __init__(
        self,
        experts: Dict[str, CardioAIBaselineClassifier],
        normal_cutoff: float = 0.35,
        borderline_margin: float = 0.08,
    ):
        if not experts:
            raise ValueError("CardioAIMainRouter requires at least one specialist model.")
        self.experts = experts
        self.normal_cutoff = float(normal_cutoff)
        self.borderline_margin = float(borderline_margin)

    @classmethod
    def from_directory(
        cls,
        models_dir: Optional[Path] = None,
        diseases: Optional[List[str]] = None,
    ) -> "CardioAIMainRouter":
        """Loads saved specialist models (mi_model.joblib, sttc_model.joblib, etc.)."""
        if models_dir is None:
            repo_root = Path(__file__).resolve().parent.parent.parent.parent
            models_dir = repo_root / "models" / "saved"

        if diseases is None:
            diseases = list(EXPERT_DISEASES)

        experts: Dict[str, CardioAIBaselineClassifier] = {}
        missing = []
        for disease in diseases:
            model_path = Path(models_dir) / f"{disease.lower()}_model.joblib"
            if model_path.is_file():
                experts[disease] = CardioAIBaselineClassifier.load(model_path)
            else:
                missing.append(str(model_path))

        if not experts:
            raise FileNotFoundError(
                "No disease expert models found. Train them first with: "
                "python src/cardioai/models/baseline.py --all-experts\n"
                f"Expected paths: {missing}"
            )
        if missing:
            print(f"[!] Warning: Some expert models were not found and skipped: {missing}")

        return cls(experts=experts)

    def diagnose(
        self,
        raw_signal: np.ndarray,
        ecg_id: Optional[int] = None,
        fs: float = 100.0,
        metadata: Optional[Dict[str, Any]] = None,
        abstain_on_poor_quality: bool = True,
    ) -> MainDiagnosisReport:
        """
        Runs the end-to-end Main Model pipeline on a single 12-lead ECG (T, 12).
        """
        if metadata is None:
            metadata = {}

        # 1. Shared Signal Integrity & Preprocessing Gate
        integrity_report = assess_signal_integrity(raw_signal)
        if abstain_on_poor_quality and not integrity_report["is_valid"]:
            return MainDiagnosisReport(
                ecg_id=ecg_id,
                status="ABSTAINED_POOR_QUALITY",
                detected_conditions=[],
                primary_summary=(
                    "Prediction Abstained: Poor ECG signal quality detected ("
                    + "; ".join(integrity_report["issues_detected"])
                    + "). Please inspect leads and re-record."
                ),
                disease_assessments={},
                signal_quality=integrity_report,
                metadata=metadata,
            )

        # Use shared filtering without Z-score scaling if any expert expects physical mV amplitudes
        first_expert = next(iter(self.experts.values()))
        use_norm = bool(getattr(first_expert, "normalize_signals", False))
        clean_signal, _ = preprocess_ecg(raw_signal, fs=fs, normalize=use_norm)
        feat_vector = extract_ecg_features(clean_signal, fs=fs).reshape(1, -1)

        # 2. Route ECG features to every specialist model
        assessments: Dict[str, DiseaseAssessment] = {}
        detected: List[str] = []
        borderline_hits: List[str] = []

        for disease, expert_model in self.experts.items():
            thr = float(getattr(expert_model, "optimal_threshold", 0.5))
            prob = float(expert_model.predict_proba(feat_vector)[0, 1])
            is_pos = prob >= thr

            if prob >= max(thr + 0.12, 0.65):
                risk_cat = "High Risk"
            elif is_pos or (prob >= thr - self.borderline_margin):
                risk_cat = "Moderate / Borderline"
            else:
                risk_cat = "Low Risk"

            if is_pos:
                detected.append(disease)
            elif prob >= (thr - self.borderline_margin):
                borderline_hits.append(disease)

            explanation = explain_ecg_prediction(
                model=expert_model,
                raw_signal=raw_signal,
                ecg_id=ecg_id,
                fs=fs,
                metadata=metadata,
            )

            assessments[disease] = DiseaseAssessment(
                disease=disease,
                description=SUPERCLASS_DESCRIPTIONS.get(disease, disease),
                probability=prob,
                threshold=thr,
                is_positive=is_pos,
                risk_category=risk_cat,
                dominant_territory=explanation.dominant_territory,
                top_leads=explanation.top_contributing_leads,
                explanation=explanation,
            )

        # Sort detected conditions by highest probability first
        detected.sort(key=lambda d: assessments[d].probability, reverse=True)

        # 3. Aggregate Unified Clinical Verdict
        max_prob = max(a.probability for a in assessments.values())
        if detected:
            status = "DIAGNOSIS_READY"
            summary_parts = [f"{d} ({assessments[d].probability * 100:.1f}%)" for d in detected]
            primary_summary = "Detected Pattern(s): " + ", ".join(summary_parts)
        elif max_prob < self.normal_cutoff and not borderline_hits:
            status = "DIAGNOSIS_READY"
            detected = ["NORM"]
            primary_summary = "NORM — Normal ECG (No major pathological superclass detected)"
        else:
            status = "UNCERTAIN_BORDERLINE"
            if borderline_hits:
                primary_summary = (
                    "Uncertain / Borderline findings near threshold for: "
                    + ", ".join(borderline_hits)
                    + ". Recommend clinical review."
                )
            else:
                primary_summary = "Uncertain / Ambiguous ECG pattern. Recommend clinical review."

        return MainDiagnosisReport(
            ecg_id=ecg_id,
            status=status,
            detected_conditions=detected,
            primary_summary=primary_summary,
            disease_assessments=assessments,
            signal_quality=integrity_report,
            metadata=metadata,
        )
