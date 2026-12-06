"""
CardioAI - Main Multi-Expert Orchestrator Model (Router & Aggregator)
====================================================================
Implements the modular multi-disease diagnostic architecture:
  1. Full Signal Quality Index (SQI) Gate (detects flatlines, NaNs, baseline drift,
     high-frequency static/EMG noise, and burst artifacts; abstains on poor signals).
  2. Shared preprocessing (0.5 - 40 Hz Butterworth filter).
  3. Parallel routing to four specialist disease models:
       - MI Model   (Myocardial Infarction)
       - STTC Model (ST/T Changes)
       - CD Model   (Conduction Disturbance)
       - HYP Model  (Hypertrophy)
     Automatically prefers PyTorch 1D-ResNet CNN checkpoints (*_cnn.pt) when available
     and falls back to Baseline Logistic Regression (*_model.joblib) otherwise.
  4. Unified Clinical Aggregation (detected conditions, NORM, or UNCERTAIN_BORDERLINE).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from cardioai.data.ptbxl_schema import SUPERCLASS_DESCRIPTIONS
from cardioai.evaluation.explain import PredictionExplanation, explain_ecg_prediction
from cardioai.models.baseline import EXPERT_DISEASES
from cardioai.models.classifier import CardioAIBaselineClassifier
from cardioai.preprocessing.sqi import assess_ecg_sqi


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
    backend_type: str = "Baseline Logistic Regression"
    metadata: Dict[str, Any] = field(default_factory=dict)


class CardioAIMainRouter:
    """
    Main Orchestrator ('MAIN MODEL') that coordinates Signal Quality Index (SQI)
    gating, preprocessing, and all four specialist disease models.
    """

    def __init__(
        self,
        experts: Dict[str, Any],
        normal_cutoff: float = 0.35,
        borderline_margin: float = 0.08,
        backend_type: str = "Baseline Logistic Regression",
    ):
        if not experts:
            raise ValueError("CardioAIMainRouter requires at least one specialist model.")
        self.experts = experts
        self.normal_cutoff = float(normal_cutoff)
        self.borderline_margin = float(borderline_margin)
        self.backend_type = backend_type

    @classmethod
    def from_directory(
        cls,
        models_dir: Optional[Path] = None,
        diseases: Optional[List[str]] = None,
        prefer_cnn: bool = True,
    ) -> "CardioAIMainRouter":
        """
        Loads saved specialist models from models_dir.
        Prefers PyTorch 1D-ResNet checkpoints ({disease}_cnn.pt) if available and prefer_cnn=True,
        otherwise loads baseline joblib models ({disease}_model.joblib).
        """
        if models_dir is None:
            repo_root = Path(__file__).resolve().parent.parent.parent.parent
            models_dir = repo_root / "models" / "saved"

        if diseases is None:
            diseases = list(EXPERT_DISEASES)

        models_dir = Path(models_dir)
        experts: Dict[str, Any] = {}
        missing = []
        used_cnn = False
        used_baseline = False

        for disease in diseases:
            cnn_path = models_dir / f"{disease.lower()}_cnn.pt"
            joblib_path = models_dir / f"{disease.lower()}_model.joblib"

            if prefer_cnn and cnn_path.is_file():
                from cardioai.models.cnn_1d import CardioAICNNExpert
                experts[disease] = CardioAICNNExpert.load(cnn_path)
                used_cnn = True
            elif joblib_path.is_file():
                experts[disease] = CardioAIBaselineClassifier.load(joblib_path)
                used_baseline = True
            else:
                missing.append(str(cnn_path if prefer_cnn else joblib_path))

        if not experts:
            raise FileNotFoundError(
                "No disease expert models found. Train them first with:\n"
                "  python src/cardioai/models/cnn_1d.py --all-experts\n"
                "or:\n"
                "  python src/cardioai/models/baseline.py --all-experts"
            )
        if missing:
            print(f"[!] Warning: Some expert models were not found and skipped: {missing}")

        if used_cnn and not used_baseline:
            backend = "PyTorch 1D-ResNet CNN"
        elif used_cnn and used_baseline:
            backend = "Hybrid (1D-ResNet CNN + Baseline)"
        else:
            backend = "Baseline Logistic Regression"

        return cls(experts=experts, backend_type=backend)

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

        # 1. Full Signal Quality Index (SQI) Gate
        sqi_report = assess_ecg_sqi(raw_signal, fs=fs)
        sqi_dict = sqi_report.to_dict()

        if abstain_on_poor_quality and not sqi_report.is_usable:
            reason = "; ".join(sqi_report.issues_detected or sqi_report.warnings) or f"Low SQI ({sqi_report.sqi_score:.2f})"
            return MainDiagnosisReport(
                ecg_id=ecg_id,
                status="ABSTAINED_POOR_QUALITY",
                detected_conditions=[],
                primary_summary=(
                    f"Prediction Abstained (SQI={sqi_report.sqi_score:.2f}): {reason}. "
                    "Please inspect lead contact and re-record."
                ),
                disease_assessments={},
                signal_quality=sqi_dict,
                backend_type=self.backend_type,
                metadata=metadata,
            )

        # 2. Route ECG to every specialist model
        assessments: Dict[str, DiseaseAssessment] = {}
        detected: List[str] = []
        borderline_hits: List[str] = []

        for disease, expert_model in self.experts.items():
            thr = float(getattr(expert_model, "optimal_threshold", 0.5))

            if hasattr(expert_model, "explain"):
                explanation = expert_model.explain(
                    raw_signal=raw_signal,
                    ecg_id=ecg_id,
                    fs=fs,
                    metadata=metadata,
                )
            else:
                explanation = explain_ecg_prediction(
                    model=expert_model,
                    raw_signal=raw_signal,
                    ecg_id=ecg_id,
                    fs=fs,
                    metadata=metadata,
                )

            prob = float(explanation.mi_probability)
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
            signal_quality=sqi_dict,
            backend_type=self.backend_type,
            metadata=metadata,
        )
