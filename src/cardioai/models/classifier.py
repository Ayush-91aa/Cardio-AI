"""
CardioAI - Standardized Classifier Container
============================================
Defined in a dedicated importable module so joblib/pickle serialization
always binds to 'cardioai.models.classifier.CardioAIBaselineClassifier'
rather than '__main__'.
"""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CardioAIBaselineClassifier:
    """
    Standardized Scikit-Learn binary classifier for CardioAI.
    Uses StandardScaler + Balanced Logistic Regression, with a
    validation-tuned decision threshold.
    """

    def __init__(
        self,
        c_param: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
        target_superclass: str = "MI",
        optimal_threshold: float = 0.5,
        normalize_signals: bool = False,
    ):
        self.c_param = c_param
        self.max_iter = max_iter
        self.random_state = random_state
        self.target_superclass = target_superclass
        self.optimal_threshold = float(optimal_threshold)
        self.normalize_signals = bool(normalize_signals)
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=self.c_param,
                class_weight="balanced",
                max_iter=self.max_iter,
                solver="lbfgs",
                random_state=self.random_state,
            )),
        ])
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CardioAIBaselineClassifier":
        self.pipeline.fit(X, y)
        # Guard against any near-zero variance feature amplifying floating-point jitter
        scaler = self.pipeline.named_steps["scaler"]
        clf = self.pipeline.named_steps["clf"]
        near_constant = scaler.scale_ < 1e-5
        if np.any(near_constant):
            clf.coef_[:, near_constant] = 0.0
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        return self.pipeline.predict_proba(X)

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        thr = self.optimal_threshold if threshold is None else float(threshold)
        probs = self.predict_proba(X)[:, 1]
        return (probs >= thr).astype(int)

    def save(self, filepath: Path) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        print(f"[+] Model artifact saved to: {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> "CardioAIBaselineClassifier":
        return joblib.load(filepath)
