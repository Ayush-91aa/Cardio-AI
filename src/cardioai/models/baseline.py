"""
CardioAI - Reproducible Baseline Machine Learning Pipeline (Phase 1)
=====================================================================
Implements the baseline classifier for PTB-XL Myocardial Infarction (MI) detection:
  1. Patient-stratified split: Folds 1-8 for training/validation, Folds 9-10 for test.
  2. Signal preprocessing: Butterworth bandpass (0.5 - 40 Hz) + per-lead normalization.
  3. Feature extraction: 144 statistical time/frequency features across 12 leads.
  4. Classifier: Class-balanced Logistic Regression / Linear SVM with StandardScaler.
  5. Evaluation: Sensitivity, Specificity, ROC-AUC, and Confusion Matrix.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure 'src' is importable
_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.data.loader import load_dataset_records
from cardioai.data.ptbxl_schema import load_scp_statements, get_diagnostic_superclass_mapping
from cardioai.evaluation.metrics import compute_clinical_metrics, print_clinical_report
from cardioai.preprocessing.features import extract_features_batch
from cardioai.preprocessing.filters import preprocess_ecg


class CardioAIBaselineClassifier:
    """
    Standardized Scikit-Learn baseline classifier for CardioAI.
    Uses StandardScaler + Balanced Logistic Regression.
    """

    def __init__(self, c_param: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.c_param = c_param
        self.max_iter = max_iter
        self.random_state = random_state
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
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        return self.pipeline.predict_proba(X)

    def save(self, filepath: Path) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        print(f"[+] Model artifact saved to: {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> "CardioAIBaselineClassifier":
        return joblib.load(filepath)


def run_baseline_pipeline(
    max_records: Optional[int] = None,
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Executes the complete baseline training & evaluation pipeline.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    data_dir = repo_root / "data" / "raw" / "ptbxl"
    models_dir = repo_root / "models" / "saved"

    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"

    if not db_path.is_file() or not scp_path.is_file():
        raise FileNotFoundError("PTB-XL metadata CSV files not found. Run downloader.py first.")

    print("\n" + "=" * 70)
    print(" CardioAI - Baseline MI Pipeline Runner")
    print("=" * 70)

    # 1. Load metadata & mapping
    db_df = pd.read_csv(db_path, index_col="ecg_id")
    scp_df = load_scp_statements(scp_path)
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    # 2. Load available raw waveforms
    print("[*] Loading available 100 Hz ECG waveforms...")
    X_raw, y_all, available_meta = load_dataset_records(
        db_df, base_dir=data_dir, max_records=max_records, code_to_super=code_to_super
    )
    print(f"[+] Loaded {len(X_raw)} records (Shape: {X_raw.shape}, Positive MI: {int(np.sum(y_all == 1))})")

    # 3. Stratified Train / Test Split by PTB-XL 'strat_fold'
    # Folds 1-8: Train/Val (80%), Folds 9-10: Test (20%)
    train_mask = available_meta["strat_fold"].isin([1, 2, 3, 4, 5, 6, 7, 8]).values
    test_mask = available_meta["strat_fold"].isin([9, 10]).values

    # Fallback for very small subsets if folds 9/10 have no records in subset
    if np.sum(test_mask) == 0 or np.sum(train_mask) == 0:
        print("[!] Warning: Held-out folds 9-10 not found in available sample. Using 80/20 random stratified split.")
        from sklearn.model_selection import train_test_split
        train_idx, test_idx = train_test_split(
            np.arange(len(y_all)), test_size=0.25, random_state=42, stratify=y_all if len(np.unique(y_all)) > 1 else None
        )
        train_mask = np.zeros(len(y_all), dtype=bool)
        train_mask[train_idx] = True
        test_mask = np.zeros(len(y_all), dtype=bool)
        test_mask[test_idx] = True

    X_train_raw, y_train = X_raw[train_mask], y_all[train_mask]
    X_test_raw, y_test = X_raw[test_mask], y_all[test_mask]

    print(f"[*] Train set: {len(X_train_raw)} records | Test set: {len(X_test_raw)} records")

    # 4. Preprocessing: Bandpass Filter (0.5 - 40 Hz) + Normalization
    print("[*] Applying 0.5 - 40 Hz Butterworth filtering and Z-score normalization...")
    X_train_proc = np.stack([preprocess_ecg(sig)[0] for sig in X_train_raw], axis=0)
    X_test_proc = np.stack([preprocess_ecg(sig)[0] for sig in X_test_raw], axis=0)

    # 5. Feature Extraction: 144 features per ECG
    print("[*] Extracting 144 time & frequency domain features across 12 leads...")
    X_train_feat = extract_features_batch(X_train_proc, fs=100.0)
    X_test_feat = extract_features_batch(X_test_proc, fs=100.0)

    # 6. Train Baseline Model
    print("[*] Fitting class-balanced Logistic Regression model...")
    model = CardioAIBaselineClassifier(c_param=1.0, max_iter=1000, random_state=42)
    model.fit(X_train_feat, y_train)

    # 7. Evaluate on Held-Out Test Set
    print("[*] Generating predictions on held-out test records...")
    y_pred = model.predict(X_test_feat)
    y_prob = model.predict_proba(X_test_feat)

    metrics = compute_clinical_metrics(y_test, y_pred, y_prob)
    print_clinical_report(metrics, title="CardioAI Baseline MI Evaluation (PTB-XL)")

    # 8. Save Artifact
    if save_model:
        model_path = models_dir / "baseline_mi_model.joblib"
        model.save(model_path)

    return {
        "model": model,
        "metrics": metrics,
        "n_train": len(X_train_feat),
        "n_test": len(X_test_feat),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CardioAI Baseline MI Model Runner")
    parser.add_argument("--max-records", type=int, default=None, help="Max records to load")
    args = parser.parse_args()

    try:
        run_baseline_pipeline(max_records=args.max_records)
    except Exception as exc:
        print(f"\n[-] Execution failed: {exc}", file=sys.stderr)
        sys.exit(1)
