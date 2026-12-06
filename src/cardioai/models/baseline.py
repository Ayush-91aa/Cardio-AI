"""
CardioAI - Reproducible Baseline & Disease-Expert Training Pipeline
===================================================================
Supports training both the single MI baseline and the modular One-vs-Rest
disease expert classifiers ('MI', 'STTC', 'CD', 'HYP'):
  1. Patient-stratified split: Folds 1-7 train, Fold 8 validation (threshold tuning),
     Folds 9-10 held-out test set (0% patient leakage).
  2. Vectorized preprocessing (0.5 - 40 Hz Butterworth bandpass + Z-score normalization).
  3. Cached 144-feature matrix in data/processed/ptbxl_100hz_features_cache.npz
     so multi-disease training completes in seconds.
  4. Class-balanced Logistic Regression with StandardScaler + validation threshold tuning.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure 'src' is importable
_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.data.loader import load_dataset_records, load_multilabel_dataset
from cardioai.data.ptbxl_schema import (
    DIAGNOSTIC_SUPERCLASSES,
    load_scp_statements,
    get_diagnostic_superclass_mapping,
)
from cardioai.evaluation.metrics import compute_clinical_metrics, print_clinical_report
from cardioai.models.classifier import CardioAIBaselineClassifier
from cardioai.preprocessing.features import extract_features_batch
from cardioai.preprocessing.filters import preprocess_batch, preprocess_ecg


EXPERT_DISEASES = ["MI", "STTC", "CD", "HYP"]


def tune_classification_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    min_threshold: float = 0.30,
    max_threshold: float = 0.75,
) -> float:
    """
    Selects the probability threshold on Validation Fold 8 that maximizes F1 score.
    Never touches held-out Test Folds 9-10.
    """
    if len(np.unique(y_val)) < 2:
        return 0.5

    prob_pos = y_val_prob[:, 1] if y_val_prob.ndim == 2 else y_val_prob
    best_thr = 0.5
    best_f1 = -1.0

    for thr in np.linspace(min_threshold, max_threshold, 46):
        preds = (prob_pos >= thr).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)

    return round(best_thr, 4)


def build_or_load_feature_cache(
    max_records: Optional[int] = None,
    force_rebuild: bool = False,
    chunk_size: int = 2000,
) -> Dict[str, Any]:
    """
    Loads preprocessed 144-dim features and multi-label targets for all locally
    available PTB-XL 100 Hz records, caching to disk for instant multi-expert training.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    data_dir = repo_root / "data" / "raw" / "ptbxl"
    cache_path = repo_root / "data" / "processed" / "ptbxl_100hz_features_cache.npz"

    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    if not db_path.is_file() or not scp_path.is_file():
        raise FileNotFoundError("PTB-XL metadata CSV files not found. Run downloader.py first.")

    db_df = pd.read_csv(db_path, index_col="ecg_id")
    scp_df = load_scp_statements(scp_path)
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    # Count locally available records to see if cache is stale
    if cache_path.is_file() and not force_rebuild and max_records is None:
        cached = np.load(cache_path, allow_pickle=False)
        local_dat_count = sum(
            1
            for _, row in db_df.iterrows()
            if (data_dir / f"{row['filename_lr']}.dat").is_file()
            and (data_dir / f"{row['filename_lr']}.hea").is_file()
        )
        if (
            int(len(cached["ecg_ids"])) == local_dat_count
            and "cache_version" in cached
            and int(cached["cache_version"]) == 2
        ):
            print(f"[+] Loaded feature cache: {cache_path.name} ({len(cached['ecg_ids'])} records)")
            return {
                "X_features": cached["X_features"],
                "Y_labels": cached["Y_labels"],
                "strat_folds": cached["strat_folds"],
                "ecg_ids": cached["ecg_ids"],
                "superclasses": list(DIAGNOSTIC_SUPERCLASSES),
            }

    print("[*] Loading raw 100 Hz waveforms and extracting multi-label features...")
    X_raw, Y_all, available_meta = load_multilabel_dataset(
        db_df,
        base_dir=data_dir,
        max_records=max_records,
        code_to_super=code_to_super,
        target_superclasses=list(DIAGNOSTIC_SUPERCLASSES),
    )
    n_total = len(X_raw)
    print(f"[+] Loaded {n_total} records (Shape: {X_raw.shape}). Preprocessing & extracting features...")

    feature_chunks = []
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        # Keep physical mV ECG amplitudes after 0.5-40 Hz bandpass filtering
        proc_chunk = preprocess_batch(X_raw[start:end], fs=100.0, normalize=False)
        feat_chunk = extract_features_batch(proc_chunk, fs=100.0)
        feature_chunks.append(feat_chunk)

    X_features = np.vstack(feature_chunks).astype(np.float32)
    strat_folds = available_meta["strat_fold"].to_numpy(dtype=np.int32)
    ecg_ids = available_meta.index.to_numpy(dtype=np.int32)

    if max_records is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            X_features=X_features,
            Y_labels=Y_all.astype(np.int32),
            strat_folds=strat_folds,
            ecg_ids=ecg_ids,
            cache_version=np.array(2, dtype=np.int32),
        )
        print(f"[+] Saved feature cache to: {cache_path}")

    return {
        "X_features": X_features,
        "Y_labels": Y_all.astype(np.int32),
        "strat_folds": strat_folds,
        "ecg_ids": ecg_ids,
        "superclasses": list(DIAGNOSTIC_SUPERCLASSES),
    }


def train_disease_expert(
    target_disease: str,
    dataset_bundle: Dict[str, Any],
    c_param: float = 0.5,
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Trains and evaluates a single specialist binary classifier for target_disease
    (e.g. 'MI', 'STTC', 'CD', 'HYP') using Folds 1-7 train, Fold 8 val, Folds 9-10 test.
    """
    superclasses = dataset_bundle["superclasses"]
    if target_disease not in superclasses:
        raise ValueError(f"Unknown superclass '{target_disease}'. Expected one of {superclasses}.")

    col_idx = superclasses.index(target_disease)
    X_feat = dataset_bundle["X_features"]
    y_target = dataset_bundle["Y_labels"][:, col_idx]
    folds = dataset_bundle["strat_folds"]

    train_mask = np.isin(folds, [1, 2, 3, 4, 5, 6, 7])
    val_mask = folds == 8
    test_mask = np.isin(folds, [9, 10])

    # Fallback if working on a tiny subset without Fold 8 or 9-10
    if np.sum(val_mask) == 0 or np.sum(test_mask) == 0:
        from sklearn.model_selection import train_test_split
        idx_all = np.arange(len(y_target))
        train_idx, temp_idx = train_test_split(
            idx_all, test_size=0.30, random_state=42,
            stratify=y_target if len(np.unique(y_target)) > 1 else None,
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.50, random_state=42,
            stratify=y_target[temp_idx] if len(np.unique(y_target[temp_idx])) > 1 else None,
        )
        train_mask = np.isin(idx_all, train_idx)
        val_mask = np.isin(idx_all, val_idx)
        test_mask = np.isin(idx_all, test_idx)

    X_train, y_train = X_feat[train_mask], y_target[train_mask]
    X_val, y_val = X_feat[val_mask], y_target[val_mask]
    X_test, y_test = X_feat[test_mask], y_target[test_mask]

    model = CardioAIBaselineClassifier(
        c_param=c_param,
        max_iter=1000,
        random_state=42,
        target_superclass=target_disease,
        normalize_signals=False,
    )
    model.fit(X_train, y_train)

    # Tune threshold on Validation Fold 8
    val_prob = model.predict_proba(X_val)
    best_thr = tune_classification_threshold(y_val, val_prob)
    model.optimal_threshold = best_thr

    # Evaluate strictly on Held-Out Test Folds 9-10
    y_test_prob = model.predict_proba(X_test)
    y_test_pred = model.predict(X_test)

    metrics = compute_clinical_metrics(y_test, y_test_pred, y_test_prob)
    metrics["optimal_threshold"] = best_thr
    print_clinical_report(
        metrics,
        title=f"CardioAI {target_disease} Expert Model (Threshold={best_thr:.2f})",
        positive_label=target_disease,
    )

    if save_model:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        models_dir = repo_root / "models" / "saved"
        expert_path = models_dir / f"{target_disease.lower()}_model.joblib"
        model.save(expert_path)
        if target_disease == "MI":
            # Keep legacy path updated too
            model.save(models_dir / "baseline_mi_model.joblib")

    return {
        "disease": target_disease,
        "model": model,
        "metrics": metrics,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
    }


def train_all_experts(
    diseases: Optional[List[str]] = None,
    max_records: Optional[int] = None,
    c_param: float = 0.5,
    force_rebuild_cache: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Trains all modular disease expert models ('MI', 'STTC', 'CD', 'HYP')
    from a single cached feature extraction pass.
    """
    if diseases is None:
        diseases = list(EXPERT_DISEASES)

    print("\n" + "=" * 70)
    print(" CardioAI - Multi-Expert Modular Training Suite")
    print("=" * 70)

    bundle = build_or_load_feature_cache(
        max_records=max_records,
        force_rebuild=force_rebuild_cache,
    )

    results = {}
    for disease in diseases:
        print(f"\n>>> Training Expert Specialist: {disease} <<<")
        results[disease] = train_disease_expert(
            target_disease=disease,
            dataset_bundle=bundle,
            c_param=c_param,
            save_model=True,
        )

    print("\n" + "=" * 70)
    print(" SUMMARY ACROSS ALL EXPERT MODELS (Held-Out Folds 9-10)")
    print("=" * 70)
    print(f"{'Model':<10} | {'Pos Test':<9} | {'Sens':<8} | {'Spec':<8} | {'F1':<7} | {'ROC-AUC':<8} | {'Thr'}")
    print("-" * 70)
    for dis, res in results.items():
        m = res["metrics"]
        pos = m["sample_counts"]["actual_mi"]
        auc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
        print(
            f"{dis:<10} | {pos:<9} | {m['sensitivity']*100:6.2f}%  | "
            f"{m['specificity']*100:6.2f}%  | {m['f1_score']:.4f}  | {auc_str:<8} | {m['optimal_threshold']:.2f}"
        )
    print("=" * 70)
    return results


def run_baseline_pipeline(
    max_records: Optional[int] = None,
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Backward-compatible entry point for running the single MI baseline pipeline.
    """
    bundle = build_or_load_feature_cache(max_records=max_records)
    return train_disease_expert("MI", bundle, c_param=0.5, save_model=save_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CardioAI Disease Expert Trainer")
    parser.add_argument("--all-experts", action="store_true", help="Train MI, STTC, CD, and HYP expert models")
    parser.add_argument("--disease", type=str, default="MI", help="Single superclass to train (default: MI)")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on records to load")
    parser.add_argument("--c-param", type=float, default=0.5, help="LogisticRegression inverse regularization C")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild of feature cache")
    args = parser.parse_args()

    try:
        if args.all_experts:
            train_all_experts(
                max_records=args.max_records,
                c_param=args.c_param,
                force_rebuild_cache=args.rebuild_cache,
            )
        else:
            bundle = build_or_load_feature_cache(
                max_records=args.max_records,
                force_rebuild=args.rebuild_cache,
            )
            train_disease_expert(args.disease.upper(), bundle, c_param=args.c_param)
    except Exception as exc:
        print(f"\n[-] Execution failed: {exc}", file=sys.stderr)
        sys.exit(1)
