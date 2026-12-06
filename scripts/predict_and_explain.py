"""
CardioAI - Interactive Clinical Prediction & Explainability Demo Script
========================================================================
Usage:
    # Predict and explain a specific recording:
    python scripts/predict_and_explain.py --ecg-id 1

    # Automatically sample a positive MI case:
    python scripts/predict_and_explain.py --sample-mi

    # Automatically sample a Normal/Non-MI case:
    python scripts/predict_and_explain.py --sample-norm
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.data.loader import load_ptbxl_record
from cardioai.data.ptbxl_schema import load_scp_statements, get_diagnostic_superclass_mapping
from cardioai.evaluation.explain import explain_ecg_prediction
from cardioai.evaluation.visualizer import plot_ecg_explanation_report
from cardioai.models.baseline import CardioAIBaselineClassifier


def main():
    parser = argparse.ArgumentParser(description="CardioAI Clinical Prediction & Lead Explainability")
    parser.add_argument("--ecg-id", type=int, default=None, help="Specific ecg_id to analyze")
    parser.add_argument("--sample-mi", action="store_true", help="Randomly sample a true positive MI case")
    parser.add_argument("--sample-norm", action="store_true", help="Randomly sample a true normal/non-MI case")
    parser.add_argument("--output-dir", type=str, default="reports/figures", help="Folder to save figure")
    args = parser.parse_args()

    data_dir = _REPO_ROOT / "data" / "raw" / "ptbxl"
    models_dir = _REPO_ROOT / "models" / "saved"
    model_file = models_dir / "baseline_mi_model.joblib"
    output_dir = _REPO_ROOT / args.output_dir

    if not model_file.is_file():
        print(f"[-] Trained model not found at {model_file}. Run baseline.py first.")
        sys.exit(1)

    # 1. Load model & metadata
    print("[*] Loading trained CardioAI baseline model...")
    model = CardioAIBaselineClassifier.load(model_file)

    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    df = pd.read_csv(db_path, index_col="ecg_id")
    scp_df = load_scp_statements(scp_path)
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    # Find locally downloaded records
    locally_available = []
    for ecg_id, row in df.iterrows():
        rel = row["filename_lr"]
        if (data_dir / f"{rel}.dat").is_file() and (data_dir / f"{rel}.hea").is_file():
            locally_available.append(ecg_id)

    if not locally_available:
        print("[-] No waveform records found locally. Please run downloader.py first.")
        sys.exit(1)

    target_ecg_id = args.ecg_id

    # Filter by MI or NORM if requested
    if args.sample_mi or args.sample_norm:
        local_df = df.loc[locally_available].copy()
        from cardioai.data.ptbxl_schema import parse_scp_codes, map_record_superclasses

        is_mi_series = local_df["scp_codes"].apply(
            lambda sc: "MI" in map_record_superclasses(parse_scp_codes(sc), code_to_super)
        )
        if args.sample_mi:
            mi_ids = local_df[is_mi_series].index.tolist()
            if mi_ids:
                target_ecg_id = int(np.random.choice(mi_ids))
                print(f"[*] Sampled MI patient record: #{target_ecg_id}")
            else:
                print("[!] No MI records found in local set. Using first available.")
                target_ecg_id = locally_available[0]
        elif args.sample_norm:
            norm_ids = local_df[~is_mi_series].index.tolist()
            if norm_ids:
                target_ecg_id = int(np.random.choice(norm_ids))
                print(f"[*] Sampled Non-MI/Normal patient record: #{target_ecg_id}")
            else:
                target_ecg_id = locally_available[0]

    if target_ecg_id is None:
        target_ecg_id = locally_available[0]

    if target_ecg_id not in locally_available:
        print(f"[-] ECG #{target_ecg_id} is not present in local downloaded files.")
        print(f"    Locally available count: {len(locally_available)} records.")
        sys.exit(1)

    # 2. Load ECG recording
    print(f"[*] Loading 12-lead waveforms for ECG #{target_ecg_id}...")
    record = load_ptbxl_record(target_ecg_id, df, base_dir=data_dir, code_to_super=code_to_super)

    # 3. Ground truth details
    gt_label = "Myocardial Infarction (MI)" if record.is_mi else "Normal / Non-MI"
    meta_info = {
        "ground_truth": gt_label,
        "superclasses": ", ".join(record.superclasses) if record.superclasses else "None",
        "scp_codes": str(record.metadata.get("scp_codes", "")),
        "age": record.metadata.get("age", "N/A"),
        "sex": "Male" if record.metadata.get("sex") == 1 else "Female",
    }

    # 4. Explain prediction
    print("[*] Running inference and extracting lead attributions...")
    explanation = explain_ecg_prediction(
        model=model,
        raw_signal=record.signal,
        ecg_id=record.ecg_id,
        fs=record.fs,
        metadata=meta_info,
    )

    # 5. Print CLI Diagnostic Report
    print("\n" + "=" * 65)
    print(" CARDIOAI CLINICAL EXPLAINABILITY REPORT")
    print("=" * 65)
    print(f"Record ID           : ECG #{record.ecg_id} (Patient #{record.patient_id})")
    print(f"Demographics        : Age {meta_info['age']}, Sex {meta_info['sex']}")
    print(f"Ground Truth Label  : {gt_label} [{meta_info['superclasses']}]")
    print("-" * 65)
    print(f"Predicted Diagnosis : {explanation.predicted_label.upper()}")
    print(f"MI Risk Probability : {explanation.mi_probability * 100:.2f}% [{explanation.risk_category}]")
    print(f"Dominant Territory  : {explanation.dominant_territory}")
    print(f"Top Focus Leads     : {', '.join(explanation.top_contributing_leads)}")
    print("-" * 65)
    print("Coronary Territory Attribution Breakdown:")
    for terr, pct in explanation.territory_attributions.items():
        bar_len = int(pct / 2.5)
        bar_str = "█" * bar_len
        print(f"  * {terr:<20}: {pct:5.1f}%  {bar_str}")
    print("=" * 65)

    # 6. Render & Save Visualization
    out_img = output_dir / f"ecg_{record.ecg_id}_explanation.png"
    plot_ecg_explanation_report(record.signal, explanation, output_path=out_img, fs=record.fs)

    print(f"\n[SUCCESS] Diagnostic report image generated:")
    print(f"  --> {out_img}")


if __name__ == "__main__":
    main()
