"""
CardioAI - Interactive Clinical Prediction & Explainability Demo Script
========================================================================
Runs either the full Multi-Expert Main Router (MI, STTC, CD, HYP -> MAIN MODEL)
or a single disease specialist model, printing a clinical report and saving a
12-lead ECG explanation chart.

Usage:
    # Run Main Model across all 4 diseases on a random MI case:
    python scripts/predict_and_explain.py --sample-mi

    # Run Main Model on a Normal case:
    python scripts/predict_and_explain.py --sample-norm

    # Analyze a specific ECG ID:
    python scripts/predict_and_explain.py --ecg-id 15578
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add repo root and src to path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.data.loader import load_ptbxl_record
from cardioai.data.ptbxl_schema import (
    load_scp_statements,
    get_diagnostic_superclass_mapping,
    parse_scp_codes,
    map_record_superclasses,
)
from cardioai.evaluation.explain import explain_ecg_prediction
from cardioai.evaluation.visualizer import plot_ecg_explanation_report
from cardioai.models.baseline import CardioAIBaselineClassifier, EXPERT_DISEASES
from cardioai.models.ensemble import CardioAIMainRouter


def main():
    parser = argparse.ArgumentParser(description="CardioAI Clinical Prediction & Lead Explainability")
    parser.add_argument("--ecg-id", type=int, default=None, help="Specific ecg_id to analyze")
    parser.add_argument("--sample-mi", action="store_true", help="Randomly sample a true positive MI case")
    parser.add_argument("--sample-norm", action="store_true", help="Randomly sample a true normal/non-MI case")
    parser.add_argument("--single-mi", action="store_true", help="Force legacy single MI model only")
    parser.add_argument("--output-dir", type=str, default="reports/figures", help="Folder to save figure")
    args = parser.parse_args()

    data_dir = _REPO_ROOT / "data" / "raw" / "ptbxl"
    models_dir = _REPO_ROOT / "models" / "saved"
    output_dir = _REPO_ROOT / args.output_dir

    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    df = pd.read_csv(db_path, index_col="ecg_id")
    scp_df = load_scp_statements(scp_path)
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    # Find locally downloaded records
    locally_available = [
        ecg_id
        for ecg_id, row in df.iterrows()
        if (data_dir / f"{row['filename_lr']}.dat").is_file()
        and (data_dir / f"{row['filename_lr']}.hea").is_file()
    ]

    if not locally_available:
        print("[-] No waveform records found locally. Please run downloader.py first.")
        sys.exit(1)

    target_ecg_id = args.ecg_id
    if args.sample_mi or args.sample_norm:
        local_df = df.loc[locally_available].copy()
        super_series = local_df["scp_codes"].apply(
            lambda sc: map_record_superclasses(parse_scp_codes(sc), code_to_super)
        )
        if args.sample_mi:
            mi_ids = local_df[super_series.apply(lambda s: "MI" in s)].index.tolist()
            target_ecg_id = int(np.random.choice(mi_ids)) if mi_ids else locally_available[0]
        elif args.sample_norm:
            norm_ids = local_df[super_series.apply(lambda s: s == {"NORM"})].index.tolist()
            target_ecg_id = int(np.random.choice(norm_ids)) if norm_ids else locally_available[0]

    if target_ecg_id is None:
        target_ecg_id = locally_available[0]

    if target_ecg_id not in locally_available:
        print(f"[-] ECG #{target_ecg_id} is not present in local downloaded files.")
        sys.exit(1)

    print(f"[*] Loading 12-lead waveforms for ECG #{target_ecg_id}...")
    record = load_ptbxl_record(target_ecg_id, df, base_dir=data_dir, code_to_super=code_to_super)

    gt_classes = ", ".join(record.superclasses) if record.superclasses else "None"
    meta_info = {
        "ground_truth": gt_classes,
        "superclasses": gt_classes,
        "scp_codes": str(record.metadata.get("scp_codes", "")),
        "age": record.metadata.get("age", "N/A"),
        "sex": "Male" if record.metadata.get("sex") == 1 else "Female",
    }

    has_multi_experts = all((models_dir / f"{d.lower()}_model.joblib").is_file() for d in EXPERT_DISEASES)

    if has_multi_experts and not args.single_mi:
        print("[*] Loading CardioAI Main Orchestrator (MI, STTC, CD, HYP specialists)...")
        router = CardioAIMainRouter.from_directory(models_dir)
        report = router.diagnose(record.signal, ecg_id=record.ecg_id, fs=record.fs, metadata=meta_info)

        print("\n" + "=" * 72)
        print(" CARDIOAI MAIN MODEL — MULTI-EXPERT DIAGNOSTIC REPORT")
        print("=" * 72)
        print(f"Record ID           : ECG #{record.ecg_id} (Patient #{record.patient_id})")
        print(f"Demographics        : Age {meta_info['age']}, Sex {meta_info['sex']}")
        print(f"Ground Truth Labels : [{gt_classes}]")
        sqi = report.signal_quality
        print(f"Backend Engine      : {report.backend_type}")
        print(f"Signal Quality (SQI): {sqi.get('sqi_score', 0)*100:.0f}% [{sqi.get('grade', 'N/A')}]")
        if sqi.get("warnings"):
            print(f"SQI Warnings        : {'; '.join(sqi['warnings'])}")
        print(f"Router Status       : {report.status}")
        print(f"Primary Verdict     : {report.primary_summary}")
        print("-" * 72)

        if report.disease_assessments:
            print("Specialist Model Breakdown:")
            for dis, a in report.disease_assessments.items():
                flag = "POSITIVE" if a.is_positive else "negative"
                bar = "█" * int(a.probability * 25)
                print(
                    f"  * {dis:<5} | Prob: {a.probability*100:5.1f}% (Thr {a.threshold*100:4.1f}%) "
                    f"[{flag:<8}] | {a.dominant_territory:<18} | {bar}"
                )
            print("=" * 72)

            # Plot explanation for the highest-probability condition (or MI if tied)
            top_dis = max(report.disease_assessments.keys(), key=lambda d: report.disease_assessments[d].probability)
            top_expl = report.disease_assessments[top_dis].explanation
            out_img = output_dir / f"ecg_{record.ecg_id}_{top_dis.lower()}_explanation.png"
            plot_ecg_explanation_report(record.signal, top_expl, output_path=out_img, fs=record.fs)
            print(f"\n[SUCCESS] Top specialist explanation chart saved to:\n  --> {out_img}")
    else:
        model_file = models_dir / "baseline_mi_model.joblib"
        if not model_file.is_file():
            print(f"[-] Trained model not found at {model_file}. Run baseline.py first.")
            sys.exit(1)

        model = CardioAIBaselineClassifier.load(model_file)
        explanation = explain_ecg_prediction(
            model=model,
            raw_signal=record.signal,
            ecg_id=record.ecg_id,
            fs=record.fs,
            metadata=meta_info,
        )
        print("\n" + "=" * 65)
        print(" CARDIOAI CLINICAL EXPLAINABILITY REPORT (MI BASELINE)")
        print("=" * 65)
        print(f"Record ID           : ECG #{record.ecg_id} (Patient #{record.patient_id})")
        print(f"Ground Truth Label  : [{gt_classes}]")
        print(f"Predicted Diagnosis : {explanation.predicted_label.upper()}")
        print(f"MI Risk Probability : {explanation.mi_probability * 100:.2f}% [{explanation.risk_category}]")
        print(f"Dominant Territory  : {explanation.dominant_territory}")
        print(f"Top Focus Leads     : {', '.join(explanation.top_contributing_leads)}")
        print("=" * 65)

        out_img = output_dir / f"ecg_{record.ecg_id}_explanation.png"
        plot_ecg_explanation_report(record.signal, explanation, output_path=out_img, fs=record.fs)


if __name__ == "__main__":
    main()
