"""
CardioAI - End-to-End Pipeline Sanity & Domain-Shift Verification Script
========================================================================
Tests the complete CardioAI stack across three input modalities:
  (a) Known Normal digital signals (.hea/.dat WFDB and exported .csv)
  (b) Known Abnormal digital signals (MI, STTC, CD, HYP from Folds 9-10)
  (c) 3x4 hospital-style ECG printout images (rendered & digitized) + blur rejection

Prints raw vs. Platt-calibrated probabilities, thresholds, SQI / extraction
SNR (dB), digitized lead correlation, and final router verdicts so you can
confirm calibration consistency and minimal image-vs-signal domain shift.

Usage:
    python verify_ecg_pipeline.py
"""

import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import ImageFilter

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cardioai.api.app import standardize_uploaded_signal
from cardioai.data.loader import load_ptbxl_record
from cardioai.data.ptbxl_schema import get_diagnostic_superclass_mapping, load_scp_statements, map_record_superclasses, parse_scp_codes
from cardioai.models.ensemble import CardioAIMainRouter
from cardioai.preprocessing.filters import preprocess_ecg
from cardioai.preprocessing.image_digitizer import digitize_ecg_image, render_hospital_ecg_printout


def _format_probs(assessments: Dict[str, Any]) -> str:
    parts = []
    for dis in ["MI", "STTC", "CD", "HYP"]:
        a = assessments.get(dis)
        if not a:
            continue
        raw_p = a.explanation.metadata.get("raw_probability", a.probability) if a.explanation and a.explanation.metadata else a.probability
        mark = "*" if a.is_positive else ""
        parts.append(f"{dis}: raw={raw_p*100:4.1f}% cal={a.probability*100:4.1f}%{mark}(thr={a.threshold*100:.0f}%)")
    return " | ".join(parts)


def main() -> int:
    data_dir = REPO_ROOT / "data" / "raw" / "ptbxl"
    db_df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp_df = load_scp_statements(data_dir / "scp_statements.csv")
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    router = CardioAIMainRouter.from_directory(prefer_cnn=True)
    print("=" * 90)
    print(f" CARDIOAI PIPELINE SANITY CHECK | Backend: {router.backend_type}")
    print("=" * 90)

    # Pick known Normal & Abnormal held-out test records (Folds 9-10)
    test_df = db_df[db_df["strat_fold"].isin([9, 10])].copy()
    test_df["superclasses"] = test_df["scp_codes"].apply(
        lambda sc: sorted(list(map_record_superclasses(parse_scp_codes(sc), code_to_super)))
    )

    def _pick(predicate, preferred_id: int = None) -> int:
        if preferred_id and preferred_id in test_df.index and predicate(test_df.loc[preferred_id, "superclasses"]):
            return preferred_id
        for eid, row in test_df.iterrows():
            if predicate(row["superclasses"]):
                rel = row["filename_lr"]
                if (data_dir / f"{rel}.dat").is_file():
                    return int(eid)
        raise RuntimeError("Matching test record not found locally.")

    norm_id = _pick(lambda s: s == ["NORM"])
    mi_id = _pick(lambda s: "MI" in s, preferred_id=39)
    sttc_id = _pick(lambda s: s == ["STTC"])
    cd_id = _pick(lambda s: "CD" in s and "MI" not in s)
    hyp_id = _pick(lambda s: "HYP" in s and "MI" not in s)

    cases: List[tuple[str, int]] = [
        ("NORMAL (WFDB)", norm_id),
        ("MI (WFDB)", mi_id),
        ("STTC (WFDB)", sttc_id),
        ("CD (WFDB)", cd_id),
        ("HYP (WFDB)", hyp_id),
    ]

    print("\n--- (A & B) Digital Signals (Held-Out Test Folds 9-10) ---")
    for label, eid in cases:
        rec = load_ptbxl_record(eid, db_df, base_dir=data_dir, code_to_super=code_to_super)
        rep = router.diagnose(rec.signal, ecg_id=eid, fs=float(rec.fs))
        sqi_pct = rep.signal_quality.get("sqi_score", 0.0) * 100.0
        print(f"[{label:<14}] ECG #{eid:<5} | GT={rec.superclasses} | SQI={sqi_pct:4.0f}% | Verdict={rep.status} {rep.detected_conditions}")
        print(f"    {_format_probs(rep.disease_assessments)}")

    # Also test CSV round-trip on the Normal record
    norm_rec = load_ptbxl_record(norm_id, db_df, base_dir=data_dir, code_to_super=code_to_super)
    csv_buf = io.StringIO()
    np.savetxt(csv_buf, norm_rec.signal, delimiter=",", fmt="%.6f")
    csv_arr = np.loadtxt(io.StringIO(csv_buf.getvalue()), delimiter=",", dtype=np.float32)
    csv_sig = standardize_uploaded_signal(csv_arr, input_fs=100.0)
    csv_rep = router.diagnose(csv_sig, ecg_id=norm_id, fs=100.0)
    print(f"[NORMAL (CSV)  ] ECG #{norm_id:<5} | GT={norm_rec.superclasses} | SQI={csv_rep.signal_quality['sqi_score']*100:4.0f}% | Verdict={csv_rep.status} {csv_rep.detected_conditions}")

    print("\n--- (C) 3x4 Hospital Printout Image Digitization vs. Digital Signal ---")
    for label, eid in [("NORMAL IMG", norm_id), ("MI IMG", mi_id), ("HYP IMG", hyp_id)]:
        rec = load_ptbxl_record(eid, db_df, base_dir=data_dir, code_to_super=code_to_super)
        proc_ref, _ = preprocess_ecg(rec.signal, fs=100.0, normalize=False)
        img = render_hospital_ecg_printout(proc_ref)
        dig = digitize_ecg_image(img)
        assert dig.signal_100hz is not None, f"Digitization unexpectedly rejected clean image for #{eid}"

        corrs = [float(np.corrcoef(proc_ref[:250, ch], dig.signal_100hz[:250, ch])[0, 1]) for ch in range(12)]
        mean_corr = float(np.mean(corrs))
        std_ratios = [float(dig.signal_100hz[:250, ch].std() / (proc_ref[:250, ch].std() + 1e-8)) for ch in range(12)]
        med_scale = float(np.median(std_ratios))

        rep_img = router.diagnose(dig.signal_100hz, ecg_id=eid, fs=100.0)
        snr_db = dig.image_quality.metrics.get("extraction_snr_db", 0.0)
        print(
            f"[{label:<10}] ECG #{eid:<5} | GT={rec.superclasses} | MeanCorr={mean_corr:.3f} | "
            f"ScaleRatio={med_scale:.2f}x | SNR={snr_db:.1f}dB | Verdict={rep_img.status} {rep_img.detected_conditions}"
        )
        print(f"    {_format_probs(rep_img.disease_assessments)}")

    # Blurry photo rejection check
    blur_img = render_hospital_ecg_printout(proc_ref).filter(ImageFilter.GaussianBlur(radius=6.0))
    blur_dig = digitize_ecg_image(blur_img)
    print(f"[BLUR PHOTO] Rejected={not blur_dig.image_quality.is_usable} | Grade={blur_dig.image_quality.grade} | Reasons={blur_dig.image_quality.rejection_reasons}")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
