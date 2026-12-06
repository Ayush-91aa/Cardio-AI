"""
CardioAI - FastAPI Inference & Explainability Server (Phase 3)
==============================================================
Provides REST endpoints and an interactive clinical research dashboard for
12-lead digital ECG upload (.csv, .npy, .hea/.dat) and PTB-XL sample inspection.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import wfdb
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from scipy import signal as scipy_signal

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.api.narrator import answer_followup_question, build_plain_narrative

from cardioai.data.loader import load_ptbxl_record, reorder_leads_to_standard
from cardioai.data.ptbxl_schema import (
    STANDARD_12_LEADS,
    get_diagnostic_superclass_mapping,
    load_scp_statements,
    map_record_superclasses,
    parse_scp_codes,
)
from cardioai.models.ensemble import CardioAIMainRouter, MainDiagnosisReport
from cardioai.preprocessing.filters import preprocess_ecg
from cardioai.preprocessing.image_digitizer import (
    digitize_ecg_image,
    render_hospital_ecg_printout,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "raw" / "ptbxl"
MODELS_DIR = REPO_ROOT / "models" / "saved"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="CardioAI Clinical Research API",
    description="Explainable & Reliable Multi-Expert 12-Lead ECG Analysis Platform",
    version="0.2.0",
)

_STATE: Dict[str, Any] = {
    "router": None,
    "db_df": None,
    "code_to_super": None,
}


def get_router() -> CardioAIMainRouter:
    if _STATE["router"] is None:
        _STATE["router"] = CardioAIMainRouter.from_directory(MODELS_DIR, prefer_cnn=True)
    return _STATE["router"]


def get_metadata() -> tuple[Optional[pd.DataFrame], Optional[Dict[str, str]]]:
    if _STATE["db_df"] is None:
        db_path = DATA_DIR / "ptbxl_database.csv"
        scp_path = DATA_DIR / "scp_statements.csv"
        if db_path.is_file() and scp_path.is_file():
            _STATE["db_df"] = pd.read_csv(db_path, index_col="ecg_id")
            scp_df = load_scp_statements(scp_path)
            _STATE["code_to_super"] = get_diagnostic_superclass_mapping(scp_df)
    return _STATE["db_df"], _STATE["code_to_super"]


def standardize_uploaded_signal(
    arr: np.ndarray,
    input_fs: float = 100.0,
    target_fs: float = 100.0,
    target_samples: int = 1000,
) -> np.ndarray:
    """Validates 12-lead shape, resamples to 100 Hz if needed, and aligns to 10s (1000 samples)."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D ECG matrix, got shape {arr.shape}.")

    if arr.shape[1] != 12 and arr.shape[0] == 12:
        arr = arr.T

    if arr.shape[1] != 12:
        raise ValueError(f"Expected 12 ECG leads, got shape {arr.shape}.")

    if input_fs <= 0:
        raise ValueError("Sampling rate must be positive.")

    if abs(input_fs - target_fs) > 1e-3:
        new_len = max(int(round(arr.shape[0] * (target_fs / input_fs))), 1)
        arr = scipy_signal.resample(arr, new_len, axis=0).astype(np.float32)

    if arr.shape[0] > target_samples:
        start = (arr.shape[0] - target_samples) // 2
        arr = arr[start : start + target_samples]
    elif arr.shape[0] < target_samples:
        pad_len = target_samples - arr.shape[0]
        arr = np.pad(arr, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)

    return arr


def _format_diagnosis_response(
    raw_signal: np.ndarray,
    report: MainDiagnosisReport,
    fs: float = 100.0,
) -> Dict[str, Any]:
    """Serializes waveform, SQI, expert predictions, and attributions to JSON."""
    filtered_sig, _ = preprocess_ecg(raw_signal, fs=fs, normalize=False)

    assessments_json = {}
    top_disease = None
    top_prob = -1.0
    for dis, a in report.disease_assessments.items():
        if a.probability > top_prob:
            top_prob = a.probability
            top_disease = dis

        lead_attr_json = {}
        territory_json = {}
        temporal_saliency = None
        raw_prob = a.probability
        if a.explanation is not None:
            lead_attr_json = {
                l: round(attr.relative_importance_pct, 2)
                for l, attr in a.explanation.lead_attributions.items()
            }
            territory_json = {
                k: round(v, 2) for k, v in a.explanation.territory_attributions.items()
            }
            if a.explanation.metadata:
                if "temporal_saliency" in a.explanation.metadata:
                    temporal_saliency = [round(float(v), 3) for v in a.explanation.metadata["temporal_saliency"]]
                if "raw_probability" in a.explanation.metadata:
                    raw_prob = float(a.explanation.metadata["raw_probability"])

        assessments_json[dis] = {
            "disease": a.disease,
            "description": a.description,
            "probability": round(a.probability, 4),
            "raw_probability": round(raw_prob, 4),
            "threshold": round(a.threshold, 4),
            "is_positive": a.is_positive,
            "risk_category": a.risk_category,
            "dominant_territory": a.dominant_territory,
            "top_leads": a.top_leads,
            "lead_attributions": lead_attr_json,
            "territory_attributions": territory_json,
            "temporal_saliency": temporal_saliency,
        }

    # Pick primary attribution for plot highlighting
    primary_expl = assessments_json[top_disease] if top_disease and top_disease in assessments_json else None

    leads_waveform = {
        lead_name: [round(float(v), 4) for v in filtered_sig[:, idx]]
        for idx, lead_name in enumerate(STANDARD_12_LEADS)
    }

    payload = {
        "ecg_id": report.ecg_id,
        "status": report.status,
        "backend_type": report.backend_type,
        "detected_conditions": report.detected_conditions,
        "primary_summary": report.primary_summary,
        "signal_quality": report.signal_quality,
        "metadata": {
            k: v
            for k, v in report.metadata.items()
            if k != "temporal_saliency"
        },
        "assessments": assessments_json,
        "primary_explanation": primary_expl,
        "sampling_rate": fs,
        "n_samples": int(filtered_sig.shape[0]),
        "leads": list(STANDARD_12_LEADS),
        "waveforms": leads_waveform,
    }
    payload["narrative"] = {
        "en": build_plain_narrative(payload, language="en"),
        "hinglish": build_plain_narrative(payload, language="hinglish"),
    }
    return payload


@app.get("/")
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health_check():
    router = get_router()
    db_df, _ = get_metadata()
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass

    return {
        "status": "ok",
        "backend_type": router.backend_type,
        "experts_loaded": list(router.experts.keys()),
        "cuda_available": cuda_available,
        "ptbxl_metadata_loaded": db_df is not None,
        "total_ptbxl_records": int(len(db_df)) if db_df is not None else 0,
    }


@app.get("/api/samples")
def list_sample_records():
    """Returns curated held-out test records (Folds 9-10) for interactive testing."""
    db_df, code_to_super = get_metadata()
    if db_df is None or code_to_super is None:
        return {"samples": []}

    test_df = db_df[db_df["strat_fold"].isin([9, 10])].copy()
    super_series = test_df["scp_codes"].apply(
        lambda sc: sorted(list(map_record_superclasses(parse_scp_codes(sc), code_to_super)))
    )
    test_df["superclasses"] = super_series

    curated = []
    targets = [
        ("MI", lambda s: "MI" in s, 3),
        ("STTC", lambda s: s == ["STTC"], 2),
        ("CD", lambda s: "CD" in s and "MI" not in s, 2),
        ("HYP", lambda s: "HYP" in s and "MI" not in s, 2),
        ("NORM", lambda s: s == ["NORM"], 2),
    ]
    used_ids = set()

    for label, pred_fn, count in targets:
        subset = test_df[test_df["superclasses"].apply(pred_fn)]
        if label == "MI":
            # Prefer clear high-confidence MI test cases like ECG #39 before borderline cases like #8
            subset = subset.sort_index(ascending=False)
            if 39 in subset.index:
                subset = pd.concat([subset.loc[[39]], subset.drop(index=[39])])
        taken = 0
        for ecg_id, row in subset.iterrows():
            if ecg_id in used_ids:
                continue
            rel = row["filename_lr"]
            if (DATA_DIR / f"{rel}.dat").is_file() and (DATA_DIR / f"{rel}.hea").is_file():
                used_ids.add(int(ecg_id))
                curated.append({
                    "ecg_id": int(ecg_id),
                    "category": label,
                    "superclasses": row["superclasses"],
                    "age": int(row["age"]) if pd.notna(row["age"]) else None,
                    "sex": "Male" if row["sex"] == 1 else "Female",
                    "fold": int(row["strat_fold"]),
                    "has_noise_flag": bool(
                        pd.notna(row.get("baseline_drift"))
                        or pd.notna(row.get("static_noise"))
                        or pd.notna(row.get("burst_noise"))
                    ),
                })
                taken += 1
                if taken >= count:
                    break

    # Also pick 2 explicitly noise-annotated test records so SQI can be demoed
    noisy_sub = test_df[test_df["baseline_drift"].notna() | test_df["static_noise"].notna() | test_df["burst_noise"].notna()]
    noisy_taken = 0
    for ecg_id, row in noisy_sub.iterrows():
        if int(ecg_id) in used_ids:
            continue
        rel = row["filename_lr"]
        if (DATA_DIR / f"{rel}.dat").is_file() and (DATA_DIR / f"{rel}.hea").is_file():
            used_ids.add(int(ecg_id))
            curated.append({
                "ecg_id": int(ecg_id),
                "category": "NOISY",
                "superclasses": row["superclasses"],
                "age": int(row["age"]) if pd.notna(row["age"]) else None,
                "sex": "Male" if row["sex"] == 1 else "Female",
                "fold": int(row["strat_fold"]),
                "has_noise_flag": True,
            })
            noisy_taken += 1
            if noisy_taken >= 2:
                break

    return {"samples": curated}


@app.post("/api/predict/sample/{ecg_id}")
def predict_sample_record(ecg_id: int, abstain_on_poor_quality: bool = True):
    db_df, code_to_super = get_metadata()
    if db_df is None:
        raise HTTPException(status_code=404, detail="PTB-XL metadata not found locally.")
    if ecg_id not in db_df.index:
        raise HTTPException(status_code=404, detail=f"ECG #{ecg_id} not found.")

    try:
        record = load_ptbxl_record(ecg_id, db_df, base_dir=DATA_DIR, code_to_super=code_to_super)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Waveform files missing for ECG #{ecg_id}: {exc}")

    gt_str = ", ".join(record.superclasses) if record.superclasses else "None"
    meta_info = {
        "ground_truth": gt_str,
        "superclasses": record.superclasses or [],
        "age": float(record.metadata["age"]) if pd.notna(record.metadata.get("age")) else None,
        "sex": "Male" if record.metadata.get("sex") == 1 else "Female",
        "strat_fold": int(record.strat_fold) if record.strat_fold else None,
    }

    router = get_router()
    report = router.diagnose(
        raw_signal=record.signal,
        ecg_id=record.ecg_id,
        fs=float(record.fs),
        metadata=meta_info,
        abstain_on_poor_quality=abstain_on_poor_quality,
    )
    return JSONResponse(content=_format_diagnosis_response(record.signal, report, fs=float(record.fs)))


@app.get("/api/sample-printout/{ecg_id}")
def get_sample_printout(ecg_id: int):
    """Generates a downloadable hospital-style 3x4 pink-grid ECG printout PNG for testing photo upload."""
    db_df, code_to_super = get_metadata()
    if db_df is None or ecg_id not in db_df.index:
        raise HTTPException(status_code=404, detail=f"ECG #{ecg_id} not found.")
    try:
        record = load_ptbxl_record(ecg_id, db_df, base_dir=DATA_DIR, code_to_super=code_to_super)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    filtered_sig, _ = preprocess_ecg(record.signal, fs=float(record.fs), normalize=False)
    img = render_hospital_ecg_printout(filtered_sig)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="ecg_{ecg_id}_printout.png"'},
    )


@app.post("/api/predict/upload")
async def predict_uploaded_ecg(
    files: List[UploadFile] = File(...),
    sampling_rate: float = Form(100.0),
    abstain_on_poor_quality: bool = Form(True),
):
    """
    Accepts uploaded 12-lead ECGs:
      - .csv (12 columns, optional header)
      - .npy (2D numpy array)
      - .hea + .dat WFDB file pair
      - .png / .jpg / .jpeg / .bmp / .webp ECG printout photo (Experimental 3x4 Digitizer + Image Quality Gate)
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    file_map = {Path(f.filename or "").name: f for f in files}
    exts = {Path(name).suffix.lower() for name in file_map}
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    image_quality_dict: Optional[Dict[str, Any]] = None

    try:
        if len(files) == 1 and bool(exts & image_exts):
            content = await files[0].read()
            source_name = files[0].filename or "uploaded_ecg_photo.png"
            dig_res = digitize_ecg_image(content)
            image_quality_dict = dig_res.image_quality.to_dict()

            if not dig_res.image_quality.is_usable or dig_res.signal_100hz is None:
                rejected_payload = {
                    "ecg_id": None,
                    "status": "REJECTED_POOR_IMAGE",
                    "backend_type": get_router().backend_type,
                    "detected_conditions": [],
                    "primary_summary": "Photo Rejected — Please retake a clearer ECG photo",
                    "image_quality": image_quality_dict,
                    "signal_quality": None,
                    "metadata": {"source": source_name, "ground_truth": "Uploaded ECG Photo"},
                    "assessments": {},
                    "primary_explanation": None,
                    "sampling_rate": 100.0,
                    "n_samples": 0,
                    "leads": list(STANDARD_12_LEADS),
                    "waveforms": {},
                }
                rejected_payload["narrative"] = {
                    "en": build_plain_narrative(rejected_payload, language="en"),
                    "hinglish": build_plain_narrative(rejected_payload, language="hinglish"),
                }
                return JSONResponse(content=rejected_payload)
            std_sig = dig_res.signal_100hz

        elif ".hea" in exts and ".dat" in exts:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                hea_name = next(n for n in file_map if n.lower().endswith(".hea"))
                stem = Path(hea_name).stem
                for name, upload in file_map.items():
                    content = await upload.read()
                    ext = Path(name).suffix.lower()
                    (tmp_path / f"{stem}{ext}").write_bytes(content)

                rec = wfdb.rdrecord(str(tmp_path / stem))
                raw_sig, _ = reorder_leads_to_standard(rec.p_signal, rec.sig_name)
                detected_fs = float(rec.fs)
                std_sig = standardize_uploaded_signal(raw_sig, input_fs=detected_fs)
                source_name = hea_name

        elif len(files) == 1 and ".csv" in exts:
            content = await files[0].read()
            text = content.decode("utf-8", errors="ignore")
            try:
                df = pd.read_csv(io.StringIO(text))
                # Check if first row was actually numeric data parsed as headers
                numeric_cols = df.apply(pd.to_numeric, errors="coerce")
                if numeric_cols.isna().all().all():
                    raise ValueError("No numeric ECG columns found in CSV.")
                # If header looks numeric, reload with header=None
                try:
                    [float(c) for c in df.columns]
                    arr = pd.read_csv(io.StringIO(text), header=None).to_numpy(dtype=np.float32)
                except ValueError:
                    arr = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
            except Exception as exc:
                raise ValueError(f"Could not parse CSV ECG file: {exc}")

            std_sig = standardize_uploaded_signal(arr, input_fs=sampling_rate)
            source_name = files[0].filename or "uploaded.csv"

        elif len(files) == 1 and ".npy" in exts:
            content = await files[0].read()
            arr = np.load(io.BytesIO(content), allow_pickle=False)
            std_sig = standardize_uploaded_signal(arr, input_fs=sampling_rate)
            source_name = files[0].filename or "uploaded.npy"

        else:
            raise ValueError(
                "Unsupported upload format. Upload a .png/.jpg ECG photo, a .csv file, "
                "a .npy file, or matching .hea + .dat WFDB files."
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed processing ECG upload: {exc}")

    router = get_router()
    meta_info = {
        "source": source_name,
        "ground_truth": "Digitized ECG Photo (3x4)" if image_quality_dict else "Uploaded Digital ECG",
    }
    report = router.diagnose(
        raw_signal=std_sig,
        ecg_id=None,
        fs=100.0,
        metadata=meta_info,
        abstain_on_poor_quality=abstain_on_poor_quality,
    )
    payload = _format_diagnosis_response(std_sig, report, fs=100.0)
    if image_quality_dict is not None:
        payload["image_quality"] = image_quality_dict
        payload["narrative"] = {
            "en": build_plain_narrative(payload, language="en"),
            "hinglish": build_plain_narrative(payload, language="hinglish"),
        }
    return JSONResponse(content=payload)


@app.post("/api/chat")
def chat_about_ecg(body: Dict[str, Any] = Body(...)):
    """Answers follow-up user questions grounded strictly in the analyzed ECG payload."""
    question = str(body.get("question", "")).strip()
    language = str(body.get("language", "en"))
    diagnosis = body.get("diagnosis")
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    reply = answer_followup_question(question=question, payload=diagnosis, language=language)
    return {"reply": reply, "language": language}
