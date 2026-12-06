"""
CardioAI - Biomedical ECG Waveform Loader
==========================================
Provides standardized WFDB record loading, lead validation and ordering,
and dataset batch extraction for PhysioNet PTB-XL recordings.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import wfdb

from cardioai.data.ptbxl_schema import (
    DIAGNOSTIC_SUPERCLASSES,
    STANDARD_12_LEADS,
    parse_scp_codes,
    load_scp_statements,
    get_diagnostic_superclass_mapping,
    map_record_superclasses,
)


# Standard canonical lead mapping to handle minor naming variations (e.g., 'AVR' vs 'aVR')
CANONICAL_LEAD_MAP = {
    "I": "I",
    "II": "II",
    "III": "III",
    "AVR": "aVR",
    "aVR": "aVR",
    "AVL": "aVL",
    "aVL": "aVL",
    "AVF": "aVF",
    "aVF": "aVF",
    "V1": "V1",
    "V2": "V2",
    "V3": "V3",
    "V4": "V4",
    "V5": "V5",
    "V6": "V6",
}


@dataclass
class ECGRecord:
    """Standardized container for a single 12-lead ECG recording."""
    ecg_id: int
    signal: np.ndarray  # Shape: (n_samples, 12)
    fs: int  # Sampling rate in Hz
    leads: List[str]  # 12 lead names in standard clinical sequence
    patient_id: Optional[int] = None
    strat_fold: Optional[int] = None
    is_mi: bool = False
    superclasses: List[str] = None
    metadata: Dict[str, Any] = None


def reorder_leads_to_standard(
    signal: np.ndarray,
    original_leads: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Reorders and standardizes leads to match CardioAI's standard sequence:
    ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'].
    """
    normalized_input_leads = [CANONICAL_LEAD_MAP.get(l.strip(), l.strip()) for l in original_leads]

    if set(normalized_input_leads) != set(STANDARD_12_LEADS):
        raise ValueError(
            f"Input leads {original_leads} do not match standard 12 leads {STANDARD_12_LEADS}."
        )

    # Determine permutation indices
    indices = [normalized_input_leads.index(std_lead) for std_lead in STANDARD_12_LEADS]
    standardized_signal = signal[:, indices]

    return standardized_signal, list(STANDARD_12_LEADS)


def load_wfdb_record(
    record_path: Union[str, Path],
    expected_fs: int = 100,
    expected_duration_sec: float = 10.0,
) -> Tuple[np.ndarray, int, List[str]]:
    """
    Reads a raw WFDB record (.hea + .dat) from disk.
    
    Args:
        record_path: Path to record without extension (e.g. '.../records100/00000/00001_lr')
        expected_fs: Expected sampling frequency (100 Hz).
        expected_duration_sec: Expected recording duration in seconds (10.0).

    Returns:
        (signal_array, sampling_rate, lead_names)
    """
    record_str = str(record_path)
    # Strip extension if accidentally passed
    if record_str.endswith(".hea") or record_str.endswith(".dat"):
        record_str = record_str[:-4]

    rec = wfdb.rdrecord(record_str)
    signal = rec.p_signal
    fs = rec.fs
    raw_leads = rec.sig_name

    if fs != expected_fs:
        raise ValueError(f"Sampling rate {fs} Hz does not match expected {expected_fs} Hz.")

    expected_samples = int(expected_duration_sec * expected_fs)
    if signal.shape[0] != expected_samples or signal.shape[1] != 12:
        raise ValueError(
            f"Signal dimensions {signal.shape} do not match expected ({expected_samples}, 12)."
        )

    std_signal, std_leads = reorder_leads_to_standard(signal, raw_leads)
    return std_signal, fs, std_leads


def load_ptbxl_record(
    ecg_id: int,
    db_df: pd.DataFrame,
    base_dir: Optional[Path] = None,
    code_to_super: Optional[Dict[str, str]] = None,
) -> ECGRecord:
    """
    Loads a single PTB-XL record by its ecg_id using database metadata.
    """
    if base_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        base_dir = repo_root / "data" / "raw" / "ptbxl"

    if ecg_id not in db_df.index:
        raise KeyError(f"ecg_id {ecg_id} not found in database DataFrame index.")

    row = db_df.loc[ecg_id]
    rel_path = row["filename_lr"]
    full_path = base_dir / rel_path

    signal, fs, leads = load_wfdb_record(full_path, expected_fs=100)

    # Parse diagnostic superclasses
    scp_codes = parse_scp_codes(row.get("scp_codes", {}))
    superclasses = []
    is_mi = False

    if code_to_super is not None:
        superclasses = sorted(list(map_record_superclasses(scp_codes, code_to_super)))
        is_mi = "MI" in superclasses
    elif "MI" in scp_codes:
        is_mi = True

    return ECGRecord(
        ecg_id=int(ecg_id),
        signal=signal,
        fs=fs,
        leads=leads,
        patient_id=int(row["patient_id"]) if pd.notna(row.get("patient_id")) else None,
        strat_fold=int(row["strat_fold"]) if pd.notna(row.get("strat_fold")) else None,
        is_mi=is_mi,
        superclasses=superclasses,
        metadata=dict(row),
    )


def load_dataset_records(
    db_df: pd.DataFrame,
    base_dir: Optional[Path] = None,
    max_records: Optional[int] = None,
    code_to_super: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Loads all locally available waveform records present in db_df.
    
    Returns:
        X: 3D array of shape (N, 1000, 12)
        y: 1D array of shape (N,) containing binary labels (1 = MI, 0 = Non-MI)
        metadata_df: DataFrame of corresponding rows indexed by ecg_id
    """
    if base_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        base_dir = repo_root / "data" / "raw" / "ptbxl"

    # Identify records that actually exist locally (.dat and .hea files exist)
    available_indices = []
    for ecg_id, row in db_df.iterrows():
        rel = row["filename_lr"]
        dat_file = base_dir / f"{rel}.dat"
        hea_file = base_dir / f"{rel}.hea"
        if dat_file.is_file() and hea_file.is_file():
            available_indices.append(ecg_id)
            if max_records and len(available_indices) >= max_records:
                break

    if not available_indices:
        raise FileNotFoundError(
            f"No local waveform files found in {base_dir}. "
            "Please run downloader.py to download waveforms first."
        )

    signals = []
    labels = []
    valid_ids = []

    for ecg_id in available_indices:
        try:
            record = load_ptbxl_record(ecg_id, db_df, base_dir, code_to_super)
            signals.append(record.signal)
            labels.append(1 if record.is_mi else 0)
            valid_ids.append(ecg_id)
        except Exception as exc:
            print(f"[!] Warning: Skipped ecg_id {ecg_id} due to loading error: {exc}")

    X = np.stack(signals, axis=0)  # Shape: (N, 1000, 12)
    y = np.array(labels, dtype=np.int32)
    filtered_df = db_df.loc[valid_ids].copy()

    return X, y, filtered_df


def load_multilabel_dataset(
    db_df: pd.DataFrame,
    base_dir: Optional[Path] = None,
    max_records: Optional[int] = None,
    code_to_super: Optional[Dict[str, str]] = None,
    target_superclasses: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Loads all locally available waveform records along with a multi-label binary matrix
    across diagnostic superclasses (default: ['NORM', 'MI', 'STTC', 'CD', 'HYP']).

    Returns:
        X: 3D array of shape (N, 1000, 12)
        Y: 2D binary array of shape (N, K) where K = len(target_superclasses)
        metadata_df: DataFrame of corresponding rows indexed by ecg_id
    """
    if base_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        base_dir = repo_root / "data" / "raw" / "ptbxl"

    if target_superclasses is None:
        target_superclasses = list(DIAGNOSTIC_SUPERCLASSES)

    if code_to_super is None:
        scp_path = base_dir / "scp_statements.csv"
        if scp_path.is_file():
            scp_df = load_scp_statements(scp_path)
            code_to_super = get_diagnostic_superclass_mapping(scp_df)
        else:
            code_to_super = {}

    available_indices = []
    for ecg_id, row in db_df.iterrows():
        rel = row["filename_lr"]
        if (base_dir / f"{rel}.dat").is_file() and (base_dir / f"{rel}.hea").is_file():
            available_indices.append(ecg_id)
            if max_records and len(available_indices) >= max_records:
                break

    if not available_indices:
        raise FileNotFoundError(
            f"No local waveform files found in {base_dir}. "
            "Please run downloader.py first."
        )

    signals = [None] * len(available_indices)
    label_rows = [None] * len(available_indices)
    valid_mask = [False] * len(available_indices)

    from concurrent.futures import ThreadPoolExecutor

    def _load_one(pos_and_id):
        pos, eid = pos_and_id
        try:
            record = load_ptbxl_record(eid, db_df, base_dir, code_to_super)
            rec_classes = set(record.superclasses or [])
            return (
                pos,
                record.signal.astype(np.float32),
                [1 if sc in rec_classes else 0 for sc in target_superclasses],
                True,
                None,
            )
        except Exception as exc:
            return (pos, None, None, False, f"ecg_id {eid}: {exc}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        for pos, sig, lbl, ok, err in executor.map(_load_one, enumerate(available_indices)):
            if ok:
                signals[pos] = sig
                label_rows[pos] = lbl
                valid_mask[pos] = True
            else:
                print(f"[!] Warning: Skipped {err}")

    kept_signals = [s for s, ok in zip(signals, valid_mask) if ok]
    kept_labels = [l for l, ok in zip(label_rows, valid_mask) if ok]
    valid_ids = [eid for eid, ok in zip(available_indices, valid_mask) if ok]

    X = np.stack(kept_signals, axis=0)
    Y = np.array(kept_labels, dtype=np.int32)
    filtered_df = db_df.loc[valid_ids].copy()

    return X, Y, filtered_df
