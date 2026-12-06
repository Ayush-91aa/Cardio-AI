"""
CardioAI - PyTorch 1D-ResNet Deep Learning Experts (Phase 2)
=============================================================
Implements a Squeeze-and-Excitation 1D Residual CNN (ECGResNet1D) operating
directly on filtered 12-lead 100 Hz ECG waveforms (shape: Batch x 12 x 1000).

Features:
  - Per-disease specialist training (MI, STTC, CD, HYP) on Folds 1-7,
    early-stopping & threshold tuning on Fold 8, and held-out testing on Folds 9-10.
  - Fast memory-friendly filtered waveform caching in data/processed/.
  - Mixed-precision (CUDA AMP) training when GPU is available.
  - Gradient x Input Saliency for both 12-lead Coronary Territory Attribution
    and 10-second Temporal Waveform Attribution.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cardioai.data.loader import load_multilabel_dataset
from cardioai.data.ptbxl_schema import (
    DIAGNOSTIC_SUPERCLASSES,
    STANDARD_12_LEADS,
    SUPERCLASS_DESCRIPTIONS,
    load_scp_statements,
    get_diagnostic_superclass_mapping,
)
from cardioai.evaluation.explain import (
    CORONARY_TERRITORIES,
    LEAD_TO_TERRITORY,
    LeadAttribution,
    PredictionExplanation,
)
from cardioai.evaluation.metrics import compute_clinical_metrics, print_clinical_report
from cardioai.models.baseline import EXPERT_DISEASES
from cardioai.preprocessing.filters import preprocess_batch, preprocess_ecg


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention block for 1D ECG features."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class ResBlock1D(nn.Module):
    """1D Residual Block with optional downsampling and Squeeze-and-Excitation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + self.shortcut(x))
        return out


class ECGResNet1D(nn.Module):
    """
    Lightweight Squeeze-and-Excitation 1D ResNet for 12-lead ECG classification.
    Input shape: (Batch, 12, 1000)
    Output shape: (Batch, 1) raw logits
    """

    def __init__(self, in_leads: int = 12, base_channels: int = 48, dropout: float = 0.3):
        super().__init__()
        self.base_channels = base_channels
        self.input_bn = nn.BatchNorm1d(in_leads)
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, base_channels, kernel_size=15, stride=1, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResBlock1D(base_channels, base_channels, kernel_size=9, stride=2, dropout=0.05),
            ResBlock1D(base_channels, base_channels, kernel_size=9, stride=1, dropout=0.05),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=0.1),
            ResBlock1D(base_channels * 2, base_channels * 2, kernel_size=7, stride=1, dropout=0.1),
        )
        self.stage3 = nn.Sequential(
            ResBlock1D(base_channels * 2, base_channels * 3, kernel_size=5, stride=2, dropout=0.1),
            ResBlock1D(base_channels * 3, base_channels * 3, kernel_size=5, stride=1, dropout=0.1),
        )
        self.stage4 = nn.Sequential(
            ResBlock1D(base_channels * 3, base_channels * 5, kernel_size=3, stride=2, dropout=0.15),
            ResBlock1D(base_channels * 5, base_channels * 5, kernel_size=3, stride=1, dropout=0.15),
        )
        final_ch = base_channels * 5
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(final_ch * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_bn(x)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg_feat = self.avg_pool(x).squeeze(-1)
        max_feat = self.max_pool(x).squeeze(-1)
        combined = torch.cat([avg_feat, max_feat], dim=1)
        return self.head(combined)


class ECGWaveformDataset(Dataset):
    """PyTorch Dataset returning (12, 1000) float32 tensors with optional augmentation."""

    def __init__(self, X_signals: np.ndarray, y_labels: np.ndarray, augment: bool = False):
        # Expect X_signals shape: (N, 12, 1000) float16 or float32
        self.X = X_signals
        self.y = y_labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = np.array(self.X[idx], dtype=np.float32)  # (12, 1000)
        if self.augment:
            # Mild amplitude scaling (preserves cross-lead ratios)
            scale = np.random.uniform(0.85, 1.15)
            sig = sig * scale
            # Mild random time roll (+/- 25 samples = 0.25s)
            shift = np.random.randint(-25, 26)
            if shift != 0:
                sig = np.roll(sig, shift=shift, axis=1)
            # Mild additive Gaussian noise
            if np.random.rand() < 0.5:
                sig = sig + np.random.normal(0.0, 0.015, size=sig.shape).astype(np.float32)

        return torch.from_numpy(sig), torch.tensor(self.y[idx], dtype=torch.float32)


class CardioAICNNExpert:
    """
    Inference & Explainability wrapper for a trained PyTorch ECGResNet1D specialist.
    Exposes a clean interface compatible with CardioAIMainRouter and visualizer.py.
    """

    def __init__(
        self,
        model: ECGResNet1D,
        target_superclass: str = "MI",
        optimal_threshold: float = 0.5,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.target_superclass = target_superclass
        self.optimal_threshold = float(optimal_threshold)
        self.platt_a = float(platt_a)
        self.platt_b = float(platt_b)
        self.normalize_signals = False

    def _calibrate_logit(self, logit: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.platt_a * logit + self.platt_b)

    def predict_signal_proba(self, raw_signal: np.ndarray, fs: float = 100.0) -> float:
        """Preprocesses raw (T, 12) signal and returns calibrated probability of target_superclass."""
        clean_sig, _ = preprocess_ecg(raw_signal, fs=fs, normalize=False)
        tensor = torch.from_numpy(clean_sig.T[None, :, :]).float().to(self.device)
        with torch.no_grad():
            logit = self.model(tensor).squeeze()
            prob = float(self._calibrate_logit(logit).item())
        return prob

    def predict_raw_and_calibrated(self, raw_signal: np.ndarray, fs: float = 100.0) -> Tuple[float, float]:
        """Returns (raw_sigmoid_prob, platt_calibrated_prob) for diagnostics."""
        clean_sig, _ = preprocess_ecg(raw_signal, fs=fs, normalize=False)
        tensor = torch.from_numpy(clean_sig.T[None, :, :]).float().to(self.device)
        with torch.no_grad():
            logit = self.model(tensor).squeeze()
            raw_p = float(torch.sigmoid(logit).item())
            cal_p = float(self._calibrate_logit(logit).item())
        return raw_p, cal_p

    def explain(
        self,
        raw_signal: np.ndarray,
        ecg_id: Optional[int] = None,
        fs: float = 100.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PredictionExplanation:
        """
        Computes Gradient x Input saliency across all 12 leads and 1,000 timesteps,
        returning a PredictionExplanation with calibrated probability, coronary territory,
        and temporal attributions.
        """
        if metadata is None:
            metadata = {}

        clean_sig, _ = preprocess_ecg(raw_signal, fs=fs, normalize=False)
        x = torch.from_numpy(clean_sig.T[None, :, :]).float().to(self.device)
        x.requires_grad_(True)

        self.model.zero_grad()
        logit = self.model(x).squeeze()
        raw_prob = float(torch.sigmoid(logit).item())
        prob = float(self._calibrate_logit(logit).item())
        logit.backward()

        # Gradient x Input attribution: shape (12, 1000)
        saliency = (x.grad * x).detach().cpu().numpy()[0]
        abs_saliency = np.abs(saliency)

        lead_scores = {l: float(np.sum(saliency[i])) for i, l in enumerate(STANDARD_12_LEADS)}
        lead_pos = {l: float(np.sum(np.clip(saliency[i], 0.0, None))) for i, l in enumerate(STANDARD_12_LEADS)}
        lead_abs = {l: float(np.sum(abs_saliency[i])) for i, l in enumerate(STANDARD_12_LEADS)}

        total_mag = sum(lead_abs.values()) + 1e-10
        lead_attributions: Dict[str, LeadAttribution] = {}
        for l in STANDARD_12_LEADS:
            lead_attributions[l] = LeadAttribution(
                lead_name=l,
                territory=LEAD_TO_TERRITORY.get(l, "Other"),
                net_score=lead_scores[l],
                positive_risk_push=lead_pos[l],
                relative_importance_pct=(lead_abs[l] / total_mag) * 100.0,
            )

        territory_attributions = {t: 0.0 for t in CORONARY_TERRITORIES}
        for l, attr in lead_attributions.items():
            if attr.territory in territory_attributions:
                territory_attributions[attr.territory] += attr.relative_importance_pct

        top_leads = sorted(
            STANDARD_12_LEADS,
            key=lambda l: lead_attributions[l].relative_importance_pct,
            reverse=True,
        )[:3]
        dominant_territory = max(territory_attributions.items(), key=lambda kv: kv[1])[0]

        pred_class = int(prob >= self.optimal_threshold)
        if self.target_superclass == "MI":
            pred_label = "Myocardial Infarction (MI)" if pred_class == 1 else "Normal / Non-MI"
        else:
            pred_label = f"{self.target_superclass} Positive" if pred_class == 1 else f"Non-{self.target_superclass}"

        if prob >= min(max(self.optimal_threshold + 0.15, 0.65), 0.95):
            risk_cat = "High Risk"
        elif prob >= self.optimal_threshold or prob >= max(self.optimal_threshold - 0.05, 0.05):
            risk_cat = "Moderate / Borderline"
        else:
            risk_cat = "Low Risk"

        # Temporal saliency profile across 1000 timesteps (normalized 0..1)
        temp_curve = np.sum(abs_saliency, axis=0)
        kernel = np.ones(15, dtype=np.float32) / 15.0
        temp_smooth = np.convolve(temp_curve, kernel, mode="same")
        if temp_smooth.max() > 0:
            temp_smooth = temp_smooth / temp_smooth.max()

        expl = PredictionExplanation(
            ecg_id=ecg_id,
            predicted_class=pred_class,
            predicted_label=pred_label,
            mi_probability=prob,
            risk_category=risk_cat,
            lead_attributions=lead_attributions,
            territory_attributions=territory_attributions,
            top_contributing_leads=top_leads,
            dominant_territory=dominant_territory,
            metadata={
                **metadata,
                "raw_probability": raw_prob,
                "temporal_saliency": temp_smooth.tolist(),
            },
        )
        return expl

    def save(self, filepath: Path, test_metrics: Optional[Dict[str, Any]] = None) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.cpu().state_dict(),
            "target_superclass": self.target_superclass,
            "optimal_threshold": self.optimal_threshold,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "test_metrics": test_metrics or {},
            "arch": "ECGResNet1D",
            "base_channels": getattr(self.model, "base_channels", 48),
        }
        torch.save(payload, filepath)
        self.model.to(self.device)
        print(f"[+] 1D-CNN model checkpoint saved to: {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path, device: Optional[torch.device] = None) -> "CardioAICNNExpert":
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(filepath, map_location=dev, weights_only=False)
        model = ECGResNet1D(in_leads=12, base_channels=int(payload.get("base_channels", 48)))
        model.load_state_dict(payload["model_state_dict"])
        return cls(
            model=model,
            target_superclass=payload.get("target_superclass", "MI"),
            optimal_threshold=float(payload.get("optimal_threshold", 0.5)),
            platt_a=float(payload.get("platt_a", 1.0)),
            platt_b=float(payload.get("platt_b", 0.0)),
            device=dev,
        )


def build_or_load_signal_cache(
    max_records: Optional[int] = None,
    force_rebuild: bool = False,
    chunk_size: int = 2000,
) -> Dict[str, Any]:
    """
    Loads and caches 0.5-40 Hz filtered 100 Hz waveforms in shape (N, 12, 1000) float16
    so training all 4 PyTorch 1D-ResNet specialists runs without re-reading 43,598 WFDB files.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    data_dir = repo_root / "data" / "raw" / "ptbxl"
    proc_dir = repo_root / "data" / "processed"
    sig_npy = proc_dir / "ptbxl_100hz_signals_filtered_f16.npy"
    meta_npz = proc_dir / "ptbxl_100hz_signals_meta.npz"

    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    db_df = pd.read_csv(db_path, index_col="ecg_id")
    scp_df = load_scp_statements(scp_path)
    code_to_super = get_diagnostic_superclass_mapping(scp_df)

    if sig_npy.is_file() and meta_npz.is_file() and not force_rebuild and max_records is None:
        meta = np.load(meta_npz, allow_pickle=False)
        X_signals = np.load(sig_npy, mmap_mode="r")
        print(f"[+] Loaded filtered waveform cache: {sig_npy.name} {X_signals.shape}")
        return {
            "X_signals": X_signals,
            "Y_labels": meta["Y_labels"],
            "strat_folds": meta["strat_folds"],
            "ecg_ids": meta["ecg_ids"],
            "superclasses": list(DIAGNOSTIC_SUPERCLASSES),
        }

    print("[*] Loading raw 100 Hz waveforms for 1D-CNN signal cache...")
    X_raw, Y_all, available_meta = load_multilabel_dataset(
        db_df,
        base_dir=data_dir,
        max_records=max_records,
        code_to_super=code_to_super,
        target_superclasses=list(DIAGNOSTIC_SUPERCLASSES),
    )
    n_total = len(X_raw)
    print(f"[+] Loaded {n_total} records. Applying 0.5-40 Hz bandpass filter...")

    X_channels_first = np.empty((n_total, 12, X_raw.shape[1]), dtype=np.float16)
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        proc = preprocess_batch(X_raw[start:end], fs=100.0, normalize=False)  # (B, 1000, 12)
        X_channels_first[start:end] = np.transpose(proc, (0, 2, 1)).astype(np.float16)

    strat_folds = available_meta["strat_fold"].to_numpy(dtype=np.int32)
    ecg_ids = available_meta.index.to_numpy(dtype=np.int32)

    if max_records is None:
        proc_dir.mkdir(parents=True, exist_ok=True)
        np.save(sig_npy, X_channels_first)
        np.savez_compressed(
            meta_npz,
            Y_labels=Y_all.astype(np.int32),
            strat_folds=strat_folds,
            ecg_ids=ecg_ids,
        )
        print(f"[+] Saved 1D-CNN waveform cache to: {sig_npy}")

    return {
        "X_signals": X_channels_first,
        "Y_labels": Y_all.astype(np.int32),
        "strat_folds": strat_folds,
        "ecg_ids": ecg_ids,
        "superclasses": list(DIAGNOSTIC_SUPERCLASSES),
    }


def _eval_loader_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    targets_list = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb).squeeze(-1)
            logits_list.append(logits.float().cpu().numpy())
            targets_list.append(yb.numpy())
    return np.concatenate(logits_list).astype(np.float64), np.concatenate(targets_list)


def _eval_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    logits, targets = _eval_loader_logits(model, loader, device)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return probs, targets


def fit_platt_scaling(val_logits: np.ndarray, val_targets: np.ndarray) -> Tuple[float, float]:
    """
    Fits logistic Platt scaling (p_cal = sigmoid(a * logit + b)) on Validation Fold 8
    to remove pos_weight probability inflation while strictly preserving ROC-AUC ranking.
    """
    from scipy.optimize import minimize

    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_targets, dtype=np.float64)

    def _nll(params):
        a, b = params
        lin = np.clip(a * z + b, -30.0, 30.0)
        loss = np.mean(np.logaddexp(0.0, lin) - y * lin)
        reg = 1e-4 * ((a - 1.0) ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(_nll, x0=[1.0, 0.0], bounds=[(0.1, 10.0), (-10.0, 10.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def calibrate_saved_cnn_experts(diseases: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Fits Platt scaling (a, b) and optimal F1 thresholds on Validation Fold 8 for all
    saved 1D-ResNet checkpoints, then reports before/after metrics on Held-Out Folds 9-10.
    """
    from sklearn.metrics import brier_score_loss

    if diseases is None:
        diseases = list(EXPERT_DISEASES)

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    models_dir = repo_root / "models" / "saved"
    bundle = build_or_load_signal_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = bundle["strat_folds"]

    summary: Dict[str, Dict[str, Any]] = {}
    print("\n" + "=" * 78)
    print(" CardioAI - Fold-8 Platt Calibration & Threshold Optimization")
    print("=" * 78)

    for dis in diseases:
        ckpt_path = models_dir / f"{dis.lower()}_cnn.pt"
        if not ckpt_path.is_file():
            continue

        expert = CardioAICNNExpert.load(ckpt_path, device=device)
        col_idx = bundle["superclasses"].index(dis)
        y_all = bundle["Y_labels"][:, col_idx]

        val_ds = ECGWaveformDataset(bundle["X_signals"][folds == 8], y_all[folds == 8], augment=False)
        test_ds = ECGWaveformDataset(bundle["X_signals"][np.isin(folds, [9, 10])], y_all[np.isin(folds, [9, 10])], augment=False)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

        val_logits, val_targets = _eval_loader_logits(expert.model, val_loader, device)
        test_logits, test_targets = _eval_loader_logits(expert.model, test_loader, device)

        raw_test_probs = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -30.0, 30.0)))
        raw_brier = float(brier_score_loss(test_targets, raw_test_probs))
        raw_neg_20_45 = float(np.mean((raw_test_probs[test_targets == 0] >= 0.20) & (raw_test_probs[test_targets == 0] <= 0.45)) * 100.0)

        a, b = fit_platt_scaling(val_logits, val_targets)
        cal_val_probs = 1.0 / (1.0 + np.exp(-np.clip(a * val_logits + b, -30.0, 30.0)))
        cal_test_probs = 1.0 / (1.0 + np.exp(-np.clip(a * test_logits + b, -30.0, 30.0)))

        # Tune per-class optimal F1 threshold strictly on calibrated Validation Fold 8
        best_thr = 0.5
        best_f1 = -1.0
        for thr in np.linspace(0.25, 0.70, 46):
            score = f1_score(val_targets, (cal_val_probs >= thr).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thr = round(float(thr), 4)

        cal_test_preds = (cal_test_probs >= best_thr).astype(int)
        metrics = compute_clinical_metrics(test_targets, cal_test_preds, cal_test_probs)
        metrics["optimal_threshold"] = best_thr
        metrics["platt_a"] = round(a, 4)
        metrics["platt_b"] = round(b, 4)
        cal_brier = float(brier_score_loss(test_targets, cal_test_probs))
        cal_neg_20_45 = float(np.mean((cal_test_probs[test_targets == 0] >= 0.20) & (cal_test_probs[test_targets == 0] <= 0.45)) * 100.0)

        expert.platt_a = a
        expert.platt_b = b
        expert.optimal_threshold = best_thr
        expert.save(ckpt_path, test_metrics=metrics)

        print(
            f"{dis:<5} | a={a:.3f} b={b:+.3f} | Thr={best_thr:.2f} | "
            f"Brier {raw_brier:.4f}->{cal_brier:.4f} | Neg[20-45%] {raw_neg_20_45:.1f}%->{cal_neg_20_45:.1f}% | "
            f"Test F1={metrics['f1_score']:.4f} AUC={metrics['roc_auc']:.4f}"
        )
        summary[dis] = metrics

    print("=" * 78)
    return summary


def train_cnn_expert(
    target_disease: str,
    signal_bundle: Dict[str, Any],
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Trains one ECGResNet1D specialist for target_disease on Folds 1-7,
    early-stops & tunes threshold on Fold 8, and evaluates on Held-Out Folds 9-10.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    superclasses = signal_bundle["superclasses"]
    col_idx = superclasses.index(target_disease)
    X_sig = signal_bundle["X_signals"]
    y_all = signal_bundle["Y_labels"][:, col_idx]
    folds = signal_bundle["strat_folds"]

    train_mask = np.isin(folds, [1, 2, 3, 4, 5, 6, 7])
    val_mask = folds == 8
    test_mask = np.isin(folds, [9, 10])

    X_train, y_train = X_sig[train_mask], y_all[train_mask]
    X_val, y_val = X_sig[val_mask], y_all[val_mask]
    X_test, y_test = X_sig[test_mask], y_all[test_mask]

    train_ds = ECGWaveformDataset(X_train, y_train, augment=True)
    val_ds = ECGWaveformDataset(X_val, y_val, augment=False)
    test_ds = ECGWaveformDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    pos_count = max(float(np.sum(y_train == 1)), 1.0)
    neg_count = max(float(np.sum(y_train == 0)), 1.0)
    # Mild square-root positive weight keeps probabilities calibrated while tackling class imbalance
    pos_weight = torch.tensor([np.sqrt(neg_count / pos_count)], dtype=torch.float32, device=device)

    model = ECGResNet1D(in_leads=12, base_channels=48, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_auc = -1.0
    best_state = None
    patience_counter = 0
    patience = 5

    t0 = time.time()
    print(f"[*] Training {target_disease} 1D-ResNet on {device} (Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)})...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        val_probs, val_targets = _eval_loader(model, val_loader, device)
        val_auc = roc_auc_score(val_targets, val_probs) if len(np.unique(val_targets)) > 1 else 0.5
        avg_loss = total_loss / len(train_ds)
        print(f"    Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    [Early Stop] Best Val ROC-AUC: {best_val_auc:.4f}")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Calibrate logits with Platt scaling on Validation Fold 8 and tune threshold
    val_logits, val_targets = _eval_loader_logits(model, val_loader, device)
    platt_a, platt_b = fit_platt_scaling(val_logits, val_targets)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(platt_a * val_logits + platt_b, -30.0, 30.0)))

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.70, 46):
        f1 = f1_score(val_targets, (val_probs >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = round(float(thr), 4)

    # Final evaluation strictly on Held-Out Test Folds 9-10
    test_logits, test_targets = _eval_loader_logits(model, test_loader, device)
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(platt_a * test_logits + platt_b, -30.0, 30.0)))
    test_preds = (test_probs >= best_thr).astype(int)
    metrics = compute_clinical_metrics(test_targets, test_preds, test_probs)
    metrics["optimal_threshold"] = best_thr
    metrics["platt_a"] = round(platt_a, 4)
    metrics["platt_b"] = round(platt_b, 4)
    metrics["train_seconds"] = round(time.time() - t0, 1)

    print_clinical_report(
        metrics,
        title=f"CardioAI {target_disease} 1D-ResNet CNN (Thr={best_thr:.2f})",
        positive_label=target_disease,
    )

    expert = CardioAICNNExpert(
        model=model,
        target_superclass=target_disease,
        optimal_threshold=best_thr,
        platt_a=platt_a,
        platt_b=platt_b,
        device=device,
    )

    if save_model:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        ckpt_path = repo_root / "models" / "saved" / f"{target_disease.lower()}_cnn.pt"
        expert.save(ckpt_path, test_metrics=metrics)

    return {
        "disease": target_disease,
        "expert": expert,
        "metrics": metrics,
    }


def train_all_cnn_experts(
    diseases: Optional[List[str]] = None,
    epochs: int = 18,
    batch_size: int = 128,
    force_rebuild_cache: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Trains all 4 1D-ResNet specialist models (MI, STTC, CD, HYP)."""
    if diseases is None:
        diseases = list(EXPERT_DISEASES)

    print("\n" + "=" * 72)
    print(" CardioAI - Phase 2: 1D-ResNet Deep Learning Expert Training Suite")
    print("=" * 72)

    bundle = build_or_load_signal_cache(force_rebuild=force_rebuild_cache)
    results = {}
    for dis in diseases:
        print(f"\n>>> Training 1D-ResNet Specialist: {dis} <<<")
        results[dis] = train_cnn_expert(
            target_disease=dis,
            signal_bundle=bundle,
            epochs=epochs,
            batch_size=batch_size,
            save_model=True,
        )

    print("\n" + "=" * 72)
    print(" 1D-RESNET SUMMARY ACROSS ALL EXPERTS (Held-Out Folds 9-10)")
    print("=" * 72)
    print(f"{'Model':<10} | {'Pos Test':<9} | {'Sens':<8} | {'Spec':<8} | {'F1':<7} | {'ROC-AUC':<8} | {'Thr'}")
    print("-" * 72)
    for dis, res in results.items():
        m = res["metrics"]
        pos = m["sample_counts"]["actual_mi"]
        print(
            f"{dis:<10} | {pos:<9} | {m['sensitivity']*100:6.2f}%  | "
            f"{m['specificity']*100:6.2f}%  | {m['f1_score']:.4f}  | {m['roc_auc']:.4f}   | {m['optimal_threshold']:.2f}"
        )
    print("=" * 72)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CardioAI 1D-ResNet Deep Learning Trainer")
    parser.add_argument("--all-experts", action="store_true", help="Train MI, STTC, CD, HYP 1D-ResNet models")
    parser.add_argument("--calibrate-only", action="store_true", help="Fit Fold-8 Platt scaling on saved CNN checkpoints")
    parser.add_argument("--disease", type=str, default="MI", help="Single disease to train")
    parser.add_argument("--epochs", type=int, default=18, help="Max training epochs per model")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild waveform cache")
    args = parser.parse_args()

    if args.calibrate_only:
        calibrate_saved_cnn_experts()
    elif args.all_experts:
        train_all_cnn_experts(
            epochs=args.epochs,
            batch_size=args.batch_size,
            force_rebuild_cache=args.rebuild_cache,
        )
    else:
        bundle = build_or_load_signal_cache(force_rebuild=args.rebuild_cache)
        train_cnn_expert(args.disease.upper(), bundle, epochs=args.epochs, batch_size=args.batch_size)
