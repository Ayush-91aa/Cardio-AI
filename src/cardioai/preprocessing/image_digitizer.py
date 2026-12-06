"""
CardioAI - ECG Image Quality Gate & 3x4 Printout Digitizer (Calibrated)
=======================================================================
Evaluates uploaded ECG photos (.jpg, .png) for optical capture quality BEFORE
running clinical inference. Rejects blurry, dark, glary, tilted, low-res, or
noisy extractions with clear, actionable feedback.

For valid 3x4 hospital ECG printouts (I..III, aVR..aVF, V1..V6):
  1. Removes pink/red/orange graph gridlines via color-channel isolation.
  2. Auto-detects 5mm major grid spacing (10 mm/mV vertical scale calibration)
     and locates the 3 horizontal waveform baseline rows directly.
  3. Strips disconnected lead text labels ("I", "aVR", "V1", etc.) and applies
     morphological cleanup + sub-pixel intensity-weighted centerline tracking.
  4. Resamples via linear interpolation (no FFT Gibbs ringing), cross-fades 2.5s
     segments smoothly to 10s (1000 samples at 100 Hz), and applies 0.5-40 Hz
     Butterworth bandpass filtering matching model training preprocessing.
  5. Computes extraction SNR (dB) and rejects distorted traces.
"""

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal as scipy_signal

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS
from cardioai.preprocessing.filters import butterworth_bandpass_filter


# Standard 3x4 hospital ECG grid arrangement (rows x cols)
LAYOUT_3X4 = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]


@dataclass
class ImageQualityReport:
    """Quality assessment for an uploaded ECG photograph."""
    is_usable: bool
    quality_score: float  # [0.0, 1.0]
    grade: str  # "EXCELLENT", "ACCEPTABLE", "REJECTED"
    rejection_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_usable": self.is_usable,
            "quality_score": round(self.quality_score, 4),
            "grade": self.grade,
            "rejection_reasons": list(self.rejection_reasons),
            "warnings": list(self.warnings),
            "metrics": self.metrics,
        }


@dataclass
class ImageDigitizationResult:
    """Output of the ECG Image Quality Gate & 3x4 Digitizer."""
    image_quality: ImageQualityReport
    signal_100hz: Optional[np.ndarray]  # Shape (1000, 12) if usable else None
    lead_coverages: Dict[str, float] = field(default_factory=dict)


def _estimate_skew_degrees(dark_mask: np.ndarray, max_angle: float = 12.0) -> float:
    """
    Estimates horizontal skew angle using projection variance of horizontal
    edge/trace pixels on a downsampled mask.
    """
    h, w = dark_mask.shape
    scale = min(1.0, 320.0 / max(h, w))
    small_h = max(int(h * scale), 32)
    small_w = max(int(w * scale), 32)
    small_img = Image.fromarray((dark_mask.astype(np.uint8) * 255)).resize((small_w, small_h), Image.BILINEAR)
    arr = np.asarray(small_img, dtype=np.float32) / 255.0

    horiz_edges = np.abs(np.diff(arr, axis=0, prepend=0.0))

    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-max_angle, max_angle + 0.5, 0.5):
        rotated = ndimage.rotate(horiz_edges, angle=float(angle), reshape=False, order=1)
        row_profile = np.mean(rotated, axis=1)
        score = float(np.var(row_profile))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle


def _extract_trace_and_ink_weight(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates dark/black ECG waveform ink from pink/red/orange graph gridlines
    and white paper background.

    Returns:
      - trace_mask: boolean mask of dark waveform pixels (morphologically cleaned)
      - ink_weight: non-negative darkness weight for sub-pixel centroiding
      - grid_mask: boolean mask of pink/red ECG graph gridlines (for calibration)
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    saturation = max_ch - min_ch
    red_excess = r - 0.5 * (g + b)

    # Pink/red gridlines: relatively bright and noticeably red-dominant
    grid_mask = (red_excess > 12.0) & (luminance > 140.0) & (luminance < 248.0)

    # Local paper brightness estimate (median filter suppresses thin ink lines)
    local_bg = ndimage.median_filter(luminance, size=21)
    contrast_drop = np.clip(local_bg - luminance, 0.0, 255.0)

    # Neutral dark pixels (black/charcoal ink, not strongly red gridlines)
    is_neutral_dark = (luminance < 145.0) & (saturation < 60.0) & (red_excess < 30.0)
    is_local_ink = (contrast_drop > 32.0) & (red_excess < 35.0)
    raw_mask = is_neutral_dark | is_local_ink

    # Remove isolated 1-pixel speckles while preserving continuous 1-2px ECG strokes
    # Bridge tiny 1px breaks with light closing only if needed, then prune tiny specks
    labeled, num_comp = ndimage.label(raw_mask, structure=np.ones((3, 3), dtype=int))
    if num_comp > 0:
        sizes = ndimage.sum(raw_mask, labeled, range(1, num_comp + 1))
        keep = np.zeros(num_comp + 1, dtype=bool)
        for idx, sz in enumerate(sizes, start=1):
            if sz >= 5:
                keep[idx] = True
        clean_mask = keep[labeled]
    else:
        clean_mask = raw_mask

    ink_weight = np.where(clean_mask, np.maximum(contrast_drop, 255.0 - luminance), 0.0)
    return clean_mask, ink_weight.astype(np.float32), grid_mask


def _estimate_major_grid_px(rgb: np.ndarray, grid_mask: np.ndarray) -> Optional[float]:
    """
    Estimates the pixel spacing of 5mm major gridlines (0.5 mV at 10 mm/mV)
    from the vertical projection of strong pink/red major gridlines via autocorrelation.
    Returns None if no regular grid structure is detected.
    """
    if float(np.mean(grid_mask)) < 0.005:
        return None

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    red_excess = r - 0.5 * (g + b)

    # Isolate the stronger major gridlines (darker/redder than fine 1mm minor lines)
    grid_vals = red_excess[grid_mask]
    major_thresh = float(np.percentile(grid_vals, 85))
    major_mask = grid_mask & (red_excess >= max(major_thresh - 1.0, 35.0))
    target_mask = major_mask if float(np.mean(major_mask)) >= 0.001 else grid_mask

    row_proj = np.mean(target_mask, axis=1).astype(np.float32)
    row_proj = row_proj - np.mean(row_proj)
    if float(np.std(row_proj)) < 1e-4:
        return None

    acf = np.correlate(row_proj, row_proj, mode="full")[len(row_proj) - 1 :]
    acf = acf / (acf[0] + 1e-8)

    lo = 25
    hi = min(130, len(acf) // 3)
    if hi <= lo + 2:
        return None

    window = acf[lo:hi]
    peaks, props = scipy_signal.find_peaks(window, height=0.25, distance=18)
    if len(peaks) == 0:
        return None

    # Prefer fundamental major-grid spacing (first strong peak or highest peak)
    best_peak = peaks[int(np.argmax(props["peak_heights"]))]
    return float(lo + best_peak)


def assess_ecg_image_quality(
    rgb: np.ndarray,
    min_width: int = 700,
    min_height: int = 400,
    min_blur_var: float = 45.0,
    max_skew_deg: float = 7.0,
) -> Tuple[ImageQualityReport, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs comprehensive optical & layout quality checks on an uploaded ECG photo.
    Returns (ImageQualityReport, binary_trace_mask, ink_weight, grid_mask).
    """
    h, w = rgb.shape[:2]
    rejection_reasons: List[str] = []
    warnings: List[str] = []

    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)

    # 1. Resolution check
    if w < min_width or h < min_height:
        rejection_reasons.append(
            f"Image resolution is too low ({w}x{h}px). Minimum required is {min_width}x{min_height}px — upload a clearer, uncropped photo."
        )

    # 2. Focus / Blur check via Laplacian variance (normalized to standard 1000px scale)
    target_w = 1000
    target_h = max(int(round(h * (target_w / max(w, 1)))), 100)
    gray_scaled = np.asarray(
        Image.fromarray(gray.astype(np.uint8)).resize((target_w, target_h), Image.BILINEAR),
        dtype=np.float32,
    )
    lap = ndimage.laplace(gray_scaled)
    blur_variance = float(np.var(lap))
    if blur_variance < min_blur_var:
        rejection_reasons.append(
            f"Photo is blurry / out of focus (sharpness={blur_variance:.1f}, min={min_blur_var:.0f}). Hold the camera steady, tap to focus, and retake."
        )

    # 3. Brightness, Glare & Shadow unevenness check
    mean_brightness = float(np.mean(gray))
    glare_pct = float(np.mean(gray > 248.0) * 100.0)
    dark_pct = float(np.mean(gray < 45.0) * 100.0)

    block_means = []
    bh, bw = max(h // 4, 1), max(w // 4, 1)
    for r_i in range(4):
        for c_i in range(4):
            blk = gray[r_i * bh : (r_i + 1) * bh, c_i * bw : (c_i + 1) * bw]
            if blk.size > 0:
                block_means.append(float(np.mean(blk)))
    shadow_contrast = (max(block_means) - min(block_means)) if block_means else 0.0

    if mean_brightness < 85.0 or dark_pct > 45.0:
        rejection_reasons.append(
            f"Photo is too dark (brightness={mean_brightness:.0f}/255). Take the photo in bright, even lighting."
        )
    if glare_pct > 75.0 and mean_brightness > 242.0:
        pass
    elif mean_brightness > 248.0:
        rejection_reasons.append("Photo appears washed out / overexposed. Avoid flash glare.")

    if shadow_contrast > 95.0:
        rejection_reasons.append(
            f"Heavy shadow or uneven flash glare detected across the paper (lighting spread={shadow_contrast:.0f}). Use even overhead light without shadows."
        )
    elif shadow_contrast > 65.0:
        warnings.append("Moderate uneven lighting detected; trace accuracy may be slightly reduced.")

    # 4. Extract dark ECG ink mask & verify ECG content exists
    trace_mask, ink_weight, grid_mask = _extract_trace_and_ink_weight(rgb)
    ink_pct = float(np.mean(trace_mask) * 100.0)
    if ink_pct < 0.15:
        rejection_reasons.append(
            "No visible ECG waveform traces detected. Ensure you uploaded a clear 12-lead ECG printout."
        )
    elif ink_pct > 38.0:
        rejection_reasons.append(
            f"Too much dark background or clutter ({ink_pct:.1f}% dark pixels). Crop tightly to the white/pink ECG paper."
        )

    # 5. Skew / Tilt check
    skew_deg = 0.0
    if 0.15 <= ink_pct <= 38.0:
        skew_deg = _estimate_skew_degrees(trace_mask)
        if abs(skew_deg) > max_skew_deg:
            rejection_reasons.append(
                f"Photo is tilted by ~{abs(skew_deg):.1f}° (max allowed ±{max_skew_deg:.0f}°). Place the ECG sheet flat and align the camera parallel to the paper."
            )
        elif abs(skew_deg) > 3.5:
            warnings.append(f"Slight camera tilt detected (~{abs(skew_deg):.1f}°).")

    sharp_score = min(blur_variance / 180.0, 1.0)
    light_score = max(0.0, 1.0 - (shadow_contrast / 120.0))
    tilt_score = max(0.0, 1.0 - (abs(skew_deg) / 10.0))
    res_score = min(w / 1200.0, 1.0) * min(h / 700.0, 1.0)
    quality_score = float(np.clip(0.35 * sharp_score + 0.30 * light_score + 0.20 * tilt_score + 0.15 * res_score, 0.0, 1.0))

    if rejection_reasons:
        grade = "REJECTED"
        is_usable = False
        quality_score = min(quality_score, 0.40)
    elif quality_score >= 0.72 and not warnings:
        grade = "EXCELLENT"
        is_usable = True
    else:
        grade = "ACCEPTABLE"
        is_usable = True

    report = ImageQualityReport(
        is_usable=is_usable,
        quality_score=quality_score,
        grade=grade,
        rejection_reasons=rejection_reasons,
        warnings=warnings,
        metrics={
            "width": int(w),
            "height": int(h),
            "blur_variance": round(blur_variance, 2),
            "mean_brightness": round(mean_brightness, 1),
            "shadow_contrast": round(shadow_contrast, 1),
            "skew_degrees": round(skew_deg, 1),
            "trace_ink_pct": round(ink_pct, 2),
        },
    )
    return report, trace_mask, ink_weight, grid_mask


def _locate_3x4_rows_and_cols(
    trace_mask: np.ndarray,
    grid_mask: np.ndarray,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Locates the 3 horizontal waveform row bounds and 4 column bounds.
    Uses row-wise baseline ink density peaks so cell centers align cleanly
    regardless of outer paper margins or QRS peak heights.
    """
    h, w = trace_mask.shape

    # Smooth row density to find the 3 baseline peaks
    row_density = ndimage.gaussian_filter1d(np.mean(trace_mask, axis=1).astype(np.float32), sigma=max(h * 0.015, 4.0))
    min_dist = max(int(h * 0.18), 30)
    peaks, props = scipy_signal.find_peaks(row_density, distance=min_dist, prominence=float(np.max(row_density)) * 0.12)

    if len(peaks) >= 3:
        # Take the top 3 strongest peaks (if 4th rhythm strip exists, ignore lowest or pick 3 evenly spaced)
        if len(peaks) == 4:
            # Top 3 rows of 3x4 + rhythm strip at bottom
            row_centers = sorted([int(p) for p in peaks[:3]])
        else:
            top3_idx = np.argsort(props["prominences"])[-3:]
            row_centers = sorted([int(peaks[i]) for i in top3_idx])

        row_step = float(row_centers[2] - row_centers[0]) / 2.0
        half_row = int(round(row_step * 0.48))
        row_bounds = [
            (max(0, cy - half_row), min(h, cy + half_row))
            for cy in row_centers
        ]
    else:
        # Fallback to ink bounding box
        ys = np.where(trace_mask)[0]
        y_min = max(0, int(np.min(ys)) - 10)
        y_max = min(h, int(np.max(ys)) + 10)
        row_h = (y_max - y_min) // 3
        row_bounds = [(y_min + r * row_h, y_min + (r + 1) * row_h) for r in range(3)]

    # Locate horizontal waveform span (across all 4 columns)
    col_ink = np.sum(trace_mask, axis=0)
    active_xs = np.where(col_ink > 0)[0]
    x_min = max(0, int(active_xs[0])) if len(active_xs) else 0
    x_max = min(w, int(active_xs[-1]) + 1) if len(active_xs) else w

    total_w = max(x_max - x_min, 4)
    col_step = total_w / 4.0
    col_bounds = [
        (int(round(x_min + c * col_step)), int(round(x_min + (c + 1) * col_step)))
        for c in range(4)
    ]
    return row_bounds, col_bounds


def _remove_disconnected_labels(cell_mask: np.ndarray) -> np.ndarray:
    """
    Removes disconnected text glyphs (e.g., "I", "aVR", "V1") in the cell
    while preserving the continuous ECG waveform trace.
    """
    h, w = cell_mask.shape
    labeled, num_comp = ndimage.label(cell_mask, structure=np.ones((3, 3), dtype=int))
    if num_comp <= 1:
        return cell_mask

    slices = ndimage.find_objects(labeled)
    clean_mask = np.zeros_like(cell_mask, dtype=bool)
    max_width_span = 0
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        comp_w = slc[1].stop - slc[1].start
        if comp_w > max_width_span:
            max_width_span = comp_w

    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        y_slc, x_slc = slc
        comp_h = y_slc.stop - y_slc.start
        comp_w = x_slc.stop - x_slc.start
        # Exclude compact text glyphs sitting in the top-left label zone
        in_label_corner = (y_slc.start < h * 0.28) and (x_slc.stop < w * 0.16)
        is_short_glyph = comp_w < max(w * 0.10, 28) and comp_h < h * 0.25
        if in_label_corner and is_short_glyph and max_width_span > w * 0.25:
            continue
        # Also keep components wide enough or aligned near the main signal trace
        if comp_w >= 8 or comp_h >= h * 0.15:
            clean_mask |= (labeled == idx)

    return clean_mask if np.any(clean_mask) else cell_mask


def _trace_cell_waveform(
    cell_mask: np.ndarray,
    cell_weight: np.ndarray,
    px_per_mv: float,
    target_len: int = 250,
) -> Tuple[np.ndarray, float]:
    """
    Extracts a sub-pixel 1D ECG voltage curve from a cropped binary lead panel.
    Uses weighted vertical centroiding around the continuous trace centerline,
    linear interpolation (zero FFT ringing), and physical 10 mm/mV scaling.
    """
    h, w = cell_mask.shape
    if h < 16 or w < 30:
        return np.zeros(target_len, dtype=np.float32), 0.0

    clean_mask = _remove_disconnected_labels(cell_mask)
    active_cols = np.where(np.any(clean_mask, axis=0))[0]
    if len(active_cols) < 15:
        return np.zeros(target_len, dtype=np.float32), 0.0

    # Trim leading/trailing empty margin inside the cell so 2.5s phase stays aligned
    c_start, c_end = int(active_cols[0]), int(active_cols[-1]) + 1
    clean_mask = clean_mask[:, c_start:c_end]
    cell_weight = cell_weight[:, c_start:c_end]
    w = clean_mask.shape[1]

    all_ys = np.where(clean_mask)[0]
    if len(all_ys) < 15:
        return np.zeros(target_len, dtype=np.float32), 0.0

    # Baseline sits near the vertical median of trace pixels in the cell
    baseline_y = float(np.median(all_ys))
    y_coords = np.full(w, np.nan, dtype=np.float32)

    prev_y = baseline_y
    for x in range(w):
        col_ys = np.where(clean_mask[:, x])[0]
        if len(col_ys) == 0:
            continue

        # If wide vertical spread (rare residual text + wave), choose cluster closest to prev_y
        if np.ptp(col_ys) > h * 0.30:
            near = col_ys[np.abs(col_ys - prev_y) < h * 0.22]
            if len(near) > 0:
                col_ys = near

        # Sub-pixel intensity-weighted centroid
        w_vals = cell_weight[col_ys, x]
        w_sum = float(np.sum(w_vals))
        if w_sum > 1e-5:
            y_val = float(np.sum(col_ys * w_vals) / w_sum)
        else:
            y_val = float(np.median(col_ys))

        y_coords[x] = y_val
        prev_y = y_val

    valid_idx = np.where(~np.isnan(y_coords))[0]
    coverage = float(len(valid_idx) / max(w, 1))
    if len(valid_idx) < 10:
        return np.zeros(target_len, dtype=np.float32), coverage

    # Linear interpolation across horizontal pixel columns (no periodic FFT edge ringing)
    interp_y = np.interp(np.arange(w, dtype=np.float32), valid_idx.astype(np.float32), y_coords[valid_idx])

    # Convert pixel y (top=0) -> mV using calibrated px_per_mv (10 mm/mV)
    # Subtract baseline median so resting baseline sits at 0.0 mV
    centered_px = float(np.median(interp_y)) - interp_y
    mv_raw = centered_px / max(px_per_mv, 1.0)

    # Anti-aliased linear resampling to exact 2.5s @ 100 Hz = 250 samples
    x_src = np.linspace(0.0, 1.0, len(mv_raw))
    x_dst = np.linspace(0.0, 1.0, target_len)
    seg_250 = np.interp(x_dst, x_src, mv_raw).astype(np.float32)
    return seg_250, coverage


def _smooth_tile_250_to_1000(seg_250: np.ndarray) -> np.ndarray:
    """
    Smoothly extends a 2.5s (250-sample) lead segment to 10s (1000 samples)
    with a short 10-sample linear cross-fade at seam boundaries so no artificial
    step-jump artifacts trigger false ST/QRS spikes during bandpass filtering.
    """
    # Remove any slight linear DC slope between start and end so endpoints meet smoothly
    n = len(seg_250)
    blend = 10
    tile = seg_250.copy()
    # Build 1000-sample waveform by overlapping seams smoothly
    out = np.tile(tile, 4)[:1000].astype(np.float32)
    for seam in (250, 500, 750):
        left_val = out[seam - 1]
        right_val = out[seam]
        diff = right_val - left_val
        if abs(diff) > 1e-4:
            # Smoothly bridge the jump across +/- blend samples
            for k in range(-blend, blend):
                idx = seam + k
                if 0 <= idx < 1000:
                    weight = 0.5 * (k / blend)
                    if k < 0:
                        out[idx] += diff * (0.5 + weight)
                    else:
                        out[idx] -= diff * (0.5 - weight)
    return out


def _compute_extraction_snr_db(signal_1000x12: np.ndarray, fs: float = 100.0) -> float:
    """
    Estimates extracted waveform SNR (dB) as ratio of cardiac band power [0.5-25 Hz]
    to residual high-frequency pixel-jitter noise power (25-45 Hz].
    """
    snrs = []
    for ch in range(signal_1000x12.shape[1]):
        x = signal_1000x12[:, ch].astype(np.float64)
        if float(np.std(x)) < 1e-5:
            continue
        freqs, psd = scipy_signal.welch(x, fs=fs, nperseg=min(256, len(x)))
        sig_p = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 25.0)])) + 1e-12
        noise_p = float(np.sum(psd[(freqs > 25.0) & (freqs <= 45.0)])) + 1e-12
        snrs.append(10.0 * np.log10(sig_p / noise_p))
    return float(np.median(snrs)) if snrs else 0.0


def digitize_ecg_image(
    source: Union[bytes, Path, str, Image.Image],
    min_lead_coverage: float = 0.65,
    min_extraction_snr_db: float = 4.0,
) -> ImageDigitizationResult:
    """
    Validates an uploaded ECG photo via the Image Quality Gate and, if valid,
    digitizes a standard 3x4 12-lead layout into a 0.5-40 Hz filtered 100 Hz (1000, 12) array.
    """
    if isinstance(source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(source)).convert("RGB")
    elif isinstance(source, (str, Path)):
        pil_img = Image.open(source).convert("RGB")
    elif isinstance(source, Image.Image):
        pil_img = source.convert("RGB")
    else:
        raise ValueError("Unsupported image input type.")

    rgb = np.asarray(pil_img, dtype=np.uint8)
    quality_report, trace_mask, ink_weight, grid_mask = assess_ecg_image_quality(rgb)

    if not quality_report.is_usable:
        return ImageDigitizationResult(
            image_quality=quality_report,
            signal_100hz=None,
        )

    row_bounds, col_bounds = _locate_3x4_rows_and_cols(trace_mask, grid_mask)

    # Calibrate 10 mm/mV vertical scale from detected 5mm pink grid spacing
    major_grid_px = _estimate_major_grid_px(rgb, grid_mask)
    avg_cell_h = float(np.mean([y1 - y0 for y0, y1 in row_bounds]))
    if major_grid_px is not None:
        # 5 mm = 0.5 mV -> 10 mm/mV = 2 * major_grid_px
        px_per_mv = 2.0 * major_grid_px
        quality_report.metrics["grid_calibrated"] = True
        quality_report.metrics["major_grid_px"] = round(major_grid_px, 1)
    else:
        px_per_mv = max(avg_cell_h / 3.5, 10.0)
        quality_report.metrics["grid_calibrated"] = False

    extracted_leads: Dict[str, np.ndarray] = {}
    lead_coverages: Dict[str, float] = {}
    weak_leads: List[str] = []

    for r_idx in range(3):
        y0, y1 = row_bounds[r_idx]
        for c_idx in range(4):
            lead_name = LAYOUT_3X4[r_idx][c_idx]
            x0, x1 = col_bounds[c_idx]
            cell_m = trace_mask[y0:y1, x0:x1]
            cell_w = ink_weight[y0:y1, x0:x1]

            seg_250, cov = _trace_cell_waveform(cell_m, cell_w, px_per_mv=px_per_mv, target_len=250)
            lead_coverages[lead_name] = round(cov, 3)

            if cov < min_lead_coverage or float(np.std(seg_250)) < 1e-4:
                weak_leads.append(lead_name)

            extracted_leads[lead_name] = _smooth_tile_250_to_1000(seg_250)

    if len(weak_leads) > 2:
        quality_report.is_usable = False
        quality_report.grade = "REJECTED"
        quality_report.quality_score = min(quality_report.quality_score, 0.35)
        quality_report.rejection_reasons.append(
            f"Could not extract clean ECG traces for leads: {', '.join(weak_leads)}. "
            "Ensure the image shows a standard 3x4 12-lead ECG clearly without cropping or heavy text overlap."
        )
        return ImageDigitizationResult(
            image_quality=quality_report,
            signal_100hz=None,
            lead_coverages=lead_coverages,
        )

    raw_tiled = np.stack([extracted_leads[l] for l in STANDARD_12_LEADS], axis=1).astype(np.float32)

    # Apply the exact same 0.5-40 Hz zero-phase Butterworth bandpass filter used in model training
    filtered_100hz = butterworth_bandpass_filter(raw_tiled, fs=100.0, lowcut=0.5, highcut=40.0, order=2)

    # Real Signal-Quality / Extraction SNR check before feeding into the 1D-CNN
    extraction_snr_db = _compute_extraction_snr_db(raw_tiled, fs=100.0)
    quality_report.metrics["min_lead_coverage"] = round(min(lead_coverages.values()), 3)
    quality_report.metrics["extraction_snr_db"] = round(extraction_snr_db, 2)

    if extraction_snr_db < min_extraction_snr_db:
        quality_report.is_usable = False
        quality_report.grade = "REJECTED"
        quality_report.quality_score = min(quality_report.quality_score, 0.35)
        quality_report.rejection_reasons.append(
            f"Extracted waveform trace is too noisy/jagged (SNR={extraction_snr_db:.1f} dB, min={min_extraction_snr_db:.1f} dB). "
            "Please upload a sharper, higher-contrast ECG photo."
        )
        return ImageDigitizationResult(
            image_quality=quality_report,
            signal_100hz=None,
            lead_coverages=lead_coverages,
        )

    if weak_leads:
        quality_report.warnings.append(
            f"Low trace visibility in lead(s): {', '.join(weak_leads)}. Results may be less reliable."
        )

    quality_report.warnings.append(
        "Experimental 3x4 Photo Digitizer: 2.5s lead segments smoothly extended to 10s (10 mm/mV, 0.5-40 Hz). Digital .hea/.dat/.csv remains the gold standard."
    )

    return ImageDigitizationResult(
        image_quality=quality_report,
        signal_100hz=filtered_100hz,
        lead_coverages=lead_coverages,
    )


def render_hospital_ecg_printout(
    signal_1000x12: np.ndarray,
    output_path: Optional[Union[str, Path]] = None,
    width: int = 1600,
    height: int = 960,
) -> Image.Image:
    """
    Renders a realistic hospital-style pink-grid 3x4 12-lead ECG printout image
    from a 100 Hz (1000, 12) recording at exact 10 mm/mV calibration (100 px/mV
    where 50 px = 5mm major grid = 0.5 mV).
    """
    img = Image.new("RGB", (width, height), color=(255, 250, 250))
    draw = ImageDraw.Draw(img)

    # Draw fine pink ECG graph grid (10 px = 1mm minor, 50 px = 5mm major)
    for x in range(0, width, 10):
        color = (240, 175, 175) if x % 50 == 0 else (250, 222, 222)
        draw.line([(x, 0), (x, height)], fill=color, width=1)
    for y in range(0, height, 10):
        color = (240, 175, 175) if y % 50 == 0 else (250, 222, 222)
        draw.line([(0, y), (width, y)], fill=color, width=1)

    pad_x, pad_y = 40, 40
    roi_w = width - 2 * pad_x
    roi_h = height - 2 * pad_y
    cell_w = roi_w // 4
    cell_h = roi_h // 3

    font = ImageFont.load_default()
    # Exact 10 mm/mV calibration: 1 major grid (50px = 5mm) = 0.5 mV -> 100 px/mV
    px_per_mv = 100.0

    for r_idx in range(3):
        for c_idx in range(4):
            lead_name = LAYOUT_3X4[r_idx][c_idx]
            lead_idx = STANDARD_12_LEADS.index(lead_name)
            seg = signal_1000x12[:250, lead_idx]

            x0 = pad_x + c_idx * cell_w
            y0 = pad_y + r_idx * cell_h
            mid_y = y0 + cell_h * 0.50

            # Label in top-left corner
            draw.text((x0 + 10, y0 + 8), lead_name, fill=(40, 40, 40), font=font)

            pts = []
            for i, val in enumerate(seg):
                px = x0 + 8 + (i / 249.0) * (cell_w - 16)
                py = np.clip(mid_y - float(val) * px_per_mv, y0 + 6, y0 + cell_h - 6)
                pts.append((px, float(py)))

            draw.line(pts, fill=(15, 15, 15), width=2)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)

    return img
