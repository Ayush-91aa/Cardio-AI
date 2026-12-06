"""
CardioAI - ECG Image Quality Gate & 3x4 Printout Digitizer (Experimental)
==========================================================================
Evaluates uploaded ECG photos (.jpg, .png) for capture quality BEFORE running
clinical inference. Rejects blurry, poorly lit, glary, tilted, low-resolution,
or non-ECG photos with clear, actionable feedback for the user.

If the photo passes the Image Quality Gate, extracts 12-lead waveforms from
standard 3x4 hospital ECG layouts (I..III, aVR..aVF, V1..V6), aligns them to
100 Hz (1000 x 12), and passes them to CardioAIMainRouter.
"""

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal as scipy_signal

from cardioai.data.ptbxl_schema import STANDARD_12_LEADS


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

    # Emphasize horizontal structure with vertical gradient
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


def _extract_trace_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Separates dark/black ECG waveform ink from pink/red/orange graph gridlines
    and white paper background.
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    saturation = max_ch - min_ch

    # Black/dark gray ECG ink has low luminance AND low color saturation
    # Pink/red gridlines have higher R than G/B (high saturation or higher luminance)
    local_bg = ndimage.median_filter(luminance, size=25)
    contrast_drop = local_bg - luminance

    # Pixel belongs to waveform ink if sufficiently darker than local paper and not strongly colored red
    is_neutral_dark = (luminance < 145.0) & (saturation < 65.0)
    is_local_ink = (contrast_drop > 28.0) & ((r - np.maximum(g, b)) < 45.0)
    mask = is_neutral_dark | is_local_ink
    return mask


def assess_ecg_image_quality(
    rgb: np.ndarray,
    min_width: int = 700,
    min_height: int = 400,
    min_blur_var: float = 45.0,
    max_skew_deg: float = 7.0,
) -> Tuple[ImageQualityReport, np.ndarray]:
    """
    Runs comprehensive optical & layout quality checks on an uploaded ECG photo.
    Returns (ImageQualityReport, binary_trace_mask).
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
    # Resize to standard width for scale-invariant blur measurement
    target_w = 1000
    target_h = max(int(round(h * (target_w / max(w, 1)))), 100)
    gray_scaled = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((target_w, target_h), Image.BILINEAR), dtype=np.float32)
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

    # Check uneven illumination across 4x4 spatial blocks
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
        # Pure blank white image or extreme washed-out overexposure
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
    trace_mask = _extract_trace_mask(rgb)
    ink_pct = float(np.mean(trace_mask) * 100.0)
    if ink_pct < 0.15:
        rejection_reasons.append(
            "No visible ECG waveform traces detected. Ensure you uploaded a clear 12-lead ECG printout."
        )
    elif ink_pct > 38.0:
        rejection_reasons.append(
            f"Too much dark background or clutter ({ink_pct:.1f}% dark pixels). Crop tightly to the white/pink ECG paper."
        )

    # 5. Skew / Tilt check (only meaningful if traces exist)
    skew_deg = 0.0
    if ink_pct >= 0.15 and ink_pct <= 38.0:
        skew_deg = _estimate_skew_degrees(trace_mask)
        if abs(skew_deg) > max_skew_deg:
            rejection_reasons.append(
                f"Photo is tilted by ~{abs(skew_deg):.1f}° (max allowed ±{max_skew_deg:.0f}°). Place the ECG sheet flat and align the camera parallel to the paper."
            )
        elif abs(skew_deg) > 3.5:
            warnings.append(f"Slight camera tilt detected (~{abs(skew_deg):.1f}°).")

    # Composite quality score [0..1]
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
    return report, trace_mask


def _trace_cell_waveform(cell_mask: np.ndarray, target_len: int = 250) -> Tuple[np.ndarray, float]:
    """
    Extracts a 1D voltage curve from a cropped binary lead panel (H_cell, W_cell).
    Uses continuity-aware column tracking and ignores tiny isolated text blobs.
    Returns (curve_mv, coverage_ratio).
    """
    h, w = cell_mask.shape
    if h < 16 or w < 30:
        return np.zeros(target_len, dtype=np.float32), 0.0

    # Skip top 18% and leftmost 8% only if text labels sit there? Better: track across all columns
    # but remove tiny disconnected small components (< 4 pixels)
    labeled, num_comp = ndimage.label(cell_mask)
    if num_comp > 0:
        sizes = ndimage.sum(cell_mask, labeled, range(1, num_comp + 1))
        clean_mask = np.zeros_like(cell_mask, dtype=bool)
        for idx, sz in enumerate(sizes, start=1):
            if sz >= 4:
                clean_mask |= (labeled == idx)
    else:
        clean_mask = cell_mask

    y_coords = np.full(w, np.nan, dtype=np.float32)
    # Estimate rough baseline median row from middle 80% of columns
    all_ys = np.where(clean_mask)[0]
    if len(all_ys) < 15:
        return np.zeros(target_len, dtype=np.float32), 0.0
    baseline_y = float(np.median(all_ys))

    prev_y = baseline_y
    for x in range(w):
        col_ys = np.where(clean_mask[:, x])[0]
        if len(col_ys) == 0:
            continue
        # If multiple hits in one column (e.g. text label + wave), pick cluster closest to prev_y
        if len(col_ys) > 8 and np.ptp(col_ys) > h * 0.35:
            # Filter points within reasonable distance from prev_y
            near = col_ys[np.abs(col_ys - prev_y) < h * 0.25]
            if len(near) > 0:
                col_ys = near
        y_val = float(np.median(col_ys))
        y_coords[x] = y_val
        prev_y = y_val

    valid_idx = np.where(~np.isnan(y_coords))[0]
    coverage = float(len(valid_idx) / max(w, 1))
    if len(valid_idx) < 10:
        return np.zeros(target_len, dtype=np.float32), coverage

    # Interpolate missing gaps linearly
    interp_y = np.interp(np.arange(w), valid_idx, y_coords[valid_idx])

    # Convert pixel y (top=0) to relative amplitude (up is positive)
    centered = np.median(interp_y) - interp_y
    # Approximate standard ECG scale: panel height typically spans ~3.0 - 4.0 mV
    mv_signal = (centered / max(float(h), 1.0)) * 3.5

    resampled = scipy_signal.resample(mv_signal, target_len).astype(np.float32)
    return resampled, coverage


def digitize_ecg_image(
    source: Union[bytes, Path, str, Image.Image],
    min_lead_coverage: float = 0.60,
) -> ImageDigitizationResult:
    """
    Validates an uploaded ECG photo via the Image Quality Gate and, if valid,
    digitizes a standard 3x4 12-lead layout into a 100 Hz (1000, 12) array.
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
    quality_report, trace_mask = assess_ecg_image_quality(rgb)

    if not quality_report.is_usable:
        return ImageDigitizationResult(
            image_quality=quality_report,
            signal_100hz=None,
        )

    # Locate bounding box of the ECG grid / trace area
    ys, xs = np.where(trace_mask)
    if len(ys) < 50:
        quality_report.is_usable = False
        quality_report.grade = "REJECTED"
        quality_report.rejection_reasons.append("Could not locate ECG trace region in image.")
        return ImageDigitizationResult(image_quality=quality_report, signal_100hz=None)

    y_min, y_max = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
    x_min, x_max = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))

    # Add tiny safe padding
    h_img, w_img = trace_mask.shape
    y_min = max(0, y_min - 8)
    y_max = min(h_img, y_max + 8)
    x_min = max(0, x_min - 8)
    x_max = min(w_img, x_max + 8)

    roi_mask = trace_mask[y_min:y_max, x_min:x_max]
    roi_h, roi_w = roi_mask.shape

    # Check if there is a 4th rhythm strip row at the bottom using horizontal ink density
    row_density = np.mean(roi_mask, axis=1)
    # Standard 3x4 takes 3 equal rows; if 4 distinct horizontal bands exist, use top 75% for 3x4
    cell_h = roi_h // 3
    cell_w = roi_w // 4

    extracted_leads: Dict[str, np.ndarray] = {}
    lead_coverages: Dict[str, float] = {}
    weak_leads: List[str] = []

    for r_idx in range(3):
        for c_idx in range(4):
            lead_name = LAYOUT_3X4[r_idx][c_idx]
            y0 = r_idx * cell_h + int(cell_h * 0.04)
            y1 = (r_idx + 1) * cell_h - int(cell_h * 0.04)
            x0 = c_idx * cell_w + int(cell_w * 0.03)
            x1 = (c_idx + 1) * cell_w - int(cell_w * 0.02)
            cell = roi_mask[y0:y1, x0:x1]

            # 2.5s at 100 Hz = 250 samples -> tile 4x to fill 10s (1000 samples)
            seg_250, cov = _trace_cell_waveform(cell, target_len=250)
            lead_coverages[lead_name] = round(cov, 3)

            if cov < min_lead_coverage or float(np.std(seg_250)) < 1e-4:
                weak_leads.append(lead_name)

            # Smooth tile across 10s (4 repeats of the 2.5s beat segment)
            extracted_leads[lead_name] = np.tile(seg_250, 4)[:1000]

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

    if weak_leads:
        quality_report.warnings.append(
            f"Low trace visibility in lead(s): {', '.join(weak_leads)}. Results may be less reliable."
        )

    signal_100hz = np.stack([extracted_leads[l] for l in STANDARD_12_LEADS], axis=1).astype(np.float32)
    quality_report.metrics["min_lead_coverage"] = round(min(lead_coverages.values()), 3)
    quality_report.warnings.append(
        "Experimental 3x4 Photo Digitizer: 2.5s lead segments tiled to 10s. Use digital .hea/.dat or .csv for highest accuracy."
    )

    return ImageDigitizationResult(
        image_quality=quality_report,
        signal_100hz=signal_100hz,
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
    from a 100 Hz (1000, 12) recording (first 2.5s per lead, matching clinical paper).
    Useful for testing & demonstrating the ECG Image Quality Gate + Digitizer.
    """
    img = Image.new("RGB", (width, height), color=(255, 250, 250))
    draw = ImageDraw.Draw(img)

    # Draw fine pink ECG graph grid (minor & major lines)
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

    for r_idx in range(3):
        for c_idx in range(4):
            lead_name = LAYOUT_3X4[r_idx][c_idx]
            lead_idx = STANDARD_12_LEADS.index(lead_name)
            seg = signal_1000x12[:250, lead_idx]

            x0 = pad_x + c_idx * cell_w
            y0 = pad_y + r_idx * cell_h
            mid_y = y0 + cell_h * 0.55

            # Label in top-left corner
            draw.text((x0 + 10, y0 + 8), lead_name, fill=(40, 40, 40), font=font)

            # Plot waveform at ~10 mm/mV visual scale
            px_per_mv = cell_h / 3.5
            pts = []
            for i, val in enumerate(seg):
                px = x0 + 12 + (i / 249.0) * (cell_w - 20)
                py = np.clip(mid_y - float(val) * px_per_mv, y0 + 6, y0 + cell_h - 6)
                pts.append((px, float(py)))

            draw.line(pts, fill=(15, 15, 15), width=2)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)

    return img
