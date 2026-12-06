"""
CardioAI Test Suite: ECG Image Quality Gate & 3x4 Digitizer Tests
===================================================================
Verifies that:
  1. Clean 3x4 hospital-style ECG printouts pass the Image Quality Gate
     and digitize into (1000, 12) waveforms matching original signal shape.
  2. Blurry, dark/shadowed, tilted, low-res, and blank photos are REJECTED
     with specific, actionable rejection reasons for the user.
  3. FastAPI /api/predict/upload handles both clean and rejected ECG photos.
"""

import io
import numpy as np
import pytest
from PIL import Image, ImageFilter

from cardioai.preprocessing.image_digitizer import (
    digitize_ecg_image,
    render_hospital_ecg_printout,
)


def _make_sample_signal() -> np.ndarray:
    t = np.linspace(0, 10.0, 1000, endpoint=False)
    sig = np.zeros((1000, 12), dtype=np.float32)
    for i in range(12):
        sig[:, i] = 0.7 * np.sin(2 * np.pi * 1.2 * t + i * 0.2) + 0.25 * np.sin(2 * np.pi * 3.6 * t)
    return sig


def test_clean_ecg_printout_passes_and_digitizes():
    sig = _make_sample_signal()
    img = render_hospital_ecg_printout(sig)
    res = digitize_ecg_image(img)

    assert res.image_quality.is_usable is True
    assert res.image_quality.grade in {"EXCELLENT", "ACCEPTABLE"}
    assert res.signal_100hz is not None
    assert res.signal_100hz.shape == (1000, 12)

    # Extracted Lead I (first 250 samples) should correlate strongly with source Lead I
    corr = np.corrcoef(sig[:250, 0], res.signal_100hz[:250, 0])[0, 1]
    assert corr > 0.75


def test_blurry_photo_is_rejected():
    sig = _make_sample_signal()
    img = render_hospital_ecg_printout(sig).filter(ImageFilter.GaussianBlur(radius=6.0))
    res = digitize_ecg_image(img)

    assert res.image_quality.is_usable is False
    assert res.image_quality.grade == "REJECTED"
    assert res.signal_100hz is None
    assert any("blur" in r.lower() for r in res.image_quality.rejection_reasons)


def test_dark_shadowed_photo_is_rejected():
    sig = _make_sample_signal()
    img = render_hospital_ecg_printout(sig)
    arr = np.asarray(img, dtype=np.float32) * 0.22  # Very dark lighting
    dark_img = Image.fromarray(arr.astype(np.uint8))

    res = digitize_ecg_image(dark_img)
    assert res.image_quality.is_usable is False
    assert res.image_quality.grade == "REJECTED"
    assert any("dark" in r.lower() for r in res.image_quality.rejection_reasons)


def test_tilted_photo_is_rejected():
    sig = _make_sample_signal()
    img = render_hospital_ecg_printout(sig).rotate(14, expand=False, fillcolor=(255, 250, 250))
    res = digitize_ecg_image(img)

    assert res.image_quality.is_usable is False
    assert res.image_quality.grade == "REJECTED"
    assert any("tilt" in r.lower() for r in res.image_quality.rejection_reasons)


def test_low_resolution_blank_photo_is_rejected():
    blank = Image.new("RGB", (320, 200), color=(255, 255, 255))
    res = digitize_ecg_image(blank)

    assert res.image_quality.is_usable is False
    assert res.image_quality.grade == "REJECTED"
    assert any("resolution" in r.lower() for r in res.image_quality.rejection_reasons)


def test_fastapi_upload_clean_and_blurry_png():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from cardioai.api.app import app

    client = TestClient(app)
    sig = _make_sample_signal()
    clean_img = render_hospital_ecg_printout(sig)

    buf_clean = io.BytesIO()
    clean_img.save(buf_clean, format="PNG")
    res_ok = client.post(
        "/api/predict/upload",
        files=[("files", ("clean_ecg.png", buf_clean.getvalue(), "image/png"))],
    )
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["status"] != "REJECTED_POOR_IMAGE"
    assert body_ok["image_quality"]["is_usable"] is True
    assert len(body_ok["waveforms"]) == 12

    blurry_img = clean_img.filter(ImageFilter.GaussianBlur(radius=6.0))
    buf_blur = io.BytesIO()
    blurry_img.save(buf_blur, format="PNG")
    res_rej = client.post(
        "/api/predict/upload",
        files=[("files", ("blurry_ecg.png", buf_blur.getvalue(), "image/png"))],
    )
    assert res_rej.status_code == 200
    body_rej = res_rej.json()
    assert body_rej["status"] == "REJECTED_POOR_IMAGE"
    assert body_rej["image_quality"]["is_usable"] is False
    assert len(body_rej["image_quality"]["rejection_reasons"]) >= 1
