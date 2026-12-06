"""
CardioAI Test Suite: 1D-ResNet Architecture & FastAPI Endpoints Tests
======================================================================
Verifies:
  1. ECGResNet1D forward pass shapes and CardioAICNNExpert saliency output.
  2. FastAPI health, samples, and CSV upload inference endpoints.
"""

import io
import numpy as np
import pytest


def test_ecg_resnet1d_forward_and_explain(tmp_path):
    torch = pytest.importorskip("torch")
    from cardioai.models.cnn_1d import ECGResNet1D, CardioAICNNExpert

    net = ECGResNet1D(in_leads=12, base_channels=16)
    x = torch.randn(2, 12, 1000)
    out = net(x)
    assert out.shape == (2, 1)

    expert = CardioAICNNExpert(net, target_superclass="MI", optimal_threshold=0.5, device=torch.device("cpu"))
    raw_ecg = np.random.default_rng(0).normal(0, 0.5, size=(1000, 12)).astype(np.float32)

    prob = expert.predict_signal_proba(raw_ecg, fs=100.0)
    assert 0.0 <= prob <= 1.0

    expl = expert.explain(raw_ecg, ecg_id=77, fs=100.0)
    assert expl.ecg_id == 77
    assert len(expl.lead_attributions) == 12
    assert "temporal_saliency" in expl.metadata
    assert len(expl.metadata["temporal_saliency"]) == 1000

    ckpt = tmp_path / "test_cnn.pt"
    expert.save(ckpt)
    loaded = CardioAICNNExpert.load(ckpt, device=torch.device("cpu"))
    prob2 = loaded.predict_signal_proba(raw_ecg, fs=100.0)
    assert pytest.approx(prob, abs=1e-4) == prob2


def test_fastapi_health_and_csv_upload():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from cardioai.api.app import app, standardize_uploaded_signal

    # Test resampling helper (500 Hz -> 100 Hz)
    sig_500 = np.random.default_rng(1).normal(0, 0.3, size=(5000, 12)).astype(np.float32)
    sig_100 = standardize_uploaded_signal(sig_500, input_fs=500.0)
    assert sig_100.shape == (1000, 12)

    client = TestClient(app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    body = health_res.json()
    assert body["status"] == "ok"
    assert len(body["experts_loaded"]) >= 1

    # Test CSV upload endpoint with a clean synthetic 12-lead ECG
    t = np.linspace(0, 10.0, 1000, endpoint=False)
    ecg = np.column_stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.1) for i in range(12)])
    csv_buf = io.StringIO()
    np.savetxt(csv_buf, ecg, delimiter=",", fmt="%.5f")

    upload_res = client.post(
        "/api/predict/upload",
        files=[("files", ("test_ecg.csv", csv_buf.getvalue().encode("utf-8"), "text/csv"))],
        data={"sampling_rate": "100", "abstain_on_poor_quality": "true"},
    )
    assert upload_res.status_code == 200
    payload = upload_res.json()
    assert payload["status"] in {"DIAGNOSIS_READY", "UNCERTAIN_BORDERLINE", "ABSTAINED_POOR_QUALITY"}
    assert "signal_quality" in payload
    assert "waveforms" in payload
    assert "narrative" in payload
    assert "en" in payload["narrative"]
    assert "hinglish" in payload["narrative"]

    # Test grounded /api/chat follow-up in both Simple English and Hinglish
    chat_en = client.post(
        "/api/chat",
        json={"question": "What do the highlighted leads mean?", "diagnosis": payload, "language": "en"},
    )
    assert chat_en.status_code == 200
    assert len(chat_en.json()["reply"]) > 20

    chat_hi = client.post(
        "/api/chat",
        json={"question": "Signal quality kaisi hai?", "diagnosis": payload, "language": "hinglish"},
    )
    assert chat_hi.status_code == 200
    assert "quality" in chat_hi.json()["reply"].lower()
