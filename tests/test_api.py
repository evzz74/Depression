"""Flask API & Local GPU ASR integration tests."""
from __future__ import annotations

import io
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pytest

from app import app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_and_health_and_model_info(client):
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "多模态抑郁倾向评估系统" in r_home.get_data(as_text=True)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.get_json()
    assert h["status"] == "ok"
    assert "asr" in h

    r_info = client.get("/api/model_info")
    assert r_info.status_code == 200
    info = r_info.get_json()
    assert info["success"] is True
    assert info["best_multimodal_model"] in ("early_fusion", "late_fusion", "pytorch_gated_fusion")

    r_chart = client.get("/api/reports/val_diagnostics.png")
    assert r_chart.status_code == 200
    assert len(r_chart.data) > 10000


def test_assess_validation_errors(client):
    r_empty = client.post("/api/assess", json={})
    assert r_empty.status_code == 400
    assert r_empty.get_json()["success"] is False

    r_bad_ext = client.post(
        "/api/assess",
        data={"positive_audio": (io.BytesIO(b"not-audio"), "malware.exe")},
        content_type="multipart/form-data",
    )
    assert r_bad_ext.status_code == 400
    assert r_bad_ext.get_json()["success"] is False


def test_assess_text_ranking_and_calibration_fields(client):
    r_dep = client.post(
        "/api/assess",
        json={
            "positive_text": "最近很难觉得开心，以前喜欢的事情也提不起兴趣，总觉得累。",
            "neutral_text": "每天作息混乱，晚上经常失眠，白天没有精力做事。",
            "negative_text": "最近压力非常大，很焦虑、很绝望，觉得自己什么都做不好，不想和人说话。",
        },
    )
    r_ok = client.post(
        "/api/assess",
        json={
            "positive_text": "周末和好朋友一起去爬山吃火锅，天气很好，感觉特别开心放松，充满能量。",
            "neutral_text": "平时按计划学习写代码，晚上去操场跑步，作息规律，和家人经常视频聊天。",
            "negative_text": "前几天代码遇到一个小问题排查了一会儿，解决之后心情就完全恢复了。",
        },
    )
    assert r_dep.status_code == 200 and r_ok.status_code == 200
    d_dep = r_dep.get_json()
    d_ok = r_ok.get_json()
    assert d_dep["risk_probability"] > d_ok["risk_probability"]
    assert "calibration_band" in d_dep
    assert "sds_uncertainty_mae" in d_dep


def test_demo_samples_and_assess_demo_all_modes(client):
    r_list = client.get("/api/demo_samples")
    assert r_list.status_code == 200
    samples = r_list.get_json()["samples"]
    assert len(samples) >= 2
    sid = samples[0]["subject_id"]

    for mode, expected_mode in [("multimodal", "multimodal"), ("text", "text_only"), ("audio", "audio_only")]:
        r = client.post(f"/api/assess_demo/{sid}", json={"mode": mode})
        assert r.status_code == 200
        body = r.get_json()
        assert body["success"] is True
        assert body["mode"] == expected_mode
        assert body["demo_ground_truth"]["subject_id"] == sid

    r_404 = client.post("/api/assess_demo/nonexistent_subject", json={"mode": "text"})
    assert r_404.status_code == 404


def test_transcribe_and_auto_asr_multimodal_upgrade(client):
    wav_candidates = sorted(Path("inputs/val").glob("*/positive.wav"))
    if not wav_candidates:
        pytest.skip("EATD validation WAV not available")
    wav_path = wav_candidates[0]

    # Direct /api/transcribe test
    with wav_path.open("rb") as f:
        r_tr = client.post(
            "/api/transcribe",
            data={"audio": (io.BytesIO(f.read()), "positive.wav")},
            content_type="multipart/form-data",
        )
    assert r_tr.status_code == 200
    tr = r_tr.get_json()
    assert tr["success"] is True
    assert len(tr["text"]) >= 5

    # Audio-only upload with auto_asr=true must auto-transcribe & run multimodal fusion
    with wav_path.open("rb") as f:
        r_mm = client.post(
            "/api/assess",
            data={
                "auto_asr": "true",
                "positive_audio": (io.BytesIO(f.read()), "positive.wav"),
            },
            content_type="multipart/form-data",
        )
    assert r_mm.status_code == 200
    body = r_mm.get_json()
    assert body["success"] is True
    assert body["mode"] == "multimodal"
    assert "positive" in body.get("asr_transcripts", {})
