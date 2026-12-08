"""Unit tests for feature extractors, Winsorization, and 3-mode predictor."""
from __future__ import annotations

import os
import wave
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest

from src.audio_features import AcousticFeatureExtractor
from src.config import SAMPLE_RATE
from src.predictor import DepressionAssessmentService, _calibration_band, _risk_level
from src.pytorch_fusion import QuantileClipper, build_reducer
from src.text_features import _extract_psycholinguistic


def _write_sine_wav(path: Path, duration_sec: float, freq_hz: float = 220.0) -> str:
    n_samples = int(SAMPLE_RATE * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    signal = (0.25 * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(signal.tobytes())
    return str(path)


def test_quantile_clipper_clips_unseen_outliers_and_nans():
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(100, 5))
    clipper = QuantileClipper(low_q=0.02, high_q=0.98).fit(X_train)

    X_test = np.array([[1000.0, -1000.0, np.nan, np.inf, 0.5]])
    clipped = clipper.transform(X_test)
    assert np.all(np.isfinite(clipped))
    assert clipped[0, 0] == pytest.approx(clipper.upper_[0])
    assert clipped[0, 1] == pytest.approx(clipper.lower_[1])
    assert clipped[0, 4] == pytest.approx(0.5)


@pytest.mark.parametrize("method,k", [("pca", 4), ("kbest", 4), ("pls", 3), ("scale", 0)])
def test_build_reducer_all_methods_finite(method: str, k: int):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 12))
    y_sds = rng.uniform(30.0, 75.0, size=40)
    reducer = build_reducer(method, k)
    X_proj = reducer.fit_transform(X, y_sds)
    expected_dim = 12 if method == "scale" else k
    assert X_proj.shape == (40, expected_dim)
    assert np.all(np.isfinite(X_proj))


def test_acoustic_extractor_handles_short_and_partial_prompts(tmp_path: Path):
    ext = AcousticFeatureExtractor(use_opensmile=True)
    short_wav = _write_sine_wav(tmp_path / "short.wav", duration_sec=0.35, freq_hz=180.0)
    normal_wav = _write_sine_wav(tmp_path / "normal.wav", duration_sec=1.5, freq_hz=240.0)

    # Single-prompt graceful fallback (missing neutral/negative must not raise or zero-pad)
    vec_partial, summ_partial = ext.extract_subject({"positive": short_wav})
    assert np.all(np.isfinite(vec_partial))
    assert vec_partial.shape[0] == len(ext.subject_feature_names)
    assert "positive" in summ_partial["per_prompt"]

    # Multi-prompt extraction
    vec_full, summ_full = ext.extract_subject(
        {"positive": normal_wav, "neutral": short_wav, "negative": normal_wav}
    )
    assert vec_full.shape == vec_partial.shape
    assert np.all(np.isfinite(vec_full))
    assert summ_full["avg_duration_sec"] > 0


def test_psycholinguistic_features_capture_negation_and_pronouns():
    vec_neg, s_neg = _extract_psycholinguistic("我最近很难过，不想说话，觉得自己什么都做不好，很焦虑。")
    vec_pos, s_pos = _extract_psycholinguistic("周末和朋友出去玩非常开心放松，天气温暖舒服。")
    assert np.all(np.isfinite(vec_neg)) and np.all(np.isfinite(vec_pos))
    assert s_neg["first_person_ratio"] > s_pos["first_person_ratio"]
    assert s_neg["negation_ratio"] > s_pos["negation_ratio"]
    assert s_pos["affect_balance"] > s_neg["affect_balance"]


def test_risk_level_and_calibration_band_gray_zone():
    th = 0.35
    assert _risk_level(0.15, th)["code"] == "low"
    assert _risk_level(0.37, th)["code"] == "borderline"  # inside [0.27, 0.43] gray zone
    assert _risk_level(0.48, th)["code"] == "elevated"
    assert _risk_level(0.65, th)["code"] == "high"

    band = _calibration_band(0.37, th)
    assert band["in_gray_zone"] is True
    assert band["margin_from_threshold"] == pytest.approx(0.02)


def test_predictor_three_modes_and_no_zero_padding(tmp_path: Path):
    svc = DepressionAssessmentService()
    wav = _write_sine_wav(tmp_path / "sample.wav", duration_sec=1.5)

    res_txt = svc.assess(prompt_texts={"negative": "我最近压力很大，很焦虑也很难过，睡不好觉。"})
    assert res_txt["mode"] == "text_only"
    assert res_txt["modality_breakdown"]["audio_prob"] is None
    assert res_txt["modality_breakdown"]["text_prob"] is not None
    assert "calibration_band" in res_txt and res_txt["sds_uncertainty_mae"] > 0

    res_aud = svc.assess(prompt_audio_paths={"positive": wav})
    assert res_aud["mode"] == "audio_only"
    assert res_aud["modality_breakdown"]["text_prob"] is None
    assert res_aud["modality_breakdown"]["audio_prob"] is not None

    res_mm = svc.assess(
        prompt_audio_paths={"positive": wav, "neutral": wav, "negative": wav},
        prompt_texts={"positive": "周末很开心", "neutral": "日常工作", "negative": "有点累"},
    )
    assert res_mm["mode"] == "multimodal"
    assert res_mm["modality_breakdown"]["attention_weights"] is not None
    w = res_mm["modality_breakdown"]["attention_weights"]
    assert pytest.approx(w["audio"] + w["text"], abs=1e-2) == 1.0
