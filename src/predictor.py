"""Production inference service for Multimodal Depression Tendency Assessment.

Supports three clean operating modes WITHOUT dummy zero-padding:
- multimodal: Audio + Text -> uses best CV-selected multimodal model + PyTorch modality attention
- text:       Text only    -> uses dedicated text-only pipeline
- audio:      Audio only   -> uses dedicated audio-only pipeline
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

from src.audio_features import AcousticFeatureExtractor
from src.config import MODELS_DIR, PROMPTS, SDS_THRESHOLD, VAL_DIR
from src.data_loader import load_split
from src.pytorch_fusion import TorchGatedFusionModel, blend_sds_risk
from src.text_features import TextFeatureExtractor


def _sds_band(score: float) -> Dict[str, str]:
    if score < 53.0:
        return {"level": "低风险（正常范围）", "code": "normal", "color": "#2e7d32"}
    if score < 63.0:
        return {"level": "轻度抑郁倾向", "code": "mild", "color": "#ed6c02"}
    if score < 73.0:
        return {"level": "中度抑郁倾向", "code": "moderate", "color": "#d84315"}
    return {"level": "重度抑郁倾向", "code": "severe", "color": "#c62828"}


GRAY_ZONE_HALF_WIDTH = 0.08


def _risk_level(prob: float, threshold: float) -> Dict[str, str]:
    """Calibrated 4-tier screening scale with an explicit gray zone around the OOF cutoff."""
    low_cut = max(0.20, threshold - GRAY_ZONE_HALF_WIDTH)
    gray_high = min(0.85, threshold + GRAY_ZONE_HALF_WIDTH)
    high_cut = min(0.92, threshold + 0.22)
    if prob < low_cut:
        return {
            "label": "低风险",
            "code": "low",
            "color": "#16a34a",
            "advice": "低于筛查参考线，当前样本未检出明显抑郁倾向信号。",
        }
    if prob < gray_high:
        return {
            "label": "临界关注（校准灰区）",
            "code": "borderline",
            "color": "#d97706",
            "advice": "处于高灵敏度筛查阈值附近，小样本概率存在一定波动，建议结合完整三问音视频与量表综合复核。",
        }
    if prob < high_cut:
        return {
            "label": "中度倾向关注",
            "code": "elevated",
            "color": "#ea580c",
            "advice": "高于筛查参考线且超出灰区，建议关注近期情绪、睡眠与精力状态，必要时进行专业量表评估。",
        }
    return {
        "label": "高风险提示",
        "code": "high",
        "color": "#dc2626",
        "advice": "显著高于筛查参考线，建议及时寻求专业心理咨询师或精神科医生评估。",
    }


def _calibration_band(prob: float, threshold: float) -> Dict[str, object]:
    low = round(max(0.0, threshold - GRAY_ZONE_HALF_WIDTH), 4)
    high = round(min(1.0, threshold + GRAY_ZONE_HALF_WIDTH), 4)
    return {
        "gray_zone_low": low,
        "threshold": round(float(threshold), 4),
        "gray_zone_high": high,
        "margin_from_threshold": round(float(prob - threshold), 4),
        "in_gray_zone": bool(low <= prob <= high),
    }


def _build_observations(
    audio_summary: Optional[Dict[str, object]],
    text_summary: Optional[Dict[str, object]],
) -> List[str]:
    notes: List[str] = []
    if audio_summary:
        pause = float(audio_summary.get("avg_pause_ratio", 0.0))
        rate = float(audio_summary.get("avg_speech_rate_hz", 0.0))
        f0_std = float(audio_summary.get("avg_pitch_variability_hz", 0.0))
        notes.append(f"静音或停顿占比 {pause*100:.1f}%，音节起始率估计 {rate:.2f}/s。")
        if f0_std > 0:
            notes.append(f"基频标准差 {f0_std:.1f} Hz。")

    if text_summary:
        fp = float(text_summary.get("avg_first_person_ratio", 0.0))
        neg = float(text_summary.get("avg_negation_ratio", 0.0))
        bal = float(text_summary.get("avg_affect_balance", 0.0))
        avg_len = float(text_summary.get("avg_char_count", 0.0))
        notes.append(f"平均每题回答 {avg_len:.0f} 字，第一人称词占比 {fp*100:.1f}%，否定词占比 {neg*100:.1f}%。")
        notes.append(f"正向情绪词与负向情绪词的占比差为 {bal*100:.1f} 个百分点。")

    return notes


class DepressionAssessmentService:
    """Loads saved artifacts and runs live multimodal or unimodal depression screening."""

    def __init__(self, bundle_path: Optional[Path] = None):
        self.bundle_path = bundle_path or (MODELS_DIR / "depression_bundle.joblib")
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {self.bundle_path}. Run `python -m src.train` first."
            )

        self.bundle = joblib.load(self.bundle_path)
        self.audio_extractor = AcousticFeatureExtractor(use_opensmile=self.bundle["use_opensmile"])
        self.text_extractor = TextFeatureExtractor(
            model_name=self.bundle["text_model_name"],
            revision=self.bundle.get("text_model_revision"),
        )
        self.sds_risk_weights = self.bundle.get("sds_risk_weights", {})
        self.pt_models = [
            TorchGatedFusionModel.from_state_bundle(b)
            for b in self.bundle["pytorch_gated_bundles"]
        ]
        self._val_demo_cache = None

    def get_model_info(self) -> Dict[str, object]:
        return {
            "best_multimodal_model": self.bundle["best_multimodal_model"],
            "text_model_name": self.bundle["text_model_name"],
            "text_model_revision": self.bundle.get("text_model_revision"),
            "use_opensmile": self.bundle["use_opensmile"],
            "sds_threshold": SDS_THRESHOLD,
            "thresholds": self.bundle["thresholds"],
            "late_fusion_weights": self.bundle["late_fusion_weights"],
            "sds_risk_weights": self.sds_risk_weights,
            "evaluation_summary": self.bundle["report_summary"],
            "device": self.text_extractor.device,
        }

    def list_validation_demos(self, limit: int = 12) -> List[Dict[str, object]]:
        """Return balanced held-out validation subjects for 1-click live demo."""
        if self._val_demo_cache is None:
            recs = load_split(VAL_DIR, "val")
            dep = [r for r in recs if r.label == 1]
            norm = [r for r in recs if r.label == 0]
            # Interleave depressed & normal subjects so user can compare both easily
            chosen = dep[: limit // 2] + norm[: limit - min(len(dep), limit // 2)]
            self._val_demo_cache = {r.subject_id: r for r in chosen}

        items = []
        for sid, r in self._val_demo_cache.items():
            items.append(
                {
                    "subject_id": sid,
                    "true_label": r.label,
                    "true_sds": round(r.std_sds, 1),
                    "texts": {p: r.prompts[p].text for p in PROMPTS},
                }
            )
        return items

    def get_demo_record(self, subject_id: str):
        if self._val_demo_cache is None:
            self.list_validation_demos()
        return self._val_demo_cache.get(subject_id)

    def assess(
        self,
        prompt_audio_paths: Optional[Dict[str, Optional[str]]] = None,
        prompt_texts: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, object]:
        prompt_audio_paths = prompt_audio_paths or {}
        prompt_texts = prompt_texts or {}

        has_audio = any(bool(prompt_audio_paths.get(p)) for p in PROMPTS)
        has_text = any(bool((prompt_texts.get(p) or "").strip()) for p in PROMPTS)

        if not has_audio and not has_text:
            raise ValueError("请至少提供一段语音或一段文字回答。")

        a_vec = None
        a_sum = None
        a_prob = None
        a_sds = None

        t_emb = None
        t_psy = None
        t_sum = None
        t_prob = None
        t_sds = None

        if has_audio:
            a_vec, a_sum = self.audio_extractor.extract_subject(prompt_audio_paths)
            x_a = a_vec.reshape(1, -1)
            a_prob = float(self.bundle["audio_clf"].predict_proba(x_a)[0, 1])
            a_sds = float(self.bundle["audio_reg"].predict(x_a)[0])
            a_prob = float(blend_sds_risk(a_prob, a_sds, self.sds_risk_weights.get("audio_only", 0.0)))

        if has_text:
            t_emb, t_psy, t_sum = self.text_extractor.extract_subject(prompt_texts)
            x_t = np.concatenate([t_emb, t_psy], axis=0).reshape(1, -1)
            t_prob = float(self.bundle["text_clf"].predict_proba(x_t)[0, 1])
            t_sds = float(self.bundle["text_reg"].predict(x_t)[0])
            t_prob = float(blend_sds_risk(t_prob, t_sds, self.sds_risk_weights.get("text_only", 0.0)))

        attn_audio_w: Optional[float] = None
        attn_text_w: Optional[float] = None
        pt_prob: Optional[float] = None
        pt_sds: Optional[float] = None

        if has_audio and has_text:
            mode = "multimodal"
            best_key = self.bundle["best_multimodal_model"]
            th = float(self.bundle["thresholds"][best_key])

            x_a = a_vec.reshape(1, -1)
            x_te = t_emb.reshape(1, -1)
            x_tp = t_psy.reshape(1, -1)
            x_all = np.concatenate([x_a, x_te, x_tp], axis=1)

            # Always compute PyTorch Gated Attention outputs for interpretable modality weighting
            pt_outs = [m.predict_all(x_a, x_te, x_tp) for m in self.pt_models]
            pt_prob = float(np.mean([o["probs"][0] for o in pt_outs]))
            pt_sds = float(np.mean([o["sds"][0] for o in pt_outs]))
            pt_prob = float(blend_sds_risk(
                pt_prob, pt_sds, self.sds_risk_weights.get("pytorch_gated_fusion", 0.0)
            ))
            attn_avg = np.mean([o["modality_weights"][0] for o in pt_outs], axis=0)
            attn_audio_w = round(float(attn_avg[0]), 3)
            attn_text_w = round(float(attn_avg[1]), 3)

            if best_key == "late_fusion":
                w_c = float(self.bundle["late_fusion_weights"]["audio_weight_cls"])
                w_r = float(self.bundle["late_fusion_weights"]["audio_weight_reg"])
                final_prob = w_c * a_prob + (1.0 - w_c) * t_prob
                final_sds = w_r * a_sds + (1.0 - w_r) * t_sds
            elif best_key == "early_fusion":
                final_prob = float(self.bundle["early_clf"].predict_proba(x_all)[0, 1])
                final_sds = float(self.bundle["early_reg"].predict(x_all)[0])
                final_prob = float(blend_sds_risk(
                    final_prob, final_sds, self.sds_risk_weights.get("early_fusion", 0.0)
                ))
            else:
                final_prob = pt_prob
                final_sds = pt_sds

            model_used = best_key
        elif has_text:
            mode = "text_only"
            model_used = "text_only"
            th = float(self.bundle["thresholds"]["text_only"])
            final_prob = t_prob
            final_sds = t_sds
        else:
            mode = "audio_only"
            model_used = "audio_only"
            th = float(self.bundle["thresholds"]["audio_only"])
            final_prob = a_prob
            final_sds = a_sds

        final_sds = float(np.clip(final_sds, 25.0, 95.0))
        final_prob = float(np.clip(final_prob, 0.0, 1.0))
        predicted_label = 1 if final_prob >= th else 0

        report_summary = self.bundle.get("report_summary", {})
        model_report = report_summary.get(model_used, {})
        sds_mae_ref = (
            model_report.get("val", {}).get("sds_mae")
            or model_report.get("cv", {}).get("sds_mae")
            or 8.0
        )

        return {
            "success": True,
            "mode": mode,
            "model_used": model_used,
            "predicted_label": predicted_label,
            "risk_probability": round(final_prob, 4),
            "threshold": round(float(th), 4),
            "risk_level": _risk_level(final_prob, th),
            "calibration_band": _calibration_band(final_prob, th),
            "estimated_sds": round(final_sds, 1),
            "sds_uncertainty_mae": round(float(sds_mae_ref), 1),
            "sds_band": _sds_band(final_sds),
            "modality_breakdown": {
                "audio_prob": round(a_prob, 4) if a_prob is not None else None,
                "audio_threshold": round(float(self.bundle["thresholds"]["audio_only"]), 4),
                "audio_sds": round(float(np.clip(a_sds, 25.0, 95.0)), 1) if a_sds is not None else None,
                "text_prob": round(t_prob, 4) if t_prob is not None else None,
                "text_threshold": round(float(self.bundle["thresholds"]["text_only"]), 4),
                "text_sds": round(float(np.clip(t_sds, 25.0, 95.0)), 1) if t_sds is not None else None,
                "pytorch_gated_prob": round(pt_prob, 4) if pt_prob is not None else None,
                "pytorch_gated_sds": round(float(np.clip(pt_sds, 25.0, 95.0)), 1) if pt_sds is not None else None,
                "attention_weights": (
                    {"audio": attn_audio_w, "text": attn_text_w}
                    if attn_audio_w is not None
                    else None
                ),
            },
            "indicators": {
                "audio": a_sum,
                "text": t_sum,
            },
            "observations": _build_observations(a_sum, t_sum),
            "disclaimer": "本系统为基于 EATD-Corpus 公开数据集训练的多模态机器学习研究与演示原型，评估结果仅供辅助参考，不构成任何临床医疗诊断依据。如有持续情绪困扰，请及时寻求专业心理医生帮助。",
            "timestamp": datetime.now().isoformat(),
        }
