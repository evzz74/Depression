"""Acoustic & prosodic feature extraction for depression screening.

Combines:
1. openSMILE eGeMAPS v02 Functionals (88 clinically standard prosodic/voice-quality features)
2. Consistent energy-based VAD psychomotor indicators (duration, speech ratio, pause ratio,
   pitch mean/std, RMS energy mean/std, onset/syllable-rate proxy)
3. Subject-level aggregation across 3 interview prompts (positive, neutral, negative):
   - Per-prompt acoustic vectors
   - Cross-prompt mean & std (captures flat affect / affective blunting)
   - Positive-minus-negative affective reactivity delta
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np

from src.config import PROMPTS, SAMPLE_RATE

warnings.filterwarnings("ignore")

try:
    import opensmile

    _HAS_OPENSMILE = True
except ImportError:
    _HAS_OPENSMILE = False


CUSTOM_PROSODY_NAMES = [
    "duration_sec",
    "speech_ratio",
    "pause_ratio",
    "rms_mean",
    "rms_std",
    "f0_mean",
    "f0_std",
    "zcr_mean",
    "onset_rate",
    "spectral_centroid_mean",
]
AUDIO_CONTRAST_NAMES = (
    "log_duration_ratio_pos_neg", "log_speech_duration_ratio_pos_neg", "pause_ratio_delta_pos_neg",
    "log_duration_ratio_pos_neu", "log_speech_duration_ratio_pos_neu", "pause_ratio_delta_pos_neu",
)


class AcousticFeatureExtractor:
    """Extracts clinically interpretable acoustic features per prompt and per subject."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, use_opensmile: bool = True):
        self.sample_rate = sample_rate
        self.use_opensmile = use_opensmile and _HAS_OPENSMILE
        self._smile = None
        self._egemaps_names: List[str] = []

        if self.use_opensmile:
            self._smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
            self._egemaps_names = list(self._smile.feature_names)
        else:
            # Fallback feature names if opensmile is unavailable
            self._egemaps_names = (
                [f"mfcc_mean_{i}" for i in range(20)]
                + [f"mfcc_std_{i}" for i in range(20)]
                + [f"mfcc_delta_mean_{i}" for i in range(20)]
            )

    @property
    def prompt_feature_names(self) -> List[str]:
        return self._egemaps_names + CUSTOM_PROSODY_NAMES

    @property
    def prompt_dim(self) -> int:
        return len(self.prompt_feature_names)

    @property
    def subject_feature_names(self) -> List[str]:
        base = self.prompt_feature_names
        names: List[str] = []
        for p in PROMPTS:
            names.extend([f"audio_{p}_{n}" for n in base])
        names.extend([f"audio_mean_{n}" for n in base])
        names.extend([f"audio_std_{n}" for n in base])
        names.extend([f"audio_pos_minus_neg_{n}" for n in base])
        names.extend(f"audio_{name}" for name in AUDIO_CONTRAST_NAMES)
        for reference in ("neg", "neu"):
            names.extend(f"audio_z_pos_minus_{reference}_{n}" for n in self._egemaps_names)
        return names

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        if y.size == 0:
            y = np.zeros(self.sample_rate, dtype=np.float32)
        elif y.size < int(0.5 * self.sample_rate):
            y = np.pad(y, (0, int(0.5 * self.sample_rate) - y.size), mode="constant")
        return y.astype(np.float32), sr

    def _extract_custom_prosody(self, y: np.ndarray, sr: int) -> Tuple[np.ndarray, Dict[str, float]]:
        duration = float(len(y)) / float(sr)

        # Energy-based consistent VAD (top_db=28 works robustly for 16kHz interview audio)
        non_silent = librosa.effects.split(y, top_db=28) if np.any(y) else []
        speech_samples = int(sum(end - start for start, end in non_silent))
        speech_ratio = float(np.clip(speech_samples / max(len(y), 1), 0.0, 1.0))
        pause_ratio = 1.0 - speech_ratio

        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))

        # Fundamental frequency (F0) via YIN on voiced frames
        try:
            f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
            # Filter out unvoiced / boundary artifacts
            voiced = f0[(f0 > 70) & (f0 < 380) & np.isfinite(f0)]
            f0_mean = float(np.mean(voiced)) if voiced.size > 3 else 0.0
            f0_std = float(np.std(voiced)) if voiced.size > 3 else 0.0
        except Exception:
            f0_mean, f0_std = 0.0, 0.0

        # Zero crossing rate & spectral centroid
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        zcr_mean = float(np.mean(zcr))
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_mean = float(np.mean(centroid))

        # Speech onset rate (syllable-rate proxy over active speech duration)
        onsets = librosa.onset.onset_detect(y=y, sr=sr)
        active_dur = max(duration * speech_ratio, 0.5)
        onset_rate = float(len(onsets)) / active_dur

        vec = np.array(
            [
                duration,
                speech_ratio,
                pause_ratio,
                rms_mean,
                rms_std,
                f0_mean,
                f0_std,
                zcr_mean,
                onset_rate,
                centroid_mean,
            ],
            dtype=np.float32,
        )
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        summary = {
            "duration_sec": round(duration, 2),
            "speech_ratio": round(speech_ratio, 3),
            "pause_ratio": round(pause_ratio, 3),
            "rms_mean": round(rms_mean, 4),
            "f0_mean_hz": round(f0_mean, 1),
            "f0_std_hz": round(f0_std, 1),
            "onset_rate_hz": round(onset_rate, 2),
        }
        return vec, summary

    def extract_prompt(self, audio_path: str) -> Tuple[np.ndarray, Dict[str, float]]:
        """Extract acoustic vector + human-readable summary for one audio file."""
        y, sr = self._load_audio(audio_path)
        prosody_vec, summary = self._extract_custom_prosody(y, sr)

        if self.use_opensmile and self._smile is not None:
            try:
                df = self._smile.process_signal(y, sr)
                core_vec = df.iloc[0].to_numpy(dtype=np.float32)
            except Exception:
                core_vec = np.zeros(len(self._egemaps_names), dtype=np.float32)
        else:
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            mfcc_delta = librosa.feature.delta(mfcc)
            core_vec = np.concatenate(
                [np.mean(mfcc, axis=1), np.std(mfcc, axis=1), np.mean(mfcc_delta, axis=1)]
            ).astype(np.float32)

        core_vec = np.nan_to_num(core_vec, nan=0.0, posinf=0.0, neginf=0.0)
        full_vec = np.concatenate([core_vec, prosody_vec], axis=0)
        return full_vec, summary

    def extract_subject(
        self, prompt_audio_paths: Dict[str, Optional[str]]
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Extract subject-level acoustic features from up to 3 interview prompts.

        If a prompt is missing during live inference, gracefully fills it with the
        mean of available prompts (never zero-padding).
        """
        prompt_vecs: Dict[str, np.ndarray] = {}
        prompt_summaries: Dict[str, Dict[str, float]] = {}

        for p in PROMPTS:
            path = prompt_audio_paths.get(p)
            if path:
                vec, summ = self.extract_prompt(path)
                prompt_vecs[p] = vec
                prompt_summaries[p] = summ

        if not prompt_vecs:
            raise ValueError("At least one valid audio prompt is required.")

        avail_stack = np.stack(list(prompt_vecs.values()), axis=0)
        fallback_vec = np.mean(avail_stack, axis=0)

        ordered = [prompt_vecs.get(p, fallback_vec) for p in PROMPTS]
        stack3 = np.stack(ordered, axis=0)  # (3, D)

        mean_vec = fallback_vec
        std_vec = np.std(avail_stack, axis=0)
        delta_pos_neg = ordered[0] - ordered[2]  # positive - negative

        core_dim = len(self._egemaps_names)
        core_std = std_vec[:core_dim]
        safe_std = np.where(core_std > 1e-6, core_std, 1.0)
        z = (stack3[:, :core_dim] - mean_vec[:core_dim]) / safe_std
        z[:, core_std <= 1e-6] = 0.0
        duration = stack3[:, core_dim]
        speech_duration = duration * stack3[:, core_dim + 1]
        pause_ratio = stack3[:, core_dim + 2]
        behavior = np.array([
            delta
            for ref in (2, 1)
            for delta in (
                np.log1p(duration[0]) - np.log1p(duration[ref]),
                np.log1p(speech_duration[0]) - np.log1p(speech_duration[ref]),
                pause_ratio[0] - pause_ratio[ref],
            )
        ], dtype=np.float32)
        subject_vec = np.concatenate(
            [*ordered, mean_vec, std_vec, delta_pos_neg, behavior, z[0] - z[2], z[0] - z[1]]
        ).astype(np.float32)

        # Subject-level interpretable prosody metrics
        mean_pause = float(np.mean([s["pause_ratio"] for s in prompt_summaries.values()]))
        mean_onset = float(np.mean([s["onset_rate_hz"] for s in prompt_summaries.values()]))
        mean_f0_std = float(np.mean([s["f0_std_hz"] for s in prompt_summaries.values()]))
        mean_dur = float(np.mean([s["duration_sec"] for s in prompt_summaries.values()]))
        f0_contrast = 0.0
        if "positive" in prompt_summaries and "negative" in prompt_summaries:
            f0_contrast = round(
                prompt_summaries["positive"]["f0_mean_hz"]
                - prompt_summaries["negative"]["f0_mean_hz"],
                1,
            )

        summary = {
            "per_prompt": prompt_summaries,
            "avg_duration_sec": round(mean_dur, 2),
            "avg_pause_ratio": round(mean_pause, 3),
            "avg_speech_rate_hz": round(mean_onset, 2),
            "avg_pitch_variability_hz": round(mean_f0_std, 1),
            "pos_neg_pitch_contrast_hz": f0_contrast,
            "pos_neg_log_duration_ratio": round(float(behavior[0]), 3),
            "pos_neg_log_speech_duration_ratio": round(float(behavior[1]), 3),
            "pos_neg_pause_ratio_delta": round(float(behavior[2]), 3),
        }
        return subject_vec, summary
