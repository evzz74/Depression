"""Local GPU Automatic Speech Recognition (ASR) service for Chinese interview audio.

Uses `faster-whisper` on CUDA when CTranslate2 CUDA libraries are compatible, with
automatic fallback to PyTorch `transformers` Whisper on CUDA (RTX 5060 cu130) or
`faster-whisper` CPU int8 so live microphone & audio-only uploads work reliably.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import librosa
import torch

from src.config import DEFAULT_ASR_MODEL, HF_MIRROR, SAMPLE_RATE

SIMPLIFIED_PROMPT = "以下是普通话心理访谈录音的简体中文逐字转写，包含标准标点。"


class LocalASRService:
    """Lazy-loaded local Whisper ASR service optimized for Chinese speech on GPU."""

    def __init__(self, model_size: str = DEFAULT_ASR_MODEL):
        if "HF_ENDPOINT" not in os.environ and HF_MIRROR:
            os.environ["HF_ENDPOINT"] = HF_MIRROR
        self.model_size = model_size
        self.backend: Optional[str] = None
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self._fw_model = None
        self._hf_pipe = None

    def _ensure_loaded(self) -> None:
        if self.backend is not None:
            return

        # 1. Try faster-whisper on CUDA first
        if torch.cuda.is_available():
            try:
                from faster_whisper import WhisperModel

                model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                # Probe one tiny silent array to verify cuBLAS/cuDNN kernels actually execute
                import numpy as np

                segs, _ = model.transcribe(
                    np.zeros(SAMPLE_RATE, dtype=np.float32), language="zh", beam_size=1
                )
                list(segs)
                self._fw_model = model
                self.backend = f"faster-whisper ({self.model_size}, cuda/fp16)"
                self.device = "cuda"
                return
            except Exception as exc:
                print(f"[ASR] faster-whisper CUDA unavailable ({exc}); trying PyTorch CUDA Whisper...")

        # 2. Try PyTorch transformers Whisper directly on RTX 5060 CUDA
        if torch.cuda.is_available():
            try:
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

                hf_id = (
                    self.model_size
                    if "/" in self.model_size
                    else f"openai/whisper-{self.model_size}"
                )
                processor = AutoProcessor.from_pretrained(hf_id)
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    hf_id, torch_dtype=torch.float16
                ).to("cuda")
                model.eval()
                self._hf_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor,
                    torch_dtype=torch.float16,
                    device="cuda",
                )
                self.backend = f"transformers-whisper ({hf_id}, cuda/fp16)"
                self.device = "cuda"
                return
            except Exception as exc:
                print(f"[ASR] PyTorch CUDA Whisper unavailable ({exc}); falling back to CPU int8...")

        # 3. Reliable CPU int8 fallback
        from faster_whisper import WhisperModel

        self._fw_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        self.backend = f"faster-whisper ({self.model_size}, cpu/int8)"
        self.device = "cpu"

    def status(self) -> Dict[str, object]:
        return {
            "loaded": self.backend is not None,
            "model_size": self.model_size,
            "backend": self.backend or f"lazy ({self.model_size}, auto GPU/CPU)",
            "device": self.device,
        }

    def transcribe(self, audio_path: str) -> Dict[str, object]:
        """Transcribe an audio file to Simplified Chinese text."""
        self._ensure_loaded()
        t0 = time.time()

        if self._fw_model is not None:
            segments, info = self._fw_model.transcribe(
                audio_path,
                language="zh",
                beam_size=3,
                vad_filter=True,
                initial_prompt=SIMPLIFIED_PROMPT,
            )
            text = "".join(seg.text.strip() for seg in segments).strip()
            duration = round(float(getattr(info, "duration", 0.0)), 2)
        else:
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
            duration = round(float(len(y)) / float(sr), 2)
            out = self._hf_pipe(
                {"raw": y, "sampling_rate": SAMPLE_RATE},
                generate_kwargs={"language": "zh", "task": "transcribe"},
                return_timestamps=duration > 28.0,
            )
            text = (out.get("text") or "").strip()

        return {
            "text": text,
            "duration_sec": duration,
            "elapsed_sec": round(time.time() - t0, 2),
            "backend": self.backend,
            "device": self.device,
        }
