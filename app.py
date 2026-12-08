"""Flask Web Backend for Multimodal Depression Tendency Assessment (EATD-Corpus).

Provides:
- Guided 3-prompt multimodal screening API (audio + text, or unimodal fallback without zero-padding)
- Local GPU Automatic Speech Recognition (ASR) endpoint & auto-transcription for audio-only speech
- Held-out validation demo runner (1-click end-to-end live demonstration)
- Model architecture & ablation report inspection API + chart serving
"""
from __future__ import annotations

import os
import sys
import traceback

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.asr import LocalASRService
from src.config import PROMPTS, PROMPT_LABELS_ZH, PROMPT_QUESTIONS_ZH, REPORTS_DIR, UPLOAD_DIR
from src.predictor import DepressionAssessmentService

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB
ALLOWED_AUDIO_EXTS = {"wav", "mp3", "ogg", "flac", "m4a"}

_service: Optional[DepressionAssessmentService] = None
_asr_service: Optional[LocalASRService] = None


def get_service() -> DepressionAssessmentService:
    global _service
    if _service is None:
        _service = DepressionAssessmentService()
    return _service


def get_asr_service() -> LocalASRService:
    global _asr_service
    if _asr_service is None:
        _asr_service = LocalASRService()
    return _asr_service


def _allowed_audio(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_AUDIO_EXTS


def _save_temp_audio(file_storage, prefix: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = f"{ts}_{prefix}_{secure_filename(file_storage.filename)}"
    dest = Path(UPLOAD_DIR) / safe_name
    file_storage.save(str(dest))
    return dest


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    svc = get_service()
    info = svc.get_model_info()
    return jsonify(
        {
            "status": "ok",
            "best_multimodal_model": info["best_multimodal_model"],
            "device": info["device"],
            "asr": get_asr_service().status(),
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.route("/api/model_info", methods=["GET"])
def model_info():
    svc = get_service()
    info = svc.get_model_info()
    info["asr"] = get_asr_service().status()
    info["prompts"] = [
        {"key": p, "label": PROMPT_LABELS_ZH[p], "question": PROMPT_QUESTIONS_ZH[p]}
        for p in PROMPTS
    ]
    return jsonify({"success": True, **info})


@app.route("/api/reports/<path:filename>", methods=["GET"])
def serve_report_image(filename: str):
    return send_from_directory(str(REPORTS_DIR), filename)


@app.route("/api/demo_samples", methods=["GET"])
def demo_samples():
    svc = get_service()
    return jsonify({"success": True, "samples": svc.list_validation_demos(limit=12)})


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    """Transcribe an uploaded or recorded audio clip using local GPU Whisper ASR."""
    temp_path: Optional[Path] = None
    try:
        audio_file = request.files.get("audio")
        if not audio_file or not audio_file.filename:
            return jsonify({"success": False, "error": "请上传或录制音频文件。"}), 400
        if not _allowed_audio(audio_file.filename):
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"不支持的音频格式（{audio_file.filename}），支持: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}",
                    }
                ),
                400,
            )
        temp_path = _save_temp_audio(audio_file, "asr")
        asr_res = get_asr_service().transcribe(str(temp_path))
        return jsonify({"success": True, **asr_res})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": f"语音转写失败: {exc}"}), 500
    finally:
        if temp_path and temp_path.exists():
            try:
                os.remove(temp_path)
            except OSError:
                pass


@app.route("/api/assess_demo/<subject_id>", methods=["POST"])
def assess_demo(subject_id: str):
    """Run live end-to-end inference on a held-out EATD validation subject."""
    try:
        svc = get_service()
        rec = svc.get_demo_record(subject_id)
        if rec is None:
            return jsonify({"success": False, "error": f"未找到验证集示例: {subject_id}"}), 404

        mode = (request.get_json(silent=True) or {}).get("mode", "multimodal")
        audio_paths = {p: rec.prompts[p].audio_path for p in PROMPTS} if mode in ("multimodal", "audio") else {}
        texts = {p: rec.prompts[p].text for p in PROMPTS} if mode in ("multimodal", "text") else {}

        result = svc.assess(prompt_audio_paths=audio_paths, prompt_texts=texts)
        result["demo_ground_truth"] = {
            "subject_id": rec.subject_id,
            "true_label": rec.label,
            "true_sds": round(rec.std_sds, 1),
            "texts": {p: rec.prompts[p].text for p in PROMPTS},
        }
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/assess", methods=["POST"])
def assess():
    """Run multimodal or unimodal depression screening from user-submitted prompts.

    When audio is supplied without text and `auto_asr` is enabled (default true),
    automatically transcribes the audio with local GPU ASR to unlock full multimodal fusion.
    """
    saved_paths = []
    try:
        prompt_texts: Dict[str, Optional[str]] = {}
        prompt_audios: Dict[str, Optional[str]] = {}
        auto_asr = True

        if request.is_json:
            payload = request.get_json(silent=True) or {}
            for p in PROMPTS:
                prompt_texts[p] = (payload.get(f"{p}_text") or payload.get(p) or "").strip()
        else:
            auto_asr = str(request.form.get("auto_asr", "true")).lower() not in ("false", "0", "no")
            for p in PROMPTS:
                prompt_texts[p] = (request.form.get(f"{p}_text") or "").strip()
                f = request.files.get(f"{p}_audio")
                if f and f.filename:
                    if not _allowed_audio(f.filename):
                        return (
                            jsonify(
                                {
                                    "success": False,
                                    "error": f"不支持的音频格式（{f.filename}），支持: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}",
                                }
                            ),
                            400,
                        )
                    dest = _save_temp_audio(f, p)
                    saved_paths.append(dest)
                    prompt_audios[p] = str(dest)

        # Automatic GPU ASR for any prompt that has audio but no manual transcript
        asr_transcripts: Dict[str, str] = {}
        asr_backend: Optional[str] = None
        if auto_asr:
            for p in PROMPTS:
                if prompt_audios.get(p) and not (prompt_texts.get(p) or "").strip():
                    asr_out = get_asr_service().transcribe(prompt_audios[p])
                    if asr_out.get("text"):
                        prompt_texts[p] = asr_out["text"]
                        asr_transcripts[p] = asr_out["text"]
                        asr_backend = asr_out.get("backend")

        svc = get_service()
        result = svc.assess(prompt_audio_paths=prompt_audios, prompt_texts=prompt_texts)
        if asr_transcripts:
            result["asr_transcripts"] = asr_transcripts
            result["asr_backend"] = asr_backend
        return jsonify(result)
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500
    finally:
        for p in saved_paths:
            try:
                if p.exists():
                    os.remove(p)
            except OSError:
                pass


if __name__ == "__main__":
    print("=" * 80)
    print("Multimodal Depression Tendency Assessment Web App")
    print("=" * 80)
    svc = get_service()
    info = svc.get_model_info()
    print(f"Best Multimodal Model : {info['best_multimodal_model']}")
    print(f"Text Encoder          : {info['text_model_name']} ({info['device']})")
    print(f"Acoustic Features     : openSMILE eGeMAPS={info['use_opensmile']}")
    print(f"Local GPU ASR         : {get_asr_service().status()['backend']}")
    print("Server URL            : http://localhost:5000")
    print("=" * 80)
    app.run(debug=False, host="0.0.0.0", port=5000)
