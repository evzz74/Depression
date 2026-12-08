"""Flask Web Backend for Multimodal Depression Tendency Assessment (EATD-Corpus).

Provides:
- Guided 3-prompt multimodal screening API (audio + text, or unimodal fallback without zero-padding)
- Held-out validation demo runner (1-click end-to-end live demonstration)
- Model architecture & ablation report inspection API + chart serving
"""
from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.config import PROMPTS, PROMPT_LABELS_ZH, PROMPT_QUESTIONS_ZH, REPORTS_DIR, UPLOAD_DIR
from src.predictor import DepressionAssessmentService

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB
ALLOWED_AUDIO_EXTS = {"wav", "mp3", "ogg", "flac", "m4a"}

_service: Optional[DepressionAssessmentService] = None


def get_service() -> DepressionAssessmentService:
    global _service
    if _service is None:
        _service = DepressionAssessmentService()
    return _service


def _allowed_audio(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_AUDIO_EXTS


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
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.route("/api/model_info", methods=["GET"])
def model_info():
    svc = get_service()
    info = svc.get_model_info()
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


@app.route("/api/assess_demo/<subject_id>", methods=["POST"])
def assess_demo(subject_id: str):
    """Run live end-to-end inference on a held-out EATD validation subject."""
    try:
        svc = get_service()
        rec = svc.get_demo_record(subject_id)
        if rec is None:
            return jsonify({"success": False, "error": f"未找到验证集示例: {subject_id}"}), 404

        mode = (request.get_json(silent=True) or {}).get("mode", "multimodal")
        mode = {"audio": "audio_only", "text": "text_only"}.get(mode, mode)
        if mode not in ("multimodal", "audio_only", "text_only"):
            return jsonify({"success": False, "error": "不支持的评估模式。"}), 400
        audio_paths = {p: rec.prompts[p].audio_path for p in PROMPTS} if mode != "text_only" else {}
        texts = {p: rec.prompts[p].text for p in PROMPTS} if mode != "audio_only" else {}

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
    """Run multimodal or unimodal depression screening from user-submitted prompts."""
    saved_paths = []
    try:
        prompt_texts: Dict[str, Optional[str]] = {}
        prompt_audios: Dict[str, Optional[str]] = {}

        if request.is_json:
            payload = request.get_json(silent=True) or {}
            for p in PROMPTS:
                prompt_texts[p] = (payload.get(f"{p}_text") or payload.get(p) or "").strip()
        else:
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
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    safe_name = f"{ts}_{p}_{secure_filename(f.filename)}"
                    dest = Path(UPLOAD_DIR) / safe_name
                    f.save(str(dest))
                    saved_paths.append(dest)
                    prompt_audios[p] = str(dest)

        svc = get_service()
        result = svc.assess(prompt_audio_paths=prompt_audios, prompt_texts=prompt_texts)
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
    print("Server URL            : http://localhost:5000")
    print("=" * 80)
    app.run(debug=False, host="0.0.0.0", port=5000)
