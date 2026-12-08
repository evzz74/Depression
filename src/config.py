"""Central configuration for the Multimodal Depression Assessment project."""
import os
from pathlib import Path

# Avoid Windows OpenMP duplicate runtime abort when PyTorch + CTranslate2 coexist
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "inputs"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
UPLOAD_DIR = ROOT_DIR / "temp_uploads"

for _d in (CACHE_DIR, MODELS_DIR, REPORTS_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# EATD-Corpus domain settings
PROMPTS = ("positive", "neutral", "negative")
PROMPT_LABELS_ZH = {
    "positive": "积极访谈",
    "neutral": "中性访谈",
    "negative": "消极访谈",
}
PROMPT_QUESTIONS_ZH = {
    "positive": "请聊一件最近让你感到开心、放松或有成就感的事情，或者介绍一下你的好朋友。",
    "neutral": "请简单介绍一下你的日常学习/工作安排，或者你的家庭情况。",
    "negative": "请聊一件最近让你感到烦恼、压力大或不太开心的事情，或者你不喜欢的相处方式。",
}

# Standard Chinese SDS (Self-Rating Depression Scale) threshold
# new_label.txt = raw_sds * 1.25; >= 53 indicates mild-to-severe depressive tendency
SDS_THRESHOLD = 53.0
SAMPLE_RATE = 16000
RANDOM_SEED = 42

# Frozen Chinese sentiment checkpoint used to cache features and serve inference.
DEFAULT_TEXT_MODEL = os.environ.get("DEPRESSION_TEXT_MODEL", "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment")
TEXT_MODEL_REVISIONS = {
    "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment": "7c257c5cde3225d0789acfa8d67eb043289b0295",
}
DEFAULT_ASR_MODEL = os.environ.get("DEPRESSION_ASR_MODEL", "small")
HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
