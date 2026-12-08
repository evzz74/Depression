"""Subject-level data loader for EATD-Corpus."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from src.config import PROMPTS, SDS_THRESHOLD, TRAIN_DIR, VAL_DIR


@dataclass
class PromptSample:
    prompt: str
    audio_path: str
    text: str


@dataclass
class SubjectRecord:
    subject_id: str
    split: str
    raw_sds: float
    std_sds: float
    label: int  # 1 = depressed (std_sds >= 53), 0 = non-depressed
    prompts: Dict[str, PromptSample]


def load_split(split_dir: Path, split_name: str) -> List[SubjectRecord]:
    """Load all subjects from an EATD split directory.

    Always uses the raw `{prompt}.wav` consistently across train and val to avoid
    the train/val VAD-trimming mismatch (`val/*_out.wav` has VAD-trimmed files
    including 0-second clips, whereas `train/*_out.wav` is untrimmed).
    """
    records: List[SubjectRecord] = []
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    for subj_dir in sorted(split_dir.iterdir()):
        if not subj_dir.is_dir():
            continue

        raw_label_file = subj_dir / "label.txt"
        std_label_file = subj_dir / "new_label.txt"
        if not raw_label_file.exists() and not std_label_file.exists():
            continue

        raw_sds = float(raw_label_file.read_text(encoding="utf-8").strip()) if raw_label_file.exists() else 0.0
        std_sds = (
            float(std_label_file.read_text(encoding="utf-8").strip())
            if std_label_file.exists()
            else raw_sds * 1.25
        )
        if not raw_label_file.exists():
            raw_sds = std_sds / 1.25

        prompts_map: Dict[str, PromptSample] = {}
        complete = True
        for prompt in PROMPTS:
            wav_file = subj_dir / f"{prompt}.wav"
            txt_file = subj_dir / f"{prompt}.txt"
            if not wav_file.exists() or not txt_file.exists():
                complete = False
                break
            text = txt_file.read_text(encoding="utf-8").strip()
            prompts_map[prompt] = PromptSample(
                prompt=prompt,
                audio_path=str(wav_file),
                text=text,
            )

        if not complete:
            continue

        records.append(
            SubjectRecord(
                subject_id=subj_dir.name,
                split=split_name,
                raw_sds=raw_sds,
                std_sds=std_sds,
                label=1 if std_sds >= SDS_THRESHOLD else 0,
                prompts=prompts_map,
            )
        )

    return records


def load_eatd_dataset() -> tuple[List[SubjectRecord], List[SubjectRecord]]:
    """Load official EATD train (83 subjects) and val (79 subjects) splits."""
    train_records = load_split(TRAIN_DIR, "train")
    val_records = load_split(VAL_DIR, "val")
    return train_records, val_records
