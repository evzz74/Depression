"""Dataset feature extraction with disk caching + live inference wrapper."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from src.audio_features import AcousticFeatureExtractor
from src.config import CACHE_DIR, DEFAULT_TEXT_MODEL, PROMPTS, TEXT_MODEL_REVISIONS, TRAIN_DIR, VAL_DIR
from src.data_loader import load_split
from src.text_features import TextFeatureExtractor


def _cache_paths(model_name: str, split: str) -> Tuple[Path, Path]:
    safe_tag = model_name.replace("/", "_").replace(":", "_")
    revision = TEXT_MODEL_REVISIONS.get(model_name, "default")
    return (
        CACHE_DIR / f"eatd_v2_{split}_{safe_tag}_{revision}.npz",
        CACHE_DIR / f"eatd_v2_{split}_{safe_tag}_{revision}.json",
    )


def extract_or_load_split_features(
    split: str,
    text_model_name: str = DEFAULT_TEXT_MODEL,
    force_recompute: bool = False,
) -> Dict[str, object]:
    """Extract/cache one split to keep validation inaccessible during selection."""
    split_dir = {"train": TRAIN_DIR, "val": VAL_DIR}[split]
    npz_path, meta_path = _cache_paths(text_model_name, split)
    if not force_recompute and npz_path.exists() and meta_path.exists():
        print(f"[Cache] Loading cached EATD features from {npz_path.name}")
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = dict(archive)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"arrays": arrays, "meta": meta}

    t0 = time.time()
    records = load_split(split_dir, split)
    print(f"[Data] Loaded {len(records)} {split} subjects")

    audio_ext = AcousticFeatureExtractor(use_opensmile=True)
    if not audio_ext.use_opensmile:
        raise RuntimeError("Iteration 2 requires openSMILE eGeMAPSv02 features.")
    print(f"[Audio] AcousticFeatureExtractor ready (openSMILE={audio_ext.use_opensmile}, prompt_dim={audio_ext.prompt_dim})")

    text_ext = TextFeatureExtractor(model_name=text_model_name)
    print(f"[Text] TextFeatureExtractor ready ({text_ext.model_name} on {text_ext.device}, dim={text_ext.embed_dim})")

    audio_list, text_emb_list, text_psy_list = [], [], []
    summaries = {}
    for idx, rec in enumerate(records, start=1):
        a_paths = {p: rec.prompts[p].audio_path for p in PROMPTS}
        t_texts = {p: rec.prompts[p].text for p in PROMPTS}
        a_vec, a_sum = audio_ext.extract_subject(a_paths)
        t_emb, t_psy, t_sum = text_ext.extract_subject(t_texts)
        audio_list.append(a_vec)
        text_emb_list.append(t_emb)
        text_psy_list.append(t_psy)
        summaries[rec.subject_id] = {
            "split": split, "label": rec.label, "raw_sds": rec.raw_sds, "std_sds": rec.std_sds,
            "audio": a_sum, "text": t_sum,
        }
        if idx % 20 == 0 or idx == len(records):
            print(f"  [{split}] Processed {idx}/{len(records)} subjects ({time.time() - t0:.1f}s)")

    arrays = {
        "audio": np.stack(audio_list),
        "text_emb": np.stack(text_emb_list),
        "text_psy": np.stack(text_psy_list),
        "y": np.array([rec.label for rec in records], dtype=np.int64),
        "sds": np.array([rec.std_sds for rec in records], dtype=np.float32),
    }
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "text_model_name": text_model_name,
        "text_model_revision": text_ext.revision,
        "use_opensmile": audio_ext.use_opensmile,
        "audio_dim": arrays["audio"].shape[1],
        "text_emb_dim": arrays["text_emb"].shape[1],
        "text_psy_dim": arrays["text_psy"].shape[1],
        "audio_feature_names": audio_ext.subject_feature_names,
        "subject_ids": [rec.subject_id for rec in records],
        "summaries": summaries,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Cache] Saved features to {npz_path.name} in {time.time() - t0:.1f}s")
    return {"arrays": arrays, "meta": meta}
