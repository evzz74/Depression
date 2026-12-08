"""Frozen Chinese sentiment features and psycholinguistic response contrasts."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import jieba
import numpy as np
import torch
from src.config import DEFAULT_TEXT_MODEL, HF_MIRROR, PROMPTS, TEXT_MODEL_REVISIONS

# Compact, domain-relevant Chinese psycholinguistic lexicons
FIRST_PERSON_WORDS = {"我", "自己", "本人", "个人", "我的", "我自己"}
NEGATION_WORDS = {
    "不", "没", "没有", "不是", "不会", "不能", "不想", "不太", "别", "无",
    "毫无", "从来", "难以", "很难", "不够", "不到", "不好", "不行",
}
NEGATIVE_AFFECT_WORDS = {
    "难过", "伤心", "痛苦", "抑郁", "焦虑", "压抑", "疲惫", "累", "绝望", "无助",
    "孤独", "寂寞", "讨厌", "烦", "烦躁", "生气", "愤怒", "害怕", "恐惧", "担心",
    "压力", "失眠", "哭", "崩溃", "迷茫", "自卑", "后悔", "内疚", "失望", "郁闷",
    "难受", "煎熬", "无聊", "空虚", "懊恼", "不开心", "委屈", "糟糕", "紧张", "敏感",
}
POSITIVE_AFFECT_WORDS = {
    "开心", "高兴", "快乐", "幸福", "喜欢", "爱", "放松", "舒服", "满意", "充实",
    "积极", "乐观", "希望", "温暖", "感谢", "感激", "美好", "有趣", "棒", "不错",
    "顺利", "成就", "自豪", "兴奋", "期待", "轻松", "开朗", "友好", "热情", "享受",
}
HESITATION_WORDS = {"嗯", "啊", "呃", "那个", "就是", "然后", "其实", "可能", "大概", "吧", "嘛"}
CLAUSE_SPLIT = re.compile(r"[，。！？；,.!?;\n]+")

PSYCHOLING_PROMPT_NAMES = [
    "char_count",
    "word_count",
    "log_char_count",
    "lexical_diversity",
    "first_person_ratio",
    "negation_ratio",
    "neg_affect_ratio",
    "pos_affect_ratio",
    "affect_balance",
    "hesitation_ratio",
    "punct_ratio",
]


def _extract_psycholinguistic(text: str) -> Tuple[np.ndarray, Dict[str, float]]:
    clean = re.sub(r"\s+", "", text or "")
    char_count = len(clean)
    if char_count == 0:
        vec = np.zeros(len(PSYCHOLING_PROMPT_NAMES), dtype=np.float32)
        return vec, {k: 0.0 for k in PSYCHOLING_PROMPT_NAMES}

    tokens = [t.strip() for t in jieba.lcut(clean) if t.strip()]
    punct_tokens = [t for t in tokens if re.fullmatch(r"[，。！？、；：,.!?;:~—…]+", t)]
    words = [t for t in tokens if not re.fullmatch(r"[，。！？、；：,.!?;:~—…]+", t)]
    n_words = max(len(words), 1)

    ttr = len(set(words)) / n_words
    fp_ratio = sum(1 for w in words if w in FIRST_PERSON_WORDS) / n_words
    neg_ratio = sum(1 for w in words if w in NEGATION_WORDS or w.startswith("不") or w.startswith("没")) / n_words
    neg_aff = sum(1 for w in words if w in NEGATIVE_AFFECT_WORDS) / n_words
    pos_aff = sum(1 for w in words if w in POSITIVE_AFFECT_WORDS) / n_words
    hes_ratio = sum(1 for w in words if w in HESITATION_WORDS) / n_words
    punct_ratio = len(punct_tokens) / max(len(tokens), 1)
    affect_balance = pos_aff - neg_aff

    vec = np.array(
        [
            float(char_count),
            float(len(words)),
            float(np.log1p(char_count)),
            float(ttr),
            float(fp_ratio),
            float(neg_ratio),
            float(neg_aff),
            float(pos_aff),
            float(affect_balance),
            float(hes_ratio),
            float(punct_ratio),
        ],
        dtype=np.float32,
    )
    summary = {
        "char_count": int(char_count),
        "word_count": int(len(words)),
        "lexical_diversity": round(ttr, 3),
        "first_person_ratio": round(fp_ratio, 3),
        "negation_ratio": round(neg_ratio, 3),
        "neg_affect_ratio": round(neg_aff, 3),
        "pos_affect_ratio": round(pos_aff, 3),
        "affect_balance": round(affect_balance, 3),
        "hesitation_ratio": round(hes_ratio, 3),
    }
    return vec, summary


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


class TextFeatureExtractor:
    """Extracts whole-prompt embeddings and whole-prompt/clause sentiment."""

    def __init__(
        self, model_name: str = DEFAULT_TEXT_MODEL, device: Optional[str] = None,
        revision: Optional[str] = None,
    ):
        os.environ.setdefault("HF_ENDPOINT", HF_MIRROR)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.revision = revision or TEXT_MODEL_REVISIONS.get(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=self.revision)
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=self.revision
        ).to(self.device)
        self.encoder.eval()
        self.embed_dim = int(self.encoder.config.hidden_size)
        labels = {label.casefold(): int(idx) for idx, label in self.encoder.config.id2label.items()}
        if set(labels) != {"positive", "negative"}:
            raise ValueError("Text checkpoint must identify its positive and negative class labels.")
        self.positive_idx = labels["positive"]
        self.negative_idx = labels["negative"]

    @torch.inference_mode()
    def _encode(
        self, texts: List[str], embedding_count: int, batch_size: int = 16
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch prompt and clause inference, pooling only whole-prompt rows."""
        all_embs: List[np.ndarray] = []
        all_sentiments: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            n_pool = min(max(embedding_count - i, 0), batch_size)
            encoded = self.tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_special_tokens_mask=True,
                return_tensors="pt",
            ).to(self.device)
            special = encoded.pop("special_tokens_mask")
            outputs = self.encoder(**encoded, output_hidden_states=bool(n_pool))
            probs = outputs.logits.softmax(dim=-1)
            all_sentiments.append((probs[:, self.positive_idx] - probs[:, self.negative_idx]).cpu().numpy())
            if n_pool:
                mask = (encoded["attention_mask"][:n_pool] * (1 - special[:n_pool])).unsqueeze(-1)
                hidden = outputs.hidden_states[-1][:n_pool]
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                all_embs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(all_embs), np.concatenate(all_sentiments)

    def extract_subject(
        self, prompt_texts: Dict[str, Optional[str]]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        """Return separate dense embeddings, explicit indicators and readable summaries."""
        avail_prompts = [p for p in PROMPTS if (prompt_texts.get(p) or "").strip()]
        if not avail_prompts:
            raise ValueError("At least one non-empty text prompt is required.")

        avail_texts = [prompt_texts[p].strip() for p in avail_prompts]
        clauses = [[s.strip() for s in CLAUSE_SPLIT.split(t) if s.strip()] for t in avail_texts]
        clauses = [parts or [t] for parts, t in zip(clauses, avail_texts)]
        avail_embs, sentiments = self._encode(
            avail_texts + [part for parts in clauses for part in parts], len(avail_prompts)
        )
        emb_map = {p: avail_embs[idx] for idx, p in enumerate(avail_prompts)}
        fallback_emb = np.mean(avail_embs, axis=0)

        psy_map: Dict[str, np.ndarray] = {}
        psy_summaries: Dict[str, Dict[str, float]] = {}
        sentiment_map: Dict[str, np.ndarray] = {}
        offset = len(avail_prompts)
        for idx, (p, answer, parts) in enumerate(zip(avail_prompts, avail_texts, clauses)):
            values = sentiments[offset : offset + len(parts)]
            offset += len(parts)
            whole = sentiments[idx]
            stats = np.array([whole, values.mean(), values.min(), values.max(), values.std()])
            sentiment_map[p] = stats
            v, s = _extract_psycholinguistic(answer)
            s.update({
                "sentiment": round(float(whole), 3),
                "positive_sentiment_probability": round(float((1 + whole) / 2), 3),
                "negative_sentiment_probability": round(float((1 - whole) / 2), 3),
                "clause_sentiment_mean": round(float(stats[1]), 3),
                "clause_sentiment_min": round(float(stats[2]), 3),
                "clause_sentiment_max": round(float(stats[3]), 3),
                "clause_sentiment_std": round(float(stats[4]), 3),
            })
            psy_map[p] = v
            psy_summaries[p] = s
        fallback_psy = np.mean(np.stack(list(psy_map.values()), axis=0), axis=0)

        ordered_embs = [emb_map.get(p, fallback_emb) for p in PROMPTS]
        ordered_psy = [psy_map.get(p, fallback_psy) for p in PROMPTS]

        # Dense affective representation: [pos, neu, neg, mean, pos - neg]
        mean_emb = np.mean(np.stack(ordered_embs, axis=0), axis=0)
        delta_emb = ordered_embs[0] - ordered_embs[2]
        emb_vec = np.concatenate(
            [ordered_embs[0], ordered_embs[1], ordered_embs[2], mean_emb, delta_emb], axis=0
        ).astype(np.float32)

        # Cross-prompt semantic differentiation & response-length contrast
        sim_pos_neg = _cosine_sim(ordered_embs[0], ordered_embs[2])
        sim_pos_neu = _cosine_sim(ordered_embs[0], ordered_embs[1])
        sim_neu_neg = _cosine_sim(ordered_embs[1], ordered_embs[2])
        pos_len = ordered_psy[0][0]
        neg_len = ordered_psy[2][0]
        len_ratio_pos_neg = float(np.log1p(pos_len) - np.log1p(neg_len))
        len_ratio_pos_neu = float(np.log1p(pos_len) - np.log1p(ordered_psy[1][0]))
        word_ratio_pos_neg = float(np.log1p(ordered_psy[0][1]) - np.log1p(ordered_psy[2][1]))

        psy_stack = np.stack(ordered_psy, axis=0)
        psy_mean = fallback_psy
        psy_std = np.std(list(psy_map.values()), axis=0)
        psy_delta = ordered_psy[0] - ordered_psy[2]
        sentiment_available = np.stack(list(sentiment_map.values()))
        sentiment_mean = sentiment_available.mean(axis=0)
        sent_pos, sent_neu, sent_neg = [sentiment_map.get(p, sentiment_mean) for p in PROMPTS]
        cross_stats = np.array(
            [sim_pos_neg, sim_pos_neu, sim_neu_neg, len_ratio_pos_neg,
             len_ratio_pos_neu, word_ratio_pos_neg,
             sent_pos[0] - sent_neg[0], sent_pos[0] - sent_neu[0],
             sent_pos[1] - sent_neg[1], sent_pos[1] - sent_neu[1],
             sentiment_mean[0], sentiment_available[:, 0].min(), sentiment_mean[1],
             sentiment_available[:, 2].min()], dtype=np.float32
        )
        psy_vec = np.concatenate(
            [*ordered_psy, psy_mean, psy_std, psy_delta, cross_stats, sent_pos, sent_neu, sent_neg],
            axis=0,
        ).astype(np.float32)

        summary = {
            "per_prompt": psy_summaries,
            "avg_char_count": round(float(np.mean([s["char_count"] for s in psy_summaries.values()])), 1),
            "avg_first_person_ratio": round(
                float(np.mean([s["first_person_ratio"] for s in psy_summaries.values()])), 3
            ),
            "avg_negation_ratio": round(
                float(np.mean([s["negation_ratio"] for s in psy_summaries.values()])), 3
            ),
            "avg_affect_balance": round(
                float(np.mean([s["affect_balance"] for s in psy_summaries.values()])), 3
            ),
            "pos_neg_semantic_similarity": round(sim_pos_neg, 3),
            "len_ratio_pos_neg": round(len_ratio_pos_neg, 3),
            "mean_sentiment": round(float(sentiment_mean[0]), 3),
            "min_sentiment": round(float(sentiment_available[:, 2].min()), 3),
        }
        return emb_vec, psy_vec, summary
