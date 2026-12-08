"""Nested subject-level training, ablation, and artifact export for EATD-Corpus.

Runs Repeated Stratified 5-Fold CV on the 83 training subjects (`inputs/train`),
selects configurations and thresholds in inner CV, and
evaluates on the held-out 79 validation subjects (`inputs/val`).
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import asdict, replace
from typing import Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import DEFAULT_TEXT_MODEL, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, SDS_THRESHOLD
from src.feature_pipeline import extract_or_load_split_features
from src.pytorch_fusion import TorchFusionConfig, TorchGatedFusionModel, blend_sds_risk, build_reducer

warnings.filterwarnings("ignore")

# Configure matplotlib Chinese font fallback cleanly on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

UNIMODAL = ("audio_only", "text_only")
MULTIMODAL = ("early_fusion", "late_fusion", "pytorch_gated_fusion")
MODEL_NAMES = UNIMODAL + MULTIMODAL
TORCH_KEY = "pytorch_gated_fusion"
ENSEMBLE_SEEDS = (RANDOM_SEED, RANDOM_SEED + 100, RANDOM_SEED + 200)
MIN_SENSITIVITY = 0.70
SDS_RISK_WEIGHTS = (0.0, 0.5, 1.0)
TORCH_CONFIGS = {
    "sds_kbest": TorchFusionConfig(),
    "sds_pls": TorchFusionConfig(reduction="pls", audio_dim=3, text_emb_dim=2, text_psy_dim=3),
}


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Maximize Youden's J subject to the inner-OOF screening sensitivity floor."""
    fpr, tpr, thresholds = roc_curve(y_true, probs, drop_intermediate=False)
    eligible = np.flatnonzero(tpr >= MIN_SENSITIVITY)
    best = max(eligible, key=lambda i: (tpr[i] - fpr[i], tpr[i], thresholds[i]))
    return float(thresholds[best])


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float | None,
    sds_true: np.ndarray,
    sds_pred: np.ndarray,
    *,
    decisions: np.ndarray | None = None,
) -> Dict[str, object]:
    preds = (probs >= threshold).astype(int) if decisions is None else decisions
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    mae = float(mean_absolute_error(sds_true, sds_pred))
    rmse = float(np.sqrt(mean_squared_error(sds_true, sds_pred)))
    r_val = float(pearsonr(sds_true, sds_pred)[0]) if np.std(sds_pred) > 1e-6 else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "depressed_f1": round(float(f1_score(y_true, preds, pos_label=1, zero_division=0)), 4),
        "depressed_recall": round(float(recall_score(y_true, preds, pos_label=1, zero_division=0)), 4),
        "depressed_precision": round(float(precision_score(y_true, preds, pos_label=1, zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "threshold": None if threshold is None else round(float(threshold), 3),
        "confusion_matrix": cm.tolist(),
        "sds_mae": round(mae, 2),
        "sds_rmse": round(rmse, 2),
        "sds_pearson_r": round(r_val, 4),
    }


CLASSICAL_CONFIGS = {
    # Projection method, dimensions (audio / text embedding / explicit text), C, alpha.
    "pca10": ("pca", (10, 10, 6), 0.10, 30.0),
    "sds_kbest": ("kbest", (12, 8, 10), 0.05, 50.0),
    "sds_pls": ("pls", (3, 2, 3), 0.10, 30.0),
    "behavior_affect": ("scale", (0, 0, 0), 0.025, 100.0),
}


def fit_classical(
    key: str,
    choice: str,
    x: np.ndarray,
    y_cls: np.ndarray,
    y_sds: np.ndarray,
    audio_dim: int,
    emb_dim: int,
    audio_behavior: list[int],
) -> tuple[Pipeline, Pipeline]:
    method, component_counts, c_val, alpha = CLASSICAL_CONFIGS[choice]
    blocks = {
        "audio_only": [(0, slice(0, audio_dim))],
        "text_only": [(1, slice(0, emb_dim)), (2, slice(emb_dim, None))],
        "early_fusion": [
            (0, slice(0, audio_dim)), (1, slice(audio_dim, audio_dim + emb_dim)),
            (2, slice(audio_dim + emb_dim, None)),
        ],
    }
    transformers = []
    for block, columns in blocks[key]:
        if choice == "behavior_affect":
            if block == 1:
                continue
            if block == 0:
                columns = audio_behavior
        k = component_counts[block]
        transformers.append((f"block_{block}", build_reducer(method, k), columns))
    prep = ColumnTransformer(transformers)
    reduced = prep.fit_transform(x, y_sds)
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000).fit(reduced, y_cls)
    reg = Ridge(alpha=alpha).fit(reduced, y_sds)
    return Pipeline([("prep", prep), ("clf", clf)]), Pipeline([("prep", prep), ("reg", reg)])


def classical_inputs(features: tuple) -> dict:
    audio, emb, psy = features
    return {
        "audio_only": audio,
        "text_only": np.concatenate([emb, psy], axis=1),
        "early_fusion": np.concatenate(features, axis=1),
    }


def fit_torch_ensemble(features: tuple, y_cls: np.ndarray, y_sds: np.ndarray, choice: str) -> list:
    return [
        TorchGatedFusionModel(config=replace(TORCH_CONFIGS[choice], seed=seed)).fit(
            *features, y_cls, y_sds
        )
        for seed in ENSEMBLE_SEEDS
    ]


def predict_torch_ensemble(models: list, features: tuple) -> dict:
    outcomes = [model.predict_all(*features) for model in models]
    return {key: np.mean([out[key] for out in outcomes], axis=0) for key in outcomes[0]}


def blend_predictions(predictions: dict, weights: dict) -> dict:
    return {
        key: weight * predictions["audio_only"][key] + (1 - weight) * predictions["text_only"][key]
        for key, weight in weights.items()
    }


def fit_selected_models(
    features: tuple, y_cls: np.ndarray, y_sds: np.ndarray, audio_behavior: list[int]
) -> tuple:
    """Choose supervised representations, risk blends and thresholds inside this partition."""
    inputs = classical_inputs(features)
    candidates = {key: CLASSICAL_CONFIGS for key in inputs}
    candidates[TORCH_KEY] = TORCH_CONFIGS
    inner = {
        key: {choice: {"probs": np.empty(len(y_cls)), "sds": np.empty(len(y_cls))}
              for choice in options}
        for key, options in candidates.items()
    }
    dims = (features[0].shape[1], features[1].shape[1])

    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
    for fit_idx, score_idx in splitter.split(features[0], y_cls):
        for key, x in inputs.items():
            for choice in CLASSICAL_CONFIGS:
                clf, reg = fit_classical(
                    key, choice, x[fit_idx], y_cls[fit_idx], y_sds[fit_idx], *dims, audio_behavior
                )
                inner[key][choice]["probs"][score_idx] = clf.predict_proba(x[score_idx])[:, 1]
                inner[key][choice]["sds"][score_idx] = reg.predict(x[score_idx])

        fit_features = tuple(x[fit_idx] for x in features)
        score_features = tuple(x[score_idx] for x in features)
        for choice in TORCH_CONFIGS:
            models = fit_torch_ensemble(fit_features, y_cls[fit_idx], y_sds[fit_idx], choice)
            out = predict_torch_ensemble(models, score_features)
            for target in ("probs", "sds"):
                inner[TORCH_KEY][choice][target][score_idx] = out[target]

    def classification_score(probs: np.ndarray) -> float:
        return 0.6 * roc_auc_score(y_cls, probs) + 0.4 * average_precision_score(y_cls, probs)

    selected_oof, choices, inner_metrics, estimators = {}, {}, {}, {}
    for key, options in inner.items():
        inner_metrics[key] = {
            choice: {
                "roc_auc": float(roc_auc_score(y_cls, out["probs"])),
                "average_precision": float(average_precision_score(y_cls, out["probs"])),
                "sds_mae": float(mean_absolute_error(y_sds, out["sds"])),
            }
            for choice, out in options.items()
        }
        reg_choice = min(options, key=lambda choice: inner_metrics[key][choice]["sds_mae"])

        def risk_for(choice: str, weight: float) -> np.ndarray:
            sds_choice = choice if key == TORCH_KEY else reg_choice
            return blend_sds_risk(options[choice]["probs"], options[sds_choice]["sds"], weight)

        cls_choice, sds_weight = max(
            ((choice, weight) for choice in options for weight in SDS_RISK_WEIGHTS),
            key=lambda candidate: classification_score(risk_for(*candidate)),
        )
        risk_oof = risk_for(cls_choice, sds_weight)
        if key == TORCH_KEY:
            reg_choice = cls_choice
            estimators[key] = fit_torch_ensemble(features, y_cls, y_sds, cls_choice)
        else:
            clf, reg = fit_classical(key, cls_choice, inputs[key], y_cls, y_sds, *dims, audio_behavior)
            if reg_choice != cls_choice:
                _, reg = fit_classical(key, reg_choice, inputs[key], y_cls, y_sds, *dims, audio_behavior)
            estimators[key] = (clf, reg)
        choices[key] = {
            "classification": cls_choice, "regression": reg_choice, "sds_risk_weight": sds_weight,
            "selected_risk_auc": float(roc_auc_score(y_cls, risk_oof)),
        }
        selected_oof[key] = {"probs": risk_oof, "sds": options[reg_choice]["sds"]}

    weight_grid = (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9)
    weights = {
        "probs": max(weight_grid, key=lambda w: classification_score(
            blend_predictions(selected_oof, {"probs": w})["probs"]
        )),
        "sds": min(weight_grid, key=lambda w: mean_absolute_error(
            y_sds, blend_predictions(selected_oof, {"sds": w})["sds"]
        )),
    }
    selected_oof["late_fusion"] = blend_predictions(selected_oof, weights)
    thresholds = {key: find_optimal_threshold(y_cls, pred["probs"]) for key, pred in selected_oof.items()}
    return estimators, {
        "choices": choices,
        "inner_oof_metrics": inner_metrics,
        "late_fusion_audio_weights": weights,
        "thresholds": thresholds,
        "screening_inner_oof": {
            key: {
                "sensitivity": float(np.mean(out["probs"][y_cls == 1] >= thresholds[key])),
                "specificity": float(np.mean(out["probs"][y_cls == 0] < thresholds[key])),
            }
            for key, out in selected_oof.items()
        },
    }


def predict_models(estimators: dict, settings: dict, features: tuple) -> dict:
    out = {}
    for key, x in classical_inputs(features).items():
        clf, reg = estimators[key]
        out[key] = {"probs": clf.predict_proba(x)[:, 1], "sds": reg.predict(x)}
    out[TORCH_KEY] = predict_torch_ensemble(estimators[TORCH_KEY], features)
    for key, pred in out.items():
        pred["probs"] = blend_sds_risk(pred["probs"], pred["sds"], settings["choices"][key]["sds_risk_weight"])
    out["late_fusion"] = blend_predictions(out, settings["late_fusion_audio_weights"])
    return out


def evaluate_repeated_cv(
    x_audio: np.ndarray,
    x_te: np.ndarray,
    x_tp: np.ndarray,
    y_cls: np.ndarray,
    y_sds: np.ndarray,
    audio_behavior: list[int],
    n_splits: int = 5,
    n_repeats: int = 3,
) -> dict:
    """Score held-out subjects with models and decision rules fitted inside each outer fold."""
    features = (x_audio, x_te, x_tp)
    oof = {
        key: {target: np.zeros(len(y_cls)) for target in ("probs", "sds", "votes")}
        for key in MODEL_NAMES
    }
    counts = np.zeros(len(y_cls), dtype=int)
    outer_folds = []
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_SEED
    )
    for fold_idx, (tr_idx, score_idx) in enumerate(splitter.split(x_audio, y_cls), start=1):
        models, settings = fit_selected_models(
            tuple(x[tr_idx] for x in features), y_cls[tr_idx], y_sds[tr_idx], audio_behavior
        )
        out = predict_models(models, settings, tuple(x[score_idx] for x in features))
        for key in MODEL_NAMES:
            oof[key]["probs"][score_idx] += out[key]["probs"]
            oof[key]["sds"][score_idx] += out[key]["sds"]
            oof[key]["votes"][score_idx] += out[key]["probs"] >= settings["thresholds"][key]
        counts[score_idx] += 1
        outer_folds.append({"fold": fold_idx, "validation_indices": score_idx.tolist(), **settings})
        print(f"  Completed outer fold {fold_idx}/{n_splits * n_repeats}", flush=True)

    if not np.all(counts == n_repeats):
        raise RuntimeError("Unexpected number of outer OOF predictions per subject")
    metrics = {
        key: compute_metrics(
            y_cls, out["probs"] / counts, None, y_sds, out["sds"] / counts,
            decisions=(out["votes"] > counts / 2).astype(int),
        )
        for key, out in oof.items()
    }
    return {"metrics": metrics, "outer_folds": outer_folds}


def plot_reports(
    summary_table: Dict[str, Dict[str, object]],
    val_y: np.ndarray,
    val_sds: np.ndarray,
    val_preds_map: Dict[str, Dict[str, np.ndarray]],
    best_model_key: str,
    pt_attn_weights: np.ndarray,
) -> None:
    """Save crisp, portfolio-grade evaluation charts to artifacts/reports/."""
    label_map = {
        "audio_only": "Audio Only\n(eGeMAPS)",
        "text_only": "Text Only\n(Sentiment+Psych)",
        "early_fusion": "Early Fusion\n(ML)",
        "late_fusion": "Late Fusion\n(Weighted)",
        "pytorch_gated_fusion": "PyTorch Gated\nAttention",
    }
    keys = list(label_map.keys())
    labels = [label_map[k] for k in keys]

    # 1. Ablation Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(keys))
    w = 0.35

    cv_aucs = [summary_table[k]["cv"]["roc_auc"] for k in keys]
    val_aucs = [summary_table[k]["val"]["roc_auc"] for k in keys]
    axes[0].bar(x - w / 2, cv_aucs, w, label="Nested train CV (n=83)", color="#4C78A8")
    axes[0].bar(x + w / 2, val_aucs, w, label="Held-out Val (n=79)", color="#F58518")
    axes[0].set_title("ROC-AUC: Modality & Architecture Ablation", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 1.0)
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    axes[0].legend()
    for i, (c, v) in enumerate(zip(cv_aucs, val_aucs)):
        axes[0].text(i - w / 2, c + 0.012, f"{c:.2f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)

    cv_f1s = [summary_table[k]["cv"]["macro_f1"] for k in keys]
    val_f1s = [summary_table[k]["val"]["macro_f1"] for k in keys]
    axes[1].bar(x - w / 2, cv_f1s, w, label="Nested train CV (n=83)", color="#54A24B")
    axes[1].bar(x + w / 2, val_f1s, w, label="Held-out Val (n=79)", color="#E45756")
    axes[1].set_title("Macro-F1: Modality & Architecture Ablation", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, 1.0)
    axes[1].legend()
    for i, (c, v) in enumerate(zip(cv_f1s, val_f1s)):
        axes[1].text(i - w / 2, c + 0.012, f"{c:.2f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ablation_comparison.png", dpi=160)
    plt.close()

    # 2. Diagnostics 2x2 Panel on Held-out Val
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (a) ROC Curves
    for k in keys:
        fpr, tpr, _ = roc_curve(val_y, val_preds_map[k]["probs"])
        auc = summary_table[k]["val"]["roc_auc"]
        lw = 2.6 if k == best_model_key else 1.5
        axes[0, 0].plot(fpr, tpr, lw=lw, label=f"{k} (AUC={auc:.3f})")
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0, 0].set_title("Held-out Validation ROC Curves (n=79)", fontweight="bold")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].legend(fontsize=8)

    # (b) Best Model Confusion Matrix
    cm = np.array(summary_table[best_model_key]["val"]["confusion_matrix"])
    im = axes[0, 1].imshow(cm, cmap="Blues")
    axes[0, 1].set_title(f"Confusion Matrix ({best_model_key})", fontweight="bold")
    axes[0, 1].set_xticks([0, 1])
    axes[0, 1].set_yticks([0, 1])
    axes[0, 1].set_xticklabels(["Normal (<53)", "Depressed (>=53)"])
    axes[0, 1].set_yticklabels(["Normal (<53)", "Depressed (>=53)"])
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("True")
    for r in range(2):
        for c in range(2):
            axes[0, 1].text(
                c,
                r,
                str(cm[r, c]),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[r, c] > cm.max() / 2 else "black",
            )

    # (c) Predicted vs True SDS Score Scatter
    best_sds = np.clip(val_preds_map[best_model_key]["sds"], 25.0, 95.0)
    colors = ["#E45756" if y == 1 else "#4C78A8" for y in val_y]
    axes[1, 0].scatter(val_sds, best_sds, c=colors, alpha=0.8, edgecolors="white", s=55)
    axes[1, 0].axvline(SDS_THRESHOLD, color="gray", linestyle="--", lw=1)
    axes[1, 0].axhline(SDS_THRESHOLD, color="gray", linestyle="--", lw=1)
    lo = min(val_sds.min(), best_sds.min()) - 3
    hi = max(val_sds.max(), best_sds.max()) + 3
    axes[1, 0].plot([lo, hi], [lo, hi], "k:", lw=1)
    mae = summary_table[best_model_key]["val"]["sds_mae"]
    r_val = summary_table[best_model_key]["val"]["sds_pearson_r"]
    axes[1, 0].set_title(f"SDS Regression ({best_model_key}: MAE={mae:.2f}, r={r_val:.2f})", fontweight="bold")
    axes[1, 0].set_xlabel("True Standard SDS Score")
    axes[1, 0].set_ylabel("Predicted SDS Score")

    # (d) PyTorch Gated Attention Modality Weights
    normal_mask = val_y == 0
    dep_mask = val_y == 1
    axes[1, 1].boxplot(
        [
            pt_attn_weights[normal_mask, 0],
            pt_attn_weights[dep_mask, 0],
            pt_attn_weights[normal_mask, 1],
            pt_attn_weights[dep_mask, 1],
        ],
        labels=["Audio\n(Normal)", "Audio\n(Depressed)", "Text\n(Normal)", "Text\n(Depressed)"],
    )
    axes[1, 1].set_title("PyTorch Gated Attention Weights (Val)", fontweight="bold")
    axes[1, 1].set_ylabel("Attention Weight")
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "val_diagnostics.png", dpi=160)
    plt.close()


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 80)
    print("Multimodal Depression Tendency Assessment - Training & Ablation Pipeline")
    print("=" * 80)

    data = extract_or_load_split_features("train", text_model_name=DEFAULT_TEXT_MODEL)
    arr, meta = data["arrays"], data["meta"]
    train_features = (arr["audio"], arr["text_emb"], arr["text_psy"])
    tr_a, tr_te, tr_tp = train_features
    tr_y, tr_sds = arr["y"], arr["sds"]
    audio_dim, emb_dim = tr_a.shape[1], tr_te.shape[1]
    # Fixed descriptive groups for the low-dimensional behavior-only candidate.
    audio_behavior = [
        i for i, name in enumerate(meta["audio_feature_names"])
        if name.startswith(("audio_log_", "audio_pause_ratio_delta_"))
        or name.endswith(("duration_sec", "speech_ratio", "pause_ratio", "onset_rate"))
    ]

    print(
        f"\n[Shapes] Audio={tr_a.shape}, TextEmb={tr_te.shape}, TextPsy={tr_tp.shape} | "
        f"Train positive={int(tr_y.sum())}/{len(tr_y)}"
    )
    if torch.cuda.is_available():
        print(f"[PyTorch] CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}")
    else:
        print("[PyTorch] CPU")

    print("\n[1/4] Running nested CV (5x3 outer folds, 4 inner folds)...")
    cv = evaluate_repeated_cv(*train_features, tr_y, tr_sds, audio_behavior)
    cv_metrics = cv["metrics"]
    best_mm_key = max(
        MULTIMODAL,
        key=lambda key: 0.6 * cv_metrics[key]["roc_auc"] + 0.4 * cv_metrics[key]["balanced_acc"],
    )
    print(f"[Selection] Multimodal model chosen by nested train CV: {best_mm_key}")

    print("\n[2/4] Selecting production settings by train CV and refitting on full train...")
    estimators, production = fit_selected_models(train_features, tr_y, tr_sds, audio_behavior)
    thresholds = production["thresholds"]
    best_alpha_cls = production["late_fusion_audio_weights"]["probs"]
    best_alpha_reg = production["late_fusion_audio_weights"]["sds"]
    audio_clf, audio_reg = estimators["audio_only"]
    text_clf, text_reg = estimators["text_only"]
    early_clf, early_reg = estimators["early_fusion"]
    pt_models = estimators[TORCH_KEY]

    print("\n[3/4] Evaluating frozen models on the held-out validation set...")
    val = extract_or_load_split_features("val", text_model_name=DEFAULT_TEXT_MODEL)
    if set(meta["subject_ids"]) & set(val["meta"]["subject_ids"]):
        raise RuntimeError("Subject IDs overlap between training and validation.")
    va = val["arrays"]
    va_y, va_sds = va["y"], va["sds"]
    val_preds = predict_models(estimators, production, (va["audio"], va["text_emb"], va["text_psy"]))
    va_pt_attn = val_preds[TORCH_KEY]["modality_weights"]
    summary: Dict[str, Dict[str, object]] = {}
    print("\n" + "-" * 96)
    print(
        f"{'Model':<22} | {'CV AUC':>7} {'CV F1':>7} | {'Val AUC':>7} {'Val PR':>7} {'MacroF1':>7} {'DepRec':>7} {'SDS MAE':>7}"
    )
    print("-" * 96)
    for k in MODEL_NAMES:
        val_m = compute_metrics(
            va_y, val_preds[k]["probs"], thresholds[k], va_sds, np.clip(val_preds[k]["sds"], 25.0, 95.0)
        )
        summary[k] = {"cv": cv_metrics[k], "val": val_m}
        print(
            f"{k:<22} | {cv_metrics[k]['roc_auc']:7.4f} {cv_metrics[k]['macro_f1']:7.4f} | "
            f"{val_m['roc_auc']:7.4f} {val_m['pr_auc']:7.4f} {val_m['macro_f1']:7.4f} "
            f"{val_m['depressed_recall']:7.4f} {val_m['sds_mae']:7.2f}"
        )
    print("-" * 96)

    # 4. Save reports, plots, and production inference bundle
    print("\n[4/4] Saving evaluation report, plots, and production model bundle...")
    plot_reports(summary, va_y, va_sds, val_preds, best_mm_key, va_pt_attn)

    report = {
        "evaluation_protocol": {
            "outer_cv": "Repeated stratified 5-fold CV, 3 repeats, subject-level",
            "inner_cv": "Stratified 4-fold CV within each fit partition",
            "classification_selection": "0.6 ROC-AUC + 0.4 average precision",
            "regression_selection": "Minimum MAE for classical and late fusion; shared configuration for the gated model",
            "threshold_selection": "Maximum Youden J at inner OOF sensitivity >= 0.70, ties favor sensitivity",
            "cv_aggregation": "Per-subject mean of three held-out scores/SDS predictions and majority vote of fold-local decisions",
            "multimodal_selection": "0.6 outer CV ROC-AUC + 0.4 outer CV balanced accuracy",
            "pr_auc_definition": "Average precision",
            "sds_risk_weights": SDS_RISK_WEIGHTS,
            "sds_risk_transform": "sigmoid((predicted SDS - 53) / 10)",
            "classical_configurations": CLASSICAL_CONFIGS,
            "torch_seeds": ENSEMBLE_SEEDS,
            "torch_configurations": {key: asdict(config) for key, config in TORCH_CONFIGS.items()},
        },
        "torch_device": pt_models[0].device,
        "production_settings": production,
        "outer_folds": cv["outer_folds"],
        "dataset": {
            "name": "EATD-Corpus",
            "train_subjects": int(len(tr_y)),
            "train_depressed": int(tr_y.sum()),
            "val_subjects": int(len(va_y)),
            "val_depressed": int(va_y.sum()),
            "sds_threshold": SDS_THRESHOLD,
        },
        "features": {
            "text_model": meta["text_model_name"],
            "text_model_revision": meta["text_model_revision"],
            "speech_emotion_encoder": None,
            "use_opensmile": meta["use_opensmile"],
            "audio_dim": int(audio_dim),
            "text_emb_dim": int(emb_dim),
            "text_psy_dim": int(tr_tp.shape[1]),
        },
        "late_fusion_weights": {
            "audio_weight_cls": round(best_alpha_cls, 3),
            "text_weight_cls": round(1.0 - best_alpha_cls, 3),
            "audio_weight_reg": round(best_alpha_reg, 3),
            "text_weight_reg": round(1.0 - best_alpha_reg, 3),
        },
        "best_multimodal_model": best_mm_key,
        "results": summary,
    }
    report_path = REPORTS_DIR / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle = {
        "text_model_name": meta["text_model_name"],
        "text_model_revision": meta["text_model_revision"],
        "sds_risk_weights": {key: item["sds_risk_weight"] for key, item in production["choices"].items()},
        "use_opensmile": meta["use_opensmile"],
        "audio_dim": int(audio_dim),
        "text_emb_dim": int(emb_dim),
        "text_psy_dim": int(tr_tp.shape[1]),
        "best_multimodal_model": best_mm_key,
        "thresholds": thresholds,
        "late_fusion_weights": {
            "audio_weight_cls": best_alpha_cls,
            "audio_weight_reg": best_alpha_reg,
        },
        "audio_clf": audio_clf,
        "audio_reg": audio_reg,
        "text_clf": text_clf,
        "text_reg": text_reg,
        "early_clf": early_clf,
        "early_reg": early_reg,
        "pytorch_gated_bundles": [m.state_bundle() for m in pt_models],
        "report_summary": summary,
    }
    bundle_path = MODELS_DIR / "depression_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"  Saved bundle: {bundle_path}")
    print(f"  Saved report: {report_path}")
    print(f"  Saved plots : {REPORTS_DIR / 'ablation_comparison.png'}, {REPORTS_DIR / 'val_diagnostics.png'}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
