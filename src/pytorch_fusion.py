"""PyTorch gated multitask fusion with fold-local SDS-supervised compression."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, SDS_THRESHOLD


def blend_sds_risk(classifier_score, predicted_sds, weight: float):
    """Combine the classifier score and an SDS-derived score on a common range."""
    return (1 - weight) * classifier_score + weight * expit((predicted_sds - SDS_THRESHOLD) / 10.0)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Fold-local Winsorization that clips extreme outliers to [low_q, high_q]."""

    def __init__(self, low_q: float = 0.02, high_q: float = 0.98):
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X, y=None):
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.lower_ = np.quantile(arr, self.low_q, axis=0)
        self.upper_ = np.quantile(arr, self.high_q, axis=0)
        return self

    def transform(self, X):
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(arr, self.lower_, self.upper_)


class SDSProjection(PLSRegression):
    """Return only projected features when used inside a scikit-learn pipeline."""

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def build_reducer(method: str, k: int, *, seed: int = RANDOM_SEED) -> Pipeline:
    projection = {
        "kbest": SelectKBest(f_regression, k=k),
        "pls": SDSProjection(n_components=k, scale=False),
        "pca": PCA(n_components=k, svd_solver="randomized", random_state=seed),
        "scale": "passthrough",
    }[method]
    return Pipeline([
        ("winsorize", QuantileClipper(low_q=0.02, high_q=0.98)),
        ("scale_inputs", StandardScaler()),
        ("project", projection),
        ("scale_components", StandardScaler() if method in ("pls", "pca") else "passthrough"),
    ])


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GatedMultimodalNet(nn.Module):
    """Cross-modal gated attention network jointly predicting risk & SDS score."""

    def __init__(
        self,
        audio_in: int,
        text_in: int,
        hidden_dim: int = 32,
        dropout: float = 0.45,
    ):
        super().__init__()
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.text_encoder = nn.Sequential(
            nn.Linear(text_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Learnable modality gate producing attention weights [alpha_audio, alpha_text]
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, x_audio: torch.Tensor, x_text: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ha = self.audio_encoder(x_audio)
        ht = self.text_encoder(x_text)
        concat = torch.cat([ha, ht], dim=-1)
        attn = torch.softmax(self.gate(concat), dim=-1)  # (B, 2)
        weighted = attn[:, 0:1] * ha + attn[:, 1:2] * ht
        fused = self.fusion_proj(torch.cat([weighted, ha * ht], dim=-1))
        cls_logit = self.cls_head(fused).squeeze(-1)
        sds_pred = self.reg_head(fused).squeeze(-1)
        return cls_logit, sds_pred, attn


@dataclass
class TorchFusionConfig:
    reduction: str = "kbest"
    audio_dim: int = 12
    text_emb_dim: int = 8
    text_psy_dim: int = 10
    hidden_dim: int = 16
    dropout: float = 0.45
    lr: float = 2e-3
    weight_decay: float = 0.08
    epochs: int = 50
    reg_loss_weight: float = 1.0
    seed: int = RANDOM_SEED


class TorchGatedFusionModel:
    """Self-contained multimodal PyTorch wrapper with leakage-free fold preprocessing."""

    def __init__(self, config: Optional[TorchFusionConfig] = None, device: Optional[str] = None):
        self.config = config or TorchFusionConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.reducers: tuple[Pipeline, ...] = ()

        self.sds_mean: float = 45.0
        self.sds_std: float = 10.0
        self.net: Optional[GatedMultimodalNet] = None
        self.audio_in_dim: int = 0
        self.text_in_dim: int = 0

    def _transform_modalities(
        self, x_audio: np.ndarray, x_te: np.ndarray, x_tp: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        audio, emb, psy = [
            reducer.transform(x) for reducer, x in zip(self.reducers, (x_audio, x_te, x_tp))
        ]
        return audio.astype(np.float32), np.concatenate([emb, psy], axis=1).astype(np.float32)

    def fit(
        self,
        x_audio: np.ndarray,
        x_te: np.ndarray,
        x_tp: np.ndarray,
        y_cls: np.ndarray,
        y_sds: np.ndarray,
    ) -> "TorchGatedFusionModel":
        _set_seed(self.config.seed)
        self.reducers = tuple(
            build_reducer(self.config.reduction, min(k, x.shape[1], len(x) - 1), seed=self.config.seed)
            .fit(x, y_sds)
            for x, k in zip(
                (x_audio, x_te, x_tp),
                (self.config.audio_dim, self.config.text_emb_dim, self.config.text_psy_dim),
            )
        )
        a_feat, t_feat = self._transform_modalities(x_audio, x_te, x_tp)
        self.audio_in_dim = a_feat.shape[1]
        self.text_in_dim = t_feat.shape[1]

        self.sds_mean = float(np.mean(y_sds))
        self.sds_std = float(np.std(y_sds) + 1e-6)
        y_sds_norm = ((y_sds - self.sds_mean) / self.sds_std).astype(np.float32)

        self.net = GatedMultimodalNet(
            audio_in=self.audio_in_dim,
            text_in=self.text_in_dim,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout,
        ).to(self.device)

        # Class-imbalance weighting
        n_pos = max(float(np.sum(y_cls == 1)), 1.0)
        n_neg = max(float(np.sum(y_cls == 0)), 1.0)
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=self.device)

        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        huber = nn.SmoothL1Loss()
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.epochs)

        xa = torch.tensor(a_feat, dtype=torch.float32, device=self.device)
        xt = torch.tensor(t_feat, dtype=torch.float32, device=self.device)
        yc = torch.tensor(y_cls.astype(np.float32), dtype=torch.float32, device=self.device)
        yr = torch.tensor(y_sds_norm, dtype=torch.float32, device=self.device)

        self.net.train()
        for _ in range(self.config.epochs):
            # Mild Gaussian feature noise regularization for small-N robustness
            noise_a = 0.05 * torch.randn_like(xa)
            noise_t = 0.05 * torch.randn_like(xt)

            optimizer.zero_grad()
            logits, reg_out, _ = self.net(xa + noise_a, xt + noise_t)
            loss = bce(logits, yc) + self.config.reg_loss_weight * huber(reg_out, yr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

        self.net.eval()
        return self

    @torch.no_grad()
    def predict_all(
        self, x_audio: np.ndarray, x_te: np.ndarray, x_tp: np.ndarray
    ) -> Dict[str, np.ndarray]:
        a_feat, t_feat = self._transform_modalities(x_audio, x_te, x_tp)
        xa = torch.tensor(a_feat, dtype=torch.float32, device=self.device)
        xt = torch.tensor(t_feat, dtype=torch.float32, device=self.device)
        self.net.eval()
        logits, reg_out, attn = self.net(xa, xt)
        probs = torch.sigmoid(logits).cpu().numpy()
        sds_preds = reg_out.cpu().numpy() * self.sds_std + self.sds_mean
        attn_np = attn.cpu().numpy()
        return {
            "probs": probs,
            "sds": sds_preds,
            "modality_weights": attn_np,  # columns: [audio_weight, text_weight]
        }

    def state_bundle(self) -> Dict[str, object]:
        """Serialize to CPU-safe dictionary for portable saving."""
        return {
            "config": self.config,
            "reducers": self.reducers,
            "sds_mean": self.sds_mean,
            "sds_std": self.sds_std,
            "audio_in_dim": self.audio_in_dim,
            "text_in_dim": self.text_in_dim,
            "net_state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
        }

    @classmethod
    def from_state_bundle(
        cls, bundle: Dict[str, object], device: Optional[str] = None
    ) -> "TorchGatedFusionModel":
        obj = cls(config=bundle["config"], device=device)
        if "reducers" in bundle:
            obj.reducers = bundle["reducers"]
        else:
            obj.reducers = tuple(
                Pipeline([("scale", bundle[f"{name}_scaler"]), ("pca", bundle[f"{name}_pca"])])
                for name in ("audio", "te", "tp")
            )
        obj.sds_mean = bundle["sds_mean"]
        obj.sds_std = bundle["sds_std"]
        obj.audio_in_dim = bundle["audio_in_dim"]
        obj.text_in_dim = bundle["text_in_dim"]
        obj.net = GatedMultimodalNet(
            audio_in=obj.audio_in_dim,
            text_in=obj.text_in_dim,
            hidden_dim=obj.config.hidden_dim,
            dropout=obj.config.dropout,
        ).to(obj.device)
        obj.net.load_state_dict(bundle["net_state_dict"])
        obj.net.eval()
        return obj
