"""The three normal models compared in RQ1. Each one learns only from NORMAL patches.
三種「正常模型」：PCA（正常子空間）、k-means（正常原型）、k-NN（正常記憶庫）。"""
from __future__ import annotations

import numpy as np

from ..utils import subsample_rows
from .base import PatchModel
from .kmeans_model import KMeansModel
from .knn_model import KNNModel
from .pca_model import PCAModel

MODEL_NAMES = ("pca", "kmeans", "knn")


def build_model(name: str, params: dict, seed: int = 0, max_fit: int = 50000) -> PatchModel:
    if name == "pca":
        return PCAModel(**params)
    if name == "kmeans":
        return KMeansModel(**params, seed=seed)
    if name == "knn":
        return KNNModel(**params, seed=seed, max_fit=max_fit)
    raise ValueError(f"Unknown model '{name}' (use one of {MODEL_NAMES})")


def fit_model(name: str, params: dict, train_patches: np.ndarray, cfg: dict) -> PatchModel:
    """Build and fit a model the same way in every step.
    PCA and k-means are fitted on a random subset of the training patches (speed);
    k-NN chooses its memory bank from all training patches."""
    seed, max_fit = cfg["seed"], cfg["models"]["max_fit_patches"]
    model = build_model(name, params, seed, max_fit)
    data = train_patches if name == "knn" else subsample_rows(train_patches, max_fit, seed)
    return model.fit(data)


def model_params(name: str, cfg: dict, best: dict | None = None) -> dict:
    """Parameters from the config, replaced by the values chosen in step 3 when available."""
    params = dict(cfg["models"][name])
    params.update((best or {}).get(name, {}))
    return params
