"""Scoring and evaluation shared by steps 3-5.
評估流程：模型對每個 patch 打分 -> 後處理成熱圖與整張圖分數 -> 算指標。
step 3 (validation) 與 step 4/5 (test) 都呼叫同一套函式，確保比較公平。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import metrics
from .postprocess import image_scores, upsample_maps


@dataclass
class Scores:
    patch_maps: np.ndarray     # (N, h, w)  raw patch anomaly scores
    pixel_maps: np.ndarray     # (N, H, W)  upsampled + smoothed heatmaps
    image_scores: np.ndarray   # (N,)       max of every heatmap
    seconds_per_image: float   # scoring + post-processing time (feature extraction not included)


def score_images(model, feats: np.ndarray, cfg: dict) -> Scores:
    start = time.perf_counter()
    patch_maps = model.score_maps(feats)
    pixel_maps = upsample_maps(patch_maps, cfg["data"]["crop"], cfg["evaluation"]["gaussian_sigma"])
    seconds = (time.perf_counter() - start) / max(len(feats), 1)
    return Scores(patch_maps, pixel_maps, image_scores(pixel_maps), seconds)


def auroc_metrics(scores: Scores, labels, masks) -> dict:
    """Image AUROC, pixel AUROC and their mean (the model-selection criterion in step 3)."""
    image = metrics.image_auroc(labels, scores.image_scores)
    pixel = metrics.pixel_auroc(masks, scores.pixel_maps)
    return {"image_auroc": image, "pixel_auroc": pixel, "mean_auroc": float(np.nanmean([image, pixel]))}


def alarm_threshold(normal_scores: np.ndarray, quantile: float) -> float:
    """Threshold from NORMAL validation images only: about (1 - quantile) of normal images raise
    a false alarm. No defective image is needed to set it."""
    return float(np.quantile(normal_scores, quantile))


def pick_examples(types, n: int, seed: int) -> np.ndarray:
    """Indices of n test images for figures, taken round-robin over the defect types."""
    rng = np.random.default_rng(seed)
    types = np.asarray(types)
    groups = [rng.permutation(np.flatnonzero(types == t)).tolist() for t in sorted(set(types.tolist()))]
    picked = []
    while len(picked) < n and any(groups):
        for group in groups:
            if group and len(picked) < n:
                picked.append(group.pop(0))
    return np.array(sorted(picked, key=lambda i: (types[i] == "good", types[i], i)), dtype=int)
