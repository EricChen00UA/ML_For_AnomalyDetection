"""Common interface of the three "normal models" (PCA, k-means, k-NN).
所有模型共用的介面：fit() 只看正常 patch，學「正常長什麼樣子」；
score_patches() 給每個 patch 一個異常分數，分數越大越不像正常。
"""
from __future__ import annotations

import numpy as np


class PatchModel:
    name = "base"

    def fit(self, patches: np.ndarray) -> "PatchModel":
        """Learn the normal model from normal patch vectors (P, D)."""
        raise NotImplementedError

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        """Anomaly score of every patch vector (P, D) -> (P,); larger = more anomalous."""
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def memory_floats(self) -> int:
        """How many numbers the fitted model keeps (its memory footprint)."""
        raise NotImplementedError

    def memory_mb(self) -> float:
        return self.memory_floats() * 4 / 1e6   # float32 = 4 bytes

    def score_maps(self, feats: np.ndarray, batch_images: int = 16) -> np.ndarray:
        """Patch features of whole images (N, h, w, D) -> patch anomaly maps (N, h, w)."""
        n, h, w, d = feats.shape
        maps = np.empty((n, h, w), dtype=np.float32)
        for start in range(0, n, batch_images):
            block = feats[start:start + batch_images].reshape(-1, d).astype(np.float32)
            maps[start:start + batch_images] = self.score_patches(block).reshape(-1, h, w)
        return maps
