"""k-NN normal model with a memory bank (PatchCore-style).
k-NN 正常模型：把（挑選過的）正常 patch 特徵存進記憶庫 (memory bank)，
新 patch 的異常分數 = 它到記憶庫中最近 k 個正常 patch 的平均距離。
沒有「訓練」，只有「記住 + 比對」；記憶庫越大越準，但越慢、越占記憶體 -> step 5 研究如何壓縮。

    score(x) = mean of the k smallest || x - m_i ||   over the memory vectors m_i
"""
from __future__ import annotations

import numpy as np

from ..distances import knn_distance
from ..memory import build_memory
from .base import PatchModel


class KNNModel(PatchModel):
    name = "knn"

    def __init__(self, k=1, memory_ratio=0.10, memory_sampler="greedy", seed=0, memory=None,
                 max_fit=50000):
        self.k = int(k)
        self.memory_ratio = float(memory_ratio)
        self.memory_sampler = memory_sampler
        self.seed = seed
        self.max_fit = int(max_fit)
        self.memory_ = None if memory is None else np.asarray(memory, dtype=np.float32)

    def params(self) -> dict:
        return {"k": self.k, "memory_ratio": self.memory_ratio, "memory_sampler": self.memory_sampler}

    def fit(self, patches: np.ndarray) -> "KNNModel":
        if self.memory_ is None:   # a memory bank passed to __init__ is used as it is
            n = int(round(self.memory_ratio * len(patches)))
            self.memory_ = build_memory(patches, n, self.memory_sampler, self.seed, self.max_fit)
        return self

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        return knn_distance(patches, self.memory_, self.k)

    def memory_floats(self) -> int:
        return int(self.memory_.size)
