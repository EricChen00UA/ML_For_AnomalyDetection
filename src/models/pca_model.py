"""PCA normal model: anomaly score = distance from a patch to the "normal subspace".
PCA 正常模型：從正常 patch 找出最主要的幾個變化方向（主成分），它們張成「正常子空間」。
新 patch 先投影到子空間再還原；正常 patch 幾乎能完整還原，瑕疵 patch 含有正常資料沒有的成分，
還原誤差 (reconstruction error) 會很大，直接當作異常分數。

    mean          mu = average of the normal training patches
    covariance    C  = (X - mu)^T (X - mu) / (n - 1)                 (D x D)
    eigen-decomposition C = V diag(lambda) V^T ; keep the top-K eigenvectors W (D x K)
    score(x) = || (x - mu) - W W^T (x - mu) ||                       (residual norm)
K is the smallest number of components that explains `n_components` of the variance (e.g. 95%).
Implemented with numpy's eigen-decomposition (np.linalg.eigh) rather than sklearn.PCA so that every
step is visible in our own code.
"""
from __future__ import annotations

import numpy as np

from .base import PatchModel


class PCAModel(PatchModel):
    name = "pca"

    def __init__(self, n_components=0.95):
        self.n_components = n_components   # < 1: explained-variance ratio; >= 1: number of components

    def params(self) -> dict:
        return {"n_components": self.n_components}

    def fit(self, patches: np.ndarray) -> "PCAModel":
        x = np.asarray(patches, dtype=np.float32)
        mean = x.mean(axis=0, dtype=np.float64)
        cov = np.zeros((x.shape[1], x.shape[1]))
        for start in range(0, len(x), 8192):            # accumulate in blocks, in float64
            block = x[start:start + 8192] - mean
            cov += block.T @ block
        cov /= max(len(x) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)           # eigh returns ascending order
        eigvals, eigvecs = eigvals[::-1].clip(min=0), eigvecs[:, ::-1]
        ratio = eigvals / eigvals.sum()
        if self.n_components < 1:
            k = int(np.searchsorted(np.cumsum(ratio), self.n_components) + 1)
        else:
            k = int(self.n_components)
        k = int(np.clip(k, 1, x.shape[1]))
        self.mean_ = mean.astype(np.float32)
        self.components_ = np.ascontiguousarray(eigvecs[:, :k], dtype=np.float32)   # W (D x K)
        self.explained_variance_ratio_ = ratio[:k]
        return self

    @property
    def n_components_(self) -> int:
        return int(self.components_.shape[1])

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        centered = np.asarray(patches, dtype=np.float32) - self.mean_
        coords = centered @ self.components_                  # position inside the normal subspace
        residual = centered - coords @ self.components_.T     # the part PCA cannot explain
        return np.sqrt(np.einsum("ij,ij->i", residual, residual))

    def memory_floats(self) -> int:
        return int(self.components_.size + self.mean_.size)
