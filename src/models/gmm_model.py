"""Gaussian mixture normal model (GMM): anomaly score = how unlikely a patch is under the normal density.
高斯混合模型：用 K 個高斯分佈描述正常 patch 的分佈，新 patch 出現的機率越低，就越不正常。
跟 k-means 很像，但每一群除了中心還有「形狀」（共變異矩陣）：沿著正常 patch 本來就會變化的方向離開中心，
懲罰很小；往正常 patch 從不變化的方向離開，懲罰很大（Mahalanobis 距離）。K = 1 就是單一高斯分佈。

    density     p(x) = sum_k pi_k N(x | mu_k, Sigma_k)
    score(x)    = -log p(x)                       (negative log-likelihood; larger = more anomalous)
    with K = 1: score(x) = 0.5 (x - mu)^T Sigma^-1 (x - mu) + constant
                           (half the squared Mahalanobis distance to the mean)
Fitting uses sklearn.mixture.GaussianMixture (EM algorithm, k-means initialisation, full covariance
matrices) on a random subset of max_samples patches. reg_covar times the average feature variance is
added to every covariance diagonal so that Sigma stays invertible in hundreds of dimensions; making it
relative keeps the same setting meaningful for features of different scales.
The scoring is our own code, with the Cholesky factor of every inverse covariance (precision) matrix.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from ..utils import subsample_rows
from .base import PatchModel


class GMMModel(PatchModel):
    name = "gmm"

    def __init__(self, n_components=1, reg_covar=0.01, max_samples=20000, max_iter=100, seed=0):
        self.n_components = int(n_components)
        self.reg_covar = float(reg_covar)
        self.max_samples = int(max_samples)
        self.max_iter = int(max_iter)
        self.seed = seed

    def params(self) -> dict:
        return {"n_components": self.n_components, "reg_covar": self.reg_covar}

    def fit(self, patches: np.ndarray) -> "GMMModel":
        x = subsample_rows(np.asarray(patches, dtype=np.float32), self.max_samples, self.seed)
        self.reg_covar_ = self.reg_covar * float(x.var(axis=0).mean())
        gmm = GaussianMixture(self.n_components, covariance_type="full", reg_covar=self.reg_covar_,
                              max_iter=self.max_iter, random_state=self.seed).fit(x)
        self.converged_ = bool(gmm.converged_)
        self.means_ = gmm.means_.astype(np.float32)                        # (K, D)
        self.prec_chol_ = gmm.precisions_cholesky_.astype(np.float32)      # (K, D, D): L with L L^T = Sigma^-1
        d = x.shape[1]
        log_det = np.log(np.diagonal(gmm.precisions_cholesky_, axis1=1, axis2=2)).sum(axis=1)
        # log of every weighted Gaussian's constant part: log pi_k - D/2 log(2 pi) + 1/2 log det(Sigma_k^-1)
        self.log_const_ = np.log(gmm.weights_) - 0.5 * d * np.log(2 * np.pi) + log_det
        return self

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        x = np.asarray(patches, dtype=np.float32)
        log_terms = np.empty((len(x), self.n_components))
        for k in range(self.n_components):
            y = (x - self.means_[k]) @ self.prec_chol_[k]      # ||y||^2 = squared Mahalanobis distance
            log_terms[:, k] = self.log_const_[k] - 0.5 * np.einsum("ij,ij->i", y, y)
        return -logsumexp(log_terms, axis=1)                    # -log sum_k pi_k N(x | mu_k, Sigma_k)

    def memory_floats(self) -> int:
        return int(self.means_.size + self.prec_chol_.size + self.log_const_.size)
