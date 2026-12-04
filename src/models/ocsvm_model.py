"""One-Class SVM normal model: anomaly score = how far a patch lies outside a learned boundary.
One-Class SVM：在特徵空間畫一條「包住大部分正常 patch」的邊界（RBF kernel，所以邊界可以彎曲、分成好幾塊）。
邊界只由少數正常 patch（支持向量 support vectors）決定；新 patch 離這些支持向量越遠，就越在邊界外，分數越高。

    RBF kernel   k(x, s) = exp(-gamma * ||x - s||^2)      (1 when x = s, close to 0 when far apart)
    decision     f(x) = sum_i alpha_i k(x, s_i) - rho     (>= 0 inside the boundary)
    score(x)     = -f(x) = rho - sum_i alpha_i k(x, s_i)
gamma = gamma_scale / (D * variance of the features); gamma_scale = 1 is sklearn's default "scale".
gamma sets the kernel width and matters most: a small gamma (wide kernel) gives a smooth boundary
around the bulk of the data, which can include defects that lie between normal patches; a large
gamma (narrow kernel) makes the boundary follow the training patches closely, so the model behaves
more like k-NN but keeps more support vectors (more memory, slower). It is tuned in step 3.
nu (0 < nu <= 1) is an upper bound on the fraction of training patches left outside the boundary
and a lower bound on the fraction of support vectors; it changed the result very little in our checks.
Far from every support vector all kernel values are close to 0, so the score levels off at rho:
very different defects can get similar scores.
Fitting uses sklearn.svm.OneClassSVM (libsvm) on a random subset of max_samples patches, because its
training time grows roughly with the square of the number of patches. The scoring is our own code.
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from ..utils import subsample_rows
from .base import PatchModel


class OneClassSVMModel(PatchModel):
    name = "ocsvm"

    def __init__(self, nu=0.1, gamma_scale=1.0, max_samples=10000, seed=0):
        self.nu = float(nu)
        self.gamma_scale = float(gamma_scale)
        self.max_samples = int(max_samples)
        self.seed = seed

    def params(self) -> dict:
        return {"nu": self.nu, "gamma_scale": self.gamma_scale}

    def fit(self, patches: np.ndarray) -> "OneClassSVMModel":
        x = subsample_rows(np.asarray(patches, dtype=np.float32), self.max_samples, self.seed)
        self.gamma_ = self.gamma_scale / (x.shape[1] * float(x.var()))
        svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_).fit(x)
        self.support_vectors_ = np.ascontiguousarray(svm.support_vectors_, dtype=np.float32)
        self.alpha_ = svm.dual_coef_.ravel().astype(np.float32)
        self.rho_ = float(np.ravel(svm.offset_)[0])   # sklearn: decision_function = sum alpha k - offset_
        return self

    @property
    def n_support_(self) -> int:
        return int(len(self.support_vectors_))

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        x = np.asarray(patches, dtype=np.float32)
        sv = self.support_vectors_
        # ||x - s||^2 = ||x||^2 + ||s||^2 - 2 x.s, for all pairs at once
        sq = (np.einsum("ij,ij->i", x, x)[:, None] + np.einsum("ij,ij->i", sv, sv)[None, :]
              - 2.0 * (x @ sv.T))
        kernel = np.exp(-self.gamma_ * np.maximum(sq, 0.0))
        return self.rho_ - kernel @ self.alpha_

    def memory_floats(self) -> int:
        return int(self.support_vectors_.size + self.alpha_.size)
