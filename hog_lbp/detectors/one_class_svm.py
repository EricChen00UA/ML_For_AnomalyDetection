"""Fit an exact RBF one-class SVM and score normality boundary violations."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import OneClassSVM

from ._common import flatten_patch_batch


@dataclass
class OneClassSVMDetector:
    support_vectors: np.ndarray
    coefficients: np.ndarray
    offset: float
    gamma: float
    nu: float

    @classmethod
    def fit(cls, vectors: np.ndarray, nu: float, kernel_scale: float) -> "OneClassSVMDetector":
        training = np.asarray(vectors, dtype=np.float64)
        variance = training.var()
        scale = 1 / (training.shape[1] * variance) if variance > 0 else 1.0
        gamma = float(kernel_scale * scale)
        model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma, cache_size=256).fit(training)
        if model.fit_status_ != 0:
            raise RuntimeError("The one-class SVM failed to converge.")
        return cls(model.support_vectors_.astype(np.float32), model.dual_coef_.ravel().astype(np.float32),
                   float(model.offset_[0]), gamma, nu)

    @property
    def storage_bytes(self) -> int:
        return self.support_vectors.nbytes + self.coefficients.nbytes + 16

    @property
    def fit_metadata(self) -> dict:
        return {"kernel": "rbf", "nu": self.nu, "gamma": self.gamma, "support_vectors": len(self.support_vectors)}

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        return self.score_batch(feature_map[None])[0]

    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        patches = flatten_patch_batch(feature_maps, self.support_vectors.shape[1]).astype(np.float64, copy=False)
        scores = np.empty(len(patches), dtype=np.float32)
        support = self.support_vectors.astype(np.float64, copy=False)
        coefficients = self.coefficients.astype(np.float64, copy=False)
        # Evaluate the same negative decision function as libsvm in bounded kernel blocks.
        batch_rows = max(1, 1_000_000 // len(self.support_vectors))
        for start in range(0, len(patches), batch_rows):
            block = slice(start, start + batch_rows)
            kernel = rbf_kernel(patches[block], support, gamma=self.gamma)
            scores[block] = self.offset - kernel @ coefficients
        return scores.reshape(feature_maps.shape[:3])
