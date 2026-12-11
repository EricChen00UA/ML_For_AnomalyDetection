"""Score patches by negative log likelihood under a normal-patch Gaussian mixture."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from ._common import flatten_patch_batch


@dataclass
class GaussianMixtureDetector:
    means: np.ndarray
    precision_factors: np.ndarray
    log_constants: np.ndarray
    reg_fraction: float
    reg_covar: float
    em_iterations: int

    @classmethod
    def fit(cls, vectors: np.ndarray, components: int, reg_fraction: float, seed: int) -> "GaussianMixtureDetector":
        training = np.asarray(vectors, dtype=np.float64)
        mean_variance = float(training.var(axis=0).mean())
        reg_covar = reg_fraction * mean_variance if mean_variance > 0 else np.finfo(np.float64).eps
        model = GaussianMixture(n_components=components, covariance_type="full", reg_covar=reg_covar,
                                random_state=seed, n_init=1, max_iter=200, tol=0.003)
        model.fit(training)
        if not model.converged_:
            raise RuntimeError(f"The {components}-component Gaussian mixture failed to converge.")
        # The diagonal of each triangular factor gives half the log determinant of the precision.
        factors = model.precisions_cholesky_
        log_determinants = np.log(factors.diagonal(axis1=1, axis2=2)).sum(axis=1)
        log_constants = np.log(model.weights_) + log_determinants - 0.5 * training.shape[1] * np.log(2 * np.pi)
        return cls(model.means_.astype(np.float32), factors.astype(np.float32), log_constants.astype(np.float32),
                   reg_fraction, reg_covar, model.n_iter_)

    @property
    def storage_bytes(self) -> int:
        return self.means.nbytes + self.precision_factors.nbytes + self.log_constants.nbytes

    @property
    def fit_metadata(self) -> dict:
        return {"covariance_type": "full", "reg_fraction": self.reg_fraction,
                "reg_covar": self.reg_covar, "em_iterations": self.em_iterations}

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        return self.score_batch(feature_map[None])[0]

    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        patches = flatten_patch_batch(feature_maps, self.means.shape[1]).astype(np.float64, copy=False)
        log_terms = np.empty((len(patches), len(self.means)), dtype=np.float64)
        for j, (mean, factor) in enumerate(zip(self.means, self.precision_factors, strict=True)):
            whitened = (patches - mean) @ factor
            log_terms[:, j] = self.log_constants[j] - 0.5 * np.einsum("ij,ij->i", whitened, whitened)
        return (-logsumexp(log_terms, axis=1)).reshape(feature_maps.shape[:3]).astype(np.float32)
