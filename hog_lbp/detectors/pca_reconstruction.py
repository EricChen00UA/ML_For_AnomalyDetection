"""Detect anomalies from PCA reconstruction error under either feature protocol."""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

from ._common import flatten_patch_batch, flatten_patches

COVARIANCE_BLOCK_ROWS = 8_192


@dataclass
class PCAReconstructionDetector:
    model: PCA

    @classmethod
    def fit(
        cls, training_patches: np.ndarray, components: int | float
    ) -> "PCAReconstructionDetector":
        if isinstance(components, (bool, np.bool_)) or not isinstance(components, (int, np.integer)):
            raise ValueError("The extended reconstruction PCA requires an integer component count.")
        if not 1 <= components < min(training_patches.shape):
            raise ValueError(
                "The reconstruction PCA needs at least 1 component and fewer than both "
                "the feature dimension and the number of training patches."
            )

        # Fit a separate PCA to model the normal subspace within the shared reduced features.
        model = PCA(n_components=components, svd_solver="covariance_eigh", whiten=False)
        model.fit(training_patches)
        return cls(model)

    @property
    def storage_bytes(self) -> int:
        arrays = (
            self.model.components_,
            self.model.mean_,
            self.model.explained_variance_,
            self.model.explained_variance_ratio_,
            self.model.singular_values_,
        )
        return sum(array.nbytes for array in arrays)

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        patches = flatten_patches(feature_map, self.model.n_features_in_)
        recovered = self.model.inverse_transform(self.model.transform(patches))
        errors = np.mean(np.square(patches - recovered), axis=1)
        return errors.reshape(feature_map.shape[:2]).astype(np.float32, copy=False)


@dataclass
class TeamPCAReconstructionDetector:
    """Model the standardized patch vectors directly with one reconstruction PCA."""

    mean: np.ndarray
    components: np.ndarray

    @classmethod
    def fit(
        cls, training_patches: np.ndarray, components: int | float
    ) -> "TeamPCAReconstructionDetector":
        patches = np.asarray(training_patches, dtype=np.float32)
        rows, dimensions = patches.shape
        mean = patches.mean(axis=0, dtype=np.float64)
        covariance = np.zeros((dimensions, dimensions), dtype=np.float64)
        for start in range(0, rows, COVARIANCE_BLOCK_ROWS):
            centered = patches[start : start + COVARIANCE_BLOCK_ROWS] - mean
            covariance += centered.T @ centered
        covariance /= max(rows - 1, 1)

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0)
        if isinstance(components, (bool, np.bool_)):
            raise ValueError("Team PCA requires a component count or an explained-variance fraction.")
        if isinstance(components, (int, np.integer)):
            if not 1 <= components <= dimensions:
                raise ValueError("The team PCA component count must be between 1 and the feature dimension.")
            count = int(components)
        elif isinstance(components, (float, np.floating)) and 0 < components <= 1:
            total = eigenvalues.sum()
            if total <= 0:
                raise ValueError("Cannot select a team PCA variance fraction from constant training patches.")
            cumulative_ratio = np.cumsum(eigenvalues / total)
            count = min(dimensions, int(np.searchsorted(cumulative_ratio, components)) + 1)
        else:
            raise ValueError("The explained-variance fraction must be greater than 0 and at most 1.")

        return cls(mean.astype(np.float32), eigenvectors[:, order[:count]].astype(np.float32))

    @property
    def n_components(self) -> int:
        """Return the fitted number of principal components."""
        return self.components.shape[1]

    @property
    def storage_bytes(self) -> int:
        return self.mean.nbytes + self.components.nbytes

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        return self.score_batch(feature_map[np.newaxis])[0]

    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        patches = flatten_patch_batch(feature_maps, self.mean.size).astype(np.float32, copy=False)
        centered = patches - self.mean
        projected = centered @ self.components
        restored = projected @ self.components.T + self.mean
        residuals = np.linalg.norm(patches - restored, axis=1)
        return residuals.reshape(feature_maps.shape[:3])
