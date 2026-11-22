"""Fit shared feature standardization and a PCA projection on normal training patches."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class FeatureReducer:
    """Keep the first n_components principal components and support projections to fewer components."""

    def __init__(self, n_components: int = 100):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=None, svd_solver="covariance_eigh", whiten=False)

    def fit(self, training_features: np.ndarray):
        """Fit the scaler and PCA basis on a two-dimensional matrix of normal training patches."""
        if training_features.ndim != 2 or not np.isfinite(training_features).all():
            raise ValueError("PCA requires a two-dimensional training feature matrix with finite values.")
        if not 1 <= self.n_components <= min(training_features.shape):
            raise ValueError("The PCA dimension must be between 1 and the smaller of the patch and feature counts.")
        normalized = self.scaler.fit_transform(training_features)
        if not np.any(self.scaler.var_ > 0):
            raise ValueError("Fitting PCA requires at least one training feature with nonzero variance.")
        self.pca.fit(normalized)
        return self

    def transform(self, feature_map: np.ndarray, *, n_components: int | None = None) -> np.ndarray:
        """Apply the fitted projection along the last axis, preserving spatial positions."""
        dimensions = self.n_components if n_components is None else n_components
        if not 1 <= dimensions <= self.n_components:
            raise ValueError("The requested projection dimension is outside the configured range for shared PCA.")
        original = feature_map.shape
        flattened = feature_map.reshape(-1, original[-1])
        normalized = self.scaler.transform(flattened)
        scores = (normalized - self.pca.mean_) @ self.pca.components_[:dimensions].T
        return scores.reshape(*original[:-1], dimensions).astype(np.float32, copy=False)

    def report(self) -> dict:
        """Report the selected dimension, training patch count, and cumulative explained variance."""
        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        return {
            "input_dimensions": int(self.pca.n_features_in_),
            "output_dimensions": self.n_components,
            "fit_patch_count": int(self.pca.n_samples_),
            "retained_variance_ratio": float(cumulative[self.n_components - 1]),
            "components_for_90_percent": int(np.searchsorted(cumulative, 0.90) + 1),
            "components_for_95_percent": int(np.searchsorted(cumulative, 0.95) + 1),
            "constant_input_features": int(np.count_nonzero(self.scaler.var_ == 0)),
            "fit_source": "train normal patches only",
            "whiten": False,
        }
