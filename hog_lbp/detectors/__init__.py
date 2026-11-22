"""Fit extended detectors and support the v3 fitting API. The v4 team pipeline uses team_registry."""

import numpy as np

from ._common import Detector, team_fit_subset
from .kmeans import KMeansDetector
from .memory_bank import build_team_knn_bank
from .memory_knn import MemoryKNNDetector
from .pca_reconstruction import PCAReconstructionDetector, TeamPCAReconstructionDetector
from .team_distance import TeamNearestBankDetector

__all__ = ["Detector", "build_team_knn_bank", "fit_detector", "team_fit_subset"]


def fit_detector(
    method: str,
    training_patches: np.ndarray,
    *,
    reconstruction_components: int | float,
    clusters: int,
    neighbors: int,
    seed: int,
    team_protocol: bool = False,
) -> Detector:
    """Fit the selected detector on a matrix of normal training patch vectors."""
    if training_patches.ndim != 2 or 0 in training_patches.shape:
        raise ValueError("Expected a nonempty 2D array with training patches in rows and features in columns.")
    if not np.isfinite(training_patches).all():
        raise ValueError("Training patches contain non-finite values.")

    if method == "pca":
        if team_protocol:
            return TeamPCAReconstructionDetector.fit(training_patches, reconstruction_components)
        return PCAReconstructionDetector.fit(training_patches, reconstruction_components)
    if method == "kmeans":
        return KMeansDetector.fit(training_patches, clusters, seed, team_protocol=team_protocol)
    if method == "memory_knn":
        if team_protocol:
            return TeamNearestBankDetector.fit(training_patches, neighbors)
        return MemoryKNNDetector.fit(training_patches, neighbors)
    raise ValueError(f"Unknown detector {method!r}. Choose pca, kmeans, or memory_knn.")
