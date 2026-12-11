"""Shared detector interface and feature map validation."""

from typing import Protocol

import numpy as np


class Detector(Protocol):
    """A fitted model that scores the patches in one image at a time."""

    @property
    def storage_bytes(self) -> int:
        """Return the total size of the model arrays in bytes."""
        ...

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        """Return a 2D score map aligned with the input feature map."""
        ...


def flatten_patches(feature_map: np.ndarray, feature_dimension: int) -> np.ndarray:
    """Convert an H x W x D feature map to a matrix with H x W rows of length D."""
    if (
        feature_map.ndim != 3
        or 0 in feature_map.shape[:2]
        or feature_map.shape[-1] != feature_dimension
    ):
        raise ValueError(f"The feature map must be a nonempty H x W x {feature_dimension} array.")
    if not np.isfinite(feature_map).all():
        raise ValueError("The feature map contains non-finite values.")
    return feature_map.reshape(-1, feature_dimension)


def flatten_patch_batch(feature_maps: np.ndarray, feature_dimension: int) -> np.ndarray:
    """Convert an N x H x W x D batch to a matrix with one patch per row."""
    if (
        feature_maps.ndim != 4
        or 0 in feature_maps.shape[:3]
        or feature_maps.shape[-1] != feature_dimension
    ):
        raise ValueError(f"The feature batch must be a nonempty N x H x W x {feature_dimension} array.")
    if not np.isfinite(feature_maps).all():
        raise ValueError("The feature batch contains non-finite values.")
    return feature_maps.reshape(-1, feature_dimension)


def team_fit_subset(training_patches: np.ndarray, seed: int, max_fit: int = 50_000) -> np.ndarray:
    """Sample normal training patches without replacement and preserve their source order."""
    if max_fit < 1:
        raise ValueError("The team fit sample limit must be at least 1.")
    if len(training_patches) <= max_fit:
        return training_patches
    selected = np.sort(np.random.default_rng(seed).choice(len(training_patches), size=max_fit, replace=False))
    return training_patches[selected]
