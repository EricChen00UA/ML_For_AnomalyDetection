"""Compare memory-bank subsets at the same validation patch positions."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances


@dataclass(frozen=True)
class Candidate:
    mask: np.ndarray
    auroc: float
    count: int


class ValidationFitness:
    """Precompute Euclidean distances from validation patches to all bank vectors."""

    def __init__(
        self,
        pool: np.ndarray,
        validation: np.ndarray,
        labels: np.ndarray,
        neighbors: int,
        patch_cap: int,
        pool_top_k: int = 1,
    ):
        image_count, height, width, dimension = validation.shape
        position_count = height * width
        self.patches_per_image = min(patch_cap, position_count) if patch_cap else position_count
        self.pool_top_k = min(pool_top_k, self.patches_per_image)
        # Use the same positions for every image and candidate mask. A cap of 0 uses all positions.
        maps = validation.reshape(image_count, position_count, dimension)
        if self.patches_per_image < position_count:
            positions = np.linspace(0, position_count - 1, self.patches_per_image, dtype=np.intp)
            maps = maps[:, positions, :]
        patches = maps.reshape(-1, dimension)
        self._distances = euclidean_distances(patches, pool).astype(np.float32, copy=False)
        if not np.isfinite(self._distances).all():
            raise ValueError("Distances from validation patches to memory-bank vectors must be finite.")
        self._labels = labels
        self._neighbors = neighbors

    def evaluate(self, mask: np.ndarray, cache: dict[bytes, float]) -> Candidate:
        """Use the selected distance columns to compute image AUROC from pooled patch scores."""
        mask_key = np.packbits(mask).tobytes()
        indices = np.flatnonzero(mask)
        if mask_key not in cache:
            distances = np.take(self._distances, indices, axis=1)
            if self._neighbors == 1:
                scores = distances.min(axis=1)
            else:
                distances.partition(self._neighbors - 1, axis=1)
                scores = distances[:, :self._neighbors].mean(axis=1, dtype=np.float64).astype(np.float32)
            patch_scores = scores.reshape(-1, self.patches_per_image)
            if self.pool_top_k == 1:
                image_scores = patch_scores.max(axis=1)
            else:
                top_start = self.patches_per_image - self.pool_top_k
                top_scores = np.partition(patch_scores, top_start, axis=1)[:, top_start:]
                image_scores = top_scores.mean(axis=1, dtype=np.float64)
            cache[mask_key] = float(roc_auc_score(self._labels, image_scores))
        return Candidate(mask, cache[mask_key], indices.size)
