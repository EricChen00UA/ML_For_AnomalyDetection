"""Detect anomalies using exact Euclidean nearest-neighbor distances to a memory bank."""

from dataclasses import dataclass

import numpy as np
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors

from ._common import flatten_patches
from .memory_bank import select_memory_bank

QUERY_BATCH_SIZE = 128
WORKING_MEMORY_MIB = 128


@dataclass
class MemoryKNNDetector:
    model: NearestNeighbors
    _storage_bytes: int

    @classmethod
    def fit(cls, training_patches: np.ndarray, neighbors: int) -> "MemoryKNNDetector":
        """Build a k-NN index from the supplied full or compressed memory bank."""
        bank = select_memory_bank(training_patches)
        if not 1 <= neighbors <= len(bank):
            raise ValueError("The neighbor count must be between 1 and the number of vectors in the memory bank.")

        model = NearestNeighbors(
            n_neighbors=neighbors, algorithm="brute", metric="euclidean", n_jobs=1
        )
        model.fit(bank)
        return cls(model, bank.nbytes)

    @property
    def storage_bytes(self) -> int:
        return self._storage_bytes

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        patches = flatten_patches(feature_map, self.model.n_features_in_)
        scores = np.empty(len(patches), dtype=np.float32)
        # Query in batches to bound the number of patch-to-bank distances computed at once.
        with config_context(working_memory=WORKING_MEMORY_MIB):
            for start in range(0, len(patches), QUERY_BATCH_SIZE):
                stop = min(start + QUERY_BATCH_SIZE, len(patches))
                distances, _ = self.model.kneighbors(patches[start:stop])
                scores[start:stop] = distances.mean(axis=1)
        return scores.reshape(feature_map.shape[:2])
