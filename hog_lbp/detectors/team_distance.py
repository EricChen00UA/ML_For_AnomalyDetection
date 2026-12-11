"""Score Euclidean distances to cluster centers or a patch bank under the team protocol."""

from dataclasses import dataclass

import numpy as np

from ._common import flatten_patch_batch

DISTANCE_BLOCK_FLOATS = 8_000_000


@dataclass
class TeamNearestBankDetector:
    reference_vectors: np.ndarray
    neighbors: int

    @classmethod
    def fit(cls, bank: np.ndarray, neighbors: int) -> "TeamNearestBankDetector":
        if not 1 <= neighbors <= len(bank):
            raise ValueError("The neighbor count must be between 1 and the number of reference vectors.")
        return cls(np.ascontiguousarray(bank, dtype=np.float32), neighbors)

    @property
    def storage_bytes(self) -> int:
        return self.reference_vectors.nbytes

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        return self.score_batch(feature_map[np.newaxis])[0]

    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        return self.score_neighbor_counts(feature_maps, (self.neighbors,))[self.neighbors]

    def score_neighbor_counts(self, feature_maps: np.ndarray, counts: tuple[int, ...]) -> dict[int, np.ndarray]:
        """Search an exact, memory-bounded distance block once for all requested neighbor counts."""
        if not counts or any(k < 1 or k > len(self.reference_vectors) for k in counts):
            raise ValueError("Each neighbor count must fit the selected memory bank.")
        largest = max(counts)
        patches = flatten_patch_batch(feature_maps, self.reference_vectors.shape[1]).astype(np.float32, copy=False)
        bank = self.reference_vectors
        bank_squared = np.einsum("ij,ij->i", bank, bank)
        scores = {k: np.empty(len(patches), dtype=np.float32) for k in counts}
        block_rows = max(1, DISTANCE_BLOCK_FLOATS // len(bank))
        for start in range(0, len(patches), block_rows):
            stop = min(start + block_rows, len(patches))
            block = patches[start:stop]
            block_squared = np.einsum("ij,ij->i", block, block)
            squared = block_squared[:, None] + bank_squared[None, :] - 2 * (block @ bank.T)
            np.maximum(squared, 0, out=squared)
            if largest == 1:
                scores[1][start:stop] = np.sqrt(squared.min(axis=1))
            else:
                squared.partition(largest - 1, axis=1)
                nearest = np.sqrt(squared[:, :largest])
                nearest.sort(axis=1)
                for k in scores:
                    scores[k][start:stop] = nearest[:, :k].mean(axis=1, dtype=np.float64)
        return {k: values.reshape(feature_maps.shape[:3]) for k, values in scores.items()}
