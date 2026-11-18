"""Validation fitness for memory-bank selection (step 5).
GA / NSGA-II 的適應度 (fitness)：一個「挑哪些候選向量當記憶庫」的方案好不好，
就看它在 validation（正常圖 + 合成瑕疵）上的偵測表現；test set 完全不參與。

Speed trick: the distance from every candidate vector to every validation patch is computed once
(a C x Q matrix). The k-NN (k = 1) score of a patch for any subset S of candidates is then the
minimum over the rows in S, so one fitness evaluation is a column-wise minimum, not a new search.
"""
from __future__ import annotations

import numpy as np

from ..metrics import fast_auroc


class ValidationObjective:
    """mean(image AUROC, patch AUROC) on the validation set, computed from patch scores.
    Images are scored by their maximum patch score (no upsampling or smoothing, for speed)."""

    def __init__(self, image_labels, patch_fraction, patches_per_image: int, label_threshold: float):
        self.image_labels = np.asarray(image_labels).astype(bool)
        self.patches_per_image = int(patches_per_image)
        fraction = np.asarray(patch_fraction).ravel()
        positive = fraction >= label_threshold   # patch lies mostly inside a synthetic defect
        negative = fraction == 0                 # patch is completely normal
        self.patch_used = positive | negative    # partly covered patches are ambiguous: ignored
        self.patch_labels = positive[self.patch_used]

    def __call__(self, patch_scores: np.ndarray) -> float:
        image_scores = patch_scores.reshape(-1, self.patches_per_image).max(axis=1)
        image = fast_auroc(self.image_labels, image_scores)
        patch = fast_auroc(self.patch_labels, patch_scores[self.patch_used])
        return 0.5 * (image + patch)


class SubsetEvaluator:
    """Scores binary genomes (True = keep that candidate) with the precomputed distance matrix."""

    def __init__(self, distances: np.ndarray, objective: ValidationObjective, chunk: int = 64):
        self.distances = distances   # (C, Q) float32
        self.objective = objective
        self.chunk = chunk
        self._cache: dict[bytes, float] = {}

    @property
    def n_candidates(self) -> int:
        return int(self.distances.shape[0])

    @property
    def n_evaluations(self) -> int:
        return len(self._cache)

    def patch_scores(self, genome: np.ndarray) -> np.ndarray:
        rows = np.flatnonzero(genome)
        scores = self.distances[rows[0]].copy()
        for start in range(1, len(rows), self.chunk):
            np.minimum(scores, self.distances[rows[start:start + self.chunk]].min(axis=0), out=scores)
        return scores

    def auroc(self, genome: np.ndarray) -> float:
        """Validation mean AUROC of the memory bank `genome` (cached: elites are not re-scored)."""
        key = np.packbits(genome).tobytes()
        if key not in self._cache:
            self._cache[key] = self.objective(self.patch_scores(genome))
        return self._cache[key]
