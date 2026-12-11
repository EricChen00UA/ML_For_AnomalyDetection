"""Convert local anomaly scores into an image-level score."""

import numpy as np


def pool_scores(patch_scores: np.ndarray, top_k: int) -> float:
    """Average the highest k patch scores. A value of one gives max pooling."""
    scores = patch_scores.ravel()
    if not 1 <= top_k <= scores.size:
        raise ValueError("The pooling count must be at least one and at most the number of patches.")
    if top_k == 1:
        return float(scores.max())
    return float(np.partition(scores, -top_k)[-top_k:].mean(dtype=np.float64))
