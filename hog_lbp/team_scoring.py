"""Use the same exact patch scores, smoothing and image maximum for every team detector."""

from time import perf_counter

import numpy as np

from .evaluation import dense_score_map


def smooth_patch_scores(patches: np.ndarray, crop: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Upsample patch scores to the crop, smooth, then take each image maximum."""
    pixels = np.stack([dense_score_map(grid, (crop, crop), sigma, boundary="reflect") for grid in patches])
    return pixels, pixels.max(axis=(1, 2))


def score_model(detector, features: np.ndarray, crop: int, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    started = perf_counter()
    patches = np.concatenate([
        detector.score_batch(features[start:start + 16]) for start in range(0, len(features), 16)
    ])
    pixels, scores = smooth_patch_scores(patches, crop, sigma)
    return patches, pixels, scores, 1000 * (perf_counter() - started) / len(features)


def score_team_features(detector, features, settings):
    return score_model(detector, features, settings.team.crop, settings.gaussian_sigma)


def full_bank_validation_grids(detector, features: np.ndarray, counts: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Keep the small output grids so each full-bank validation distance is computed only once."""
    batches = {k: [] for k in counts}
    for start in range(0, len(features), 16):
        for k, grids in detector.score_neighbor_counts(features[start:start + 16], counts).items():
            batches[k].append(grids)
    return {k: np.concatenate(grids) for k, grids in batches.items()}
