"""Build memory banks and compression baselines from normal training patch vectors."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans


def select_memory_bank(training_patches: np.ndarray) -> np.ndarray:
    """Retain all supplied vectors in a contiguous array."""
    return np.ascontiguousarray(training_patches)


def _validate_pool(pool: np.ndarray) -> None:
    if pool.ndim != 2 or 0 in pool.shape:
        raise ValueError("Expected a nonempty 2D array with candidate vectors in rows and features in columns.")
    if not np.isfinite(pool).all():
        raise ValueError("Memory bank candidates contain non-finite values.")


def build_candidate_pool(training_patches: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Fit MiniBatchKMeans on normal training patches and use its centers as candidates."""
    _validate_pool(training_patches)
    if size < 1:
        raise ValueError("The candidate pool size must be at least 1.")

    # Keep all training vectors if there are no more than the requested number.
    if size >= len(training_patches):
        return select_memory_bank(training_patches)

    candidate_model = MiniBatchKMeans(
        n_clusters=size,
        batch_size=4096,
        n_init=1,
        max_iter=30,
        compute_labels=False,
        random_state=seed,
    )
    candidate_model.fit(training_patches)
    return select_memory_bank(candidate_model.cluster_centers_)


def random_bank(pool: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Sample count rows uniformly without replacement.

    With the same seed, smaller banks are prefixes of larger banks.
    """
    _validate_pool(pool)
    return select_memory_bank(pool[random_bank_indices(len(pool), count, seed)])


def random_bank_indices(rows: int, count: int, seed: int) -> np.ndarray:
    """Return original row IDs for a reproducible random sample without replacement."""
    if not 1 <= count <= rows:
        raise ValueError("The random sample size must be between 1 and the number of candidates.")
    return np.random.default_rng(seed).permutation(rows)[:count]


def greedy_coreset_order(
    pool: np.ndarray, max_count: int, seed: int, projection_dim: int
) -> np.ndarray:
    """Return greedy coreset indices in selection order so each prefix defines a bank.

    Start with a seeded random candidate, then add the point farthest from the selected set
    at each step. A projection dimension of 0 or at least the input dimension uses the original
    space. Smaller positive dimensions use a fixed Gaussian random projection for selection.
    Score with the original vectors at the selected indices.
    """
    _validate_pool(pool)
    if not 1 <= max_count <= len(pool):
        raise ValueError("The coreset size must be between 1 and the number of candidates.")
    if projection_dim < 0:
        raise ValueError("The projection dimension must be nonnegative. Use 0 for the original feature space.")

    rng = np.random.default_rng(seed)
    selected = np.empty(max_count, dtype=np.intp)
    selected[0] = rng.integers(len(pool))
    if max_count == 1:
        return selected

    if 0 < projection_dim < pool.shape[1]:
        projection = rng.standard_normal((pool.shape[1], projection_dim))
        working = np.ascontiguousarray(pool @ (projection / np.sqrt(projection_dim)))
    else:
        working = np.ascontiguousarray(pool, dtype=np.float64)

    # Update each candidate's nearest distance using only the latest selected point.
    nearest_squared = np.full(len(pool), np.inf, dtype=np.float64)
    distances = np.empty((len(pool), 1), dtype=np.float64)
    for i in range(1, max_count):
        last = selected[i - 1]
        cdist(working, working[last : last + 1], metric="sqeuclidean", out=distances)
        np.minimum(nearest_squared, distances[:, 0], out=nearest_squared)
        # Exclude selected indices even when candidate vectors have identical values.
        nearest_squared[last] = -np.inf
        selected[i] = np.argmax(nearest_squared)

    return selected


def team_coreset_indices(patches: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return the v4 greedy farthest-first order. Each index identifies an original training patch."""
    _validate_pool(patches)
    if not 1 <= count <= len(patches):
        raise ValueError("The coreset count must be between one and the number of training vectors.")

    vectors = np.asarray(patches, dtype=np.float32)
    rows, dimensions = vectors.shape
    rng = np.random.default_rng(seed)
    embedded = vectors
    if dimensions > 128:
        projection = rng.normal(size=(dimensions, 128)).astype(np.float32) / np.sqrt(128)
        embedded = vectors @ projection

    squared = np.einsum("ij,ij->i", embedded, embedded)
    nearest = np.full(rows, np.inf, dtype=np.float32)
    selected = np.empty(count, dtype=np.intp)
    index = int(rng.integers(rows))
    for step in range(count):
        selected[step] = index
        distance = squared + squared[index] - 2.0 * (embedded @ embedded[index])
        np.minimum(nearest, distance, out=nearest)
        # Exclude selected indices if identical feature vectors leave no positive distances.
        nearest[index] = -np.inf
        index = int(np.argmax(nearest))
    return selected


def build_team_knn_bank(patches: np.ndarray, seed: int, ratio: float = 0.10) -> np.ndarray:
    """Select normal training vectors by the team's greedy memory-bank protocol."""
    if not 0 < ratio <= 1:
        raise ValueError("The team memory bank ratio must be greater than 0 and at most 1.")
    count = max(round(ratio * len(patches)), 1)
    indices = team_coreset_indices(patches, count, seed)
    return np.ascontiguousarray(patches[indices], dtype=np.float32)
