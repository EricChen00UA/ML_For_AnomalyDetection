"""Memory-bank construction: which normal patch vectors the k-NN model remembers.
記憶庫 (memory bank)：k-NN 要把正常 patch 存起來比對；全部存又大又慢，所以只挑一部分。
三種挑法（step 3/4 的 k-NN 與 step 5 的 baseline 都用這裡）：
    random   隨機挑 n 個 patch
    greedy   k-center greedy coreset：每次挑「離目前記憶庫最遠」的 patch，讓少量點盡量覆蓋整個正常分佈
    kmeans   k-means 的 n 個群中心（每一群的平均，不是原本的 patch）
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from .utils import subsample_rows

SAMPLERS = ("random", "greedy", "kmeans")


def greedy_coreset_indices(x: np.ndarray, n: int, rng: np.random.Generator,
                           proj_dim: int = 128) -> np.ndarray:
    """k-center greedy (Sener & Savarese, ICLR 2018; used by PatchCore).
    A random Gaussian projection to proj_dim dimensions keeps distances roughly the same
    (Johnson-Lindenstrauss lemma) and makes every iteration about 3x cheaper."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] > proj_dim:
        projection = rng.normal(size=(x.shape[1], proj_dim)).astype(np.float32) / np.sqrt(proj_dim)
        z = x @ projection
    else:
        z = x
    sq = np.einsum("ij,ij->i", z, z)
    min_dist = np.full(len(z), np.inf, dtype=np.float32)  # squared distance to the closest chosen point
    selected = np.empty(n, dtype=np.int64)
    index = int(rng.integers(len(z)))                       # start from a random point
    for i in tqdm(range(n), desc="greedy coreset", leave=False, disable=n < 2000):
        selected[i] = index
        dist = sq + sq[index] - 2.0 * (z @ z[index])        # squared distance to the new point
        np.minimum(min_dist, dist, out=min_dist)
        index = int(np.argmax(min_dist))                    # the point worst covered so far
    return selected


def kmeans_centers(x: np.ndarray, n: int, seed: int, max_fit: int = 50000,
                   max_iter: int = 100) -> np.ndarray:
    """n k-means cluster centers of (a random subset of at most max_fit rows of) x."""
    from sklearn.cluster import KMeans

    fit = subsample_rows(np.asarray(x, dtype=np.float32), max_fit, seed)
    n = int(min(n, len(fit)))
    km = KMeans(n_clusters=n, n_init=1, max_iter=max_iter, random_state=seed).fit(fit)
    return km.cluster_centers_.astype(np.float32)


def build_memory(x: np.ndarray, n: int, sampler: str = "greedy", seed: int = 0,
                 max_fit: int = 50000) -> np.ndarray:
    """Memory bank (n, D) chosen from the normal training patches x (N, D)."""
    n = int(min(max(n, 1), len(x)))
    rng = np.random.default_rng(seed)
    if sampler == "random":
        index = np.sort(rng.choice(len(x), size=n, replace=False))
        return np.asarray(x[index], dtype=np.float32)
    if sampler == "greedy":
        return np.asarray(x[greedy_coreset_indices(x, n, rng)], dtype=np.float32)
    if sampler == "kmeans":
        return kmeans_centers(x, n, seed, max_fit)
    raise ValueError(f"Unknown memory sampler '{sampler}' (use one of {SAMPLERS})")
