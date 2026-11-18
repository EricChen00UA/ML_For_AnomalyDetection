"""Euclidean distances between patch features, computed block by block to bound memory.
距離計算：k-NN 與 k-means 的異常分數都是「到最近正常特徵的距離」，這裡集中實作。

    ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
so the distances between many vectors need only one matrix multiplication per block (fast BLAS).
"""
from __future__ import annotations

import numpy as np

BLOCK_FLOATS = 8_000_000   # ~32 MB per distance block


def _row_norms(x: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", x, x)


def _block_size(n_other: int) -> int:
    return int(np.clip(BLOCK_FLOATS // max(n_other, 1), 64, 16384))


def _squared_block(a: np.ndarray, a_sq: np.ndarray, b: np.ndarray, b_sq: np.ndarray) -> np.ndarray:
    d2 = a @ b.T
    d2 *= -2.0
    d2 += a_sq[:, None]
    d2 += b_sq[None, :]
    np.maximum(d2, 0.0, out=d2)   # tiny negative values come from rounding
    return d2


def knn_distance(queries: np.ndarray, memory: np.ndarray, k: int = 1) -> np.ndarray:
    """Mean Euclidean distance from every query to its k nearest rows of `memory` -> (Q,)."""
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    memory = np.ascontiguousarray(memory, dtype=np.float32)
    k = int(min(max(k, 1), len(memory)))
    mem_sq = _row_norms(memory)
    out = np.empty(len(queries), dtype=np.float32)
    step = _block_size(len(memory))
    for start in range(0, len(queries), step):
        block = queries[start:start + step]
        d2 = _squared_block(block, _row_norms(block), memory, mem_sq)
        if k == 1:
            nearest = d2.min(axis=1, keepdims=True)
        else:
            nearest = np.partition(d2, k - 1, axis=1)[:, :k]   # the k smallest (unsorted)
        out[start:start + step] = np.sqrt(nearest).mean(axis=1)
    return out


def distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All Euclidean distances between the rows of a and b -> (len(a), len(b)) float32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    a_sq = _row_norms(a)
    out = np.empty((len(a), len(b)), dtype=np.float32)
    step = _block_size(len(a))
    for start in range(0, len(b), step):
        block = b[start:start + step]
        out[:, start:start + step] = np.sqrt(_squared_block(a, a_sq, block, _row_norms(block)))
    return out
