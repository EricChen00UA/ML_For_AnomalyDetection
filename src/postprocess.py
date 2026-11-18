"""From patch scores to pixel heatmaps and image scores.
後處理：28x28 的 patch 分數圖 -> 放大回 224x224 -> Gaussian 平滑 -> 熱圖 (anomaly map)；
整張圖的異常分數 = 熱圖的最大值（只要有一處很不正常，整張就算異常）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def upsample_maps(maps: np.ndarray, size: int, sigma: float) -> np.ndarray:
    """Patch maps (N, h, w) -> smoothed pixel maps (N, size, size) float32."""
    out = np.empty((len(maps), size, size), dtype=np.float32)
    for i, patch_map in enumerate(maps):
        big = Image.fromarray(np.ascontiguousarray(patch_map, dtype=np.float32))  # float image ("F")
        big = np.asarray(big.resize((size, size), Image.Resampling.BILINEAR))
        out[i] = gaussian_filter(big, sigma=sigma) if sigma > 0 else big
    return out


def image_scores(pixel_maps: np.ndarray) -> np.ndarray:
    """Image anomaly score = maximum of its anomaly map."""
    return pixel_maps.reshape(len(pixel_maps), -1).max(axis=1)


def patch_mask_fraction(masks: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Fraction of every patch-grid cell covered by the mask: (N, H, W) bool -> (N, h, w)."""
    n, height, width = masks.shape
    h, w = grid
    if height % h or width % w:
        raise ValueError(f"mask size {height}x{width} is not a multiple of the patch grid {h}x{w}")
    return masks.reshape(n, h, height // h, w, width // w).mean(axis=(2, 4))
