"""Handcrafted patch features: the baseline for RQ2 (CNN features vs handcrafted features).
手工特徵：不用任何神經網路，直接用公式算出每個 8x8 小格子 (cell) 的
邊緣方向 (HOG-style)、局部紋理 (LBP) 與顏色統計，用來和 CNN 特徵比較。

Per 8x8 cell (25 numbers):
     9  HOG-style histogram: how much edge strength points in each of 9 directions (0-180 deg)
    10  uniform LBP histogram: how often each of 10 local texture patterns appears
     6  mean and standard deviation of R, G and B
Neighbourhood context: the 3x3 average of the surrounding cells is appended -> 50 numbers.
A 224x224 image gives the same 28x28 grid as ResNet-18 layer2, so every later step is shared.
The numbers have very different scales, so step 2 z-scores them with the training statistics.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import local_binary_pattern
from tqdm import tqdm

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _cell_histogram(bins: np.ndarray, weights: np.ndarray | None, cell: int, n_bins: int) -> np.ndarray:
    """Histogram of the integer map `bins` (H, W) inside every cell -> (H/cell, W/cell, n_bins),
    divided by the number of pixels in a cell."""
    h, w = bins.shape
    gh, gw = h // cell, w // cell
    cell_id = (np.arange(h)[:, None] // cell) * gw + (np.arange(w)[None, :] // cell)
    flat = (cell_id * n_bins + bins).ravel()
    hist = np.bincount(flat, weights=None if weights is None else weights.ravel(),
                       minlength=gh * gw * n_bins)
    return hist.reshape(gh, gw, n_bins) / (cell * cell)


def _cell_mean_std(channel: np.ndarray, cell: int):
    h, w = channel.shape
    blocks = channel.reshape(h // cell, cell, w // cell, cell)
    return blocks.mean(axis=(1, 3)), blocks.std(axis=(1, 3))


class HandcraftedExtractor:
    name = "handcrafted"

    def __init__(self, cell_size=8, hog_bins=9, lbp_points=8, lbp_radius=1, neighborhood=3):
        self.cell = int(cell_size)
        self.hog_bins = int(hog_bins)
        self.lbp_points = int(lbp_points)
        self.lbp_radius = float(lbp_radius)
        self.neighborhood = int(neighborhood)

    def cell_features(self, image: np.ndarray) -> np.ndarray:
        """uint8 image (H, W, 3) -> (H/cell, W/cell, 25) features of every cell."""
        cell = self.cell
        h, w = (image.shape[0] // cell) * cell, (image.shape[1] // cell) * cell
        rgb = image[:h, :w].astype(np.float32) / 255.0
        gray = rgb @ GRAY_WEIGHTS

        # 1) HOG-style: Sobel gradients -> edge strength (magnitude) and direction (0-180 deg);
        #    every pixel adds its edge strength to the bin of its direction.
        gx, gy = ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0)
        magnitude = np.hypot(gx, gy)
        angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0
        direction_bin = np.minimum((angle * self.hog_bins / 180.0).astype(np.int64), self.hog_bins - 1)
        hog = _cell_histogram(direction_bin, magnitude, cell, self.hog_bins)

        # 2) LBP: every pixel is compared with 8 neighbours on a circle -> one texture code.
        #    "uniform" keeps the 9 rotation-invariant uniform patterns + 1 "other" code = P + 2 codes.
        codes = local_binary_pattern(np.round(gray * 255).astype(np.uint8), self.lbp_points,
                                     self.lbp_radius, method="uniform").astype(np.int64)
        lbp = _cell_histogram(codes, None, cell, self.lbp_points + 2)

        # 3) Colour: mean and standard deviation of every channel.
        stats = [_cell_mean_std(rgb[..., c], cell) for c in range(3)]
        color = np.stack([m for m, _ in stats] + [s for _, s in stats], axis=-1)

        return np.concatenate([hog, lbp, color], axis=-1).astype(np.float32)

    def extract(self, images: np.ndarray, desc: str = "features") -> np.ndarray:
        """uint8 images (N, H, W, 3) -> float32 patch features (N, H/8, W/8, 50)."""
        out = []
        for image in tqdm(images, desc=desc, leave=False):
            cells = self.cell_features(image)
            if self.neighborhood > 1:  # append the 3x3 neighbourhood average (context)
                context = ndimage.uniform_filter(cells, size=(self.neighborhood, self.neighborhood, 1),
                                                 mode="nearest")
                cells = np.concatenate([cells, context], axis=-1)
            out.append(cells)
        return np.stack(out)
