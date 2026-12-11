"""Extract the grayscale HOG and LBP blocks and append the selected cell color statistics."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import map_coordinates

from .color_features import DESCRIPTORS, cell_color_statistics
from .preprocessing import CROP

CELL = 8
GRID = CROP // CELL
HOG_DIM = 81
LBP_DIM = 90
FEATURE_DIM = HOG_DIM + LBP_DIM


def feature_dimension(feature_set: str) -> int:
    """Return the number of features per grid cell for the selected descriptor."""
    if feature_set not in DESCRIPTORS:
        raise ValueError(f"Unknown feature set {feature_set!r}. Choose from {', '.join(DESCRIPTORS)}.")
    return FEATURE_DIM + len(DESCRIPTORS[feature_set].feature_names)


def _cell_histogram(codes: np.ndarray, weights: np.ndarray, bins: int) -> np.ndarray:
    """Compute a weighted histogram for each 8 x 8 pixel cell."""
    height, width = codes.shape
    if height % CELL or width % CELL:
        raise ValueError("Image height and width must be multiples of 8 to compute cell histograms.")
    cell_ids = (np.arange(height)[:, None] // CELL) * (width // CELL) + np.arange(width)[None, :] // CELL
    indices = cell_ids * bins + codes
    hist = np.bincount(
        indices.ravel(), weights=weights.ravel(),
        minlength=(height // CELL) * (width // CELL) * bins,
    )
    return hist.reshape(height // CELL, width // CELL, bins).astype(np.float32)


def _contexts(hist: np.ndarray) -> np.ndarray:
    """Concatenate the histograms from each 3 x 3 neighborhood into one vector."""
    windows = sliding_window_view(hist, (3, 3), axis=(0, 1))
    return windows.transpose(0, 1, 3, 4, 2).reshape(windows.shape[0], windows.shape[1], -1)


def hog_features(gray_standardized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bin unsigned gradients into nine orientations and apply L2-Hys normalization to 3 x 3 cell blocks."""
    padded = np.pad(gray_standardized, CELL, mode="reflect")
    dy = np.zeros_like(padded)
    dx = np.zeros_like(padded)
    dy[1:-1] = padded[2:] - padded[:-2]
    dx[:, 1:-1] = padded[:, 2:] - padded[:, :-2]
    magnitude = np.hypot(dx, dy)
    angle = np.mod(np.rad2deg(np.arctan2(dy, dx)), 180.0)
    codes = np.minimum((angle / 20.0).astype(np.int32), 8)
    hist = _cell_histogram(codes, magnitude, 9)
    blocks = _contexts(hist)
    blocks /= np.sqrt(np.square(blocks).sum(axis=-1, keepdims=True) + 1e-10)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt(np.square(blocks).sum(axis=-1, keepdims=True) + 1e-10)
    return blocks.astype(np.float32), hist[1:-1, 1:-1]


def uniform_lbp(gray: np.ndarray) -> np.ndarray:
    """Sample eight points at radius 1. Count set bits for uniform patterns and use code 9 for all others."""
    values = gray.astype(np.float64)
    yy, xx = np.indices(values.shape, dtype=np.float64)
    samples = []
    for index in range(8):
        angle = 2 * np.pi * index / 8
        neighbor = map_coordinates(
            values, [yy - np.sin(angle), xx + np.cos(angle)],
            order=1, mode="reflect", prefilter=False,
        )
        samples.append(neighbor >= values - 1e-7)
    bits = np.stack(samples, axis=-1)
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=-1), axis=-1)
    return np.where(transitions <= 2, bits.sum(axis=-1), 9).astype(np.uint8)


def lbp_features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build 10-bin LBP cell histograms and L2-normalize the vectors from 3 x 3 cell blocks."""
    codes = uniform_lbp(gray)
    hist = _cell_histogram(codes, np.ones_like(codes, dtype=np.float32), 10)
    hist /= CELL * CELL
    blocks = _contexts(np.pad(hist, ((1, 1), (1, 1), (0, 0)), mode="reflect"))
    blocks /= np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), 1e-8)
    return blocks.astype(np.float32), codes


def extract_features(
    gray: np.ndarray, gray_standardized: np.ndarray, *, color_rgb: np.ndarray | None = None,
    feature_set: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Keep the first 171 features identical across descriptors. Legacy RGB-only calls select Lab."""
    if feature_set is None:
        feature_set = "hog_lbp" if color_rgb is None else "hog_lbp_lab"
    dimension = feature_dimension(feature_set)
    descriptor = DESCRIPTORS[feature_set]
    if gray.shape != (CROP, CROP) or gray_standardized.shape != gray.shape:
        raise ValueError(f"Local feature extraction requires {CROP} x {CROP} grayscale images.")
    if descriptor.convert is not None and (
        color_rgb is None or color_rgb.shape != (*gray.shape, 3) or color_rgb.dtype != np.uint8
    ):
        raise ValueError(f"{descriptor.label} requires a matching {CROP} x {CROP} uint8 RGB image.")

    hog, hist = hog_features(gray_standardized)
    lbp, codes = lbp_features(gray)
    channels = [hog, lbp]
    if descriptor.convert is not None:
        channels.append(cell_color_statistics(color_rgb, descriptor, CELL))
    features = np.concatenate(channels, axis=-1)
    if features.shape != (GRID, GRID, dimension) or not np.isfinite(features).all():
        raise ValueError("The local feature map has an unexpected shape or contains non-finite values.")
    return features, {"hog_cell_histograms": hist, "lbp_codes": codes}
