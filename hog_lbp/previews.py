"""Save representative preprocessing, local feature, and synthetic defect previews for inspection."""

import hashlib
from pathlib import Path
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from .features import CELL


def _sample_directory(folder: Path, sample_id: str) -> Path:
    """Create a portable directory name and distinguish sample IDs that sanitize to the same name."""
    readable = re.sub(r"[^a-zA-Z0-9_.-]+", "_", sample_id)[:60].strip("._-")
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:10]
    directory = folder / f"sample_{readable}_{digest}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _hog_segments(histograms: np.ndarray) -> LineCollection:
    """Draw unsigned gradient segments at bin centers with opacity based on gradient strength."""
    strength = histograms / max(float(histograms.max()), 1e-8)
    rows, columns, bins = np.nonzero(strength > 0.04)
    centers = (np.column_stack((columns, rows)) + 0.5) * CELL - 0.5
    direction = (bins + 0.5) * np.pi / histograms.shape[-1]
    offset = CELL * 0.375 * np.column_stack((np.cos(direction), np.sin(direction)))
    segments = np.stack((centers - offset, centers + offset), axis=1)
    colors = np.zeros((len(segments), 4))
    colors[:, :3] = (1.0, 0.85, 0.15)
    colors[:, 3] = np.minimum(1.0, strength[rows, columns, bins] * 2)
    return LineCollection(segments, colors=colors, linewidths=0.7)


def save_preprocessing_preview(
    folder: Path,
    sample_id: str,
    rgb: np.ndarray,
    gray: np.ndarray,
    standardized: np.ndarray,
    feature_details: dict,
) -> None:
    """Show the cropped RGB and grayscale images, standardized grayscale, and aligned HOG and LBP features."""
    directory = _sample_directory(folder, sample_id)
    figure = Figure(figsize=(16, 3.5), layout="constrained")
    FigureCanvasAgg(figure)
    rgb_axis, gray_axis, standardized_axis, hog_axis, lbp_axis = figure.subplots(1, 5)

    rgb_axis.imshow(rgb)
    rgb_axis.set_title("Resized and cropped RGB")
    gray_axis.imshow(gray, cmap="gray", vmin=0, vmax=255)
    gray_axis.set_title("Grayscale")
    limit = max(float(np.abs(standardized).max()), 1e-8)
    normalized_image = standardized_axis.imshow(standardized, cmap="coolwarm", vmin=-limit, vmax=limit)
    standardized_axis.set_title("Training-standardized gray")
    figure.colorbar(normalized_image, ax=standardized_axis, shrink=0.75, label="z-score")

    hog_axis.imshow(gray, cmap="gray", vmin=0, vmax=255)
    hog_axis.add_collection(_hog_segments(feature_details["hog_cell_histograms"]), autolim=False)
    hog_axis.set_title("HOG gradient directions")
    lbp_image = lbp_axis.imshow(feature_details["lbp_codes"], cmap="viridis", vmin=0, vmax=9)
    lbp_axis.set_title("Uniform LBP codes")
    figure.colorbar(lbp_image, ax=lbp_axis, shrink=0.75, ticks=(0, 3, 6, 9))
    for axis in (rgb_axis, gray_axis, standardized_axis, hog_axis, lbp_axis):
        axis.set_axis_off()
    figure.savefig(directory / "preprocessing.png", dpi=150)


def save_synthetic_preview(
    folder: Path, sample_id: str, normal: np.ndarray, synthetic: np.ndarray, mask: np.ndarray
) -> None:
    """Save full-resolution normal and synthetic images, the binary mask, and a four-panel comparison."""
    directory = _sample_directory(folder, sample_id)
    mask_image = (np.asarray(mask, dtype=bool) * np.uint8(255)).astype(np.uint8, copy=False)
    Image.fromarray(normal).save(directory / "normal.png")
    Image.fromarray(synthetic).save(directory / "synthetic.png")
    Image.fromarray(mask_image).save(directory / "mask.png")

    figure = Figure(figsize=(12, 3.3), layout="constrained")
    FigureCanvasAgg(figure)
    normal_axis, synthetic_axis, mask_axis, overlay_axis = figure.subplots(1, 4)
    normal_axis.imshow(normal)
    normal_axis.set_title("Normal validation image")
    synthetic_axis.imshow(synthetic)
    synthetic_axis.set_title("Synthetic defect")
    mask_axis.imshow(mask_image, cmap="gray", vmin=0, vmax=255)
    mask_axis.set_title("Binary mask")
    overlay_axis.imshow(synthetic)
    overlay = np.empty((*mask_image.shape, 4), dtype=np.float32)
    overlay[..., :3] = (1.0, 0.25, 0.1)
    overlay[..., 3] = (mask_image > 0) * 0.45
    overlay_axis.imshow(overlay)
    overlay_axis.set_title("Mask overlay")
    for axis in (normal_axis, synthetic_axis, mask_axis, overlay_axis):
        axis.set_axis_off()
    figure.savefig(directory / "cutpaste.png", dpi=150)
