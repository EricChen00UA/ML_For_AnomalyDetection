"""Save evaluation tables, ROC curves, PCA variance plots, and anomaly score overlays."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import auc, roc_curve


def save_json(path: Path, value) -> None:
    """Save UTF-8 JSON with null for undefined metrics."""
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def save_csv(path: Path, rows: list[dict]) -> None:
    """Use the first row's field order for the CSV header and data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_patch_scoremaps(path: Path, sample_ids: list[str], patch_maps: list[np.ndarray]) -> None:
    """Save Unicode sample IDs and float32 patch grids in the same order without pickles."""
    if not patch_maps or len(sample_ids) != len(patch_maps):
        raise ValueError("Patch score export requires one nonempty set of maps and matching sample IDs.")
    scores = np.stack(patch_maps, dtype=np.float32)
    if scores.ndim != 3 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Patch score maps must be nonempty, equally sized 2D arrays of finite scores.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, sample_ids=np.asarray(sample_ids, dtype=np.str_), patch_scores=scores)


def save_heatmap(
    path: Path, rgb: np.ndarray, pixel_scores: np.ndarray, mask: np.ndarray, vmax: float
) -> None:
    """Show the crop, mask, heatmap, and overlay with a caller-specified score limit."""
    if not np.isfinite(vmax) or vmax < 0:
        raise ValueError("The heatmap scale limit must be finite and nonnegative.")
    # Keep the display range nonzero even when all scores are zero.
    upper = float(vmax) if vmax > 0 else 1.0
    figure = Figure(figsize=(12, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    original, truth, heatmap, overlay = figure.subplots(1, 4)
    original.imshow(rgb)
    original.set_title("Cropped image")
    truth.imshow(np.asarray(mask) > 0, cmap="gray", vmin=0, vmax=1)
    truth.set_title("Ground-truth mask")
    colored = heatmap.imshow(pixel_scores, cmap="inferno", vmin=0, vmax=upper)
    heatmap.set_title("Anomaly score")
    overlay.imshow(rgb)
    overlay.imshow(pixel_scores, cmap="inferno", vmin=0, vmax=upper, alpha=0.55)
    overlay.set_title("Overlay")
    for axis in (original, truth, heatmap, overlay):
        axis.set_axis_off()
    figure.colorbar(colored, ax=[heatmap, overlay], shrink=0.75, label="Anomaly score", extend="max")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)


def save_image_roc(path: Path, rows: list[dict]) -> None:
    """Plot the image-level ROC when the test set contains both image classes."""
    labels = [row["is_anomaly"] for row in rows]
    if len(set(labels)) < 2:
        return
    scores = [row["image_score"] for row in rows]
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    _save_roc(path, false_positive_rate, true_positive_rate, "Image-level ROC")


def save_pixel_roc(path: Path, curve: tuple[np.ndarray, np.ndarray] | None) -> None:
    """Plot the pooled test-pixel ROC when both pixel classes are present."""
    if curve is not None:
        false_positive_rate, true_positive_rate = curve
        _save_roc(path, false_positive_rate, true_positive_rate, "Pixel-level ROC")


def _save_roc(path: Path, false_positive_rate: np.ndarray, true_positive_rate: np.ndarray, title: str) -> None:
    """Plot an image- or pixel-level ROC using the same axis limits."""
    area = auc(false_positive_rate, true_positive_rate)
    figure = Figure(figsize=(5.4, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(false_positive_rate, true_positive_rate, label=f"AUROC = {area:.4f}")
    axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False-positive rate",
             ylabel="True-positive rate", title=title)
    axis.legend(loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)


def save_pca_diagnostics(folder: Path, ratios: np.ndarray, dimension: int) -> None:
    """Save the shared PCA's explained variance per component and mark the projection dimension."""
    ratios = np.asarray(ratios, dtype=np.float64)
    if ratios.ndim != 1 or not 1 <= dimension <= len(ratios) or not np.isfinite(ratios).all():
        raise ValueError("PCA explained variance must be a finite 1D array containing the marked components.")
    cumulative = np.cumsum(ratios)
    save_csv(folder / "pca_explained_variance.csv", [
        {
            "component": component,
            "explained_variance_ratio": float(ratio),
            "cumulative_explained_variance_ratio": float(total),
            "retained_in_public_projection": int(component <= dimension),
        }
        for component, (ratio, total) in enumerate(zip(ratios, cumulative, strict=True), 1)
    ])

    figure = Figure(figsize=(6.5, 4.3), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(np.arange(1, len(ratios) + 1), cumulative * 100, color="tab:blue")
    axis.axvline(dimension, color="tab:red", linestyle="--",
                 label=f"{dimension} PCs: {cumulative[dimension - 1]:.1%} explained")
    axis.axhline(95, color="gray", linestyle=":", linewidth=1, label="95% reference")
    axis.set(xlabel="Number of principal components", ylabel="Cumulative explained variance (%)",
             title="Public PCA fitted on normal training patches", ylim=(0, 101))
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")
    figure.savefig(folder / "pca_cumulative_variance.png", dpi=150)
