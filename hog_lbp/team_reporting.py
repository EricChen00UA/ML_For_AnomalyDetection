"""Write team-compatible result tables and diagnostic figures."""

from collections import defaultdict
from itertools import islice, zip_longest
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import auc, roc_auc_score, roc_curve

from .reporting import save_csv, save_json


TEST_FIELDS = (
    "extractor", "model", "params", "image_auroc", "pixel_auroc", "threshold", "recall", "fpr",
    "precision", "f1", "accuracy", "fit_seconds", "ms_per_image_scoring", "ms_per_image_total", "memory_mb",
)
TUNING_FIELDS = (
    "model", "param", "value", "image_auroc", "pixel_auroc", "mean_auroc", "fit_seconds", "ms_per_image",
    "memory_mb", "note",
)


def finish_team_figure(figure: Figure, path: Path) -> None:
    """Write a team figure with the shared layout and export resolution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")


def pick_team_examples(types: list[str], n: int, seed: int) -> np.ndarray:
    """Sample each type separately, then place normal images after the defect types."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(types)
    groups = [rng.permutation(np.flatnonzero(labels == kind)) for kind in sorted(set(types))]
    rounds = zip_longest(*groups)
    candidates = (index for batch in rounds for index in batch if index is not None)
    return np.asarray(sorted(islice(candidates, n), key=lambda i: (types[i] == "good", types[i], i)), dtype=np.intp)


def per_defect_rows(extractor: str, name: str, predictions: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in predictions:
        groups[row["defect_type"]].append(row)
    good = groups.get("good", [])
    good_scores = [row["image_score"] for row in good]
    rows = []
    for defect_type, group in sorted(groups.items(), key=lambda pair: (pair[0] == "good", pair[0])):
        is_good = defect_type == "good"
        positive_scores = [row["image_score"] for row in group]
        alarm_rate = sum(row["predicted_anomaly"] for row in group) / len(group)
        area = None
        if not is_good and good:
            area = float(roc_auc_score([0] * len(good) + [1] * len(group), good_scores + positive_scores))
        rows.append({
            "extractor": extractor,
            "model": name,
            "defect_type": defect_type,
            "n_images": len(group),
            "auroc_vs_good": area,
            "recall": None if is_good else alarm_rate,
            "false_alarm_rate": alarm_rate if is_good else None,
        })
    return rows


def make_team_test_row(
    extractor: str, name: str, params: dict, metrics: dict, *,
    fit_seconds: float, scoring_ms: float, total_ms: float, storage_bytes: int,
) -> dict:
    """Translate the evaluator's metrics to the shared test table schema."""
    tp, fp, tn, fn = (metrics[key] for key in ("true_positive", "false_positive", "true_negative", "false_negative"))
    return {
        "extractor": extractor, "model": name, "params": json.dumps(params),
        "image_auroc": metrics["image_auroc"], "pixel_auroc": metrics["pixel_auroc"],
        "threshold": metrics["image_threshold"], "recall": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "fit_seconds": fit_seconds, "ms_per_image_scoring": scoring_ms, "ms_per_image_total": total_ms,
        "memory_mb": storage_bytes / 1e6,
    }


def save_team_roc(path: Path, extractor: str, records: dict, names: list[str]) -> None:
    figure = Figure(figsize=(4.6, 4.4))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    has_curves = False
    for name in names:
        rows = records[name]["predictions"]
        labels = [row["is_anomaly"] for row in rows]
        if len(set(labels)) < 2:
            continue
        scores = [row["image_score"] for row in rows]
        fpr, tpr, _ = roc_curve(labels, scores)
        axis.plot(fpr, tpr, label=f"{name} (AUROC {auc(fpr, tpr):.3f})")
        has_curves = True
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axis.set(
        xlabel="false positive rate",
        ylabel="true positive rate (recall)",
        title=f"Image-level ROC ({extractor} features)",
    )
    if has_curves:
        axis.legend(loc="lower right", fontsize=8)
    finish_team_figure(figure, path)


def _save_score_hist(path: Path, records: dict, names: list[str]) -> None:
    figure = Figure(figsize=(4 * len(names), 3.2))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(names), squeeze=False)[0]
    for axis, name in zip(axes, names, strict=True):
        record = records[name]
        rows = record["predictions"]
        labels = np.asarray([row["is_anomaly"] for row in rows], dtype=bool)
        scores = np.asarray([row["image_score"] for row in rows])
        if scores.size:
            lower, upper = float(scores.min()), float(scores.max())
            bins = np.linspace(lower, upper, 30) if lower < upper else 10
            axis.hist(scores[~labels], bins=bins, alpha=0.6, label="good")
            axis.hist(scores[labels], bins=bins, alpha=0.6, label="defective")
        axis.axvline(record["test_row"]["threshold"], color="black", linestyle="--", linewidth=1, label="threshold")
        axis.set(title=name, xlabel="image anomaly score")
    axes[0].set_ylabel("number of test images")
    axes[0].legend(fontsize=8)
    finish_team_figure(figure, path)


def _save_team_heatmaps(path: Path, examples: list[tuple], threshold: float | None) -> None:
    if not examples:
        return

    lower = min(float(pixels.min()) for _, _, pixels, _ in examples)
    upper = max(float(pixels.max()) for _, _, pixels, _ in examples)
    if lower == upper:
        upper = lower + max(abs(lower) * 1e-6, 1e-6)
    figure = Figure(figsize=(2.1 * len(examples), 6.6))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, len(examples), squeeze=False)
    for column, (rgb, mask, pixels, title) in enumerate(examples):
        image, ground_truth, score_map = axes[:, column]
        image.imshow(rgb)
        image.set_title(title, fontsize=7)
        ground_truth.imshow(mask > 0, cmap="gray", vmin=0, vmax=1)
        score_map.imshow(rgb)
        overlay = score_map.imshow(pixels, cmap="jet", alpha=0.5, vmin=lower, vmax=upper)
        if threshold is not None and pixels.min() < threshold < pixels.max():
            score_map.contour(pixels, levels=[threshold], colors="white", linewidths=0.8)
        for axis in (image, ground_truth, score_map):
            axis.set_axis_off()
    for axis, label in zip(axes[:, 0], ("image", "ground truth", "anomaly map"), strict=True):
        axis.text(-0.06, 0.5, label, transform=axis.transAxes, rotation=90,
                  va="center", ha="right", fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0.025, 0, 0.94, 1))
    scale = figure.add_axes((0.95, 0.18, 0.009, 0.62))
    figure.colorbar(overlay, cax=scale, label="anomaly score")
    figure.savefig(path, dpi=150, bbox_inches="tight")


def save_team_color_diagnostics(
    folder: Path, predictions: list[dict], images: np.ndarray, masks: list[np.ndarray],
    pixel_maps: np.ndarray, page_size: int,
) -> None:
    """Report every official color case after scoring with the frozen threshold."""
    rows, examples = [], []
    for prediction, rgb, mask, pixels in zip(predictions, images, masks, pixel_maps, strict=True):
        if prediction["defect_type"] != "color":
            continue
        mask = np.asarray(mask, dtype=bool)
        inside_max = float(pixels[mask].max()) if mask.any() else None
        outside_max = float(pixels[~mask].max()) if not mask.all() else None
        score, threshold = prediction["image_score"], prediction["threshold"]
        outcome = "TP" if prediction["predicted_anomaly"] else "FN"
        rows.append({
            **prediction, "outcome": outcome, "score_minus_threshold": score - threshold,
            "mask_pixels": int(mask.sum()), "max_score_in_mask": inside_max, "max_score_outside_mask": outside_max,
            "any_global_peak_in_mask": inside_max == float(pixels.max()) if inside_max is not None else None,
        })
        title = f"{Path(prediction['sample_id']).stem}  {outcome}\nscore {score:.2f}"
        examples.append((rgb, mask, pixels, title))
    if rows:
        save_csv(folder / "image_scores.csv", rows)
        columns = min(page_size, 8)
        for start in range(0, len(rows), columns):
            path = folder / f"heatmaps_{start // columns + 1:02d}.png"
            _save_team_heatmaps(path, examples[start:start + columns], rows[start]["threshold"])


def save_team_evaluation(output: Path, extractor: str, records: dict, example_ids: list[str]) -> None:
    """Write team test tables and figures for the available baseline detector families."""
    names = list(records)
    if not names:
        return
    test_folder = output / "test"
    test_rows = [{field: records[name]["test_row"][field] for field in TEST_FIELDS} for name in names]
    save_csv(test_folder / "test_results.csv", test_rows)
    save_csv(output / "summary_test.csv", test_rows)
    save_csv(test_folder / "per_defect.csv", [
        row for name in names for row in per_defect_rows(extractor, name, records[name]["predictions"])
    ])
    save_team_roc(test_folder / "roc_curves.png", extractor, records, names)
    _save_score_hist(test_folder / "score_hist.png", records, names)
    save_test_heatmaps(test_folder, records, example_ids)


def save_test_heatmaps(test_folder: Path, records: dict, example_ids: list[str]) -> None:
    """Display the same example IDs for each frozen model with its own score scale."""
    for name, record in records.items():
        predictions = {row["sample_id"]: row for row in record["predictions"]}
        threshold = record["test_row"]["threshold"]
        examples = []
        for sample_id in example_ids:
            row = predictions[sample_id]
            score = row["image_score"]
            title = f"{row['defect_type']}\nscore {score:.2f}"
            if score > threshold:
                title += " ALARM"
            examples.append((*record["examples"][sample_id], title))
        _save_team_heatmaps(test_folder / f"heatmaps_{name}.png", examples, threshold)


def _save_tuning_plot(path: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"]].append(row)
    names = list(groups)
    if not names:
        return
    figure = Figure(figsize=(4 * len(names), 3.4))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(names), squeeze=False)[0]
    series = (("image_auroc", "o-"), ("pixel_auroc", "s-"), ("mean_auroc", "k^--"))
    for axis, name in zip(axes, names, strict=True):
        candidates = groups[name]
        values = [str(row["value"]) for row in candidates]
        positions = np.arange(len(candidates))
        for metric, marker in series:
            axis.plot(positions, [row[metric] for row in candidates], marker, label=metric.replace("_", " "))
        angle = 55 if len(values) > 5 else 0
        axis.set_xticks(positions, values, rotation=angle, ha="right" if angle else "center", fontsize=8)
        axis.set(title=name, xlabel=candidates[0]["param"])
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("validation AUROC")
    axes[0].legend(fontsize=8)
    finish_team_figure(figure, path)


def save_team_tuning(output: Path, rows: list[dict], best: dict, figures: dict[str, list[tuple]]) -> None:
    """Write team-format tuning tables and validation anomaly map grids."""
    ordered = [{field: row.get(field) for field in TUNING_FIELDS} for row in rows]
    save_csv(output / "tuning.csv", ordered)
    save_json(output / "best_params.json", best)
    _save_tuning_plot(output / "tuning.png", ordered)
    for name, examples in figures.items():
        choice = best.get(name)
        threshold = choice.get("threshold") if isinstance(choice, dict) else None
        _save_team_heatmaps(output / f"val_heatmaps_{name}.png", examples, threshold)


def save_team_data_previews(folder: Path, examples: list[tuple], synthetic: list[tuple]) -> None:
    """Save dataset previews and paired normal and synthetic images with mask contours."""
    if examples:
        columns = 6
        rows = (len(examples) + columns - 1) // columns
        figure = Figure(figsize=(2.1 * columns, 2.3 * rows))
        FigureCanvasAgg(figure)
        axes = figure.subplots(rows, columns, squeeze=False).ravel()
        for axis in axes:
            axis.set_axis_off()
        for axis, (rgb, mask, title) in zip(axes, examples):
            axis.imshow(rgb)
            axis.set_title(title, fontsize=8)
            if mask is not None and np.any(mask > 0) and np.any(mask == 0):
                axis.contour(mask > 0, levels=[0.5], colors="red", linewidths=0.8)
        finish_team_figure(figure, folder / "dataset_examples.png")

    if synthetic:
        columns = min(6, len(synthetic))
        rows = 2 * ((len(synthetic) + columns - 1) // columns)
        figure = Figure(figsize=(2.1 * columns, 2.3 * rows))
        FigureCanvasAgg(figure)
        axes = figure.subplots(rows, columns, squeeze=False)
        for axis in axes.ravel():
            axis.set_axis_off()
        for index, (normal_rgb, synthetic_rgb, mask) in enumerate(synthetic):
            row, column = divmod(index, columns)
            normal_axis, synthetic_axis = axes[2 * row:2 * row + 2, column]
            normal_axis.imshow(normal_rgb)
            normal_axis.set_title("validation (normal)", fontsize=8)
            synthetic_axis.imshow(synthetic_rgb)
            synthetic_axis.set_title("synthetic anomaly", fontsize=8)
            if np.any(mask > 0) and np.any(mask == 0):
                synthetic_axis.contour(mask > 0, levels=[0.5], colors="red", linewidths=0.8)
        finish_team_figure(figure, folder / "synthetic_examples.png")
