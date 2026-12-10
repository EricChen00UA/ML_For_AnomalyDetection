"""Compare frozen feature/model pairs on the same ordered official test images."""

from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

from .color_features import DESCRIPTORS
from .data import Sample
from .detection_figure import save_detection_figure
from .features import feature_dimension
from .reporting import save_csv
from .team_reporting import finish_team_figure, per_defect_rows


def _roc_by_model(path: Path, results: dict, models: list[str]) -> None:
    """Give each detector one panel and each feature set one consistently colored curve."""
    figure = Figure(figsize=(4.2 * len(models), 4))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(models), squeeze=False, sharex=True, sharey=True)[0]
    for axis, name in zip(axes, models, strict=True):
        for feature, records in results.items():
            record = records[name]
            predictions = record["predictions"]
            fpr, tpr, _ = roc_curve([r["is_anomaly"] for r in predictions], [r["image_score"] for r in predictions])
            area = record["test_row"]["image_auroc"]
            axis.plot(fpr, tpr, label=f"{DESCRIPTORS[feature].label} ({area:.3f})")
        axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        axis.set(xlabel="false positive rate", title=name)
        axis.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("true positive rate (recall)")
    figure.suptitle("Image-level ROC on the official test set")
    finish_team_figure(figure, path)


def _metric_matrices(path: Path, rows: list[dict], features: list[str], models: list[str]) -> None:
    """Display the actual test metrics on a shared 0-1 scale for each feature/model pair."""
    indexed = {(row["extractor"], row["model"]): row for row in rows}
    recall_metric = ("color_recall", "Color defect recall") if any(
        row["color_images"] for row in rows
    ) else ("recall", "Image recall")
    panels = (("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"),
              recall_metric, ("fpr", "False-positive rate (lower is better)"))
    figure = Figure(figsize=(max(8.6, 2 * len(models)), 6.5))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    display_names = {"knn_full": "Full kNN", "one_class_svm": "OCSVM"}
    for axis, (metric, title) in zip(axes.ravel(), panels, strict=True):
        values = np.array([[indexed[feature, model][metric] for model in models] for feature in features], dtype=float)
        axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(models)), [display_names.get(model, model) for model in models])
        axis.set_yticks(range(len(features)), [DESCRIPTORS[feature].label for feature in features], fontsize=8)
        axis.set_title(title, fontsize=10)
        for (i, j), value in np.ndenumerate(values):
            axis.text(j, i, f"{value:.3f}" if np.isfinite(value) else "n/a",
                      ha="center", va="center", color="white" if value > 0.6 else "black")
    finish_team_figure(figure, path)


def comparison_rows(results: dict, models: list[str], samples: list[Sample]) -> tuple[list[dict], list[dict]]:
    """Align each prediction to the official manifest before comparing any models or banks."""
    expected = [(s.sample_id, s.label, s.defect_type) for s in samples]
    summary, defects = [], []
    for feature, records in results.items():
        if set(records) != set(models):
            raise ValueError(f"Missing or unexpected model results for {feature}.")
        for name in models:
            record = records[name]
            predictions = record["predictions"]
            if [(r["sample_id"], r["is_anomaly"], r["defect_type"]) for r in predictions] != expected:
                raise ValueError(f"Test sample IDs, labels or defect types differ for {feature}/{name}.")
            alarms = Counter(r["defect_type"] for r in predictions if r["predicted_anomaly"])
            by_kind = per_defect_rows(feature, name, predictions)
            for row in by_kind:
                defects.append({**row, "flagged_images": alarms[row["defect_type"]],
                                "unflagged_images": row["n_images"] - alarms[row["defect_type"]]})
            color = next((row for row in by_kind if row["defect_type"] == "color"), None)
            metrics = record["metrics"]
            summary.append({
                **record["test_row"], "feature_dimension": feature_dimension(feature),
                **{key: metrics[key] for key in ("image_average_precision", "pixel_average_precision",
                   "true_positive", "false_negative", "false_positive", "true_negative")},
                "color_images": color["n_images"] if color else 0,
                "color_true_positive": alarms["color"],
                "color_false_negative": color["n_images"] - alarms["color"] if color else 0,
                "color_recall": color["recall"] if color else None,
                "color_auroc_vs_good": color["auroc_vs_good"] if color else None,
            })
    return summary, defects


def select_feature_per_model(output: Path, frozen: dict) -> dict[str, str]:
    """Freeze each detector's descriptor using validation alone, with feature order breaking ties."""
    winners, rows = {}, []
    models = next(iter(frozen.values()))[0]
    for model in models:
        feature = max(frozen, key=lambda f: frozen[f][0][model].mean_auroc)
        choice = frozen[feature][0][model]
        winners[model] = feature
        rows.append({"model": model, "feature_set": feature, "validation_image_auroc": choice.image_auroc,
                     "validation_pixel_auroc": choice.pixel_auroc, "validation_mean_auroc": choice.mean_auroc,
                     "threshold": choice.threshold})
    save_csv(output / "validation_best_features.csv", rows)
    return winners


def save_feature_comparison(output: Path, results: dict, models: list[str], samples: list[Sample],
                            category: str, selected_features: dict[str, str]) -> None:
    """Write the joint feature-by-model test tables and figures."""
    summary, defects = comparison_rows(results, models, samples)
    save_csv(output / "summary_test.csv", summary)
    save_csv(output / "per_defect.csv", defects)
    _roc_by_model(output / "roc_by_model.png", results, models)
    _metric_matrices(output / "feature_comparison.png", summary, list(results), models)
    common = "hog_lbp_hsv" if "hog_lbp_hsv" in results else next(iter(results))
    save_detection_figure(output / f"detections_{common}.png", results, dict.fromkeys(models, common),
                          samples, category, show_selected_features=False)
    save_detection_figure(output / "detections_validation_best.png", results, selected_features, samples, category,
                          show_selected_features=True)
