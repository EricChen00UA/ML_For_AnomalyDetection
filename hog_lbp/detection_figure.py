"""Plot official image decisions by defect type at each frozen validation threshold."""

from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .color_features import DESCRIPTORS
from .reporting import save_csv


MODEL_LABELS = {"pca": "PCA", "kmeans": "k-means", "knn_full": "k-NN (full)",
                "one_class_svm": "One-Class SVM", "gmm": "GMM"}


def save_detection_figure(path: Path, results: dict, selection: dict[str, str], samples: list,
                          category: str, *, show_selected_features: bool) -> None:
    """Use image decisions, actual group sizes and the same row order in both panels."""
    totals = Counter(s.defect_type for s in samples if s.label)
    kinds = sorted(totals)
    positive_count = sum(totals.values())
    normal_count = len(samples) - positive_count
    models = list(selection)
    counts, rows = [], []
    for name, feature in selection.items():
        record = results[feature][name]
        predictions = record["predictions"]
        hits = Counter(p["defect_type"] for p in predictions if p["is_anomaly"] and p["predicted_anomaly"])
        detected = sum(hits.values())
        false_alarms = sum(p["predicted_anomaly"] for p in predictions if not p["is_anomaly"])
        counts.append([hits[kind] for kind in kinds] + [detected])
        rows.append({"model": name, "feature_set": feature, "threshold": record["test_row"]["threshold"],
                     **{k: f"{hits[k]}/{totals[k]}" for k in kinds},
                     "detected": detected, "defective_images": positive_count, "missed_defects": positive_count - detected,
                     "false_alarms": false_alarms, "normal_images": normal_count})
    save_csv(path.with_suffix(".csv"), rows)

    denominators = np.asarray([totals[kind] for kind in kinds] + [positive_count])
    rates = np.asarray(counts) / np.maximum(denominators, 1)
    row_labels = [MODEL_LABELS.get(name, name) for name in models]
    if show_selected_features:
        row_labels = [f"{label}\n{DESCRIPTORS[selection[name]].label}" for name, label in zip(models, row_labels)]
    caption = ("Descriptor selected per model by mean image and pixel AUROC on validation" if show_selected_features
               else DESCRIPTORS[next(iter(selection.values()))].label + " for every model")
    figure = Figure(figsize=(max(12.9, 8 + 0.9 * len(kinds)), max(5.6, 2.6 + 0.58 * len(models))),
                    facecolor="white")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(1, 2, left=0.185, right=0.976, bottom=0.19, top=0.695,
                               width_ratios=(max(5, len(kinds) + 1), 3.55), wspace=0.08)
    matrix, bars = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])
    ink, muted = "#172b42", "#45596d"
    title = f"{category.replace('_', ' ').capitalize()} test set"
    figure.text(0.027, 0.943, title + "   |   Handcrafted defect detection",
                fontsize=18, color=ink, weight="bold", va="top")
    figure.text(0.028, 0.873, caption, fontsize=11, color=muted)
    for axis, label in ((matrix, "A. Defective images detected"), (bars, "B. Misses and false alarms")):
        figure.text(axis.get_position().x0, 0.803, label, color=ink, fontsize=12, weight="bold")

    matrix.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto", interpolation="nearest")
    columns = kinds + ["Total"]
    matrix.set_xticks(range(len(columns)), [f"{label}\n(n={n})" for label, n in zip(columns, denominators)])
    matrix.xaxis.tick_top()
    matrix.set_yticks(range(len(models)), row_labels)
    matrix.tick_params(length=0, colors=ink, labelsize=10, pad=4)
    matrix.vlines(np.arange(0.5, len(columns) - 0.5), -0.5, len(models) - 0.5, colors="white", linewidth=2.5)
    matrix.hlines(np.arange(0.5, len(models) - 0.5), -0.5, len(columns) - 0.5, colors="white", linewidth=2.5)
    for (i, j), rate in np.ndenumerate(rates):
        matrix.text(j, i, f"{counts[i][j]}/{denominators[j]}", va="center", ha="center", fontsize=11,
                    weight="bold" if j == len(kinds) else "normal", color="white" if rate >= 0.62 else ink)
    for spine in matrix.spines.values():
        spine.set_visible(False)

    positions = np.arange(len(models))
    largest = max(1, max(max(r["missed_defects"], r["false_alarms"]) for r in rows))
    for field, offset, color, label in (("missed_defects", -0.16, "#3074af", f"Missed defects (of {positive_count})"),
                                        ("false_alarms", 0.16, "#d67630", f"False alarms (of {normal_count})")):
        values = [r[field] for r in rows]
        bars.barh(positions + offset, values, height=0.27, color=color, label=label)
        for y, value in zip(positions + offset, values):
            bars.text(value + largest * 0.018, y, str(value), va="center", fontsize=9, color=ink)
    bars.set(xlim=(0, largest * 1.13 + 0.4), ylim=matrix.get_ylim(), yticks=[], xlabel="Number of images")
    bars.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    bars.grid(axis="x", color="#dce3ea", linewidth=0.8)
    bars.set_axisbelow(True)
    bars.spines[["right", "top", "left"]].set_visible(False)
    bars.spines["bottom"].set_color("#a5b3c0")
    bars.tick_params(axis="x", colors=muted)
    bars.legend(loc="lower left", bbox_to_anchor=(0, 1.018), frameon=False, borderaxespad=0,
                fontsize=8.2, ncol=2, columnspacing=1.1, handlelength=1.2)
    figure.text(0.028, 0.048,
                "Model settings selected on validation images. Alarm thresholds calibrated on normal validation images before testing.",
                fontsize=9.3, color=muted)
    figure.savefig(path, dpi=170)
