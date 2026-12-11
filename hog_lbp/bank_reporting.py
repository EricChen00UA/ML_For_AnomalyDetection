"""Compare predictive performance, elapsed time and resource use against the same full HSV bank."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .data import Sample
from .reporting import save_csv
from .team_banks import BANK_FEATURE, PRIMARY_BANKS
from .team_comparison import comparison_rows
from .team_reporting import finish_team_figure, save_team_roc


def _cost_figure(path: Path, rows: list[dict]) -> None:
    figure = Figure(figsize=(11, 7.5))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    x = np.arange(len(rows))
    labels = ("Full", "Random", "Coreset", "GA", "NSGA-II")
    panels = (
        ("Official test performance", "score", (("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"),
                                                ("recall", "Recall"), ("fpr", "FPR"))),
        ("Model and process memory", "MB (log scale)", (("memory_mb", "Model arrays"),
                                                        ("inference_peak_rss_mb", "Peak process RSS"))),
        ("Inference latency", "ms/image (log scale)", (("ms_per_image_scoring", "Scoring only"),
                                                      ("test_image_to_score_ms", "Image to score"))),
        ("Bank setup", "seconds (log scale)", (("fit_seconds", "Build and search"),
                                              ("validation_selection_seconds", "Full-map validation"))),
    )
    for i, (axis, (title, unit, series)) in enumerate(zip(axes.flat, panels, strict=True)):
        for field, label in series:
            axis.plot(x, [row[field] for row in rows], marker="o", label=label)
        if i:
            axis.set_yscale("log")
        else:
            axis.set_ylim(-0.03, 1.04)
        axis.set(title=title, ylabel=unit)
        axis.set_xticks(x, labels)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("HOG + LBP + HSV kNN memory banks")
    finish_team_figure(figure, path)


def save_bank_comparison(folder: Path, records: dict, samples: list[Sample]) -> None:
    """Keep five primary rows and place additional equal-size controls in their own table."""
    primary = {name: records[name] for name in PRIMARY_BANKS}
    extra = {name: record for name, record in records.items() if name not in primary}
    rows, defects = comparison_rows({BANK_FEATURE: {**primary, **extra}}, [*primary, *extra], samples)
    full = rows[0]
    reference_alarms = np.array([p["predicted_anomaly"] for p in primary["knn_full"]["predictions"]], dtype=bool)
    defects_mask = np.array([s.label for s in samples], dtype=bool)
    for row in rows:
        name = row["model"]
        alarms = np.array([p["predicted_anomaly"] for p in records[name]["predictions"]], dtype=bool)
        row.update({
            "compression_factor": full["bank_vectors"] / row["bank_vectors"],
            "scoring_speedup_vs_full": full["ms_per_image_scoring"] / row["ms_per_image_scoring"],
            "delta_image_auroc_vs_full": row["image_auroc"] - full["image_auroc"],
            "delta_pixel_auroc_vs_full": row["pixel_auroc"] - full["pixel_auroc"] if full["pixel_auroc"] is not None else None,
            "delta_recall_vs_full": row["recall"] - full["recall"],
            "delta_fpr_vs_full": row["fpr"] - full["fpr"],
            "new_defect_detections_vs_full": int(np.count_nonzero(defects_mask & alarms & ~reference_alarms)),
            "lost_defect_detections_vs_full": int(np.count_nonzero(defects_mask & ~alarms & reference_alarms)),
            "new_false_alarms_vs_full": int(np.count_nonzero(~defects_mask & alarms & ~reference_alarms)),
            "resolved_false_alarms_vs_full": int(np.count_nonzero(~defects_mask & ~alarms & reference_alarms)),
            "detector_folder_from_run_root": (
                f"features/{BANK_FEATURE}/03_detectors/{name}" if name == "knn_full"
                else f"{folder.name}/03_detectors/{name}"
            ),
        })
    main = [row for row in rows if row["model"] in primary]
    save_csv(folder / "summary_test.csv", main)
    save_csv(folder / "per_defect.csv", [r for r in defects if r["model"] in primary])
    paired = []
    for i, sample in enumerate(samples):
        row = {"sample_id": sample.sample_id, "defect_type": sample.defect_type, "is_anomaly": sample.label}
        for name, record in primary.items():
            prediction = record["predictions"][i]
            row[f"{name}_score"] = prediction["image_score"]
            row[f"{name}_alarm"] = prediction["predicted_anomaly"]
        paired.append(row)
    save_csv(folder / "paired_predictions.csv", paired)
    targets = {row["model"]: row["bank_vectors"] for row in main if row["model"] in ("knn_ga", "knn_nsga2")}
    matched = [
        {"matches_ga": row["bank_vectors"] == targets["knn_ga"],
         "matches_nsga2": row["bank_vectors"] == targets["knn_nsga2"], **row}
        for row in rows if row["bank_vectors"] in targets.values()
    ]
    save_csv(folder / "matched_capacity.csv", sorted(matched, key=lambda row: row["bank_vectors"]))
    save_team_roc(folder / "roc_by_strategy.png", "HOG + LBP + HSV", primary, list(primary))
    _cost_figure(folder / "performance_and_cost.png", main)
