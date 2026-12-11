"""Compare color descriptors and model families on paired held-out synthetic defects."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .calibration import bounded_threshold, calibration_row
from .color_features import FEATURE_SETS
from .config import Settings, validate_settings
from .data import load_samples
from .detectors.team_registry import fitted_candidates, team_model_spec
from .reporting import save_csv, save_json
from .team_data import prepare_features, validation_images
from .team_scoring import score_team_features
from .team_validation import team_validation_predictions
from .team_reporting import save_team_data_previews


MODES = ("cutpaste", "mixed")
KINDS = ("cutpaste", "local_color")
PAIR_FIELDS = ("val_paths", "val_images", "syn_sources", "syn_kinds", "syn_images", "syn_masks")
METRICS = ("image_auroc", "image_recall", "pixel_auroc", "pixel_average_precision", "normal_fpr")


@dataclass(frozen=True)
class _Choice:
    tuning: dict
    image_scores: np.ndarray
    pixel_scores: np.ndarray


def _pairing(data: dict, paths: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    """Check that each source has one CutPaste and at most one local-color variant."""
    paired = {field: data[field] for field in PAIR_FIELDS}
    sources, kinds = paired["syn_sources"], paired["syn_kinds"]
    masks = paired["syn_masks"]
    if not np.array_equal(paired["val_paths"], paths) or len(paired["val_images"]) != len(paths):
        raise ValueError("Validation images and source paths must match the held-out split.")
    if (
        sources.ndim != 1 or sources.dtype.kind not in "iu" or np.any(sources >= len(paths))
        or np.any(sources < 0) or kinds.shape != sources.shape or not np.isin(kinds, KINDS).all()
        or len(paired["syn_images"]) != len(sources)
        or masks.ndim != 3 or len(masks) != len(sources) or not masks.any(axis=(1, 2)).all()
    ):
        raise ValueError("Synthetic features require aligned sources, kinds, images, and nonempty masks.")
    counts = {
        kind: np.bincount(sources[kinds == kind].astype(np.intp), minlength=len(paths)) for kind in KINDS
    }
    if np.any(counts["cutpaste"] != 1) or np.any(counts["local_color"] > 1):
        raise ValueError("Expected one CutPaste and at most one local-color variant per validation source.")
    return paired, counts


def _groups(paired: dict, tuning_sources: np.ndarray, *, tuning: bool) -> dict[str, np.ndarray]:
    source_mask = tuning_sources == tuning
    sources, kinds = paired["syn_sources"], paired["syn_kinds"]
    return {
        "normal": np.flatnonzero(source_mask),
        **{
            kind: len(source_mask) + np.flatnonzero(source_mask[sources] & (kinds == kind)) for kind in KINDS
        },
    }


def _split_sources(color_counts: np.ndarray, seed: int) -> np.ndarray:
    """Keep each source intact and spread available color pairs across both partitions."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    ordered = rng.permutation(len(color_counts))
    available = ordered[color_counts[ordered] > 0]
    missing = ordered[color_counts[ordered] == 0]
    color_quota = len(available) // 2
    normal_quota = len(ordered) // 2
    tuning = np.zeros(len(ordered), dtype=bool)
    tuning[available[:color_quota]] = True
    tuning[missing[:normal_quota - color_quota]] = True
    return tuning


def _score_feature(
    data: dict, settings: Settings, groups: dict[str, np.ndarray], masks: np.ndarray, target_fpr: float,
) -> tuple[dict[tuple[str, str], _Choice], list[dict], list[dict]]:
    """Score a fitted candidate once and let both synthetic tuning modes rank it independently."""
    features = np.concatenate((data["val"], data["syn"]))
    labels = np.arange(len(features)) >= len(data["val"])
    cutpaste_rows = np.concatenate((groups["normal"], groups["cutpaste"]))
    selections = {"cutpaste": cutpaste_rows, "mixed": np.concatenate((cutpaste_rows, groups["local_color"]))}
    choices: dict[tuple[str, str], _Choice] = {}
    rows, predictions = [], []
    for candidate in fitted_candidates(data["train"], settings):
        print(f"      {settings.feature_set}, {candidate.name}: {candidate.parameter}={candidate.value}.", flush=True)
        _, pixels, scores, milliseconds = score_team_features(candidate.detector, features, settings)
        threshold = bounded_threshold(scores[groups["normal"]], target_fpr)
        image_rows = team_validation_predictions(data, labels, scores, threshold)
        for mode, indices in selections.items():
            image_auc = float(roc_auc_score(labels[indices], scores[indices]))
            pixel_auc = float(roc_auc_score(masks[indices].ravel(), pixels[indices].ravel()))
            mean_auc = (image_auc + pixel_auc) / 2
            identity = {
                "seed": settings.seed,
                "feature_set": settings.feature_set,
                "selection_mode": mode,
                "model": candidate.name, "param": candidate.parameter, "value": candidate.value,
                "k": candidate.params.get("k"),
            }
            row = {
                **identity,
                "tuning_normal_images": len(groups["normal"]),
                "tuning_cutpaste_images": len(groups["cutpaste"]),
                "tuning_local_color_images": len(groups["local_color"]) if mode == "mixed" else 0,
                "tuning_image_auroc": image_auc,
                "tuning_pixel_auroc": pixel_auc,
                "tuning_mean_auroc": mean_auc,
                "fit_vectors": candidate.training_vectors, "fit_seconds": candidate.fit_seconds,
                "bank_vectors": candidate.training_vectors if "memory_ratio" in candidate.params else None,
                "bank_build_seconds": candidate.preparation_seconds if "memory_ratio" in candidate.params else None,
                "ms_per_scored_image": milliseconds,
                **calibration_row(
                    scores[indices], labels[indices], threshold=threshold, method="fpr_budget",
                    normal_quantile=1 - target_fpr, target_fpr=target_fpr,
                    quantile_method="observed_order_statistic",
                ),
            }
            rows.append(row)
            predictions.extend(
                {**identity, "partition": "tuning", **image_rows[i]} for i in indices
            )
            key = (candidate.name, mode)
            if key not in choices or mean_auc > choices[key].tuning["tuning_mean_auroc"]:
                choices[key] = _Choice(row, scores, pixels)
    for table in (rows, predictions):
        for row in table:
            row["selected"] = row["value"] == choices[row["model"], row["selection_mode"]].tuning["value"]
    return choices, rows, predictions


def _assess(
    choices: dict[tuple[str, str], _Choice], tuning: dict[str, np.ndarray], held_out: dict[str, np.ndarray],
    masks: np.ndarray, paired: dict,
) -> tuple[list[dict], list[dict]]:
    rows, predictions = [], []
    labels = np.arange(len(masks)) >= len(paired["val_paths"])
    for (_, mode), choice in choices.items():
        scores = choice.image_scores
        normal = scores[held_out["normal"]]
        threshold = choice.tuning["threshold"]
        false_positives = int(np.count_nonzero(normal > threshold))
        image_rows = team_validation_predictions(paired, labels, scores, threshold)
        identity = {key: choice.tuning[key] for key in ("seed", "feature_set", "model", "selection_mode", "param", "value", "k")}
        predictions.extend(
            {**identity, "partition": "assessment", **image_rows[i], "selected": True}
            for i in np.concatenate(tuple(held_out.values()))
        )
        for kind in KINDS:
            positive = scores[held_out[kind]]
            indices = np.concatenate((held_out["normal"], held_out[kind]))
            masks_for_kind = masks[indices].ravel()
            positive_pixels = int(np.count_nonzero(masks_for_kind))
            image_auc = pixel_auc = pixel_ap = recall = true_positives = None
            if positive.size:
                pixel_scores = choice.pixel_scores[indices].ravel()
                image_auc = float(roc_auc_score(labels[indices], scores[indices]))
                pixel_auc = float(roc_auc_score(masks_for_kind, pixel_scores))
                pixel_ap = float(average_precision_score(masks_for_kind, pixel_scores))
                true_positives = int(np.count_nonzero(positive > threshold))
                recall = true_positives / len(positive)
            rows.append({
                **identity,
                "tuning_mean_auroc": choice.tuning["tuning_mean_auroc"],
                "assessment_kind": kind,
                "assessment_normal_images": len(normal),
                "assessment_synthetic_images": len(positive),
                "assessment_positive_pixels": positive_pixels,
                "assessment_total_pixels": masks_for_kind.size,
                "tuning_sources_missing_color": len(tuning["normal"]) - len(tuning["local_color"]),
                "assessment_sources_missing_color": len(normal) - len(held_out["local_color"]),
                "paired_eligible": bool(len(positive) and (mode == "cutpaste" or len(tuning["local_color"]))),
                "threshold": threshold,
                "target_normal_fpr": choice.tuning["target_fpr"],
                "tuning_normal_images": choice.tuning["normal_images"],
                "tuning_false_positives": choice.tuning["fp"],
                "tuning_normal_fpr": choice.tuning["fpr"],
                "assessment_false_positives": false_positives,
                "assessment_true_negatives": len(normal) - false_positives,
                "assessment_true_positives": true_positives,
                "assessment_false_negatives": len(positive) - true_positives if true_positives is not None else None,
                "normal_fpr": false_positives / len(normal),
                "image_auroc": image_auc,
                "image_recall": recall,
                "pixel_auroc": pixel_auc,
                "pixel_average_precision": pixel_ap,
            })
    return rows, predictions


def _aggregate(rows: list[dict], columns: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[column] for column in columns)].append(row)
    summary = []
    for key, group in sorted(grouped.items()):
        eligible = [row for row in group if row["paired_eligible"]]
        result = {**dict(zip(columns, key, strict=True)), "seeds": len(group), "paired_seeds": len(eligible)}
        for metric in METRICS:
            values = [row[metric] for row in eligible if row[metric] is not None]
            result[f"{metric}_mean"] = fmean(values) if values else None
            result[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(result)
    return summary


def _contrasts(rows: list[dict]) -> list[dict]:
    """Calculate matched changes within each model, seed and held-out synthetic defect type."""
    result = []
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["seed"], row["model"], row["assessment_kind"]][row["feature_set"], row["selection_mode"]] = row
    for (seed, model, kind), cells in sorted(grouped.items()):
        contrasts = {}
        for feature in dict.fromkeys(feature for feature, _ in cells):
            label = "gray" if feature == "hog_lbp" else feature.removeprefix("hog_lbp_")
            cut, mixed = cells[feature, "cutpaste"], cells[feature, "mixed"]
            contrasts[f"mixed_minus_cutpaste_{label}"] = [(1, mixed), (-1, cut)]
            if feature != "hog_lbp" and ("hog_lbp", "cutpaste") in cells:
                for mode in MODES:
                    contrasts[f"{label}_minus_gray_{mode}"] = [(1, cells[feature, mode]), (-1, cells["hog_lbp", mode])]
                contrasts[f"interaction_{label}"] = [
                    (1, mixed), (-1, cut), (-1, cells["hog_lbp", "mixed"]), (1, cells["hog_lbp", "cutpaste"]),
                ]
        for contrast, cells_used in contrasts.items():
            paired = all(row["paired_eligible"] for _, row in cells_used)
            metrics = {
                metric: sum(weight * row[metric] for weight, row in cells_used)
                if paired else None for metric in METRICS
            }
            result.append({
                "seed": seed, "model": model, "assessment_kind": kind, "contrast": contrast,
                "paired_eligible": paired, **metrics,
            })
    return result


def run_color_study(
    settings: Settings, seeds: list[int], archive: Path | None = None, *, feature_sets: tuple[str, ...] = FEATURE_SETS,
) -> Path:
    """Compare each selected descriptor and detector on the same tuning and assessment sources."""
    if not feature_sets or len(set(feature_sets)) != len(feature_sets) or any(f not in FEATURE_SETS for f in feature_sets):
        raise ValueError("Select distinct registered feature sets for the color study.")
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Color study seeds must be integers from 0 through 2**32 - 1.")
    seeds = list(dict.fromkeys(seeds))
    if archive is not None and len(seeds) != 1:
        raise ValueError("A shared validation archive matches one normal split. Use a single color-study seed.")
    if archive is not None and not archive.is_file():
        raise FileNotFoundError(f"The shared validation archive does not exist: {archive}")
    settings = replace(settings, protocol="team", team=replace(settings.team, synthetic_mode="mixed"))
    validate_settings(settings)
    target_fpr = settings.team.target_fpr if settings.team.target_fpr is not None else 0.05
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    output = settings.output_root / settings.category / "color_studies" / stamp
    output.mkdir(parents=True, exist_ok=False)
    status = output / "run_status.json"
    save_json(output / "study_config.json", {
        "category": settings.category, "seeds": seeds, "feature_sets": feature_sets, "selection_modes": MODES,
        "assessment_kinds": KINDS, "bank_ratio": 1.0 if settings.team.knn_baseline == "full" else settings.team.knn_memory_ratio,
        "model_grids": {spec.report_name: {spec.parameter: spec.grid(settings.team)}
                        for spec in (team_model_spec(m, settings.team) for m in settings.methods)},
        "val_fraction": settings.val_fraction, "team_settings": asdict(settings.team),
        "gaussian_sigma": settings.gaussian_sigma, "threads": settings.threads,
        "target_normal_fpr": target_fpr, "shared_validation_archive": str(archive.resolve()) if archive else None,
        "selection": "Mean image and pixel AUROC on the tuning partition. Grid order breaks ties.",
        "calibration": "Lowest observed tuning-normal threshold within the FPR budget. Ties are normal.",
        "assessment": "Half of the validation sources, rounded up. Color availability is balanced across partitions.",
        "paired_aggregation": "Each contributing arm needs assessment positives and, for mixed selection, tuning color examples.",
        "evaluate_official_test": False,
    })
    results, candidates, scores, manifest, counts, completed = [], [], [], [], [], []
    save_json(status, {"complete": False, "stage": "validation", "completed_seeds": completed})
    with threadpool_limits(limits=settings.threads):
        for seed in seeds:
            print(f"Color study seed {seed}. Preparing shared tuning and assessment pairs.", flush=True)
            samples = load_samples(settings.dataset_root, settings.category, settings.val_fraction, seed,
                                   include_test=False, team_protocol=True)
            train = [sample for sample in samples if sample.split == "train"]
            validation = [sample for sample in samples if sample.split == "val"]
            if len(validation) < 2:
                raise ValueError("The color study requires at least two normal validation sources.")
            paths = np.asarray([sample.sample_id for sample in validation])
            seed_settings = replace(settings, seed=seed)
            paired, by_source = _pairing(validation_images(validation, seed_settings, archive), paths)
            tuning_sources = _split_sources(by_source["local_color"], seed)
            tuning = _groups(paired, tuning_sources, tuning=True)
            held_out = _groups(paired, tuning_sources, tuning=False)
            _record_split(seed, train, paths, tuning_sources, by_source, tuning, held_out, manifest, counts)
            save_csv(output / "split_manifest.csv", manifest)
            save_csv(output / "split_counts.csv", counts)
            _preview_pairs(output / "previews" / f"seed_{seed}", paired, held_out, settings.synthetic_previews)
            masks = np.concatenate((np.zeros((len(paths), *paired["syn_masks"].shape[1:]), dtype=bool),
                                    paired["syn_masks"]))
            for feature in feature_sets:
                save_json(status, {
                    "complete": False, "stage": "validation", "current_seed": seed,
                    "feature_set": feature, "completed_seeds": completed,
                })
                run_settings = replace(seed_settings, feature_set=feature)
                data = prepare_features(train, validation, run_settings, archive, paired_images=paired)
                choices, rows, tuning_scores = _score_feature(data, run_settings, tuning, masks, target_fpr)
                candidates.extend(rows)
                assessment, assessment_scores = _assess(choices, tuning, held_out, masks, paired)
                results.extend(assessment)
                scores.extend(tuning_scores)
                scores.extend(assessment_scores)
                del data, choices
            completed.append(seed)
            save_csv(output / "color_study_runs.csv", results)
            save_csv(output / "color_study_tuning.csv", candidates)
            save_csv(output / "color_study_scores.csv", scores)
            save_json(status, {"complete": False, "stage": "validation", "completed_seeds": completed})

    effects = _contrasts(results)
    save_csv(output / "color_study_summary.csv", _aggregate(results, ("model", "feature_set", "selection_mode", "assessment_kind")))
    save_csv(output / "paired_effects.csv", effects)
    save_csv(output / "paired_effects_summary.csv", _aggregate(effects, ("model", "assessment_kind", "contrast")))
    save_json(status, {"complete": True, "stage": "validation_finished", "completed_seeds": completed})
    return output


def _preview_pairs(folder: Path, paired: dict, held_out: dict[str, np.ndarray], limit: int) -> None:
    """Save held-out RGB pairs, with a contour and a source ID for every example."""
    preview_rows = []
    for kind in KINDS:
        examples = []
        for position, index in enumerate(held_out[kind][:limit], start=1):
            i = index - len(paired["val_paths"])
            source = paired["syn_sources"][i]
            examples.append((paired["val_images"][source], paired["syn_images"][i], paired["syn_masks"][i]))
            preview_rows.append({"kind": kind, "position": position, "source_id": paired["val_paths"][source]})
        save_team_data_previews(folder / kind, [], examples)
    if preview_rows:
        save_csv(folder / "preview_sources.csv", preview_rows)


def _record_split(seed, train, paths, tuning_sources, by_source, tuning, held_out, manifest, counts) -> None:
    manifest.extend({
        "seed": seed, "source": sample.sample_id, "partition": "training",
        "cutpaste_variants": None, "local_color_variants": None,
    } for sample in train)
    manifest.extend({
        "seed": seed, "source": path, "partition": "tuning" if tuning_sources[index] else "assessment",
        "cutpaste_variants": int(by_source["cutpaste"][index]),
        "local_color_variants": int(by_source["local_color"][index]),
    } for index, path in enumerate(paths))
    for partition, groups in (("tuning", tuning), ("assessment", held_out)):
        normal, color = len(groups["normal"]), len(groups["local_color"])
        counts.append({
            "seed": seed, "partition": partition, "normal_sources": normal,
            "cutpaste_images": len(groups["cutpaste"]), "local_color_images": color,
            "sources_missing_local_color": normal - color, "complete_color_pairing": normal == color,
        })
