"""Run the shared team protocol from dataset inspection through official scoring."""

from collections import defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .color_features import DESCRIPTORS
from .config import Settings
from .data import Sample, load_samples
from .detectors.team_registry import team_model_spec
from .evaluation import Evaluation
from .features import feature_dimension
from .inference_benchmark import score_in_worker
from .preprocessing import load_mask
from .reporting import save_csv, save_json, save_patch_scoremaps
from .team_comparison import save_feature_comparison, select_feature_per_model
from .team_data import prepare_features, prepare_test_features, team_rgb, validation_images
from .team_scoring import score_team_features
from .team_validation import Choice, tune_team_models
from .team_reporting import (
    make_team_test_row, pick_team_examples, save_team_color_diagnostics, save_team_data_previews,
    save_team_evaluation, save_test_heatmaps,
)


def load_team_mask(sample: Sample, settings: Settings) -> tuple[np.ndarray, dict]:
    return load_mask(
        sample.mask_path, sample.image_path,
        resize=settings.team.resize, crop=settings.team.crop, team_protocol=True,
    )


def save_dataset_previews(
    folder: Path, train: list[Sample], test: list[Sample], validation: dict, settings: Settings
) -> None:
    groups = defaultdict(list)
    for sample in test:
        groups[sample.defect_type].append(sample)
    examples = [(team_rgb(sample, settings), None, "train/good") for sample in train[:6]]
    examples.extend(
        (team_rgb(sample, settings), load_team_mask(sample, settings)[0], f"test/{kind}")
        for kind, samples in sorted(groups.items()) for sample in samples[:2]
    )
    kinds = validation["syn_kinds"]
    for kind in ("cutpaste", "local_color"):
        indices = np.flatnonzero(kinds == kind)[:6]
        synthetic = [
            (validation["val_images"][validation["syn_sources"][i]], validation["syn_images"][i],
             validation["syn_masks"][i])
            for i in indices
        ]
        if kind == "cutpaste":
            save_team_data_previews(folder, examples, synthetic)
        elif synthetic:
            save_team_data_previews(folder / "local_color", [], synthetic)


def save_team_inputs(output: Path, samples: list[Sample], paired: dict, settings: Settings) -> None:
    """Export the split and the exact synthetic sources, images and masks used in validation."""
    save_csv(output / "manifest.csv", [
        {"sample_id": s.sample_id, "split": s.split, "is_anomaly": s.label, "defect_type": s.defect_type,
         "mask_path": str(s.mask_path) if s.mask_path else ""}
        for s in samples
    ])
    np.savez_compressed(output / "synthetic_validation.npz", **{
        key: paired[key] for key in ("val_paths", "syn_images", "syn_masks", "syn_sources", "syn_kinds")
    })
    counts = {kind: int(np.count_nonzero(paired["syn_kinds"] == kind)) for kind in ("cutpaste", "local_color")}
    normal_count = len(paired["val_paths"])
    save_json(output / "synthetic_validation_counts.json", {
        "normal_sources": normal_count, **counts,
        "local_color_skipped": normal_count - counts["local_color"] if settings.team.synthetic_mode == "mixed" else None,
    })


def _test(
    samples: list[Sample], images: np.ndarray, loaded_masks: list[tuple[np.ndarray, dict]],
    scaling: dict, pretest_count: int, choices: dict[str, Choice], settings: Settings, output: Path,
) -> dict:
    features, extract_seconds = prepare_test_features(images, scaling, settings)
    feature_ms = 1000 * (float(scaling["extract_seconds"]) + extract_seconds) / (pretest_count + len(samples))
    return evaluate_team_test(samples, images, loaded_masks, features, feature_ms, choices, settings, output)


def evaluate_team_test(
    samples: list[Sample], images: np.ndarray, loaded_masks: list[tuple[np.ndarray, dict]],
    features: np.ndarray | None, feature_ms: float, choices: dict[str, Choice], settings: Settings, output: Path,
    *, feature_file: Path | None = None, test_preparation_ms: float | None = None,
    write_group_report: bool = True,
) -> dict:
    """Score frozen models and audit individual cases. Formal comparisons benchmark each model in isolation."""
    save_csv(output / "test_masks.csv", [
        {"sample_id": sample.sample_id, **info}
        for sample, (_, info) in zip(samples, loaded_masks, strict=True)
    ])
    indices = pick_team_examples([sample.defect_type for sample in samples], settings.team.n_examples, settings.seed)
    ids = [sample.sample_id for sample in samples]
    records = {}
    for name, choice in choices.items():
        folder = output / "03_detectors" / name
        profile = {}
        if feature_file is None:
            if features is None:
                raise ValueError("Scoring requires test features in memory or a test feature file.")
            patches, pixels, scores, ms = score_team_features(choice.detector, features, settings)
        else:
            print(f"      Benchmarking {name} on {len(samples)} test images.", flush=True)
            patches, pixels, scores, profile = score_in_worker(folder / "model.joblib", feature_file, settings)
            ms = 1000 * profile["scoring_wall_seconds"] / len(samples)
            profile.update({
                "test_preparation_ms_per_image": test_preparation_ms,
                "test_image_to_score_ms": test_preparation_ms + ms,
                "serialized_model_mb": (folder / "model.joblib").stat().st_size / 1e6,
            })
        evaluator = Evaluation(choice.threshold)
        for sample, (mask, _), pixel_map, score in zip(samples, loaded_masks, pixels, scores, strict=True):
            evaluator.add(sample.sample_id, sample.defect_type, sample.label, float(score), pixel_map, mask)
        metrics, predictions = evaluator.summarize()
        row = make_team_test_row(
            settings.feature_set, name, choice.params, metrics, fit_seconds=choice.fit_seconds,
            scoring_ms=ms, total_ms=ms + feature_ms, storage_bytes=choice.detector.storage_bytes,
        )
        row.update({
            "bank_strategy": choice.params.get("memory_sampler"), "bank_source": choice.params.get("bank_source"),
            "neighbors": choice.params.get("k"),
            "bank_vectors": choice.params.get("bank_vectors"), "training_vectors": choice.params.get("training_vectors"),
            "retained_fraction": choice.params.get("memory_ratio"),
            "validation_selection_seconds": choice.validation_seconds,
            "other_candidate_fit_seconds": choice.other_candidate_fit_seconds,
            "setup_seconds": choice.fit_seconds + choice.other_candidate_fit_seconds + choice.validation_seconds,
            "validation_mean_auroc": choice.mean_auroc, **profile,
        })
        save_csv(folder / "test_predictions.csv", predictions)
        save_csv(folder / "pixel_metrics_by_defect.csv", evaluator.per_defect_pixels())
        save_json(folder / "metrics.json", {**metrics, **row})
        save_patch_scoremaps(folder / "test_patch_scoremaps.npz", ids, list(patches))
        save_team_color_diagnostics(
            output / "test" / "color" / name, predictions, images, [mask for mask, _ in loaded_masks],
            pixels, settings.team.n_examples,
        )
        records[name] = {
            "test_row": row, "predictions": predictions, "metrics": metrics,
            "examples": {ids[i]: (images[i], loaded_masks[i][0], pixels[i].copy()) for i in indices},
        }
    if write_group_report:
        save_team_evaluation(output, settings.feature_set, records, [ids[i] for i in indices])
    else:
        save_test_heatmaps(output / "test", records, [ids[i] for i in indices])
    # The cross-feature report only needs scores and metrics after each arm's heatmaps are written.
    return {name: {key: record[key] for key in ("test_row", "predictions", "metrics")}
            for name, record in records.items()}


def _freeze_feature(
    settings: Settings, train: list[Sample], val: list[Sample], paired: dict, archive: Path | None,
    folder: Path, *, validation_only: bool,
) -> tuple[dict[str, Choice], dict]:
    """Tune one representation and keep only its winning models and training-fitted transform."""
    data = prepare_features(train, val, settings, archive, paired_images=paired)
    return freeze_team_models(settings, data, folder, validation_only=validation_only)


def save_frozen_models(folder: Path, choices: dict[str, Choice]) -> None:
    for name, choice in choices.items():
        model_path = folder / "03_detectors" / name / "model.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"detector": choice.detector, "params": choice.params, "threshold": choice.threshold}, model_path)


def freeze_team_models(settings: Settings, data: dict, folder: Path, *, validation_only: bool) -> tuple[dict, dict]:
    choices = tune_team_models(data, settings, folder)
    if set(choices) != {team_model_spec(m, settings.team).report_name for m in settings.methods}:
        raise ValueError(f"Incomplete detector selection for {settings.feature_set}.")
    scaling = {key: data[key] for key in ("feature_mean", "feature_std", "extract_seconds")}
    if not validation_only:
        save_frozen_models(folder, choices)
        np.savez_compressed(folder / "feature_scaling.npz", mean=scaling["feature_mean"], std=scaling["feature_std"])
    return choices, scaling


def run_team_pipeline(
    settings: Settings, *, data_only: bool = False, validation_only: bool = False,
    archive: Path | None = None, feature_sets: tuple[str, ...] | None = None,
) -> Path:
    """Tune every requested feature/model pair before scoring any official test image."""
    comparison = feature_sets is not None
    features = (settings.feature_set,) if feature_sets is None else tuple(feature_sets)
    if not features or len(set(features)) != len(features) or any(f not in DESCRIPTORS for f in features):
        raise ValueError("Select distinct registered feature sets for the team experiment.")
    if data_only and (comparison or validation_only):
        raise ValueError("Data inspection is a separate stage from feature evaluation.")
    samples = load_samples(
        settings.dataset_root, settings.category, settings.val_fraction, settings.seed,
        include_test=not validation_only, team_protocol=True,
    )
    train = [sample for sample in samples if sample.split == "train"]
    val = [sample for sample in samples if sample.split == "val"]
    test = [sample for sample in samples if sample.split == "test"]
    parent = settings.output_root / settings.category
    if comparison:
        parent = parent / "feature_comparisons"
    output = parent / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    status = output / "run_status.json"
    save_json(status, {"complete": False, "stage": "data"})
    metadata = {
        "protocol": "team", "category": settings.category,
        "seed": settings.seed, "val_fraction": settings.val_fraction, "gaussian_sigma": settings.gaussian_sigma,
        "team_settings": asdict(settings.team), "train_count": len(train), "val_count": len(val),
        "models": [team_model_spec(key, settings.team).report_name for key in settings.methods],
        "test_count": len(test), "shared_validation_archive": str(archive) if archive else None,
        "timing": "Feature extraction averaged across splits plus scoring and pixel-map processing.",
    }
    if comparison:
        save_json(output / "experiment.json", {**metadata, "feature_sets": features,
                  "planned_combinations": len(features) * len(settings.methods)})
    folders = {feature: output / "features" / feature if comparison else output for feature in features}
    for feature, folder in folders.items():
        save_json(folder / "experiment.json", {
            **metadata, "feature_set": feature, "feature_dimension": feature_dimension(feature),
            "appended_color_statistics": DESCRIPTORS[feature].feature_names,
        })
    print(f"Team protocol: {len(train)} train, {len(val)} validation, {len(test)} test images.", flush=True)
    with threadpool_limits(limits=settings.threads):
        paired = validation_images(val, settings, archive)
        save_team_inputs(output, samples, paired, settings)
        if data_only:
            save_dataset_previews(output / "data", train, test, paired, settings)
            save_json(status, {"complete": True, "stage": "data_checked"})
            return output

        frozen = {}
        for feature, folder in folders.items():
            print(f"Validating {DESCRIPTORS[feature].label}.", flush=True)
            save_json(status, {"complete": False, "stage": "validation", "feature_set": feature,
                               "frozen_feature_sets": list(frozen)})
            frozen[feature] = _freeze_feature(replace(settings, feature_set=feature), train, val, paired,
                                              archive, folder, validation_only=validation_only)
        if comparison:
            selected_features = select_feature_per_model(output, frozen)
            save_csv(output / "validation_calibration.csv", [
                {"extractor": feature, "model": name, "params": json.dumps(choice.params),
                 "validation_mean_auroc": choice.mean_auroc, **choice.calibration}
                for feature, (choices, _) in frozen.items() for name, choice in choices.items()
            ])
        save_dataset_previews(output / "data", train, test, paired, settings)
        if not validation_only:
            pretest_count = len(train) + len(val) + len(paired["syn_images"])
            images = np.stack([team_rgb(sample, settings) for sample in test])
            masks = [load_team_mask(sample, settings) for sample in test]
            results = {}
            for feature, (choices, scaling) in frozen.items():
                print(f"Scoring the official test set with {DESCRIPTORS[feature].label}.", flush=True)
                save_json(status, {"complete": False, "stage": "official_test", "feature_set": feature,
                                   "tested_feature_sets": list(results)})
                results[feature] = _test(test, images, masks, scaling, pretest_count, choices,
                                         replace(settings, feature_set=feature), folders[feature])
            if comparison:
                save_feature_comparison(output, results, metadata["models"], test, settings.category, selected_features)
    save_json(status, {"complete": True, "stage": "validation_finished" if validation_only else "finished",
                       "feature_sets": features, "models": metadata["models"],
                       "evaluated_test_combinations": 0 if validation_only else len(features) * len(settings.methods)})
    return output
