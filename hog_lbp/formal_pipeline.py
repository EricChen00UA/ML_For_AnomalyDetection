"""Run the feature/model matrix and the nested HSV kNN bank comparison on one shared split."""

from dataclasses import asdict, replace
from datetime import UTC, datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .bank_reporting import save_bank_comparison
from .color_features import DESCRIPTORS, FEATURE_SETS
from .config import Settings, validate_settings
from .data import load_samples
from .detectors.team_registry import team_model_spec
from .features import feature_dimension
from .inference_benchmark import benchmark_environment
from .reporting import save_csv, save_json
from .team_banks import BANK_FEATURE, PRIMARY_BANKS, fit_bank_comparison
from .team_comparison import save_feature_comparison, select_feature_per_model
from .team_data import prepare_features, prepare_test_features, team_rgb, validation_images
from .team_pipeline import (evaluate_team_test, freeze_team_models, load_team_mask, save_dataset_previews,
                            save_frozen_models, save_team_inputs)


MODEL_FOLDER = "01_feature_model_comparison"
BANK_FOLDER = "02_hsv_knn_memory"


def _official_test(output, settings, test, pretest_count, frozen, extra_banks, stage, selected_features):
    """Transform each test image once per descriptor and benchmark every unique model exactly once."""
    started = perf_counter()
    images = np.stack([team_rgb(s, settings) for s in test])
    rgb_seconds = perf_counter() - started
    masks = [load_team_mask(s, settings) for s in test]
    results, preparation = {}, {}
    with TemporaryDirectory(dir=output, prefix="benchmark_inputs_") as directory:
        for feature, (choices, scaling) in frozen.items():
            arm = replace(settings, feature_set=feature)
            save_json(output / "run_status.json", {"complete": False, "stage": "official_feature_test",
                                                  "feature_set": feature, "tested_features": list(results)})
            started = perf_counter()
            features, extraction_seconds = prepare_test_features(images, scaling, arm)
            prep_ms = 1000 * (rgb_seconds + perf_counter() - started) / len(test)
            feature_ms = 1000 * (float(scaling["extract_seconds"]) + extraction_seconds) / (pretest_count + len(test))
            feature_file = Path(directory) / f"{feature}.npy"
            np.save(feature_file, features, allow_pickle=False)
            preparation[feature] = (feature_file, feature_ms, prep_ms)
            results[feature] = evaluate_team_test(test, images, masks, features, feature_ms, choices, arm,
                                                  output / "features" / feature, feature_file=feature_file,
                                                  test_preparation_ms=prep_ms)
            del features
        if stage in ("both", "models"):
            names = [team_model_spec(method, settings.team).report_name for method in settings.methods]
            save_feature_comparison(output / MODEL_FOLDER, results, names, test, settings.category, selected_features)
            save_json(output / MODEL_FOLDER / "stage_status.json", {"complete": True, "stage": "tested",
                      "test_rows": sum(len(arms) for arms in results.values())})
        if extra_banks:
            print("Scoring compressed HSV banks and matched-capacity controls.", flush=True)
            save_json(output / "run_status.json", {"complete": False, "stage": "official_bank_test"})
            path, feature_ms, prep_ms = preparation[BANK_FEATURE]
            folder = output / BANK_FOLDER
            compressed = evaluate_team_test(test, images, masks, None, feature_ms, extra_banks,
                                            replace(settings, feature_set=BANK_FEATURE), folder,
                                            feature_file=path, test_preparation_ms=prep_ms, write_group_report=False)
            records = {"knn_full": results[BANK_FEATURE]["knn_full"], **compressed}
            save_bank_comparison(folder, records, test)
            save_json(folder / "stage_status.json", {"complete": True, "stage": "tested",
                      "primary_rows": len(PRIMARY_BANKS), "matched_control_models": len(records) - len(PRIMARY_BANKS)})


def run_formal_comparison(settings: Settings, stage: str = "models", *, archive: Path | None = None,
                          validation_only: bool = False) -> Path:
    """Freeze all requested models and bank choices before using official test images or masks."""
    if stage not in ("both", "models", "banks"):
        raise ValueError("Choose a formal stage from both, models or banks.")
    with_models, with_banks = stage != "banks", stage != "models"
    if with_banks:
        settings.memory_compression.validate()
        if not settings.memory_compression.enabled or settings.team.knn_memory_ratio >= 1:
            raise ValueError("Enable memory_compression and set team.knn_memory_ratio below one for the bank comparison.")
    settings = replace(settings, protocol="team", detector="all" if with_models else "memory_knn",
                       team=replace(settings.team, knn_baseline="full"))
    validate_settings(settings)
    features = FEATURE_SETS if with_models else (BANK_FEATURE,)
    samples = load_samples(settings.dataset_root, settings.category, settings.val_fraction, settings.seed,
                           include_test=not validation_only, team_protocol=True)
    train = [s for s in samples if s.split == "train"]
    val = [s for s in samples if s.split == "val"]
    test = [s for s in samples if s.split == "test"]
    output = settings.output_root / settings.category / "formal_comparisons" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    overall_start = perf_counter()
    status = output / "run_status.json"
    save_json(status, {"complete": False, "stage": "validation_inputs"})
    models = [team_model_spec(key, settings.team).report_name for key in settings.methods]
    metadata = {
        "formal_stage": stage, "protocol": "team", "category": settings.category,
        "seed": settings.seed, "val_fraction": settings.val_fraction, "train_images": len(train),
        "validation_normals": len(val), "test_images": len(test), "validation_only": validation_only,
        "threads": settings.threads, "gaussian_sigma": settings.gaussian_sigma, "team_settings": asdict(settings.team),
        "benchmark_environment": benchmark_environment(),
        "feature_sets": features, "models": models, "bank_feature": BANK_FEATURE if with_banks else None,
        "primary_banks": PRIMARY_BANKS if with_banks else [], "memory_compression": asdict(settings.memory_compression),
        "validation_archive": str(archive) if archive else None,
    }
    save_json(output / "experiment.json", metadata)
    print(f"Formal {stage} comparison: {len(train)} train, {len(val)} validation, {len(test)} test images.\n{output}", flush=True)
    with threadpool_limits(limits=settings.threads):
        paired = validation_images(val, settings, archive)
        save_team_inputs(output, samples, paired, settings)
        frozen, extra_banks = {}, {}
        bank_data = None
        # Share the single set of synthetic pairs across all representations and bank strategies.
        # Fit the report's HSV reference first. Keep the published row order for descriptor tie-breaking and plots.
        for feature in sorted(features, key=lambda name: name != "hog_lbp_hsv"):
            arm = replace(settings, feature_set=feature)
            folder = output / "features" / feature
            save_json(status, {"complete": False, "stage": "feature_validation", "feature_set": feature})
            save_json(folder / "experiment.json", {
                **metadata, "feature_set": feature, "feature_dimension": feature_dimension(feature),
                "appended_color_statistics": DESCRIPTORS[feature].feature_names,
            })
            print(f"Validating {DESCRIPTORS[feature].label}.", flush=True)
            data = prepare_features(train, val, arm, archive, paired_images=paired)
            choices, scaling = freeze_team_models(arm, data, folder, validation_only=validation_only)
            frozen[feature] = (choices, scaling)
            if feature == BANK_FEATURE and with_banks:
                bank_data = data
            del data
        frozen = {feature: frozen[feature] for feature in features}
        selected_features = {}
        if with_models:
            selected_features = select_feature_per_model(output / MODEL_FOLDER, frozen)
            save_csv(output / MODEL_FOLDER / "validation_calibration.csv", [
                {"extractor": feature, "model": name, "params": json.dumps(c.params),
                 "validation_image_auroc": c.image_auroc, "validation_pixel_auroc": c.pixel_auroc,
                 "validation_mean_auroc": c.mean_auroc, **c.calibration}
                for feature, (choices, _) in frozen.items() for name, c in choices.items()
            ])
            save_json(output / MODEL_FOLDER / "stage_status.json", {"complete": validation_only, "stage": "validated"})
        if bank_data is not None:
            save_json(status, {"complete": False, "stage": "bank_validation", "feature_set": BANK_FEATURE})
            extra_banks = fit_bank_comparison(bank_data, frozen[BANK_FEATURE][0]["knn_full"],
                                              replace(settings, feature_set=BANK_FEATURE), output / BANK_FOLDER)
            if not validation_only:
                save_frozen_models(output / BANK_FOLDER, extra_banks)
            save_json(output / BANK_FOLDER / "stage_status.json", {"complete": validation_only, "stage": "validated"})
            del bank_data
        save_dataset_previews(output / "data", train, test, paired, settings)
        if not validation_only:
            _official_test(output, settings, test, len(train) + len(val) + len(paired["syn_images"]),
                           frozen, extra_banks, stage, selected_features)
    completed = "validation_finished" if validation_only else "finished"
    feature_rows = len(features) * len(models) if with_models and not validation_only else 0
    bank_rows = len(PRIMARY_BANKS) if with_banks and not validation_only else 0
    shared_rows = int(bool(feature_rows and bank_rows))
    controls = len(extra_banks) - (len(PRIMARY_BANKS) - 1) if bank_rows else 0
    save_json(status, {"complete": True, "stage": completed, "formal_stage": stage,
                       "feature_model_rows": feature_rows, "primary_bank_rows": bank_rows,
                       "unique_primary_test_models": feature_rows + bank_rows - shared_rows,
                       "additional_test_controls": controls, "elapsed_wall_seconds": perf_counter() - overall_start})
    return output
