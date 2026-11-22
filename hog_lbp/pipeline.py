"""Split the data, fit feature transforms, calibrate on validation, and evaluate on the official test set."""

from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .calibration import calibration_row, validation_predictions
from .compression import fit_compressed_memory_models
from .config import Settings
from .data import Sample, load_samples
from .evaluation import Evaluation, dense_score_map, per_defect_summary
from .features import extract_features, feature_dimension
from .pooling import pool_scores
from .preprocessing import fit_gray_statistics, gray_u8, load_mask, load_rgb, standardize
from .previews import save_preprocessing_preview, save_synthetic_preview
from .reduction import FeatureReducer
from .reporting import (
    save_csv, save_heatmap, save_image_roc, save_json, save_patch_scoremaps, save_pca_diagnostics, save_pixel_roc,
)
from .synthetic import generate_synthetic_defects
from .team_reporting import make_team_test_row, pick_team_examples, save_team_evaluation
from .validation import FittedModel, fit_and_validate


DETECTOR_FOLDER = "03_detectors"


def _handcrafted_features(
    rgb: np.ndarray,
    statistics: dict,
    *,
    feature_set: str = "hog_lbp",
    preview_folder: Path | None = None,
    sample_id: str = "",
) -> np.ndarray:
    """Extract HOG + LBP from one image and optionally save preprocessing and feature previews."""
    gray = gray_u8(rgb)
    standardized = standardize(gray, statistics)
    features, details = extract_features(
        gray, standardized, color_rgb=rgb, feature_set=feature_set
    )
    if preview_folder is not None:
        save_preprocessing_preview(preview_folder, sample_id, rgb, gray, standardized, details)
    return features


def _validation_features(
    samples: list[Sample], statistics: dict, settings: Settings, folder: Path
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Extract features from normal validation images and optionally from their synthetic variants."""
    features, labels, ids, kinds = [], [], [], []
    rng = np.random.default_rng(settings.seed)
    saved_synthetic = Counter()
    for sample_index, sample in enumerate(samples):
        rgb = load_rgb(sample.image_path)
        preview = folder / "validation_normal" if sample_index < settings.preprocessing_previews else None
        features.append(_handcrafted_features(
            rgb, statistics, feature_set=settings.feature_set, preview_folder=preview, sample_id=sample.sample_id
        ))
        labels.append(0)
        ids.append(sample.sample_id)
        kinds.append("normal")
        if settings.synthetic:
            for defect in generate_synthetic_defects(rgb, rng, mode=settings.synthetic_mode):
                if defect.rgb.shape != rgb.shape or defect.rgb.dtype != np.uint8:
                    raise ValueError("Synthetic images must retain the input dimensions and uint8 RGB format.")
                if defect.mask.shape != rgb.shape[:2] or not np.any(defect.mask):
                    raise ValueError("Each synthetic anomaly must have a matching, nonempty mask.")
                synthetic_id = f"{sample.sample_id}#synthetic-{defect.kind}"
                if saved_synthetic[defect.kind] < settings.synthetic_previews:
                    save_synthetic_preview(
                        folder / "validation_synthetic" / defect.kind, synthetic_id, rgb, defect.rgb, defect.mask
                    )
                    saved_synthetic[defect.kind] += 1
                features.append(_handcrafted_features(defect.rgb, statistics, feature_set=settings.feature_set))
                labels.append(1)
                ids.append(synthetic_id)
                kinds.append(defect.kind)
    return np.stack(features), np.asarray(labels, dtype=np.uint8), ids, kinds


def _save_model(
    folder: Path, model: FittedModel, validation_labels: np.ndarray, validation_ids: list[str],
    validation_kinds: list[str], *, serialize: bool,
) -> None:
    """Save the model, parameters, threshold, and validation results before testing."""
    frozen = {**model.parameters, "threshold": model.threshold}
    calibration = model.selected_validation
    save_json(folder / "frozen_config.json", frozen)
    if serialize:
        joblib.dump({"detector": model.detector, **frozen}, folder / "model.joblib")
    sources = [
        sample_id.removesuffix(f"#synthetic-{kind}") if label else sample_id
        for sample_id, kind, label in zip(validation_ids, validation_kinds, validation_labels, strict=True)
    ]
    candidates, candidate_predictions = [], []
    for index, (candidate, scores) in enumerate(zip(model.search_rows, model.candidate_scores, strict=True), start=1):
        identity = {"candidate_id": index, "selected": candidate is calibration}
        candidates.append({**identity, **candidate})
        rows = validation_predictions(
            validation_ids, sources, validation_kinds, validation_labels, scores, candidate["threshold"]
        )
        candidate_predictions.extend({**identity, **row} for row in rows)
        if identity["selected"]:
            audit_fields = ("calibration_method", "normal_quantile", "quantile_method", "target_fpr")
            provenance = {key: candidate[key] for key in audit_fields}
            save_csv(folder / "validation_scores.csv", [{**row, **provenance} for row in rows])
    save_csv(folder / "validation_candidates.csv", candidates)
    save_csv(folder / "validation_candidate_scores.csv", candidate_predictions)


def _report_validation(
    output: Path, models: dict[str, FittedModel], labels: np.ndarray, kinds: list[str],
) -> None:
    """Report selected results overall and separately for each synthetic defect generator."""
    validation_rows = []
    calibration_rows = []
    type_rows = []
    positives_by_kind = {kind: np.asarray(kinds) == kind for kind in sorted(set(kinds) - {"normal"})}
    for name, model in models.items():
        choice = model.selected_validation
        validation_rows.append({
            "method": name,
            "pool_top_k": choice["pool_top_k"],
            "bank_vectors": model.parameters.get("bank_vectors"),
            "validation_auroc": choice["validation_auroc"],
            "validation_recall": choice["validation_recall"],
            "validation_false_positive_rate": choice["validation_false_positive_rate"],
            "model_storage_bytes": model.detector.storage_bytes,
        })
        calibration_rows.append({
            "method": name,
            "pool_top_k": choice["pool_top_k"],
            "bank_vectors": model.parameters.get("bank_vectors"),
            **calibration_row(
                model.validation_scores, labels, threshold=model.threshold, method=choice["calibration_method"],
                normal_quantile=choice["normal_quantile"], target_fpr=choice["target_fpr"],
                quantile_method=choice["quantile_method"],
            ),
        })
        for kind, positives in positives_by_kind.items():
            mask = (labels == 0) | positives
            scores = model.validation_scores
            type_rows.append({
                "method": name,
                "synthetic_kind": kind,
                "anomaly_images": int(positives.sum()),
                "normal_images": int(np.count_nonzero(labels == 0)),
                "validation_auroc": float(roc_auc_score(labels[mask], scores[mask])),
                "validation_recall": float(np.mean(scores[positives] > model.threshold)),
                "validation_false_positive_rate": choice["validation_false_positive_rate"],
            })
    save_csv(output / "validation_comparison.csv", validation_rows)
    save_csv(output / "validation_calibration.csv", calibration_rows)
    if type_rows:
        save_csv(output / "validation_by_synthetic_kind.csv", type_rows)


def _evaluate(
    samples: list[Sample],
    statistics: dict,
    reducer: FeatureReducer,
    models: dict[str, FittedModel],
    settings: Settings,
    output: Path,
) -> None:
    """Read each test image once, reuse its transformed features, and summarize each detector's metrics."""
    detector_output = output / DETECTOR_FOLDER
    features_seconds = 0.0
    score_seconds = dict.fromkeys(models, 0.0)
    patch_maps: dict[str, list[np.ndarray]] = {method: [] for method in models}
    preview_images: dict[str, np.ndarray] = {}
    individual_previews = set()
    example_ids = [
        samples[index].sample_id
        for index in pick_team_examples([sample.defect_type for sample in samples], settings.team.n_examples, settings.seed)
    ]
    example_set = set(example_ids)
    masks = []
    max_dimensions = max(model.feature_dimension for model in models.values())
    examples_per_type = Counter()
    mask_rows = []

    for index, sample in enumerate(samples, 1):
        started = perf_counter()
        rgb = load_rgb(sample.image_path)
        features = reducer.transform(
            _handcrafted_features(rgb, statistics, feature_set=settings.feature_set),
            n_components=max_dimensions,
        )
        features_seconds += perf_counter() - started

        mask, mask_info = load_mask(sample.mask_path, sample.image_path)
        masks.append(mask)
        mask_rows.append({"sample_id": sample.sample_id, **mask_info})
        for method, model in models.items():
            started = perf_counter()
            patches = model.detector.score(features[..., :model.feature_dimension])
            score_seconds[method] += perf_counter() - started
            patch_maps[method].append(patches)
        if examples_per_type[sample.defect_type] < settings.heatmaps_per_type:
            individual_previews.add(sample.sample_id)
        if sample.sample_id in example_set or sample.sample_id in individual_previews:
            preview_images[sample.sample_id] = rgb
        examples_per_type[sample.defect_type] += 1
        if index % 25 == 0 or index == len(samples):
            print(f"      Scored {index}/{len(samples)} test images.", flush=True)

    save_csv(output / "test_masks.csv", mask_rows)
    overview = []
    baseline_reports = {}
    baseline_names = {"pca": "pca", "kmeans": "kmeans", "memory_knn_full": "knn"}
    sample_ids = [sample.sample_id for sample in samples]
    for method, model in models.items():
        folder = detector_output / method
        evaluation = Evaluation(model.threshold)
        examples = {}
        method_maps = patch_maps.pop(method)
        save_patch_scoremaps(folder / "test_patch_scoremaps.npz", sample_ids, method_maps)
        print(f"      Summarizing {method}.", flush=True)
        for sample, mask, patches in zip(samples, masks, method_maps, strict=True):
            started = perf_counter()
            image_score = pool_scores(patches, model.parameters["pool_top_k"])
            pixels = dense_score_map(patches, mask.shape, settings.gaussian_sigma)
            score_seconds[method] += perf_counter() - started
            evaluation.add(sample.sample_id, sample.defect_type, sample.label, image_score, pixels, mask)
            if method in baseline_names and sample.sample_id in example_set:
                examples[sample.sample_id] = (preview_images[sample.sample_id], mask, pixels)
            if sample.sample_id in individual_previews:
                relative = Path(sample.defect_type) / f"{sample.image_path.stem}.png"
                save_heatmap(
                    folder / "heatmaps" / relative, preview_images[sample.sample_id], pixels, mask, model.threshold
                )
        metrics, predictions = evaluation.summarize()
        save_pixel_roc(folder / "pixel_roc.png", evaluation.pixel_roc())
        save_csv(folder / "pixel_metrics_by_defect.csv", evaluation.per_defect_pixels())
        del evaluation
        vectors = model.parameters.get("bank_vectors")
        retained_fraction = vectors / model.parameters["training_vectors"] if vectors is not None else None
        metrics |= {
            "pca_components": model.feature_dimension,
            "feature_set": settings.feature_set,
            "pool_top_k": model.parameters["pool_top_k"],
            "bank_strategy": model.parameters.get("bank_strategy"),
            "bank_source": model.parameters.get("bank_source"),
            "bank_vectors": vectors,
            "retained_fraction_of_full_bank": retained_fraction,
            "neighbors": model.parameters.get("neighbors"),
            "detector_fit_seconds": model.fit_seconds,
            "fit_and_validation_selection_seconds": model.selection_seconds,
            "mean_shared_feature_ms": 1000 * features_seconds / len(samples),
            "mean_cached_feature_scoring_ms": 1000 * score_seconds[method] / len(samples),
            "mean_image_to_heatmap_ms": 1000 * (features_seconds + score_seconds[method]) / len(samples),
            "detector_array_mib": model.detector.storage_bytes / 1024**2,
            "detector_file_mib": (folder / "model.joblib").stat().st_size / 1024**2,
        }
        save_json(folder / "metrics.json", {"parameters": model.parameters, **metrics})
        save_csv(folder / "test_predictions.csv", predictions)
        save_csv(folder / "per_defect.csv", per_defect_summary(predictions))
        save_image_roc(folder / "image_roc.png", predictions)
        overview.append({"method": method, "category": settings.category, **metrics})
        if method in baseline_names:
            name = baseline_names[method]
            baseline_reports[name] = {
                "test_row": make_team_test_row(
                    settings.feature_set, name, model.parameters, metrics,
                    fit_seconds=model.fit_seconds, scoring_ms=metrics["mean_cached_feature_scoring_ms"],
                    total_ms=metrics["mean_image_to_heatmap_ms"], storage_bytes=model.detector.storage_bytes,
                ),
                "predictions": predictions, "examples": examples,
            }
    save_csv(output / "comparison.csv", overview)
    save_team_evaluation(output, settings.feature_set, baseline_reports, example_ids)
    memory_rows = [row for row in overview if row["bank_strategy"] is not None]
    if memory_rows:
        memory_rows.sort(key=lambda row: (row["bank_strategy"] != "full", row["bank_vectors"], row["bank_strategy"]))
        save_csv(output / "memory_comparison.csv", memory_rows)


def run_pipeline(
    settings: Settings, *, evaluate_test: bool = True, output_directory: Path | None = None
) -> Path:
    """Run the experiment or its validation stages and return the results directory."""
    print("[1/6] Split normal images into training and validation sets.", flush=True)
    samples = load_samples(
        settings.dataset_root, settings.category, settings.val_fraction, settings.seed, include_test=evaluate_test
    )
    train = [sample for sample in samples if sample.split == "train"]
    validation = [sample for sample in samples if sample.split == "val"]
    test = [sample for sample in samples if sample.split == "test"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    output = output_directory if output_directory is not None else settings.output_root / settings.category / stamp
    output.mkdir(parents=True, exist_ok=False)
    status = output / "run_status.json"
    preprocessing = output / "01_preprocessing"
    detector_output = output / DETECTOR_FOLDER
    save_json(status, {"complete": False, "stage": "preprocessing"})
    save_json(
        output / "experiment.json",
        {
            "protocol": "extended",
            "dataset_root": str(settings.dataset_root),
            "category": settings.category,
            "seed": settings.seed,
            "val_fraction": settings.val_fraction,
            "methods": settings.methods,
            "threads": settings.threads,
            "gaussian_sigma": settings.gaussian_sigma,
            "heatmaps_per_type": settings.heatmaps_per_type,
            "validation_search": settings.search,
            "feature_set": settings.feature_set,
            "input_feature_dimensions": feature_dimension(settings.feature_set),
            "synthetic_validation": settings.synthetic,
            "synthetic_mode": settings.synthetic_mode,
            "pooling_top_k": settings.pooling_top_k,
            "evaluate_official_test": evaluate_test,
            "preprocessing_previews_per_split": settings.preprocessing_previews,
            "synthetic_previews": settings.synthetic_previews,
            "memory_compression": asdict(settings.memory_compression),
            "software_versions": {
                name: version(name) for name in ("numpy", "scipy", "scikit-learn", "Pillow", "matplotlib", "joblib")
            },
            "counts": {
                "train_normal": len(train),
                "val_normal": len(validation),
                "test_normal": sum(sample.label == 0 for sample in test),
                "test_anomalous": sum(sample.label == 1 for sample in test),
            },
        },
    )
    save_csv(
        output / "manifest.csv",
        [
            {
                "sample_id": sample.sample_id,
                "split": sample.split,
                "is_anomaly": sample.label,
                "defect_type": sample.defect_type,
                "mask_path": str(sample.mask_path) if sample.mask_path else "",
            }
            for sample in samples
        ],
    )
    print(f"      Training {len(train)} / Validation {len(validation)} / Test {len(test)}", flush=True)
    print(f"      Output directory {output}", flush=True)

    with threadpool_limits(limits=settings.threads):
        print("[2/6] Extract HOG + LBP, save preprocessing previews, and fit shared PCA.", flush=True)
        started = perf_counter()
        statistics = fit_gray_statistics([sample.image_path for sample in train])
        validation_raw, labels, ids, kinds = _validation_features(validation, statistics, settings, preprocessing)
        training_raw = np.stack([
            _handcrafted_features(
                load_rgb(sample.image_path), statistics, sample_id=sample.sample_id, feature_set=settings.feature_set,
                preview_folder=preprocessing / "training_normal" if index < settings.preprocessing_previews else None,
            )
            for index, sample in enumerate(train)
        ])
        reducer = FeatureReducer(max(settings.feature_dimensions)).fit(
            training_raw.reshape(-1, feature_dimension(settings.feature_set))
        )
        training_features = reducer.transform(training_raw)
        del training_raw
        validation_features = reducer.transform(validation_raw)
        del validation_raw
        save_json(preprocessing / "feature_pipeline.json", {
            "preprocessing": statistics, "pca": reducer.report(),
            "validation_normal_images": int(np.count_nonzero(labels == 0)),
            "validation_synthetic_images": int(np.count_nonzero(labels == 1)),
            "validation_images_by_kind": dict(Counter(kinds)),
            "training_and_validation_feature_seconds": perf_counter() - started,
        })
        save_pca_diagnostics(preprocessing, reducer.pca.explained_variance_ratio_, reducer.n_components)
        joblib.dump(
            {"image_statistics": statistics, "feature_set": settings.feature_set, "reducer": reducer},
            preprocessing / "feature_transform.joblib",
        )

        save_json(status, {"complete": False, "stage": "baseline_validation"})
        print("[3/6] Fit baseline detectors and calibrate thresholds on validation images.", flush=True)
        models = {}
        for method in settings.methods:
            print(f"      Fitting and calibrating {method}.", flush=True)
            model = fit_and_validate(method, training_features, validation_features, labels, settings)
            name = "memory_knn_full" if method == "memory_knn" else method
            models[name] = model
            _save_model(detector_output / name, model, labels, ids, kinds, serialize=evaluate_test)
        if settings.memory_compression.enabled and "memory_knn_full" in models:
            save_json(status, {"complete": False, "stage": "memory_compression"})
            print("[4/6] Build compressed memory banks using random sampling, greedy coreset, GA, and NSGA-II.", flush=True)
            compressed = fit_compressed_memory_models(
                training_features, validation_features, labels, models["memory_knn_full"],
                settings, output / "02_memory_compression",
            )
            for name, model in compressed.items():
                _save_model(detector_output / name, model, labels, ids, kinds, serialize=evaluate_test)
            models.update(compressed)
        else:
            print("[4/6] Skip memory-bank compression for this run.", flush=True)
        del training_features, validation_features
        _report_validation(output, models, labels, kinds)

        if evaluate_test:
            save_json(status, {"complete": False, "stage": "official_test", "models": list(models)})
            print("[5/6] Freeze models and thresholds, then score the official test images.", flush=True)
            _evaluate(test, statistics, reducer, models, settings, output)
        else:
            print("[5/6] Finish after validation.", flush=True)

    save_json(status, {
        "complete": True, "stage": "finished" if evaluate_test else "validation_finished", "models": list(models),
    })
    print("[6/6] Saved the experiment results.", flush=True)
    return output
