"""Fit models on normal data and select parameters and thresholds before official testing."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from .calibration import calibration_row, nominal_fpr
from .config import MODEL_KEYS, Settings
from .detectors import Detector, fit_detector
from .detectors.memory_knn import MemoryKNNDetector
from .pooling import pool_scores


@dataclass(frozen=True)
class FittedModel:
    detector: Detector
    parameters: dict
    threshold: float
    fit_seconds: float
    selection_seconds: float
    validation_scores: np.ndarray
    search_rows: list[dict]
    candidate_scores: list[np.ndarray]

    @property
    def feature_dimension(self) -> int:
        return self.parameters["pca_components"]

    @property
    def selected_validation(self) -> dict:
        """Return the validation row for the frozen model."""
        return next(
            row for row in self.search_rows
            if all(row.get(name) == value for name, value in self.parameters.items())
        )


def _calibration_rows(
    detector: Detector,
    validation: np.ndarray,
    labels: np.ndarray,
    parameters: dict,
    quantiles: list[float],
    top_k_values: list[int],
    max_false_positive_rate: float,
    fit_seconds: float,
) -> tuple[dict[int, np.ndarray], list[dict]]:
    """Compute local scores once, then compare aggregation and threshold choices."""
    dimensions = parameters["pca_components"]
    maps = [detector.score(image[..., :dimensions]) for image in validation]
    score_sets = {top_k: np.asarray([pool_scores(patches, top_k) for patches in maps]) for top_k in top_k_values}
    rows = []
    for top_k, scores in score_sets.items():
        normal_scores, abnormal_scores = scores[labels == 0], scores[labels == 1]
        auroc = float(roc_auc_score(labels, scores)) if abnormal_scores.size else None
        for quantile in quantiles:
            threshold = float(np.quantile(normal_scores, quantile, method="higher"))
            calibration = calibration_row(
                scores, labels, threshold=threshold, method="normal_quantile", normal_quantile=quantile,
                target_fpr=max_false_positive_rate, quantile_method="higher",
            )
            fpr = calibration["fpr"]
            recall = calibration["recall"]
            rows.append({
                **parameters,
                "normal_quantile": quantile,
                "pool_top_k": top_k,
                "threshold": threshold,
                "validation_auroc": auroc,
                "validation_recall": recall,
                "validation_false_positive_rate": fpr,
                "validation_max_false_positive_rate": max_false_positive_rate,
                "meets_false_positive_budget": fpr <= max_false_positive_rate + 1e-12,
                "validation_balanced_accuracy": (recall + 1 - fpr) / 2 if recall is not None else None,
                "model_storage_bytes": detector.storage_bytes,
                "fit_seconds": fit_seconds,
                **calibration,
            })
    return score_sets, rows


def fit_and_validate(
    method: str,
    train: np.ndarray,
    validation: np.ndarray,
    labels: np.ndarray,
    settings: Settings,
) -> FittedModel:
    """Choose pooling and calibration using recall within the validation false-positive budget."""
    started = perf_counter()
    parameter_name = MODEL_KEYS[method]
    grid_search = settings.search == "grid"
    if grid_search:
        if not np.any(labels == 1) or not np.any(labels == 0):
            raise ValueError("Grid search requires both normal and synthetic defect images in the validation set.")
        model_values = sorted(set(settings.grid[parameter_name]))
        quantiles = sorted(set(settings.grid["normal_quantiles"]))
    else:
        model_values = [settings.models[parameter_name]]
        quantiles = [settings.normal_quantile]
    top_k_values = sorted(set(settings.pooling_top_k))
    if not np.any(labels == 1):
        top_k_values = top_k_values[:1]
    max_fpr = nominal_fpr(settings.normal_quantile)

    best_key = None
    search_rows = []
    candidate_scores = []
    for dimensions, value in product(settings.feature_dimensions, model_values):
        if method == "pca" and value >= dimensions:
            continue  # Reconstruction must retain fewer components than the input dimension.
        patches = train[..., :dimensions].reshape(-1, dimensions)
        model_options = {**settings.models, parameter_name: value}
        fit_started = perf_counter()
        detector = fit_detector(method, patches, seed=settings.seed, **model_options)
        fit_seconds = perf_counter() - fit_started
        parameters = {"pca_components": dimensions, parameter_name: value}
        if method == "memory_knn":
            parameters.update(
                bank_strategy="full", bank_source="normal_training_patches",
                bank_vectors=len(patches), training_vectors=len(patches),
            )
        score_sets, rows = _calibration_rows(
            detector, validation, labels, parameters, quantiles, top_k_values, max_fpr, fit_seconds
        )
        search_rows.extend(rows)
        candidate_scores.extend(score_sets[row["pool_top_k"]] for row in rows)
        for row in rows:
            if not row["meets_false_positive_budget"]:
                continue
            rank = (
                row["validation_recall"] or 0.0,
                row["validation_auroc"] or 0.0,
                -row["validation_false_positive_rate"],
            )
            if best_key is None or rank > best_key:
                best_key = rank
                best_detector = detector
                best_parameters = {
                    **parameters, "normal_quantile": row["normal_quantile"], "pool_top_k": row["pool_top_k"]
                }
                best_threshold = row["threshold"]
                best_fit_seconds = fit_seconds
                best_scores = score_sets[row["pool_top_k"]]

    if best_key is None:
        raise ValueError(f"No valid candidate for {method} met the validation false-positive budget.")
    return FittedModel(
        best_detector,
        best_parameters,
        best_threshold,
        best_fit_seconds,
        perf_counter() - started,
        best_scores,
        search_rows,
        candidate_scores,
    )


def fit_memory_variant(
    bank: np.ndarray,
    reference: FittedModel,
    validation: np.ndarray,
    labels: np.ndarray,
    *,
    strategy: str,
    source: str,
) -> FittedModel:
    """Calibrate a bank with the full bank's feature space, pooling, and threshold quantile."""
    started = perf_counter()
    parameters = {
        **reference.parameters,
        "bank_strategy": strategy,
        "bank_source": source,
        "bank_vectors": len(bank),
    }
    detector = MemoryKNNDetector.fit(bank, parameters["neighbors"])
    fit_seconds = perf_counter() - started
    max_fpr = reference.selected_validation["validation_max_false_positive_rate"]
    quantile = parameters["normal_quantile"]
    quantiles = [quantile, 1 - max_fpr] if quantile < 1 - max_fpr else [quantile]
    score_sets, rows = _calibration_rows(
        detector, validation, labels, parameters, quantiles, [parameters["pool_top_k"]], max_fpr, fit_seconds,
    )
    # A low reference quantile can meet the budget through ties that disappear after compression.
    selected = next(row for row in rows if row["meets_false_positive_budget"])
    parameters["normal_quantile"] = selected["normal_quantile"]
    return FittedModel(
        detector, parameters, selected["threshold"], fit_seconds, perf_counter() - started,
        score_sets[parameters["pool_top_k"]], rows, [score_sets[row["pool_top_k"]] for row in rows],
    )
