"""Tune and calibrate team models using normal and synthetic validation images."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from .calibration import bounded_threshold, calibration_row, nominal_fpr, validation_predictions
from .config import Settings
from .detectors.team_registry import TeamDetector, fitted_candidates
from .reporting import save_csv, save_json
from .team_reporting import save_team_tuning
from .team_scoring import full_bank_validation_grids, score_team_features, smooth_patch_scores


@dataclass
class Choice:
    detector: TeamDetector
    params: dict
    threshold: float
    fit_seconds: float
    mean_auroc: float
    examples: list[tuple]
    validation_scores: np.ndarray
    calibration: dict
    image_auroc: float
    pixel_auroc: float
    validation_seconds: float
    scoring_ms: float
    other_candidate_fit_seconds: float = 0.0


@dataclass
class ValidationBatch:
    features: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    synthetic_images: np.ndarray

    @classmethod
    def from_data(cls, data: dict) -> "ValidationBatch":
        features = np.concatenate((data["val"], data["syn"]))
        normal_count = len(data["val"])
        synthetic_masks = data["syn_masks"].astype(bool, copy=False)
        normal_masks = np.zeros((normal_count, *synthetic_masks.shape[1:]), dtype=bool)
        return cls(features, np.arange(len(features)) >= normal_count,
                   np.concatenate((normal_masks, synthetic_masks)), data["syn_images"])

    def evaluate(self, detector, params: dict, build_seconds: float, settings: Settings,
                 *, grids: np.ndarray | None = None, shared_scoring_seconds: float = 0.0) -> Choice:
        """Evaluate the full maps and set this candidate's threshold using only validation normals."""
        started = perf_counter()
        if grids is None:
            _, pixels, scores, milliseconds = score_team_features(detector, self.features, settings)
        else:
            pixels, scores = smooth_patch_scores(grids, settings.team.crop, settings.gaussian_sigma)
            milliseconds = 1000 * (shared_scoring_seconds + perf_counter() - started) / len(scores)
        image_auc = float(roc_auc_score(self.labels, scores))
        pixel_auc = float(roc_auc_score(self.masks.ravel(), pixels.ravel()))
        calibration = _calibrate(scores, self.labels, settings)
        start = len(scores) - len(self.synthetic_images)
        examples = [
            (image, self.masks[start + i], pixels[start + i].copy(), f"synthetic #{i}")
            for i, image in enumerate(self.synthetic_images[:settings.team.n_examples])
        ]
        return Choice(detector, params, calibration["threshold"], build_seconds, (image_auc + pixel_auc) / 2,
                      examples, scores, calibration, image_auc, pixel_auc, perf_counter() - started, milliseconds)


def _calibrate(scores: np.ndarray, labels: np.ndarray, settings: Settings) -> dict:
    normal_scores = scores[~labels]
    if settings.team.target_fpr is None:
        quantile = settings.team.threshold_quantile
        target_fpr = nominal_fpr(quantile)
        threshold = float(np.quantile(normal_scores, quantile, method="linear"))
        method, interpolation = "normal_quantile", "linear"
    else:
        target_fpr = settings.team.target_fpr
        quantile = 1 - target_fpr
        threshold = bounded_threshold(normal_scores, target_fpr)
        method, interpolation = "fpr_budget", "observed_order_statistic"
    return calibration_row(
        scores, labels, threshold=threshold, method=method, normal_quantile=quantile,
        target_fpr=target_fpr, quantile_method=interpolation,
    )


def team_validation_predictions(
    data: dict, labels: np.ndarray, scores: np.ndarray, threshold: float
) -> list[dict]:
    """Preserve each score and its source, including synthetic images paired to real validation normals."""
    normal_paths = data["val_paths"].tolist()
    synthetic_paths = data["val_paths"][data["syn_sources"]].tolist()
    synthetic_kinds = data["syn_kinds"].tolist()
    ids = normal_paths + [f"{path}#synthetic-{kind}" for path, kind in zip(synthetic_paths, synthetic_kinds, strict=True)]
    kinds = ["normal"] * len(normal_paths) + synthetic_kinds
    return validation_predictions(ids, normal_paths + synthetic_paths, kinds, labels, scores, threshold)


def _report_calibration(
    output: Path, choices: dict[str, Choice], data: dict, labels: np.ndarray,
    candidates: list[dict], candidate_scores: list[dict], selected_values: dict[str, str],
) -> None:
    for table in (candidates, candidate_scores):
        for row in table:
            row["selected"] = row["value"] == selected_values[row["model"]]
    save_csv(output / "tuning_calibration.csv", candidates)
    save_csv(output / "tuning_validation_scores.csv", candidate_scores)
    winners = {row["model"]: row for row in candidates if row["selected"]}
    save_csv(output / "validation_calibration.csv", list(winners.values()))
    kinds = np.concatenate([np.full(len(data["val_paths"]), "normal"), data["syn_kinds"]])
    type_rows = []
    for name, choice in choices.items():
        save_csv(
            output / "03_detectors" / name / "validation_scores.csv",
            team_validation_predictions(data, labels, choice.validation_scores, choice.threshold),
        )
        selected = choice.calibration
        for kind in sorted(set(data["syn_kinds"].tolist())):
            subset = (~labels) | (kinds == kind)
            scores = choice.validation_scores[subset]
            type_rows.append({
                "model": name, "synthetic_kind": kind,
                "image_auroc": float(roc_auc_score(labels[subset], scores)),
                **calibration_row(
                    scores, labels[subset], threshold=choice.threshold,
                    method=selected["calibration_method"], normal_quantile=selected["normal_quantile"],
                    target_fpr=selected["target_fpr"], quantile_method=selected["quantile_method"],
                ),
            })
    save_csv(output / "validation_calibration_by_kind.csv", type_rows)


def tune_team_models(data: dict, settings: Settings, output: Path) -> dict[str, Choice]:
    batch = ValidationBatch.from_data(data)
    rows, choices, selected_values = [], {}, {}
    elapsed, grid_fit = {}, {}
    full_grids = {}
    shared_seconds = 0.0
    calibration_candidates, candidate_scores = [], []
    for candidate in fitted_candidates(data["train"], settings):
        name, param, value = candidate.name, candidate.parameter, candidate.value
        elapsed.setdefault(name, 0.0)
        grid_fit.setdefault(name, candidate.preparation_seconds)
        grid_fit[name] += candidate.fit_seconds - candidate.preparation_seconds
        if name == "knn_full" and not full_grids:
            print("      Searching the full bank for all validation neighbor counts.", flush=True)
            started = perf_counter()
            full_grids = full_bank_validation_grids(candidate.detector, batch.features, settings.team.knn_grid)
            shared_seconds = perf_counter() - started
            elapsed[name] += shared_seconds
        choice = batch.evaluate(candidate.detector, candidate.params, candidate.fit_seconds, settings,
                                grids=full_grids.pop(value) if name == "knn_full" else None,
                                shared_scoring_seconds=shared_seconds)
        elapsed[name] += choice.validation_seconds
        header = {"model": name, "param": param, "value": str(value)}
        rows.append({
            **header, "image_auroc": choice.image_auroc, "pixel_auroc": choice.pixel_auroc, "mean_auroc": choice.mean_auroc,
            "fit_seconds": candidate.fit_seconds, "ms_per_image": choice.scoring_ms,
            "memory_mb": candidate.detector.storage_bytes / 1e6, "note": candidate.note,
        })
        calibration_candidates.append({**header, **choice.calibration})
        candidate_scores.extend(
            {**header, **row} for row in team_validation_predictions(data, batch.labels, choice.validation_scores, choice.threshold)
        )
        print(f"      {name} {param}={value}: image {choice.image_auroc:.4f}, pixel {choice.pixel_auroc:.4f}", flush=True)
        if name not in choices or choice.mean_auroc > choices[name].mean_auroc:
            choices[name] = choice
            selected_values[name] = str(value)
    for name, winner in choices.items():
        winner.validation_seconds = elapsed[name]
        winner.other_candidate_fit_seconds = max(0.0, grid_fit[name] - winner.fit_seconds)
    best = {name: choice.params for name, choice in choices.items()}
    best["selection"] = "Maximize mean validation AUROC across image and pixel scores."
    save_team_tuning(output, rows, best, {name: choice.examples for name, choice in choices.items()})
    save_json(output / "frozen_thresholds.json", {name: choice.threshold for name, choice in choices.items()})
    _report_calibration(output, choices, data, batch.labels, calibration_candidates, candidate_scores, selected_values)
    return choices
