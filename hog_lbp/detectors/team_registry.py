"""Register team detectors here to include them in tuning, color studies, and official reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ._common import Detector, team_fit_subset
from .gaussian_mixture import GaussianMixtureDetector
from .kmeans import KMeansDetector
from .memory_bank import build_team_knn_bank
from .one_class_svm import OneClassSVMDetector
from .pca_reconstruction import TeamPCAReconstructionDetector
from .team_distance import TeamNearestBankDetector

if TYPE_CHECKING:
    from ..config import Settings, TeamSettings

GridValue = int | float


class TeamDetector(Detector, Protocol):
    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        """Return one anomaly score per image and patch, with higher scores indicating anomalies."""
        ...


@dataclass(frozen=True)
class TeamModelSpec:
    """Each detector searches a single parameter on a fixed set of normal vectors."""

    report_name: str
    parameter: str
    grid: Callable[[TeamSettings], Sequence[GridValue]]
    fit: Callable[[np.ndarray, GridValue, Settings], TeamDetector]
    prepare: Callable[[np.ndarray, Settings], tuple[np.ndarray, dict]] | None = None
    note: Callable[[TeamDetector, int], str] | None = None


def _greedy_bank(maps: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict]:
    train = maps.reshape(-1, maps.shape[-1])
    ratio = settings.team.knn_memory_ratio
    print(f"      Building the shared {100 * ratio:g}% k-NN baseline bank.", flush=True)
    return build_team_knn_bank(train, settings.seed, ratio), {"memory_ratio": ratio, "memory_sampler": "greedy"}


def _full_bank(maps: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict]:
    """Retain every standardized training patch in its original order and feature dimension."""
    train = maps.reshape(-1, maps.shape[-1])
    return np.ascontiguousarray(train, dtype=np.float32), {
        "memory_sampler": "full", "memory_ratio": 1.0, "bank_vectors": len(train), "training_vectors": len(train),
        "bank_source": "normal_training_patches",
    }


TEAM_DETECTORS = {
    "pca": TeamModelSpec(
        "pca", "n_components", lambda team: team.pca_grid,
        lambda vectors, value, settings: TeamPCAReconstructionDetector.fit(vectors, value),
        note=lambda model, count: f"{model.n_components} components",
    ),
    "kmeans": TeamModelSpec(
        "kmeans", "n_clusters", lambda team: team.kmeans_grid,
        lambda vectors, value, settings: KMeansDetector.fit(vectors, value, settings.seed, team_protocol=True),
    ),
    "memory_knn": TeamModelSpec(
        "knn", "k", lambda team: team.knn_grid,
        lambda vectors, value, settings: TeamNearestBankDetector.fit(vectors, value),
        prepare=_greedy_bank, note=lambda model, count: f"{count} memory vectors (greedy)",
    ),
    "one_class_svm": TeamModelSpec(
        "one_class_svm", "kernel_scale", lambda team: team.svm_kernel_scale_grid,
        lambda vectors, value, settings: OneClassSVMDetector.fit(vectors, settings.team.svm_nu, value),
        note=lambda model, count: f"{len(model.support_vectors)} support vectors from {count} patches",
    ),
    "gmm": TeamModelSpec(
        "gmm", "n_components", lambda team: team.gmm_components_grid,
        lambda vectors, value, settings: GaussianMixtureDetector.fit(
            vectors, value, settings.team.gmm_reg_fraction, seed=settings.seed),
        note=lambda model, count: f"{model.em_iterations} EM iterations on {count} patches",
    ),
}


def team_model_spec(method: str, team: TeamSettings) -> TeamModelSpec:
    spec = TEAM_DETECTORS[method]
    if method == "memory_knn" and team.knn_baseline == "full":
        return TeamModelSpec("knn_full", spec.parameter, spec.grid, spec.fit, prepare=_full_bank,
                             note=lambda model, count: f"{count} memory vectors (full)")
    return spec


@dataclass
class TeamCandidate:
    name: str
    parameter: str
    value: GridValue
    params: dict
    detector: TeamDetector
    fit_seconds: float
    preparation_seconds: float
    training_vectors: int
    note: str


def fitted_candidates(training_maps: np.ndarray, settings: Settings) -> Iterator[TeamCandidate]:
    """Reuse the seeded fit subset and build each detector's optional bank once per feature set."""
    train = training_maps.reshape(-1, training_maps.shape[-1])
    if not train.size or not np.isfinite(train).all():
        raise ValueError("Team detectors require nonempty, finite normal training patches.")
    subsets = {}
    budgets = {"one_class_svm": settings.team.svm_fit_patches, "gmm": settings.team.gmm_fit_patches}
    for method in settings.methods:
        spec = team_model_spec(method, settings.team)
        preparation_seconds = 0.0
        extra_params = {}
        if spec.prepare is None:
            limit = budgets.get(method, settings.team.max_fit_patches)
            if limit not in subsets:
                started = perf_counter()
                subset = team_fit_subset(train, settings.seed, limit).astype(np.float32, copy=False)
                subsets[limit] = (subset, perf_counter() - started)
            vectors, preparation_seconds = subsets[limit]
            extra_params = {"fit_vectors": len(vectors)}
        else:
            started = perf_counter()
            vectors, extra_params = spec.prepare(training_maps, settings)
            preparation_seconds = perf_counter() - started
        for value in dict.fromkeys(spec.grid(settings.team)):
            started = perf_counter()
            detector = spec.fit(vectors, value, settings)
            seconds = perf_counter() - started + preparation_seconds
            yield TeamCandidate(
                spec.report_name, spec.parameter, value,
                {spec.parameter: value, **extra_params, **getattr(detector, "fit_metadata", {})}, detector,
                seconds, preparation_seconds, len(vectors), spec.note(detector, len(vectors)) if spec.note else "",
            )
