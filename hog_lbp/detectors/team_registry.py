"""Register team detectors here to include them in tuning, color studies, and official reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ._common import Detector, team_fit_subset
from .kmeans import KMeansDetector
from .memory_bank import build_team_knn_bank
from .pca_reconstruction import TeamPCAReconstructionDetector
from .team_distance import TeamNearestBankDetector

if TYPE_CHECKING:
    from ..config import Settings, TeamSettings


class TeamDetector(Detector, Protocol):
    def score_batch(self, feature_maps: np.ndarray) -> np.ndarray:
        """Return one anomaly score per image and patch, with higher scores indicating anomalies."""
        ...


@dataclass(frozen=True)
class TeamModelSpec:
    """The factory receives normal vectors, one grid value, and the seed."""

    report_name: str
    parameter: str
    grid: Callable[[TeamSettings], Sequence[int | float]]
    fit: Callable[[np.ndarray, int | float, int], TeamDetector]
    prepare: Callable[[np.ndarray, Settings], tuple[np.ndarray, dict]] | None = None
    note: Callable[[TeamDetector, int], str] | None = None


def _greedy_bank(train: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict]:
    ratio = settings.team.knn_memory_ratio
    print(f"      Building the shared {100 * ratio:g}% k-NN baseline bank.", flush=True)
    return build_team_knn_bank(train, settings.seed, ratio), {"memory_ratio": ratio, "memory_sampler": "greedy"}


def _full_bank(train: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict]:
    """Retain every standardized training patch in its original order and feature dimension."""
    return np.ascontiguousarray(train, dtype=np.float32), {
        "memory_sampler": "full", "memory_ratio": 1.0, "bank_vectors": len(train), "training_vectors": len(train),
        "bank_source": "normal_training_patches",
    }


TEAM_DETECTORS = {
    "pca": TeamModelSpec(
        "pca", "n_components", lambda team: team.pca_grid,
        lambda vectors, value, seed: TeamPCAReconstructionDetector.fit(vectors, value),
        note=lambda model, count: f"{model.n_components} components",
    ),
    "kmeans": TeamModelSpec(
        "kmeans", "n_clusters", lambda team: team.kmeans_grid,
        lambda vectors, value, seed: KMeansDetector.fit(vectors, value, seed, team_protocol=True),
    ),
    "memory_knn": TeamModelSpec(
        "knn", "k", lambda team: team.knn_grid,
        lambda vectors, value, seed: TeamNearestBankDetector.fit(vectors, value),
        prepare=_greedy_bank, note=lambda model, count: f"{count} memory vectors (greedy)",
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
    value: int | float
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
    subset = None
    subset_seconds = 0.0
    for method in settings.methods:
        spec = team_model_spec(method, settings.team)
        preparation_seconds = 0.0
        extra_params = {}
        if spec.prepare is None:
            if subset is None:
                started = perf_counter()
                subset = team_fit_subset(train, settings.seed, settings.team.max_fit_patches).astype(np.float32, copy=False)
                subset_seconds = perf_counter() - started
            vectors = subset
            preparation_seconds = subset_seconds
        else:
            started = perf_counter()
            vectors, extra_params = spec.prepare(train, settings)
            preparation_seconds = perf_counter() - started
        for value in dict.fromkeys(spec.grid(settings.team)):
            started = perf_counter()
            detector = spec.fit(vectors, value, settings.seed)
            seconds = perf_counter() - started + preparation_seconds
            yield TeamCandidate(
                spec.report_name, spec.parameter, value, {spec.parameter: value, **extra_params}, detector,
                seconds, preparation_seconds, len(vectors), spec.note(detector, len(vectors)) if spec.note else "",
            )
