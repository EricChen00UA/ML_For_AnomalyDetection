"""Non-dominated sorting, crowding distance, and Pareto archiving for NSGA-II."""

import numpy as np

from ._fitness import Candidate


def rank_and_crowding(population: list[Candidate]) -> tuple[np.ndarray, np.ndarray]:
    """Return each candidate's zero-based front rank and normalized crowding distance."""
    auroc = np.asarray([candidate.auroc for candidate in population])
    counts = np.asarray([candidate.count for candidate in population])
    dominates = (
        (auroc[:, None] >= auroc[None, :])
        & (counts[:, None] <= counts[None, :])
        & ((auroc[:, None] > auroc[None, :]) | (counts[:, None] < counts[None, :]))
    )
    dominated_by = dominates.sum(axis=0)
    ranks = np.empty(len(population), dtype=np.intp)
    crowding = np.zeros(len(population))
    rank = 0
    front = np.flatnonzero(dominated_by == 0)
    while front.size:
        ranks[front] = rank
        crowding[front] = _crowding_distance(auroc[front], counts[front])
        # Remove this front. The remaining candidates without dominators form the next front.
        dominated_by[front] = -1
        dominated_by -= dominates[front].sum(axis=0)
        front = np.flatnonzero(dominated_by == 0)
        rank += 1
    return ranks, crowding


def _crowding_distance(auroc: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if auroc.size <= 2:
        return np.full(auroc.size, np.inf)
    distance = np.zeros(auroc.size)
    for values in (auroc, counts):
        order = np.argsort(values, kind="stable")
        values = values[order]
        span = values[-1] - values[0]
        if span > 0:
            distance[order[[0, -1]]] = np.inf
            distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def update_archive(archive: dict[int, Candidate], population: list[Candidate]) -> None:
    """Keep the best AUROC observed for each bank size."""
    for candidate in population:
        current = archive.get(candidate.count)
        if current is None or candidate.auroc > current.auroc:
            archive[candidate.count] = candidate


def archived_front(archive: dict[int, Candidate]) -> list[Candidate]:
    """Return non-dominated solutions by increasing bank size, one per objective pair."""
    front = []
    best_auroc = -1.0
    for count in sorted(archive):
        candidate = archive[count]
        if candidate.auroc > best_auroc:
            front.append(candidate)
            best_auroc = candidate.auroc
    return front
