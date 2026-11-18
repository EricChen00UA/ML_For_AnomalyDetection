"""NSGA-II (Deb et al., IEEE TEC 2002) for memory-bank selection with two objectives (step 5).
多目標最佳化：同時要「偵測準」和「記憶庫小」，兩者互相衝突，所以不把它們合成一個分數，
而是找出一整組 Pareto front：front 上任何一個解，都無法在不犧牲另一個目標的情況下再變更好。
    objective 1 = 1 - validation AUROC   (minimise)
    objective 2 = kept fraction          (minimise)
Main parts: non-dominated sorting (rank), crowding distance (spread), crowded binary tournament,
elitist (mu + lambda) survivor selection; the hypervolume of the front tracks progress.
Crossover and mutation are the same operators as in ga.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from .ga import make_children, random_population


def non_dominated_sort(objectives: np.ndarray) -> list[np.ndarray]:
    """Split solutions into fronts: front 0 is dominated by nobody, front 1 only by front 0, ...
    a dominates b  <=>  a is no worse than b in every objective and better in at least one."""
    f = np.asarray(objectives)
    dominates = (np.all(f[:, None, :] <= f[None, :, :], axis=2)
                 & np.any(f[:, None, :] < f[None, :, :], axis=2))   # dominates[i, j]: i dominates j
    n_dominators = dominates.sum(axis=0)
    fronts = []
    current = np.flatnonzero(n_dominators == 0)
    while current.size:
        fronts.append(current)
        n_dominators[current] = -1                       # take the front out
        n_dominators -= dominates[current].sum(axis=0)   # its members no longer dominate anyone
        current = np.flatnonzero(n_dominators == 0)
    return fronts


def crowding_distance(objectives: np.ndarray) -> np.ndarray:
    """How isolated every solution of ONE front is (sum of normalised gaps to its neighbours).
    The end points get infinity, so the extremes of the front are always kept."""
    f = np.asarray(objectives, dtype=float)
    n, m = f.shape
    distance = np.zeros(n)
    if n <= 2:
        distance[:] = np.inf
        return distance
    for j in range(m):
        order = np.argsort(f[:, j], kind="stable")
        span = f[order[-1], j] - f[order[0], j]
        distance[order[0]] = distance[order[-1]] = np.inf
        if span > 0:
            distance[order[1:-1]] += (f[order[2:], j] - f[order[:-2], j]) / span
    return distance


def rank_and_crowding(objectives: np.ndarray):
    rank = np.empty(len(objectives), dtype=int)
    crowd = np.empty(len(objectives))
    for r, front in enumerate(non_dominated_sort(objectives)):
        rank[front] = r
        crowd[front] = crowding_distance(objectives[front])
    return rank, crowd


def crowded_tournament(rank, crowd, n_winners: int, rng: np.random.Generator) -> np.ndarray:
    """Binary tournament: the lower rank wins; with equal rank the larger crowding distance wins."""
    a = rng.integers(0, len(rank), n_winners)
    b = rng.integers(0, len(rank), n_winners)
    a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(a_wins, a, b)


def survivor_selection(objectives: np.ndarray, size: int) -> np.ndarray:
    """Keep `size` solutions: whole fronts first, then the most spread-out part of the last front."""
    chosen: list[int] = []
    for front in non_dominated_sort(objectives):
        if len(chosen) + len(front) <= size:
            chosen.extend(front.tolist())
        else:
            crowd = crowding_distance(objectives[front])
            chosen.extend(front[np.argsort(-crowd)][: size - len(chosen)].tolist())
            break
    return np.array(chosen)


def hypervolume_2d(objectives: np.ndarray, reference=(1.0, 1.0)) -> float:
    """Area dominated by the points (minimisation), bounded by the reference point; larger = better."""
    pts = np.asarray(objectives, dtype=float)
    pts = pts[np.all(pts < np.asarray(reference), axis=1)]
    if not len(pts):
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]   # sort by objective 1, then objective 2
    area, best_y = 0.0, reference[1]
    for x, y in pts:                                # sweep from left to right
        if y < best_y:
            area += (reference[0] - x) * (best_y - y)
            best_y = y
    return float(area)


@dataclass
class NSGA2Result:
    front: np.ndarray                  # genomes of the final Pareto front (n_front, n_bits)
    front_objectives: np.ndarray       # (n_front, 2)
    population: np.ndarray             # final population (for plots)
    population_objectives: np.ndarray
    history: list = field(default_factory=list)


def run_nsga2(objective_fn, n_bits: int, cfg: dict, rng: np.random.Generator,
              reference=(1.0, 1.0), desc: str = "NSGA-II") -> NSGA2Result:
    size = int(cfg["population"])
    mutation_prob = cfg.get("mutation_prob") or 1.0 / n_bits
    population = random_population(size, n_bits, cfg["init_density"], rng)
    objectives = np.array([objective_fn(g) for g in population])
    history = []

    def record(generation: int) -> None:
        front = non_dominated_sort(objectives)[0]
        history.append({"generation": generation,
                        "hypervolume": hypervolume_2d(objectives[front], reference),
                        "front_size": int(len(front)),
                        "best_auroc": float(1 - objectives[front, 0].min()),
                        "min_kept_fraction": float(objectives[front, 1].min())})

    record(0)
    for generation in tqdm(range(1, int(cfg["generations"]) + 1), desc=desc, leave=False):
        rank, crowd = rank_and_crowding(objectives)
        parents_a = crowded_tournament(rank, crowd, size, rng)
        parents_b = crowded_tournament(rank, crowd, size, rng)
        children = make_children(population, parents_a, parents_b, cfg["crossover_prob"],
                                 mutation_prob, rng)
        child_objectives = np.array([objective_fn(g) for g in children])
        union = np.vstack([population, children])           # parents + children compete together
        union_obj = np.vstack([objectives, child_objectives])
        _, unique = np.unique(union, axis=0, return_index=True)
        if len(unique) >= size:                             # drop duplicate genomes (keeps diversity)
            unique = np.sort(unique)
            union, union_obj = union[unique], union_obj[unique]
        keep = survivor_selection(union_obj, size)
        population, objectives = union[keep], union_obj[keep]
        record(generation)
    front = non_dominated_sort(objectives)[0]
    return NSGA2Result(population[front].copy(), objectives[front].copy(), population, objectives,
                       history)


def pick_spread(front_objectives: np.ndarray, n: int) -> np.ndarray:
    """Up to n front members spread evenly along objective 2 (memory size)."""
    order = np.argsort(front_objectives[:, 1], kind="stable")
    if len(order) <= n:
        return order
    return order[np.unique(np.linspace(0, len(order) - 1, n).round().astype(int))]
