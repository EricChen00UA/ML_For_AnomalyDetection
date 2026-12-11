"""Select memory-bank subsets from candidate centers with GA and NSGA-II."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ._fitness import Candidate, ValidationFitness
from ._pareto import archived_front, rank_and_crowding, update_archive


@dataclass(frozen=True)
class SearchFinalist:
    """A unique candidate bank ready for full validation."""

    indices: np.ndarray
    sampled_validation_auroc: float


@dataclass(frozen=True)
class OptimizationResult:
    """Sampled-validation finalists, generation histories, the NSGA-II front, and timings."""

    ga_finalists: tuple[SearchFinalist, ...]
    nsga_finalists: tuple[SearchFinalist, ...]
    ga_history: list[dict[str, int | float]]
    nsga_history: list[dict[str, int | float]]
    pareto_front: list[dict[str, int | float | str]]
    pareto_indices: list[np.ndarray]
    fitness_patches_per_image: int
    fitness_pool_top_k: int
    distance_precompute_seconds: float
    initialization_seconds: float
    ga_seconds: float
    nsga_seconds: float

    @property
    def ga_indices(self) -> np.ndarray:
        """Return the sampled-validation GA winner's candidate indices."""
        return self.ga_finalists[0].indices

    @property
    def nsga_indices(self) -> np.ndarray:
        """Return the sampled-validation NSGA-II winner's candidate indices."""
        return self.nsga_finalists[0].indices


def optimize_subsets(
    pool: np.ndarray,
    validation: np.ndarray,
    labels: np.ndarray,
    *,
    neighbors: int,
    seed: int,
    min_vectors: int,
    max_vectors: int,
    population_size: int,
    generations: int,
    fitness_patches_per_image: int,
    ga_penalty: float,
    pool_top_k: int = 1,
    rerank_top_candidates: int = 4,
) -> OptimizationResult:
    """Run two evolutionary searches on normal and synthetic defect validation images.

    ``pool`` contains K-means centers and ``validation`` contains N x H x W x D feature maps.
    The algorithms share a validation distance table and initial population, then evolve
    independently. Search times cover evolution. Precomputation and initial scoring have
    separate timings. GA keeps the highest-ranked distinct subsets it visited. NSGA-II keeps
    the archived non-dominated subsets with the highest sampled AUROC for full validation.
    """
    pool = np.asarray(pool, dtype=np.float32)
    validation = np.asarray(validation, dtype=np.float32)
    labels = np.asarray(labels)
    if pool.ndim != 2 or 0 in pool.shape:
        raise ValueError("The candidate memory bank must be a nonempty 2D matrix of centers.")
    if validation.ndim != 4 or 0 in validation.shape or validation.shape[-1] != pool.shape[-1]:
        raise ValueError("Validation features must be a nonempty N x H x W x D array matching the center dimension.")
    if labels.shape != (len(validation),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Each validation image must have a label of 0 or 1.")
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("Evolutionary search requires both normal and synthetic defect images in the validation set.")
    integers = (
        neighbors, seed, min_vectors, max_vectors, population_size, generations,
        fitness_patches_per_image, pool_top_k, rerank_top_candidates,
    )
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in integers):
        raise ValueError("Search counts, the random seed, and the generation count must be integers.")
    if not 1 <= neighbors <= min_vectors <= max_vectors <= len(pool):
        raise ValueError("Require 1 <= neighbors <= min_vectors <= max_vectors <= candidate center count.")
    if seed < 0 or population_size < 2 or generations < 1 or fitness_patches_per_image < 0:
        raise ValueError("Require a nonnegative seed and patch cap, a population of at least two, and one or more generations.")
    if pool_top_k < 1 or rerank_top_candidates < 1:
        raise ValueError("Image pooling k and the reranking shortlist size must be positive.")
    if not isinstance(ga_penalty, (int, float, np.integer, np.floating)) or not np.isfinite(ga_penalty) or ga_penalty < 0:
        raise ValueError("The GA bank-size penalty must be finite and nonnegative.")

    started = perf_counter()
    fitness = ValidationFitness(
        pool, validation, labels.astype(np.uint8), neighbors, fitness_patches_per_image, pool_top_k
    )
    distance_seconds = perf_counter() - started

    started = perf_counter()
    init_seed, ga_seed, nsga_seed = np.random.SeedSequence(seed).spawn(3)
    initial_rng = np.random.default_rng(init_seed)
    cache: dict[bytes, float] = {}
    initial = []
    for count in np.linspace(min_vectors, max_vectors, num=population_size, dtype=np.intp):
        mask = np.zeros(len(pool), dtype=bool)
        mask[initial_rng.choice(len(pool), size=count, replace=False)] = True
        initial.append(fitness.evaluate(mask, cache))
    initialization_seconds = perf_counter() - started
    limits = (min_vectors, max_vectors)

    started = perf_counter()
    ga_shortlist, ga_history = _run_ga(
        initial, fitness, cache.copy(), generations, limits, ga_penalty,
        np.random.default_rng(ga_seed), rerank_top_candidates,
    )
    ga_seconds = perf_counter() - started

    started = perf_counter()
    front, nsga_history = _run_nsga(
        initial, fitness, cache, generations, limits, np.random.default_rng(nsga_seed)
    )
    nsga_seconds = perf_counter() - started
    nsga_shortlist = sorted(front, key=lambda candidate: (-candidate.auroc, candidate.count))[:rerank_top_candidates]
    return OptimizationResult(
        ga_finalists=tuple(SearchFinalist(np.flatnonzero(item.mask), item.auroc) for item in ga_shortlist),
        nsga_finalists=tuple(SearchFinalist(np.flatnonzero(item.mask), item.auroc) for item in nsga_shortlist),
        ga_history=ga_history,
        nsga_history=nsga_history,
        pareto_front=[
            {
                "pareto_id": index,
                "selected_vectors": candidate.count,
                "selected_fraction": candidate.count / len(pool),
                "validation_auroc": candidate.auroc,
                "validation_scope": "sampled_positions",
            }
            for index, candidate in enumerate(front, 1)
        ],
        pareto_indices=[np.flatnonzero(candidate.mask) for candidate in front],
        fitness_patches_per_image=fitness.patches_per_image,
        fitness_pool_top_k=fitness.pool_top_k,
        distance_precompute_seconds=distance_seconds,
        initialization_seconds=initialization_seconds,
        ga_seconds=ga_seconds,
        nsga_seconds=nsga_seconds,
    )


def _tournament(keys: list[tuple], rng: np.random.Generator) -> int:
    first, second = rng.choice(len(keys), size=2, replace=False)
    return int(first if keys[first] >= keys[second] else second)


def _children(
    population: list[Candidate],
    keys: list[tuple],
    amount: int,
    limits: tuple[int, int],
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Select parents by tournament, apply uniform crossover and bit mutation, and enforce size limits."""
    width = len(population[0].mask)
    lower, upper = limits
    children = []
    for _ in range(amount):
        left = population[_tournament(keys, rng)].mask
        right = population[_tournament(keys, rng)].mask
        mask = np.where(rng.random(width) < 0.5, left, right)
        mask ^= rng.random(width) < 1 / width
        count = np.count_nonzero(mask)
        if count < lower:
            mask[rng.choice(np.flatnonzero(~mask), size=lower - count, replace=False)] = True
        elif count > upper:
            mask[rng.choice(np.flatnonzero(mask), size=count - upper, replace=False)] = False
        children.append(mask)
    return children


def _record(generation: int, population: list[Candidate], best: Candidate) -> dict[str, int | float]:
    return {
        "generation": generation,
        "best_validation_auroc": best.auroc,
        "best_selected_vectors": best.count,
        "mean_validation_auroc": float(np.mean([item.auroc for item in population])),
        "distinct_subsets": len({np.packbits(item.mask).tobytes() for item in population}),
    }


def _run_ga(
    initial: list[Candidate],
    fitness: ValidationFitness,
    cache: dict[bytes, float],
    generations: int,
    limits: tuple[int, int],
    penalty: float,
    rng: np.random.Generator,
    shortlist_size: int,
) -> tuple[list[Candidate], list[dict[str, int | float]]]:
    """Use AUROC minus the bank-size penalty as fitness and keep one elite per generation."""
    population = initial
    pool_size = len(initial[0].mask)
    history = []
    archive: dict[bytes, Candidate] = {}

    def rank(item: Candidate) -> tuple[float, float, int]:
        return (item.auroc - penalty * (item.count / pool_size), item.auroc, -item.count)

    for generation in range(generations + 1):
        for item in population:
            archive.setdefault(np.packbits(item.mask).tobytes(), item)
        keys = [rank(item) for item in population]
        best_index = max(range(len(keys)), key=keys.__getitem__)
        best = population[best_index]
        history.append({**_record(generation, population, best), "best_fitness": keys[best_index][0]})
        if generation < generations:
            masks = _children(population, keys, len(population) - 1, limits, rng)
            population = [best, *(fitness.evaluate(mask, cache) for mask in masks)]
    shortlist = sorted(archive.values(), key=rank, reverse=True)[:shortlist_size]
    return shortlist, history


def _run_nsga(
    initial: list[Candidate],
    fitness: ValidationFitness,
    cache: dict[bytes, float],
    generations: int,
    limits: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[list[Candidate], list[dict[str, int | float]]]:
    """Select parents by rank and crowding distance, then keep elite parents and offspring."""
    population = initial
    population_size = len(initial)
    archive: dict[int, Candidate] = {}
    update_archive(archive, population)
    history = []
    for generation in range(generations + 1):
        if generation:
            ranks, crowding = rank_and_crowding(population)
            keys = [(-rank, distance) for rank, distance in zip(ranks, crowding, strict=True)]
            masks = _children(population, keys, population_size, limits, rng)
            children = [fitness.evaluate(mask, cache) for mask in masks]
            update_archive(archive, children)
            merged = population + children
            ranks, crowding = rank_and_crowding(merged)
            order = sorted(rng.permutation(len(merged)), key=lambda index: (ranks[index], -crowding[index]))
            population = [merged[index] for index in order[:population_size]]

        front = archived_front(archive)
        best = max(front, key=lambda candidate: (candidate.auroc, -candidate.count))
        history.append({**_record(generation, population, best), "pareto_front_size": len(front)})
    return front, history
