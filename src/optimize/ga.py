"""Binary genetic algorithm (GA) for memory-bank selection (step 5, single objective).
基因演算法：每個個體 (individual) 是一串 0/1，長度 = 候選向量數；1 = 這個候選向量放進記憶庫。
    fitness = validation AUROC - size_penalty * (kept fraction)
每一代：tournament selection 選父母 -> uniform crossover 交配 -> bit-flip mutation 突變
        -> elitism 直接保留最好的幾個個體到下一代。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm


def repair(population: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every genome must keep at least one memory vector."""
    empty = np.flatnonzero(~population.any(axis=1))
    population[empty, rng.integers(0, population.shape[1], size=len(empty))] = True
    return population


def random_population(size: int, n_bits: int, density_range, rng: np.random.Generator) -> np.ndarray:
    """Random genomes; each one keeps a random fraction (within density_range) of the candidates,
    so the first generation already covers small and large memory banks."""
    density = rng.uniform(density_range[0], density_range[1], size=(size, 1))
    return repair(rng.random((size, n_bits)) < density, rng)


def uniform_crossover(parents_a: np.ndarray, parents_b: np.ndarray, rng: np.random.Generator):
    """Every bit of a child comes from parent a or parent b with probability 1/2."""
    return np.where(rng.random(parents_a.shape) < 0.5, parents_a, parents_b)


def bit_flip_mutation(population: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
    return population ^ (rng.random(population.shape) < prob)


def make_children(population, parents_a, parents_b, crossover_prob, mutation_prob, rng):
    """Crossover (with probability crossover_prob, otherwise copy parent a), then mutation."""
    children = population[parents_a].copy()
    cross = rng.random(len(children)) < crossover_prob
    children[cross] = uniform_crossover(population[parents_a[cross]], population[parents_b[cross]], rng)
    return repair(bit_flip_mutation(children, mutation_prob, rng), rng)


def tournament(fitness: np.ndarray, n_winners: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Pick `size` random individuals and keep the fittest; repeated n_winners times."""
    contestants = rng.integers(0, len(fitness), size=(n_winners, size))
    return contestants[np.arange(n_winners), np.argmax(fitness[contestants], axis=1)]


@dataclass
class GAResult:
    best: np.ndarray                 # best genome (bool vector)
    best_fitness: float
    history: list = field(default_factory=list)   # one dict per generation


def run_ga(fitness_fn, n_bits: int, cfg: dict, rng: np.random.Generator, desc: str = "GA") -> GAResult:
    size, elitism = int(cfg["population"]), int(cfg["elitism"])
    mutation_prob = cfg.get("mutation_prob") or 1.0 / n_bits   # about one flipped bit per child
    population = random_population(size, n_bits, cfg["init_density"], rng)
    fitness = np.array([fitness_fn(g) for g in population])
    history = []

    def record(generation: int) -> None:
        best = int(np.argmax(fitness))
        history.append({"generation": generation, "best_fitness": float(fitness[best]),
                        "mean_fitness": float(fitness.mean()), "best_size": int(population[best].sum())})

    record(0)
    for generation in tqdm(range(1, int(cfg["generations"]) + 1), desc=desc, leave=False):
        elite = np.argsort(-fitness)[:elitism]
        n_children = size - elitism
        parents_a = tournament(fitness, n_children, int(cfg["tournament_size"]), rng)
        parents_b = tournament(fitness, n_children, int(cfg["tournament_size"]), rng)
        children = make_children(population, parents_a, parents_b, cfg["crossover_prob"],
                                 mutation_prob, rng)
        child_fitness = np.array([fitness_fn(g) for g in children])
        population = np.vstack([population[elite], children])
        fitness = np.concatenate([fitness[elite], child_fitness])
        record(generation)
    best = int(np.argmax(fitness))
    return GAResult(population[best].copy(), float(fitness[best]), history)
