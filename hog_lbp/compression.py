"""Rerank evolutionary banks and calibrate matched baselines and capacity benchmarks."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Settings
from .detectors.memory_bank import build_candidate_pool, greedy_coreset_order, random_bank
from .optimization import SearchFinalist, optimize_subsets
from .reporting import save_csv, save_json
from .validation import FittedModel, fit_memory_variant

RAW_PATCH_SOURCE = "normal_training_patches"
CANDIDATE_CENTER_SOURCE = "normal_training_minibatch_kmeans_centers"


def _rerank_finalists(
    strategy: str,
    finalists: tuple[SearchFinalist, ...],
    pool: np.ndarray,
    source: str,
    reference: FittedModel,
    validation: np.ndarray,
    labels: np.ndarray,
    ga_penalty: float,
    sampled_positions: int,
    sampled_pool_top_k: int,
) -> tuple[FittedModel, np.ndarray, list[dict], dict[str, np.ndarray]]:
    """Calibrate each finalist on full feature maps and reuse the winning detector."""
    full_positions = validation.shape[1] * validation.shape[2]
    full_top_k = min(reference.parameters.get("pool_top_k", 1), full_positions)
    arrays = {}
    candidates = []
    for sampled_rank, finalist in enumerate(finalists, 1):
        indices = finalist.indices
        finalist_id = f"{strategy}_finalist_{sampled_rank}"
        arrays[finalist_id] = indices
        model = fit_memory_variant(
            pool[indices], reference, validation, labels, strategy=strategy, source=source
        )
        metrics = model.selected_validation
        auroc = metrics["validation_auroc"]
        if auroc is None:
            raise ValueError("Evolutionary reranking requires both validation classes.")
        penalty = ga_penalty * (len(indices) / len(pool)) if strategy == "ga" else 0.0
        objective = auroc - penalty
        row = {
            "strategy": strategy,
            "finalist_id": finalist_id,
            "sampled_rank": sampled_rank,
            "bank_vectors": len(indices),
            "sampled_positions_per_image": sampled_positions,
            "full_positions_per_image": full_positions,
            "sampled_pool_top_k": sampled_pool_top_k,
            "full_pool_top_k": full_top_k,
            "sampled_validation_auroc": finalist.sampled_validation_auroc,
            "sampled_validation_objective": finalist.sampled_validation_auroc - penalty,
            "full_validation_auroc": auroc,
            "full_validation_objective": objective,
            "full_validation_recall": metrics["validation_recall"],
            "full_validation_false_positive_rate": metrics["validation_false_positive_rate"],
            "full_validation_max_false_positive_rate": metrics["validation_max_false_positive_rate"],
            "full_validation_meets_false_positive_budget": metrics["meets_false_positive_budget"],
            "full_validation_threshold": model.threshold,
            "fit_and_validation_seconds": model.selection_seconds,
        }
        candidates.append(((objective, auroc, -len(indices)), row, model, indices))

    ranked = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)
    rows = []
    for full_rank, (_, row, _, _) in enumerate(ranked, 1):
        rows.append({**row, "full_rank": full_rank, "selected_representative": full_rank == 1})
    _, _, winner, indices = ranked[0]
    return winner, indices, rows, arrays


def fit_compressed_memory_models(
    training: np.ndarray,
    validation: np.ndarray,
    labels: np.ndarray,
    reference: FittedModel,
    settings: Settings,
    folder: Path,
) -> dict[str, FittedModel]:
    """Build banks from normal training patches and select vectors on normal and synthetic validation images."""
    config = settings.memory_compression
    dimensions = reference.feature_dimension
    neighbors = reference.parameters["neighbors"]
    pool_top_k = reference.parameters.get("pool_top_k", 1)
    patches = training[..., :dimensions].reshape(-1, dimensions)
    validation = validation[..., :dimensions]

    started = perf_counter()
    pool = build_candidate_pool(patches, config.candidate_pool_size, settings.seed)
    pool_seconds = perf_counter() - started
    has_cluster_centers = len(pool) < len(patches)
    pool_source = CANDIDATE_CENTER_SOURCE if has_cluster_centers else RAW_PATCH_SOURCE
    max_vectors = min(len(pool), config.max_vectors, len(patches) - 1)
    min_vectors = min(max_vectors, max(neighbors, config.min_vectors))
    if max_vectors < neighbors:
        raise ValueError("The candidate pool cannot form a compressed bank for the configured neighbor count.")

    print(
        f"      GA and NSGA-II will search {len(pool)} candidates for banks of {min_vectors} to {max_vectors} vectors.",
        flush=True,
    )
    result = optimize_subsets(
        pool, validation, labels, neighbors=neighbors, seed=settings.seed,
        min_vectors=min_vectors, max_vectors=max_vectors,
        population_size=config.population_size, generations=config.generations,
        fitness_patches_per_image=config.fitness_patches_per_image, ga_penalty=config.ga_penalty,
        pool_top_k=pool_top_k, rerank_top_candidates=config.rerank_top_candidates,
    )
    print("      Reranking evolutionary finalists on all validation patch positions.", flush=True)
    evolutionary_models = {}
    winning_indices = {}
    rerank_rows = []
    finalist_arrays = {}
    rerank_seconds = {}
    for strategy, finalists in (("ga", result.ga_finalists), ("nsga2", result.nsga_finalists)):
        started = perf_counter()
        model, indices, rows, arrays = _rerank_finalists(
            strategy, finalists, pool, pool_source, reference, validation, labels, config.ga_penalty,
            result.fitness_patches_per_image, result.fitness_pool_top_k,
        )
        rerank_seconds[strategy] = perf_counter() - started
        evolutionary_models[f"memory_knn_{strategy}"] = model
        winning_indices[strategy] = indices
        rerank_rows.extend(rows)
        finalist_arrays.update(arrays)

    matched_sizes = sorted({len(indices) for indices in winning_indices.values()})
    requested_sizes = sorted(set(config.benchmark_sizes))
    benchmark_sizes = [size for size in requested_sizes if neighbors <= size < len(patches)]
    raw_sizes = sorted(set(matched_sizes) | set(benchmark_sizes))
    started = perf_counter()
    # Build the largest coreset once and use prefixes for smaller baselines.
    coreset = greedy_coreset_order(patches, raw_sizes[-1], settings.seed, config.coreset_projection_dim)
    coreset_seconds = perf_counter() - started
    started = perf_counter()
    random_banks = {size: random_bank(patches, size, settings.seed) for size in raw_sizes}
    random_seconds = perf_counter() - started
    started = perf_counter()
    # The all-center diagnostic also serves as the same-pool control when a winner retains every center.
    candidate_random_banks = {
        size: random_bank(pool, size, settings.seed)
        for size in matched_sizes if has_cluster_centers and size < len(pool)
    }
    candidate_random_seconds = perf_counter() - started

    raw_variants = {
        f"memory_knn_{name}_{size}": (bank, strategy, RAW_PATCH_SOURCE)
        for size in raw_sizes
        for name, strategy, bank in (
            ("random", "random", random_banks[size]),
            ("coreset", "greedy_coreset", patches[coreset[:size]]),
        )
    }
    candidate_variants = {
        f"memory_knn_candidate_random_{size}": (bank, "random_candidate_pool", pool_source)
        for size, bank in candidate_random_banks.items()
    }
    if has_cluster_centers:
        candidate_variants[f"memory_knn_candidate_pool_{len(pool)}"] = (pool, "candidate_pool", pool_source)
    baseline_variants = {**raw_variants, **candidate_variants}
    print(f"      Calibrating {len(baseline_variants)} compressed-bank comparisons.", flush=True)
    started = perf_counter()
    models = {
        name: fit_memory_variant(bank, reference, validation, labels, strategy=strategy, source=source)
        for name, (bank, strategy, source) in baseline_variants.items()
    }
    baseline_validation_seconds = perf_counter() - started
    models.update(evolutionary_models)

    save_csv(folder / "ga_history.csv", result.ga_history)
    save_csv(folder / "nsga2_history.csv", result.nsga_history)
    save_csv(folder / "nsga2_pareto_front.csv", result.pareto_front)
    save_csv(folder / "evolutionary_reranking.csv", rerank_rows)
    memory_models = {"memory_knn_full": reference, **models}
    save_csv(folder / "capacity_benchmarks.csv", [
        _capacity_row(name, model, matched_sizes, benchmark_sizes) for name, model in memory_models.items()
    ])
    np.savez_compressed(folder / "candidate_pool.npz", vectors=pool)
    np.savez_compressed(
        folder / "selected_indices.npz",
        coreset_training_rows=coreset,
        **winning_indices,
        **finalist_arrays,
        **{
            f"pareto_{row['pareto_id']}": indices
            for row, indices in zip(result.pareto_front, result.pareto_indices, strict=True)
        },
    )
    save_json(folder / "setup_and_timings.json", {
        "seed": settings.seed,
        "training_vectors": len(patches),
        "candidate_pool_vectors": len(pool),
        "candidate_pool_source": pool_source,
        "min_vectors": min_vectors,
        "max_vectors": max_vectors,
        "neighbors": neighbors,
        "pca_components": dimensions,
        "population_size": config.population_size,
        "generations": config.generations,
        "fitness_patches_per_image": result.fitness_patches_per_image,
        "fitness_pool_top_k": result.fitness_pool_top_k,
        "full_validation_positions_per_image": validation.shape[1] * validation.shape[2],
        "pool_top_k": pool_top_k,
        "ga_penalty": config.ga_penalty,
        "coreset_projection_dim": config.coreset_projection_dim,
        "rerank_top_candidates": config.rerank_top_candidates,
        "ga_reranked_candidates": len(result.ga_finalists),
        "nsga2_reranked_candidates": len(result.nsga_finalists),
        "matched_baseline_sizes": matched_sizes,
        "benchmark_sizes_requested": requested_sizes,
        "benchmark_sizes_evaluated": benchmark_sizes,
        "benchmark_sizes_skipped": sorted(set(requested_sizes) - set(benchmark_sizes)),
        "ga_sampled_winner_vectors": len(result.ga_indices),
        "nsga2_sampled_winner_vectors": len(result.nsga_indices),
        "ga_retained_vectors": len(winning_indices["ga"]),
        "nsga2_retained_vectors": len(winning_indices["nsga2"]),
        "selected_compressed_models": len(models),
        "selected_memory_models_including_full": len(memory_models),
        "candidate_pool_seconds": pool_seconds,
        "validation_distance_precompute_seconds": result.distance_precompute_seconds,
        "shared_population_initialization_seconds": result.initialization_seconds,
        "ga_search_seconds": result.ga_seconds,
        "nsga2_search_seconds": result.nsga_seconds,
        "ga_full_validation_rerank_seconds": rerank_seconds["ga"],
        "nsga2_full_validation_rerank_seconds": rerank_seconds["nsga2"],
        "coreset_all_sizes_seconds": coreset_seconds,
        "random_all_sizes_seconds": random_seconds,
        "candidate_pool_random_seconds": candidate_random_seconds,
        "baseline_fit_and_validation_seconds": baseline_validation_seconds,
    })
    return models


def _capacity_row(
    method: str, model: FittedModel, matched_sizes: list[int], benchmark_sizes: list[int]
) -> dict:
    parameters = model.parameters
    strategy = parameters["bank_strategy"]
    size = parameters["bank_vectors"]
    metrics = model.selected_validation
    return {
        "method": method,
        "bank_strategy": strategy,
        "bank_source": parameters["bank_source"],
        "bank_vectors": size,
        "retained_fraction_of_full_bank": size / parameters["training_vectors"],
        "neighbors": parameters["neighbors"],
        "pca_components": model.feature_dimension,
        "pool_top_k": parameters.get("pool_top_k", 1),
        "normal_quantile": parameters["normal_quantile"],
        "matched_evolution_size": size in matched_sizes,
        "capacity_sweep": size in benchmark_sizes and strategy in ("random", "greedy_coreset", "candidate_pool"),
        "same_candidate_pool_control": size in matched_sizes and strategy in ("random_candidate_pool", "candidate_pool"),
        "all_candidate_centers": strategy == "candidate_pool",
        "full_validation_auroc": metrics["validation_auroc"],
        "full_validation_recall": metrics["validation_recall"],
        "full_validation_false_positive_rate": metrics["validation_false_positive_rate"],
        "full_validation_max_false_positive_rate": metrics["validation_max_false_positive_rate"],
        "full_validation_meets_false_positive_budget": metrics["meets_false_positive_budget"],
        "validation_threshold": model.threshold,
        "detector_storage_bytes": model.detector.storage_bytes,
        "fit_seconds": model.fit_seconds,
        "fit_and_validation_seconds": model.selection_seconds,
    }
