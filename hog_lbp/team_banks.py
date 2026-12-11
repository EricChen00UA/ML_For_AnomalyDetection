"""Build kNN memory banks on the frozen HSV representation and select them using validation only."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Settings
from .detectors.memory_bank import build_candidate_pool, random_bank_indices, team_coreset_indices
from .detectors.team_distance import TeamNearestBankDetector
from .optimization import optimize_subsets
from .reporting import save_csv, save_json
from .team_validation import Choice, ValidationBatch, team_validation_predictions


BANK_FEATURE = "hog_lbp_hsv"
PRIMARY_BANKS = ("knn_full", "knn_random", "knn_coreset", "knn_ga", "knn_nsga2")
RAW_PATCHES = "normal_training_patches"


def _bank_params(strategy, source, count, total, k):
    return {"k": k, "memory_sampler": strategy, "bank_source": source, "bank_vectors": count,
            "training_vectors": total, "memory_ratio": count / total}


def _sample_bank(vectors, source, strategy, count, total, k, batch, settings, base_seconds=0.0):
    """Build the selected bank once, then calibrate its own threshold on the shared validation normals."""
    started = perf_counter()
    if strategy == "coreset":
        indices = team_coreset_indices(vectors, count, settings.seed)
    else:
        indices = random_bank_indices(len(vectors), count, settings.seed)
    detector = TeamNearestBankDetector.fit(vectors[indices], k)
    build_seconds = base_seconds + perf_counter() - started
    params = _bank_params(strategy, source, count, total, k)
    return batch.evaluate(detector, params, build_seconds, settings), indices


def _select_finalist(strategy, finalists, pool, source, total, k, batch, settings, build_seconds):
    """Rerank sampled-search finalists using every validation patch and the actual smoothed image scores."""
    best_priority = None
    rows = []
    materialize_seconds = 0.0
    validation_seconds = 0.0
    winner = None
    for i, finalist in enumerate(finalists):
        indices = finalist.indices
        started = perf_counter()
        detector = TeamNearestBankDetector.fit(pool[indices], k)
        materialize_seconds += perf_counter() - started
        params = _bank_params(strategy, source, len(indices), total, k)
        choice = batch.evaluate(detector, params, 0.0, settings)
        validation_seconds += choice.validation_seconds
        penalty = settings.memory_compression.ga_penalty * len(indices) / len(pool) if strategy == "ga" else 0.0
        priority = (choice.mean_auroc - penalty, choice.mean_auroc, -len(indices))
        rows.append({"strategy": strategy, "candidate": i, "bank_vectors": len(indices),
                     "sampled_image_auroc": finalist.sampled_validation_auroc, "image_auroc": choice.image_auroc,
                     "pixel_auroc": choice.pixel_auroc, "mean_auroc": choice.mean_auroc,
                     "selection_score": priority[0], **choice.calibration})
        if best_priority is None or priority > best_priority:
            winner = (choice, indices, i)
            best_priority = priority
    choice, indices, selected = winner
    choice.fit_seconds = build_seconds + materialize_seconds
    choice.validation_seconds = validation_seconds
    for row in rows:
        row["selected"] = row["candidate"] == selected
    return choice, indices, rows


def fit_bank_comparison(data: dict, full: Choice, settings: Settings, folder: Path) -> dict[str, Choice]:
    """Fit the four compressed arms and size controls. The full arm is supplied by the feature comparison."""
    cfg = settings.memory_compression
    cfg.validate()
    if settings.feature_set != BANK_FEATURE or full.params.get("memory_sampler") != "full":
        raise ValueError("The bank comparison requires the full HOG + LBP + HSV kNN baseline.")
    raw = full.detector.reference_vectors
    total, k = len(raw), full.params["k"]
    if raw.shape != (int(np.prod(data["train"].shape[:3])), data["train"].shape[-1]):
        raise ValueError("The full bank must contain every normal training patch in its original feature space.")
    pool_size = min(cfg.candidate_pool_size, total)
    maximum = min(cfg.max_vectors, pool_size, total - 1)
    if maximum < k or not 0 < settings.team.knn_memory_ratio < 1:
        raise ValueError("Compressed banks require a retention ratio below one and room for the frozen neighbor count.")
    minimum = min(maximum, max(k, cfg.min_vectors))
    count = min(total - 1, max(k, round(total * settings.team.knn_memory_ratio)))
    batch = ValidationBatch.from_data(data)
    choices, selected = {}, {}
    search_folder = folder / "selection"
    search_folder.mkdir(parents=True, exist_ok=True)

    for strategy in ("random", "coreset"):
        name = f"knn_{strategy}"
        print(f"      Selecting {count:,} normal patches for {name}.", flush=True)
        choices[name], selected[name] = _sample_bank(raw, RAW_PATCHES, strategy, count, total, k, batch, settings)

    print(f"      Building the {pool_size:,}-vector evolutionary candidate pool and searching subsets.", flush=True)
    started = perf_counter()
    pool = build_candidate_pool(raw, pool_size, settings.seed)
    pool_seconds = perf_counter() - started
    pool_source = "normal_training_kmeans_centers" if len(pool) < total else RAW_PATCHES
    search = optimize_subsets(
        pool, batch.features, batch.labels, neighbors=k, seed=settings.seed, min_vectors=minimum,
        max_vectors=maximum, population_size=cfg.population_size, generations=cfg.generations,
        fitness_patches_per_image=cfg.fitness_patches_per_image, ga_penalty=cfg.ga_penalty,
        pool_top_k=1, rerank_top_candidates=cfg.rerank_top_candidates,
    )
    np.save(search_folder / "candidate_pool.npy", pool, allow_pickle=False)
    shared = pool_seconds + search.distance_precompute_seconds + search.initialization_seconds
    finalists = []
    finalist_indices = {}
    for strategy, shortlist, seconds in (("ga", search.ga_finalists, search.ga_seconds),
                                        ("nsga2", search.nsga_finalists, search.nsga_seconds)):
        name = f"knn_{strategy}"
        choices[name], selected[name], rows = _select_finalist(
            strategy, shortlist, pool, pool_source, total, k, batch, settings, shared + seconds,
        )
        finalists.extend(rows)
        finalist_indices.update({f"{strategy}_{i}": candidate.indices for i, candidate in enumerate(shortlist)})
    save_csv(search_folder / "full_validation_finalists.csv", finalists)
    np.savez_compressed(search_folder / "finalist_indices.npz", **finalist_indices)
    save_csv(search_folder / "ga_history.csv", search.ga_history)
    save_csv(search_folder / "nsga2_history.csv", search.nsga_history)
    save_csv(search_folder / "nsga2_sampled_pareto.csv", search.pareto_front)
    np.savez_compressed(search_folder / "nsga2_pareto_indices.npz", **{
        f"pareto_{row['pareto_id']}": idx for row, idx in zip(search.pareto_front, search.pareto_indices, strict=True)
    })
    save_json(search_folder / "search_costs.json", {
        "training_vectors": total, "neighbor_count": k, "primary_random_and_coreset_vectors": count,
        "candidate_pool_vectors": len(pool), "candidate_pool_source": pool_source,
        "min_vectors": minimum, "max_vectors": maximum,
        "fitness_patches_per_image": search.fitness_patches_per_image,
        "pool_build_seconds": pool_seconds, "sampled_distance_seconds": search.distance_precompute_seconds,
        "initial_population_seconds": search.initialization_seconds, "shared_setup_seconds": shared,
        "ga_search_seconds": search.ga_seconds, "nsga2_search_seconds": search.nsga_seconds,
    })

    # Match raw-bank capacities and also sample the evolutionary pool to expose the effect of using centers.
    sizes = sorted({len(selected["knn_ga"]), len(selected["knn_nsga2"])})
    for size in sizes:
        if size != count:
            for strategy in ("random", "coreset"):
                name = f"control_{strategy}_{size}"
                choices[name], selected[name] = _sample_bank(raw, RAW_PATCHES, strategy, size, total, k, batch, settings)
        if pool_source != RAW_PATCHES:
            name = f"control_pool_random_{size}"
            choices[name], selected[name] = _sample_bank(
                pool, pool_source, "pool_random", size, total, k, batch, settings, base_seconds=pool_seconds,
            )
    np.savez_compressed(search_folder / "selected_indices.npz", **selected)
    all_choices = {"knn_full": full, **choices}
    for name, choice in choices.items():
        save_csv(folder / "03_detectors" / name / "validation_scores.csv",
                 team_validation_predictions(data, batch.labels, choice.validation_scores, choice.threshold))
    save_json(folder / "frozen_thresholds.json", {name: c.threshold for name, c in all_choices.items()})
    save_csv(folder / "validation_calibration.csv", [
        {"model": name, "role": "primary" if name in PRIMARY_BANKS else "capacity_control", **c.params,
         "validation_image_auroc": c.image_auroc, "validation_pixel_auroc": c.pixel_auroc,
         "validation_mean_auroc": c.mean_auroc, **c.calibration}
        for name, c in all_choices.items()
    ])
    return choices
