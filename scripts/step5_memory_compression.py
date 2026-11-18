"""Step 5: memory-bank compression with GA and NSGA-II (main contribution, RQ3).
記憶庫壓縮：k-NN 的記憶庫越大越準，但越慢、越占記憶體。這一步比較「同樣大小的記憶庫，誰挑得比較好」：
    baselines  random / greedy coreset / k-means centers，大小 = compression.budgets
    GA         從 n_candidates 個 k-means 候選向量中挑子集，fitness = val AUROC - λ * 保留比例
    NSGA-II    同樣的候選，兩個目標（1 - val AUROC、保留比例）-> 一整條 Pareto front
所有挑選都只看 validation（正常 + 合成瑕疵）；test set 只用來報告最後結果。k-NN 一律用 k = 1。

    python scripts/step5_memory_compression.py
    python scripts/step5_memory_compression.py --config configs/quick.yaml   # small, fast run
Outputs (results/<category>/<extractor>/compression/): compression.csv, ga_history.csv,
nsga2_history.csv, nsga2_front.csv, memory_tradeoff.png, pareto_val.png, ga_history.png,
hypervolume.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.cache import load_features  # noqa: E402
from src.config import base_arg_parser, config_from_args, results_dir  # noqa: E402
from src.distances import distance_matrix, knn_distance  # noqa: E402
from src.evaluation import auroc_metrics, score_images  # noqa: E402
from src.memory import build_memory, kmeans_centers  # noqa: E402
from src.models import KNNModel  # noqa: E402
from src.optimize.fitness import SubsetEvaluator, ValidationObjective  # noqa: E402
from src.optimize.ga import run_ga  # noqa: E402
from src.optimize.nsga2 import pick_spread, run_nsga2  # noqa: E402
from src.postprocess import patch_mask_fraction  # noqa: E402
from src.utils import Timer, save_table  # noqa: E402
from src.visualize import (plot_ga_history, plot_hypervolume, plot_memory_tradeoff,  # noqa: E402
                           plot_pareto)


def candidate_pool(train: np.ndarray, cfg: dict, fs_meta: dict, out: Path) -> np.ndarray:
    """k-means centers that GA / NSGA-II choose from; cached because k-means is the slow part."""
    comp = cfg["compression"]
    key = {"n_candidates": comp["n_candidates"], "seed": cfg["seed"],
           "max_fit": cfg["models"]["max_fit_patches"], "features_created": fs_meta.get("created")}
    path = out / "candidates.npz"
    if path.exists():
        with np.load(path) as data:
            if json.loads(str(data["key"])) == key:
                print(f"Candidate pool loaded from {path}")
                return data["centers"]
    with Timer() as t:
        centers = kmeans_centers(train, comp["n_candidates"], cfg["seed"], cfg["models"]["max_fit_patches"])
    print(f"Candidate pool: {len(centers)} k-means centers ({t.seconds:.1f} s)")
    np.savez(path, centers=centers, key=np.array(json.dumps(key)))
    return centers


def main():
    parser = base_arg_parser("Step 5: memory-bank compression with GA / NSGA-II")
    parser.add_argument("--skip-reference", action="store_true",
                        help="skip the large memory bank of steps 3/4 (saves time)")
    args = parser.parse_args()
    cfg = config_from_args(args)
    comp, seed = cfg["compression"], cfg["seed"]
    max_fit = cfg["models"]["max_fit_patches"]
    fs = load_features(cfg)
    out = results_dir(cfg, "compression")
    train = fs.train_patches()
    h, w = fs.grid

    # Validation patches and their labels (synthetic-defect coverage) for the fitness function.
    val_feats, val_labels, val_masks = fs.validation_set()
    val_patches = val_feats.reshape(-1, fs.dim).astype(np.float32)
    objective = ValidationObjective(val_labels, patch_mask_fraction(val_masks, fs.grid), h * w,
                                    comp["patch_label_threshold"])

    rows = []

    def add_row(method, memory, val_auroc, **extra):
        """Evaluate one memory bank on the TEST set (k = 1) and store a result row."""
        model = KNNModel(k=1, memory=memory)
        scores = score_images(model, fs.test, cfg)
        result = auroc_metrics(scores, fs.test_labels, fs.test_masks)
        rows.append({"method": method, "memory_size": len(memory), "memory_mb": model.memory_mb(),
                     "val_mean_auroc": val_auroc, "test_image_auroc": result["image_auroc"],
                     "test_pixel_auroc": result["pixel_auroc"],
                     "ms_per_image": 1000 * scores.seconds_per_image, **extra})
        print(f"  {method:9s} size {len(memory):6d}: validation {val_auroc:.4f} | "
              f"test image {result['image_auroc']:.4f}, pixel {result['pixel_auroc']:.4f}")

    def val_auroc_of(memory):
        return objective(knn_distance(val_patches, memory, k=1))

    # 0) Reference: the (large) memory bank used in steps 3 and 4.
    if not args.skip_reference:
        knn = cfg["models"]["knn"]
        print("Reference memory bank (as in steps 3/4):")
        ref = build_memory(train, int(round(knn["memory_ratio"] * len(train))), knn["memory_sampler"],
                           seed, max_fit)
        add_row("reference", ref, val_auroc_of(ref), note=f"{knn['memory_sampler']} {knn['memory_ratio']}")

    # 1) Baselines with fixed memory sizes.
    print("Baselines:")
    for budget in comp["budgets"]:
        for method in ("random", "greedy", "kmeans"):
            with Timer() as t:
                memory = build_memory(train, budget, method, seed, max_fit)
            add_row(method, memory, val_auroc_of(memory), build_seconds=t.seconds)

    # 2) Candidate pool and the precomputed candidate-to-validation distances.
    candidates = candidate_pool(train, cfg, fs.meta, out)
    with Timer() as t:
        evaluator = SubsetEvaluator(distance_matrix(candidates, val_patches), objective)
    n_bits = evaluator.n_candidates
    print(f"Distance matrix {evaluator.distances.shape} ({evaluator.distances.nbytes / 1e6:.0f} MB, "
          f"{t.seconds:.1f} s)")

    # 3) GA: one solution that balances AUROC and size through the penalty λ.
    penalty = comp["ga"]["size_penalty"]
    print(f"GA: population {comp['ga']['population']}, {comp['ga']['generations']} generations")
    ga = run_ga(lambda g: evaluator.auroc(g) - penalty * g.mean(), n_bits, comp["ga"],
                np.random.default_rng(seed))
    ga_history = pd.DataFrame(ga.history)
    ga_history["best_auroc"] = ga_history["best_fitness"] + penalty * ga_history["best_size"] / n_bits
    add_row("ga", candidates[ga.best], evaluator.auroc(ga.best), fitness=ga.best_fitness)

    # 4) NSGA-II: the whole trade-off curve (Pareto front) in one run.
    print(f"NSGA-II: population {comp['nsga2']['population']}, {comp['nsga2']['generations']} generations")
    nsga = run_nsga2(lambda g: np.array([1.0 - evaluator.auroc(g), g.mean()]), n_bits, comp["nsga2"],
                     np.random.default_rng(seed + 1))
    front = pd.DataFrame({"memory_size": nsga.front.sum(axis=1),
                          "val_mean_auroc": 1.0 - nsga.front_objectives[:, 0]}).sort_values("memory_size")
    for i in pick_spread(nsga.front_objectives, comp["max_test_points"]):
        add_row("nsga2", candidates[nsga.front[i]], 1.0 - nsga.front_objectives[i, 0])
    print(f"{evaluator.n_evaluations} different memory banks were evaluated on the validation set")

    df = save_table(rows, out / "compression.csv", "Memory-bank compression (k-NN, k = 1):")
    ga_history.to_csv(out / "ga_history.csv", index=False)
    pd.DataFrame(nsga.history).to_csv(out / "nsga2_history.csv", index=False)
    front.to_csv(out / "nsga2_front.csv", index=False)
    plot_memory_tradeoff(df, out / "memory_tradeoff.png")
    plot_pareto(nsga.population_objectives, nsga.front_objectives, df, n_bits, out / "pareto_val.png")
    plot_ga_history(ga_history, out / "ga_history.png")
    plot_hypervolume(pd.DataFrame(nsga.history), out / "hypervolume.png")
    print(f"Saved tables and figures in {out}")


if __name__ == "__main__":
    main()
