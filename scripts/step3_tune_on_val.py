"""Step 3: choose every model's parameters on the VALIDATION set (normal + synthetic anomalies).
調參：每個模型只用 train 的正常 patch 建立，在 validation（正常圖 + 合成瑕疵）上比較不同參數，
選 mean AUROC（image 與 pixel 的平均）最高的那組。這一步完全不碰 test set。

    python scripts/step3_tune_on_val.py
    python scripts/step3_tune_on_val.py --extractor handcrafted
    python scripts/step3_tune_on_val.py --models knn            # only one model
    python scripts/step3_tune_on_val.py --models ocsvm gmm      # add models; the others' choices are kept
Outputs (results/<category>/<extractor>/): tuning.csv, best_params.json, tuning.png,
val_heatmaps_<model>.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import pandas as pd  # noqa: E402

from src.cache import load_features  # noqa: E402
from src.config import base_arg_parser, config_from_args, results_dir  # noqa: E402
from src.evaluation import auroc_metrics, score_images  # noqa: E402
from src.memory import build_memory  # noqa: E402
from src.models import MODEL_NAMES, KNNModel, fit_model  # noqa: E402
from src.utils import Timer, load_json, save_json, save_table  # noqa: E402
from src.visualize import plot_tuning, show_heatmaps  # noqa: E402


def main():
    parser = base_arg_parser("Step 3: tune the models on the validation set")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    args = parser.parse_args()
    cfg = config_from_args(args)
    fs = load_features(cfg)
    out = results_dir(cfg)
    train = fs.train_patches()
    val_feats, val_labels, val_masks = fs.validation_set()
    n_val = len(fs.val)
    n_show = min(cfg["evaluation"]["n_examples"], len(fs.syn))
    print(f"train patches {train.shape}; validation: {n_val} normal + {len(fs.syn)} synthetic images")

    rows, best_rows, best_maps = [], {}, {}

    def evaluate(name, param, value, model, fit_seconds, note=""):
        scores = score_images(model, val_feats, cfg)
        result = auroc_metrics(scores, val_labels, val_masks)
        row = {"model": name, "param": param, "value": value, **result, "fit_seconds": fit_seconds,
               "ms_per_image": 1000 * scores.seconds_per_image, "memory_mb": model.memory_mb(),
               "note": note}
        rows.append(row)
        print(f"  {name:6s} {param} = {value}: image AUROC {result['image_auroc']:.4f}, "
              f"pixel AUROC {result['pixel_auroc']:.4f}")
        if name not in best_rows or result["mean_auroc"] > best_rows[name]["mean_auroc"]:
            best_rows[name] = row
            best_maps[name] = scores.pixel_maps[n_val:n_val + n_show]   # synthetic examples

    grids = cfg["tuning"]
    if "pca" in args.models:
        for value in grids["pca"]["n_components"]:
            with Timer() as t:
                model = fit_model("pca", {"n_components": value}, train, cfg)
            evaluate("pca", "n_components", value, model, t.seconds, f"{model.n_components_} components")
    if "kmeans" in args.models:
        for value in grids["kmeans"]["n_clusters"]:
            with Timer() as t:
                model = fit_model("kmeans", {"n_clusters": value}, train, cfg)
            evaluate("kmeans", "n_clusters", value, model, t.seconds)
    if "knn" in args.models:
        knn = cfg["models"]["knn"]
        with Timer() as t:   # the memory bank does not depend on k: build it once
            memory = build_memory(train, int(round(knn["memory_ratio"] * len(train))),
                                  knn["memory_sampler"], cfg["seed"], cfg["models"]["max_fit_patches"])
        for value in grids["knn"]["k"]:
            model = KNNModel(k=value, memory_ratio=knn["memory_ratio"],
                             memory_sampler=knn["memory_sampler"], memory=memory)
            evaluate("knn", "k", value, model, t.seconds,
                     f"{len(memory)} memory vectors ({knn['memory_sampler']})")
    if "ocsvm" in args.models:
        for value in grids["ocsvm"]["gamma_scale"]:
            with Timer() as t:
                model = fit_model("ocsvm", {**cfg["models"]["ocsvm"], "gamma_scale": value}, train, cfg)
            evaluate("ocsvm", "gamma_scale", value, model, t.seconds, f"{model.n_support_} support vectors")
    if "gmm" in args.models:
        for value in grids["gmm"]["n_components"]:
            with Timer() as t:
                model = fit_model("gmm", {**cfg["models"]["gmm"], "n_components": value}, train, cfg)
            evaluate("gmm", "n_components", value, model, t.seconds,
                     "" if model.converged_ else "EM did not converge")

    table = pd.DataFrame(rows).assign(value=[str(row["value"]) for row in rows])   # 25, not 25.0
    if (out / "tuning.csv").exists():   # keep the rows of models not tuned in this run
        old = pd.read_csv(out / "tuning.csv", dtype={"value": str})
        table = pd.concat([old[~old["model"].isin(args.models)], table], ignore_index=True)
    df = save_table(table, out / "tuning.csv", "Validation results (normal + synthetic anomalies):")

    best_path = out / "best_params.json"
    best = load_json(best_path) if best_path.exists() else {}   # keep models not tuned in this run
    for name, row in best_rows.items():
        best[name] = {row["param"]: row["value"]}
    if "knn" in best_rows:
        best["knn"].update(memory_ratio=cfg["models"]["knn"]["memory_ratio"],
                           memory_sampler=cfg["models"]["knn"]["memory_sampler"])
    best["selection"] = "max validation mean AUROC (image + pixel) on normal + synthetic images"
    save_json(best, best_path)
    print("\nChosen parameters:")
    for name, row in best_rows.items():
        print(f"  {name:6s} {row['param']} = {row['value']}  (validation mean AUROC {row['mean_auroc']:.4f})")

    plot_tuning(df, out / "tuning.png")
    for name, maps in best_maps.items():
        show_heatmaps(fs.syn_images[:n_show], fs.syn_masks[:n_show], maps,
                      [f"synthetic #{i}" for i in range(n_show)], out / f"val_heatmaps_{name}.png")
    print(f"Saved {best_path} and figures in {out}")
    print("Next:  python scripts/step4_final_test.py" + (
        f" --extractor {cfg['features']['extractor']}" if cfg["features"]["extractor"] != "resnet18" else ""))


if __name__ == "__main__":
    main()
