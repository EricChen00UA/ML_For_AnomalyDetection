"""Extra diagnosis (not one of the 5 protocol steps): why do PCA and k-means handle colour and
scratch defects so differently from kNN?
額外診斷（不是正式流程的一步）：PCA、k-means 為什麼在 colour 和 scratch 上跟 kNN 差這麼多？
只讀 step 2 的特徵快取，用 step 3 選好的參數重建三個模型（和 step 4 完全相同），
不選任何參數、不改任何正式結果；test set 只拿來「解釋」已經得到的結果。

    python scripts/diagnose_defects.py

Experiment A  score / threshold of every test image, per defect type.
              Shows whether a defect type is missed because it sits just under the threshold
              or because some images score like normal images.
Experiment B  split every patch distance into two parts with the PCA "normal subspace" W
              (the main directions in which normal patches vary):
                  inside  = || W W^T (x - r) ||            variation that normal patches also have
                  outside = || (x - r) - W W^T (x - r) ||  a change that normal patches never show
              r = PCA mean (PCA), nearest centre (k-means), nearest memory patch (kNN).
              inside^2 + outside^2 = distance^2, so "full" is exactly each model's own score.
              Every part becomes a heatmap and an image score exactly as in step 4
              (upsample + Gaussian + max), and we report the image AUROC per defect type.
Outputs (results/<category>/<extractor>/diagnosis/): image_scores.csv, split_auroc.csv,
split_means.csv, scores_vs_threshold.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.cache import load_features  # noqa: E402
from src.config import base_arg_parser, config_from_args, results_dir  # noqa: E402
from src.evaluation import alarm_threshold, score_images  # noqa: E402
from src.metrics import image_auroc  # noqa: E402
from src.models import fit_model, model_params  # noqa: E402
from src.postprocess import image_scores, patch_mask_fraction, upsample_maps  # noqa: E402
from src.utils import load_json  # noqa: E402

MODELS = ("pca", "kmeans", "knn")
DEFECTS = ("bent", "color", "flip", "scratch")


def nearest_rows(queries: np.ndarray, memory: np.ndarray) -> np.ndarray:
    """Index of the nearest memory row (Euclidean) for every query row."""
    memory = np.ascontiguousarray(memory, dtype=np.float32)
    mem_sq = np.einsum("ij,ij->i", memory, memory)
    out = np.empty(len(queries), dtype=np.int64)
    step = int(np.clip(8_000_000 // len(memory), 64, 16384))
    for start in range(0, len(queries), step):
        block = np.ascontiguousarray(queries[start:start + step], dtype=np.float32)
        # ||q - m||^2 = ||q||^2 + ||m||^2 - 2 q.m ; ||q||^2 is the same for every m, so skip it
        out[start:start + step] = (mem_sq[None, :] - 2.0 * (block @ memory.T)).argmin(axis=1)
    return out


def split_parts(diff: np.ndarray, w: np.ndarray):
    """diff (P, D) -> (inside, outside) lengths (P,), relative to the subspace spanned by W (D, K)."""
    coords = diff @ w                                   # W is orthonormal, so ||W W^T v|| = ||W^T v||
    inside_sq = np.einsum("ij,ij->i", coords, coords)
    total_sq = np.einsum("ij,ij->i", diff, diff)
    return np.sqrt(inside_sq), np.sqrt(np.maximum(total_sq - inside_sq, 0.0))


def to_image_scores(patch_values: np.ndarray, shape, cfg: dict) -> np.ndarray:
    """Patch values -> heatmaps -> image scores, the same post-processing as step 4."""
    maps = patch_values.reshape(shape)
    return image_scores(upsample_maps(maps, cfg["data"]["crop"], cfg["evaluation"]["gaussian_sigma"]))


def auroc_per_defect(scores: np.ndarray, types: np.ndarray) -> dict:
    good = types == "good"
    out = {}
    for defect in DEFECTS:
        sel = types == defect
        y = np.r_[np.zeros(good.sum()), np.ones(sel.sum())]
        out[defect] = image_auroc(y, np.r_[scores[good], scores[sel]])
    return out


def main():
    args = base_arg_parser("Extra diagnosis of colour / scratch results").parse_args()
    cfg = config_from_args(args)
    fs = load_features(cfg)
    best_path = results_dir(cfg) / "best_params.json"
    best = load_json(best_path) if best_path.exists() else {}
    if not best:
        print("WARNING: best_params.json not found; using the config values (run step 3 first).")
    out = results_dir(cfg, "diagnosis")

    train = fs.train_patches()
    types = np.asarray(fs.test_types)
    n, h, w, d = fs.test.shape
    x_test = fs.test.reshape(-1, d).astype(np.float32)
    # patch labels for the mean table: a cell is "defect" if > 30 % of it is inside the mask
    cover = patch_mask_fraction(fs.test_masks, (h, w)).reshape(-1)
    patch_type = np.repeat(types, h * w)

    models = {name: fit_model(name, model_params(name, cfg, best), train, cfg) for name in MODELS}
    W = models["pca"].components_                       # (D, K) normal subspace from the PCA model
    print(f"PCA normal subspace: {W.shape[1]} directions out of {d}")

    # ---------------- Experiment A: score / threshold per image ----------------
    table = pd.DataFrame({"path": fs.test_paths, "type": types})
    rows_a = []
    for name, model in models.items():
        thr = alarm_threshold(score_images(model, fs.val, cfg).image_scores,
                              cfg["evaluation"]["threshold_quantile"])
        s = score_images(model, fs.test, cfg).image_scores
        table[f"{name}_score"] = s
        table[f"{name}_ratio"] = s / thr
        top_good = s[types == "good"].max()
        for t in ("good",) + DEFECTS:
            r = s[types == t] / thr
            rows_a.append({"model": name, "type": t, "n": int(r.size), "above_thr": int((r > 1).sum()),
                           "min_ratio": r.min(), "median_ratio": np.median(r), "max_ratio": r.max(),
                           "below_top_good": int((s[types == t] < top_good).sum()) if t != "good" else None})
        print(f"{name:7s} threshold {thr:.3f}")
    df_a = pd.DataFrame(rows_a)
    print("\nExperiment A - image score / threshold (ratio > 1 = alarm). below_top_good = images that "
          "score lower than the highest-scoring good image:")
    print(df_a.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    order = ("good",) + DEFECTS
    rng = np.random.default_rng(0)
    for ax, name in zip(axes, MODELS):
        for i, t in enumerate(order):
            r = table.loc[table.type == t, f"{name}_ratio"].to_numpy()
            ax.scatter(i + rng.uniform(-0.18, 0.18, r.size), r, s=16, alpha=0.75)
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.set_xticks(range(len(order)), order)
        ax.set_title(name)
    axes[0].set_ylabel("image score / threshold")
    fig.tight_layout()
    fig.savefig(out / "scores_vs_threshold.png", dpi=150)
    plt.close(fig)

    # ---------------- Experiment B: inside / outside the normal subspace ----------------
    refs = {"pca": np.broadcast_to(models["pca"].mean_, x_test.shape),
            "kmeans": models["kmeans"].centers_[nearest_rows(x_test, models["kmeans"].centers_)],
            "knn": models["knn"].memory_[nearest_rows(x_test, models["knn"].memory_)]}
    rows_b, rows_m = [], []
    for name in MODELS:
        inside, outside = split_parts(x_test - refs[name], W)
        parts = {"full": np.sqrt(inside ** 2 + outside ** 2), "inside": inside, "outside": outside}
        if name == "pca":            # PCA's own score is the outside part only
            parts = {"full (= outside)": outside}
        for part, values in parts.items():
            s = to_image_scores(values, (n, h, w), cfg)
            table[f"{name}_{part.split()[0]}"] = s
            rows_b.append({"model": name, "part": part, **auroc_per_defect(s, types)})
        for group in ("good", "color", "scratch"):
            sel = (patch_type == group) if group == "good" else ((patch_type == group) & (cover > 0.3))
            rows_m.append({"model": name, "patches": group, "n": int(sel.sum()),
                           "mean_inside": float(inside[sel].mean()) if name != "pca" else None,
                           "mean_outside": float(outside[sel].mean())})
    df_b, df_m = pd.DataFrame(rows_b), pd.DataFrame(rows_m)
    print("\nExperiment B1 - image AUROC per defect type when the score uses only one part "
          "('full' = the model's own score, should match per_defect.csv):")
    print(df_b.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nExperiment B2 - mean patch distance parts (good = patches of good test images; "
          "color / scratch = cells > 30 % inside the defect mask):")
    print(df_m.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    table.to_csv(out / "image_scores.csv", index=False)
    df_b.to_csv(out / "split_auroc.csv", index=False)
    df_m.to_csv(out / "split_means.csv", index=False)
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
