"""Figures for the report.
畫圖：資料範例、合成瑕疵、熱圖、ROC 曲線、分數分佈、調參曲線、記憶庫壓縮的取捨圖。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")   # write figures to files; no window is opened
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

METHOD_STYLES = {   # step 5 memory-bank methods: (line style, colour)
    "random": ("o-", "tab:gray"),
    "greedy": ("s-", "tab:blue"),
    "kmeans": ("^-", "tab:green"),
    "nsga2": ("D-", "tab:red"),
}


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_examples(images, masks, titles, path, ncols: int = 6) -> None:
    """Grid of images; a red contour marks the defect mask when there is one."""
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.1 * ncols, 2.3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, mask, title in zip(axes.ravel(), images, masks, titles):
        ax.imshow(image)
        if mask is not None and np.any(mask):
            ax.contour(np.asarray(mask, dtype=float), levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(title, fontsize=8)
    _save(fig, path)


def show_heatmaps(images, masks, maps, titles, path, threshold: float | None = None) -> None:
    """Three rows per image: input, ground-truth mask, anomaly map on top of the image.
    All maps share one colour scale; the white contour marks pixels above the alarm threshold."""
    n = len(images)
    vmin = float(min(m.min() for m in maps))
    vmax = float(max(m.max() for m in maps))
    fig, axes = plt.subplots(3, n, figsize=(2.1 * n, 6.6), squeeze=False)
    for j in range(n):
        axes[0, j].imshow(images[j])
        axes[0, j].set_title(titles[j], fontsize=7)
        axes[1, j].imshow(masks[j], cmap="gray", vmin=0, vmax=1)
        axes[2, j].imshow(images[j])
        axes[2, j].imshow(maps[j], cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
        if threshold is not None and maps[j].min() < threshold < maps[j].max():
            axes[2, j].contour(maps[j], levels=[threshold], colors="white", linewidths=0.8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, label in zip(axes[:, 0], ("image", "ground truth", "anomaly map")):
        ax.set_ylabel(label)
    _save(fig, path)


def plot_roc(curves: dict, path, title: str) -> None:
    """curves: name -> (labels, scores)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for name, (labels, scores) in curves.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUROC {roc_auc_score(labels, scores):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, path)


def plot_score_hist(data: dict, path) -> None:
    """data: name -> (labels, image scores, threshold). Shows how well good / defective separate."""
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 3.2), squeeze=False)
    for ax, (name, (labels, scores, threshold)) in zip(axes[0], data.items()):
        labels, scores = np.asarray(labels).astype(bool), np.asarray(scores)
        bins = np.linspace(scores.min(), scores.max(), 30) if scores.max() > scores.min() else 10
        ax.hist(scores[~labels], bins=bins, alpha=0.6, label="good")
        ax.hist(scores[labels], bins=bins, alpha=0.6, label="defective")
        ax.axvline(threshold, color="black", ls="--", lw=1, label="threshold")
        ax.set_title(name)
        ax.set_xlabel("image anomaly score")
    axes[0, 0].set_ylabel("number of test images")
    axes[0, 0].legend(fontsize=8)
    _save(fig, path)


def plot_tuning(df, path) -> None:
    """Validation AUROC for every value of every model's grid (step 3)."""
    models = list(dict.fromkeys(df["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.4), squeeze=False)
    for ax, name in zip(axes[0], models):
        sub = df[df["model"] == name]
        x = np.arange(len(sub))
        for column, style in (("image_auroc", "o-"), ("pixel_auroc", "s-"), ("mean_auroc", "k^--")):
            ax.plot(x, sub[column], style, label=column.replace("_", " "))
        ax.set_xticks(x, [str(v) for v in sub["value"]])
        ax.set_xlabel(sub["param"].iloc[0])
        ax.set_title(name)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("validation AUROC")
    axes[0, 0].legend(fontsize=8)
    _save(fig, path)


def plot_memory_tradeoff(df, path) -> None:
    """Test AUROC against memory size for every memory-bank method (step 5)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("test_image_auroc", "test_pixel_auroc")):
        for method, (style, color) in METHOD_STYLES.items():
            sub = df[df["method"] == method].sort_values("memory_size")
            if len(sub):
                ax.plot(sub["memory_size"], sub[metric], style, color=color, ms=5, label=method)
        ga = df[df["method"] == "ga"]
        if len(ga):
            ax.scatter(ga["memory_size"], ga[metric], marker="*", s=180, color="tab:orange",
                       zorder=3, label="ga")
        ref = df[df["method"] == "reference"]
        if len(ref):
            ax.axhline(ref[metric].iloc[0], ls="--", color="black", lw=1,
                       label=f"reference ({int(ref['memory_size'].iloc[0])} vectors)")
        ax.set_xscale("log")
        ax.set_xlabel("memory size (stored vectors, log scale)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    _save(fig, path)


def plot_ga_history(history, path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(history["generation"], history["best_fitness"], label="best fitness")
    ax.plot(history["generation"], history["mean_fitness"], label="mean fitness")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (validation AUROC - size penalty)")
    ax2 = ax.twinx()
    ax2.plot(history["generation"], history["best_size"], color="tab:gray", ls=":", label="size of best")
    ax2.set_ylabel("memory size of the best individual")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="lower right")
    _save(fig, path)


def plot_pareto(population_obj, front_obj, baselines, n_candidates: int, path) -> None:
    """Validation view of step 5: NSGA-II front vs the baselines (x = memory size)."""
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.scatter(population_obj[:, 1] * n_candidates, 1 - population_obj[:, 0], s=12,
               color="lightgray", label="NSGA-II final population")
    order = np.argsort(front_obj[:, 1])
    ax.plot(front_obj[order, 1] * n_candidates, 1 - front_obj[order, 0], "D-", color="tab:red",
            ms=4, label="NSGA-II Pareto front")
    for method, (style, color) in METHOD_STYLES.items():
        sub = baselines[baselines["method"] == method].sort_values("memory_size")
        if method != "nsga2" and len(sub):
            ax.plot(sub["memory_size"], sub["val_mean_auroc"], style, color=color, ms=5, label=method)
    ga = baselines[baselines["method"] == "ga"]
    if len(ga):
        ax.scatter(ga["memory_size"], ga["val_mean_auroc"], marker="*", s=180, color="tab:orange",
                   zorder=3, label="ga")
    ax.set_xscale("log")
    ax.set_xlabel("memory size (stored vectors, log scale)")
    ax.set_ylabel("validation mean AUROC (image + patch)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_hypervolume(history, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(history["generation"], history["hypervolume"], "o-", ms=3)
    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume of the front")
    ax.grid(alpha=0.3)
    _save(fig, path)
