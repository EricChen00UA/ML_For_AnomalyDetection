"""Figure for report 5.3: feature-extraction cause (scratch) vs algorithm cause (colour)."""
import sys, json, numpy as np
root = sys.argv[1]; sys.path.insert(0, root)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.config import load_config
from src.cache import load_features
from src.models import fit_model, model_params
from src.evaluation import score_images, alarm_threshold, auroc_metrics
from src.data import load_image, category_dir
import os; os.chdir(root)

def run(extractor, names):
    cfg = load_config("configs/default.yaml", {"features.extractor": extractor})
    fs = load_features(cfg)
    best = json.load(open(f"results/metal_nut/{extractor}/best_params.json"))
    train = fs.train_patches(); out = {}
    for n in names:
        m = fit_model(n, model_params(n, cfg, best), train, cfg)
        val = score_images(m, fs.val, cfg)
        thr = alarm_threshold(val.image_scores, cfg["evaluation"]["threshold_quantile"])
        te = score_images(m, fs.test, cfg)
        r = auroc_metrics(te, fs.test_labels, fs.test_masks)
        print(extractor, n, "thr %.4f img %.4f" % (thr, r["image_auroc"]), flush=True)
        out[n] = dict(thr=thr, lo=float(np.percentile(val.pixel_maps, 50)), maps=te.pixel_maps, s=te.image_scores)
    return cfg, fs, out

cfg, fs, R = run("resnet18", ["knn", "kmeans", "gmm"])
_, _, V = run("vit_b16", ["knn", "kmeans", "gmm"])
types = fs.test_types
def pick(t, target):
    idx = np.flatnonzero(types == t)
    return idx[np.argmin(abs(R["knn"]["s"][idx] - target))]
i_scr, i_col = pick("scratch", 2.19), pick("color", 2.93)
print("scratch", fs.test_paths[i_scr], "color", fs.test_paths[i_col])
d = cfg["data"]; cat = category_dir(cfg)
img = lambda i: load_image(cat / fs.test_paths[i], d["resize"], d["crop"])
panels = [
    (i_scr, R["knn"], "ResNet-18 + kNN"),
    (i_scr, V["knn"], "ViT-B/16 + kNN"),
    (i_col, R["kmeans"], "ResNet-18 + k-means"),
    (i_col, R["gmm"], "ResNet-18 + GMM"),
    (i_col, V["kmeans"], "ViT-B/16 + k-means"),
    (i_col, V["gmm"], "ViT-B/16 + GMM"),
]
fig, axes = plt.subplots(1, 6, figsize=(6.3, 1.2))
for ax, (i, M, title) in zip(axes, panels):
    ax.imshow(img(i))
    m = M["maps"][i]; lo, thr = M["lo"], M["thr"]
    ax.imshow((m - lo) / (thr - lo), cmap="jet", alpha=0.5, vmin=0, vmax=1.6)
    ax.contour(fs.test_masks[i], levels=[0.5], colors="lime", linewidths=0.7)
    if m.max() > thr: ax.contour(m, levels=[thr], colors="white", linewidths=0.8, linestyles="solid")
    ax.set_title(title, fontsize=6.5, pad=2); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(rect=(0, 0, 1, 0.98), w_pad=0.2)
x0 = axes[0].get_position().x0; x1 = axes[1].get_position().x1; x2 = axes[2].get_position().x0; x5 = axes[5].get_position().x1
fig.add_artist(plt.Line2D([xm, xm], [0.03, 0.97], color="gray", lw=0.6, transform=fig.transFigure))
fig.savefig(f"{root}/report/figures/cause_scratch_vs_color.png", dpi=400)
print("saved")
