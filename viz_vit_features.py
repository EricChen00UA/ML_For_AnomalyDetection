"""Show what ViT-B/16 "sees": tokens, token maps per block, self-attention, and the 1536 numbers of one patch.
示範圖：顯示 ViT-B/16 怎麼把照片切成 token、各個 block 的特徵圖、self-attention（一個 patch 在看整張圖的哪裡），
以及一個 patch 的 1536 個特徵數字。只畫圖，不會改專案的任何檔案。

Run from the project folder (inside the venv), for example:
    python viz_vit_features.py --image data/mvtec/metal_nut/test/scratch/000.png
    python viz_vit_features.py --image data/mvtec/metal_nut/test/color/000.png --patch 5 7
Outputs (in --out, default: results/metal_nut/vit_b16/feature_viz/), prefixed with "<defect type>_<image name>_":
    tokens_and_maps.png   14x14 token grid vs ResNet's 28x28 grid; per block: PCA colouring + 3 channels
    attention.png         where one patch looks (self-attention) at blocks 3, 6 and 9
    patch_vector.png      the 1536 numbers of the same patch as in attention.png vs a typical patch

Preprocessing and features come from the project code (src/data.py, src/features/vit.py), so the
pictures show exactly the features the models use. The attention weights are not returned by
torchvision's forward, so every block is recomputed by hand with need_weights=True; the script checks
that this gives the same output as the block itself.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.data import load_image, load_mask  # noqa: E402
from src.features.vit import ViTPatchExtractor  # noqa: E402

RESIZE, CROP = 256, 224          # same as configs/default.yaml (data.resize, data.crop)
GRID = 14                        # 224 / 16 = 14 tokens per side
MAP_BLOCKS = (3, 6, 9, 12)       # blocks shown in figure 1
ATTN_BLOCKS = (3, 6, 9)          # blocks shown in figure 2
N_CHANNELS = 3                   # channels per block in figure 1 (few, so it stays readable on a slide)


def mask_path_for(image_path: Path):
    """MVTec layout: test/<type>/000.png -> ground_truth/<type>/000_mask.png (None for good images)."""
    path = image_path.parents[2] / "ground_truth" / image_path.parent.name / f"{image_path.stem}_mask.png"
    return path if path.exists() else None


def run_blocks(extractor, image):
    """Forward through all 12 blocks by hand. Returns, per block (1..12):
    tokens  (196, 768) after the LayerNorm that the next block (or the final norm) applies, as in the project
    attn    (197, 197) attention weights averaged over the 12 heads (row = query token, 0 = class token)"""
    net = extractor.net.cpu()
    x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255.0
    x = (x - extractor.mean.cpu()) / extractor.std.cpu()
    x = net.conv_proj(x).flatten(2).transpose(1, 2)                     # (1, 196, 768)
    x = torch.cat([net.class_token, x], dim=1) + net.encoder.pos_embedding
    layers = net.encoder.layers
    tokens, attn = {}, {}
    for number, block in enumerate(layers, start=1):
        a = block.ln_1(x)
        out, weights = block.self_attention(a, a, a, need_weights=True, average_attn_weights=True)
        y = x + out                                                     # dropout is off in eval mode
        y = y + block.mlp(block.ln_2(y))
        assert torch.allclose(y, block(x), atol=1e-4), "hand-written block differs from torchvision"
        x = y
        norm = layers[number].ln_1 if number < len(layers) else net.encoder.ln
        tokens[number] = norm(x)[0, 1:].numpy()                          # drop the class token
        attn[number] = weights[0].numpy()
    return tokens, attn


def pca_rgb(tokens):
    """(196, 768) -> (14, 14, 3): first 3 principal components of this image's tokens shown as colours.
    Similar colour = similar feature vector."""
    centred = tokens - tokens.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt[:3].T
    proj = (proj - proj.min(axis=0)) / (np.ptp(proj, axis=0) + 1e-8)
    return proj.reshape(GRID, GRID, 3)


def draw_grid(ax, image, n, colour):
    ax.imshow(image)
    step = CROP / n
    for i in range(1, n):
        ax.axhline(i * step - 0.5, color=colour, lw=0.5)
        ax.axvline(i * step - 0.5, color=colour, lw=0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def mark_patch(ax, rc, colour, label=None):
    r, c = rc
    ax.add_patch(plt.Rectangle((c * 16 - 0.5, r * 16 - 0.5), 16, 16, fill=False, ec=colour, lw=2.5, label=label))


def main():
    parser = argparse.ArgumentParser(description="Visualise ViT-B/16 tokens, feature maps and attention")
    parser.add_argument("--image", required=True, help="path to one metal_nut image")
    parser.add_argument("--out", default="results/metal_nut/vit_b16/feature_viz", help="folder for the figures")
    parser.add_argument("--patch", type=int, nargs=2, metavar=("ROW", "COL"), default=None,
                        help="query patch for the attention figure (0-13); default: the defect / most unusual patch")
    args = parser.parse_args()
    image_path = Path(args.image)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{image_path.parent.name}_{image_path.stem}_"

    image = load_image(image_path, RESIZE, CROP)
    mpath = mask_path_for(image_path)
    mask = load_mask(mpath, RESIZE, CROP)
    torch.manual_seed(0)
    extractor = ViTPatchExtractor(blocks=[6, 9], device="cpu")         # the project's extractor and settings
    with torch.no_grad():
        tokens, attn = run_blocks(extractor, image)
        feats = extractor.extract(image[None], desc="vit")[0]           # (14, 14, 1536), as in the cache

    # unusual / typical patch: distance of each project feature vector from this image's average patch
    flat = feats.reshape(-1, feats.shape[-1])
    dist = np.linalg.norm(flat - flat.mean(axis=0), axis=1)
    unusual = divmod(int(dist.argmax()), GRID)
    typical = divmod(int(np.abs(dist - np.median(dist)).argmin()), GRID)
    if args.patch:
        query, query_label = tuple(args.patch), "chosen patch"
    elif mask.any():                                                   # the token most covered by the defect
        cover = mask.reshape(GRID, 16, GRID, 16).mean(axis=(1, 3))
        query, query_label = divmod(int(cover.argmax()), GRID), "defect patch"
    else:                                              # "unusual" = least like this image's average patch
        query, query_label = unusual, "most unusual patch"

    # ---- Figure 1: tokens and token maps ----
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(len(MAP_BLOCKS), N_CHANNELS + 2, width_ratios=[1.25] + [1] * (N_CHANNELS + 1))
    ax = fig.add_subplot(gs[0:2, 0])
    draw_grid(ax, image, GRID, "yellow")
    ax.set_title("ViT-B/16: 14 x 14 tokens\n(16 x 16 pixels each)", fontsize=11)
    ax = fig.add_subplot(gs[2:4, 0])
    draw_grid(ax, image, 28, "white")
    ax.set_title("ResNet-18 layer2: 28 x 28 cells\n(8 x 8 pixels each)", fontsize=11)
    for row, number in enumerate(MAP_BLOCKS):
        tok = tokens[number]
        ax = fig.add_subplot(gs[row, 1])
        ax.imshow(pca_rgb(tok), interpolation="nearest")
        ax.set_ylabel(f"block {number}", fontsize=12)
        if row == 0:
            ax.set_title("PCA colouring\n(same colour = similar)", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        picked = np.argsort(tok.std(axis=0))[::-1][:N_CHANNELS]          # channels that vary most here
        for col, ch in enumerate(picked, start=2):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(tok[:, ch].reshape(GRID, GRID), cmap="viridis", interpolation="nearest")
            ax.set_title(f"channel {ch}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("ViT-B/16: the image becomes 196 tokens; every block outputs a 768-number vector per token\n"
                 f"(project uses blocks 6 + 9 -> 1536 numbers per patch)   image: {prefix[:-1]}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}tokens_and_maps.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: self-attention of the query patch and of a typical patch ----
    rows = ((query, query_label, "red"), (typical, "typical patch", "cyan"))
    fig, axes = plt.subplots(len(rows), len(ATTN_BLOCKS) + 1, figsize=(3.2 * (len(ATTN_BLOCKS) + 1), 4.0 * len(rows)))
    for r, (rc, label, colour) in enumerate(rows):
        q = 1 + rc[0] * GRID + rc[1]                                     # +1: token 0 is the class token
        axes[r, 0].imshow(image)
        if mask.any():
            axes[r, 0].contour(mask, levels=[0.5], colors="yellow", linewidths=1)
        mark_patch(axes[r, 0], rc, colour)
        axes[r, 0].set_title(f"{label} (row {rc[0]}, col {rc[1]})", fontsize=10, color=colour if colour == "red" else "black")
        for col, number in enumerate(ATTN_BLOCKS, start=1):
            w = attn[number][q]
            amap = torch.from_numpy(w[1:].reshape(1, 1, GRID, GRID))
            amap = F.interpolate(amap, size=(CROP, CROP), mode="bilinear", align_corners=False)[0, 0].numpy()
            ax = axes[r, col]
            ax.imshow(image)
            ax.imshow(amap / amap.max(), cmap="jet", alpha=0.5)
            mark_patch(ax, rc, "white")
            ax.set_title(f"block {number}  (to class token: {w[0]:.0%})", fontsize=10)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Self-attention: where one patch looks in the whole image (average of 12 heads; red = strong)\n"
                 "a CNN cell only sees a local window; a ViT token can use any part of the image in every block",
                 fontsize=11)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(out / f"{prefix}attention.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: the 1536 numbers of one patch (blocks 6 + 9, exactly the project features) ----
    d = flat.shape[1]
    fig = plt.figure(figsize=(14, 5.5))
    ax_img = fig.add_subplot(1, 3, 1)
    ax_img.imshow(image)
    mark_patch(ax_img, query, "red", query_label)
    mark_patch(ax_img, typical, "cyan", "typical patch")
    ax_img.legend(loc="lower left", fontsize=8)
    ax_img.set_title("14 x 14 patches; two of them marked", fontsize=10)
    ax_img.axis("off")
    lim = np.abs(flat[[query[0] * GRID + query[1], typical[0] * GRID + typical[1]]]).max() * 1.05
    for pos, (rc, colour, label) in enumerate(((query, "red", query_label),
                                               (typical, "tab:cyan", "typical patch")), start=2):
        ax = fig.add_subplot(1, 3, pos)
        ax.bar(np.arange(d), flat[rc[0] * GRID + rc[1]], width=1.0,
               color=["tab:blue"] * (d // 2) + ["tab:orange"] * (d // 2))
        ax.set_title(f"{label}: its {d} numbers", fontsize=10, color=colour)
        ax.set_xlabel("feature index (blue: block 6, 0-767 | orange: block 9, 768-1535)", fontsize=9)
        ax.set_ylim(-lim, lim)
    fig.suptitle(f"One patch = one {d}-number feature vector (after LayerNorm, so values can be negative);\n"
                 "the anomaly score compares such vectors with those of normal patches.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}patch_vector.png", dpi=150)
    plt.close(fig)
    print(f"Saved 3 figures with prefix {out / prefix} (query patch {query}, unusual {unusual}, typical {typical})")


if __name__ == "__main__":
    main()
