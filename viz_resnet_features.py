"""Show what ResNet-18 "sees": feature maps of layer1, layer2, layer3 and the 384 numbers of one patch.
示範圖：顯示 ResNet-18 各層的特徵圖，以及一個 patch 的 384 個特徵數字。只畫圖，不會改專案的任何檔案。
 
Run from the project folder (inside the venv), for example:
    python viz_resnet_features.py --image data/mvtec/metal_nut/test/color/000.png
Outputs (in --out, default: current folder):
    resnet_feature_maps.png    input image + 5 example channels of layer1, layer2 and layer3
    resnet_patch_vector.png    the 384-number feature vector of an unusual patch vs a typical patch
"""
import argparse
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
from PIL import Image  # noqa: E402
 
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LAYERS = ("layer1", "layer2", "layer3")
N_CHANNELS = 5
 
 
def load_image(path):
    """Same preprocessing as the project: resize to 256 x 256, centre crop 224 x 224."""
    img = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    return np.asarray(img)[16:240, 16:240].copy()
 
 
def main():
    parser = argparse.ArgumentParser(description="Visualise ResNet-18 feature maps")
    parser.add_argument("--image", required=True, help="path to one metal_nut image")
    parser.add_argument("--out", default=".", help="folder for the two figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
 
    image = load_image(args.image)
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval()
    x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255.0
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
 
    maps = {}
    with torch.no_grad():                       # forward only: the weights are never changed
        h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        for name in LAYERS:
            h = getattr(net, name)(h)
            maps[name] = h
 
    # ---- Figure 1: feature maps (5 channels per layer, the ones that vary most over the image) ----
    fig, axes = plt.subplots(len(LAYERS), N_CHANNELS + 1, figsize=(2.3 * (N_CHANNELS + 1), 2.5 * len(LAYERS)))
    for row, name in enumerate(LAYERS):
        fmap = maps[name][0].numpy()            # (channels, h, w)
        c, hh, ww = fmap.shape
        picked = np.argsort(fmap.reshape(c, -1).std(axis=1))[::-1][:N_CHANNELS]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title("input 224 x 224" if row == 0 else "", fontsize=9)
        axes[row, 0].set_ylabel(f"{name}\n{hh} x {hh} x {c}", fontsize=10)
        for col, ch in enumerate(picked, start=1):
            axes[row, col].imshow(fmap[ch], cmap="viridis", interpolation="nearest")
            axes[row, col].set_title(f"{name} channel {ch}", fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("ResNet-18 feature maps: each channel is one learned filter's answer at every position\n"
                 "(bright = strong response; deeper layers = coarser grid, larger patterns)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "resnet_feature_maps.png", dpi=150)
    plt.close(fig)
 
    # ---- Figure 2: the 384 numbers of one patch, built exactly like the project (layer2 + layer3) ----
    pooled = []
    for name in ("layer2", "layer3"):
        f = F.avg_pool2d(maps[name], 3, stride=1, padding=1, count_include_pad=False)
        if f.shape[-1] != 28:
            f = F.interpolate(f, size=(28, 28), mode="bilinear", align_corners=False)
        pooled.append(f)
    feats = torch.cat(pooled, dim=1)[0].permute(1, 2, 0).numpy()     # (28, 28, 384)
    flat = feats.reshape(-1, 384)
    dist = np.linalg.norm(flat - flat.mean(axis=0), axis=1)         # how different from this image's average patch
    unusual, typical = int(dist.argmax()), int(np.abs(dist - np.median(dist)).argmin())
 
    fig = plt.figure(figsize=(14, 5.5))
    ax_img = fig.add_subplot(1, 3, 1)
    ax_img.imshow(image)
    for idx, colour, label in ((unusual, "red", "most unusual patch"), (typical, "cyan", "typical patch")):
        r, c = divmod(idx, 28)
        ax_img.add_patch(plt.Rectangle((c * 8 - 0.5, r * 8 - 0.5), 8, 8, fill=False, ec=colour, lw=2.5, label=label))
    ax_img.legend(loc="lower left", fontsize=8)
    ax_img.set_title("28 x 28 patches; two of them marked", fontsize=10)
    ax_img.axis("off")
    for pos, (idx, colour, label) in enumerate(((unusual, "red", "most unusual patch"),
                                                (typical, "tab:cyan", "typical patch")), start=2):
        ax = fig.add_subplot(1, 3, pos)
        ax.bar(np.arange(384), flat[idx], width=1.0,
                      color=["tab:blue"] * 128 + ["tab:orange"] * 256)
        ax.set_title(f"{label}: its 384 numbers", fontsize=10, color=colour)
        ax.set_xlabel("feature index (blue: layer2, 0-127 | orange: layer3, 128-383)", fontsize=9)
        ax.set_ylim(0, max(flat[unusual].max(), flat[typical].max()) * 1.05)
    fig.suptitle("One patch = one 384-number feature vector. Patches that look different get different vectors;\n"
                 "the anomaly score is the distance between such vectors.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "resnet_patch_vector.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out / 'resnet_feature_maps.png'} and {out / 'resnet_patch_vector.png'}")
 
 
if __name__ == "__main__":
    main()
 