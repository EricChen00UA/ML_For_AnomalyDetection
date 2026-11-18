"""Step 1: check the dataset and look at it before running any model.
檢查資料：數量對不對、mask 有沒有對上、照片長什麼樣子、合成瑕疵 (CutPaste) 長什麼樣子。

    python scripts/step1_check_data.py
Outputs: results/<category>/data/dataset_examples.png and synthetic_examples.png
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import base_arg_parser, config_from_args, results_dir  # noqa: E402
from src.data import category_dir, load_images, load_masks, load_split  # noqa: E402
from src.synthetic import make_synthetic_set  # noqa: E402
from src.visualize import show_examples  # noqa: E402


def main():
    args = base_arg_parser("Step 1: check the dataset").parse_args()
    cfg = config_from_args(args)
    train, val, test = load_split(cfg)

    print(f"Dataset folder: {category_dir(cfg)}")
    print(f"train/good -> {len(train)} train + {len(val)} validation images "
          f"(val_ratio = {cfg['data']['val_ratio']})")
    for defect, n in sorted(Counter(s.defect_type for s in test).items()):
        print(f"test/{defect:10s} {n:4d} images")
    missing = [s.path.name for s in test if s.label == 1 and s.mask_path is None]
    print(f"defective test images without a mask: {len(missing)}" + (f", e.g. {missing[:3]}" if missing else ""))
    if not train or not val or not any(s.label == 1 for s in test):
        print("WARNING: an empty split. Check data.root / data.category in the config.")
        return
    with Image.open(train[0].path) as img:
        print(f"original image size {img.size[0]}x{img.size[1]} ({img.mode}); model input: "
              f"resize to {cfg['data']['resize']} -> center crop {cfg['data']['crop']}")

    out = results_dir(cfg, "data", per_extractor=False)

    # 1) Six normal training images + two test images of every type, with the ground-truth contour.
    picks = [(s, "train/good") for s in train[:6]]
    for defect in sorted({s.defect_type for s in test}):
        picks += [(s, f"test/{defect}") for s in test if s.defect_type == defect][:2]
    samples = [s for s, _ in picks]
    show_examples(load_images(samples, cfg), load_masks(samples, cfg), [t for _, t in picks],
                  out / "dataset_examples.png")

    # 2) CutPaste synthetic anomalies made from validation images (the same ones step 2 creates).
    n = min(6, len(val))
    val_images = load_images(val[:n], cfg)
    syn_images, syn_masks, _ = make_synthetic_set(val_images, cfg["synthetic"], cfg["seed"])
    show_examples(np.concatenate([val_images, syn_images]), [None] * n + list(syn_masks),
                  ["validation (normal)"] * n + ["synthetic anomaly"] * len(syn_images),
                  out / "synthetic_examples.png", ncols=n)
    print(f"Figures saved in {out}")
    print("Next:  python scripts/step2_extract_features.py")


if __name__ == "__main__":
    main()
