"""Step 2: feature extraction (and the CutPaste synthetic anomalies used for validation).
特徵擷取：把 train / validation / 合成瑕疵 / test 的每張照片轉成 28x28 個 patch 特徵向量，存成快取。
合成瑕疵也在這一步產生（從 validation 正常圖做出來，位置已知），之後 step 3 用來調參。

    python scripts/step2_extract_features.py                         # ResNet-18 features (default)
    python scripts/step2_extract_features.py --extractor handcrafted # handcrafted baseline (RQ2)
Output: cache/<category>_<extractor>.npz
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import numpy as np  # noqa: E402

from src.cache import FeatureSet, feature_settings, save_features  # noqa: E402
from src.config import base_arg_parser, cache_path, config_from_args  # noqa: E402
from src.data import category_dir, load_images, load_masks, load_split  # noqa: E402
from src.features import build_extractor  # noqa: E402
from src.synthetic import make_synthetic_set  # noqa: E402
from src.utils import Timer  # noqa: E402


def main():
    args = base_arg_parser("Step 2: extract patch features").parse_args()
    cfg = config_from_args(args)
    name = cfg["features"]["extractor"]
    train, val, test = load_split(cfg)
    extractor = build_extractor(cfg)
    device = getattr(extractor, "device", "cpu")
    print(f"Feature extractor: {name} (device: {device})")

    val_images = load_images(val, cfg)
    syn_images, syn_masks, syn_sources = make_synthetic_set(val_images, cfg["synthetic"], cfg["seed"])
    image_sets = {"train": load_images(train, cfg), "val": val_images, "syn": syn_images,
                  "test": load_images(test, cfg)}

    feats, seconds, n_images = {}, 0.0, 0
    for key, images in image_sets.items():
        with Timer() as t:
            feats[key] = extractor.extract(images, desc=key)
        seconds += t.seconds
        n_images += len(images)
        print(f"  {key:5s} {len(images):4d} images -> {feats[key].shape}  ({t.seconds:.1f} s)")

    meta = {"settings": feature_settings(cfg), "seconds_per_image": seconds / n_images,
            "created": datetime.now().isoformat(timespec="seconds")}
    if cfg["features"][name].get("standardize", False):
        # z-score with TRAINING statistics only (validation / test never influence the scaling)
        flat = feats["train"].reshape(-1, feats["train"].shape[-1])
        mean, std = flat.mean(axis=0), np.maximum(flat.std(axis=0), 1e-3)
        for key in feats:
            feats[key] = np.clip((feats[key] - mean) / std, -1e3, 1e3)
        meta.update(feature_mean=mean.tolist(), feature_std=std.tolist())

    def relative_paths(samples):   # e.g. "test/scratch/000.png", so the data folder can move
        return np.array([s.path.relative_to(cat_dir).as_posix() for s in samples])

    cat_dir = category_dir(cfg)
    fs = FeatureSet(
        train=feats["train"].astype(np.float16), val=feats["val"].astype(np.float16),
        syn=feats["syn"].astype(np.float16), test=feats["test"].astype(np.float16),
        syn_images=syn_images, syn_masks=syn_masks, syn_sources=syn_sources,
        test_labels=np.array([s.label for s in test]), test_masks=load_masks(test, cfg),
        test_types=np.array([s.defect_type for s in test]),
        train_paths=relative_paths(train), val_paths=relative_paths(val),
        test_paths=relative_paths(test), meta=meta)
    path = cache_path(cfg)
    save_features(path, fs)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.0f} MB); "
          f"{1000 * meta['seconds_per_image']:.1f} ms per image for feature extraction")
    print("Next:  python scripts/step3_tune_on_val.py" + (f" --extractor {name}" if name != "resnet18" else ""))


if __name__ == "__main__":
    main()
