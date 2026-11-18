"""Feature cache: step 2 extracts features once and saves them; steps 3-5 only load them.
特徵快取：特徵只算一次存成 .npz（float16 省一半空間），後面的步驟直接讀，不用每次重跑 CNN。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import cache_path

ARRAY_KEYS = ("train", "val", "syn", "test", "syn_images", "syn_masks", "syn_sources",
              "test_labels", "test_masks", "test_types", "train_paths", "val_paths", "test_paths")


@dataclass
class FeatureSet:
    train: np.ndarray        # (N_train, h, w, D) float16, normal training images
    val: np.ndarray          # (N_val, h, w, D)   normal validation images (held out from train/good)
    syn: np.ndarray          # (N_syn, h, w, D)   synthetic anomalies made from the validation images
    test: np.ndarray         # (N_test, h, w, D)  official test images, used only in steps 4 and 5
    syn_images: np.ndarray   # (N_syn, H, W, 3) uint8
    syn_masks: np.ndarray    # (N_syn, H, W) bool
    syn_sources: np.ndarray  # (N_syn,) which validation image each synthetic image was made from
    test_labels: np.ndarray  # (N_test,) 0 = normal, 1 = defective
    test_masks: np.ndarray   # (N_test, H, W) bool
    test_types: np.ndarray   # (N_test,) "good", "scratch", ...
    train_paths: np.ndarray  # image paths relative to the category folder, e.g. "train/good/000.png"
    val_paths: np.ndarray
    test_paths: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def grid(self) -> tuple[int, int]:
        return tuple(self.train.shape[1:3])

    @property
    def dim(self) -> int:
        return int(self.train.shape[3])

    def train_patches(self) -> np.ndarray:
        """All training patch vectors (N_train * h * w, D) as float32."""
        return self.train.reshape(-1, self.dim).astype(np.float32)

    def validation_set(self):
        """Validation = normal held-out images (label 0) + synthetic anomalies (label 1).
        Returns features (N, h, w, D), image labels (N,) and pixel masks (N, H, W)."""
        feats = np.concatenate([self.val, self.syn])
        labels = np.r_[np.zeros(len(self.val), int), np.ones(len(self.syn), int)]
        normal_masks = np.zeros((len(self.val),) + self.syn_masks.shape[1:], dtype=bool)
        return feats, labels, np.concatenate([normal_masks, self.syn_masks])


def feature_settings(cfg: dict) -> dict:
    """The config values the cached features depend on (used to detect a stale cache)."""
    name = cfg["features"]["extractor"]
    data = {key: cfg["data"][key] for key in ("category", "resize", "crop", "val_ratio")}
    return json.loads(json.dumps({"seed": cfg["seed"], "data": data, "synthetic": cfg["synthetic"],
                                  "extractor": name, "extractor_params": cfg["features"][name]}))


def save_features(path: Path, fs: FeatureSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: getattr(fs, key) for key in ARRAY_KEYS}
    np.savez(path, meta=np.array(json.dumps(fs.meta)), **arrays)


def load_features(cfg: dict) -> FeatureSet:
    path = cache_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"Feature cache not found: {path}\n"
            f"Run step 2 first:  python scripts/step2_extract_features.py "
            f"--extractor {cfg['features']['extractor']}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ARRAY_KEYS}
        meta = json.loads(str(data["meta"]))
    if meta.get("settings") != feature_settings(cfg):
        print("WARNING: the feature cache was built with different data / feature settings.\n"
              "         Re-run step 2 so that the cached features match the current config.")
    return FeatureSet(**arrays, meta=meta)
