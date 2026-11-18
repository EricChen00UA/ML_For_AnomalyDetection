"""Dataset I/O for the MVTec AD folder layout.
讀取 MVTec AD 格式的資料：列出檔案、切分 train / validation、讀取影像與 mask。

Expected layout (the Hugging Face metal_nut mirror keeps the original layout):
    <root>/<category>/train/good/*.png
    <root>/<category>/test/good/*.png
    <root>/<category>/test/<defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/<image_name>_mask.png
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import resolve

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class Sample:
    path: Path
    label: int               # 0 = normal, 1 = anomalous
    defect_type: str         # "good" or the defect folder name, e.g. "scratch"
    mask_path: Path | None   # ground-truth mask (None for normal images)


def category_dir(cfg: dict) -> Path:
    return resolve(cfg["data"]["root"]) / cfg["data"]["category"]


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def list_train_samples(cat_dir: Path) -> list[Sample]:
    folder = cat_dir / "train" / "good"
    if not folder.is_dir():
        folder = cat_dir / "train"
    return [Sample(p, 0, "good", None) for p in _list_images(folder)]


def find_mask(cat_dir: Path, defect_type: str, image_path: Path) -> Path | None:
    gt_dir = cat_dir / "ground_truth" / defect_type
    for stem in (f"{image_path.stem}_mask", image_path.stem):
        for ext in IMG_EXTS:
            candidate = gt_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def list_test_samples(cat_dir: Path) -> list[Sample]:
    samples: list[Sample] = []
    test_dir = cat_dir / "test"
    if not test_dir.is_dir():
        return samples
    for sub in sorted(d for d in test_dir.iterdir() if d.is_dir()):
        normal = sub.name == "good"
        for path in _list_images(sub):
            mask = None if normal else find_mask(cat_dir, sub.name, path)
            samples.append(Sample(path, 0 if normal else 1, sub.name, mask))
    return samples


def split_train_val(samples: list[Sample], val_ratio: float, seed: int):
    """Hold out part of the normal training images as a validation set (fixed seed)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    n_val = int(round(len(samples) * val_ratio))
    val_idx = set(order[:n_val].tolist())
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val


def load_split(cfg: dict):
    """Return (train_samples, val_samples, test_samples) for the configured category."""
    cat_dir = category_dir(cfg)
    if not cat_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {cat_dir}\n"
            "Download it first:  python scripts/download_data.py")
    train, val = split_train_val(list_train_samples(cat_dir), cfg["data"]["val_ratio"], cfg["seed"])
    return train, val, list_test_samples(cat_dir)


def center_crop(array: np.ndarray, size: int) -> np.ndarray:
    h, w = array.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return array[top:top + size, left:left + size]


def load_image(path: Path, resize: int, crop: int) -> np.ndarray:
    """RGB uint8 array (crop, crop, 3): resize to resize x resize, then center crop."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
        return center_crop(np.asarray(img), crop).copy()


def load_mask(path: Path | None, resize: int, crop: int) -> np.ndarray:
    """Boolean mask (crop, crop) aligned with load_image(); all False when path is None."""
    if path is None:
        return np.zeros((crop, crop), dtype=bool)
    with Image.open(path) as mask:
        mask = mask.convert("L").resize((resize, resize), Image.Resampling.NEAREST)
        return center_crop(np.asarray(mask) > 127, crop).copy()


def load_images(samples: list[Sample], cfg: dict) -> np.ndarray:
    d = cfg["data"]
    return np.stack([load_image(s.path, d["resize"], d["crop"]) for s in samples])


def load_masks(samples: list[Sample], cfg: dict) -> np.ndarray:
    d = cfg["data"]
    return np.stack([load_mask(s.mask_path, d["resize"], d["crop"]) for s in samples])
