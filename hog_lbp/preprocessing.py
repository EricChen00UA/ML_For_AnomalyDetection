"""Align images and masks and standardize grayscale values using normal training statistics."""

from pathlib import Path

import numpy as np
from PIL import Image

RESIZE = 256
CROP = 224
OFFSET = (RESIZE - CROP) // 2
CROP_BOX = (OFFSET, OFFSET, OFFSET + CROP, OFFSET + CROP)


def _crop_box(resize: int, crop: int) -> tuple[int, int, int, int]:
    if crop != CROP or resize < crop:
        raise ValueError(f"Preprocessing requires a {CROP}-pixel crop and resize at least as large as the crop.")
    offset = (resize - crop) // 2
    return offset, offset, offset + crop, offset + crop


def load_rgb(path: Path, *, resize: int = RESIZE, crop: int = CROP) -> np.ndarray:
    """Resize an RGB image with bilinear interpolation and take a centered 224 x 224 crop."""
    crop_box = _crop_box(resize, crop)
    with Image.open(path) as image:
        image = image.convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
        return np.asarray(image.crop(crop_box), dtype=np.uint8).copy()


def gray_u8(rgb: np.ndarray) -> np.ndarray:
    """Convert the preprocessed RGB image to 8-bit grayscale."""
    return np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8).copy()


def fit_gray_statistics(paths: list[Path], *, resize: int = RESIZE, crop: int = CROP) -> dict:
    """Compute the mean and standard deviation of grayscale values in [0, 1] across all cropped training pixels."""
    total = total_squared = 0.0
    count = 0
    for path in paths:
        gray = gray_u8(load_rgb(path, resize=resize, crop=crop)).astype(np.float64) / 255.0
        total += float(gray.sum())
        total_squared += float(np.square(gray).sum())
        count += gray.size
    if not count:
        raise ValueError("Grayscale statistics require a nonempty training set.")
    mean = total / count
    std = float(np.sqrt(max(total_squared / count - mean**2, 0.0)))
    return {
        "gray_mean": mean,
        "gray_std": max(std, 1e-8),
        "training_pixels": count,
        "training_images": len(paths),
        "fit_source": "train normal images only",
        "resize": [resize, resize],
        "crop": [crop, crop],
        "crop_box_in_resized_image": list(_crop_box(resize, crop)),
    }


def standardize(gray: np.ndarray, stats: dict) -> np.ndarray:
    """Standardize grayscale values using statistics from the normal training images."""
    return ((gray.astype(np.float32) / 255.0 - stats["gray_mean"]) /
            stats["gray_std"]).astype(np.float32)


def load_mask(
    path: Path | None, image_path: Path, *, resize: int = RESIZE, crop: int = CROP,
    team_protocol: bool = False,
) -> tuple[np.ndarray, dict]:
    """Align a binary mask with nearest-neighbor resizing and the same crop, or return zeros for a normal image."""
    left, top, right, bottom = _crop_box(resize, crop)
    if path is None:
        return np.zeros((crop, crop), np.uint8), {
            "resized_mask_pixels": 0,
            "cropped_mask_pixels": 0,
            "retained_mask_fraction": None,
            "defect_removed_by_crop": False,
        }
    with Image.open(image_path) as image, Image.open(path) as mask:
        if image.size != mask.size:
            raise ValueError(f"Original image and mask dimensions differ for {image_path} and {path}")
        resized = mask.convert("L").resize((resize, resize), Image.Resampling.NEAREST)
        threshold = 127 if team_protocol else 0
        binary = np.asarray(resized) > threshold
    before = int(binary.sum())
    cropped = binary[top:bottom, left:right].astype(np.uint8)
    after = int(cropped.sum())
    return cropped, {
        "resized_mask_pixels": before,
        "cropped_mask_pixels": after,
        "retained_mask_fraction": after / before if before else 0.0,
        "defect_removed_by_crop": before > 0 and after == 0,
    }
