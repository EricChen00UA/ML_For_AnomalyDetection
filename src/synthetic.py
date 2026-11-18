"""CutPaste-style synthetic anomalies for the validation set.
合成瑕疵：從正常照片剪下一塊、改變亮度/顏色（細長的再旋轉），貼到物體上的另一個位置，
得到一張「瑕疵位置已知」的假瑕疵照片。

Why: the training data contains only normal images, but choosing parameters needs anomalous
examples. The real defective images are reserved for the final test (used once), so we make
artificial ones from the validation images instead (idea from Li et al., CutPaste, CVPR 2021).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image


def _rectangle_size(rng, h, w, area_ratio, aspect_ratio):
    area = rng.uniform(*area_ratio) * h * w
    aspect = math.exp(rng.uniform(math.log(aspect_ratio[0]), math.log(aspect_ratio[1])))
    ph = int(round(math.sqrt(area / aspect)))
    pw = int(round(math.sqrt(area * aspect)))
    return max(2, min(ph, h // 2)), max(2, min(pw, w // 2))


def _scar_size(rng, h, w):
    """Thin, long patch that looks like a scratch."""
    length = int(rng.uniform(0.10, 0.25) * max(h, w))
    width = int(rng.integers(2, 7))
    return width, max(length, 4)


def cutpaste(image: np.ndarray, rng: np.random.Generator, area_ratio=(0.02, 0.10),
             aspect_ratio=(0.3, 3.3), scar_prob=0.5, color_jitter=0.2, center_box=0.7,
             max_tries=10):
    """Create one synthetic anomaly. Returns (new_image uint8 HxWx3, mask bool HxW)."""
    h, w = image.shape[:2]
    for attempt in range(max_tries):
        scar = rng.random() < scar_prob
        ph, pw = _scar_size(rng, h, w) if scar else _rectangle_size(rng, h, w, area_ratio, aspect_ratio)

        # 1) Cut: copy a patch from a random location of the same image.
        sy, sx = rng.integers(0, h - ph + 1), rng.integers(0, w - pw + 1)
        patch = image[sy:sy + ph, sx:sx + pw].astype(np.float32)

        # 2) Change its appearance (brightness / color jitter) so it does not blend in.
        gain = rng.uniform(1 - color_jitter, 1 + color_jitter, size=(1, 1, 3))
        shift = rng.uniform(-color_jitter, color_jitter) * 255
        patch = np.clip(patch * gain + shift, 0, 255).astype(np.uint8)

        # 3) Rotate scars to a random angle; the alpha channel marks the valid pixels.
        rgba = Image.fromarray(patch).convert("RGBA")
        if scar:
            rgba = rgba.rotate(rng.uniform(-60, 60), resample=Image.Resampling.BILINEAR, expand=True)
        rgba = np.asarray(rgba)
        patch_rgb, patch_mask = rgba[..., :3], rgba[..., 3] > 127
        ph, pw = patch_mask.shape
        if ph >= h or pw >= w or not patch_mask.any():
            continue

        # 4) Paste at a random location inside the central box (where the object is).
        y0, x0 = int(h * (1 - center_box) / 2), int(w * (1 - center_box) / 2)
        y1 = max(y0, int(h * (1 + center_box) / 2) - ph)
        x1 = max(x0, int(w * (1 + center_box) / 2) - pw)
        dy = min(int(rng.integers(y0, y1 + 1)), h - ph)
        dx = min(int(rng.integers(x0, x1 + 1)), w - pw)

        out = image.copy()
        region = out[dy:dy + ph, dx:dx + pw]  # a view into `out`
        difference = np.abs(region[patch_mask].astype(np.int16) - patch_rgb[patch_mask].astype(np.int16))
        if difference.mean() < 8 and attempt < max_tries - 1:
            continue  # pasted content looks like what is already there: not a visible defect
        region[patch_mask] = patch_rgb[patch_mask]
        mask = np.zeros((h, w), dtype=bool)
        mask[dy:dy + ph, dx:dx + pw] = patch_mask
        return out, mask
    raise RuntimeError("Could not create a synthetic anomaly; check the synthetic settings.")


def make_synthetic_set(images: np.ndarray, cfg_syn: dict, seed: int):
    """Create cfg_syn['per_image'] synthetic anomalies from every image.
    Returns images (K, H, W, 3), masks (K, H, W) and the index of each source image."""
    rng = np.random.default_rng(seed)
    new_images, masks, sources = [], [], []
    for index, image in enumerate(images):
        for _ in range(int(cfg_syn["per_image"])):
            new, mask = cutpaste(image, rng,
                                 area_ratio=tuple(cfg_syn["area_ratio"]),
                                 aspect_ratio=tuple(cfg_syn["aspect_ratio"]),
                                 scar_prob=cfg_syn["scar_prob"],
                                 color_jitter=cfg_syn["color_jitter"],
                                 center_box=cfg_syn["center_box"])
            new_images.append(new)
            masks.append(mask)
            sources.append(index)
    return np.stack(new_images), np.stack(masks), np.array(sources)
