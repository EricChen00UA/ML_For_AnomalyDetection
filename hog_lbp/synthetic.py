"""Generate CutPaste and optional local color defects from normal validation images.

The adapter uses the algorithm and defaults from the sibling
synthetic_defect_share/synthetic.py implementation in the HOG + LBP validation pipeline.
"""

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, distance_transform_edt


@dataclass(frozen=True)
class SyntheticDefect:
    """A synthetic image and a same-size binary mask aligned to the input image."""

    rgb: np.ndarray
    mask: np.ndarray
    kind: str = "cutpaste"


def _rectangle_size(
    rng: np.random.Generator,
    height: int,
    width: int,
    area_ratio: tuple[float, float],
    aspect_ratio: tuple[float, float],
) -> tuple[int, int]:
    """Sample the dimensions of a rectangular defect using the given area and aspect ratios."""
    area = rng.uniform(*area_ratio) * height * width
    aspect = math.exp(rng.uniform(math.log(aspect_ratio[0]), math.log(aspect_ratio[1])))
    patch_height = int(round(math.sqrt(area / aspect)))
    patch_width = int(round(math.sqrt(area * aspect)))
    return max(2, min(patch_height, height // 2)), max(2, min(patch_width, width // 2))


def _scar_size(rng: np.random.Generator, height: int, width: int) -> tuple[int, int]:
    """Sample a thin scratch with length scaled to the image size."""
    length = int(rng.uniform(0.10, 0.25) * max(height, width))
    thickness = int(rng.integers(2, 7))
    return thickness, max(length, 4)


def cutpaste(
    image: np.ndarray,
    rng: np.random.Generator,
    area_ratio: tuple[float, float] = (0.02, 0.10),
    aspect_ratio: tuple[float, float] = (0.3, 3.3),
    scar_prob: float = 0.5,
    color_jitter: float = 0.2,
    center_box: float = 0.7,
    max_tries: int = 10,
    *,
    allow_unchanged_last_attempt: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Paste a patch from the same RGB image and return the synthetic image and its boolean mask."""
    height, width = image.shape[:2]
    for attempt in range(max_tries):
        scar = rng.random() < scar_prob
        if scar:
            patch_height, patch_width = _scar_size(rng, height, width)
        else:
            patch_height, patch_width = _rectangle_size(
                rng, height, width, area_ratio, aspect_ratio
            )

        # Sample a patch from the same image and vary its brightness and color.
        source_y = rng.integers(0, height - patch_height + 1)
        source_x = rng.integers(0, width - patch_width + 1)
        patch = image[
            source_y:source_y + patch_height, source_x:source_x + patch_width
        ].astype(np.float32)
        gain = rng.uniform(1 - color_jitter, 1 + color_jitter, size=(1, 1, 3))
        shift = rng.uniform(-color_jitter, color_jitter) * 255
        patch = np.clip(patch * gain + shift, 0, 255).astype(np.uint8)

        # Rotate scratches and use the alpha channel to identify valid patch pixels.
        rgba_patch = Image.fromarray(patch).convert("RGBA")
        if scar:
            rgba_patch = rgba_patch.rotate(
                rng.uniform(-60, 60), resample=Image.Resampling.BILINEAR, expand=True
            )
        rgba = np.asarray(rgba_patch)
        patch_rgb, patch_mask = rgba[..., :3], rgba[..., 3] > 127
        patch_height, patch_width = patch_mask.shape
        if patch_height >= height or patch_width >= width or not patch_mask.any():
            continue

        # Choose a destination in the central region and retry patches with low contrast.
        top = int(height * (1 - center_box) / 2)
        left = int(width * (1 - center_box) / 2)
        bottom = max(top, int(height * (1 + center_box) / 2) - patch_height)
        right = max(left, int(width * (1 + center_box) / 2) - patch_width)
        dest_y = min(int(rng.integers(top, bottom + 1)), height - patch_height)
        dest_x = min(int(rng.integers(left, right + 1)), width - patch_width)
        dest = (slice(dest_y, dest_y + patch_height), slice(dest_x, dest_x + patch_width))

        result = image.copy()
        region = result[dest]
        difference = np.abs(
            region[patch_mask].astype(np.int16) - patch_rgb[patch_mask].astype(np.int16)
        )
        if difference.mean() < 8 and attempt < max_tries - 1:
            continue
        # Team CutPaste accepts any valid paste on the last attempt.
        if not allow_unchanged_last_attempt and not difference.any():
            continue
        region[patch_mask] = patch_rgb[patch_mask]
        mask = np.zeros((height, width), dtype=bool)
        mask[dest] = patch_mask
        return result, mask
    raise ValueError(f"CutPaste failed to generate a valid defect after {max_tries} attempts.")


def _estimate_foreground(image: np.ndarray) -> np.ndarray:
    """Find coherent pixels that differ from the cropped image's border color."""
    rgb = image.astype(np.float32)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=-1)
    median = np.median(border_distance)
    spread = np.median(np.abs(border_distance - median))
    threshold = max(18.0, float(median + 4 * spread + 8))
    foreground = binary_opening(np.linalg.norm(rgb - background, axis=-1) > threshold)
    foreground[[0, -1], :] = False
    foreground[:, [0, -1]] = False
    return foreground


def generate_local_color_defect(image: np.ndarray, rng: np.random.Generator) -> SyntheticDefect | None:
    """Add a feathered chromatic shift inside estimated foreground, or skip the variant."""
    foreground = _estimate_foreground(image)
    margin = distance_transform_edt(foreground)
    short_side = min(foreground.shape)
    min_radius = max(2, round(short_side * 0.045))
    max_radius = max(min_radius, round(short_side * 0.095))
    centers = np.argwhere(margin >= min_radius + 1)
    if not len(centers):
        # Fall back to a smaller patch when foreground is narrow.
        min_radius = max(2, min_radius // 2)
        centers = np.argwhere(margin >= min_radius + 1)
    if not len(centers):
        return None

    for _ in range(6):
        y, x = centers[rng.integers(len(centers))]
        upper = min(max_radius, int(margin[y, x]) - 1)
        radius = int(rng.integers(min_radius, upper + 1))
        dest = (slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1))
        coordinates = np.arange(-radius, radius + 1)
        distance = np.hypot(coordinates[:, None], coordinates[None, :]) / radius
        weight = 0.5 * (1 + np.cos(np.pi * np.minimum(distance, 1)))
        weight *= foreground[dest]

        # Balance red/blue shifts against green to approximately preserve grayscale intensity.
        angle = rng.uniform(0, 2 * np.pi)
        red, blue = np.cos(angle), np.sin(angle)
        green = -(0.299 * red + 0.114 * blue) / 0.587
        direction = np.array([red, green, blue], dtype=np.float32)
        amplitude = rng.uniform(10, 22) / np.max(np.abs(direction))
        region = image[dest]
        shifted = np.clip(np.rint(region + weight[..., None] * amplitude * direction), 0, 255).astype(np.uint8)
        changed = np.any(shifted != region, axis=-1)
        if np.count_nonzero(changed) >= 12:
            result = image.copy()
            result[dest] = shifted
            mask = np.zeros(foreground.shape, dtype=bool)
            mask[dest] = changed
            return SyntheticDefect(rgb=result, mask=mask, kind="local_color")
    return None


def generate_synthetic_defects(
    normal_rgb: np.ndarray, rng: np.random.Generator, *,
    mode: str = "cutpaste", cutpaste_options: dict | None = None, team_protocol: bool = False,
) -> list[SyntheticDefect]:
    """Return the team CutPaste sample or add an optional local color defect in extended mixed mode."""
    if mode not in ("cutpaste", "mixed"):
        raise ValueError("Synthetic mode must be 'cutpaste' or 'mixed'.")
    options = {} if cutpaste_options is None else cutpaste_options
    rgb, mask = cutpaste(normal_rgb, rng, allow_unchanged_last_attempt=team_protocol, **options)
    defects = [SyntheticDefect(rgb=rgb, mask=mask)]
    if mode == "mixed" and not team_protocol:
        # Derive a separate stream so the CutPaste sequence stays identical across the two modes.
        color_rng = np.random.default_rng(deepcopy(rng).bit_generator.random_raw())
        color_defect = generate_local_color_defect(normal_rgb, color_rng)
        if color_defect is not None:
            defects.append(color_defect)
    return defects
