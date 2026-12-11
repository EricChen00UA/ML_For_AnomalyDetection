"""Describe each optional color representation on the same cells as HOG and LBP."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import rgb_to_hsv


_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB to the two D65 CIELAB chroma coordinates used in v3."""
    srgb = rgb.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ _SRGB_TO_XYZ.T) / _D65_WHITE
    delta = 6 / 29
    f_xyz = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    chroma = np.stack((500 * (f_xyz[..., 0] - f_xyz[..., 1]),
                       200 * (f_xyz[..., 1] - f_xyz[..., 2])), axis=-1)
    # Rounded matrix coefficients can otherwise leave small residuals on exact grays.
    chroma[np.all(rgb == rgb[..., :1], axis=-1)] = 0
    return chroma


def _hsv(rgb: np.ndarray) -> np.ndarray:
    """Represent hue on a circle with saturation as its radius. Gray pixels map to the origin."""
    hsv = rgb_to_hsv(rgb.astype(np.float32) / 255.0)
    angle = 2 * np.pi * hsv[..., 0]
    saturation = hsv[..., 1]
    return np.stack((saturation * np.cos(angle), saturation * np.sin(angle)), axis=-1)


def _rgb(rgb: np.ndarray) -> np.ndarray:
    """Keep the original red, green and blue intensities on the unit interval."""
    return rgb.astype(np.float32) / 255.0


@dataclass(frozen=True)
class ColorDescriptor:
    label: str
    channels: tuple[str, ...]
    convert: Callable[[np.ndarray], np.ndarray] | None

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"{stat}_{channel}" for stat in ("mean", "std") for channel in self.channels)


DESCRIPTORS = {
    "hog_lbp": ColorDescriptor("HOG + LBP", (), None),
    "hog_lbp_lab": ColorDescriptor("HOG + LBP + Lab", ("a_star", "b_star"), _lab),
    "hog_lbp_hsv": ColorDescriptor("HOG + LBP + HSV", ("s_cos_h", "s_sin_h"), _hsv),
    "hog_lbp_rgb": ColorDescriptor("HOG + LBP + RGB", ("red", "green", "blue"), _rgb),
}
FEATURE_SETS = tuple(DESCRIPTORS)


def cell_color_statistics(rgb: np.ndarray, descriptor: ColorDescriptor, cell: int) -> np.ndarray:
    """Return channel means followed by population standard deviations for each nonoverlapping cell."""
    if descriptor.convert is None:
        raise ValueError("A color descriptor is required to compute cell statistics.")
    height, width = rgb.shape[:2]
    channels = descriptor.convert(rgb)
    cells = channels.reshape(height // cell, cell, width // cell, cell, len(descriptor.channels))
    return np.concatenate((cells.mean(axis=(1, 3)), cells.std(axis=(1, 3))), axis=-1)
