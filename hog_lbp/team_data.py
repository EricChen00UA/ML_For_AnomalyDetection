"""Prepare shared validation images and cache standardized HOG + LBP patches."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Settings
from .data import Sample
from .feature_cache import fingerprint_files, load_or_build
from .features import extract_features
from .preprocessing import gray_u8, load_rgb
from .synthetic import generate_local_color_defect, generate_synthetic_defects


def team_rgb(sample: Sample, settings: Settings) -> np.ndarray:
    return load_rgb(sample.image_path, resize=settings.team.resize, crop=settings.team.crop)


def _read_cutpaste(
    archive: Path, normal: np.ndarray, paths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one CutPaste record per validation source from a legacy or mixed archive."""
    with np.load(archive, allow_pickle=False) as data:
        if not np.array_equal(data["val_paths"], paths):
            raise ValueError("The shared CutPaste archive does not match this run's validation file list.")
        synthetic, masks, sources = data["syn_images"], data["syn_masks"], data["syn_sources"]
        kinds = data["syn_kinds"] if "syn_kinds" in data.files else None

    if synthetic.ndim != 4 or synthetic.shape[1:] != normal.shape[1:] or synthetic.dtype != np.uint8:
        raise ValueError("The archive must contain uint8 RGB images with the validation crop dimensions.")
    if masks.shape != synthetic.shape[:3] or masks.dtype.kind not in "biuf":
        raise ValueError("The archive must contain one aligned numeric or boolean mask per synthetic image.")
    if sources.shape != (len(synthetic),) or sources.dtype.kind not in "iu":
        raise ValueError("The archive must contain one integer source index per synthetic image.")

    if kinds is not None:
        if kinds.shape != sources.shape or kinds.dtype.kind not in "US":
            raise ValueError("The archive must contain one string kind per synthetic image.")
        kinds = kinds.astype(np.str_)
        if not np.isin(kinds, ("cutpaste", "local_color")).all():
            raise ValueError("Archive synthetic kinds must be cutpaste or local_color.")
        keep = kinds == "cutpaste"
        synthetic, masks, sources = synthetic[keep], masks[keep], sources[keep]

    order = np.argsort(sources)
    sources = sources[order]
    if not np.array_equal(sources, np.arange(len(normal))):
        raise ValueError("The archive must contain exactly one CutPaste pair for each validation source.")
    masks = masks[order]
    if not np.isfinite(masks).all():
        raise ValueError("The shared CutPaste archive contains a non-finite defect mask.")
    return synthetic[order], masks.astype(bool, copy=False), sources.astype(np.int64, copy=False)


def validation_images(
    samples: list[Sample], settings: Settings, archive: Path | None
) -> dict[str, np.ndarray]:
    """Order CutPaste pairs by source, then append optional same-source color defects."""
    normal = np.stack([team_rgb(sample, settings) for sample in samples])
    paths = np.asarray([sample.sample_id for sample in samples])
    mode = settings.team.synthetic_mode
    if mode not in ("cutpaste", "mixed"):
        raise ValueError("Team synthetic_mode must be cutpaste or mixed.")
    if archive is None:
        rng = np.random.default_rng(settings.seed)
        defects = [
            generate_synthetic_defects(
                rgb, rng, cutpaste_options=settings.team.cutpaste_options, team_protocol=True
            )[0]
            for rgb in normal
        ]
        synthetic = np.stack([defect.rgb for defect in defects])
        masks = np.stack([defect.mask for defect in defects])
        sources = np.arange(len(samples), dtype=np.int64)
    else:
        synthetic, masks, sources = _read_cutpaste(archive, normal, paths)
    kinds = np.repeat("cutpaste", len(sources))

    if mode == "mixed":
        # This stream is independent of the legacy CutPaste RNG and of archive loading.
        color_rng = np.random.default_rng(np.random.SeedSequence(settings.seed, spawn_key=(1,)))
        color_defects = []
        color_sources = []
        for source, rgb in enumerate(normal):
            color_defect = generate_local_color_defect(rgb, color_rng)
            if color_defect is not None:
                color_defects.append(color_defect)
                color_sources.append(source)
        if color_defects:
            synthetic = np.concatenate((synthetic, np.stack([defect.rgb for defect in color_defects])))
            masks = np.concatenate((masks, np.stack([defect.mask for defect in color_defects])))
            sources = np.concatenate((sources, np.asarray(color_sources, dtype=np.int64)))
            kinds = np.concatenate((kinds, np.repeat("local_color", len(color_defects))))

    if not masks.any(axis=(1, 2)).all():
        raise ValueError("Synthetic validation contains an empty defect mask.")
    return {
        "val_images": normal, "val_paths": paths, "syn_images": synthetic, "syn_masks": masks,
        "syn_sources": sources, "syn_kinds": kinds,
    }


def _extract(images: np.ndarray, feature_set: str) -> tuple[np.ndarray, float]:
    """Time feature extraction from already resized and cropped RGB images."""
    started = perf_counter()
    maps = []
    for rgb in images:
        gray = gray_u8(rgb)
        features, _ = extract_features(
            gray, gray.astype(np.float32) / 255.0,
            color_rgb=rgb, feature_set=feature_set,
        )
        maps.append(features)
    features = np.stack(maps)
    return features, perf_counter() - started


def _standardize(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((features - mean) / std, -1e3, 1e3).astype(np.float16)


def prepare_features(
    train: list[Sample], validation: list[Sample], settings: Settings, archive: Path | None,
    *, paired_images: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Cache only training and validation features. Fit scaling on normal training patches."""
    implementation = Path(__file__).parent
    files = [sample.image_path for sample in train + validation]
    files += [implementation / name for name in (
        "data.py", "features.py", "color_features.py", "preprocessing.py", "synthetic.py", "team_data.py",
    )]
    if archive is not None:
        files.append(archive)
    fingerprint = {
        "files": fingerprint_files(files),
        "feature_set": settings.feature_set, "seed": settings.seed, "val_fraction": settings.val_fraction,
        "resize": settings.team.resize, "crop": settings.team.crop, "cutpaste": settings.team.cutpaste_options,
        "synthetic_mode": settings.team.synthetic_mode,
    }
    path = settings.output_root.parent / "cache" / f"{settings.category}_{settings.feature_set}_team.npz"

    def build() -> dict[str, np.ndarray]:
        data = paired_images if paired_images is not None else validation_images(validation, settings, archive)
        train_raw, train_seconds = _extract(np.stack([team_rgb(sample, settings) for sample in train]), settings.feature_set)
        val_raw, val_seconds = _extract(data["val_images"], settings.feature_set)
        syn_raw, syn_seconds = _extract(data["syn_images"], settings.feature_set)
        patches = train_raw.reshape(-1, train_raw.shape[-1])
        mean = patches.mean(axis=0)
        std = np.maximum(patches.std(axis=0), 1e-3)
        return {
            **data,
            "train": _standardize(train_raw, mean, std),
            "val": _standardize(val_raw, mean, std),
            "syn": _standardize(syn_raw, mean, std),
            "feature_mean": mean, "feature_std": std,
            "extract_seconds": np.asarray(train_seconds + val_seconds + syn_seconds),
        }

    data = load_or_build(path, fingerprint, build)
    if paired_images is not None and any(
        not np.array_equal(data[key], expected) for key, expected in paired_images.items()
    ):
        raise ValueError("Cached validation sources, images or masks differ from the shared comparison inputs.")
    return data


def prepare_test_features(
    images: np.ndarray, cache: dict[str, np.ndarray], settings: Settings
) -> tuple[np.ndarray, float]:
    """Transform official test images with the frozen training statistics."""
    raw, seconds = _extract(images, settings.feature_set)
    return _standardize(raw, cache["feature_mean"], cache["feature_std"]), seconds
