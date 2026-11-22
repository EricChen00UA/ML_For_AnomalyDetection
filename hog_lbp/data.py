"""Load one MVTec AD category and split whole images before feature extraction."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


TEAM_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class Sample:
    """Image metadata and its ground-truth mask. The sample ID is the category-relative path."""

    sample_id: str
    split: str
    label: int
    defect_type: str
    image_path: Path
    mask_path: Path | None


def _list_images(directory: Path, pattern: str, extensions: tuple[str, ...]) -> list[Path]:
    return sorted(
        path for path in directory.glob(pattern)
        if path.is_file() and path.suffix.lower() in extensions
    )


def _find_mask(directory: Path, stem: str, team_protocol: bool) -> Path:
    stems = (f"{stem}_mask", stem) if team_protocol else (f"{stem}_mask",)
    extensions = TEAM_IMAGE_EXTENSIONS if team_protocol else (".png",)
    for mask_stem in stems:
        for extension in extensions:
            path = directory / f"{mask_stem}{extension}"
            if path.is_file():
                return path
    raise FileNotFoundError(f"Missing defect mask for {stem!r} in {directory}")


def load_samples(
    dataset_root: Path, category: str, val_fraction: float, seed: int, *,
    include_test: bool = True, team_protocol: bool = False,
) -> list[Sample]:
    """Split normal training images and optionally index the official test images and masks."""
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError("category must be a single directory name within Dataset.")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be strictly between 0 and 1.")

    root = (dataset_root / category).resolve()
    required_directories = ("train/good", "test/good", "ground_truth") if include_test else ("train/good",)
    for subdirectory in required_directories:
        directory = root / subdirectory
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing MVTec AD directory {directory}")

    extensions = TEAM_IMAGE_EXTENSIONS if team_protocol else (".png",)
    normal_training_images = _list_images(root / "train/good", "*", extensions)
    test_images = _list_images(root / "test", "*/*", extensions) if include_test else []
    if len(normal_training_images) < 2:
        raise ValueError(f"{category} needs at least two normal images to create training and validation splits.")
    if include_test and {path.parent.name == "good" for path in test_images} != {True, False}:
        raise ValueError(f"The {category} test set must contain both normal and defective images.")

    requested_count = len(normal_training_images) * val_fraction
    validation_count = round(requested_count) if team_protocol else int(np.ceil(requested_count))
    if validation_count < 1:
        raise ValueError("val_fraction is too low and leaves the validation split empty.")
    if validation_count >= len(normal_training_images):
        raise ValueError("val_fraction is too high and leaves the training split empty.")
    permutation = np.random.default_rng(seed).permutation(len(normal_training_images))
    validation_indices = set(permutation[:validation_count].tolist())
    samples = [
        Sample(
            sample_id=path.relative_to(root).as_posix(),
            split="val" if index in validation_indices else "train",
            label=0,
            defect_type="good",
            image_path=path,
            mask_path=None,
        )
        for index, path in enumerate(normal_training_images)
    ]
    for path in test_images:
        defect_type = path.parent.name
        mask = None
        if defect_type != "good":
            mask = _find_mask(root / "ground_truth" / defect_type, path.stem, team_protocol)
        samples.append(
            Sample(
                sample_id=path.relative_to(root).as_posix(),
                split="test",
                label=int(defect_type != "good"),
                defect_type=defect_type,
                image_path=path,
                mask_path=mask,
            )
        )

    if len({sample.image_path.resolve() for sample in samples}) != len(samples):
        raise ValueError("The same image file appears more than once in the dataset.")
    return samples
