"""Cache training and validation feature arrays with an explicit input fingerprint."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


_FINGERPRINT_KEY = "__cache_fingerprint__"
_FORMAT_VERSION = 1


def fingerprint_files(paths: Iterable[Path]) -> list[dict[str, str | int]]:
    """Record resolved paths, sizes, and modification times in the supplied order."""
    fingerprints = []
    for path in paths:
        resolved = path.resolve()
        stat = resolved.stat()
        fingerprints.append({
            "path": str(resolved),
            "size": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        })
    return fingerprints


def _load(path: Path, stamp: str) -> dict[str, np.ndarray] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive[_FINGERPRINT_KEY].item() == stamp:
                return {name: archive[name] for name in archive.files if name != _FINGERPRINT_KEY} or None
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
        # A missing or incomplete archive can be rebuilt from the original inputs.
        return None
    return None


def load_or_build(
    path: Path, fingerprint: dict, build: Callable[[], dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Load matching cached arrays or atomically save newly built arrays with their original dtypes."""
    stamp = json.dumps(
        {"version": _FORMAT_VERSION, "inputs": fingerprint}, sort_keys=True, allow_nan=False,
        ensure_ascii=False, separators=(",", ":"),
    )
    cached = _load(path, stamp)
    if cached is not None:
        return cached

    arrays = {name: np.asarray(values) for name, values in build().items()}
    if not arrays or _FINGERPRINT_KEY in arrays or any(array.dtype.hasobject for array in arrays.values()):
        raise ValueError("A feature cache requires named arrays without object dtype or reserved metadata keys.")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            np.savez_compressed(stream, **arrays, **{_FINGERPRINT_KEY: np.asarray(stamp)})
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return arrays
