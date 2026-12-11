"""Measure a frozen detector in a fresh process with identical test features and thread limits."""

import argparse
from importlib.metadata import version
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .team_scoring import score_model


def benchmark_environment() -> dict:
    """Record the CPU, OS and numerical library versions needed to interpret the timings."""
    return {
        "os": platform.platform(), "architecture": platform.machine(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(), "python": platform.python_version(),
        "library_versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
    }


def _peak_resident_bytes() -> int:
    """Read this worker's OS high-water mark, including its loaded bank and feature batch."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
            ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
            ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    read_counters = kernel.K32GetProcessMemoryInfo
    read_counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    read_counters.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not read_counters(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.peak_working_set)


def _worker(model: Path, features_path: Path, destination: Path, crop: int, sigma: float, threads: int) -> None:
    with threadpool_limits(limits=threads):
        detector = joblib.load(model)["detector"]
        features = np.load(features_path, allow_pickle=False)
        cpu_start, wall_start = process_time(), perf_counter()
        patches, pixels, scores, _ = score_model(detector, features, crop, sigma)
        wall, cpu = perf_counter() - wall_start, process_time() - cpu_start
        profile = {
            "scoring_wall_seconds": wall, "scoring_cpu_seconds": cpu,
            "scoring_cpu_ms_per_image": 1000 * cpu / len(scores),
            "scoring_mean_cpu_cores": cpu / wall,
            "scoring_images_per_second": len(scores) / wall,
            "inference_peak_rss_mb": _peak_resident_bytes() / 1e6,
        }
    # Result transfer, process startup, model loading and ground-truth metrics are outside scoring time.
    np.savez(destination / "scores.npz", patches=patches, pixels=pixels, scores=scores)
    (destination / "profile.json").write_text(json.dumps(profile, allow_nan=False), encoding="utf-8")


def score_in_worker(model: Path, feature_file: Path, settings) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with TemporaryDirectory(dir=feature_file.parent) as temp:
        command = [
            sys.executable, "-B", "-m", "hog_lbp.inference_benchmark", str(model.resolve()),
            str(feature_file.resolve()), str(Path(temp).resolve()), str(settings.team.crop),
            str(settings.gaussian_sigma), str(settings.threads),
        ]
        subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
        profile = json.loads((Path(temp) / "profile.json").read_text(encoding="utf-8"))
        with np.load(Path(temp) / "scores.npz", allow_pickle=False) as data:
            return data["patches"], data["pixels"], data["scores"], profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "features", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("crop", type=int)
    parser.add_argument("sigma", type=float)
    parser.add_argument("threads", type=int)
    args = parser.parse_args()
    _worker(args.model, args.features, args.destination, args.crop, args.sigma, args.threads)
