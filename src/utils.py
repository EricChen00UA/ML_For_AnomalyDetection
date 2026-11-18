"""Small helpers: timing, json / csv output, printing tables, random subsets.
小工具：計時、存 json / csv、印表格、固定種子的隨機抽樣。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


class Timer:
    """with Timer() as t: ...   then read t.seconds"""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(_to_builtin(obj), indent=2), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_table(rows, path: str | Path, title: str | None = None) -> pd.DataFrame:
    """Save rows (list of dicts or DataFrame) as csv and print them."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, index=False)
    if title:
        print(f"\n{title}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return df


def subsample_rows(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    """At most n random rows of x (fixed seed, original order kept)."""
    if len(x) <= n:
        return x
    index = np.random.default_rng(seed).choice(len(x), size=int(n), replace=False)
    return x[np.sort(index)]
