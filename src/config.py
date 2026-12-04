"""Configuration, random seeds and output paths.
讀取 YAML 設定檔、固定亂數種子、決定結果與快取檔案要存在哪裡。
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _deep_update(base: dict, update: dict) -> dict:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", None)
    if base_name:  # a config may extend another one, e.g. quick.yaml -> default.yaml
        base_path = Path(base_name)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        cfg = _deep_update(_read_yaml(base_path), cfg)
    return cfg


def set_nested(cfg: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(path: str | Path = "configs/default.yaml", overrides: dict | None = None) -> dict:
    cfg = _read_yaml(resolve(path))
    for dotted_key, value in (overrides or {}).items():
        if value is not None:
            set_nested(cfg, dotted_key, value)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    parser.add_argument("--category", default=None, help="override data.category")
    parser.add_argument("--extractor", default=None, choices=["resnet18", "vit_b16", "handcrafted"],
                        help="override features.extractor")
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config, {"data.category": args.category,
                                    "features.extractor": args.extractor})
    set_seed(cfg["seed"])
    return cfg


def cache_path(cfg: dict) -> Path:
    """Feature cache file, e.g. cache/metal_nut_resnet18.npz."""
    name = f'{cfg["data"]["category"]}_{cfg["features"]["extractor"]}.npz'
    return resolve(cfg["paths"]["cache"]) / name


def results_dir(cfg: dict, *parts: str, per_extractor: bool = True) -> Path:
    """results/<category>/<extractor>/<parts...> (created if missing)."""
    folder = resolve(cfg["paths"]["results"]) / cfg["data"]["category"]
    if per_extractor:
        folder = folder / cfg["features"]["extractor"]
    for part in parts:
        folder = folder / part
    folder.mkdir(parents=True, exist_ok=True)
    return folder
