"""Compare feature sets on repeatable validation splits without indexing the official test set."""

import csv
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, stdev

from .config import FEATURE_SETS, Settings, validate_settings
from .pipeline import run_pipeline
from .reporting import save_csv, save_json


VALIDATION_METRICS = ("validation_auroc", "validation_recall", "validation_false_positive_rate")


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _summarize(rows: list[dict], group_columns: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[column] for column in group_columns)].append(row)

    summary = []
    for group, runs in sorted(grouped.items()):
        entry = {**dict(zip(group_columns, group, strict=True)), "splits": len(runs)}
        for metric in VALIDATION_METRICS:
            values = [float(row[metric]) for row in runs if row[metric] != ""]
            entry[f"{metric}_mean"] = fmean(values) if values else None
            entry[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        summary.append(entry)
    return summary


def run_validation_study(settings: Settings, seeds: list[int], feature_sets: tuple[str, ...]) -> Path:
    """Run paired feature comparisons on repeated whole-image train/validation splits."""
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Validation study seeds must be integers from 0 through 2**32 - 1.")
    if not feature_sets or any(feature_set not in FEATURE_SETS for feature_set in feature_sets):
        raise ValueError("Choose at least one supported feature set for the validation study.")
    seeds = list(dict.fromkeys(seeds))
    feature_sets = tuple(dict.fromkeys(feature_sets))
    for feature_set in feature_sets:
        validate_settings(replace(settings, feature_set=feature_set))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    study = settings.output_root / settings.category / "validation_studies" / stamp
    study.mkdir(parents=True, exist_ok=False)
    status = study / "run_status.json"
    save_json(study / "study_config.json", {
        "category": settings.category, "seeds": seeds, "feature_sets": feature_sets,
        "methods": settings.methods, "evaluate_official_test": False,
    })
    comparison = []
    by_kind = []
    finished = []
    save_json(status, {"complete": False, "completed_splits": finished})
    for seed in seeds:
        for feature_set in feature_sets:
            name = f"{feature_set}_seed_{seed}"
            print(f"Validation study split {name}.", flush=True)
            split_settings = replace(
                settings, seed=seed, feature_set=feature_set, preprocessing_previews=0, synthetic_previews=0
            )
            run = run_pipeline(split_settings, evaluate_test=False, output_directory=study / name)
            comparison.extend(
                {"seed": seed, "feature_set": feature_set, **row}
                for row in _read_rows(run / "validation_comparison.csv")
            )
            kind_path = run / "validation_by_synthetic_kind.csv"
            if kind_path.is_file():
                by_kind.extend({"seed": seed, "feature_set": feature_set, **row} for row in _read_rows(kind_path))
            finished.append(name)
            save_csv(study / "validation_runs.csv", comparison)
            if by_kind:
                save_csv(study / "validation_by_kind_runs.csv", by_kind)
            save_json(status, {"complete": False, "completed_splits": finished})

    save_csv(study / "validation_stability.csv", _summarize(comparison, ("feature_set", "method")))
    if by_kind:
        save_csv(
            study / "validation_by_kind_stability.csv",
            _summarize(by_kind, ("feature_set", "method", "synthetic_kind")),
        )
    save_json(status, {"complete": True, "completed_splits": finished})
    return study
