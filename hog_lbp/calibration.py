"""Choose and audit image alarm thresholds on validation scores."""

from decimal import Decimal

import numpy as np


def _score_array(values: np.ndarray) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Calibration scores must be a nonempty one-dimensional array of finite values.")
    return scores


def _false_positive_budget(value: float) -> float:
    rate = float(value)
    if not 0 <= rate < 1:
        raise ValueError("The target false-positive rate must be in [0, 1).")
    return rate


def nominal_fpr(normal_quantile: float) -> float:
    """Use the decimal quantile from the configuration when reporting the nominal FPR."""
    return float(Decimal(1) - Decimal(str(normal_quantile)))


def _allowed_false_positives(count: int, target: float) -> int:
    allowed = int(target * count)
    # Compare the actual integer-count rates at a floating-point boundary.
    if allowed / count > target:
        allowed -= 1
    elif (allowed + 1) / count <= target:
        allowed += 1
    return allowed


def bounded_threshold(normal_scores: np.ndarray, target_fpr: float) -> float:
    """Return the lowest observed threshold allowed by the empirical normal FPR budget.

    Lowering this cutoff would exceed the allowed number of normal false alarms.
    Scores tied with the cutoff are classified as normal.
    """
    scores = _score_array(normal_scores)
    target = _false_positive_budget(target_fpr)
    cutoff_index = scores.size - 1 - _allowed_false_positives(scores.size, target)
    return float(np.partition(scores, cutoff_index)[cutoff_index])


def validation_predictions(
    sample_ids: list[str], source_ids: list[str], kinds: list[str],
    labels: np.ndarray, scores: np.ndarray, threshold: float,
) -> list[dict]:
    """Audit each decision and the change in score from its paired normal image."""
    normal_scores = {
        source: float(score) for source, label, score in zip(source_ids, labels, scores, strict=True) if label == 0
    }
    return [
        {
            "sample_id": name, "source_id": source, "validation_kind": kind, "is_anomaly": int(label),
            "image_score": score, "threshold": threshold, "predicted_anomaly": int(score > threshold),
            "at_threshold": bool(score == threshold), "source_normal_score": normal_scores[source],
            "score_delta_from_source": score - normal_scores[source],
        }
        for name, source, kind, label, score in zip(
            sample_ids, source_ids, kinds, labels, map(float, scores), strict=True
        )
    ]


def calibration_row(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
    method: str,
    normal_quantile: float,
    target_fpr: float,
    quantile_method: str,
) -> dict:
    """Summarize one fixed threshold with strict alarms and exact tie counts.

    Labels of 0 denote normal validation images and labels of 1 denote synthetic
    defects. Rates are None when their class is absent. Threshold provenance is
    recorded separately from the model identifier.
    """
    values = _score_array(scores)
    labels = np.asarray(labels)
    if labels.shape != values.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("Calibration requires one binary label per score.")
    cutoff = float(threshold)
    if not np.isfinite(cutoff):
        raise ValueError("The calibration threshold must be finite.")
    quantile = float(normal_quantile)
    if not 0 <= quantile <= 1:
        raise ValueError("The normal calibration quantile must be in [0, 1].")
    target = _false_positive_budget(target_fpr)

    normal = labels == 0
    synthetic = labels == 1
    alarm = values > cutoff
    tied = values == cutoff
    normal_count = int(np.count_nonzero(normal))
    synthetic_count = int(np.count_nonzero(synthetic))
    fp = int(np.count_nonzero(normal & alarm))
    tp = int(np.count_nonzero(synthetic & alarm))
    fpr = fp / normal_count if normal_count else None
    allowed_fp = _allowed_false_positives(normal_count, target) if normal_count else None
    return {
        "calibration_method": method,
        "normal_quantile": quantile,
        "target_fpr": target,
        "quantile_method": quantile_method,
        "decision_rule": "image_score > threshold",
        "threshold": cutoff,
        "normal_images": normal_count,
        "synthetic_images": synthetic_count,
        "tn": normal_count - fp,
        "fp": fp,
        "max_allowed_fp": allowed_fp,
        "fn": synthetic_count - tp,
        "tp": tp,
        "fpr": fpr,
        "recall": tp / synthetic_count if synthetic_count else None,
        "normal_ties": int(np.count_nonzero(normal & tied)),
        "synthetic_ties": int(np.count_nonzero(synthetic & tied)),
        "meets_target_fpr": fp <= allowed_fp if allowed_fp is not None else None,
    }
