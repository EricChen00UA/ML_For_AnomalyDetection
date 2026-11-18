"""Evaluation metrics.
評估指標：
    AUROC      不用選門檻：隨機拿一張瑕疵圖和一張正常圖，瑕疵圖分數比較高的機率（1 = 完美，0.5 = 亂猜）
    image      每張圖一個分數 -> 判斷「這張有沒有瑕疵」
    pixel      每個像素一個分數 -> 判斷「瑕疵在哪裡」（和 ground-truth mask 比較）
    threshold  門檻 = validation 正常圖分數的第 95 百分位；之後算 recall、FPR、precision、F1
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def fast_auroc(labels, scores) -> float:
    """AUROC from ranks (Mann-Whitney U statistic); equal to the area under the ROC curve.
    Used inside GA / NSGA-II, where it is computed thousands of times."""
    labels = np.asarray(labels).astype(bool).ravel()
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores).ravel())   # ties get their average rank
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def image_auroc(labels, scores) -> float:
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """AUROC over all pixels of all images (defect pixels vs normal pixels)."""
    y = np.asarray(masks).ravel()
    if not y.any() or y.all():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(maps).ravel()))


def threshold_metrics(labels, scores, threshold: float) -> dict:
    """Image-level decisions: an image is flagged as defective when its score > threshold."""
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) > threshold
    tp, fp = int(np.sum(pred & labels)), int(np.sum(pred & ~labels))
    fn, tn = int(np.sum(~pred & labels)), int(np.sum(~pred & ~labels))
    recall = tp / max(tp + fn, 1)            # defective images that were caught
    precision = tp / max(tp + fp, 1)         # alarms that were real defects
    return {
        "recall": recall,
        "fpr": fp / max(fp + tn, 1),         # normal images that raised a false alarm
        "precision": precision,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "accuracy": (tp + tn) / max(labels.size, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def per_defect_metrics(labels, scores, types, threshold: float) -> list[dict]:
    """For every defect type: AUROC against the normal test images and recall at the threshold."""
    scores, types = np.asarray(scores), np.asarray(types)
    good = types == "good"
    rows = []
    for defect in sorted(set(types.tolist()) - {"good"}):
        sel = types == defect
        y = np.r_[np.zeros(good.sum()), np.ones(sel.sum())]
        s = np.r_[scores[good], scores[sel]]
        rows.append({"defect_type": defect, "n_images": int(sel.sum()),
                     "auroc_vs_good": image_auroc(y, s),
                     "recall": float(np.mean(scores[sel] > threshold))})
    rows.append({"defect_type": "good", "n_images": int(good.sum()), "auroc_vs_good": float("nan"),
                 "recall": float("nan"), "false_alarm_rate": float(np.mean(scores[good] > threshold))})
    return rows
