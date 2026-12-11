"""Map patch anomaly scores to pixels and summarize image- and pixel-level metrics."""

from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve


def dense_score_map(
    patch_scores: np.ndarray, output_shape: tuple[int, int] = (224, 224), sigma: float = 4.0,
    *, boundary: str = "nearest",
) -> np.ndarray:
    """Align scores to the mask with bilinear interpolation and Gaussian smoothing without rescaling."""
    patches = np.asarray(patch_scores, dtype=np.float32)
    if patches.ndim != 2 or not patches.size or not np.isfinite(patches).all():
        raise ValueError("Patch scores must form a nonempty two-dimensional array of finite values.")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("The Gaussian smoothing sigma must be finite and nonnegative.")
    height, width = output_shape
    image = Image.fromarray(patches)
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    return gaussian_filter(np.asarray(resized), sigma=sigma, mode=boundary)


def _ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[float | None, float | None]:
    """Compute AUROC and average precision when both label classes are present."""
    positives = np.count_nonzero(labels)
    if positives == 0 or positives == labels.size:
        return None, None
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def per_defect_summary(predictions: list[dict]) -> list[dict]:
    """Summarize image decisions by defect type using recall for defects and false-positive rate for normal images."""
    groups = defaultdict(list)
    for row in predictions:
        groups[row["defect_type"]].append(row)

    summary = []
    for defect_type, rows in sorted(groups.items()):
        positives = sum(row["is_anomaly"] == 1 for row in rows)
        negatives = len(rows) - positives
        true_positive = sum(row["is_anomaly"] == 1 and row["predicted_anomaly"] == 1 for row in rows)
        false_positive = sum(row["is_anomaly"] == 0 and row["predicted_anomaly"] == 1 for row in rows)
        summary.append({
            "defect_type": defect_type,
            "evaluated_images": len(rows),
            "normal_images": negatives,
            "anomalous_images": positives,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": positives - true_positive,
            "true_negative": negatives - false_positive,
            "image_recall": true_positive / positives if positives else None,
            "image_false_positive_rate": false_positive / negatives if negatives else None,
        })
    return summary


class Evaluation:
    """Record image decisions at a fixed threshold and pool all test pixels for ranking metrics."""

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        if not np.isfinite(self.threshold):
            raise ValueError("The anomaly decision threshold must be finite.")
        self._rows: list[dict] = []
        self._pixel_scores: list[np.ndarray] = []
        self._pixel_labels: list[np.ndarray] = []
        self._pixel_curve: tuple[np.ndarray, np.ndarray] | None = None

    def add(
        self,
        sample_id: str,
        defect_type: str,
        label: int,
        image_score: float,
        pixel_scores: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        """Record an image prediction and pixel scores. Scores equal to the threshold are normal."""
        score = float(image_score)
        scores = np.array(pixel_scores, dtype=np.float32, copy=True)
        labels = np.asarray(mask) > 0
        if label not in (0, 1) or not np.isfinite(score):
            raise ValueError(f"Image {sample_id} must have a label of 0 or 1 and a finite score.")
        if labels.shape != scores.shape or scores.ndim != 2 or not scores.size:
            raise ValueError(f"The score map and mask for {sample_id} must have the same nonempty 2D shape.")
        if not np.isfinite(scores).all():
            raise ValueError(f"Pixel anomaly scores for {sample_id} must all be finite.")

        self._rows.append({
            "sample_id": sample_id,
            "defect_type": defect_type,
            "is_anomaly": int(label),
            "image_score": score,
            "threshold": self.threshold,
            "predicted_anomaly": int(score > self.threshold),
        })
        # Store pixel data in float32 and boolean arrays to avoid a Python object per pixel.
        self._pixel_scores.append(scores.ravel())
        self._pixel_labels.append(labels.ravel())
        self._pixel_curve = None

    def _pooled_pixel_roc(self, labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Compute a pooled pixel ROC curve for both AUROC and plotting."""
        if self._pixel_curve is None and labels.any() and not labels.all():
            fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=True)
            self._pixel_curve = (fpr, tpr)
        return self._pixel_curve

    def pixel_roc(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return exact ROC coordinates for all test pixels, or None if either class is absent."""
        if self._pixel_curve is not None or not self._pixel_labels:
            return self._pixel_curve
        return self._pooled_pixel_roc(
            np.concatenate(self._pixel_labels), np.concatenate(self._pixel_scores)
        )

    def per_defect_pixels(self) -> list[dict]:
        """Pool all pixels in anomalous test images of each defect type.

        The positive class is the defect mask and the negative class is the rest
        of those same images. Normal test images contribute to the overall pixel
        metrics only. AUROC and average precision are None if either class is absent.
        """
        groups = defaultdict(list)
        for index, row in enumerate(self._rows):
            if row["is_anomaly"]:
                groups[row["defect_type"]].append(index)

        summary = []
        for defect_type, indices in sorted(groups.items()):
            labels = np.concatenate([self._pixel_labels[index] for index in indices])
            scores = np.concatenate([self._pixel_scores[index] for index in indices])
            positives = int(np.count_nonzero(labels))
            pixel_auroc, pixel_ap = _ranking_metrics(labels, scores)
            summary.append({
                "defect_type": defect_type,
                "evaluated_images": len(indices),
                "evaluated_pixels": labels.size,
                "anomalous_pixels": positives,
                "normal_pixels": labels.size - positives,
                "anomalous_pixel_fraction": positives / labels.size,
                "pixel_auroc": pixel_auroc,
                "pixel_average_precision": pixel_ap,
            })
        return summary

    def summarize(self) -> tuple[dict, list[dict]]:
        """Return metrics and image predictions. Undefined metrics are None."""
        labels = np.asarray([row["is_anomaly"] for row in self._rows], dtype=bool)
        predictions = np.asarray([row["predicted_anomaly"] for row in self._rows], dtype=bool)
        scores = np.asarray([row["image_score"] for row in self._rows])
        image_auroc, image_ap = _ranking_metrics(labels, scores)
        true_positive = int(np.count_nonzero(labels & predictions))
        false_positive = int(np.count_nonzero(~labels & predictions))
        positives = int(np.count_nonzero(labels))
        negatives = labels.size - positives

        pixel_auroc, pixel_ap = None, None
        evaluated_pixels, anomalous_pixels = 0, 0
        if self._pixel_labels:
            pixel_labels = np.concatenate(self._pixel_labels)
            pixel_scores = np.concatenate(self._pixel_scores)
            evaluated_pixels = pixel_labels.size
            anomalous_pixels = int(np.count_nonzero(pixel_labels))
            curve = self._pooled_pixel_roc(pixel_labels, pixel_scores)
            if curve is not None:
                pixel_auroc = float(auc(*curve))
                pixel_ap = float(average_precision_score(pixel_labels, pixel_scores))

        return {
            "image_auroc": image_auroc,
            "pixel_auroc": pixel_auroc,
            "image_average_precision": image_ap,
            "pixel_average_precision": pixel_ap,
            "image_recall": true_positive / positives if positives else None,
            "image_false_positive_rate": false_positive / negatives if negatives else None,
            "true_negative": negatives - false_positive,
            "false_positive": false_positive,
            "false_negative": positives - true_positive,
            "true_positive": true_positive,
            "image_threshold": self.threshold,
            "evaluated_images": len(self._rows),
            "evaluated_pixels": evaluated_pixels,
            "anomalous_pixels": anomalous_pixels,
        }, [row.copy() for row in self._rows]
