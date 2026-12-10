"""Regression tests for the uncompressed reference, nested bank comparison and resource reports."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from PIL import Image
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM

from hog_lbp.detectors.team_distance import TeamNearestBankDetector
from hog_lbp.detectors.gaussian_mixture import GaussianMixtureDetector
from hog_lbp.detectors.one_class_svm import OneClassSVMDetector
from hog_lbp.team_banks import BANK_FEATURE, PRIMARY_BANKS


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = """
[data]
root = "data"
category = "fixture"
seed = 7
val_fraction = 0.333
[pipeline]
output_root = "output"
protocol = "team"
detector = "all"
pca_components = 5
threads = 1
heatmaps_per_type = 1
gaussian_sigma = 4.0
[models]
reconstruction_components = 2
clusters = 2
neighbors = 1
[team]
formal_comparisons_by_default = true
max_fit_patches = 80
knn_memory_ratio = 0.02
n_examples = 1
pca_grid = [0.85]
kmeans_grid = [2]
knn_grid = [1, 3]
svm_fit_patches = 32
svm_nu = 0.1
svm_kernel_scale_grid = [1, 3]
gmm_fit_patches = 64
gmm_components_grid = [1, 2]
gmm_reg_fraction = 0.01
[validation]
normal_quantile = 0.95
synthetic = true
search = "fixed"
[memory_compression]
enabled = true
candidate_pool_size = 12
min_vectors = 3
max_vectors = 8
population_size = 4
generations = 1
fitness_patches_per_image = 12
rerank_top_candidates = 2
"""


def make_dataset(directory: Path) -> Path:
    config = directory / "fixture.toml"
    config.write_text(CONFIG, encoding="utf-8")
    root = directory / "data" / "fixture"
    rng = np.random.default_rng(23)
    for split, count in (("train/good", 6), ("test/good", 2), ("test/color", 2)):
        folder = root / split
        folder.mkdir(parents=True)
        for i in range(count):
            image = rng.integers(40, 190, (240, 240, 3), dtype=np.uint8)
            if split == "test/color":
                mask = np.zeros((240, 240), dtype=np.uint8)
                mask[64:86, 105:133] = 255
                image[mask > 0] = [230, 20, 84]
                truth = root / "ground_truth" / "color"
                truth.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(truth / f"{i:03}_mask.png")
            Image.fromarray(image).save(folder / f"{i:03}.png")
    return config


def run_cli(config: Path, *args: str) -> Path:
    subprocess.run([sys.executable, "-B", str(PROJECT / "run_pipeline.py"), "--config", str(config), *args],
                   cwd=PROJECT, check=True)
    return sorted((config.parent / "output" / "fixture" / "formal_comparisons").iterdir())[-1]


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FormalComparisonsTest(unittest.TestCase):
    def test_exact_knn_for_multiple_counts(self):
        rng = np.random.default_rng(102)
        bank = rng.normal(size=(17, 6)).astype(np.float32)
        bank[1] = bank[0]
        features = rng.normal(size=(2, 3, 4, 6)).astype(np.float32)
        detector = TeamNearestBankDetector.fit(bank, 3)
        distances = np.sort(np.linalg.norm(features[..., None, :] - bank, axis=-1), axis=-1)
        for k, scores in detector.score_neighbor_counts(features, (1, 3, 7)).items():
            np.testing.assert_allclose(scores, distances[..., :k].mean(axis=-1), atol=2e-6)

    def test_patch_scores_match_reference_estimators(self):
        rng = np.random.default_rng(37)
        train = rng.normal(size=(81, 7))
        images = rng.normal(size=(3, 2, 4, 7)).astype(np.float32)
        queries = images.reshape(-1, 7)
        svm = OneClassSVMDetector.fit(train, 0.1, 30)
        gamma = 30 / (train.shape[1] * train.var())
        self.assertAlmostEqual(svm.gamma, gamma)
        reference = OneClassSVM(nu=0.1, gamma=gamma).fit(train)
        gmm = GaussianMixtureDetector.fit(train, 2, 0.01, 37)
        reg = 0.01 * train.var(axis=0).mean()
        self.assertAlmostEqual(gmm.reg_covar, reg)
        mixture = GaussianMixture(n_components=2, covariance_type="full", reg_covar=reg,
                                  random_state=37, n_init=1, max_iter=200, tol=0.003).fit(train)
        for detector, expected in ((svm, -reference.decision_function(queries)),
                                   (gmm, -mixture.score_samples(queries))):
            np.testing.assert_allclose(detector.score_batch(images), expected.reshape(3, 2, 4), atol=2e-6)
            np.testing.assert_array_equal(detector.score(images[0]), detector.score_batch(images[:1])[0])

    def test_default_model_matrix_and_frozen_choices(self):
        with TemporaryDirectory() as temporary:
            config = make_dataset(Path(temporary))
            output = run_cli(config)
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual((status["unique_primary_test_models"], status["primary_bank_rows"]), (20, 0))
            self.assertFalse((output / "02_hsv_knn_memory").exists())
            folder = output / "01_feature_model_comparison"
            summary = rows(folder / "summary_test.csv")
            winners = rows(folder / "validation_best_features.csv")
            self.assertEqual((len(summary), len(winners)), (20, 5))
            for winner in winners:
                family = [r for r in summary if r["model"] == winner["model"]]
                best = max(family, key=lambda r: float(r["validation_mean_auroc"]))
                self.assertEqual((winner["feature_set"], winner["threshold"]), (best["extractor"], best["threshold"]))
            for stem in ("detections_hog_lbp_hsv", "detections_validation_best"):
                self.assertTrue((folder / f"{stem}.png").is_file())
                for r in rows(folder / f"{stem}.csv"):
                    official = next(s for s in summary if (s["model"], s["extractor"]) == (r["model"], r["feature_set"]))
                    self.assertEqual(r["false_alarms"], official["false_positive"])
                    self.assertEqual(r["missed_defects"], official["false_negative"])
                    self.assertEqual(r["color"], f"{official['true_positive']}/2")
            for r in summary:
                params = json.loads(r["params"])
                if r["model"] == "one_class_svm":
                    self.assertIn(params["kernel_scale"], (1, 3))
                    self.assertEqual((params["fit_vectors"], params["nu"]), (32, 0.1))
                if r["model"] == "gmm":
                    self.assertIn(params["n_components"], (1, 2))
                    self.assertEqual((params["fit_vectors"], params["covariance_type"], params["reg_fraction"]),
                                     (64, "full", 0.01))
                if r["model"] == "knn_full":
                    self.assertEqual((int(r["bank_vectors"]), float(r["retained_fraction"])), (4 * 28 * 28, 1.0))
                fitted = output / "features" / r["extractor"] / "03_detectors" / r["model"]
                normal = [float(p["image_score"]) for p in rows(fitted / "validation_scores.csv") if p["is_anomaly"] == "0"]
                self.assertEqual(float(r["threshold"]), float(np.quantile(np.asarray(normal, dtype=np.float32), 0.95)))
            test_dir = config.parent / "data" / "fixture" / "test"
            test_dir.rename(test_dir.with_name("held_out"))
            validation = run_cli(config, "--validation-only")
            val_folder = validation / "01_feature_model_comparison"
            self.assertEqual(rows(val_folder / "validation_best_features.csv"), winners)
            self.assertFalse((val_folder / "summary_test.csv").exists())

    def test_explicit_legacy_bank_stage(self):
        with TemporaryDirectory() as temporary:
            config = make_dataset(Path(temporary))
            output = run_cli(config, "--formal-stage", "both")
            self.assertEqual(json.loads((output / "run_status.json").read_text())["unique_primary_test_models"], 24)
            model_rows = rows(output / "01_feature_model_comparison" / "summary_test.csv")
            bank_folder = output / "02_hsv_knn_memory"
            bank_rows = rows(bank_folder / "summary_test.csv")
            self.assertEqual(len(model_rows), 20)
            self.assertEqual([r["model"] for r in bank_rows], list(PRIMARY_BANKS))
            full_count = 4 * 28 * 28
            for r in model_rows:
                if r["model"] == "knn_full":
                    self.assertEqual(int(r["bank_vectors"]), full_count)
                    self.assertEqual(float(r["retained_fraction"]), 1.0)
            full = next(r for r in model_rows if r["model"] == "knn_full" and r["extractor"] == BANK_FEATURE)
            self.assertTrue(all(bank_rows[0][key] == val for key, val in full.items()))

            frozen = output / bank_rows[0]["detector_folder_from_run_root"]
            model = joblib.load(frozen / "model.joblib")["detector"]
            with np.load(config.parent / "cache" / f"fixture_{BANK_FEATURE}_team.npz") as cache:
                original = cache["train"].reshape(full_count, -1)
                np.testing.assert_array_equal(model.reference_vectors, original)
            reference_ids = [r["sample_id"] for r in rows(frozen / "test_predictions.csv")]
            for r in bank_rows:
                count = int(r["bank_vectors"])
                location = output / r["detector_folder_from_run_root"]
                predictions = rows(location / "test_predictions.csv")
                self.assertEqual([p["sample_id"] for p in predictions], reference_ids)
                self.assertEqual(r["neighbors"], full["neighbors"])
                self.assertEqual(float(r["memory_mb"]), count * int(r["feature_dimension"]) * 4 / 1e6)
                self.assertGreater(float(r["inference_peak_rss_mb"]), 0)
                self.assertGreater(float(r["ms_per_image_scoring"]), 0)
                self.assertGreaterEqual(float(r["scoring_cpu_seconds"]), 0)
                normal = [float(p["image_score"]) for p in rows(location / "validation_scores.csv")
                          if p["is_anomaly"] == "0"]
                expected_threshold = np.quantile(np.asarray(normal, dtype=np.float32), 0.95, method="linear")
                self.assertEqual(float(r["threshold"]), float(expected_threshold))
            self.assertEqual(int(bank_rows[1]["bank_vectors"]), round(0.02 * full_count))
            self.assertEqual(bank_rows[1]["bank_vectors"], bank_rows[2]["bank_vectors"])
            matched = rows(bank_folder / "matched_capacity.csv")
            for winner in bank_rows[-2:]:
                strategies = {r["bank_strategy"] for r in matched if r["bank_vectors"] == winner["bank_vectors"]}
                self.assertTrue({"random", "coreset", "pool_random", winner["bank_strategy"]} <= strategies)
            for name in ("roc_by_strategy.png", "performance_and_cost.png", "selection/selected_indices.npz"):
                self.assertGreater((bank_folder / name).stat().st_size, 0)
            # With no accessible test tree the standalone banks stage can still calibrate every strategy.
            test_dir = config.parent / "data" / "fixture" / "test"
            test_dir.rename(test_dir.with_name("held_out"))
            validation = run_cli(config, "--formal-stage", "banks", "--validation-only")
            status = json.loads((validation / "run_status.json").read_text())
            self.assertEqual(status["stage"], "validation_finished")
            self.assertEqual(status["primary_bank_rows"], 0)
            self.assertTrue((validation / "02_hsv_knn_memory" / "validation_calibration.csv").is_file())
            self.assertFalse((validation / "01_feature_model_comparison").exists())


if __name__ == "__main__":
    unittest.main()
