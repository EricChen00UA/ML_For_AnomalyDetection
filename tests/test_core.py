"""Fast checks of the core algorithms (no dataset needed):  python -m pytest -q
基本單元測試：改了核心程式之後跑一次，確認演算法的行為沒有被改壞。"""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM

from src.distances import distance_matrix, knn_distance
from src.memory import greedy_coreset_indices
from src.metrics import fast_auroc, threshold_metrics
from src.models import GMMModel, KMeansModel, KNNModel, OneClassSVMModel, PCAModel
from src.optimize.fitness import SubsetEvaluator, ValidationObjective
from src.optimize.nsga2 import crowding_distance, hypervolume_2d, non_dominated_sort
from src.postprocess import patch_mask_fraction
from src.synthetic import cutpaste


def test_fast_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    labels = rng.random(500) < 0.3
    scores = np.round(rng.normal(size=500) + labels, 1)   # rounding creates ties
    assert abs(fast_auroc(labels, scores) - roc_auc_score(labels, scores)) < 1e-12


def test_threshold_metrics_counts():
    result = threshold_metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], threshold=0.5)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 1)
    assert result["recall"] == 0.5 and result["fpr"] == 0.5


def test_knn_distance_and_distance_matrix_agree_with_brute_force():
    rng = np.random.default_rng(1)
    queries, memory = rng.normal(size=(50, 8)), rng.normal(size=(30, 8))
    brute = np.linalg.norm(queries[:, None, :] - memory[None, :, :], axis=2)
    np.testing.assert_allclose(distance_matrix(memory, queries), brute.T, atol=1e-4)
    np.testing.assert_allclose(knn_distance(queries, memory, k=1), brute.min(axis=1), atol=1e-4)
    np.testing.assert_allclose(knn_distance(queries, memory, k=3),
                               np.sort(brute, axis=1)[:, :3].mean(axis=1), atol=1e-4)


def test_pca_scores_zero_inside_the_normal_subspace():
    rng = np.random.default_rng(2)
    normal = rng.normal(size=(300, 3)) @ rng.normal(size=(3, 10))   # data lies in a 3-D subspace
    model = PCAModel(n_components=3).fit(normal)
    assert model.score_patches(normal).max() < 1e-3
    assert model.score_patches(rng.normal(size=(5, 10)) * 5).min() > 0.1


def test_kmeans_and_knn_scores_are_distances_to_normal_data():
    normal = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]], dtype=np.float32)
    kmeans = KMeansModel(n_clusters=2, seed=0).fit(normal)
    np.testing.assert_allclose(sorted(kmeans.centers_[:, 0]), [0.05, 10.05], atol=1e-5)
    knn = KNNModel(k=1, memory=normal)
    np.testing.assert_allclose(knn.score_patches(np.array([[0.0, 3.0]], np.float32)), [3.0], atol=1e-5)


def test_greedy_coreset_covers_both_clusters():
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(0, 0.1, (100, 4)), rng.normal(20, 0.1, (5, 4))]).astype(np.float32)
    chosen = greedy_coreset_indices(x, 2, rng)
    assert {int(i >= 100) for i in chosen} == {0, 1}   # one point from each cluster


def test_non_dominated_sort_crowding_and_hypervolume():
    objectives = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1], [0.6, 0.6]])
    fronts = non_dominated_sort(objectives)
    assert set(fronts[0].tolist()) == {0, 1, 2} and set(fronts[1].tolist()) == {3}
    crowd = crowding_distance(objectives[fronts[0]])
    assert np.isinf(crowd).sum() == 2                 # the two end points
    assert abs(hypervolume_2d(np.array([[0.5, 0.5]])) - 0.25) < 1e-12
    assert abs(hypervolume_2d(np.array([[0.2, 0.5], [0.4, 0.3]])) - 0.52) < 1e-12


def test_cutpaste_changes_only_the_masked_pixels():
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    out, mask = cutpaste(image, rng)
    assert mask.any() and out.shape == image.shape
    assert np.array_equal(out[~mask], image[~mask])


def test_patch_mask_fraction_and_subset_evaluator():
    masks = np.zeros((2, 16, 16), dtype=bool)
    masks[1, :8, :8] = True                            # image 1 has a defect in its top-left cell
    fraction = patch_mask_fraction(masks, (2, 2))
    np.testing.assert_allclose(fraction[1], [[1, 0], [0, 0]])
    objective = ValidationObjective([0, 1], fraction, patches_per_image=4, label_threshold=0.3)
    distances = np.array([[0, 0, 0, 0, 5, 0, 0, 0],    # candidate 0 is far from the defect patch
                          [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.float32)
    evaluator = SubsetEvaluator(distances, objective)
    assert evaluator.auroc(np.array([True, False])) == 1.0
    assert evaluator.auroc(np.array([True, True])) == 1.0
    assert evaluator.auroc(np.array([False, True])) == 0.5


def test_ocsvm_scoring_matches_sklearn():
    rng = np.random.default_rng(5)
    normal = rng.normal(size=(400, 6)).astype(np.float32)
    queries = np.vstack([rng.normal(size=(20, 6)), rng.normal(size=(5, 6)) * 4]).astype(np.float32)
    model = OneClassSVMModel(nu=0.1, gamma_scale=3).fit(normal)
    reference = OneClassSVM(nu=0.1, gamma=model.gamma_).fit(normal)
    np.testing.assert_allclose(model.score_patches(queries), -reference.decision_function(queries),
                               rtol=1e-4, atol=1e-4)
    assert model.score_patches(queries[20:]).min() > model.score_patches(queries[:20]).mean()


def test_gmm_scoring_matches_sklearn_and_mahalanobis():
    rng = np.random.default_rng(6)
    normal = (rng.normal(size=(600, 5)) * [3, 1, 1, 0.3, 0.3]).astype(np.float32)
    queries = rng.normal(size=(30, 5)).astype(np.float32)
    model = GMMModel(n_components=2, seed=0).fit(normal)
    reference = GaussianMixture(2, covariance_type="full", reg_covar=model.reg_covar_, random_state=0).fit(normal)
    np.testing.assert_allclose(model.score_patches(queries), -reference.score_samples(queries),
                               rtol=1e-4, atol=1e-3)
    # K = 1: a step along a direction with small normal variation costs more than along a large one
    single = GMMModel(n_components=1).fit(normal)
    wide, narrow = single.score_patches(np.array([[2, 0, 0, 0, 0], [0, 0, 0, 2, 0]], np.float32))
    assert narrow > wide


def test_vit_extractor_matches_torchvision_forward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.features.vit import ViTPatchExtractor

    torch.manual_seed(0)
    extractor = ViTPatchExtractor(blocks=[12], pretrained=False, neighborhood=1, device="cpu")
    images = np.random.default_rng(7).integers(0, 256, size=(2, 224, 224, 3), dtype=np.uint8)
    captured = {}
    extractor.net.encoder.ln.register_forward_hook(lambda module, inp, out: captured.update(out=out))
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        extractor.net((x - extractor.mean) / extractor.std)            # torchvision's own forward
    expected = captured["out"][:, 1:].reshape(2, 14, 14, 768).numpy()   # patch tokens after the final norm
    np.testing.assert_allclose(extractor.extract(images), expected, atol=1e-5)
