# Memory-Efficient Anomaly Detection for Industrial Visual Inspection

**Authors:** Yuto (Eric) Chen, XianYi Xia

MECE 694 (Applied Computational Intelligence for Engineers) final project, University of Alberta.

The models learn only from **normal** images of a part (MVTec AD `metal_nut`). They flag defective
images and draw a heatmap of where the defect is. We compare five "normal models" (PCA, k-means,
k-NN, One-Class SVM, Gaussian mixture) on three kinds of patch features (two frozen
ImageNet-pretrained networks, ResNet-18 and ViT-B/16, and handcrafted HOG / LBP / colour features).
Memory-bank compression with a genetic algorithm (GA) and NSGA-II (step 5) is included in the code
as an additional experiment but is not reported in the final report.

## Research questions

- **RQ1** Which normal model (PCA reconstruction error, k-means distance, k-NN distance, One-Class SVM
  boundary, Gaussian-mixture likelihood) detects and localises defects best, and at what memory /
  speed cost?
- **RQ2** How much do the features matter: frozen CNN (ResNet-18) vs frozen transformer (ViT-B/16)
  vs handcrafted features?
- **RQ3** How small can the k-NN memory bank become when GA / NSGA-II choose its content, compared
  with random sampling, greedy coreset sampling and k-means centers of the same size?
  (additional experiment, not reported in the final report)

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # optional: checks the core algorithms in a few seconds
```

A GPU is optional; everything runs on a laptop CPU. The first run of step 2 downloads the
ResNet-18 ImageNet weights (about 45 MB).

## Data

```bash
python scripts/download_data.py
```

This downloads the `metal_nut` category from the Hugging Face mirror
[MSherbinii/mvtec-ad-metal-nut](https://huggingface.co/datasets/MSherbinii/mvtec-ad-metal-nut) into
`data/mvtec/metal_nut/` (original MVTec AD layout: `train/good`, `test/<type>`,
`ground_truth/<type>`). Another category with the same layout can be placed in `data/mvtec/<name>/`
and selected with `--category <name>`.

## Run

Every script reads `configs/default.yaml`; `--config configs/quick.yaml` runs smaller searches to
check that everything works.

| Step | Command | What it does | Main outputs |
|---|---|---|---|
| 0 | `python scripts/download_data.py` | download the dataset | `data/mvtec/metal_nut/` |
| 1 | `python scripts/step1_check_data.py` | counts, masks, example images, synthetic anomalies | `results/metal_nut/data/*.png` |
| 2 | `python scripts/step2_extract_features.py` | train/val split, CutPaste validation anomalies, patch features | `cache/metal_nut_resnet18.npz` |
| 3 | `python scripts/step3_tune_on_val.py` | choose each model's parameters on the validation set | `tuning.csv`, `best_params.json` |
| 4 | `python scripts/step4_final_test.py` | evaluate once on the test set | `test/test_results.csv`, heatmaps, ROC |
| 5 | `python scripts/step5_memory_compression.py` | memory-bank compression with GA / NSGA-II | `compression/*.csv`, `memory_tradeoff.png` |

For RQ2, run steps 2 to 4 again with `--extractor vit_b16`. Step 4 then writes
`results/metal_nut/summary_test.csv` with both pretrained feature types. The handcrafted results in
the report come from the hog_lbp pipeline (see Handcrafted features below); `--extractor handcrafted`
is an earlier, simpler baseline. The first ViT run downloads about 330 MB of weights.

To add a model to features that were already tuned, tune only the new models (the other models'
rows in `tuning.csv` and `best_params.json` are kept), then run step 4 for all models:

```bash
python scripts/step3_tune_on_val.py --models ocsvm gmm
python scripts/step4_final_test.py
```

Rough run times on a 4-core laptop CPU: step 2 about 1 min, step 3 about 2 min, step 4 about 1 min,
step 5 about 5 to 10 min (about 1 to 2 min with `quick.yaml`).

## Evaluation protocol

- `train/good` is split (seed 42) into 80 % training and 20 % validation images.
- Models are fitted on the training images only.
- Validation = the held-out normal images + one CutPaste synthetic anomaly made from each of them
  (Li et al., 2021). All parameter choices, the alarm threshold and the GA / NSGA-II fitness use
  only this set.
- The official test set (real defects) is used once, in steps 4 and 5, to report results.
- Metrics: image AUROC, pixel AUROC, recall / FPR / precision / F1 at the threshold
  (95th percentile of the validation normal scores), per-defect-type results, time per image,
  model memory.

## Outputs

```
results/<category>/data/                     step 1 figures
results/<category>/<extractor>/              step 3: tuning.csv, best_params.json, tuning.png
results/<category>/<extractor>/test/         step 4: test_results.csv, per_defect.csv, figures
results/<category>/<extractor>/compression/  step 5: compression.csv, GA / NSGA-II histories, figures
results/<category>/summary_test.csv          step 4 results of every extractor (RQ2)
```

## Project structure

```
configs/       default.yaml (all experiment settings), quick.yaml (small searches)
scripts/       one entry point per step (download_data.py, step1 ... step5)
src/
  config.py        config loading, seeds, output paths
  data.py          MVTec folder layout, train/validation split, image and mask loading
  synthetic.py     CutPaste synthetic anomalies
  features/        cnn.py (frozen ResNet-18), vit.py (frozen ViT-B/16), handcrafted.py (HOG-style, LBP, colour)
  cache.py         feature cache (.npz)
  models/          base.py (common interface), pca_model.py, kmeans_model.py, knn_model.py,
                   ocsvm_model.py, gmm_model.py
  memory.py        memory-bank sampling: random, greedy coreset, k-means centers
  distances.py     blockwise Euclidean / k-NN distances
  postprocess.py   upsampling, Gaussian smoothing, image score = max of the map
  metrics.py       AUROC, threshold metrics, per-defect metrics
  evaluation.py    shared scoring / evaluation code for steps 3-5
  optimize/        fitness.py, ga.py, nsga2.py
  visualize.py     figures
tests/         unit tests of the core algorithms
docs/          GUIDE_zh.md: detailed explanation (Traditional Chinese)
```

## Handcrafted features (hog_lbp)

`hog_lbp/` is a separate handcrafted-feature pipeline (HOG + LBP with Lab / HSV / RGB colour
statistics) that compares the five normal models (PCA, k-means, k-NN, One-Class SVM, GMM) on
metal_nut. It has its own entry point (`run_pipeline.py`), config (`configs/default.toml`) and
regression tests (`tests/test_formal_comparisons.py`).

How to run it:

1. Complete [Setup](#setup) and [Data](#data) first, so that the dataset is in `data/mvtec/metal_nut/`:

   ```bash
   pip install -r requirements.txt
   python scripts/download_data.py
   ```

2. From the repository root, run the full comparison (validation, parameter selection and the
   official test):

   ```bash
   python run_pipeline.py
   ```

   To run only validation and parameter selection (no test-set scoring), add `--validation-only`:

   ```bash
   python run_pipeline.py --validation-only
   ```

3. Settings (data path, descriptors, parameter grids) are in `configs/default.toml`. Its paths are
   relative to the `configs/` folder; `[data].root = "../data/mvtec"` points to the dataset above.

4. Results are written to `results/metal_nut/formal_comparisons/<timestamp>/` (one new folder per
   run; `results/` is not tracked by git).

5. `python -m pytest -q` runs both test suites: `tests/test_core.py` (main pipeline) and
   `tests/test_formal_comparisons.py` (hog_lbp).

[hog_lbp/README.md](hog_lbp/README.md) is the teammate's original description of the pipeline and
its results. Its commands and paths were written for a standalone folder; where they differ, follow
this section.

## Methods

| Method | Role | Implementation |
|---|---|---|
| ResNet-18 (frozen, ImageNet weights) | patch feature extractor | torchvision weights; feature pooling is our code |
| ViT-B/16 (frozen, ImageNet weights) | second patch feature extractor (RQ2) | torchvision weights; token extraction and pooling are our code |
| HOG-style gradients, LBP, colour statistics | handcrafted features (RQ2) | our code; LBP codes from scikit-image |
| CutPaste | synthetic validation anomalies | our code |
| PCA | normal subspace, reconstruction error | our code (numpy eigen-decomposition) |
| k-means | normal prototypes, distance to nearest center | scikit-learn KMeans for fitting |
| k-NN + greedy coreset | memory bank, distance to nearest neighbours | our code |
| One-Class SVM (RBF kernel) | boundary around the normal patches | scikit-learn OneClassSVM for fitting; scoring is our code |
| Gaussian mixture (full covariance) | normal density, negative log-likelihood | scikit-learn GaussianMixture for fitting; scoring is our code |
| GA, NSGA-II | memory-bank compression (RQ3) | our code |
| ROC / AUROC | evaluation | scikit-learn for reported metrics, rank-based AUROC for the GA |

## References

- P. Bergmann et al., "MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection," CVPR 2019.
- K. Roth et al., "Towards total recall in industrial anomaly detection" (PatchCore), CVPR 2022.
- C.-L. Li et al., "CutPaste: Self-supervised learning for anomaly detection and localization," CVPR 2021.
- N. Cohen and Y. Hoshen, "Sub-image anomaly detection with deep pyramid correspondences" (SPADE), arXiv 2020.
- K. He et al., "Deep residual learning for image recognition," CVPR 2016.
- N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," CVPR 2005.
- T. Ojala et al., "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," IEEE TPAMI 2002.
- O. Sener and S. Savarese, "Active learning for convolutional neural networks: A core-set approach," ICLR 2018.
- K. Deb et al., "A fast and elitist multiobjective genetic algorithm: NSGA-II," IEEE TEC 2002.

## Team contribution

| Member | Main contributions | Share |
|---|---|---|
| Yuto Chen |Pretrained Model extraction, PCA, k-means, kNN clustering  | 50% |
| Xianyi Xia |Handcraft Extraction, OCSVM, GMM | 50% |

## Data license

MVTec AD is distributed under CC BY-NC-SA 4.0 (non-commercial use). The dataset is not part of
this repository; `data/`, `cache/` and `results/` are ignored by git.
