# CLAUDE.md

Guidance for Claude Code in this repository. 給 Claude 看的專案說明：專案背景、課程規定、程式架構、開發慣例與進度。
Keep it current: when a decision is made or a roadmap item is done, update this file.

## Project

- Course: MECE 694 Applied Computational Intelligence for Engineers (University of Alberta), final
  project of a 2-person team, about one month. The project must be at least the workload of a
  course assignment, and is meant to be a robotics / computer-vision portfolio piece.
- Topic: unsupervised industrial defect detection and localisation on MVTec AD `metal_nut`
  (Hugging Face mirror `MSherbinii/mvtec-ad-metal-nut`; the original MVTec site is not available
  to us). Models learn from normal images only, output an image anomaly score and a pixel heatmap.
- Research questions:
  - RQ1: PCA vs k-means vs k-NN vs One-Class SVM vs GMM as the normal model (accuracy, memory, speed).
  - RQ2: frozen ResNet-18 vs frozen ViT-B/16 vs handcrafted features (HOG-style, LBP, colour).
  - One-Class SVM, GMM and ViT-B/16 were added after the presentation at the professor's request
    (one more pretrained backbone, one or two more normal models).
  - RQ3 (main contribution): compress the k-NN memory bank with GA (single objective) and NSGA-II
    (two objectives: 1 - validation AUROC, kept fraction); compare with random, greedy coreset and
    k-means centers of the same size.
- Detailed Chinese explanation of every method and file: `docs/GUIDE_zh.md`.

## How to work with us

- Reply in Traditional Chinese (繁體中文) and keep technical terms in English, e.g.「記憶庫 (memory bank)」.
- Explain step by step, the reason before the code. Both members must be able to explain every line
  to the professor, so prefer simple, readable code over clever code.
- Before a large change (new module, new experiment, changed protocol), give a short plan and wait
  for agreement. Do not add experiments, datasets or features nobody asked for; suggest them instead.
- Small fixes and refactors inside the agreed plan can be done directly; say what changed.

## Course rules (hard constraints)

- Write our own implementation. Library building blocks are allowed (numpy, scipy, scikit-learn
  KMeans / OneClassSVM / GaussianMixture / ROC, scikit-image LBP, torchvision ResNet-18 and
  ViT-B/16 weights). Never copy code from anomaly-
  detection repositories (anomalib, the official PatchCore / PaDiM / CutPaste code, Kaggle notebooks).
- The pretrained networks are frozen feature extractors only: no training or fine-tuning, no defect data.
- Parameter selection is required and must use the validation set only (normal held-out images +
  CutPaste synthetic anomalies). The official test set is read only by steps 4 and 5 and is never
  used to choose anything. Do not add code that tunes on test results.
- Report: at most 10 pages, include run instructions (README.md) and each member's contribution %.
- Check the course AI-use policy before submission and disclose AI assistance as required.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q                                   # unit tests, a few seconds, no data needed
python scripts/download_data.py                       # step 0
python scripts/step1_check_data.py                    # step 1
python scripts/step2_extract_features.py              # step 2 (add --extractor handcrafted for RQ2)
python scripts/step3_tune_on_val.py                   # step 3 (same --extractor flag)
python scripts/step4_final_test.py                    # step 4 (same --extractor flag)
python scripts/step5_memory_compression.py            # step 5
```

Common flags: `--config configs/quick.yaml` (small searches for checking), `--extractor
{resnet18,vit_b16,handcrafted}`, `--category <name>`, `--models pca kmeans knn ocsvm gmm` (steps 3-4),
`--skip-reference` (step 5). Step 3 with `--models` keeps the other models' rows in `tuning.csv` and
`best_params.json`; step 4 rewrites `test_results.csv` with only the models of that run, so run
step 4 for all models. Scripts resolve paths from the project root, so they can be run from
any folder.

## Architecture

```
image (700x700) -> resize 256 -> center crop 224 -> uint8 (224, 224, 3)            src/data.py
  -> patch features (h, w, D): 28x28x384 resnet18 | 14x14x1536 vit_b16 | 28x28x50 handcrafted   src/features/
  -> cache/<category>_<extractor>.npz (float16)                                   src/cache.py
  -> patches (N * 784, D) -> model.fit(normal patches)                            src/models/
  -> model.score_maps -> (N, h, w) -> bilinear 224 + Gaussian sigma 4             src/postprocess.py
  -> image score = max of the map -> AUROC, threshold metrics                     src/metrics.py
```

- `scripts/` = one entry point per step; `src/` = reusable library code (imported by scripts,
  tests and notebooks). Steps communicate through files (cache, csv, json).
- All settings live in `configs/default.yaml`; `quick.yaml` extends it via `base:`.
- Models share `PatchModel` (`src/models/base.py`): `fit(patches)`, `score_patches(patches)`,
  `score_maps(feats)`, `memory_mb()`. `fit_model()` fits PCA / k-means / One-Class SVM / GMM on a
  random subset of `max_fit_patches` training patches (One-Class SVM and GMM take a smaller subset,
  their own `max_samples`) and gives k-NN all training patches (its sampler chooses).
- One-Class SVM and GMM are fitted with scikit-learn; their scoring is our own numpy code, checked
  against scikit-learn in `tests/test_core.py`. One-Class SVM is tuned on `gamma_scale` (kernel
  width), not nu: on a test with fake data nu changed patch AUROC by less than 0.02, gamma by 0.7.
- ViT-B/16: tokens after blocks 6 and 9 (same relative depth as ResNet layer2 / layer3), passed
  through the next block's LayerNorm, class token dropped, 3x3 average; checked against
  torchvision's own forward in `tests/test_core.py`.
- Shared evaluation: `src/evaluation.py` (`score_images`, `auroc_metrics`, `alarm_threshold`).
  Selection criterion in step 3: mean of validation image AUROC and pixel AUROC.
- Step 5: candidate pool = `n_candidates` k-means centers; a genome is a boolean mask over the
  candidates. `SubsetEvaluator` precomputes candidate-to-validation-patch distances (C x Q), so a
  fitness evaluation is a column-wise minimum. Fitness = mean(image AUROC, patch AUROC) on
  validation, image score = max patch score (no smoothing, for speed). k-NN uses k = 1 in step 5.
- Outputs: `results/<category>/<extractor>/` (step 3), `.../test/` (step 4), `.../compression/`
  (step 5), `results/<category>/summary_test.csv` (all extractors), `results/<category>/data/` (step 1).

Methods: course topics = PCA, k-means, k-NN, SVM, GA, NSGA-II, ROC / validation. Additional =
frozen ResNet-18 and ViT-B/16 features, HOG-style / LBP features, CutPaste, greedy coreset, Gaussian
mixture, Gaussian smoothing.

## Conventions

- No magic numbers in code: new parameters go into `configs/default.yaml` with a short comment.
- Reproducibility: seed from the config (`cfg["seed"]`), `np.random.default_rng(seed)` passed down;
  never use the global numpy random state in new code.
- Module docstrings: English description + one Traditional Chinese line explaining the idea.
  Comment the why, not the what. Keep the style of the surrounding code.
- New algorithms get a small test in `tests/test_core.py`; run `python -m pytest -q` after changes.
- Print progress in English only (Windows terminals may not show Chinese correctly).
- Keep everything runnable on a laptop CPU: block-wise distances, float16 cache, subsets for fitting.
- Never commit `data/`, `cache/`, `results/`. Figures for the report are copied to `report/figures/`.

## Pitfalls

- Changing `data`, `synthetic`, `seed` or feature settings requires re-running step 2; steps 3-5
  print a warning when the cache does not match the config.
- Step 4 reads `best_params.json` from step 3; without it, it falls back to the config values.
- Validation AUROC uses synthetic defects, so it is only a proxy for real defects; GA / NSGA-II can
  overfit it. Report validation and test numbers side by side.
- k-means results can differ in the 7th decimal between runs (multi-threaded sums); this is normal.
- `flip` defects change the whole part, not a local patch; expect them to be the hardest type for
  patch-based models and check `per_defect.csv`.
- MVTec AD is CC BY-NC-SA 4.0: cite it, non-commercial use only.

## Status and roadmap

- [x] Pipeline code (steps 0-5), unit tests, README. Smoke-tested on a small synthetic MVTec-like
      dataset with a randomly initialised ResNet (no real numbers yet).
- [x] Download metal_nut and run steps 1-4 with resnet18; sanity-check figures and numbers.
- [x] Steps 2-4 with `--extractor handcrafted` (RQ2).
- [ ] Step 5 with the default config (RQ3); check GA / NSGA-II convergence plots.
- [ ] Decide whether more categories are needed (VisA is a CC BY 4.0 option) - discuss first.
- [ ] Report (at most 10 pages), figures in `report/figures/`, slides, contribution table.
- [x] Presentation given; ResNet-18 results: kNN 0.978 image / 0.971 pixel AUROC.
- [x] Code for ViT-B/16, One-Class SVM and GMM (2026-12-03), tested on fake data only.
- [x] Step 3 `--models ocsvm gmm` + step 4 for resnet18; steps 2-4 for vit_b16 (2026-12-03).
      Test image AUROC: resnet18 kNN 0.978 / GMM 0.973; vit_b16 GMM 1.000 / PCA 0.998 / kNN 0.994.
      GMM chose n_components = 8, the top of the grid, for both extractors.
- [x] The teammate runs step 3 `--models ocsvm gmm` and step 4 for handcrafted.
- [x] Handcrafted features are implemented by the teammate's `hog_lbp` package, now merged; see
      `hog_lbp/README.md` for how to run it.

## Git workflow

- Branch per task (`feature/<short-name>`). Work on a feature branch; merge into main with --no-ff
  after tests pass. Pull requests are optional.
- Suggested ownership: Member A = `src/features`, `src/models`, steps 2-4, RQ1/RQ2 writing;
  Member B = `src/optimize`, `src/memory.py`, step 5, RQ3 writing and figures. Shared: config,
  evaluation, README, report.
- Commit messages: imperative, short (e.g. "Add per-defect recall to step 4").
