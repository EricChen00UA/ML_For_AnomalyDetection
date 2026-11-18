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
  - RQ1: PCA vs k-means vs k-NN as the normal model (accuracy, memory, speed).
  - RQ2: frozen ResNet-18 features vs handcrafted features (HOG-style, LBP, colour).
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
  KMeans / ROC, scikit-image LBP, torchvision ResNet-18 weights). Never copy code from anomaly-
  detection repositories (anomalib, the official PatchCore / PaDiM / CutPaste code, Kaggle notebooks).
- The pretrained CNN is a frozen feature extractor only: no training or fine-tuning, no defect data.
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
{resnet18,handcrafted}`, `--category <name>`, `--models pca kmeans knn` (steps 3-4),
`--skip-reference` (step 5). Scripts resolve paths from the project root, so they can be run from
any folder.

## Architecture

```
image (700x700) -> resize 256 -> center crop 224 -> uint8 (224, 224, 3)            src/data.py
  -> patch features (28, 28, D): D = 384 resnet18 | 50 handcrafted                 src/features/
  -> cache/<category>_<extractor>.npz (float16)                                   src/cache.py
  -> patches (N * 784, D) -> model.fit(normal patches)                            src/models/
  -> model.score_maps -> (N, 28, 28) -> bilinear 224 + Gaussian sigma 4           src/postprocess.py
  -> image score = max of the map -> AUROC, threshold metrics                     src/metrics.py
```

- `scripts/` = one entry point per step; `src/` = reusable library code (imported by scripts,
  tests and notebooks). Steps communicate through files (cache, csv, json).
- All settings live in `configs/default.yaml`; `quick.yaml` extends it via `base:`.
- Models share `PatchModel` (`src/models/base.py`): `fit(patches)`, `score_patches(patches)`,
  `score_maps(feats)`, `memory_mb()`. `fit_model()` fits PCA / k-means on a random subset of
  `max_fit_patches` training patches and gives k-NN all training patches (its sampler chooses).
- Shared evaluation: `src/evaluation.py` (`score_images`, `auroc_metrics`, `alarm_threshold`).
  Selection criterion in step 3: mean of validation image AUROC and pixel AUROC.
- Step 5: candidate pool = `n_candidates` k-means centers; a genome is a boolean mask over the
  candidates. `SubsetEvaluator` precomputes candidate-to-validation-patch distances (C x Q), so a
  fitness evaluation is a column-wise minimum. Fitness = mean(image AUROC, patch AUROC) on
  validation, image score = max patch score (no smoothing, for speed). k-NN uses k = 1 in step 5.
- Outputs: `results/<category>/<extractor>/` (step 3), `.../test/` (step 4), `.../compression/`
  (step 5), `results/<category>/summary_test.csv` (all extractors), `results/<category>/data/` (step 1).

Methods: course topics = PCA, k-means, k-NN, GA, NSGA-II, ROC / validation. Additional =
frozen ResNet-18 features, HOG-style / LBP features, CutPaste, greedy coreset, Gaussian smoothing.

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
- [ ] Download metal_nut and run steps 1-4 with resnet18; sanity-check figures and numbers.
- [ ] Steps 2-4 with `--extractor handcrafted` (RQ2).
- [ ] Step 5 with the default config (RQ3); check GA / NSGA-II convergence plots.
- [ ] Decide whether more categories are needed (VisA is a CC BY 4.0 option) - discuss first.
- [ ] Report (at most 10 pages), figures in `report/figures/`, slides, contribution table.

## Git workflow

- Branch per task (`feature/<short-name>`), pull request, the other member reviews before merge.
- Suggested ownership: Member A = `src/features`, `src/models`, steps 2-4, RQ1/RQ2 writing;
  Member B = `src/optimize`, `src/memory.py`, step 5, RQ3 writing and figures. Shared: config,
  evaluation, README, report.
- Commit messages: imperative, short (e.g. "Add per-defect recall to step 4").
