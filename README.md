# Project A v5 - Full-bank model and HSV kNN memory comparisons

The default experiment runs two linked comparisons on `Dataset/metal_nut`. The first compares PCA reconstruction, k-means distance and full-bank kNN for each of four feature sets. The second fixes HOG + LBP + HSV and compares five kNN memory banks. A combined run uses the same frozen HSV full bank, predictions, threshold and timing in both tables. The v4 matrix used a 10% greedy bank in every kNN row.

## Run in VS Code

Open **project_hog_lbp_v5** as the VS Code workspace. Select **v5 - Both formal comparisons** in Run and Debug and press **F5**, or run the following command from its integrated PowerShell terminal.

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe .\run_pipeline.py --formal-stage both
```

Both entry points use the existing virtual environment. Omitting the arguments runs both comparisons with the supplied config. Use `--formal-stage models` for stage 1 only or `--formal-stage banks` for stage 2 only. Separate runs have their own timestamp and benchmark the full bank independently. Use `--validation-only` with either command to stop after model selection and threshold calibration. Change `[data].category` or pass `--category` to select another MVTec AD category. Filtered team runs still accept `--detector` and `--feature-set`.

## What each detector receives

Each of the 28 x 28 locations starts with the same 81 grayscale HOG and 90 grayscale LBP features. Each color channel below contributes its mean and population standard deviation over the aligned 8 x 8 pixel cell. All columns use scaling fitted on normal training patches.

| Feature set | Extra channels | Features per location |
| --- | --- | ---: |
| `hog_lbp` | Grayscale baseline | 171 |
| `hog_lbp_lab` | CIELAB a* and b*, with the v3 D65 conversion | 175 |
| `hog_lbp_hsv` | Saturation-weighted circular hue coordinates, S cos(2πH) and S sin(2πH), where H is in turns | 175 |
| `hog_lbp_rgb` | Original sRGB red, green and blue intensities scaled to [0, 1] | 177 |

HSV maps gray pixels to the origin and joins reds across the hue boundary. Lab omits lightness and HSV omits value. RGB retains brightness information and contributes six dimensions. The comparison measures the effect of each complete descriptor, including these differences.

## Read the comparison

Open `results/metal_nut/formal_comparisons/<timestamp>/` inside v5. A completed combined official run records `complete: true` and `stage: "finished"` in `run_status.json`. There are 12 feature/model rows and five primary bank rows covering 16 distinct primary models. Capacity controls have their own count. In a combined run all model settings and thresholds are frozen before official scoring. The stage 1 test summary is available as soon as its stage status says `tested`.

| Output | Contents |
| --- | --- |
| `01_feature_model_comparison/summary_test.csv` | Twelve feature/model rows. Image and pixel AUROC and average precision, recall, FPR, precision, F1, accuracy, confusion counts, threshold, color hits and misses, time and memory. The four `knn_full` rows have a retained fraction of 1. |
| `01_feature_model_comparison/feature_comparison.png`, `roc_by_model.png` | Metric matrices and one official image ROC panel per detector with the four descriptors overlaid. |
| `02_hsv_knn_memory/summary_test.csv` | Five primary bank strategies in a fixed order. Includes vector counts, retained fraction relative to all training patches, compression factor, scoring speedup and metric differences from full. |
| `02_hsv_knn_memory/roc_by_strategy.png`, `performance_and_cost.png` | Image ROC curves and panels comparing predictive performance, memory, scoring latency and setup time. |
| `02_hsv_knn_memory/paired_predictions.csv` | One row per official image with the five scores and alarm decisions side by side. Filter by `color` to see exactly which cases change after compression. The primary summary also counts new/lost detections and new/resolved false alarms against full. |
| `02_hsv_knn_memory/matched_capacity.csv` | Compare the GA and NSGA-II winners with random and coreset banks of the same size. A random sample from the same center pool controls for the use of centers. |
| `per_defect.csv`, `validation_calibration.csv` in each comparison folder | Per-defect counts, recall and AUROC versus good, plus each frozen threshold and its validation confusion counts. |
| `02_hsv_knn_memory/selection/` | Selected row indices and their source pool, full-validation finalists, sampled GA and NSGA-II histories, Pareto front and search timings. |
| `manifest.csv`, `synthetic_validation.npz`, `data/` | The shared split, exact synthetic pairs and masks, plus dataset and synthetic previews. |
| `features/<feature_set>/` | The team-format tuning tables, calibration audit, test summary, per-image decisions, serialized models, feature scaling, ROC figures and heatmaps for one feature set. Open `test/color/<model>/` for real color detections and misses. |

In the bank table, `detector_folder_from_run_root` points to each model, per-image decisions, pixel metrics and patch grids. For the shared full model this points to `features/hog_lbp_hsv/03_detectors/knn_full/`. Its heatmaps are in the adjoining feature's `test/` directory. Compressed models and their `test/` figures live in `02_hsv_knn_memory/`. All strategies use the same test images, masks, order and heatmap examples.

### Stage 2 bank selection

| Strategy | Selection under the supplied configuration |
| --- | --- |
| Full | Keep every standardized normal training patch at its original feature dimension. With 176 training images and 28 x 28 patches per image this is 137,984 vectors. The PCA/k-means fit cap applies only to those detectors. |
| Random | Uniformly sample 10% of the original normal patches without replacement. |
| Greedy coreset | Keep the same number of original patches as random. Use the team's seeded greedy farthest-first rule in a 128-dimensional projection, then score the original HSV descriptors. |
| GA | Search subsets of 64 to 256 of 2,000 normal-training MiniBatchKMeans centers. Penalize the fraction of the candidate pool retained. |
| NSGA-II | Search the same pool and bounds with two objectives, higher sampled image AUROC and fewer centers. Rerank the sampled Pareto finalists on full validation maps. |

Stage 2 inherits the neighbor count selected on the HSV full bank. Every bank calibrates its own threshold with the same normal validation images and strict alarm rule. Search first compares subsets on fixed patch positions using approximate image scores. Up to four finalists per algorithm then receive the same complete-map scoring used for official inference. GA maximizes mean image/pixel validation AUROC minus the configured size penalty. NSGA-II takes the highest full-map mean AUROC among its shortlisted Pareto candidates and breaks ties by size. Use `matched_capacity.csv` to compare selectors under equal vector counts. Reported `retained_fraction` always uses the original number of training vectors as its denominator.

### Time and memory fields in the formal tables

| Field | Measurement |
| --- | --- |
| `ms_per_image_scoring`, `scoring_images_per_second` | Wall time and throughput on the same batch of standardized test features. Includes neighbor search or model scoring, upsampling, smoothing and the image maximum. |
| `test_image_to_score_ms` | Scoring time per image plus the measured test-only cost of RGB loading, resize/crop, feature extraction and standardization. The HSV preparation measurement is shared across its banks. |
| `scoring_cpu_seconds`, `scoring_cpu_ms_per_image`, `scoring_mean_cpu_cores` | CPU time summed over scoring threads, per-image CPU time and average CPU cores used (CPU seconds divided by wall seconds). Each model runs in a fresh process with the same thread limit. |
| `memory_mb`, `serialized_model_mb`, `inference_peak_rss_mb` | Stored parameter arrays, actual model file size and the worker's OS-reported peak resident memory through inference. All use decimal MB. The peak includes the interpreter, libraries, loaded model, test features and scoring buffers. |
| `fit_seconds`, `other_candidate_fit_seconds`, `validation_selection_seconds`, `setup_seconds` | Selected model or bank construction (including evolutionary search), additional grid fits, and full-map validation/calibration, with their sum. Compressed banks start from the shared standardized source and the frozen k. GA and NSGA-II each include their shareable pool and search initialization once as a standalone cost. |
| `ms_per_image_total` | Legacy team timing, averaged feature extraction across splits plus scoring. Use `test_image_to_score_ms` for the test-only comparison. |

Scoring timings exclude worker startup, file transfer, model loading, ground-truth evaluation and report writing. Peak RSS covers the inference worker, while setup time covers bank construction and validation in the parent. The root run status records elapsed wall time across both stages, shared work and report writing. The root `experiment.json` records the CPU, OS, thread limit and numerical library versions.

## Add a team detector later

1. Implement a fitted detector in `hog_lbp/detectors/`. Provide `score_batch` (input `N x H x W x D`, output `N x H x W`), `score` for one feature map, and `storage_bytes`. Higher scores indicate more anomalous patches.
2. Add one `TeamModelSpec` entry in `hog_lbp/detectors/team_registry.py`. Supply a unique CLI key and report name, a tuned parameter name, its candidate values and the fit function. The default fit input is a seeded subset of normal patches. A detector can supply a preparation function to build its own training bank once per feature set.
3. The team CLI, parameter selection, threshold calibration, synthetic study, test tables and plots enumerate the registry. The supplied registry contains PCA, k-means and memory k-NN. The legacy extended experiments use their own model configuration.

## Team comparison

The team protocol uses one CutPaste image per normal validation image. It applies training-only feature standardization and passes the resulting patches directly to the detectors. PCA and k-means fit up to 50,000 seeded training patches. PCA selects an explained-variance target, k-means selects a cluster count, and formal kNN selects k on its full bank for each descriptor. Validation selects each model by mean image and pixel AUROC. Image scores take the maximum after upsampling and Gaussian smoothing. The default threshold is the linear 95th percentile of normal validation scores.

Use the following stages if you want to inspect the data or tuning before official testing.

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --data-check
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --validation-only
```

Previews are saved under `data/`. The `synthetic_validation.npz` archive contains the validation paths, source indices, synthetic images and aligned masks. To evaluate a teammate's exact CutPaste set, use `--validation-archive path/to/teammate_cache.npz` with matching validation paths and geometry. Training and validation features are cached by descriptor, implementation, source files, split, geometry and synthetic settings.

Within each feature folder, main outputs include `tuning.csv`, `best_params.json`, `tuning.png`, `test/test_results.csv`, `test/per_defect.csv` and `summary_test.csv`. Figures include the combined image ROC, score distributions and three-row heatmaps with a shared colorbar per figure. A single-feature team run writes these files directly to `results/metal_nut/<timestamp>/`.

## Audit threshold calibration

Default team runs retain the original linear 95th percentile. Each detector raises an alarm only when the image score is strictly above its threshold. The calibration audit reports the nominal target and the actual fraction of normal validation images flagged.

| File | Contents |
| --- | --- |
| `validation_calibration.csv` | Winning model parameters, threshold, quantile or order-statistic method, FP/TN/TP/FN counts, permitted false positives, realized FPR, synthetic recall, and tie counts. |
| `tuning_calibration.csv` | The same audit for each team tuning candidate. |
| `tuning_validation_scores.csv` | Per-candidate image scores, decisions, paired source IDs, score changes from each normal source, and the selected candidate flag. |
| `03_detectors/<model>/validation_scores.csv` | Per-image scores and decisions for each selected model. |
| `validation_calibration_by_kind.csv` | Selected model AUROC and recall against the same normal validation images for each available synthetic kind. |

Pass `--target-fpr 0.05` in a separate team run to use the lowest observed normal threshold that stays within a 5% empirical calibration FPR budget. Assessment and test FPR are measured on their own samples. Compare operating points only after checking the false-positive counts and their denominators.

## Study color defects on validation

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --color-study 42 52 62
```

In VS Code, **v5 - Legacy paired synthetic color study** runs these three seeds with the historical 10% greedy kNN bank. For the default 220 training images and 20% validation fraction, each seed assigns 176 normal images to training, 22 sources to tuning and calibration, and 22 sources to assessment. All synthetic versions of an image follow their source. The split balances the availability of foreground color spots.

The study crosses each selected feature set and detector with CutPaste-only and mixed tuning. Mixed tuning adds low-contrast foreground color spots. Both conditions rank the same fitted candidates by mean image and pixel AUROC. Two conditions that select the same candidate for a given feature set and detector yield the same scores and thresholds. Tuning normals set the threshold using a 5% empirical FPR budget by default. Every arm is assessed on the same held-out normals, CutPaste images and available color spots. The study reads only the category's `train/good` images. Use `--detector` or `--feature-set` to narrow the study.

Find the following files in `results/metal_nut/color_studies/<timestamp>/`.

| File | What to inspect |
| --- | --- |
| `color_study_summary.csv` | Mean and sample standard deviation across eligible seeds. Read the `local_color` rows for recall, image AUROC and pixel average precision alongside normal FPR. The `cutpaste` rows track the original synthetic task. |
| `paired_effects.csv`, `paired_effects_summary.csv` | Within-model, within-seed differences for each color representation against the grayscale baseline, changes between synthetic tuning modes, and their interaction. Values are signed differences on the 0–1 scale. |
| `color_study_runs.csv` | Frozen candidate, threshold, tuning and assessment false positives, held-out recall, image and pixel AUROC, pixel average precision, and denominators for each condition. |
| `color_study_tuning.csv`, `color_study_scores.csv` | Threshold audit and ranking per model and candidate, tuning decisions and held-out decisions. Use `model`, `partition` and `selected` in the score table. |
| `split_manifest.csv`, `split_counts.csv` | Training, tuning and assessment source IDs, available synthetic variants, and skipped foreground spots. |
| `previews/seed_<seed>/` | Original RGB images and synthetic overlays for each defect kind, with contours and a source index in `preview_sources.csv`. |

Run one seed for a quicker study. To reuse a shared CutPaste archive, pass `--validation-archive` with a single matching seed.

After choosing a condition on validation, use a separate official run. The example below compares a grayscale control and the combined Lab and mixed candidate at the same 5% calibration budget. Both use the default seed, refit on normal training data, and select k and calibrate on the entire validation split before scoring the test images.

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --detector memory_knn --feature-set hog_lbp --target-fpr 0.05
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --detector memory_knn --feature-set hog_lbp_lab --team-synthetic mixed --target-fpr 0.05
```

In an official team run, `test/per_defect.csv` reports recall for real `color` defects and the false-alarm rate for `good` images. Open `test/color/<model>/image_scores.csv` for each color image's decision, distance from the frozen threshold, and maximum scores inside and outside its mask. The adjoining heatmap pages show every color case in sample order, including misses. Each page shares one anomaly-score scale.

## Extended experiments

Run the extended protocol to use the v2 pooling and validation methods.

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --protocol extended
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --protocol extended --feature-set hog_lbp_lab
```

To use full-bank k-NN alone in extended mode, also select `--detector memory_knn` and set `enabled = false` under `[memory_compression]` in `configs/default.toml`. Extended test baseline reports use the same table and plot layout. The detailed reports retain extended metrics and compression methods.

### Compare feature sets on validation

Run this study before choosing a feature set for official testing.

```powershell
..\project_hog_lbp\.venv\Scripts\python.exe run_pipeline.py --validation-study 42 52 62 --detector memory_knn
```

The extended study compares all four descriptors on the same normal training and validation split at each seed. It skips the official test and image previews. Omit `--detector memory_knn` to include PCA reconstruction and k-means. Pass `--feature-set` to restrict the study to one descriptor.

Study results go to `results/metal_nut/validation_studies/<timestamp>/`.

| File | Contents |
| --- | --- |
| `validation_runs.csv` | Selected validation results for each detector, feature set, and seed. |
| `validation_stability.csv` | Overall validation performance across splits. |
| `validation_by_kind_runs.csv` | Validation performance split by synthetic defect type for each run. |
| `validation_by_kind_stability.csv` | Validation performance by synthetic defect type across splits. |

Individual runs also save `validation_comparison.csv` and `validation_by_synthetic_kind.csv`. Each synthetic kind is compared with the same normal validation images. Use the per-kind summaries to assess changes in color-spot and CutPaste detection separately.

### Extended pipeline stages

1. **Load and split the data.** `run_pipeline.py` calls `hog_lbp/pipeline.py`. With seed 42, the experiment splits 220 normal images into 176 training and 44 validation images. The official test set contains 22 normal and 93 defective images.
2. **Preprocess the images, extract features, and fit shared PCA.** `preprocessing.py` resizes each image to 256 × 256 and center-crops it to 224 × 224. `features.py` combines grayscale HOG and LBP on a 28 × 28 grid, producing 171 features per location. `hog_lbp_lab` adds the local means and standard deviations of the Lab a and b channels, producing 175 features. The default PCA projection keeps 100 dimensions. Grayscale statistics, feature standardization, and PCA are fitted using normal training images only.
3. **Generate synthetic validation defects.** The default `mixed` mode creates one CutPaste image per normal validation image and also attempts a `local_color` spot where it finds usable foreground on the part. Normal and synthetic images use the same feature transform.
4. **Fit the detectors and select pooling on validation.** The default model parameters are 50 PCA reconstruction components, 32 k-means centers, and one nearest neighbor. The default pooling candidates are the maximum patch score and the means of the highest 4 and 16 scores. The code calibrates each threshold from normal validation scores and selects the candidate with the highest synthetic recall within the normal validation false-positive rate budget. Ties favor higher AUROC, then lower false-positive rate. The default budget is 5%. An image is flagged when its score exceeds the threshold. Set `search = "grid"` in `configs/default.toml` to include the detector hyperparameters and threshold quantile in the search.
5. **Fit and calibrate memory-bank variants.** `compression.py` compares the banks listed below. Compressed models reuse the full bank's PCA dimension, neighbor count, pooling `k`, and false-positive budget. Each recalibrates its threshold on its own normal validation scores.
6. **Freeze the selected models and score the official test.** Each detector uses its selected image pooling. For pixel metrics, the patch score map is upsampled with bilinear interpolation and smoothed with a Gaussian filter before comparison with the aligned defect mask.

### Memory-bank comparisons

| Output directory | Selection method |
| --- | --- |
| `memory_knn_full` | Keep every normal training vector. |
| `memory_knn_random_<count>` | Sample normal training vectors uniformly without replacement. |
| `memory_knn_coreset_<count>` | Use PatchCore-inspired greedy farthest-first selection. The default 32-dimensional random projection guides selection. The selected vectors are stored in the original PCA space. |
| `memory_knn_candidate_random_<count>` | Sample the same MiniBatchKMeans center pool used by GA and NSGA-II, at the vector counts retained by the winning searches. |
| `memory_knn_candidate_pool_<count>` | Keep all candidate centers. |
| `memory_knn_ga` | Select centers to maximize validation image AUROC minus a weighted penalty for the retained fraction of the center pool. |
| `memory_knn_nsga2` | Search the same pool to maximize validation image AUROC and minimize retained vector count. Select the finalist with the highest full-map validation AUROC, breaking ties in favor of fewer vectors. |

Raw-patch random and coreset baselines run at the evolutionary winners' sizes and at the configured capacity benchmarks of 512, 1,024, and 2,000 vectors. The same-center random control isolates the choice of selector at a shared bank size. By default, GA and NSGA-II search using 64 validation patch locations per image. Up to four finalists per algorithm are then rescored on all 784 locations before a winner is frozen. `evolutionary_reranking.csv` records both sampled and full-map scores.

### Extended results

Each extended official run writes to `results/metal_nut/<timestamp>/` inside v5. Check `complete` in `run_status.json` first.

| Path | Contents |
| --- | --- |
| `01_preprocessing/` | Training, validation, and synthetic image previews, grayscale statistics, and PCA diagnostics. |
| `02_memory_compression/` | The candidate pool, selected indices, GA and NSGA-II histories, Pareto table, full-map reranking, capacity benchmarks, and search timings. |
| `03_detectors/<model>/` | Frozen configuration, serialized model, validation and test predictions, ROC curves, heatmaps, image recall by defect type, and metrics. |
| `03_detectors/<model>/validation_candidates.csv`, `validation_candidate_scores.csv` | Threshold calibration for every extended candidate and its per-image decisions. Join the two files by `candidate_id` within one detector. |
| `03_detectors/<model>/test_patch_scoremaps.npz` | Ordered Unicode `sample_ids` and float32 `patch_scores` on the original patch grid. Read with `numpy.load(..., allow_pickle=False)`. |
| `03_detectors/<model>/pixel_metrics_by_defect.csv` | Pooled pixel AUROC and average precision per defect type, with positive and negative pixel counts and the positive fraction. Each row includes all pixels in images of that type. |
| `comparison.csv`, `memory_comparison.csv` | Official test metrics by model, including image and pixel AUROC and average precision, image recall and false-positive rate, confusion counts, inference time, and model size. |
| `validation_comparison.csv`, `validation_by_synthetic_kind.csv` | Model selection metrics on validation overall and by synthetic defect type. |
| `experiment.json`, `manifest.csv`, `test_masks.csv` | Experiment settings and software versions, image splits, and mask area retained after cropping. |

Overall pixel metrics pool all cropped test pixels. Per-defect pixel metrics use defect-mask pixels as positives and the remaining pixels in the same defect images as negatives. Image and pixel AUROC and average precision use continuous scores. Image recall and false-positive rate use the frozen threshold.

Inference timing covers loading the image and producing its pixel score map. Bank construction and evolutionary search times are recorded in `02_memory_compression/setup_and_timings.json`. Detector model array and file sizes are reported in MiB.
