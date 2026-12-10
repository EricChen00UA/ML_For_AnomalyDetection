# v7 · Handcrafted models for metal nut defect inspection

The default experiment compares five normal-patch detectors on four handcrafted descriptors from MVTec AD. Each test image receives a continuous anomaly map and one alarm decision at a threshold frozen on validation data.

For HOG + LBP + HSV, validation selected 99% retained variance (154 principal components), 200 k-means centers, 5 nearest neighbors, SVM kernel scale 10 and 8 Gaussian components. The SVM and GMM reached mean validation AUROCs of 0.8840 and 0.9178, respectively. [HSV validation trials](results/metal_nut/formal_comparisons/20261209T041819_792342Z/features/hog_lbp_hsv/tuning.csv) · [Selected parameters](results/metal_nut/formal_comparisons/20261209T041819_792342Z/features/hog_lbp_hsv/best_params.json)

## Run the comparison

Open `project_hog_lbp_v7` in VS Code and start **v7 - Five detectors on handcrafted features**. For a fresh installation, use Python 3.12 and place the MVTec AD metal nut directory at `../Dataset/metal_nut/` or set `[data].root` in `configs/default.toml`. Run these commands from this folder in your Python environment.

```powershell
python -m pip install -r requirements.txt
python -B .\run_pipeline.py --formal-stage models
```

Add `--validation-only` to stop after selection and calibration. The default seed-42 CutPaste generator reproduces the archived v6 validation pairs. To replay a saved run, append `--validation-archive <run>/synthetic_validation.npz`. To select only the five HSV models, use `python -B run_pipeline.py --feature-set hog_lbp_hsv --validation-only`. Run the regression tests with `python -B -m unittest discover -s tests`.

## Data and model selection

The seed-42 image split assigns 176 normal images to fitting and 44 normal images to validation. Each validation image has one paired CutPaste image and mask. The official test set has 22 normal and 93 defective images. A 224 × 224 crop yields 28 × 28 patch locations. Scaling uses only normal training patches.

| Descriptor | Dimensions per patch | Local features |
| --- | ---: | --- |
| HOG + LBP | 171 | 81 grayscale HOG and 90 grayscale LBP features |
| HOG + LBP + Lab | 175 | Add means and standard deviations of a* and b* |
| HOG + LBP + HSV | 175 | Add means and standard deviations of two saturation-weighted circular hue coordinates |
| HOG + LBP + RGB | 177 | Add means and standard deviations of red, green and blue |

| Detector | Normal training patches | Validation grid | Patch anomaly score |
| --- | ---: | --- | --- |
| PCA | 50,000 | Retained variance 0.80, 0.90, 0.95, 0.99 | Euclidean reconstruction error |
| k-means | 50,000 | 10, 25, 50, 100, 200 centers | Distance to the nearest center |
| Full k-NN | 137,984 | 1, 3, 5 neighbors | Mean Euclidean distance to the closest normal training patches |
| One-Class SVM | 10,000 | Kernel scale `g` = 1, 3, 10, 30, 100, 300 | Negative RBF decision function |
| GMM | 20,000 | Components `K` = 1, 2, 4, 8 | Negative log likelihood of the full-covariance mixture |

PCA and k-means share the same random sample. The SVM and GMM each use a fixed sample drawn without replacement from the normal training patches. Each candidate within a detector sees the same patches. The SVM fixes ν at 0.1 and uses γ = g/(Dσ²), where D is the feature dimension and σ² is the variance across all entries of the SVM fitting matrix. The GMM fits a full covariance per component and adds 1% of the mean per-feature variance of its fitting sample to each covariance diagonal. Both detectors store their scoring arrays in 32-bit precision. Settings are in `configs/default.toml`.

Each descriptor has 22 candidates, for 88 validation evaluations across four descriptors. The selection objective is the equally weighted mean of image AUROC and pixel AUROC on the normal/CutPaste validation split. Grid order breaks exact ties. The best descriptor for each model uses the same validation objective and is written before official test scoring. Each candidate is calibrated separately at the linear 95th percentile of its **normal validation image** scores. The image score is the maximum of the bilinearly upsampled, Gaussian-smoothed patch map (σ = 4 pixels). An alarm requires a score strictly above the threshold.

## Read the results

On the official test set, the HSV one-class SVM detected 64 of 93 defects and raised 3 false alarms on 22 normal images. The HSV GMM detected 14 defects and raised 2 false alarms. The full comparison covers four descriptors and five detectors. [Test results](results/metal_nut/formal_comparisons/20261209T041819_792342Z/01_feature_model_comparison/summary_test.csv) · [Per-defect results](results/metal_nut/formal_comparisons/20261209T041819_792342Z/01_feature_model_comparison/per_defect.csv) · [Feature comparison](results/metal_nut/formal_comparisons/20261209T041819_792342Z/01_feature_model_comparison/feature_comparison.png)

| File | Contents |
| --- | --- |
| `detections_hog_lbp_hsv.png` and `.csv` | All five detectors use the same preselected HSV descriptor. Cells give detections and actual defect counts. Bars give missed defective images and false alarms on normal images. |
| `detections_validation_best.png` and `.csv` | Same official images and thresholds, with the validation-selected descriptor labeled for each detector. |
| `validation_best_features.csv` | Descriptor winners, validation AUROCs and frozen thresholds, recorded before the test stage. |
| `summary_test.csv` and `per_defect.csv` | All 20 descriptor/model combinations, confusion counts, ranking metrics, model sizes, inference timings and per-defect decisions. |

Each `features/<descriptor>/` folder contains `tuning.csv`, `tuning_calibration.csv`, `best_params.json`, split-specific scores and localization heatmaps. The local run also stores the fitted models and patch score maps. `manifest.csv` and `synthetic_validation.npz` identify the split and the validation inputs. `run_status.json` records completion of the 20-model run.
