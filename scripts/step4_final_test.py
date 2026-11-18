"""Step 4: final evaluation on the official TEST set (run once, after step 3).
最終測試：用 step 3 選好的參數在 train 上建立模型，用 validation 的正常圖定門檻，
最後在 test set 上評估一次：image / pixel AUROC、recall、FPR、F1、各瑕疵類型、速度、記憶體。

    python scripts/step4_final_test.py
    python scripts/step4_final_test.py --extractor handcrafted
Outputs (results/<category>/<extractor>/test/): test_results.csv, per_defect.csv, roc_curves.png,
score_hist.png, heatmaps_<model>.png; and results/<category>/summary_test.csv for all extractors.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.cache import load_features  # noqa: E402
from src.config import base_arg_parser, config_from_args, results_dir  # noqa: E402
from src.data import category_dir, load_image  # noqa: E402
from src.evaluation import alarm_threshold, auroc_metrics, pick_examples, score_images  # noqa: E402
from src.metrics import per_defect_metrics, threshold_metrics  # noqa: E402
from src.models import MODEL_NAMES, fit_model, model_params  # noqa: E402
from src.utils import Timer, load_json, save_table  # noqa: E402
from src.visualize import plot_roc, plot_score_hist, show_heatmaps  # noqa: E402

SUMMARY_COLUMNS = ["extractor", "model", "image_auroc", "pixel_auroc", "recall", "fpr", "f1",
                   "ms_per_image_total", "memory_mb"]


def update_summary(cfg: dict) -> None:
    """Collect the test results of every extractor into results/<category>/summary_test.csv (RQ2)."""
    base = results_dir(cfg, per_extractor=False)
    tables = [pd.read_csv(p) for p in sorted(base.glob("*/test/test_results.csv"))]
    if tables:
        summary = pd.concat(tables, ignore_index=True)
        summary.to_csv(base / "summary_test.csv", index=False)
        print(f"\nAll extractors so far ({base / 'summary_test.csv'}):")
        print(summary[SUMMARY_COLUMNS].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    parser = base_arg_parser("Step 4: final evaluation on the test set")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    args = parser.parse_args()
    cfg = config_from_args(args)
    extractor = cfg["features"]["extractor"]
    fs = load_features(cfg)
    best_path = results_dir(cfg) / "best_params.json"
    if best_path.exists():
        best = load_json(best_path)
        print(f"Parameters chosen in step 3: {best_path}")
    else:
        best = {}
        print("WARNING: best_params.json not found (run step 3 first); using the config values.")
    out = results_dir(cfg, "test")

    train = fs.train_patches()
    labels, masks, types = fs.test_labels, fs.test_masks, fs.test_types
    examples = pick_examples(types, cfg["evaluation"]["n_examples"], cfg["seed"])
    d, cat_dir = cfg["data"], category_dir(cfg)
    example_images = np.stack([load_image(cat_dir / p, d["resize"], d["crop"]) for p in fs.test_paths[examples]])
    extract_ms = 1000 * fs.meta.get("seconds_per_image", float("nan"))

    rows, defect_rows, curves, hists = [], [], {}, {}
    for name in args.models:
        params = model_params(name, cfg, best)
        with Timer() as t:
            model = fit_model(name, params, train, cfg)
        # threshold from NORMAL validation images only (the test set is not used to set it)
        threshold = alarm_threshold(score_images(model, fs.val, cfg).image_scores,
                                    cfg["evaluation"]["threshold_quantile"])
        scores = score_images(model, fs.test, cfg)
        result = auroc_metrics(scores, labels, masks)
        decision = threshold_metrics(labels, scores.image_scores, threshold)
        score_ms = 1000 * scores.seconds_per_image
        rows.append({"extractor": extractor, "model": name, "params": json.dumps(model.params()),
                     "image_auroc": result["image_auroc"], "pixel_auroc": result["pixel_auroc"],
                     "threshold": threshold, "recall": decision["recall"], "fpr": decision["fpr"],
                     "precision": decision["precision"], "f1": decision["f1"],
                     "accuracy": decision["accuracy"], "fit_seconds": t.seconds,
                     "ms_per_image_scoring": score_ms, "ms_per_image_total": score_ms + extract_ms,
                     "memory_mb": model.memory_mb()})
        for row in per_defect_metrics(labels, scores.image_scores, types, threshold):
            defect_rows.append({"extractor": extractor, "model": name, **row})
        curves[name] = (labels, scores.image_scores)
        hists[name] = (labels, scores.image_scores, threshold)
        titles = [f"{types[i]}\nscore {scores.image_scores[i]:.2f}"
                  + (" ALARM" if scores.image_scores[i] > threshold else "") for i in examples]
        show_heatmaps(example_images, masks[examples], scores.pixel_maps[examples], titles,
                      out / f"heatmaps_{name}.png", threshold)
        print(f"  {name:6s} image AUROC {result['image_auroc']:.4f}, pixel AUROC {result['pixel_auroc']:.4f}")

    save_table(rows, out / "test_results.csv", f"TEST results ({extractor} features):")
    save_table(defect_rows, out / "per_defect.csv", "Per defect type:")
    plot_roc(curves, out / "roc_curves.png", f"Image-level ROC ({extractor} features)")
    plot_score_hist(hists, out / "score_hist.png")
    update_summary(cfg)
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
