"""Run a handcrafted-feature experiment from VS Code or a terminal."""

import argparse
from pathlib import Path

from hog_lbp.color_features import FEATURE_SETS
from hog_lbp.config import MODEL_KEYS, load_settings
from hog_lbp.detectors.team_registry import TEAM_DETECTORS


def main() -> None:
    default_config = Path(__file__).resolve().parent / "configs" / "default.toml"
    parser = argparse.ArgumentParser(description="Detect industrial anomalies in MVTec AD with HOG + LBP.")
    parser.add_argument("--config", type=Path, default=default_config, help="Path to the TOML configuration file")
    parser.add_argument("--category", help="Override the dataset category, such as screw or tile")
    parser.add_argument("--protocol", choices=("team", "extended"), help="Choose the team comparison or v2 extensions")
    parser.add_argument("--formal-stage", choices=("both", "models", "banks"),
                        help="Run both formal comparisons, the four-feature model matrix, or the five HSV kNN banks")
    parser.add_argument(
        "--compare-features", action="store_true",
        help="Run the team feature/model matrix. Combine with --validation-only to skip official testing.",
    )
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--data-check", action="store_true", help="Save aligned dataset and CutPaste previews")
    stages.add_argument("--validation-only", action="store_true", help="Stop after setting model parameters and thresholds")
    stages.add_argument(
        "--validation-study", type=int, nargs="+", metavar="SEED",
        help="Compare repeated validation splits in the extended protocol",
    )
    stages.add_argument(
        "--color-study", type=int, nargs="+", metavar="SEED",
        help="Compare feature sets and detectors under CutPaste and mixed tuning on held-out validation sources",
    )
    parser.add_argument(
        "--validation-archive", type=Path, help="Use paired CutPaste images and masks from a shared team .npz file"
    )
    parser.add_argument(
        "--team-synthetic", choices=("cutpaste", "mixed"),
        help="Choose whether to add foreground color spots in a single team run",
    )
    parser.add_argument(
        "--target-fpr", type=float, metavar="FRACTION",
        help="Cap the empirical normal calibration FPR. The color study defaults to 0.05",
    )
    parser.add_argument(
        "--feature-set", choices=FEATURE_SETS,
        help="Run one feature set: grayscale HOG + LBP, or append Lab, HSV or RGB statistics",
    )
    parser.add_argument("--seed", type=int, help="Override the seed for a single experiment")
    parser.add_argument(
        "--detector",
        choices=("all", *dict.fromkeys((*TEAM_DETECTORS, *MODEL_KEYS))),
        help="Override the detector selection in the configuration",
    )
    args = parser.parse_args()
    if args.formal_stage and (args.compare_features or args.feature_set or args.detector or args.protocol == "extended"
                              or args.data_check or args.color_study is not None or args.validation_study is not None):
        parser.error("--formal-stage defines its own features and detectors and uses the team protocol.")
    if args.compare_features and (args.feature_set or args.protocol == "extended" or args.data_check
                                  or args.color_study is not None or args.validation_study is not None):
        parser.error("--compare-features uses all registered feature sets in a team validation or official run.")
    if args.validation_study is not None and args.seed is not None:
        parser.error("Supply the study seeds directly after --validation-study.")
    if args.validation_study is not None and args.protocol == "team":
        parser.error("Use --validation-only for the team protocol or --protocol extended for repeated validation.")
    if args.color_study is not None:
        if args.protocol == "extended" or args.seed is not None or args.team_synthetic is not None:
            parser.error("--color-study uses the team model pipeline and its own seeds and synthetic conditions.")

    try:
        settings = load_settings(
            args.config, category=args.category, detector=args.detector, feature_set=args.feature_set, seed=args.seed,
            protocol=("team" if args.color_study is not None or args.compare_features or args.formal_stage else
                      "extended" if args.validation_study is not None else args.protocol),
            team_synthetic=args.team_synthetic, target_fpr=args.target_fpr,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not load the configuration. {error}\n")
    try:
        archive = args.validation_archive.resolve() if args.validation_archive is not None else None
        if args.color_study is not None:
            from hog_lbp.color_study import run_color_study

            selected = (args.feature_set,) if args.feature_set else FEATURE_SETS
            output = run_color_study(settings, args.color_study, archive, feature_sets=selected)
        elif settings.protocol == "team":
            formal = args.formal_stage
            if not formal and settings.team.formal_comparisons_by_default and settings.detector == "all":
                if not args.data_check and args.feature_set is None:
                    formal = "models" if args.compare_features or not settings.memory_compression.enabled else "both"
            if formal:
                from hog_lbp.formal_pipeline import run_formal_comparison

                output = run_formal_comparison(settings, formal, archive=archive, validation_only=args.validation_only)
            else:
                from hog_lbp.team_pipeline import run_team_pipeline

                compare = args.compare_features or (
                    settings.team.compare_features_by_default and args.feature_set is None and not args.data_check
                )
                output = run_team_pipeline(
                    settings, data_only=args.data_check, validation_only=args.validation_only,
                    archive=archive, feature_sets=FEATURE_SETS if compare else None,
                )
        elif args.data_check or archive is not None or args.team_synthetic is not None or args.target_fpr is not None:
            parser.error("--data-check, --validation-archive, --team-synthetic, and --target-fpr require the team protocol.")
        elif args.validation_study is None:
            from hog_lbp.pipeline import run_pipeline

            output = run_pipeline(settings, evaluate_test=not args.validation_only)
        else:
            from hog_lbp.study import run_validation_study

            feature_sets = (args.feature_set,) if args.feature_set is not None else FEATURE_SETS
            output = run_validation_study(settings, args.validation_study, feature_sets)
    except (KeyError, NotImplementedError, OSError, ValueError) as error:
        parser.exit(1, f"The experiment failed. {error}\n")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
