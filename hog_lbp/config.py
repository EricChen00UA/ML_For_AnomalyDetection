"""Load relative paths and experiment parameters from TOML and validate them at startup."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .color_features import FEATURE_SETS
from .detectors.team_registry import TEAM_DETECTORS, team_model_spec
from .features import GRID, feature_dimension


MODEL_KEYS = {
    "pca": "reconstruction_components",
    "kmeans": "clusters",
    "memory_knn": "neighbors",
}


@dataclass(frozen=True)
class TeamSettings:
    """Reproduce the teammate's preprocessing, validation grids, and baseline budgets."""

    resize: int = 256
    crop: int = 224
    max_fit_patches: int = 50_000
    knn_memory_ratio: float = 0.10
    threshold_quantile: float = 0.95
    target_fpr: float | None = None
    synthetic_mode: str = "cutpaste"
    n_examples: int = 8
    pca_grid: tuple[int | float, ...] = (0.80, 0.90, 0.95, 0.99)
    kmeans_grid: tuple[int, ...] = (10, 25, 50, 100, 200)
    knn_grid: tuple[int, ...] = (1, 3, 5)
    svm_fit_patches: int = 10_000
    svm_nu: float = 0.1
    svm_kernel_scale_grid: tuple[float, ...] = (1, 3, 10, 30, 100, 300)
    gmm_fit_patches: int = 20_000
    gmm_components_grid: tuple[int, ...] = (1, 2, 4, 8)
    gmm_reg_fraction: float = 0.01
    area_ratio: tuple[float, float] = (0.02, 0.10)
    aspect_ratio: tuple[float, float] = (0.3, 3.3)
    scar_prob: float = 0.5
    color_jitter: float = 0.2
    center_box: float = 0.7
    max_tries: int = 10
    compare_features_by_default: bool = False
    knn_baseline: str = "full"
    formal_comparisons_by_default: bool = False

    @property
    def cutpaste_options(self) -> dict:
        keys = ("area_ratio", "aspect_ratio", "scar_prob", "color_jitter", "center_box", "max_tries")
        return {key: getattr(self, key) for key in keys}

    def validate(self) -> None:
        if type(self.compare_features_by_default) is not bool or type(self.formal_comparisons_by_default) is not bool:
            raise ValueError("The team comparison switches must be booleans.")
        if self.knn_baseline not in ("full", "greedy"):
            raise ValueError("[team] knn_baseline must be full or greedy.")
        if type(self.resize) is not int or type(self.crop) is not int or self.crop != 224 or self.resize < self.crop:
            raise ValueError("The team HOG + LBP protocol needs a 224-pixel crop and an integer resize at least as large.")
        for name in ("max_fit_patches", "n_examples", "max_tries", "svm_fit_patches", "gmm_fit_patches"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"[team] {name} must be a positive integer.")
        for name in ("kmeans_grid", "knn_grid", "gmm_components_grid"):
            values = getattr(self, name)
            if not values or any(type(value) is not int or value < 1 for value in values):
                raise ValueError(f"[team] {name} must contain positive integers.")
        if not self.svm_kernel_scale_grid or any(
            type(g) not in (float, int) or not 0 < g < float("inf") for g in self.svm_kernel_scale_grid
        ):
            raise ValueError("[team] svm_kernel_scale_grid must contain positive finite scales.")
        if type(self.svm_nu) not in (float, int) or not 0 < self.svm_nu < 1:
            raise ValueError("[team] svm_nu must lie strictly between zero and one.")
        if type(self.gmm_reg_fraction) not in (float, int) or not 0 < self.gmm_reg_fraction < float("inf"):
            raise ValueError("[team] gmm_reg_fraction must be positive and finite.")
        if not self.pca_grid or any(
            not (type(value) is int and value >= 1 or type(value) is float and 0 < value < 1)
            for value in self.pca_grid
        ):
            raise ValueError("[team] pca_grid must contain variance fractions or positive integer component counts.")
        if not 0 < self.knn_memory_ratio <= 1 or not 0 < self.threshold_quantile < 1:
            raise ValueError("Use a positive k-NN memory ratio up to one and a threshold quantile between zero and one.")
        if self.target_fpr is not None and (
            type(self.target_fpr) not in (int, float) or not 0 <= self.target_fpr < 1
        ):
            raise ValueError("[team] target_fpr must be a fraction from zero up to, but excluding, one.")
        if self.synthetic_mode not in ("cutpaste", "mixed"):
            raise ValueError("[team] synthetic_mode must be cutpaste or mixed.")
        if not 0 <= self.scar_prob <= 1 or not 0 <= self.color_jitter <= 1 or not 0 < self.center_box <= 1:
            raise ValueError("Invalid CutPaste probability, color jitter, or center box in [team].")
        if len(self.area_ratio) != 2 or not 0 < self.area_ratio[0] <= self.area_ratio[1] <= 1:
            raise ValueError("[team] area_ratio must contain an ordered pair in (0, 1].")
        if len(self.aspect_ratio) != 2 or not 0 < self.aspect_ratio[0] <= self.aspect_ratio[1] < float("inf"):
            raise ValueError("[team] aspect_ratio must contain an ordered pair of positive finite values.")


@dataclass(frozen=True)
class MemoryCompressionSettings:
    """Configure the candidate pool, retention limits, and validation scoring budget."""

    enabled: bool = False
    candidate_pool_size: int = 2000
    min_vectors: int = 64
    max_vectors: int = 256
    coreset_projection_dim: int = 32
    population_size: int = 12
    generations: int = 8
    fitness_patches_per_image: int = 64
    ga_penalty: float = 0.1
    benchmark_sizes: tuple[int, ...] = ()
    rerank_top_candidates: int = 4

    def validate(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("[memory_compression] enabled must be a boolean.")
        lower_bounds = {
            "candidate_pool_size": 1, "min_vectors": 1, "max_vectors": 1,
            "coreset_projection_dim": 0, "population_size": 4, "generations": 1,
            "fitness_patches_per_image": 0, "rerank_top_candidates": 1,
        }
        for name, minimum in lower_bounds.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"[memory_compression] {name} must be an integer of at least {minimum}.")
        if not self.min_vectors <= self.max_vectors <= self.candidate_pool_size:
            raise ValueError("Memory compression requires min_vectors <= max_vectors <= candidate_pool_size.")
        if not 0 <= self.ga_penalty < float("inf"):
            raise ValueError("[memory_compression] ga_penalty must be finite and nonnegative.")
        if any(type(value) is not int or value < 1 for value in self.benchmark_sizes):
            raise ValueError("[memory_compression] benchmark_sizes must contain positive integers.")


@dataclass(frozen=True)
class Settings:
    dataset_root: Path
    category: str
    seed: int
    val_fraction: float
    output_root: Path
    detector: str
    pca_components: int
    threads: int
    heatmaps_per_type: int
    gaussian_sigma: float
    models: dict[str, int]
    normal_quantile: float
    synthetic: bool
    search: str
    grid: dict[str, list[int | float]]
    preprocessing_previews: int = 3
    synthetic_previews: int = 6
    memory_compression: MemoryCompressionSettings = MemoryCompressionSettings()
    feature_set: str = "hog_lbp"
    synthetic_mode: str = "cutpaste"
    pooling_top_k: tuple[int, ...] = (1,)
    protocol: str = "extended"
    team: TeamSettings = TeamSettings()

    @property
    def methods(self) -> tuple[str, ...]:
        available = TEAM_DETECTORS if self.protocol == "team" else MODEL_KEYS
        return tuple(available) if self.detector == "all" else (self.detector,)

    @property
    def feature_dimensions(self) -> list[int]:
        if self.search == "grid":
            return sorted(set(self.grid["pca_components"]))
        return [self.pca_components]


def load_settings(
    config_path: Path, *, category: str | None = None, detector: str | None = None,
    feature_set: str | None = None, seed: int | None = None, protocol: str | None = None,
    team_synthetic: str | None = None, target_fpr: float | None = None,
) -> Settings:
    """Load the TOML settings with optional command-line overrides."""
    config_path = config_path.resolve()
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    data, pipeline = config["data"], config["pipeline"]
    validation = config["validation"]
    compression = config.get("memory_compression", {}).copy()
    if "benchmark_sizes" in compression:
        compression["benchmark_sizes"] = tuple(compression["benchmark_sizes"])
    team_config = config.get("team", {}).copy()
    for key in ("pca_grid", "kmeans_grid", "knn_grid", "area_ratio", "aspect_ratio",
                "svm_kernel_scale_grid", "gmm_components_grid"):
        if key in team_config:
            team_config[key] = tuple(team_config[key])
    if team_synthetic is not None:
        team_config["synthetic_mode"] = team_synthetic
    if target_fpr is not None:
        team_config["target_fpr"] = target_fpr
    settings = Settings(
        dataset_root=(config_path.parent / data["root"]).resolve(),
        category=data["category"] if category is None else category,
        seed=data["seed"] if seed is None else seed,
        val_fraction=data["val_fraction"],
        output_root=(config_path.parent / pipeline["output_root"]).resolve(),
        detector=pipeline["detector"] if detector is None else detector,
        pca_components=pipeline["pca_components"],
        threads=pipeline["threads"],
        heatmaps_per_type=pipeline["heatmaps_per_type"],
        gaussian_sigma=pipeline["gaussian_sigma"],
        models={key: config["models"][key] for key in MODEL_KEYS.values()},
        normal_quantile=validation["normal_quantile"],
        synthetic=validation["synthetic"],
        search=validation["search"],
        grid=config.get("grid", {}),
        preprocessing_previews=pipeline.get("preprocessing_previews", 3),
        synthetic_previews=pipeline.get("synthetic_previews", 6),
        memory_compression=MemoryCompressionSettings(**compression),
        feature_set=feature_set if feature_set is not None else pipeline.get("feature_set", "hog_lbp"),
        synthetic_mode=validation.get("synthetic_mode", "cutpaste"),
        pooling_top_k=tuple(validation.get("pooling_top_k", [1])),
        protocol=protocol if protocol is not None else pipeline.get("protocol", "extended"),
        team=TeamSettings(**team_config),
    )
    validate_settings(settings)
    return settings


def validate_settings(settings: Settings) -> None:
    """Check the settings for a single experiment or one split of a validation study."""
    if not settings.category or Path(settings.category).name != settings.category or settings.category in (".", ".."):
        raise ValueError("category must be a single directory name within Dataset.")
    if settings.protocol not in ("team", "extended"):
        raise ValueError("protocol must be team or extended.")
    available = TEAM_DETECTORS if settings.protocol == "team" else MODEL_KEYS
    if settings.detector not in ("all", *available):
        raise ValueError(f"Choose all or one {settings.protocol} detector from {', '.join(available)}.")
    if settings.output_root.is_relative_to(settings.dataset_root):
        raise ValueError("output_root must be outside the original Dataset directory.")
    if type(settings.seed) is not int or not 0 <= settings.seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 2**32 - 1.")
    if not 0 < settings.val_fraction < 1:
        raise ValueError("val_fraction must be strictly between 0 and 1.")
    if type(settings.threads) is not int or settings.threads < 1:
        raise ValueError("threads must be a positive integer.")
    for name in ("heatmaps_per_type", "preprocessing_previews", "synthetic_previews"):
        value = getattr(settings, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if not 0 <= settings.gaussian_sigma < float("inf"):
        raise ValueError("gaussian_sigma must be finite and nonnegative.")
    if type(settings.synthetic) is not bool or settings.search not in ("fixed", "grid"):
        raise ValueError("synthetic must be a boolean and search must be fixed or grid.")
    if not 0 < settings.normal_quantile < 1:
        raise ValueError("normal_quantile must be strictly between 0 and 1.")
    if settings.feature_set not in FEATURE_SETS:
        raise ValueError(f"Choose one of the supported feature sets: {', '.join(FEATURE_SETS)}.")
    settings.team.validate()
    if settings.protocol == "team":
        names = [team_model_spec(key, settings.team).report_name for key in settings.methods]
        if len(set(names)) != len(names) or "selection" in names:
            raise ValueError("Team report names must be distinct. The tuning report reserves the name 'selection'.")
        for key in settings.methods:
            if len(TEAM_DETECTORS[key].grid(settings.team)) == 0:
                raise ValueError(f"Team detector {key!r} needs at least one tuning candidate.")
        return
    if settings.synthetic_mode not in ("cutpaste", "mixed"):
        raise ValueError("synthetic_mode must be cutpaste or mixed.")
    if not settings.pooling_top_k or any(
        type(value) is not int or not 1 <= value <= GRID**2 for value in settings.pooling_top_k
    ):
        raise ValueError(f"pooling_top_k must contain integers from 1 through {GRID**2}.")

    for key in MODEL_KEYS.values():
        if type(settings.models[key]) is not int or settings.models[key] < 1:
            raise ValueError(f"[models] {key} must be a positive integer.")
    settings.memory_compression.validate()
    if settings.memory_compression.enabled and "memory_knn" in settings.methods:
        if not settings.synthetic:
            raise ValueError("GA and NSGA-II require synthetic validation data. Set synthetic to true.")
        neighbors = (
            settings.grid["neighbors"] if settings.search == "grid" else [settings.models["neighbors"]]
        )
        if neighbors and max(neighbors) > settings.memory_compression.max_vectors:
            raise ValueError("The compressed bank's max_vectors must be at least the k-NN neighbor count.")
    if settings.search == "grid":
        if not settings.synthetic:
            raise ValueError("Grid search requires synthetic validation data. Set synthetic = true in [validation].")
        dimensions = settings.grid["pca_components"]
        quantiles = settings.grid["normal_quantiles"]
        if not quantiles or any(not 0 < value < 1 for value in quantiles):
            raise ValueError("[grid] normal_quantiles must contain quantiles strictly between 0 and 1.")
        if max(quantiles) < settings.normal_quantile:
            raise ValueError("[grid] must include a quantile at least as high as normal_quantile.")
        for method in settings.methods:
            key = MODEL_KEYS[method]
            values = settings.grid[key]
            if not values or any(type(value) is not int or value < 1 for value in values):
                raise ValueError(f"[grid] {key} must contain positive integers.")
    else:
        dimensions = [settings.pca_components]

    max_feature_dim = feature_dimension(settings.feature_set)
    if not dimensions or any(type(value) is not int or not 1 <= value <= max_feature_dim for value in dimensions):
        raise ValueError(f"Shared PCA dimensions must be integers from 1 through {max_feature_dim}.")
    if "pca" in settings.methods:
        reconstruction = (
            settings.grid["reconstruction_components"] if settings.search == "grid"
            else [settings.models["reconstruction_components"]]
        )
        if min(reconstruction) >= max(dimensions):
            raise ValueError("The PCA reconstruction dimension must be smaller than the shared feature dimension.")
