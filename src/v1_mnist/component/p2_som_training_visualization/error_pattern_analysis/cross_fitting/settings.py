"""Settings of the cross-fitted hotspot run.

Its own config gives the split, shuffle and bootstrap settings. The maps, the hotspot rule, the minimum
number of mistakes and alpha come from the SOM config, and the k-means cells and the nearest-neighbour
setting from the error-pattern baseline config, so they cannot drift from those runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.baselines.settings import (
    BaselineSettings,
    load_baseline_settings,
    resolve_path,
)
from src.v1_mnist.component.utils.config_files import read_yaml
from src.v1_mnist.component.utils.run_settings import (
    AnalysisSettings,
    analysis_config,
    robustness_configs,
)

DEFAULT_CONFIG = "src/v1_mnist/component/configs/hotspot_cross_fitting.yaml"
# exploratory: the dataset's hotspot results were known before the rule was written.
# pre_specified: the rule was committed before any hotspot result of the dataset was seen.
STATUSES = ("exploratory", "pre_specified")


@dataclass(frozen=True)
class CrossFittingSettings:
    """Everything the cross-fitted hotspot run needs."""

    config_path: Path
    run_id: str
    status: str
    output_dir: Path
    baselines: BaselineSettings
    headline: AnalysisSettings
    som_configs: tuple[str, ...]   # the headline map first, then the robustness maps
    split_seed: int
    shuffles: int
    shuffle_seed_base: int
    resamples: int
    bootstrap_seed: int
    confidence: float
    alpha: float

    @property
    def results_path(self) -> Path:
        """Path of the run's results file."""
        return self.output_dir / "results.json"


def load_cross_fitting_settings(config_path: str | Path | None, repo_root: Path) -> CrossFittingSettings:
    """Read the run's config and the baseline and SOM configs it points to."""
    cfg_path = resolve_path(repo_root, config_path or DEFAULT_CONFIG)
    raw = read_yaml(cfg_path)
    status = str(raw["run"]["status"])
    if status not in STATUSES:
        raise ValueError(f"{cfg_path}: run.status is {status!r}; use one of {', '.join(STATUSES)}.")
    confidence = float(raw["bootstrap"]["confidence"])
    if not 0 < confidence < 1:
        raise ValueError(f"{cfg_path}: bootstrap.confidence is {confidence}; it must be between 0 and 1.")

    baselines, headline = load_baseline_settings(raw["inputs"]["baselines_config"], repo_root)
    revision = raw["run"].get("revision") or ""
    run_id = (f"{raw['run']['name']}_som_{headline.grid_height}x{headline.grid_width}"
              + (f"_{revision}" if revision else ""))
    return CrossFittingSettings(
        config_path=cfg_path,
        run_id=run_id,
        status=status,
        output_dir=resolve_path(repo_root, raw["paths"]["output_root"]) / run_id,
        baselines=baselines,
        headline=headline,
        som_configs=(baselines.som_config, *robustness_configs(baselines.som_config, repo_root)),
        split_seed=int(raw["split"]["seed"]),
        shuffles=int(raw["chance_baseline"]["shuffles"]),
        shuffle_seed_base=int(raw["chance_baseline"]["seed_base"]),
        resamples=int(raw["bootstrap"]["resamples"]),
        bootstrap_seed=int(raw["bootstrap"]["seed"]),
        confidence=confidence,
        alpha=float(analysis_config(baselines.som_config, repo_root).robustness.alpha),
    )
