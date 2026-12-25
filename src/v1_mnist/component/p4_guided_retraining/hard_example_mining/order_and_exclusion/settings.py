"""Settings of the order-and-exclusion experiment.

Its own config gives the arms and the comparisons. The pools, the training recipe, the seeds and the schedule
come from the retraining config, so they cannot drift from the first curriculum comparison.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.settings import (
    resolve_path,
)
from src.v1_mnist.component.utils.config_files import read_yaml
from src.v1_mnist.component.utils.retraining_settings import (
    ArmSpec,
    ExperimentSettings,
    load_experiment_settings,
)
from src.v1_mnist.component.utils.run_ids import check_run_id
from src.v1_mnist.component.utils.som_io import sha256_file

DEFAULT_CONFIG = "src/v1_mnist/component/configs/curriculum_order_exclusion.yaml"
ARM_KINDS = ("standard", "order_only", "exclusion_only")
POOLS = ("som", "random")
# exploratory: the dataset's curriculum results were known before the rules were written.
# pre_specified: the rules were committed before any curriculum result of the dataset was seen.
STATUSES = ("exploratory", "pre_specified")


@dataclass(frozen=True)
class Comparison:
    """First arm minus second arm, and the confidence level of its interval."""

    arm: str
    minus: str
    role: str
    confidence: float


@dataclass(frozen=True)
class OrderExclusionSettings:
    """The experiment (arms, seeds, recipe, folders) plus its rules."""

    experiment: ExperimentSettings
    status: str
    comparisons: tuple[Comparison, ...]
    figures_root: Path

    @property
    def results_path(self) -> Path:
        """Path of the run's results file."""
        return self.experiment.output_dir / "results.json"

    @property
    def figures_dir(self) -> Path:
        """Folder of the run's figures (``save_pdf`` adds ``pdf/``)."""
        return self.figures_root / self.experiment.run_id

    def fingerprints(self) -> dict[str, str]:
        """SHA-256 of the protocol and of the config, saved with every run."""
        return {"protocol_sha256": sha256_file(self.experiment.protocol_path),
                "config_sha256": sha256_file(self.experiment.config_path)}


def read_arms(entries: list[dict[str, Any]], schedules: set[str]) -> tuple[ArmSpec, ...]:
    """Read the arms, checking their kind, pool and schedule."""
    arms = tuple(ArmSpec(**{key: str(value) for key, value in entry.items()}) for entry in entries)
    for arm in arms:
        if arm.kind not in ARM_KINDS:
            raise ValueError(f"Arm {arm.name}: kind must be one of {ARM_KINDS}.")
        if arm.kind != "standard" and (arm.pool not in POOLS or arm.schedule not in schedules):
            raise ValueError(f"Arm {arm.name}: pool must be one of {POOLS} and schedule one of {sorted(schedules)}.")
    if len({arm.name for arm in arms}) != len(arms):
        raise ValueError("Two arms have the same name.")
    return arms


def read_comparisons(block: dict[str, Any], arm_names: set[str]) -> tuple[Comparison, ...]:
    """Read the comparisons. The main ones share ``alpha`` equally (Bonferroni)."""
    alpha = float(block["alpha"])
    if not 0 < alpha < 1:
        raise ValueError(f"comparisons.alpha is {alpha}; it must be between 0 and 1.")
    main, secondary = block["main"], block["secondary"]
    comparisons = (
        *(Comparison(arm, minus, "main", 1 - alpha / len(main)) for arm, minus in main),
        *(Comparison(arm, minus, "secondary", 1 - alpha) for arm, minus in secondary),
    )
    unknown = {name for c in comparisons for name in (c.arm, c.minus)} - arm_names
    if unknown:
        raise ValueError(f"The comparisons name unknown arm(s) {sorted(unknown)}.")
    return comparisons


def load_order_exclusion_settings(config_path: str | Path | None, repo_root: Path) -> OrderExclusionSettings:
    """Read the experiment's config and the retraining config it points to."""
    cfg_path = resolve_path(repo_root, config_path or DEFAULT_CONFIG)
    raw = read_yaml(cfg_path)
    status = str(raw["run"]["status"])
    if status not in STATUSES:
        raise ValueError(f"{cfg_path}: run.status is {status!r}; use one of {', '.join(STATUSES)}.")

    base = load_experiment_settings("curriculum", raw["inputs"]["retraining_config"], repo_root)
    arms = read_arms(raw["arms"], set(base.options["schedules"]))
    revision = raw["run"].get("revision") or ""
    run_id = check_run_id(f"{raw['run']['name']}_{base.analysis.selected_model}" + (f"_{revision}" if revision else ""))
    output_root = resolve_path(repo_root, raw["paths"]["output_root"])
    experiment = dataclasses.replace(
        base,
        section="curriculum_order_exclusion",
        config_path=cfg_path,
        run_id=run_id,
        output_dir=output_root / run_id,
        arms=arms,
        protocol_path=resolve_path(repo_root, raw["protocol"]["document"]),
    )
    return OrderExclusionSettings(
        experiment=experiment,
        status=status,
        comparisons=read_comparisons(raw["comparisons"], {arm.name for arm in arms}),
        figures_root=output_root / "figures",
    )
