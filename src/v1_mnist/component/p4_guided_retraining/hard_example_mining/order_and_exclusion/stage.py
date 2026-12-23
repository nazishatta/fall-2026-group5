"""Train the arms, then compare them and save the run (training and validation images only)."""

from __future__ import annotations

import csv
import json
import logging
import platform
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.analysis import (
    MAIN_MEASURE,
    MEASURES,
    compare_arms,
    run_measures,
    summarise_arms,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (
    OrderExclusionSettings,
)
from src.v1_mnist.component.utils.retraining_stability import plot_validation_curves
from src.v1_mnist.component.utils.retraining_summary import load_run_record
from src.v1_mnist.component.utils.run_provenance import ensure_not_done, write_json

LOGGER = logging.getLogger("v1_mnist.curriculum_order_exclusion")


def check_same_rules(settings: OrderExclusionSettings) -> None:
    """Stop if a finished run was made under another version of the protocol or of the config."""
    current = settings.fingerprints()
    for path in sorted(settings.experiment.metrics_dir.glob("*.json")):
        plan = json.loads(path.read_text(encoding="utf-8"))["plan"]
        changed = [name for name, value in current.items() if plan.get(name) != value]
        if changed:
            raise RuntimeError(f"{path.name} was made under another version ({', '.join(changed)} differs). "
                               "Set a new run.revision for the changed rules.")


def train_arms(settings: OrderExclusionSettings, repo_root: Path, only_arms: list[str] | None = None,
               only_seeds: list[int] | None = None) -> int:
    """Train every arm and seed that is not finished yet; returns the number of runs done now."""
    # Imported here: they need PyTorch, which the comparison of finished runs does not.
    from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.arms import (
        make_order_exclusion_builder,
    )
    from src.v1_mnist.component.utils.retraining_data import load_retraining_data
    from src.v1_mnist.component.utils.retraining_runs import run_arms

    ensure_not_done(settings.results_path)
    check_same_rules(settings)
    data = load_retraining_data(settings.experiment, repo_root)
    return run_arms(settings.experiment, data, make_order_exclusion_builder(settings), only_arms, only_seeds)


def write_tables(folder: Path, results: dict[str, Any]) -> None:
    """Save the arms and the comparisons as CSV files."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "arms.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["arm", *(f"{m}_{s}" for m in MEASURES for s in ("mean", "std"))])
        for arm, by_measure in results["arms"].items():
            writer.writerow([arm, *(round(by_measure[m][s], 6) for m in MEASURES for s in ("mean", "std"))])
    with (folder / "comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["arm", "minus", "role", "measure", "difference", "lower", "upper", "confidence", "effect"])
        for c in results["comparisons"]:
            for measure, r in c["measures"].items():
                writer.writerow([c["arm"], c["minus"], c["role"], measure, round(r["difference"], 6),
                                 round(r["lower"], 6), round(r["upper"], 6), r["confidence"], r["effect"]])


def summarise_run(settings: OrderExclusionSettings) -> dict[str, Any]:
    """Compare the finished arms and save the results once; never overwrites a finished run."""
    ensure_not_done(settings.results_path)
    check_same_rules(settings)
    experiment = settings.experiment
    records = {arm.name: [load_run_record(experiment, arm.name, seed) for seed in experiment.seeds]
               for arm in experiment.arms}
    measured = {arm: [run_measures(record) for record in runs] for arm, runs in records.items()}
    values = {arm: {m: np.array([run[m] for run in runs]) for m in MEASURES} for arm, runs in measured.items()}
    results: dict[str, Any] = {
        "run_id": experiment.run_id, "status": settings.status, "split": "val", "test_used": False,
        "seeds": list(experiment.seeds), "epochs": experiment.train.epochs, "main_measure": MAIN_MEASURE,
        "arms": summarise_arms(values), "comparisons": compare_arms(values, settings.comparisons),
        "plans": {arm: runs[0]["plan"] for arm, runs in records.items()},
        "inputs_sha256": records[experiment.arms[0].name][0]["input_sha256"], **settings.fingerprints(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    plot_validation_curves(experiment, settings.figures_dir / "validation_accuracy_by_epoch")
    write_tables(experiment.tables_dir, results)
    write_json(settings.results_path, results)
    for c in results["comparisons"]:
        r = c["measures"][MAIN_MEASURE]
        LOGGER.info("%s minus %s (%s): %+.2f points (%+.2f to %+.2f), %s", c["arm"], c["minus"], c["role"],
                    100 * r["difference"], 100 * r["lower"], 100 * r["upper"], r["effect"])
    return results
