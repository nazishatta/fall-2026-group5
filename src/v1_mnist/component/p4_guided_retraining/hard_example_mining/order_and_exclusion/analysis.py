"""Compare the arms with the training seed as the unit (validation images only)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (
    Comparison,
)

MAIN_MEASURE = "overall_error"
# After the last epoch; the best-epoch error only checks that the choice of epoch does not decide the result.
LAST_EPOCH_MEASURES = {
    MAIN_MEASURE: "val_accuracy",
    "hotspot_error": "val_hotspot_accuracy",
    "non_hotspot_error": "val_non_hotspot_accuracy",
}
BEST_EPOCH_MEASURE = "overall_error_best_epoch"
MEASURES = (*LAST_EPOCH_MEASURES, BEST_EPOCH_MEASURE)


def run_measures(record: dict[str, Any]) -> dict[str, float]:
    """The error measures of one finished run."""
    last = record["history"][-1]
    return {**{name: 1.0 - float(last[key]) for name, key in LAST_EPOCH_MEASURES.items()},
            BEST_EPOCH_MEASURE: 1.0 - float(record["best_val_accuracy"])}


def paired_t_interval(differences: np.ndarray, confidence: float) -> dict[str, Any]:
    """Mean of the per-seed differences with its t-interval, and what it shows."""
    differences = np.asarray(differences, dtype=float)
    if differences.size < 2:
        raise ValueError("An interval over seeds needs at least two seeds.")
    mean, std = float(differences.mean()), float(differences.std(ddof=1))
    half_width = float(stats.t.ppf((1 + confidence) / 2, differences.size - 1)) * std / differences.size**0.5
    low, high = mean - half_width, mean + half_width
    effect = "higher error" if low > 0 else "lower error" if high < 0 else "no clear effect"
    return {"difference": mean, "std": std, "lower": low, "upper": high, "confidence": confidence,
            "effect": effect, "per_seed": differences.tolist()}


def compare_arms(values: dict[str, dict[str, np.ndarray]], comparisons: tuple[Comparison, ...]) -> list[dict[str, Any]]:
    """Every comparison on every measure; ``values[arm][measure]`` holds one number per seed."""
    return [
        {"arm": c.arm, "minus": c.minus, "role": c.role, "measures": {
            m: paired_t_interval(values[c.arm][m] - values[c.minus][m], c.confidence) for m in MEASURES}}
        for c in comparisons
    ]


def summarise_arms(values: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Mean, standard deviation and per-seed values of every measure of every arm."""
    return {
        arm: {m: {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "per_seed": v.tolist()} for m, v in by_measure.items()}
        for arm, by_measure in values.items()
    }
