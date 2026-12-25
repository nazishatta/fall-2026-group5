"""Tests for the cross-fitting configs and the pass rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.settings import (
    STATUSES,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.verdict import (
    concentrated,
    robustness_verdict,
)
from src.v1_mnist.component.utils.config_files import read_yaml

CODE_ROOT = Path(__file__).resolve().parents[6]
CONFIGS = sorted(CODE_ROOT.glob("src/v*/component/configs/hotspot_cross_fitting.yaml"))
FIXED_IN_ADVANCE = {
    "split": {"seed": 20261221},
    "chance_baseline": {"shuffles": 1000, "seed_base": 9000},
    "bootstrap": {"resamples": 5000, "seed": 2026, "confidence": 0.95},
}


def _result(p: float, lower: float) -> dict[str, object]:
    """A minimal testable result with one p-value and one lower interval end."""
    return {"testable": True, "p_value_vs_chance": p, "interval": {"ratio": {"lower": lower}}}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parts[-4])
def test_every_study_uses_the_settings_fixed_in_the_protocol(path: Path) -> None:
    """Check that the split, shuffle and bootstrap settings are the protocol's in every study."""
    raw = read_yaml(path)
    assert {key: raw[key] for key in FIXED_IN_ADVANCE} == FIXED_IN_ADVANCE
    assert raw["run"]["status"] in STATUSES


def test_both_conditions_are_needed() -> None:
    """Check that the finding needs p below alpha and the whole interval above 1."""
    assert concentrated(_result(0.001, 1.2), 0.05) is True
    assert concentrated(_result(0.001, 1.0), 0.05) is False
    assert concentrated(_result(0.05, 1.2), 0.05) is False
    assert concentrated({"testable": False}, 0.05) is None


def test_robustness_verdicts() -> None:
    """Check the verdict for every combination the protocol names."""
    assert robustness_verdict(True, [True, True]) == "holds"
    assert robustness_verdict(True, [True, False]).startswith("holds in part (1 of 2")
    assert robustness_verdict(True, [False, False]) == "does not hold"
    assert robustness_verdict(False, [True, True]).startswith("does not hold on the headline map")
    assert robustness_verdict(True, [None, True]).startswith("not testable")
    assert robustness_verdict(None, [True, True]).startswith("not testable")
