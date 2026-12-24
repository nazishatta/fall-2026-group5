"""The configs follow the protocol, and the comparisons use the training seed as the unit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.analysis import (
    MAIN_MEASURE,
    MEASURES,
    compare_arms,
    paired_t_interval,
    run_measures,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (
    STATUSES,
    read_arms,
    read_comparisons,
)
from src.v1_mnist.component.utils.config_files import read_yaml

CODE_ROOT = Path(__file__).resolve().parents[6]
CONFIGS = sorted(CODE_ROOT.glob("src/v*/component/configs/curriculum_order_exclusion.yaml"))
SCHEDULES = {"proposal"}
MAIN = [("order_only", "standard"), ("exclusion_only", "standard")]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parts[-4])
def test_every_study_uses_the_arms_and_comparisons_of_the_protocol(path: Path) -> None:
    """Check the five arms, the two main comparisons and their intervals in every study."""
    raw = read_yaml(path)
    study = path.parts[-4]
    assert raw["run"]["status"] in STATUSES
    assert raw["inputs"]["retraining_config"] == f"src/{study}/component/configs/retraining.yaml"
    assert (CODE_ROOT / raw["protocol"]["document"]).is_file()
    arms = read_arms(raw["arms"], SCHEDULES)
    assert [(a.name, a.kind, a.pool) for a in arms] == [
        ("standard", "standard", ""),
        ("order_only", "order_only", "som"), ("exclusion_only", "exclusion_only", "som"),
        ("order_only_random", "order_only", "random"), ("exclusion_only_random", "exclusion_only", "random"),
    ]
    comparisons = read_comparisons(raw["comparisons"], {a.name for a in arms})
    assert [(c.arm, c.minus) for c in comparisons if c.role == "main"] == MAIN
    assert {c.confidence for c in comparisons if c.role == "main"} == {0.975}
    assert {c.confidence for c in comparisons if c.role == "secondary"} == {0.95}


def test_both_studies_differ_only_in_their_paths() -> None:
    """Check that no rule differs between the studies."""
    texts = []
    for path in CONFIGS:
        raw = read_yaml(path)
        texts.append({key: raw[key] for key in ("run", "arms", "comparisons", "protocol")})
    assert len(texts) >= 2 and all(text == texts[0] for text in texts)


def test_wrong_arms_and_comparisons_are_refused() -> None:
    """Check that an unknown kind, schedule, repeated name or unknown arm stops the run."""
    good = {"name": "a", "kind": "order_only", "pool": "som", "schedule": "proposal"}
    for bad in ({**good, "kind": "curriculum"}, {**good, "pool": "msp"}, {**good, "schedule": "other"}):
        with pytest.raises(ValueError):
            read_arms([bad], SCHEDULES)
    with pytest.raises(ValueError, match="same name"):
        read_arms([good, good], SCHEDULES)
    with pytest.raises(ValueError, match="unknown"):
        read_comparisons({"alpha": 0.05, "main": [["a", "b"]], "secondary": []}, {"a"})


def test_interval_matches_the_textbook_t_interval() -> None:
    """Check the interval against hand-made numbers: mean 3, SD 1.5811, t(4, 97.5%) = 2.7764."""
    result = paired_t_interval(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.95)
    assert result["difference"] == pytest.approx(3.0)
    assert result["upper"] - 3.0 == pytest.approx(2.7764 * 1.58114 / 5**0.5, abs=1e-3)
    assert result["effect"] == "higher error"


def test_the_effect_follows_the_interval() -> None:
    """Check the three readings, and that the stricter level of a main comparison can change one."""
    assert paired_t_interval(np.array([-1.0, -1.1, -0.9]), 0.95)["effect"] == "lower error"
    assert paired_t_interval(np.array([-1.0, 1.0, 0.1]), 0.95)["effect"] == "no clear effect"
    borderline = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) - 1.0   # half-widths 1.96 (95%) and 2.47 (97.5%)
    assert paired_t_interval(borderline, 0.95)["effect"] == "higher error"
    assert paired_t_interval(borderline, 0.975)["effect"] == "no clear effect"
    with pytest.raises(ValueError):
        paired_t_interval(np.array([1.0]), 0.95)


def test_main_measure_is_the_last_epoch_not_the_best() -> None:
    """Check that the main measure is read after the last epoch and the best epoch is only a check."""
    history = [{"val_accuracy": a, "val_hotspot_accuracy": 0.5, "val_non_hotspot_accuracy": 0.95} for a in (0.9, 0.8)]
    measures = run_measures({"history": history, "best_val_accuracy": 0.9})
    assert measures[MAIN_MEASURE] == pytest.approx(0.2)
    assert measures["overall_error_best_epoch"] == pytest.approx(0.1)


def test_differences_are_paired_by_seed() -> None:
    """Check that a constant gap between two arms gives a tight interval although the seeds differ widely."""
    seeds = np.array([0.1, 0.3, 0.5])
    values = {"order_only": dict.fromkeys(MEASURES, seeds + 0.01), "standard": dict.fromkeys(MEASURES, seeds)}
    comparisons = read_comparisons({"alpha": 0.05, "main": [MAIN[0]], "secondary": []}, set(values))
    result = compare_arms(values, comparisons)[0]["measures"][MAIN_MEASURE]
    assert result["difference"] == pytest.approx(0.01)
    assert result["upper"] - result["lower"] < 1e-9
