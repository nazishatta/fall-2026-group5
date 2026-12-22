"""Tests for the cross-fitted hotspot statistics: each image measured once, and the interval's coverage."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting import (
    statistics as cf,
)
from src.v1_mnist.component.utils.hotspots import top_hotspots

NUM_CELLS = 40
HOTSPOTS = 5
CELL_ERROR_RATE = np.r_[np.full(5, 0.30), np.full(35, 0.02)]   # mistakes live in cells 0 to 4


def _images(seed: int, n: int = 4000, rate: np.ndarray = CELL_ERROR_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Made-up images: a uniform random cell each, and a mistake with that cell's probability."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, NUM_CELLS, n)
    return cells, rng.random(n) < rate[cells]


def test_the_halves_do_not_overlap_and_hold_every_image() -> None:
    """Check that the two halves share no image, cover all images and hold equal shares of the mistakes."""
    _, errors = _images(1)
    a, b = cf.split_once(errors, 7)
    assert np.array_equal(np.sort(np.concatenate([a, b])), np.arange(errors.size))
    assert abs(int(errors[a].sum()) - int(errors[b].sum())) <= 1
    assert np.array_equal(a, cf.split_once(errors, 7)[0])


def test_an_image_is_flagged_by_hotspots_chosen_without_it() -> None:
    """Check that changing one half's mistakes changes only the flags of the other half."""
    cells, errors = _images(2)
    a, b = halves = cf.split_once(errors, 7)
    flags = cf.held_out_hotspot_flags(cells, errors, NUM_CELLS, HOTSPOTS, halves)
    chosen_on_a = top_hotspots(cells[a], errors[a].astype(float), NUM_CELLS, HOTSPOTS)
    assert np.array_equal(flags[b], np.isin(cells[b], chosen_on_a))
    changed = errors.copy()
    changed[a] = cells[a] >= 35                                  # half a now points at other cells
    other = cf.held_out_hotspot_flags(cells, changed, NUM_CELLS, HOTSPOTS, halves)
    assert np.array_equal(other[a], flags[a]) and not np.array_equal(other[b], flags[b])


def test_concentration_is_error_share_over_image_share() -> None:
    """Check the ratio on a small example worked out by hand."""
    flags = np.array([True, True, False, False, False, False, False, False, False, False])
    errors = np.array([True, False, True, False, False, False, False, False, False, False])
    assert cf.concentration(flags, errors) == pytest.approx({"image_share": 0.2, "error_share": 0.5, "ratio": 2.5})


def test_the_bootstrap_is_repeatable_and_surrounds_the_ratio() -> None:
    """Check that the same seed gives the same interval and that it holds the observed values."""
    cells, errors = _images(3)
    halves = cf.split_once(errors, 7)
    flags = cf.held_out_hotspot_flags(cells, errors, NUM_CELLS, HOTSPOTS, halves)
    first, second = (cf.bootstrap_concentration(flags, errors, halves, 500, 5, 0.95) for _ in range(2))
    assert first == second
    for name, value in cf.concentration(flags, errors).items():
        assert first[name]["lower"] <= value <= first[name]["upper"]
        assert first[name]["undefined_draws"] == 0


@pytest.mark.parametrize("mean_error_rate", [0.0088, 0.08])
def test_the_interval_covers_the_true_ratio_at_least_as_often_as_it_says(mean_error_rate: float) -> None:
    """On 300 made-up maps with few or many mistakes, the 95% interval holds the true ratio 93% of the time or more.

    One interval from both halves together fails this with few mistakes, because the halves are not independent."""
    world = np.random.default_rng(5)
    risk, share = world.gamma(0.25, 1, 225), world.dirichlet(np.full(225, 5.0))
    rate = np.minimum(risk / (risk * share).sum() * mean_error_rate, 0.7)
    covered = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        cells = rng.choice(225, 10500, p=share)
        errors = rng.random(10500) < rate[cells]
        halves = cf.split_once(errors, 7)
        flags = cf.held_out_hotspot_flags(cells, errors, 225, 11, halves)
        interval = cf.bootstrap_concentration(flags, errors, halves, 1000, seed, 0.95)["ratio"]
        chosen = [top_hotspots(cells[half], errors[half].astype(float), 225, 11) for half in halves]
        error_share = np.mean([(rate * share)[c].sum() for c in chosen]) / (rate * share).sum()
        covered += interval["lower"] <= error_share / np.mean([share[c].sum() for c in chosen]) <= interval["upper"]
    assert covered / 300 >= 0.93


def test_random_mistakes_look_like_chance_and_real_hotspots_do_not() -> None:
    """Check the comparison with shuffled mistakes on data without and with real hotspots."""
    for rate, is_real in ((np.full(NUM_CELLS, 0.05), False), (CELL_ERROR_RATE, True)):
        cells, errors = _images(11, rate=rate)
        flags = cf.held_out_hotspot_flags(cells, errors, NUM_CELLS, HOTSPOTS, cf.split_once(errors, 7))
        null = cf.shuffled_ratios(cells, errors, NUM_CELLS, HOTSPOTS, 7, 99, 100)
        result = cf.chance_comparison(cf.concentration(flags, errors)["ratio"], null)
        assert result["chance_median_ratio"] == pytest.approx(1.0, abs=0.2)
        assert (result["p_value_vs_chance"] < 0.05) is is_real


def test_an_undefined_shuffle_counts_against_the_finding() -> None:
    """Check that NaN shuffles raise the p-value instead of being dropped."""
    assert cf.chance_comparison(5.0, np.array([1.0, 1.0, np.nan]))["p_value_vs_chance"] == pytest.approx(0.5)


def test_auroc_matches_scikit_learn_with_ties() -> None:
    """Check the rank formula against scikit-learn on scores with many ties."""
    rng = np.random.default_rng(4)
    truth, scores = rng.random(500) < 0.1, rng.integers(0, 6, 500).astype(float)
    assert cf.auroc(truth, scores) == pytest.approx(roc_auc_score(truth, scores))
    assert np.isnan(cf.auroc(np.zeros(5, dtype=bool), np.arange(5.0)))


def test_detectors_are_compared_on_the_same_images() -> None:
    """Check that a copy of the reference has no difference, and that a perfect score wins."""
    cells, errors = _images(6)
    halves = cf.split_once(errors, 7)
    som = cf.held_out_cell_scores(cells, errors, NUM_CELLS, halves)
    out = cf.detection_aurocs({"som_cell": [som], "copy": [som, som], "perfect": [errors.astype(float)]},
                              errors, halves, "som_cell", 50, 5, 0.95)
    assert all(abs(out["copy"]["minus_som_cell"][key]) < 1e-12 for key in ("difference", "lower", "upper"))
    assert out["perfect"]["auroc"] == 1.0 and out["perfect"]["minus_som_cell"]["lower"] > 0
    assert out["som_cell"]["lower"] <= out["som_cell"]["auroc"] <= out["som_cell"]["upper"]
    assert "minus_som_cell" not in out["som_cell"]
