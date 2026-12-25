"""Cross-fitted hotspot concentration and error-detection AUROC, with bootstrap intervals over images.

The validation images are split once into two halves. The hotspot cells (or the cell error rates) are
taken from one half and measured on the other, then the halves swap roles. Every image is therefore
measured exactly once, by cells chosen without it. The interval resamples the images of one measured half
at a time with the chosen cells fixed, and averages the ends of the two intervals. The halves are not
independent (a cell that is unlucky in both is chosen in both), so one interval from both halves together
would be too narrow. It covers the choice of images, not a new network, map or split.
Rules: docs/p2_som_training_visualization/error_pattern_analysis/HOTSPOT_CROSS_FITTING_PROTOCOL.md.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.baselines.detection import (
    cell_error_scores,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.error_pattern_robustness import (
    p_upper,
    stratified_halves,
)
from src.v1_mnist.component.utils.hotspots import top_hotspots

Halves = tuple[np.ndarray, np.ndarray]


def split_once(errors: np.ndarray, split_seed: int) -> Halves:
    """The one split: two disjoint halves with the same share of mistakes, which together hold every image."""
    return stratified_halves(np.asarray(errors, dtype=bool), 0, split_seed)


def held_out_hotspot_flags(cells: np.ndarray, errors: np.ndarray, num_cells: int, k: int,
                           halves: Halves) -> np.ndarray:
    """For each image: is it in a hotspot cell chosen on the half that does not hold it?"""
    err = np.asarray(errors, dtype=float)
    flags = np.zeros(err.size, dtype=bool)
    for fit, test in (halves, halves[::-1]):
        flags[test] = np.isin(cells[test], top_hotspots(cells[fit], err[fit], num_cells, k))
    return flags


def _ratio(images_in: np.ndarray, errors_in: np.ndarray, errors: np.ndarray, total: int) -> np.ndarray:
    """Hotspots' share of the mistakes divided by their share of the images (NaN when undefined)."""
    images_in, errors_in, errors = (np.asarray(x, dtype=float) for x in (images_in, errors_in, errors))
    denominator = errors * images_in
    return np.divide(errors_in * total, denominator, out=np.full(denominator.shape, np.nan), where=denominator > 0)


def concentration(flags: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    """The hotspots' share of the images, their share of the mistakes, and the ratio of the two."""
    err = np.asarray(errors, dtype=bool)
    return {
        "image_share": float(flags.mean()),
        "error_share": float(flags[err].mean()),
        "ratio": float(_ratio(flags.sum(), flags[err].sum(), err.sum(), err.size)),
    }


def percentile_interval(draws: np.ndarray, confidence: float) -> dict[str, Any]:
    """Percentile interval of the defined draws, with the number of draws that were undefined."""
    kept = draws[np.isfinite(draws)]
    if kept.size == 0:
        raise ValueError("Every bootstrap draw is undefined.")
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(kept, [tail, 100 - tail])
    return {"lower": float(low), "upper": float(high), "undefined_draws": int(draws.size - kept.size)}


def average_intervals(intervals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average the ends of the two directions' intervals (safe whatever the correlation of the halves)."""
    return {"lower": float(np.mean([i["lower"] for i in intervals])),
            "upper": float(np.mean([i["upper"] for i in intervals])),
            "undefined_draws": int(sum(i["undefined_draws"] for i in intervals))}


def bootstrap_concentration(flags: np.ndarray, errors: np.ndarray, halves: Halves, resamples: int,
                            seed: int, confidence: float) -> dict[str, dict[str, Any]]:
    """Intervals of the three numbers of ``concentration``: one per measured half, then their ends averaged.

    Resampling a half's images with replacement is the same as drawing its four counts (in a hotspot or
    not, mistake or not) from a multinomial distribution, which is what this does."""
    err = np.asarray(errors, dtype=bool)
    rng = np.random.default_rng(seed)
    per_half: list[dict[str, dict[str, Any]]] = []
    for half in halves:
        observed = np.bincount(2 * flags[half].astype(int) + err[half].astype(int), minlength=4)
        counts = rng.multinomial(half.size, observed / half.size, size=resamples).astype(float)
        images_in, errors_in, all_errors = counts[:, 2] + counts[:, 3], counts[:, 3], counts[:, 1] + counts[:, 3]
        error_share = np.divide(errors_in, all_errors, out=np.full(resamples, np.nan), where=all_errors > 0)
        per_half.append({
            "image_share": percentile_interval(images_in / half.size, confidence),
            "error_share": percentile_interval(error_share, confidence),
            "ratio": percentile_interval(_ratio(images_in, errors_in, all_errors, half.size), confidence),
        })
    return {name: average_intervals([half[name] for half in per_half]) for name in per_half[0]}


def shuffled_ratios(cells: np.ndarray, errors: np.ndarray, num_cells: int, k: int, split_seed: int,
                    shuffles: int, shuffle_seed_base: int) -> np.ndarray:
    """The ratio after shuffling which images are mistakes; the whole procedure is repeated each time."""
    err = np.asarray(errors, dtype=bool)
    out = np.empty(shuffles)
    for i in range(shuffles):
        shuffled = np.random.default_rng(shuffle_seed_base + i).permutation(err)
        flags = held_out_hotspot_flags(cells, shuffled, num_cells, k, split_once(shuffled, split_seed))
        out[i] = concentration(flags, shuffled)["ratio"]
    return out


def chance_comparison(observed: float, null: np.ndarray) -> dict[str, float]:
    """One-sided permutation p-value; an undefined shuffle counts against the finding."""
    return {
        "chance_median_ratio": float(np.nanmedian(null)),
        "chance_p95_ratio": float(np.nanpercentile(null, 95)),
        "p_value_vs_chance": p_upper(observed, np.where(np.isfinite(null), null, np.inf)),
    }


def auroc(truth: np.ndarray, scores: np.ndarray) -> float:
    """AUROC from ranks (ties share their mean rank); NaN when one of the two classes is missing."""
    positives = int(truth.sum())
    negatives = truth.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    return float((rankdata(scores)[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def held_out_cell_scores(cells: np.ndarray, errors: np.ndarray, num_cells: int, halves: Halves) -> np.ndarray:
    """For each image: the error rate of its cell in the half that does not hold the image."""
    err = np.asarray(errors, dtype=float)
    scores = np.empty(err.size)
    for fit, test in (halves, halves[::-1]):
        scores[test] = cell_error_scores(cells, err, fit, test, num_cells)
    return scores


def _half_aurocs(scores: Mapping[str, Sequence[np.ndarray]], errors: np.ndarray, rows: np.ndarray) -> dict[str, float]:
    """AUROC of each method on the given images of one half (mean over its score versions, e.g. k-means seeds)."""
    return {name: float(np.mean([auroc(errors[rows], version[rows]) for version in versions]))
            for name, versions in scores.items()}


def detection_aurocs(scores: Mapping[str, Sequence[np.ndarray]], errors: np.ndarray, halves: Halves,
                     reference: str, resamples: int, seed: int, confidence: float) -> dict[str, dict[str, Any]]:
    """AUROC of every error detector and its difference from ``reference``, with paired image-bootstrap intervals.

    The AUROC is computed inside each half and averaged, so cell scores from two different fits are never
    ranked against each other. Every method is judged on the same resampled images. As for the ratio, each
    half gets its own interval and the ends are averaged."""
    err = np.asarray(errors, dtype=bool)
    rng = np.random.default_rng(seed)
    point = [_half_aurocs(scores, err, half) for half in halves]
    draws = [[_half_aurocs(scores, err, rng.choice(half, half.size)) for _ in range(resamples)] for half in halves]

    def summary(value: Callable[[Mapping[str, float]], float], label: str) -> dict[str, Any]:
        """The mean of ``value`` over the halves, with its interval."""
        intervals = [percentile_interval(np.array([value(draw) for draw in half]), confidence) for half in draws]
        return {label: float(np.mean([value(p) for p in point])), **average_intervals(intervals)}

    out: dict[str, dict[str, Any]] = {}
    for name in scores:
        out[name] = summary(lambda aurocs, n=name: aurocs[n], "auroc")
        if name != reference:
            out[name][f"minus_{reference}"] = summary(lambda aurocs, n=name: aurocs[n] - aurocs[reference], "difference")
    return out
