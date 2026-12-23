"""Stage 2: H1 to H4 over class-disjoint splits, results.json and tables.

Aggregate paired class-stratified bootstrap intervals are conditional on fixed
class assignments and fitted models.
"""

from __future__ import annotations

import csv
import json
from typing import Any

import numpy as np

from src.v1_mnist.component.p3_novelty_detection.held_out_class_novelty.provenance import (
    verify_run,
)
from src.v1_mnist.component.p3_novelty_detection.held_out_class_novelty.settings import (
    HeldOutSettings,
)
from src.v1_mnist.component.p3_novelty_detection.held_out_class_novelty.split_metrics import (
    SCORES,
)
from src.v1_mnist.component.p4_guided_retraining.novelty_after_retraining.comparison import (
    INCONCLUSIVE,
    OPPOSITE,
    SHOWN,
    margin_verdict,
)
from src.v1_mnist.component.utils.run_provenance import ensure_not_done, write_json

__all__ = [
    "INCONCLUSIVE",
    "OPPOSITE",
    "SHOWN",
    "run_compare",
    "score_summary",
    "statements",
]


def superiority_verdict(interval: list[float]) -> str:
    """Lower end above 0: shown; upper end below 0: opposite shown; otherwise inconclusive."""
    low, high = interval
    if low > 0:
        return SHOWN
    if high < 0:
        return OPPOSITE
    return INCONCLUSIVE


def _auroc(metrics: list[dict[str, Any]], name: str) -> np.ndarray:
    """Return the AUROC of one score in every class split."""
    return np.array([m["scores"][name]["auroc"] for m in metrics], dtype=float)


def statements(
    metrics: list[dict[str, Any]], summary: dict[str, Any], margin: float
) -> dict[str, Any]:
    """H1 to H4 from the per-split metrics (in split order) and the summaries behind them."""
    split_verdicts = {}
    for m in metrics:
        low, high = m["scores"]["qe"]["auroc_interval"]
        if low > 0.5:
            verdict = SHOWN
        elif high < 0.5:
            verdict = OPPOSITE
        else:
            verdict = INCONCLUSIVE
        split_verdicts[m["split"]] = verdict
    verdicts = list(split_verdicts.values())
    if verdicts and all(v == SHOWN for v in verdicts):
        h1_verdict = SHOWN
    elif verdicts and all(v == OPPOSITE for v in verdicts):
        h1_verdict = OPPOSITE
    else:
        h1_verdict = INCONCLUSIVE
    return {
        "H1_som_detects_held_out_digits": {
            "verdict": h1_verdict,
            "split_verdicts": split_verdicts,
            "splits_not_above_0_5": [
                split for split, verdict in split_verdicts.items() if verdict != SHOWN
            ],
        },
        "H2_som_better_than_max_softmax": {
            "verdict": superiority_verdict(summary["msp"]["interval"]),
            "primary": True,
        },
        "H3_som_not_worse_by_margin": {
            other: margin_verdict(summary[other]["interval"], margin)
            for other in ("msp", "energy", "mahalanobis")
        },
        "H4_map_adds_to_nearest_neighbour": {
            "verdict": superiority_verdict(summary["knn"]["interval"])
        },
        "qe_minus_score_over_splits": summary,
        "margin": margin,
    }


def score_summary(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean, SD and per-split AUROC of every score, plus the controls and descriptive numbers."""
    out: dict[str, Any] = {}
    for name in (*SCORES, "length"):
        values = _auroc(metrics, name)
        out[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "per_split": values.tolist(),
        }
    out["closed_set_accuracy_known"] = [m["closed_set_accuracy_known"] for m in metrics]
    out["qe_length_spearman"] = [m["qe_length_spearman"] for m in metrics]
    out["qe_label_shuffle_mean"] = [
        m["qe_label_shuffle_control"]["shuffled_mean"] for m in metrics
    ]
    out["competitive_rq4_splits"] = int(
        sum(bool(m["competitive_rq4"]) for m in metrics)
    )
    out["cells_holding_share"] = [m["cells_holding_share"] for m in metrics]
    return out


def run_compare(settings: HeldOutSettings) -> dict[str, Any]:
    """Write results.json and the tables; stops unless every split is done and the inputs are unchanged."""
    results_path = settings.output_dir / "results.json"
    ensure_not_done(results_path)
    verify_run(settings)
    missing = [s for s in settings.split_ids if not settings.metrics_path(s).is_file()]
    if missing:
        raise FileNotFoundError(f"Splits not done yet: {missing}")
    metrics = [
        json.loads(settings.metrics_path(s).read_text(encoding="utf-8"))
        for s in settings.split_ids
    ]
    results = {
        "run_id": settings.run_id,
        "unknown_digits": [list(u) for u in settings.unknown_digits],
        "known_classes": [list(k) for k in settings.known_classes],
        "statements": statements(
            metrics, aggregate_summary(metrics, settings), settings.auroc_margin
        ),
        "scores": score_summary(metrics),
        "mnist_test_read": False,
    }
    write_json(results_path, results)
    _write_tables(settings, metrics)
    return results


def _write_tables(settings: HeldOutSettings, metrics: list[dict[str, Any]]) -> None:
    """Write the per-split scores and the QE-minus-score differences of the held-out-class test to CSV files."""
    tables = settings.output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with (tables / "split_scores.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "split",
                "unknown_digits",
                "score",
                "auroc",
                "auroc_low",
                "auroc_high",
                "aupr_ood",
                "fpr_at_95_tpr",
            ]
        )
        for m in metrics:
            for name in (*SCORES, "length"):
                s = m["scores"][name]
                w.writerow(
                    [
                        m["split"],
                        " ".join(map(str, m["unknown_digits"])),
                        name,
                        round(s["auroc"], 6),
                        round(s["auroc_interval"][0], 6),
                        round(s["auroc_interval"][1], 6),
                        round(s["aupr_ood"], 6),
                        round(s["fpr_at_target_tpr"], 6),
                    ]
                )
    with (tables / "qe_minus_scores.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["split", "score", "qe_minus_score_auroc", "ci_low", "ci_high"])
        for m in metrics:
            for name, d in m["qe_minus"].items():
                w.writerow(
                    [
                        m["split"],
                        name,
                        round(d["difference"], 6),
                        round(d["interval"][0], 6),
                        round(d["interval"][1], 6),
                    ]
                )


def split_bootstrap(
    part: dict[str, np.ndarray], count: int, rng: np.random.Generator
) -> np.ndarray:
    """Resample evaluation images within each class, paired across detectors."""
    from sklearn.metrics import roc_auc_score

    classes = np.r_[part["normal_digits"], part["novel_digits"]]
    labels = np.r_[
        np.zeros(len(part["normal_digits"])), np.ones(len(part["novel_digits"]))
    ]
    groups = [np.flatnonzero(classes == c) for c in np.unique(classes)]
    scores = [np.r_[part[f"normal_{n}"], part[f"novel_{n}"]] for n in SCORES]
    draws = np.empty((count, len(SCORES) - 1))
    for i in range(count):
        rows = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        aucs = [roc_auc_score(labels[rows], score[rows]) for score in scores]
        draws[i] = aucs[0] - np.asarray(aucs[1:])
    return draws


def load_split_scores(settings: HeldOutSettings) -> list[dict[str, np.ndarray]]:
    """Load scores and reject overlapping sample IDs."""
    parts = []
    seen: set[int] = set()
    seen_classes: set[int] = set()
    for split in settings.split_ids:
        with np.load(settings.split_dir(split) / "scores.npz") as data:
            part = dict(data)
        known = set(part["normal_digits"].tolist())
        unknown = set(part["novel_digits"].tolist())
        if known != set(settings.known_classes[split - 1]) or unknown != set(
            settings.unknown_digits[split - 1]
        ):
            raise ValueError(
                "Evaluation classes differ from the configured assignment."
            )
        if known & unknown or seen_classes.intersection(known | unknown):
            raise ValueError("Overlapping classes detected.")
        seen_classes.update(known | unknown)
        ids = np.concatenate(
            [
                part["train_ids"],
                part["selection_ids"],
                part["normal_ids"],
                part["novel_ids"],
            ]
        )
        if len(np.unique(ids)) != len(ids) or seen.intersection(ids.tolist()):
            raise ValueError("Overlapping sample IDs detected.")
        seen.update(ids.tolist())
        parts.append(part)
    return parts


def aggregate_summary(
    metrics: list[dict[str, Any]], settings: HeldOutSettings
) -> dict[str, Any]:
    """Estimate mean paired AUROC differences conditional on fitted models."""
    parts = load_split_scores(settings)
    seeds = np.random.SeedSequence(settings.bootstrap_seed).spawn(len(parts))
    draws = np.mean(
        [
            split_bootstrap(
                p, settings.bootstrap_resamples, np.random.default_rng(seed)
            )
            for p, seed in zip(parts, seeds)
        ],
        axis=0,
    )
    alpha = (1 - settings.confidence) / 2
    limits = np.quantile(draws, [alpha, 1 - alpha], axis=0)
    result = {}
    for i, name in enumerate(SCORES[1:]):
        diff = _auroc(metrics, "qe") - _auroc(metrics, name)
        result[name] = {
            "mean_difference": float(diff.mean()),
            "std_difference": float(diff.std(ddof=1)),
            "interval": limits[:, i].tolist(),
            "splits": len(parts),
        }
    return result
