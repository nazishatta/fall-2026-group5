"""Run the cross-fitted hotspot statistics on frozen inputs and save them (validation split only)."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.baselines.inputs import (
    ValidationInputs,
    load_inputs,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.baselines.partitions import (
    knn_impurity,
    scale_features,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting import (
    statistics as cf,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.settings import (
    CrossFittingSettings,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.verdict import (
    concentrated,
    robustness_verdict,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.error_pattern_robustness import (
    robustness_settings,
)
from src.v1_mnist.component.utils.hotspots import n_hotspots
from src.v1_mnist.component.utils.logging import get_logger
from src.v1_mnist.component.utils.run_provenance import ensure_not_done, write_json
from src.v1_mnist.component.utils.run_settings import (
    analysis_config,
    load_analysis_settings,
    robustness_dir,
    verify_selected_model,
)
from src.v1_mnist.component.utils.scores import max_softmax_score
from src.v1_mnist.component.utils.som_io import (
    load_selected_som,
    reconstruct_assignments,
    sha256_file,
)

logger = get_logger("v1_mnist.hotspot_cross_fitting")
REFERENCE_METHOD = "som_cell"
SHARES = ("ratio", "error_share", "image_share")


def analyse_cells(cells: np.ndarray, errors: np.ndarray, num_cells: int, k: int, min_errors: int,
                  settings: CrossFittingSettings) -> dict[str, Any]:
    """The ratio of one set of cells, its interval and its comparison with chance."""
    result: dict[str, Any] = {"n_hotspots": k, "testable": bool(errors.sum() >= min_errors)}
    if not result["testable"]:
        logger.warning("Only %d validation errors (< %d): not testable.", errors.sum(), min_errors)
        return result
    halves = cf.split_once(errors, settings.split_seed)
    flags = cf.held_out_hotspot_flags(cells, errors, num_cells, k, halves)
    result.update(cf.concentration(flags, errors))
    result["interval"] = cf.bootstrap_concentration(flags, errors, halves, settings.resamples,
                                                    settings.bootstrap_seed, settings.confidence)
    null = cf.shuffled_ratios(cells, errors, num_cells, k, settings.split_seed, settings.shuffles,
                              settings.shuffle_seed_base)
    result.update(cf.chance_comparison(result["ratio"], null))
    return result


def repeated_split_reference(som_config: str, run_id: str, repo_root: Path) -> dict[str, Any]:
    """The earlier spread over repeated half-splits of the same map, copied as a stability check only."""
    path = robustness_dir(som_config, repo_root) / f"{run_id}_error_pattern_robustness.json"
    earlier = json.loads(path.read_text(encoding="utf-8")).get("hotspot_concentration_held_out", {})
    return {"file": path.name, "sha256": sha256_file(path),
            **{key: earlier.get(key) for key in ("n_ratios", "median_ratio", "ratio_p2_5", "ratio_p97_5")}}


def analyse_map(som_config: str, data: ValidationInputs, settings: CrossFittingSettings,
                repo_root: Path) -> tuple[str, dict[str, Any]]:
    """Run ID and cross-fitted result of one map (its SHA-256 is checked first)."""
    som_settings = load_analysis_settings(som_config, repo_root)
    model_hash = verify_selected_model(som_settings)
    som = load_selected_som(som_settings.model_path, som_settings.grid_height, som_settings.grid_width,
                            som_settings.feature_dim)
    clusters, distances, _, _ = som.cluster_data(data.val_features)
    cells, _ = reconstruct_assignments(clusters, distances, len(data.val_features))
    if model_hash == data.sha256["som_model"] and not np.array_equal(cells, data.val_cells):
        raise RuntimeError("The headline map's cells differ from the ones saved by the cluster analysis.")
    rule = robustness_settings(analysis_config(som_config, repo_root))
    k = n_hotspots(som_settings.num_neurons, rule.hotspot_fraction, rule.min_hotspots)
    logger.info("%s: %d hotspot cells, %d validation errors", som_settings.selected_model, k, data.val_errors.sum())
    result = analyse_cells(np.asarray(cells, dtype=int), data.val_errors, som_settings.num_neurons, k,
                           rule.min_errors, settings)
    return som_settings.selected_model, {
        "som_grid": [som_settings.grid_height, som_settings.grid_width], "model_sha256": model_hash, **result,
        "concentrated": concentrated(result, settings.alpha),
        "repeated_splits_stability_check": repeated_split_reference(som_config, som_settings.selected_model, repo_root),
    }


def load_kmeans_cells(settings: CrossFittingSettings) -> tuple[dict[int, np.ndarray], dict[str, str]]:
    """The k-means cells saved by the error-pattern baseline run, with their file hashes."""
    paths = {s: settings.baselines.work_dir / f"kmeans_cells_s{s}.npy" for s in settings.baselines.kmeans_seeds}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{settings.baselines.work_dir} has no {', '.join(missing)}: run "
                                "run_error_pattern_baselines.py first, or fetch the files with `dvc pull`.")
    return ({seed: np.load(path) for seed, path in paths.items()},
            {f"kmeans_cells_s{seed}": sha256_file(path) for seed, path in paths.items()})


def detector_results(data: ValidationInputs, kmeans: dict[int, np.ndarray],
                     settings: CrossFittingSettings) -> dict[str, Any]:
    """AUROC of the map's cells, the k-means cells, kNN impurity and max-softmax on the same halves."""
    base = settings.baselines
    halves = cf.split_once(data.val_errors, settings.split_seed)
    train, val = scale_features(data.train_features, data.val_features, base.feature_range)

    def cell_scores(cells: np.ndarray) -> np.ndarray:
        """Held-out error rate of each image's cell."""
        return cf.held_out_cell_scores(cells, data.val_errors, base.num_cells, halves)

    scores = {
        REFERENCE_METHOD: [cell_scores(data.val_cells)],
        "kmeans_cell": [cell_scores(cells) for cells in kmeans.values()],
        "knn_impurity": [knn_impurity(train, data.train_labels, val, base.knn_neighbors, settings.headline.num_classes)],
        "max_softmax": [max_softmax_score(data.val_confidence)],
    }
    return cf.detection_aurocs(scores, data.val_errors, halves, REFERENCE_METHOD, settings.resamples,
                               settings.bootstrap_seed, settings.confidence)


def write_tables(folder: Path, results: dict[str, Any]) -> None:
    """Save the two result tables (hotspot concentration, error detection) as CSV files."""
    folder.mkdir(parents=True, exist_ok=True)
    cells = {**results["maps"], **{f"kmeans_s{s}": r for s, r in results["kmeans_cells"].items()}}
    with (folder / "hotspot_concentration.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["cells", "n_hotspots", *(f"{name}{end}" for name in SHARES for end in ("", "_low", "_high")),
                         "chance_median_ratio", "p_value_vs_chance"])
        for name, r in cells.items():
            if r["testable"]:
                writer.writerow([name, r["n_hotspots"],
                                 *(v for s in SHARES for v in (r[s], r["interval"][s]["lower"], r["interval"][s]["upper"])),
                                 r["chance_median_ratio"], r["p_value_vs_chance"]])
    with (folder / "error_detection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["method", "auroc", "auroc_low", "auroc_high", "minus_som", "minus_som_low", "minus_som_high"])
        for name, r in results["error_detection"].items():
            d = r.get(f"minus_{REFERENCE_METHOD}")
            writer.writerow([name, r["auroc"], r["lower"], r["upper"],
                             *((d["difference"], d["lower"], d["upper"]) if d else ("", "", ""))])


def run_cross_fitting(settings: CrossFittingSettings, repo_root: Path) -> dict[str, Any]:
    """Analyse every map and every error detector once and save the run; never overwrites a finished run."""
    ensure_not_done(settings.results_path)
    data = load_inputs(settings.baselines, settings.headline, repo_root)
    kmeans, kmeans_hashes = load_kmeans_cells(settings)
    maps = dict(analyse_map(config, data, settings, repo_root) for config in settings.som_configs)
    headline, *others = [m["concentrated"] for m in maps.values()]
    rule = settings.baselines.robustness
    k = n_hotspots(settings.baselines.num_cells, rule.hotspot_fraction, rule.min_hotspots)
    kmeans_results = {str(seed): analyse_cells(cells, data.val_errors, settings.baselines.num_cells, k,
                                               rule.min_errors, settings) for seed, cells in kmeans.items()}
    testable = maps[settings.headline.selected_model]["testable"]
    results: dict[str, Any] = {
        "run_id": settings.run_id, "status": settings.status, "split": "val", "test_used": False,
        "validation_samples": int(data.val_errors.size), "validation_errors": int(data.val_errors.sum()),
        "headline_map": settings.headline.selected_model, "maps": maps,
        "verdict": robustness_verdict(headline, others),
        "kmeans_cells": kmeans_results,
        "error_detection": detector_results(data, kmeans, settings) if testable else {},
        "inputs_sha256": {**data.sha256, **kmeans_hashes},
        "config": settings.config_path.name, "config_sha256": sha256_file(settings.config_path),
        "settings": {"split_seed": settings.split_seed, "shuffles": settings.shuffles,
                     "shuffle_seed_base": settings.shuffle_seed_base, "bootstrap_resamples": settings.resamples,
                     "bootstrap_seed": settings.bootstrap_seed, "confidence": settings.confidence,
                     "alpha": settings.alpha, "hotspot_fraction": rule.hotspot_fraction,
                     "min_hotspots": rule.min_hotspots, "min_errors": rule.min_errors,
                     "knn_neighbors": settings.baselines.knn_neighbors},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    write_tables(settings.output_dir / "tables", results)
    write_json(settings.results_path, results)
    logger.info("Hotspot concentration, %s: %s (%s). Results: %s", settings.run_id, results["verdict"],
                settings.status, settings.output_dir)
    return results
