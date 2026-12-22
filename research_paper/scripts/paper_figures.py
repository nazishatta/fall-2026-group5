"""Redraw three paper figures at print size from saved results (no new experiments, no new runs).

The paper page is only 390 pt wide, so the project's wide multi-panel figures printed with 3-4 pt text.
This script draws the same content at its final size (fonts 7-9 pt in print):

* ``svhn_overlay_large.pdf``: SVHN images per SOM cell, share missed by the QE cutoff, and the dominant
  class per cell, for both datasets (from ``tables/svhn_neuron_summary.csv`` of the SVHN overlay runs and the
  cell positions in ``tables/val_error_geography.csv``).
* ``confusion_<dataset>_large.pdf``: CF1 (standard training), CF2 (SOM-guided augmentation) and CF2 minus CF1,
  test images, mean over the 5 seeds (``confusion_mean`` in the Phase 4 ``test_results.json``), one figure
  per dataset so that the counts fit in the cells.
* ``hotspot_examples_<dataset>_large.pdf``: the 11 representative hotspot errors from the project's own
  ``hotspot_representatives.pdf``, placed on a 4-column page with larger labels (the images are not changed).

Usage (from the repository root):
    python research_paper/scripts/paper_figures.py --out research_paper/Latex/Fig
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

logger = logging.getLogger("paper_figures")

TEXT_WIDTH_IN = 390 / 72  # elsarticle preprint 12pt text width
HEX_RADIUS = 0.56  # as in configs/svhn_som_overlay.yaml
FASHION_FULL = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
FASHION_SHORT = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                 "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


@dataclass(frozen=True)
class Study:
    """Saved results of one dataset."""

    key: str
    title: str
    root: str            # results folder under outputs/: <study>/<model>
    som_run: str
    overlay_run: str
    retraining_run: str
    classes: list[str]
    class_word: str


STUDIES = [
    Study("mnist", "MNIST", "v1_mnist/lenet5", "som_15x15_nb11_ep250_s42_v2", "mnist_svhn_som_overlay_s42_v1",
          "augmentation_comparison_som_15x15_nb11_ep250_s42_v2_r2", [str(i) for i in range(10)], "digit"),
    Study("fashion_mnist", "Fashion-MNIST", "v1_fashion_mnist/lenet5", "som_15x15_nb11_ep250_s42",
          "fashion_mnist_svhn_som_overlay_s42_v1", "augmentation_comparison_som_15x15_nb11_ep250_s42_r3",
          FASHION_SHORT, "class"),
]


def style() -> None:
    """Print-size fonts; TrueType fonts embedded in the PDF."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of rows, one dict per row."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def hexagons(centers: np.ndarray, radius: float) -> np.ndarray:
    """Point-up hexagons around the SOM cell positions (same geometry as the project's figures)."""
    angles = np.arange(6) * (np.pi / 3) + np.pi / 6
    offsets = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    return centers[:, None, :] + offsets[None, :, :]


def svhn_overlay(repo: Path, out: Path) -> Path:
    """Three maps (columns) for each dataset (rows)."""
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.9))
    for drow, study in enumerate(STUDIES):
        base = repo / "outputs" / study.root
        geo = read_csv(base / "p2_som_training_visualization/error_pattern_analysis" / study.som_run
                       / "tables/val_error_geography.csv")
        summary = read_csv(base / "p3_novelty_detection/u_matrix_analysis" / study.overlay_run
                           / "tables/svhn_neuron_summary.csv")
        pos = {int(r["neuron_id"]): (float(r["pos_0"]), float(r["pos_1"])) for r in geo}
        ids = [int(r["neuron"]) for r in summary]
        if sorted(ids) != sorted(pos):
            raise ValueError(f"{study.key}: cell ids differ between the two tables")
        centers = np.array([pos[i] for i in ids])
        hits = np.array([float(r["svhn_images"]) for r in summary])
        miss = np.array([float(r["miss_rate"]) if r["miss_rate"] else np.nan for r in summary])
        dom_key = next(k for k in summary[0] if k.startswith("dominant_"))
        dom = np.array([float(r[dom_key]) for r in summary])
        panels = [
            ("SVHN images", np.where(hits > 0, hits, np.nan), "viridis", "", None),
            ("Share missed", miss, "magma", "", (0.0, 1.0)),
            ("Main class", dom, plt.get_cmap("tab10", 10), "", (-0.5, 9.5)),
        ]
        for row, (title, values, cmap, label, limits) in enumerate(panels):
            ax = axes[drow, row]
            layer = PolyCollection(hexagons(centers, HEX_RADIUS), array=np.ma.masked_invalid(values),
                                   cmap=plt.get_cmap(cmap).with_extremes(bad="lightgray"),
                                   edgecolors="white", linewidths=0.2)
            if limits is not None:
                layer.set_clim(*limits)
            ax.add_collection(layer)
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.set_title(f"({'abc'[row]}) {title}")
            if row == 0:
                ax.text(-0.08, 0.5, study.title, rotation=90, ha="right", va="center", transform=ax.transAxes,
                        fontsize=9, fontweight="bold")
            bar = fig.colorbar(layer, ax=ax, shrink=0.8, pad=0.02)
            bar.set_label(label)
            bar.ax.tick_params(labelsize=7)
            if row == 2:
                bar.set_ticks(range(10))
                bar.set_ticklabels(study.classes)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    return save(fig, out / "svhn_overlay_large.pdf")


def confusion(repo: Path, out: Path, study: Study) -> Path:
    """CF1 and CF2 side by side (one color scale), CF2 minus CF1 below, for one dataset (full width)."""
    results = json.loads((repo / "outputs" / study.root / "p4_guided_retraining/targeted_augmentation"
                          / study.retraining_run / "test_results.json").read_text(encoding="utf-8"))
    cf1 = np.array(results["confusion_mean"]["standard"])
    cf2 = np.array(results["confusion_mean"]["augmented_som"])
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 5.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.0], hspace=0.02)
    ax1, ax2 = top.subplots(1, 2)
    left, ax3, right = bottom.subplots(1, 3, width_ratios=[0.5, 1, 0.5])
    left.set_axis_off()
    right.set_axis_off()
    count_limit = float(max(cf1.max(), cf2.max()))
    diff = cf2 - cf1
    diff_limit = float(np.abs(diff).max()) or 1.0
    panels = [(ax1, "(a) CF1: standard training", cf1, "Blues", False, count_limit, True),
              (ax2, "(b) CF2: SOM-guided augmentation", cf2, "Blues", False, count_limit, False),
              (ax3, "(c) CF2 minus CF1", diff, "RdBu_r", True, diff_limit, True)]
    images = []
    for ax, title, matrix, cmap, is_diff, limit, row_labels in panels:
        images.append(ax.imshow(matrix, cmap=cmap, vmin=-limit if is_diff else 0.0, vmax=limit))
        for (i, j), value in np.ndenumerate(matrix):
            if (abs(value) >= 0.5 if is_diff else value >= 0.5 and i != j):
                dark = abs(value) > 0.6 * limit
                ax.text(j, i, f"{value:+.0f}" if is_diff else f"{value:.0f}", ha="center", va="center",
                        fontsize=6.5, color="white" if dark else "black")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(study.classes, rotation=90 if study.key != "mnist" else 0)
        ax.set_yticklabels(study.classes if row_labels else [])
        ax.set_xlabel(f"Predicted {study.class_word}")
        if row_labels:
            ax.set_ylabel(f"True {study.class_word}")
        ax.set_title(title)
    for image, subfig, axes_for_bar in ((images[0], top, [ax1, ax2]), (images[2], bottom, [ax3])):
        bar = subfig.colorbar(image, ax=axes_for_bar, shrink=0.72, pad=0.02, aspect=25)
        bar.ax.tick_params(labelsize=7)
    return save(fig, out / f"confusion_{study.key}_large.pdf")


def hotspot_examples(repo: Path, out: Path, study: Study) -> Path:
    """Re-lay the project's representative hotspot errors on a 4-column page with larger labels."""
    src_path = (repo / "outputs" / study.root / "p2_som_training_visualization/error_pattern_analysis"
                / study.som_run / "representative_samples/pdf/hotspot_representatives.pdf")
    src = pymupdf.open(src_path)
    page = src[0]
    tiles = sorted((pymupdf.Rect(i["bbox"]) for i in page.get_image_info()), key=lambda r: (round(r.y0), r.x0))
    lines = [ln for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])]
    labels = []
    for tile in tiles:
        above = [ln for ln in lines if tile.x0 - 30 < ln["bbox"][0] < tile.x1
                 and tile.y0 - 50 < ln["bbox"][3] <= tile.y0 + 1]
        text = [" ".join(s["text"] for s in ln["spans"]).strip() for ln in sorted(above, key=lambda x: x["bbox"][1])]
        labels.append(short_label(text, study))
    cols, size, label_h, gap = 4, 88.0, 25.0, 12.0
    rows = -(-len(tiles) // cols)
    width = cols * size + (cols - 1) * gap
    doc = pymupdf.open()
    new = doc.new_page(width=width, height=rows * (size + label_h + gap))
    font = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    new.insert_font(fontname="dv", fontfile=font)
    for k, (tile, text) in enumerate(zip(tiles, labels, strict=True)):
        x = (k % cols) * (size + gap)
        y = (k // cols) * (size + label_h + gap)
        for n, line in enumerate(text):
            new.insert_text((x, y + 9 + n * 10.5), line, fontname="dv", fontsize=8.5)
        new.show_pdf_page(pymupdf.Rect(x, y + label_h, x + size, y + label_h + size), src, 0, clip=tile)
    target = out / f"hotspot_examples_{study.key}_large.pdf"
    target.write_bytes(doc.tobytes(garbage=4, deflate=True))  # write in place (no delete needed)
    logger.info("wrote %s (%d tiles)", target, len(tiles))
    return target


def short_label(text: list[str], study: Study) -> list[str]:
    """Two short lines per tile: cell and confidence, then true -> predicted class (short names)."""
    cell = next(t for t in text if t.startswith("Neuron")).split()[-1]
    conf = next(t for t in text if t.startswith("Conf")).split()[1]
    pair = next(t for t in text if t.startswith("True"))
    true, pred = (part.strip() for part in pair.replace("True ", "").split("\u2192 Pred"))
    full = FASHION_FULL if study.key == "fashion_mnist" else study.classes
    true, pred = (study.classes[full.index(n)] if n in full else n for n in (true, pred))
    return [f"Cell {cell}, conf. {conf}", f"{true} \u2192 {pred}"]


def save(fig: plt.Figure, target: Path) -> Path:
    """Save a figure to ``target``, close it and return the path."""
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote %s", target)
    return target


def main() -> None:
    """Redraw the paper's wide figures at print size from the saved results (command-line entry point)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    svhn_overlay(args.repo, args.out)
    for study in STUDIES:
        confusion(args.repo, args.out, study)
        hotspot_examples(args.repo, args.out, study)


if __name__ == "__main__":
    main()
