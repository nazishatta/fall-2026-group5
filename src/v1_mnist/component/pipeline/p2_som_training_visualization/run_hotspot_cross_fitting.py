"""Cross-fitted hotspot statistics: are the CNN's mistakes concentrated on the map, with an interval over images?

The validation images are split once; hotspots chosen on one half are measured on the other, in both
directions, so every image is measured exactly once. The same halves score the error detectors (SOM cell,
k-means cell, kNN impurity, max-softmax). Rules: HOTSPOT_CROSS_FITTING_PROTOCOL.md.

Usage (from the code root, the folder that holds src/ and outputs/; needs the finished error pattern
analysis and error-pattern baseline run):
  python src/v1_mnist/component/pipeline/p2_som_training_visualization/run_hotspot_cross_fitting.py [--config CONFIG]

Validation split only. Writes a new run folder and stops if its results already exist.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.settings import (  # noqa: E402
    DEFAULT_CONFIG,
    load_cross_fitting_settings,
)
from src.v1_mnist.component.p2_som_training_visualization.error_pattern_analysis.cross_fitting.stage import (  # noqa: E402
    run_cross_fitting,
)
from src.v1_mnist.component.utils.logging import setup_logger  # noqa: E402
from src.v1_mnist.component.utils.run_provenance import ensure_not_done  # noqa: E402


def main() -> None:
    """Run the cross-fitted hotspot statistics (command-line entry point)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    settings = load_cross_fitting_settings(args.config, REPO_ROOT)
    ensure_not_done(settings.results_path)
    setup_logger("v1_mnist.hotspot_cross_fitting", settings.output_dir / "logs" / "cross_fitting.log")
    run_cross_fitting(settings, REPO_ROOT)


if __name__ == "__main__":
    main()
