"""Curriculum learning, order and exclusion apart (Phase 4, hard example mining): each arm changes one thing.

Standard training against an arm that only changes the order of the images and an arm that only leaves the
hardest images out, each with a random control. Every arm shows the same number of images per epoch.
Rules: CURRICULUM_ORDER_EXCLUSION_PROTOCOL.md (commit it before the first run).

Usage (from the code root, the folder that holds src/ and outputs/; needs the hard example pools):
  python src/v1_mnist/component/pipeline/p4_guided_retraining/run_curriculum_order_exclusion.py --stage train [--config CONFIG]
  python src/v1_mnist/component/pipeline/p4_guided_retraining/run_curriculum_order_exclusion.py --stage summary [--config CONFIG]

Options for train: --arm NAME, --seed N (part of the work), --smoke (a 2-epoch, 1-seed trial in a separate
"_smoke" folder; delete it afterwards). An interrupted train stage continues where it stopped.
Training and validation images only: this step has no test stage. Finished runs are never overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (  # noqa: E402
    DEFAULT_CONFIG,
    load_order_exclusion_settings,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.stage import (  # noqa: E402
    summarise_run,
    train_arms,
)
from src.v1_mnist.component.utils.logging import setup_logger  # noqa: E402
from src.v1_mnist.component.utils.retraining_cli import smoke_settings  # noqa: E402

STAGES = ("train", "summary")


def main(argv: list[str] | None = None) -> None:
    """Run one stage of the experiment (command-line entry point)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--arm", action="append", help="Only this arm (repeat for several).")
    parser.add_argument("--seed", type=int, action="append", help="Only this seed (repeat for several).")
    parser.add_argument("--smoke", action="store_true", help="2 epochs, first seed only, separate folder.")
    args = parser.parse_args(argv)
    if args.stage == "summary" and (args.smoke or args.arm or args.seed):
        parser.error("--smoke, --arm and --seed are for the train stage: the summary needs every arm and seed.")

    settings = load_order_exclusion_settings(args.config, REPO_ROOT)
    if args.smoke:
        settings = dataclasses.replace(settings, experiment=smoke_settings(settings.experiment))
    logger = setup_logger("v1_mnist", settings.experiment.output_dir / "logs" / f"{args.stage}.log")
    logger.info("Run %s, stage %s", settings.experiment.run_id, args.stage)
    if args.stage == "train":
        logger.info("%d run(s) finished now.", train_arms(settings, REPO_ROOT, args.arm, args.seed))
    else:
        summarise_run(settings)


if __name__ == "__main__":
    main()
