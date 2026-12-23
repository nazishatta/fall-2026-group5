"""Build the arms: standard training, order only and exclusion only, each for the SOM pool or a random one."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.curriculum import (
    Schedule,
    unlock_order,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.curriculum_arms import (
    schedules_from_options,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.epoch_plans import (
    exclusion_only_epochs,
    order_only_epochs,
    unreached_rows,
    views_per_image,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.settings import (
    OrderExclusionSettings,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.pool_selection import (
    class_counts,
    random_pool,
)
from src.v1_mnist.component.utils.retraining_data import RetrainingData
from src.v1_mnist.component.utils.retraining_plans import (
    ArmPlan,
    BuildArm,
    standard_plan,
)
from src.v1_mnist.component.utils.retraining_settings import ArmSpec


def left_out_mask(data: RetrainingData, schedule: Schedule, epochs: int, seed: int) -> np.ndarray:
    """The SOM-pool images that the schedule never reaches, as a mask over the training images."""
    ordered = unlock_order("som", np.flatnonzero(data.som_pool), data.rules_satisfied, data.bmu_distance,
                           data.confidence, data.train.sample_ids, seed)
    mask = np.zeros(len(data.train.labels), dtype=bool)
    mask[unreached_rows(ordered, schedule, epochs)] = True
    return mask


def chosen_images(arm: ArmSpec, data: RetrainingData, schedule: Schedule, epochs: int, num_classes: int,
                  seed: int) -> np.ndarray:
    """The images the arm delays (order only) or leaves out (exclusion only), as a mask.

    A random arm takes random images with the number and class mix of the SOM arm's images, per seed.
    """
    som_images = data.som_pool if arm.kind == "order_only" else left_out_mask(data, schedule, epochs, seed)
    if arm.pool == "som":
        return som_images
    return random_pool(data.train.labels, class_counts(data.train.labels, som_images, num_classes), seed)


def make_order_exclusion_builder(settings: OrderExclusionSettings) -> BuildArm:
    """The ``build(arm, data, seed)`` function for this experiment's arms."""
    train = settings.experiment.train
    schedules = schedules_from_options(settings.experiment.options)

    def build(arm: ArmSpec, data: RetrainingData, seed: int) -> ArmPlan:
        """Return the training plan of one arm for one seed."""
        rules: dict[str, Any] = settings.fingerprints()
        if arm.kind == "standard":
            plan = standard_plan(data)
            return ArmPlan(plan.train_x, plan.train_y, plan.epoch_indices, {**plan.info, **rules})
        schedule = schedules[arm.schedule]
        num_images = len(data.train.labels)
        chosen = chosen_images(arm, data, schedule, train.epochs, train.num_classes, seed)
        # A stream of its own, so that dealing the images and shuffling them in training stay independent.
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        if arm.kind == "order_only":
            epoch_rows = order_only_epochs(np.flatnonzero(chosen), np.flatnonzero(~chosen), schedule, train.epochs, rng)
        else:
            epoch_rows = exclusion_only_epochs(np.flatnonzero(~chosen), num_images, train.epochs, rng)
        views = views_per_image(epoch_rows, num_images)
        return ArmPlan(
            data.train.images, data.train.labels, lambda epoch: epoch_rows[epoch],
            {
                "pool": arm.pool,
                "schedule": arm.schedule,
                "chosen_images": int(chosen.sum()),
                "chosen_images_by_class": class_counts(data.train.labels, chosen, train.num_classes).tolist(),
                "images_left_out": int((views == 0).sum()),
                "training_images_by_epoch": [len(rows) for rows in epoch_rows],
                "chosen_images_shown_by_epoch": [int(chosen[rows].sum()) for rows in epoch_rows],
                "times_shown_min": int(views[views > 0].min()),
                "times_shown_max": int(views.max()),
                **rules,
            },
        )

    return build
