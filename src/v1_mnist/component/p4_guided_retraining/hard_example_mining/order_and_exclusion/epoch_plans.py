"""Which training rows each epoch shows, when only the order or only the set of images may change.

Every plan shows the same number of rows per epoch (torch-free, so it can be tested without PyTorch).
Rows are dealt like cards: a shuffled deck of all rows is dealt to the end before it is shuffled again,
so all rows of a deck are shown equally often, up to one.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.curriculum import (
    Schedule,
    hard_fraction,
)


def pool_views_by_epoch(schedule: Schedule, epochs: int, pool_size: int) -> np.ndarray:
    """How many pool images each epoch shows, when every pool image is shown ``epochs`` times in total.

    The schedule's shares are divided by their mean, so the pool grows at the same relative pace but is
    used in full. Rounding is done on the running total, so the views add up to ``epochs * pool_size``.
    """
    shares = np.array([hard_fraction(schedule, epoch) for epoch in range(epochs)])
    running_total = np.rint(np.cumsum(shares / shares.mean()) * pool_size).astype(np.int64)
    return np.diff(running_total, prepend=0)


def unreached_rows(ordered_pool: np.ndarray, schedule: Schedule, epochs: int) -> np.ndarray:
    """The hardest pool images: the ones the schedule has still not let in after the last epoch."""
    reached = max(hard_fraction(schedule, epoch) for epoch in range(epochs))
    return ordered_pool[round(reached * len(ordered_pool)):]


def deal(rows: np.ndarray, counts: Sequence[int] | np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Deal ``counts[e]`` rows to each epoch ``e`` from shuffled decks of ``rows``."""
    total = int(np.sum(counts))
    if total and not len(rows):
        raise ValueError("There are no images to deal.")
    decks = [rng.permutation(rows) for _ in range(-(-total // len(rows)))] if total else [rows[:0]]
    return np.split(np.concatenate(decks)[:total], np.cumsum(counts)[:-1])


def order_only_epochs(
    pool_rows: np.ndarray, other_rows: np.ndarray, schedule: Schedule, epochs: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Rows of each epoch: pool images few early and many late, every image shown ``epochs`` times."""
    images_per_epoch = len(pool_rows) + len(other_rows)
    pool_views = pool_views_by_epoch(schedule, epochs, len(pool_rows))
    if pool_views.max() > images_per_epoch:
        raise ValueError(f"The schedule asks for {pool_views.max()} pool images in an epoch of {images_per_epoch}.")
    pool_part = deal(pool_rows, pool_views, rng)
    other_part = deal(other_rows, images_per_epoch - pool_views, rng)
    return [np.concatenate(parts) for parts in zip(pool_part, other_part, strict=True)]


def exclusion_only_epochs(
    kept_rows: np.ndarray, images_per_epoch: int, epochs: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Rows of each epoch: the kept images only, evenly, filling every epoch to ``images_per_epoch``."""
    return deal(kept_rows, [images_per_epoch] * epochs, rng)


def views_per_image(epoch_rows: Sequence[np.ndarray], num_images: int) -> np.ndarray:
    """How often each training image is shown over all epochs."""
    return np.bincount(np.concatenate(list(epoch_rows)), minlength=num_images)
