"""The epoch plans change one thing: when images are shown, or which ones."""

from __future__ import annotations

import numpy as np
import pytest

from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.curriculum import (
    Schedule,
)
from src.v1_mnist.component.p4_guided_retraining.hard_example_mining.order_and_exclusion.epoch_plans import (
    deal,
    exclusion_only_epochs,
    order_only_epochs,
    pool_views_by_epoch,
    unreached_rows,
    views_per_image,
)

PROPOSAL = Schedule(initial_fraction=0.10, step_fraction=0.10, step_epochs=5)
EPOCHS = 20
# (training images, SOM pool, images the schedule never reaches) of both datasets, as the protocol states them.
DATASETS = {"mnist": (49_000, 4_217, 2_530), "fashion_mnist": (49_000, 19_997, 11_998)}


def _rng() -> np.random.Generator:
    """A fixed random generator."""
    return np.random.default_rng(3)


def test_the_pool_is_shown_at_the_rates_the_protocol_states() -> None:
    """Check the rates 0.4, 0.8, 1.2 and 1.6 per epoch, and that they add up to one view per epoch."""
    views = pool_views_by_epoch(PROPOSAL, EPOCHS, 1000)
    assert views.tolist() == [400] * 5 + [800] * 5 + [1200] * 5 + [1600] * 5
    assert views.sum() == EPOCHS * 1000


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_order_only_shows_every_image_equally_often_in_full_epochs(dataset: str) -> None:
    """Check that order only changes when images are shown, never how often or how many per epoch."""
    images, pool, _ = DATASETS[dataset]
    rows = np.arange(images)
    epochs = order_only_epochs(rows[:pool], rows[pool:], PROPOSAL, EPOCHS, _rng())
    assert {len(epoch) for epoch in epochs} == {images}
    assert set(views_per_image(epochs, images)) == {EPOCHS}
    shown = np.array([(epoch < pool).sum() for epoch in epochs]).reshape(4, 5)   # four blocks of five epochs
    assert np.abs(shown / pool - np.array([[0.4], [0.8], [1.2], [1.6]])).max() < 1e-3


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_exclusion_only_leaves_out_the_same_images_for_the_whole_training(dataset: str) -> None:
    """Check that the hardest images are never shown and the others evenly, in full epochs."""
    images, pool, left_out = DATASETS[dataset]
    excluded = unreached_rows(np.arange(pool), PROPOSAL, EPOCHS)
    assert len(excluded) == left_out
    assert excluded[0] == pool - left_out   # the end of the easiest-to-hardest order
    epochs = exclusion_only_epochs(np.setdiff1d(np.arange(images), excluded), images, EPOCHS, _rng())
    assert {len(epoch) for epoch in epochs} == {images}
    views = views_per_image(epochs, images)
    assert not views[excluded].any()
    kept = np.delete(views, excluded)
    assert kept.max() - kept.min() <= 1


def test_exclusion_only_keeps_the_normal_order() -> None:
    """Check that the pool images that stay in are not shown more in late epochs than in early ones."""
    epochs = exclusion_only_epochs(np.arange(9_000), 10_000, EPOCHS, _rng())
    shown = np.array([(epoch < 1_000).sum() for epoch in epochs])
    assert abs(shown[:10].sum() - shown[10:].sum()) <= 1_000 * 1   # at most one view per image


def test_dealing_is_even_and_follows_the_counts() -> None:
    """Check that rows are dealt in the asked numbers and no row is ahead of another by more than one."""
    dealt = deal(np.arange(7), [3, 0, 10, 4], _rng())
    assert [len(part) for part in dealt] == [3, 0, 10, 4]
    views = np.bincount(np.concatenate(dealt), minlength=7)
    assert views.max() - views.min() <= 1
    with pytest.raises(ValueError):
        deal(np.arange(0), [1], _rng())


def test_a_pool_too_large_for_an_epoch_is_refused() -> None:
    """Check that a pool that cannot fit into the late epochs stops the run."""
    with pytest.raises(ValueError, match="pool images"):
        order_only_epochs(np.arange(90), np.arange(90, 100), PROPOSAL, EPOCHS, _rng())
