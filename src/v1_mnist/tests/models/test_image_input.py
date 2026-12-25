"""Preparing a batch: channels, size and normalisation, and no change when the batch already fits."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.v1_mnist.component.models.image_input import prepare_batch  # noqa: E402
from src.v1_mnist.component.models.interface import InputSpec  # noqa: E402


def test_a_batch_that_fits_is_returned_untouched() -> None:
    """LeNet-5 must see exactly the stored pixels."""
    images = torch.rand(4, 1, 28, 28)
    assert prepare_batch(images, InputSpec(1, 28)) is images


def test_grey_images_become_large_colour_images() -> None:
    """Check that grey images are repeated over three channels and resized."""
    out = prepare_batch(torch.rand(2, 1, 28, 28), InputSpec(3, 224))
    assert tuple(out.shape) == (2, 3, 224, 224)
    assert torch.equal(out[:, 0], out[:, 2])


def test_colour_images_become_grey_with_the_shared_weights() -> None:
    """Check that a pure red image becomes the red luminance weight."""
    red = torch.zeros(1, 3, 8, 8)
    red[:, 0] = 1.0
    out = prepare_batch(red, InputSpec(1, 8))
    assert tuple(out.shape) == (1, 1, 8, 8)
    assert torch.allclose(out, torch.full_like(out, 0.299))


def test_normalisation_uses_each_channels_mean_and_std() -> None:
    """Check normalisation, channel by channel."""
    images = torch.full((1, 3, 4, 4), 0.5)
    out = prepare_batch(images, InputSpec(3, 4, mean=(0.5, 0.3, 0.1), std=(0.1, 0.2, 0.4)))
    assert torch.allclose(out[0, :, 0, 0], torch.tensor([0.0, 1.0, 1.0]))
    assert torch.equal(images, torch.full((1, 3, 4, 4), 0.5))   # the stored images are not changed


def test_images_without_a_channel_axis_are_refused() -> None:
    """Check that images without a channel axis are refused."""
    with pytest.raises(ValueError, match="N x 1 x H x W"):
        prepare_batch(torch.rand(2, 28, 28), InputSpec(1, 28))
