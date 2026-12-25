"""Turn a batch of stored images (0..1) into the channels, size and pixel values a network expects."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.v1_mnist.component.models.interface import InputSpec
from src.v1_mnist.component.utils.image_datasets import GREY_WEIGHTS


def prepare_batch(images: torch.Tensor, input_spec: InputSpec) -> torch.Tensor:
    """Change the channels, resize, then normalise; a step that is not needed is skipped.

    A batch that already fits is returned as it is, so LeNet-5 sees exactly the stored pixels.

    Args:
        images: N x C x H x W, values 0..1.
        input_spec: What the network expects (``model.input`` in the config).
    """
    if images.ndim != 4 or images.shape[1] not in (1, 3):
        raise ValueError(f"Expected images as N x 1 x H x W or N x 3 x H x W, got {tuple(images.shape)}.")
    if images.shape[1] == 3 and input_spec.channels == 1:
        weights = images.new_tensor(GREY_WEIGHTS).view(1, 3, 1, 1)
        images = (images * weights).sum(dim=1, keepdim=True)
    elif images.shape[1] == 1 and input_spec.channels == 3:
        images = images.expand(-1, 3, -1, -1)
    size = (input_spec.image_size, input_spec.image_size)
    if tuple(images.shape[2:]) != size:
        images = F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)
    if input_spec.mean is not None and input_spec.std is not None:
        shape = (1, input_spec.channels, 1, 1)
        images = (images - images.new_tensor(input_spec.mean).view(shape)) / images.new_tensor(input_spec.std).view(shape)
    return images
