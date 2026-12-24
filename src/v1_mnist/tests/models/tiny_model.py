"""A small made-up model for the tests, nothing like LeNet-5: colour, resized, normalised, 4-D embedding."""

from __future__ import annotations

from types import MappingProxyType

import torch

from src.v1_mnist.component.models.interface import ImageModel, InputSpec, ModelSetup


class TinyNetwork(torch.nn.Module):
    """One convolution, global pooling and a linear layer; it accepts only 3 x 40 x 40 images."""

    def __init__(self, num_classes: int) -> None:
        """Build the layers."""
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 6, 3)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.classifier = torch.nn.Linear(6, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class scores; stops if the images were not prepared."""
        assert tuple(x.shape[1:]) == (3, 40, 40)
        return self.classifier(self.pool(self.conv(x)).flatten(1))


class TinyModel(ImageModel):
    """The four answers for the tiny network."""

    architecture = "Tiny"
    embedding_layer = "pool"
    layer_dims = MappingProxyType({"pool": 6})

    def build_network(self, num_classes: int, input_spec: InputSpec, pretrained: bool) -> torch.nn.Module:
        """A new tiny network."""
        return TinyNetwork(num_classes)

    def head(self, network: torch.nn.Module) -> torch.nn.Module:
        """The last linear layer."""
        return network.classifier


TINY_SETUP = ModelSetup(TinyModel(), InputSpec(3, 40, (0.5,) * 3, (0.25,) * 3))
