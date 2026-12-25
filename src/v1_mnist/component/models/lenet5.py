"""LeNet-5: trained from scratch, embedding = the output of fc2 before its ReLU (84 values)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from src.v1_mnist.component.models.interface import ImageModel, InputSpec

if TYPE_CHECKING:
    import torch


class LeNet5Model(ImageModel):
    """The four answers for LeNet-5; the network itself is in Phase 1's ``lenet5.py``."""

    architecture = "LeNet5"
    embedding_layer = "fc2"
    layer_dims: Mapping[str, int] = MappingProxyType({"fc1": 120, "fc2": 84})

    def build_network(self, num_classes: int, input_spec: InputSpec, pretrained: bool) -> torch.nn.Module:
        """A new LeNet-5 with random starting weights."""
        from src.v1_mnist.component.p1_model_training_baseline.cnn_baseline_training.lenet5 import (
            LeNet5,
        )

        if pretrained:
            raise ValueError("LeNet-5 has no pretrained weights: set model.pretrained to false.")
        return LeNet5(num_classes=num_classes, in_channels=input_spec.channels, image_size=input_spec.image_size)

    def head(self, network: torch.nn.Module) -> torch.nn.Module:
        """ReLU, then the last linear layer (fc3)."""
        from torch import nn

        return nn.Sequential(nn.ReLU(), network.fc3)
