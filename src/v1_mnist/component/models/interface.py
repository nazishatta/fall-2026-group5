"""What the pipeline asks of a model, so that no step needs to know which model it is running.

Each model has one file in this folder with a subclass of ``ImageModel``. It answers four questions:
1. How is the network built (and its pretrained weights loaded)?   ``build_network``
2. How are its images prepared?                                    ``prepare_images``
3. Which layers can be read, and which one is the embedding?       ``layer_dims``, ``embedding_layer``
4. How do the class scores follow from the embedding?              ``head``

``ModelSetup`` joins a model with the settings of one config. Steps use only ``ModelSetup``.
PyTorch is imported inside the functions, so configs can be read and dry runs made without it.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class InputSpec:
    """The images the network sees (``model.input`` in the config).

    ``mean`` and ``std`` hold one value per channel; ``None`` keeps the pixels in 0..1.
    """

    channels: int
    image_size: int
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse settings that cannot describe an image."""
        if self.channels not in (1, 3):
            raise ValueError(f"model.input.channels must be 1 or 3, not {self.channels}.")
        if self.image_size <= 0:
            raise ValueError(f"model.input.image_size must be positive, not {self.image_size}.")
        if (self.mean is None) != (self.std is None):
            raise ValueError("Set both model.input.mean and model.input.std, or neither.")
        if self.mean is not None and self.std is not None:
            if not len(self.mean) == len(self.std) == self.channels:
                raise ValueError(f"model.input.mean and std need {self.channels} value(s), one per channel.")
            if min(self.std) <= 0:
                raise ValueError("model.input.std must be positive.")


class ImageModel(ABC):
    """One kind of network. Subclasses hold no settings; those come from the config."""

    architecture: str                  # model.architecture in the config
    embedding_layer: str               # the layer whose output is the embedding
    layer_dims: Mapping[str, int]      # layers a SOM can be trained on, and their values per image

    @abstractmethod
    def build_network(self, num_classes: int, input_spec: InputSpec, pretrained: bool) -> torch.nn.Module:
        """A new network for this many classes, with pretrained weights if asked."""

    @abstractmethod
    def head(self, network: torch.nn.Module) -> torch.nn.Module:
        """The last part of the network: takes a batch of embeddings, returns the class scores (logits)."""

    def prepare_images(self, images: torch.Tensor, input_spec: InputSpec) -> torch.Tensor:
        """A batch of 0..1 images (N x C x H x W) as the network wants it; a model may do this its own way."""
        from src.v1_mnist.component.models.image_input import prepare_batch

        return prepare_batch(images, input_spec)


@dataclass(frozen=True)
class ModelSetup:
    """A model and the settings of one config: what every step works with."""

    model: ImageModel
    input_spec: InputSpec
    pretrained: bool = False

    @property
    def architecture(self) -> str:
        """Name of the model, as in ``model.architecture``."""
        return self.model.architecture

    @property
    def embedding_layer(self) -> str:
        """Name of the layer whose output is the embedding."""
        return self.model.embedding_layer

    @property
    def embedding_dim(self) -> int:
        """Values per image in the embedding."""
        return self.model.layer_dims[self.model.embedding_layer]

    def build(self, num_classes: int) -> torch.nn.Module:
        """A new network that prepares its own images.

        The preparation runs on each batch, just before the network's first layer. Every caller gives
        plain 0..1 images, no caller can forget the preparation, and large inputs are never held in
        memory for the whole dataset. It adds nothing to the saved weights.
        """
        return self._with_preparation(self.model.build_network(num_classes, self.input_spec, self.pretrained))

    def load(self, state: Mapping[str, Any], num_classes: int, device: torch.device) -> torch.nn.Module:
        """A network holding saved weights, ready for evaluation (no pretrained weights are fetched)."""
        network = self._with_preparation(self.model.build_network(num_classes, self.input_spec, False)).to(device)
        network.load_state_dict(state)
        return network.eval()

    def scores_from_embeddings(self, network: torch.nn.Module, embeddings: np.ndarray) -> np.ndarray:
        """Class scores (logits) of saved embeddings, in double precision; ``network`` is not changed."""
        import torch

        head = copy.deepcopy(self.model.head(network)).cpu().double().eval()
        with torch.no_grad():
            return head(torch.as_tensor(np.asarray(embeddings), dtype=torch.float64)).numpy()

    def _with_preparation(self, network: torch.nn.Module) -> torch.nn.Module:
        """Make ``network`` prepare every batch it is given."""
        def prepare(_network: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            """Replace the batch by the prepared batch."""
            return (self.model.prepare_images(inputs[0], self.input_spec), *inputs[1:])

        network.register_forward_pre_hook(prepare)
        return network
