"""Find the model a config names. To add a model, write its file and add one entry to ``MODELS``."""

from __future__ import annotations

from typing import Any

from src.v1_mnist.component.models.interface import ImageModel, InputSpec, ModelSetup
from src.v1_mnist.component.models.lenet5 import LeNet5Model

MODELS: dict[str, ImageModel] = {model.architecture: model for model in (LeNet5Model(),)}


def get_model(architecture: str) -> ImageModel:
    """The model called ``architecture``; stops with the known names if there is none."""
    try:
        return MODELS[architecture]
    except KeyError:
        raise ValueError(
            f"Unknown model.architecture {architecture!r}. Known: {', '.join(sorted(MODELS))} "
            "(add a file and an entry in component/models/)."
        ) from None


def _values(section: Any, key: str) -> tuple[float, ...] | None:
    """A list of numbers from the config, or None if it is not set."""
    value = getattr(section, key, None)
    return None if value is None else tuple(float(v) for v in value)


def input_spec(config: Any) -> InputSpec:
    """Read ``model.input``; a missing channel count or size is the one the images are stored in."""
    dataset, section = config.dataset, getattr(config.model, "input", None)
    return InputSpec(
        channels=int(getattr(section, "channels", None) or dataset.channels),
        image_size=int(getattr(section, "image_size", None) or dataset.image_size),
        mean=_values(section, "mean"),
        std=_values(section, "std"),
    )


def model_setup(config: Any) -> ModelSetup:
    """The model and input settings of a loaded config.

    The config also names the embedding layer and its size, for the SOM steps and the figures; they
    must agree with the model's file.
    """
    section = getattr(config, "model", None)
    if section is None or getattr(section, "architecture", None) is None:
        raise KeyError("The config has no model.architecture (see configs/base.yaml).")
    setup = ModelSetup(get_model(str(section.architecture)), input_spec(config),
                       bool(getattr(section, "pretrained", False)))
    named = (str(section.feature_layer), int(section.feature_dim))
    if named != (setup.embedding_layer, setup.embedding_dim):
        raise ValueError(
            f"model.feature_layer and feature_dim are {named} in the config, but the embedding of "
            f"{setup.architecture} is {(setup.embedding_layer, setup.embedding_dim)}."
        )
    return setup


def unnamed_model_setup(channels: int, image_size: int) -> ModelSetup:
    """LeNet-5, for callers written before the config named the model.

    Temporary: Phase 3 still needs it. Then delete it with ``load_model`` in ``utils/cnn_retraining.py``,
    and make ``TrainSettings.model`` in ``utils/retraining_settings.py`` required.
    """
    return ModelSetup(MODELS["LeNet5"], InputSpec(channels, image_size))
