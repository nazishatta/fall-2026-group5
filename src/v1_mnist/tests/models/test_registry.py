"""The model and its input come from the config, and the config must agree with the model's file."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.v1_mnist.component.models.interface import InputSpec
from src.v1_mnist.component.models.registry import MODELS, get_model, model_setup
from src.v1_mnist.component.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[4]


def make_config(**model: object) -> SimpleNamespace:
    """A small LeNet-5 config with the given changes to its model section."""
    section = {"architecture": "LeNet5", "feature_layer": "fc2", "feature_dim": 84, **model}
    return SimpleNamespace(dataset=SimpleNamespace(channels=1, image_size=28), model=SimpleNamespace(**section))


@pytest.mark.parametrize("study", ["v1_mnist", "v1_fashion_mnist"])
def test_both_studies_run_lenet5_on_unchanged_images(study: str) -> None:
    """The real configs name LeNet-5, trained from scratch, on grey 28 x 28 images in 0..1."""
    setup = model_setup(load_config(REPO_ROOT / "src" / study / "component/configs/cnn_baseline.yaml"))
    assert (setup.architecture, setup.embedding_layer, setup.embedding_dim) == ("LeNet5", "fc2", 84)
    assert setup.input_spec == InputSpec(channels=1, image_size=28)
    assert setup.pretrained is False


def test_unknown_model_is_refused_with_the_known_names() -> None:
    """Check that an unknown architecture stops with the known names."""
    with pytest.raises(ValueError, match="Known: LeNet5"):
        get_model("NoSuchModel")


@pytest.mark.parametrize("wrong", [{"feature_layer": "fc1"}, {"feature_dim": 512}])
def test_config_that_disagrees_with_the_model_is_refused(wrong: dict) -> None:
    """Check that a wrong embedding layer or size in the config is refused."""
    with pytest.raises(ValueError, match="embedding of LeNet5"):
        model_setup(make_config(**wrong))


def test_missing_architecture_is_reported() -> None:
    """Check that a config without model.architecture is refused."""
    with pytest.raises(KeyError, match="architecture"):
        model_setup(SimpleNamespace(dataset=None, model=SimpleNamespace()))


def test_input_settings_are_read_from_the_config() -> None:
    """Check that model.input overrides the size the images are stored in."""
    given = SimpleNamespace(channels=3, image_size=64, mean=[0.5, 0.5, 0.5], std=[0.2, 0.2, 0.2])
    spec = model_setup(make_config(input=given)).input_spec
    assert spec == InputSpec(3, 64, (0.5, 0.5, 0.5), (0.2, 0.2, 0.2))


@pytest.mark.parametrize("bad", [{"channels": 2}, {"image_size": 0}, {"mean": (0.5,)}, {"mean": (0.5,), "std": (0.0,)},
                                 {"mean": (0.5, 0.5), "std": (0.2, 0.2)}])
def test_impossible_input_settings_are_refused(bad: dict) -> None:
    """Check that input settings that cannot describe an image are refused."""
    with pytest.raises(ValueError, match="model.input"):
        InputSpec(**{"channels": 1, "image_size": 28, **bad})


def test_every_model_can_read_its_embedding_layer() -> None:
    """Check that every model lists its embedding layer among the layers it can give."""
    for name, model in MODELS.items():
        assert model.architecture == name
        assert model.embedding_layer in model.layer_dims
