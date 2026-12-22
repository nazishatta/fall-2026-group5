"""Config reading adds the model folder to output paths, with the model's name taken from base.yaml."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from src.v1_mnist.component.utils.config import load_config
from src.v1_mnist.component.utils.config_files import ROOT, read_yaml

STUDIES = ("v1_mnist", "v1_fashion_mnist")
CONFIGS = [path for study in STUDIES for path in sorted((ROOT / "src" / study / "component/configs").rglob("*.yaml"))]


def write_study(folder: Path, base: str, config: str) -> Path:
    """Write a base.yaml and a config next to it; return the config's path."""
    (folder / "base.yaml").write_text(base, encoding="utf-8")
    path = folder / "step.yaml"
    path.write_text(config, encoding="utf-8")
    return path


def test_the_model_folder_comes_from_the_base_config(tmp_path: Path) -> None:
    """Another model's config folder sends the same paths to that model's folder."""
    path = write_study(tmp_path, "model:\n  short_name: tiny_net\n",
                       "output_root: ./outputs/v1_mnist/p2_som/step\ninputs:\n  - outputs/v1_mnist/p1_cnn/a.npy\n")
    assert read_yaml(path) == {"output_root": "./outputs/v1_mnist/tiny_net/p2_som/step",
                               "inputs": ["outputs/v1_mnist/tiny_net/p1_cnn/a.npy"]}


def test_other_values_are_kept_as_written(tmp_path: Path) -> None:
    """A path that names its model, and anything that is not an output path, stays the same."""
    text = ("other_model: outputs/v1_mnist/lenet5/p1_cnn/a.npy\ndata: data/ood_svhn/test_32x32.mat\n"
            "code: src/v1_mnist/docs/p4_guided_retraining/X.md\nseed: 42\nnote: null\n")
    path = write_study(tmp_path, "model:\n  short_name: tiny_net\n", text)
    assert read_yaml(path) == yaml.safe_load(text)


def test_a_folder_without_base_yaml_uses_the_study_s_model(tmp_path: Path) -> None:
    """Configs in a subfolder (such as phase3_reorganization/) belong to the study named in the path."""
    path = tmp_path / "step.yaml"
    path.write_text("output_root: outputs/v1_mnist/p3_novelty\n", encoding="utf-8")
    assert read_yaml(path)["output_root"] == "outputs/v1_mnist/lenet5/p3_novelty"


@pytest.mark.parametrize("model", ["", "model:\n  short_name: ../x\n", "model:\n  architecture: LeNet5\n"])
def test_a_missing_or_unsafe_model_name_stops_the_run(tmp_path: Path, model: str) -> None:
    """There is no default model: results must never land in the wrong model's folder."""
    path = write_study(tmp_path, model, "run:\n  name: som\noutput_root: outputs/v1_mnist/p3_novelty\n")
    with pytest.raises(ValueError, match="model.short_name"):
        read_yaml(path)
    path.write_text("run:\n  name: som\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model.short_name"):
        load_config(path)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.relative_to(ROOT / "src").as_posix())
def test_every_config_s_output_paths_get_only_the_model_folder(path: Path) -> None:
    """Every study config: LeNet-5's folder is added to each output path and nothing else changes."""
    expected = re.sub(r"(outputs/v1_(?:fashion_)?mnist)/(p[1-4]_)", r"\1/lenet5/\2", path.read_text(encoding="utf-8"))
    assert read_yaml(path) == (yaml.safe_load(expected) or {})
