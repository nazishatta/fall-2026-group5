"""A model that is nothing like LeNet-5 (colour, resized, normalised, 4-D embedding) runs through Phase 1 and the trainer."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.v1_mnist.component.models import registry  # noqa: E402
from src.v1_mnist.component.models.interface import (  # noqa: E402
    ImageModel,
    InputSpec,
    ModelSetup,
)
from src.v1_mnist.component.p1_model_training_baseline.cnn_baseline_training import (  # noqa: E402
    extract_embeddings,
    train_baseline,
)
from src.v1_mnist.component.p1_model_training_baseline.data_pipeline import (  # noqa: E402
    image_dataset,
)
from src.v1_mnist.component.utils.cnn_retraining import predict, train_cnn  # noqa: E402
from src.v1_mnist.component.utils.retraining_settings import TrainSettings  # noqa: E402

CLASSES, IMAGES, SIZE = 3, 60, 28
CPU = torch.device("cpu")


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


@pytest.fixture
def config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A config for the tiny model on 60 made-up grey images, with the model registered."""
    monkeypatch.setitem(registry.MODELS, "Tiny", TinyModel())
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, (IMAGES, SIZE, SIZE), dtype=np.uint8)
    monkeypatch.setattr(image_dataset, "load_raw_images",
                        lambda *_a, **_k: (images, np.arange(IMAGES, dtype=np.int64) % CLASSES))
    for module in (train_baseline, extract_embeddings):      # recorded paths are relative to the project root
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    config = {
        "project": {"output_root": str(tmp_path / "out")},
        "run": {"name": "cnn_baseline", "id": "tiny"},
        "paths": {"data_root": str(tmp_path)},
        "dataset": {"name": "mnist", "num_classes": CLASSES, "total_samples": IMAGES, "channels": 1,
                    "image_size": SIZE, "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2},
        "dataloader": {"batch_size": 8, "num_workers": 0, "pin_memory": False},
        "model": {"architecture": "Tiny", "short_name": "tiny", "feature_layer": "pool", "feature_dim": 6,
                  "input": {"channels": 3, "image_size": 40, "mean": [0.5] * 3, "std": [0.25] * 3}},
        "training": {"epochs": 1, "lr": 0.01, "weight_decay": 0.0, "step_size": 1, "gamma": 0.1, "seed": 7},
        "device": "cpu",
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_phase1_trains_and_extracts_another_model(config_path: Path, tmp_path: Path) -> None:
    """Results go to the model's own folder, with its embedding size and its number of classes."""
    train_baseline.train_baseline(config_path)
    manifest = extract_embeddings.extract_embeddings(config_path=config_path)
    step = tmp_path / "out/tiny/p1_model_training_baseline/cnn_baseline_training"
    assert (step / "checkpoints/tiny.pth").is_file()
    assert np.load(step / "embeddings/train_features.npy").shape == (36, 6)
    assert np.load(step / "embeddings/val_features.npy").shape == (12, 6)
    assert (manifest["target_layer"], manifest["feature_dim"], manifest["num_classes"]) == ("pool", 6, CLASSES)
    assert json.loads((step / "embeddings/embedding_manifest.json").read_text(encoding="utf-8")) == manifest


def test_extraction_stops_if_the_splits_miss_images(config_path: Path) -> None:
    """Check that a wrong dataset.total_samples stops the extraction."""
    train_baseline.train_baseline(config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["dataset"]["total_samples"] = IMAGES + 1
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="total_samples"):
        extract_embeddings.extract_embeddings(config_path=config_path)


def test_shared_trainer_uses_the_model_in_its_settings() -> None:
    """Check that the retraining code trains and predicts with the model it is given."""
    setup = ModelSetup(TinyModel(), InputSpec(3, 40, (0.5,) * 3, (0.25,) * 3))
    settings = TrainSettings(epochs=1, lr=0.01, weight_decay=0.0, step_size=1, gamma=0.1, batch_size=8,
                             num_classes=CLASSES, model=setup)
    x = np.random.default_rng(2).random((24, SIZE, SIZE)).astype(np.float32)
    y = np.arange(24) % CLASSES
    result = train_cnn(x, y, x, y, None, lambda _epoch: np.arange(24), settings, seed=1, device=CPU)
    assert "classifier.weight" in result.best_state
    predictions, _confidence = predict(setup.load(result.best_state, CLASSES, CPU), x, CPU)
    assert float(np.mean(predictions == y)) == pytest.approx(result.best_val_accuracy)
