"""Phase 4 works with any model and with colour images: retraining, transform check, embeddings and novelty scores."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.v1_mnist.component.p4_guided_retraining.novelty_after_retraining import cell_scoring  # noqa: E402
from src.v1_mnist.component.p4_guided_retraining.som_reanalysis.cell_embeddings import extract_cell  # noqa: E402
from src.v1_mnist.component.p4_guided_retraining.targeted_augmentation import augmentation_check  # noqa: E402
from src.v1_mnist.component.utils.image_transforms import TransformRanges, alter_image, make_copies  # noqa: E402
from src.v1_mnist.component.utils.retraining_plans import standard_plan  # noqa: E402
from src.v1_mnist.component.utils.retraining_runs import run_arm_seed  # noqa: E402
from src.v1_mnist.component.utils.retraining_settings import ArmSpec, TrainSettings  # noqa: E402
from src.v1_mnist.tests.models.tiny_model import TINY_SETUP  # noqa: E402
from src.v1_mnist.tests.p4_guided_retraining.synthetic_data import NUM_CLASSES, make_data  # noqa: E402

CPU = torch.device("cpu")
TRAIN = TrainSettings(epochs=1, lr=0.01, weight_decay=0.0, step_size=1, gamma=0.1, batch_size=16,
                      num_classes=NUM_CLASSES, model=TINY_SETUP)
RANGES = TransformRanges(10.0, 2.0, 0.9, 1.1, 5.0)


@pytest.fixture
def run(tmp_path: Path) -> SimpleNamespace:
    """One finished training run of the tiny model, and the settings that made it."""
    data = make_data()
    settings = SimpleNamespace(
        run_id="tiny", train=TRAIN, checkpoints_dir=tmp_path / "checkpoints", predictions_dir=tmp_path / "predictions",
        checkpoint_path=lambda arm, seed: tmp_path / "checkpoints" / f"{arm}_seed{seed}.pth",
        prediction_path=lambda arm, seed, split: tmp_path / "predictions" / f"{arm}_seed{seed}_{split}.npz",
        metrics_path=lambda arm, seed: tmp_path / "metrics" / f"{arm}_seed{seed}.json",
    )
    run_arm_seed(settings, ArmSpec("standard", "standard"), 1, data, standard_plan(data), CPU)  # type: ignore[arg-type]
    return SimpleNamespace(settings=settings, data=data, folder=tmp_path)


def test_embeddings_of_a_retrained_network(run: SimpleNamespace) -> None:
    """The embeddings have the model's own size, and the predictions match those saved after training."""
    settings = SimpleNamespace(retraining=run.settings, layer=TINY_SETUP.embedding_layer, batch_size=32,
                               min_agreement=1.0, folder=lambda kind: run.folder / kind)
    extract_cell(settings, "standard", 1, run.data.train, run.data.val, CPU)  # type: ignore[arg-type]
    folder = run.folder / "embeddings" / "standard_seed1"
    assert np.load(folder / "train_features.npy").shape == (len(run.data.train.labels), 6)
    assert np.load(folder / "val_features.npy").shape == (len(run.data.val.labels), 6)


def test_novelty_scores_use_the_models_own_head(run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scores rebuilt from the embeddings must give the network's own predictions (checked by score_cell)."""
    checkpoint = run.settings.checkpoint_path("standard", 1)
    network = TINY_SETUP.load(torch.load(checkpoint), NUM_CLASSES, CPU)
    novel = torch.rand(20, 1, 28, 28)

    def loader(images: torch.Tensor) -> torch.utils.data.DataLoader:
        """A loader of images with made-up labels."""
        data = torch.utils.data.TensorDataset(images, torch.zeros(len(images), dtype=torch.long))
        return torch.utils.data.DataLoader(data, batch_size=16)

    def embed(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings and predictions of stored grey images."""
        extractor = cell_scoring.FeatureExtractor(network, TINY_SETUP.embedding_layer)
        features, _labels, predictions = extractor.extract(loader(torch.as_tensor(images).unsqueeze(1)), CPU)
        return features, predictions

    train_x, _ = embed(run.data.train.images)
    val_x, val_pred = embed(run.data.val.images)
    np.save(run.folder / "train_labels.npy", run.data.train.labels)
    monkeypatch.setattr(cell_scoring, "_inputs_for", lambda *_a: {
        "checkpoint": checkpoint, "som_path": checkpoint, "train_x": train_x, "val_x": val_x, "val_pred": val_pred,
        "val_dist": np.linalg.norm(val_x, axis=1)})
    monkeypatch.setattr(cell_scoring, "load_selected_som", lambda *_a: None)
    monkeypatch.setattr(cell_scoring, "assign", lambda _som, x: (None, np.linalg.norm(x, axis=1)))
    monkeypatch.setattr(cell_scoring, "svhn_test_loader", lambda *_a, **_k: loader(novel))
    retraining = SimpleNamespace(
        train=TRAIN, embeddings_dir=run.folder, dataset=SimpleNamespace(name="made_up", channels=1),
        analysis=SimpleNamespace(grid_height=2, grid_width=2, feature_dim=6))
    settings = SimpleNamespace(
        reanalysis=SimpleNamespace(retraining=retraining, layer=TINY_SETUP.embedding_layer), svhn_file=None,
        image_size=(28, 28), batch_size=16, energy_temperature=1.0, threshold_percentile=95.0,
        bootstrap_resamples=20, bootstrap_seed=1, confidence=0.95, folder=lambda kind: run.folder / "novelty" / kind)
    cell_scoring.score_cell(settings, "standard_seed1", CPU)  # type: ignore[arg-type]
    record = json.loads((run.folder / "novelty/metrics/standard_seed1.json").read_text(encoding="utf-8"))
    assert record["n_novel"] == 20 and set(record["scores"]) >= {"qe", "msp", "energy", "mahalanobis"}


def test_colour_images_get_the_same_change_in_every_channel() -> None:
    """Check that a colour copy equals three grey copies made with the same random change."""
    grey = np.random.default_rng(0).random((12, 10)).astype(np.float32)
    colour = np.stack([grey, grey * 0.5, 1.0 - grey])
    changed = alter_image(colour, np.random.default_rng(3), RANGES)
    assert changed.shape == colour.shape and changed.dtype == np.float32
    for channel, original in zip(changed, colour, strict=True):
        assert np.array_equal(channel, alter_image(original, np.random.default_rng(3), RANGES))


def test_contact_sheet_draws_colour_images(tmp_path: Path) -> None:
    """Check that the sheet of altered copies is saved for colour images."""
    data = make_data()
    images = np.repeat(data.train.images[:, None], 3, axis=1)
    data = dataclasses.replace(data, train=dataclasses.replace(data.train, images=images))
    assert make_copies(images[:2], 2, 1, RANGES).shape == (4, 3, 28, 28)
    settings = SimpleNamespace(seeds=[1], options={"copies_per_image": 1, "transforms": {
        "max_rotation_degrees": 10, "max_shift_pixels": 2, "min_zoom": 0.9, "max_zoom": 1.1, "max_shear_degrees": 5}})
    saved = augmentation_check.contact_sheet(data, settings, tmp_path / "sheet")  # type: ignore[arg-type]
    assert saved.is_file()
