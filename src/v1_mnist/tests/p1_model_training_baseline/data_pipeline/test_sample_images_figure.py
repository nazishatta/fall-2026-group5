"""The sample-image figure works for any number of classes, for grey and for colour images."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

pytest.importorskip("torch")

from src.v1_mnist.component.p1_model_training_baseline.data_pipeline.data_plots import (  # noqa: E402
    plot_sample_images,
)
from src.v1_mnist.component.p1_model_training_baseline.data_pipeline.image_dataset import (  # noqa: E402
    ImageArrayDataset,
)


@pytest.mark.parametrize("shape", [(28, 28), (3, 32, 32)], ids=["grey", "colour"])
@pytest.mark.parametrize("num_classes", [1, 4])
def test_figure_is_saved(tmp_path: Path, shape: tuple[int, ...], num_classes: int) -> None:
    """Check that one PDF is saved for grey and colour images."""
    rng = np.random.default_rng(0)
    data = ImageArrayDataset(rng.random((12, *shape)).astype(np.float32), np.arange(12) % num_classes)
    saved = plot_sample_images(data, 2, tmp_path / "samples.pdf", num_classes=num_classes)
    assert saved.is_file() and saved.suffix == ".pdf"
