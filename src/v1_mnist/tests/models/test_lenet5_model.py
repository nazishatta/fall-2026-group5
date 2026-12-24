"""LeNet-5 through the model interface is the same network as before."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.v1_mnist.component.models.interface import InputSpec, ModelSetup  # noqa: E402
from src.v1_mnist.component.models.registry import get_model  # noqa: E402
from src.v1_mnist.component.p1_model_training_baseline.cnn_baseline_training.extractor import (  # noqa: E402
    FeatureExtractor,
)
from src.v1_mnist.component.p1_model_training_baseline.cnn_baseline_training.lenet5 import (  # noqa: E402
    LeNet5,
)
from src.v1_mnist.component.p4_guided_retraining.novelty_after_retraining.scoring import (  # noqa: E402
    relu_logits,
)

CPU = torch.device("cpu")
SETUP = ModelSetup(get_model("LeNet5"), InputSpec(1, 28))


def _loader(n: int = 20) -> torch.utils.data.DataLoader:
    """A loader of random grey images."""
    data = torch.utils.data.TensorDataset(torch.rand(n, 1, 28, 28), torch.zeros(n, dtype=torch.long))
    return torch.utils.data.DataLoader(data, batch_size=8)


def test_same_seed_gives_the_same_weights_and_scores() -> None:
    """Check that building through the interface uses the random numbers in the same order."""
    torch.manual_seed(3)
    before = LeNet5(num_classes=10)
    torch.manual_seed(3)
    now = SETUP.build(10)
    assert list(before.state_dict()) == list(now.state_dict())       # saved checkpoints still load
    assert all(torch.equal(a, b) for a, b in zip(before.state_dict().values(), now.state_dict().values(), strict=True))
    images = torch.rand(6, 1, 28, 28)
    assert torch.equal(before(images), now(images))


def test_scores_can_be_rebuilt_from_saved_embeddings() -> None:
    """Check the scores against the network's own and against the ReLU-then-fc3 formula."""
    network = SETUP.load(LeNet5(num_classes=10).state_dict(), 10, CPU)
    loader = _loader()
    features, _labels, predictions = FeatureExtractor(network, SETUP.embedding_layer).extract(loader, CPU)
    scores = SETUP.scores_from_embeddings(network, features)
    weight, bias = network.fc3.weight.detach().numpy(), network.fc3.bias.detach().numpy()
    assert np.allclose(scores, relu_logits(features, weight, bias), atol=1e-9)
    assert np.array_equal(scores.argmax(1), predictions)
    assert network.fc3.weight.dtype == torch.float32                  # the network itself is not changed


def test_layer_sizes_match_the_network() -> None:
    """Check that the sizes in the model's file are the network's real sizes."""
    network = SETUP.build(10)
    for layer, size in SETUP.model.layer_dims.items():
        assert getattr(network, layer).out_features == size


def test_pretrained_weights_are_refused() -> None:
    """Check that asking for pretrained LeNet-5 weights stops."""
    with pytest.raises(ValueError, match="no pretrained weights"):
        ModelSetup(get_model("LeNet5"), InputSpec(1, 28), pretrained=True).build(10)
