"""Stage 1: embeddings of two layers of the Phase 1 network for training, validation and SVHN test images.

Needs PyTorch. Both layers are read in one pass (each layer's own output, as in Phase 1; for LeNet-5's fc1 and
fc2 that is before the ReLU). The embeddings of the reference layer, the one Phase 1 used, must equal the
frozen Phase 1 embeddings and give the same validation predictions; this checks that the images
and the network are exactly those of Phase 1. The test split is not loaded.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.v1_mnist.component.p2_som_training_visualization.som_nnsom_training.layer_ablation.provenance import (
    check_frozen_files,
    start_run,
)
from src.v1_mnist.component.p2_som_training_visualization.som_nnsom_training.layer_ablation.settings import (
    AblationSettings,
)
from src.v1_mnist.component.p3_novelty_detection.qe_novelty_detection.ood_adapters import (
    svhn_test_loader,
)
from src.v1_mnist.component.utils.cnn_retraining import (
    load_model,
    network_input,
    resolve_device,
)
from src.v1_mnist.component.utils.frozen_split import load_train_val_images
from src.v1_mnist.component.utils.run_provenance import write_json
from src.v1_mnist.component.utils.som_io import sha256_file

log = logging.getLogger("v1_mnist.feature_layer_ablation")


def extract_layers(model: torch.nn.Module, loader: Any, layer_dims: Mapping[str, int],
                   device: torch.device) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Outputs of the modules in ``layer_dims`` (name: values per image) and the predictions, in image order."""
    modules = dict(model.named_modules())
    store: dict[str, list[np.ndarray]] = {name: [] for name in layer_dims}
    handles = [modules[name].register_forward_hook(
        lambda _m, _i, out, name=name: store[name].append(out.detach().flatten(1).cpu().numpy())) for name in layer_dims]
    preds: list[np.ndarray] = []
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                preds.append(model(batch[0].to(device)).argmax(1).cpu().numpy())
    finally:
        for h in handles:
            h.remove()
    feats = {name: np.concatenate(store[name]).astype(np.float32) for name in layer_dims}
    for name, x in feats.items():
        if x.shape[1] != layer_dims[name]:
            raise RuntimeError(f"{name}: expected {layer_dims[name]} numbers per image, got {x.shape[1]}.")
    return feats, np.concatenate(preds).astype(np.int64)


def check_reference(embeddings: np.ndarray, preds: np.ndarray, frozen: np.ndarray, frozen_preds: np.ndarray,
                    tolerance: float, split: str) -> float:
    """Largest |embedding - Phase 1 embedding|; stops if it is above ``tolerance`` or a prediction differs."""
    if embeddings.shape != frozen.shape:
        raise RuntimeError(f"{split}: embedding shape {embeddings.shape} differs from Phase 1 {frozen.shape}.")
    diff = float(np.max(np.abs(embeddings.astype(np.float64) - frozen.astype(np.float64))))
    if diff > tolerance:
        raise RuntimeError(f"{split}: the embeddings differ from Phase 1 by {diff:.2e} (allowed {tolerance:.0e}).")
    if not np.array_equal(preds, frozen_preds):
        raise RuntimeError(f"{split}: predictions differ from Phase 1.")
    return diff


def run_extraction(settings: AblationSettings) -> None:
    """Write the embeddings of both layers, or skip if the extraction record exists."""
    start_run(settings)
    if settings.extraction_path.is_file():
        log.info("Embeddings already extracted, skipped.")
        return
    check_frozen_files(settings)
    device = resolve_device(settings.device)
    state = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(state, settings.num_classes, device, model=settings.model)
    layer_dims = {layer: settings.model.model.layer_dims[layer] for layer in settings.layers}
    reference = settings.reference_layer
    difference_key = f"{reference}_max_abs_difference"
    train, val = load_train_val_images(settings.data_root, settings.embeddings_dir, settings.dataset)

    record: dict[str, Any] = {"layers": list(settings.layers), difference_key: {}}
    sources = {
        "train": DataLoader(TensorDataset(network_input(train.images)), batch_size=settings.batch_size),
        "val": DataLoader(TensorDataset(network_input(val.images)), batch_size=settings.batch_size),
        "svhn": svhn_test_loader(settings.svhn_file, settings.image_size, settings.batch_size,
                                 channels=settings.dataset.channels),
    }
    for split, loader in sources.items():
        feats, preds = extract_layers(model, loader, layer_dims, device)
        if split in ("train", "val"):
            frozen = np.load(settings.embeddings_dir / f"{split}_features.npy")
            frozen_preds = np.load(settings.embeddings_dir / f"{split}_preds.npy")
            record[difference_key][split] = check_reference(
                feats[reference], preds, frozen, frozen_preds, settings.reference_tolerance, split)
        for layer, x in feats.items():
            path = settings.embedding_path(layer, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, x)
            record[f"{layer}_{split}_sha256"] = sha256_file(path)
            record[f"{layer}_{split}_shape"] = list(x.shape)
        log.info("%s: %d images extracted.", split, len(preds))
    record["checkpoint_sha256"] = sha256_file(settings.checkpoint)
    write_json(settings.extraction_path, record)   # written last: marks the stage as done
    log.info("%s matches Phase 1 (largest difference %s).", reference, record[difference_key])
