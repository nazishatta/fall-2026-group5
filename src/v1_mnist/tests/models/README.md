# Tests: models (`src/v1_mnist/tests/models/`)

Tests for the code in `component/models/`. Run them with `python -m pytest src/v1_mnist/tests/models -q` from the code root.

## Files

| File | What it is |
|---|---|
| `test_any_model_runs.py` | A small made-up model, nothing like LeNet-5, is trained and its embeddings extracted by the Phase 1 code and the shared trainer. |
| `test_image_input.py` | Preparing a batch: channels, size, normalisation, and no change when the batch already fits. |
| `test_lenet5_model.py` | LeNet-5 through the interface is the same network as before: weights, scores and saved checkpoints. |
| `tiny_model.py` | The made-up model that the tests use. |
| `test_registry.py` | The model and its input come from the config, and wrong or contradicting settings are refused. |
