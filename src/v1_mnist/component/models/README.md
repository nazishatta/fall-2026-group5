# Models (`src/v1_mnist/component/models/`)

The image models the pipeline can run. Every step asks the model named in the config the same four questions, so no step needs to know which model it is running.

| Question | Where it is answered | LeNet-5's answer |
|---|---|---|
| How is the network built, and its pretrained weights loaded? | `build_network` | From random weights; there are no pretrained weights |
| How are its images prepared? | `prepare_images`, with `model.input` in the config | 1 channel, 28 x 28, pixels in 0..1 |
| Which layer gives the embedding? | `embedding_layer`, `layer_dims` | `fc2`, before its ReLU: 84 values |
| How do the class scores follow from the embedding? | `head` | ReLU, then `fc3` |

## Files

| File | What it is |
|---|---|
| `interface.py` | The four questions (`ImageModel`), the input settings (`InputSpec`), and both joined for one config (`ModelSetup`). |
| `registry.py` | The list of models (`MODELS`), and `model_setup(config)`, which finds the one a config names. |
| `image_input.py` | Changes a batch to the channels, size and pixel values the network expects. |
| `lenet5.py` | The answers for LeNet-5. The network itself is in `p1_model_training_baseline/cnn_baseline_training/lenet5.py`. |

## How a step uses it

```python
setup = model_setup(config)                                     # the model and input settings of the config
network = setup.build(num_classes)                              # a new network, or:
network = setup.load(saved_state, num_classes, device)          # one with saved weights
features, _, _ = FeatureExtractor(network, setup.embedding_layer).extract(loader, device)
scores = setup.scores_from_embeddings(network, features)        # the network's class scores (logits)
```

Give the network plain images with pixels in 0..1. It prepares each batch itself, just before its first layer. Large images are therefore never held in memory for the whole dataset, and figures and augmentation keep working on the plain images. A batch that already fits is not touched.

## Adding a model

1. Write `<model>.py` here with a subclass of `ImageModel`.
2. Add it to `MODELS` in `registry.py`.
3. Name it in a `base.yaml`: `model.architecture`, `short_name`, `feature_layer`, `feature_dim`, `pretrained` and `input`. The layer and its size must agree with the model's file; the code checks this.

`unnamed_model_setup` in `registry.py` is temporary. It gives LeNet-5 to the one phase that does not pass its config's model yet (Phase 3), and is deleted when it does, together with `load_model` in `utils/cnn_retraining.py` and `relu_logits` in Phase 4's `scoring.py`.
