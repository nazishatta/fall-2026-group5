# Fashion-MNIST results

Results of the Fashion-MNIST runs, in the same model, phase and step folders as `outputs/v1_mnist/` (the model folder is `lenet5/`). Git keeps only small `.json`/`.csv` results, `.dvc` pointers and READMEs; large files (networks, maps, embeddings, score arrays, figures) are kept with DVC (S3): run `dvc pull` to get them. Protocols, one per phase: `src/v1_fashion_mnist/docs/`.

| Folder | Phase | Status |
|---|---|---|
| [`lenet5/p1_model_training_baseline/`](lenet5/p1_model_training_baseline/) | 1: data split and the LeNet-5 baseline | run |
| [`lenet5/p2_som_training_visualization/`](lenet5/p2_som_training_visualization/) | 2: SOM training, clusters and error patterns | run |
| [`lenet5/p3_novelty_detection/`](lenet5/p3_novelty_detection/README.md) | 3: novelty detection (SVHN and held-out classes) | run |
| [`lenet5/p4_guided_retraining/`](lenet5/p4_guided_retraining/README.md) | 4: SOM-guided retraining | run |
