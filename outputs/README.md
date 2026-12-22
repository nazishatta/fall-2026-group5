# Outputs (`outputs/`)

Results written by the code, one folder per dataset version, and inside it one folder per model:

```
outputs/<study>/<model>/<phase>/<step>/...
outputs/v1_mnist/lenet5/p2_som_training_visualization/cluster_analysis/...
```

The study, phase and step names match the code folders in `src/`. The model name is `model.short_name` in the study's `base.yaml`; how configs name these paths is explained in [`src/v1_mnist/component/configs/README.md`](../src/v1_mnist/component/configs/README.md).

| Folder | What is inside |
|---|---|
| [`v1_mnist/`](v1_mnist/README.md) | Every result of the MNIST study, by model, phase and step |
| [`v1_fashion_mnist/`](v1_fashion_mnist/README.md) | Every result of the Fashion-MNIST study, in the same model, phase and step folders |

Git keeps only the small files here (`.json`, `.csv`, `.dvc` pointers and READMEs). Larger files are downloaded with `dvc pull`; figures are made again by the pipeline. The rules are in the root `.gitignore`, and `src/v1_mnist/tests/test_repository_rules.py` checks them.
