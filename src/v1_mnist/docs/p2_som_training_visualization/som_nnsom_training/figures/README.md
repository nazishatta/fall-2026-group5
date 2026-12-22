# Grid comparison figure (`src/v1_mnist/docs/p2_som_training_visualization/som_nnsom_training/figures/`)

| File | What it is |
|---|---|
| `grid_comparison_results.pdf` | The chart of the pre-registered grid comparison on MNIST (10x10, 15x15 and 20x20): held-out AUROC for predicting the CNN's mistakes and the low-confidence images, and the 200 half-split differences between 20x20 and 15x15 |

It belongs to [`../GRID_COMPARISON_RESULTS.md`](../GRID_COMPARISON_RESULTS.md) (file 6 in the reading order of
[`../README.md`](../README.md)). It shows the original run of the comparison (20x20 minus 15x15: +0.001 AUROC). The
run was later repeated with the final code, with the same verdict (+0.002, inconclusive); that chart is in
`outputs/v1_mnist/lenet5/p2_som_training_visualization/grid_comparison/grid_comparison_g10_15_20_b10_r200/pdf/`.
