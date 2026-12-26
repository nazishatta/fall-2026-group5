# `held_out_class_novelty` (Fashion-MNIST)

The code for this step is shared by both datasets and lives in [`src/v1_mnist/component/p3_novelty_detection/held_out_class_novelty/`](../../../../v1_mnist/component/p3_novelty_detection/held_out_class_novelty/).
Fashion-MNIST runs it with the settings in [`../../configs/`](../../configs/), so nothing is copied here.

The current V6 near-novelty design uses two class-disjoint assignments, each with 3 known and 2 unknown classes and separately trained CNNs and SOMs. Mean AUROC is 0.6825 for QE, 0.6902 for max-softmax and 0.7324 for kNN. H1, H2 and all H3 comparisons are inconclusive; H4 has the opposite verdict. The historical five-split results remain preserved. Its results go to `outputs/v1_fashion_mnist/lenet5/p3_novelty_detection/held_out_class_novelty/`.

V6 uses 2,000 paired class-stratified bootstrap resamples. Intervals are conditional on the fixed assignments and fitted models. The evaluation is exploratory and does not use the project test split.
