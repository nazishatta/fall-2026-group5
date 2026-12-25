# `held_out_class_novelty` results (Fashion-MNIST)

Historical five-split design: for each of 5 class splits a LeNet-5 and a SOM were trained on 6 classes; the other 4 classes are the new ones. The splits are MNIST's class numbers (drawn with seed 2026): [0, 1, 5, 6], [2, 3, 5, 8], [1, 5, 6, 7], [2, 5, 6, 8], [0, 4, 5, 8]. Code: `src/v1_mnist/component/p3_novelty_detection/held_out_class_novelty/`. Protocol: `src/v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL.md`, with Fashion-MNIST classes (Fashion-MNIST Phase 3 protocol, section 4).

Run folder `held_out_class_novelty_lenet5_som15x15_nb11_ep250_s42/`:

| Path | What is inside |
|---|---|
| `results.json` | The verdicts H1 to H4 across the 5 splits (QE against each other detector, with t-intervals) |
| `tables/split_scores.csv` | AUROC of every detector in every split |
| `tables/qe_minus_scores.csv` | QE minus each detector, per split, with intervals |
| `splits/split<k>/` | One split: `metrics.json`; the network, map, embeddings and scores (DVC) |
| `metadata/inputs.json` | The inputs and their SHA-256 fingerprints, including the config's |
| `logs/` (+ `logs.dvc`) | Run logs (DVC) |

Historical result: mean AUROC QE 0.794, max-softmax 0.749, energy 0.783, Mahalanobis 0.822, nearest neighbours 0.842. QE beats max-softmax in every split (H2 shown); nearest neighbours beat QE in every split. Note: some keys in `results.json` carry the MNIST code's names (`mnist_test_read`, `..._digits`); in this run they refer to the Fashion-MNIST test split and classes (`src/v1_fashion_mnist/docs/DEVIATIONS.md`).


## Current results: class-disjoint V6

Run: [`held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6`](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/results.json).

| Assignment | Known classes | Unknown classes |
|---|---|---|
| 1 | 0, 1, 9 | 6, 8 |
| 2 | 2, 3, 5 | 4, 7 |

| Detector | Mean AUROC |
|---|---:|
| QE | 0.6825 |
| Max-softmax | 0.6902 |
| Energy | 0.6813 |
| Mahalanobis | 0.6964 |
| kNN | 0.7324 |
| Embedding length | 0.6758 |

H1, H2 and all H3 comparisons are inconclusive; H4 has the opposite verdict. QE AUROC is 0.8713 and 0.4938 across the two assignments. Inconclusive does not establish equivalence or noninferiority.

kNN has the highest mean AUROC. The 95% paired class-stratified bootstrap intervals use 2,000 resamples and are conditional on the fixed assignments and fitted models. They do not quantify uncertainty across new class assignments or training seeds. The reduced known-class counts limit historical comparability. The revision is exploratory.

### Leakage control

Training, validation selection and validation evaluation samples are separate. Unknown classes are excluded from training and selection. The project test split was not used.

### Result files

- [Results and verdicts](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/results.json)
- [Split scores](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/tables/split_scores.csv)
- [Paired comparisons](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/tables/qe_minus_scores.csv)
- [Input fingerprints](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/metadata/inputs.json)
- [Completion record](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/run_complete.json)

Historical results remain unchanged. Large artifacts are tracked with DVC and shared through Google Drive; S3 synchronization is pending.
