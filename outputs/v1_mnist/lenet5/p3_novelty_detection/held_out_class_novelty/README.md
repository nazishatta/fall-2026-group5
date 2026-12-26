# Held-out-digit novelty results (`outputs/v1_mnist/lenet5/p3_novelty_detection/held_out_class_novelty/`)

Historical five-split design: for each of 5 class splits a CNN and a SOM were trained on 6 digits; the other 4 digits are the new classes. Code: `src/v1_mnist/component/p3_novelty_detection/held_out_class_novelty/`. Protocol: `src/v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL.md`.

Run folder `held_out_class_novelty_lenet5_som15x15_nb11_ep250_s42/`:

| Path | What is inside |
|---|---|
| `results.json` | The verdicts across the 5 splits (QE against each other detector, with t-intervals) |
| `tables/split_scores.csv` | AUROC of every detector in every split |
| `tables/qe_minus_scores.csv` | QE minus each detector, per split and on average |
| `splits/split<k>/` | One split: its digits, metrics and run records (the trained networks and SOMs are kept with DVC) |
| `metadata/inputs.json` | The inputs and their SHA-256 fingerprints |

Historical result: mean AUROC QE 0.912, max-softmax 0.944, energy 0.927, Mahalanobis 0.927, kNN 0.966. kNN beats QE in every split; QE against max-softmax is inconclusive.


## Current results: class-disjoint V6

Run: [`held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6`](held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6/results.json).

| Assignment | Known classes | Unknown classes |
|---|---|---|
| 1 | 0, 1, 9 | 6, 8 |
| 2 | 2, 3, 5 | 4, 7 |

| Detector | Mean AUROC |
|---|---:|
| QE | 0.8846 |
| Max-softmax | 0.9600 |
| Energy | 0.9652 |
| Mahalanobis | 0.9599 |
| kNN | 0.9693 |
| Embedding length | 0.9184 |

H1 is shown; H2, all H3 comparisons and H4 have opposite verdicts. QE AUROC is 0.8902 and 0.8790 across the two assignments.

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
