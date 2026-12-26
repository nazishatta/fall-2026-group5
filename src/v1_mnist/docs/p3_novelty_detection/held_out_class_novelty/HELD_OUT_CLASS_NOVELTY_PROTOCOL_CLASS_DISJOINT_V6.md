# Protocol: novelty detection on held-out classes (Phase 3, near novelty)

Status: **Exploratory. Revision class_disjoint_v6. Protocol documentation revised on 2026-12-24 after the initial MNIST run and before the planned MNIST and Fashion-MNIST runs.** Commit this protocol and both datasets' held_out_class_novelty.yaml configurations before running. Each run records the SHA-256 of this protocol and its dataset-specific configuration. Every later call stops if either has changed.

## 1. Why this exists

SVHN represents far novelty because its images differ in source,
colour and style. Held-out-class evaluation instead examines near novelty,
where known and novel images come from the same dataset but belong to
different classes. This is the open-set recognition setting
(Scheirer et al.; Neal et al.).

Questions:

1. **Does the SOM's quantization error (QE) flag images of classes the network never saw?**
2. **Does it do better than the network's own confidence (max-softmax)**, which is the strong baseline in
   open-set recognition (Vaze et al.)? And how does it compare with energy, Mahalanobis and plain
   nearest-neighbour distance?
3. **Control:** is the separation explained by embedding length, as for SVHN?

## 2. Class splits (fixed now)

Two mutually class-disjoint splits are generated using NumPy
default_rng with generation seed 2026. Each split contains three
known and two unknown classes. The same assignments apply to
MNIST and Fashion-MNIST.

| Split | Known classes | Unknown classes |
|---|---|---|
| 1 | 0, 1, 9 | 6, 8 |
| 2 | 2, 3, 5 | 4, 7 |

Every class belongs to exactly one split. No class or sample ID
may recur across splits. The code regenerates the assignments
and rejects configurations that differ.

## 3. Data

For each dataset and split:

- Training uses frozen training images from the three known
  classes only, with labels renumbered from 0 to 2.
- Frozen validation images are restricted to the five assigned
  classes and partitioned into stratified 50 percent selection
  and 50 percent evaluation subsets using partition seed 2027.
- Only known-class selection images are used to choose the
  best network epoch by accuracy.
- Known-class evaluation images are normal observations.
  Unknown-class evaluation images are novel observations.
- Unknown-class selection images are excluded.
- Training, selection and evaluation sample IDs are disjoint.
- Images are retrieved using frozen sample IDs saved by Phase 1. The project test partition is not used.

## 4. Networks and maps (no tuning)

- **Network:** LeNet-5 with 3 outputs, trained from scratch with the Phase 1 recipe
  (`configs/cnn_baseline.yaml`: Adam, learning rate 0.001, weight decay 0.0001, StepLR 10/0.1,
  20 epochs, batch 64), training seed 42, best epoch by accuracy on known-class selection images
  (`utils/cnn_retraining.py`, unchanged recipe).
- **Embeddings:** the `fc2` layer (84 numbers), as in Phase 1.
- **Map:** a 15x15 SOM with the Phase 2 recipe (`configs/som.yaml`: neighbourhood 11, 250 epochs,
  250 steps, seed 42), trained on the training embeddings, with the MinMax scaler to [-1, 1] fitted on
  the training embeddings (as in the SOM re-analysis).
- Nothing is tuned in this step. One network and one map per split.

## 5. Scores (a higher score means "more novel")

Anything fitted is fitted on the split's **training** embeddings only.

| ID | Score | Definition |
|---|---|---|
| S1 | SOM quantization error (QE) | distance from the scaled embedding to its best-matching neuron |
| S2 | max-softmax | 1 minus the largest softmax probability (Hendrycks and Gimpel) |
| S3 | energy | minus log-sum-exp of the logits, temperature 1 (Liu et al.) |
| S4 | Mahalanobis | smallest squared Mahalanobis distance to the known-class means, one shared Ledoit-Wolf covariance (Lee et al.; Ledoit and Wolf), as in Phase 3 |
| S5 | nearest-neighbour distance | mean Euclidean distance to the 5 nearest training embeddings (Sun et al.), as in Phase 3 |
| D1 | embedding length (diagnostic only) | minus the L2 norm of the `fc2` embedding; reported to check the length effect, not compared as a detector |

S1 to S4 and D1 use the functions of the novelty-after-retraining step (`novelty_after_retraining/scoring.py`),
which call Phase 3's functions unchanged; S5 uses Phase 3's `knn_baseline.py`.

## 6. Measures

Per split and score: AUROC (unknown classes as the positive class), AUPR-out and FPR at 95% TPR (Phase 3's
`ood_metrics.py`), with a binary known/unknown stratified bootstrap 95% interval for the AUROC (2,000 resamples, seed 42).
Within a split, the difference between S1 and each other score uses Phase 3's paired bootstrap over images.
For aggregate comparisons, use 2,000 paired class-stratified bootstrap resamples per split with seed 42 and separate random streams. Use identical sampled observations across detectors. Average the two split-specific AUROC differences within each replicate. Report two-sided 95% percentile intervals, observed mean differences and sample standard deviations.

For S1 to S4 also the detection and false-alarm rates at the 95th percentile of the training scores
(reported, not judged).

**Control (null).** Per split, the S1 AUROC with the normal/novel labels shuffled 1,000 times (seed 42),
Phase 3's `permutation_auroc_null`. It should sit near 0.5.

**Where the novel images land (descriptive).** Per split, the number of map cells that together hold 90%
of the novel images, and the same for the normal images.

**Length check (descriptive).** D1's AUROC and the Spearman correlation between QE and embedding length.

## 7. Statements (fixed now)

Aggregate comparisons use the paired bootstrap intervals defined in Section 6. Each statement has three possible outcomes:
shown, opposite shown, or inconclusive (Walker and Nowacki). The margin of 0.01 AUROC is the project's
"competitive" margin (`reports/Proposal.md`, RQ4), fixed on 2026-11-10, before this step existed.

| Statement | Shown if | Opposite shown if |
|---|---|---|
| H1: the SOM detects held-out classes | both S1 AUROC lower bounds exceed 0.5 | both S1 AUROC upper bounds are below 0.5 |
| **H2 (primary): the SOM is better than max-softmax** | S1 minus S2: lower end of the interval above 0 | upper end below 0 (max-softmax better) |
| H3: the SOM is not worse than max-softmax, energy or Mahalanobis by more than 0.01 | for each of S2, S3, S4 separately: S1 minus that score, lower end above -0.01 | upper end below -0.01 |
| H4: the map adds to plain nearest-neighbour distance | S1 minus S5: lower end above 0 | upper end below 0 |

Otherwise, the corresponding statement is inconclusive.

H2 is the primary statement; H1, H3 and H4 are secondary and are reported without correction for
multiple comparisons. A statement that is not met is a result and is reported as it is.

Also reported, not judged: per split, whether S1 is "competitive" by the RQ4 rule (lower end of the
paired bootstrap interval of S1 minus the best of S2 to S4 above -0.01); the network's closed-set
accuracy on known classes (Vaze et al. link open-set performance to closed-set accuracy).

## 8. Limitations

- Exploratory evaluation on MNIST and Fashion-MNIST, using LeNet-5 only.
- Two fixed class-disjoint splits per dataset, with one CNN and SOM seed per split.
- Confidence intervals are conditional on fixed class assignments and fitted models.
- Uncertainty across new class assignments or retraining seeds is not quantified.
- Results describe these two splits only, not random draws from a class population.
- Smaller known-class sets change training sample availability and task difficulty.
- Historical and revised results are not directly comparable as an isolated statistical-method change.
- Class assignments are not published benchmark split files.

## 9. Leakage control

- Use only frozen training and validation partitions.
- Exclude unknown classes from training and model selection.
- Keep training, selection and evaluation sample IDs disjoint.
- Fit detector parameters and thresholds on training data only.
- Reject overlapping saved sample IDs and incorrect evaluation class assignments.
- Do not use test-partition observations for training, selection or evaluation.
- Fix all settings before execution.

## 10. Runs and records

- Revision: class_disjoint_v6 for both datasets.
- Run ID: held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6.
- Retain run-ID preflight and SHA-256 provenance checks.
- Never overwrite existing runs.
- Commit the protocol and configurations before execution.
- Per split, retain checkpoints, embeddings, SOMs and score arrays outside Git.
- Write metrics.json last for each split.
- Generate results.json and tables after both splits are complete.
- Commit small result files and DVC metadata.
- Transfer large artifacts through Google Drive while AWS is unavailable.
- Revised results: [TBD].

## 11. References

- Hendrycks, D., and Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
- Ledoit, O., and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365-411.
- Lee, K., Lee, K., Lee, H., and Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *NeurIPS*.
- Liu, W., Wang, X., Owens, J., and Li, Y. (2020). Energy-based out-of-distribution detection. *NeurIPS*.
- Neal, L., Olson, M., Fern, X., Wong, W.-K., and Li, F. (2018). Open set learning with counterfactual images. *ECCV*, 613-628.
- Scheirer, W. J., de Rezende Rocha, A., Sapkota, A., and Boult, T. E. (2013). Toward open set recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 35(7), 1757-1772.
- Sun, Y., Ming, Y., Zhu, X., and Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. *ICML*.
- Vaze, S., Han, K., Vedaldi, A., and Zisserman, A. (2022). Open-set recognition: A good closed-set classifier is all you need? *ICLR*.
- Walker, E., and Nowacki, A. S. (2011). Understanding equivalence and noninferiority testing. *Journal of General Internal Medicine* 26(2), 192-196.
