# Cross-fitted hotspot statistics: protocol

Phase 2 (SOM Training & Visualization), step: Error Pattern Analysis. Written 2026-12-21, before any result of
this procedure was computed on real mistakes. Commit this file before running it.

This is a new revision of the hotspot test in `ERROR_PATTERN_ROBUSTNESS_CRITERIA.md` (section 3, Claim A). That
file is not edited and its results stay as they are. The hotspot rule (`HOTSPOT_RULE.md`), the overlap-region test
(Claim B, which uses no split) and the minimum of 20 mistakes do not change.

## 1. Why a new revision

The earlier test splits the validation images into two halves 100 times and uses each split in both directions,
which gives 200 ratios. All 200 come from the same images and the same mistakes, so they are not 200 separate
pieces of evidence. Two parts of that test are affected differently:

- **The p-value stays valid.** The shuffled-label baseline goes through the same 100 splits.
- **The 2.5th to 97.5th percentile of the 200 ratios is not a confidence interval.** It shows how much the ratio
  moves between splits of the same images, yet the pass rule used it. The AUROC ranges of the SOM and k-means
  cells in the error-pattern baselines have the same weakness.

That repeated random splits are dependent, and that treating them as independent gives wrong uncertainty, is well
known (Dietterich, 1998; Nadeau and Bengio, 2003).

## 2. The procedure

Validation split only. The test split is not read.

1. Split the validation images **once** into two halves with equal shares of the mistakes (split seed 20261221).
2. On each half, choose the hotspot cells with the unchanged rule: top k = max(5, 5% of cells) by Wilson lower bound.
3. Measure each half with the hotspots chosen on the **other** half. Every image is measured exactly once, by cells
   chosen without it.
4. **Ratio** = the hotspots' share of all mistakes / their share of all images, over both halves together.

Swapping the two halves so that all data are used is called cross-fitting (Chernozhukov et al., 2018).

## 3. The interval

For each measured half, its images are resampled with replacement 5,000 times (seed 2026) with the chosen cells
fixed, and the 2.5th and 97.5th percentiles are taken. The **95% interval is the average of the two halves' lower
ends and of their upper ends.**

Why not one interval from both halves together: the halves are not fully independent, because a cell that is
unlucky in both halves is chosen in both. This was found on **made-up data**, before any real result was computed.
On nine made-up maps, one joint interval held the true ratio only 82% to 95% of the time. Averaging the ends held it
94% to 99% of the time on the six maps with about 90 mistakes or more. It is therefore usually a little wider than
needed. With about 50 mistakes and weak concentration it fell to 84%, so an interval based on so few mistakes must be
reported with that warning. `test_statistics.py` repeats the check.

## 4. When the finding holds

Mistakes are concentrated in hotspots on a map if **both** are true:

- the ratio beats the shuffled-label baseline: the whole procedure repeated on 1,000 shuffles, one-sided p < 0.05;
- the lower end of the 95% interval is above 1.

With fewer than 20 mistakes the finding is reported as not testable.

## 5. Maps and verdict

The headline map is judged first, then the 10x10 and 20x20 robustness maps, all on the same halves:
**holds** (all robustness maps agree), **holds in part**, **does not hold**, or **not testable**.

## 6. Error detectors

On the same two halves, the AUROC for telling mistakes from correct predictions is computed for the SOM cells, the
k-means cells (mean over the 10 saved seeds), kNN impurity and max-softmax. Cell scores are the error rate of the
cell in the other half. The AUROC is computed inside each half and averaged. The interval of each AUROC, and of its
difference from the SOM cells, is made as in section 3, on the same resampled images for every method. These numbers
are reported; they have no pass rule. The k-means cells also get the ratio of section 2, one per seed.

## 7. What the interval does not cover

It covers the choice of validation images. It does not cover:

- **another trained network or SOM.** The training seed is the unit for that: Phase 2 is to be repeated on 5 training
  seeds per model, with an interval over the seeds. Those results are `[TBD]`;
- **another random split.** Only one split is used. The earlier 100-split numbers are shown beside the new ones as
  a stability check, not as an interval.

## 8. Status of each dataset

| Dataset | Status | Why |
|---|---|---|
| MNIST, Fashion-MNIST | Exploratory | Their hotspot results were known before this rule was written |
| Any later dataset or model | Pre-specified, if this file is committed before its hotspot results are seen | |

The status is `run.status` in each `hotspot_cross_fitting.yaml` and is saved with the results. Whatever the new
interval shows is reported, also if a finding that held before no longer holds.

## 9. Leakage control

- The code was tried on real MNIST files only with the mistakes **shuffled across images**, so no real result was seen.
- The split seed was fixed before any run and is not changed afterwards.
- The map, the embeddings and the k-means cells are frozen; their SHA-256 values are checked or recorded.
- A finished run is never overwritten. A change needs a new revision of this protocol and a new `run.revision`.

## 10. The grid-size comparison

`grid_comparison` also uses repeated half-splits. It was pre-registered, so its rules and results are unchanged. That
its interval comes from repeated splits of the same images is stated as a limitation.

## References

- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning
  algorithms. *Neural Computation*, 10(7).
- Nadeau, C., and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52.
- Chernozhukov, V., et al. (2018). Double/debiased machine learning for treatment and structural parameters.
  *The Econometrics Journal*, 21(1).
