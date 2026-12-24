# Curriculum learning, order and exclusion apart: protocol

Phase 4 (Guided Retraining), step: Hard Example Mining. Written 2026-12-22, before any run of these arms.
Commit this file before running them.

This protocol adds an experiment. `../RETRAINING_PROTOCOL.md`, `retraining.yaml` and the results of the
curriculum comparison are frozen and stay as they are.

## 1. Why a new experiment

The curriculum of the first comparison differs from standard training in three ways at once:

| What differs | MNIST | Fashion-MNIST |
|---|---|---|
| **Order:** hard images come in later | yes | yes |
| **Exclusion:** the schedule stops at 40% of the hard pool, so the hardest images are never used | 2,530 of 49,000 images | 11,998 of 49,000 images |
| **Amount of training:** fewer images are shown over the 20 epochs | 916,745 instead of 980,000 (6% fewer) | 680,045 instead of 980,000 (31% fewer) |

Its lower accuracy can therefore not be explained by any one of them.

**Questions.** With the same amount of training in every arm:
1. Does showing the hard images later change the error, when every image is used?
2. Does leaving the hardest images out change the error, when the order is normal?

## 2. Arms

Every arm shows exactly 49,000 images per epoch (the size of the training split), so every arm has the same
number of training steps.

| Arm | Images used | Order |
|---|---|---|
| `standard` | all | normal (random) |
| `order_only` | all | SOM pool images appear less often early and more often late |
| `exclusion_only` | all but the hardest 60% of the SOM pool | normal (random) |
| `order_only_random` | all | as `order_only`, for a random pool |
| `exclusion_only_random` | all but a random set of the same size | normal (random) |

The last two are controls: they show whether *hard* images matter, or whether delaying or removing any images
does the same. Both random sets are redrawn for every seed. They have the size and class mix of the set they stand in
for (the SOM pool; the images left out by `exclusion_only`). The class mix matters: hard images are not spread evenly over
the classes, so delaying or removing them also changes how often each class is shown. The controls change it in the same way.

**Order only.** The earlier schedule used 10, 20, 30 and 40% of the pool in the four blocks of 5 epochs, 25% on
average. Dividing each share by that average gives 0.4, 0.8, 1.2 and 1.6: how often a pool image is shown per
epoch, on average, in each block. The other images fill each epoch up to 49,000. The pool therefore grows at the same
relative pace as before, but **every training image is shown exactly 20 times**, as in standard training. No image
is locked at the start; hard ones are only shown less often. Inside the pool no further order is used.

**Exclusion only.** The images left out are the ones the earlier curriculum never reached: the last 60% of the pool in
its easiest-to-hardest order. They are left out of all 20 epochs. The kept images are shown in random order and
evenly, 21 or 22 times each on MNIST and 26 or 27 times on Fashion-MNIST, so that the number of training steps stays
the same.

Everything else is unchanged and read from `retraining.yaml`: the pools, the Phase 1 recipe (LeNet-5 from scratch,
20 epochs) and seeds 1 to 5, the same seeds in every arm.

## 3. Measures

- **Main measure:** the error on all 10,500 validation images **after the last epoch**. It does not depend on the
  SOM. The last epoch is used so that the validation images do not also choose the epoch they are measured on.
- **Second measures:** the error on the hotspot images (defined by the SOM, so it is not the main measure) and on all
  other images, after the last epoch; and the overall error at the best epoch, as a check that the choice of epoch
  does not decide the result.

## 4. Statistics and the rule, fixed in advance

The training seed is the unit. Each comparison is the difference between two arms trained with the same seed, with a
t-interval over the 5 seeds.

| Comparison | Role | Interval |
|---|---|---|
| `order_only` minus `standard` | **main** | 97.5% |
| `exclusion_only` minus `standard` | **main** | 97.5% |
| `order_only` minus `order_only_random` | secondary | 95% |
| `exclusion_only` minus `exclusion_only_random` | secondary | 95% |
| `order_only_random` minus `standard` | secondary | 95% |
| `exclusion_only_random` minus `standard` | secondary | 95% |

There are two main comparisons, so each gets half of the 5% error rate (Bonferroni). Secondary comparisons are not
corrected and are reported as such.

- The interval lies above zero: **higher error**. Below zero: **lower error**.
- It includes zero: **no clear effect**. This is not evidence that there is no effect.

How the main results will be read:

| Order only | Exclusion only | Reading |
|---|---|---|
| no clear effect | higher error | The earlier loss fits leaving the hardest images out, not their order |
| higher error | no clear effect | The earlier loss fits the order, not the images left out |
| higher error | higher error | Both contribute |
| no clear effect | no clear effect | Neither explains it alone; the smaller amount of training remains a possible cause |

A lower error in either column is reported as it is. A main effect is called specific to *hard* images only if the
comparison with its random control points the same way and its interval also excludes zero.

**What 5 seeds can show.** From the spread between seeds in the first comparison, the 97.5% interval is expected to
reach about 0.09 percentage points to each side on MNIST and 0.4 on Fashion-MNIST. Smaller effects can be missed.

## 5. Status

| Dataset and model | Status | Why |
|---|---|---|
| MNIST, Fashion-MNIST with LeNet-5 | Exploratory | The earlier curriculum results were known when these arms were designed, and the test split has been used |
| Any later dataset or model | Pre-specified, if this file is committed before its curriculum results are seen | |

The status is `run.status` in each `curriculum_order_exclusion.yaml` and is saved with the results.

## 6. Leakage control

- Only training images are trained on. Only validation images are used for measuring. **The test split is not read**;
  this step has no test stage.
- The 11 hotspots were chosen from validation errors, so the hotspot error on validation images is descriptive.
- Every run records the SHA-256 of this file and of its config. The summary stops if any run was made under a different
  version of either.
- A finished run is never overwritten. A change needs a new revision of this protocol and a new `run.revision`.

## 7. What each choice is based on

| Choice | Basis |
|---|---|
| Same number of training steps in every arm | Wu et al. (2021) hold the number of steps fixed across orderings and find that any small gain comes from the changing size of the training set, not from the order |
| Random controls | Wu et al. (2021) and Hacohen and Weinshall (2019) both include a random-order curriculum |
| Order without a growing training set | Our own design. In those papers the training set grows over time, which changes order and size together; here size must stay fixed |
| 0.4, 0.8, 1.2, 1.6 | The earlier schedule, rescaled to an average of 1. Not from a paper |
| Exclusion set | The images the earlier curriculum never used |
| 5 seeds | The project's minimum. Wu et al. (2021) use 3 per setting |
| Bonferroni for two main comparisons | Standard correction for multiple testing |
| Last epoch | Avoids choosing the epoch and measuring the result on the same images |

## 8. What this experiment cannot show

- Leaving images out means showing the others more often, because the number of training steps is fixed. Its random control
  has the same property.
- The learning rate falls after epoch 10, so images shown mostly late are learned at a lower rate. That is part of
  what "later" means here and is not separated.
- The intervals cover the training seed, not another choice of validation images, another SOM or another pool.
- The pool and its order come from one SOM.

## References

- Hacohen, G., and Weinshall, D. (2019). On the power of curriculum learning in training deep networks. *ICML*,
  PMLR 97.
- Wu, X., Dyer, E., and Neyshabur, B. (2021). When do curricula work? *ICLR*.
