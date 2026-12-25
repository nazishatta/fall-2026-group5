# Hard example mining results (`outputs/v1_mnist/lenet5/p4_guided_retraining/hard_example_mining/`)

Results of Phase 4, Hard Example Mining (code: `src/v1_mnist/component/p4_guided_retraining/hard_example_mining/`).

| Run folder | What is inside |
|---|---|
| `hard_example_pools_som_15x15_nb11_ep250_s42_v2/` | Which training images are hard (in a hotspot, in a low-purity neuron, or far from their neuron), and the equal-size SOM, max-softmax and random pools: `results.json`, `tables/pool_summary.csv`, `tables/pool_by_class.csv`, `difficulty/train_difficulty.csv` (DVC) |
| `curriculum_comparison_som_15x15_nb11_ep250_s42_v2/` | Standard training against curricula that let the hard images in slowly (SOM, max-softmax and random pools), 5 seeds each: `test_results.json`, `test_breakdown.json`, `metrics/`, `tables/`, and `checkpoints/`, `predictions/`, `figures/` (DVC) |
| `curriculum_order_exclusion_som_15x15_nb11_ep250_s42_v2/` | Curriculum learning with order and exclusion apart: normal training, order only, exclusion only, and a random control for each, 5 seeds each, the same amount of training in every arm. Validation images only, **exploratory**: `results.json`, `tables/arms.csv`, `tables/comparisons.csv`, `metrics/`, and `checkpoints/`, `predictions/` (DVC). |
| `figures/curriculum_order_exclusion_som_15x15_nb11_ep250_s42_v2/` | Its figure, validation accuracy by epoch (DVC) |

Main result: the curricula made the CNN worse, not better. The follow-up below shows why.

## Order and exclusion apart

Change in validation error after the last epoch, in percentage points (mean of 5 paired seeds; positive means more errors):

| Comparison | Difference | Interval |
|---|---|---|
| Order only minus normal training (main) | +0.02 | -0.07 to +0.11 (97.5%) |
| Exclusion only minus normal training (main) | +0.51 | +0.37 to +0.64 (97.5%) |
| Order only minus its random control | +0.01 | -0.09 to +0.11 (95%) |
| Exclusion only minus its random control | +0.50 | +0.35 to +0.65 (95%) |

The loss fits leaving the hardest images out, not their order: order alone has no clear effect. Leaving out random images instead has no clear effect either (+0.01), so it matters that the images are hard. Rules: `src/v1_mnist/docs/p4_guided_retraining/hard_example_mining/CURRICULUM_ORDER_EXCLUSION_PROTOCOL.md`.
