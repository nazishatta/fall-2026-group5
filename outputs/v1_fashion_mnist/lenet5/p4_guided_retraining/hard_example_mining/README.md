# `hard_example_mining` results (Fashion-MNIST)

| Run folder | What is inside |
|---|---|
| `hard_example_pools_som_15x15_nb11_ep250_s42/` | The SOM, random, max-softmax and hotspot pools (`results.json`, `tables/pool_summary.csv`, `tables/pool_by_class.csv`; per-image difficulty in `difficulty/`, DVC). The SOM pool holds 19,997 of the 49,000 training images. |
| `curriculum_comparison_som_15x15_nb11_ep250_s42/` | The curriculum arms (`standard`, `curriculum_som`, `curriculum_random`, `curriculum_msp`), 5 seeds each: `metrics/`, `tables/` (validation summary), `test_results.json` (the single test pass), `test_breakdown.json`; checkpoints, predictions, figures and logs in DVC. |
| `curriculum_order_exclusion_som_15x15_nb11_ep250_s42/` | Curriculum learning with order and exclusion apart: normal training, order only, exclusion only, and a random control for each, 5 seeds each, the same amount of training in every arm. Validation images only, **exploratory**: `results.json`, `tables/arms.csv`, `tables/comparisons.csv`, `metrics/`, and `checkpoints/`, `predictions/` (DVC). |
| `figures/curriculum_order_exclusion_som_15x15_nb11_ep250_s42/` | Its figure, validation accuracy by epoch (DVC) |

Statements C1 and C2: `src/v1_fashion_mnist/docs/p4_guided_retraining/RETRAINING_RESULTS.md`, section 2.

## Order and exclusion apart

Change in validation error after the last epoch, in percentage points (mean of 5 paired seeds; positive means more errors):

| Comparison | Difference | Interval |
|---|---|---|
| Order only minus normal training (main) | +0.37 | +0.08 to +0.65 (97.5%) |
| Exclusion only minus normal training (main) | +2.30 | +1.81 to +2.79 (97.5%) |
| Order only minus its random control | +0.01 | -0.64 to +0.66 (95%) |
| Exclusion only minus its random control | +1.33 | +0.86 to +1.80 (95%) |

Both raise the error, exclusion far more. Leaving out random images costs 0.97 points; leaving out the hard ones costs 1.33 points more. The small effect of the order is not specific to hard images. Rules: `src/v1_mnist/docs/p4_guided_retraining/hard_example_mining/CURRICULUM_ORDER_EXCLUSION_PROTOCOL.md`.

Git keeps the small `.json`/`.csv` results and the `.dvc` pointers; checkpoints, predictions, maps, embeddings, scores, figures and logs are kept with DVC (`dvc pull`). Results are never overwritten: a repeated step gets a new run ID.
