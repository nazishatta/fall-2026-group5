# Curriculum learning, order and exclusion apart (`src/v1_mnist/component/p4_guided_retraining/hard_example_mining/order_and_exclusion/`)

The first curriculum comparison changed the order of the images, left the hardest ones out and trained on fewer images, all at once. Here each arm changes one thing, and every arm shows the same number of images per epoch. Rules, fixed before running: `docs/p4_guided_retraining/hard_example_mining/CURRICULUM_ORDER_EXCLUSION_PROTOCOL.md`.

| File | What it does |
|---|---|
| `settings.py` | Reads `curriculum_order_exclusion.yaml` (arms, comparisons) and the retraining config it points to (pools, recipe, seeds, schedule) |
| `epoch_plans.py` | Which images each epoch shows, for order only and for exclusion only |
| `arms.py` | Builds the five arms: standard, order only, exclusion only, and a random control for each |
| `analysis.py` | Error measures after the last epoch, and paired differences with intervals over the training seeds |
| `stage.py` | Trains the arms, compares them, and saves the tables, the figure and `results.json` |

Run it with `src/v1_mnist/component/pipeline/p4_guided_retraining/run_curriculum_order_exclusion.py --stage train`, then `--stage summary` (config: `curriculum_order_exclusion.yaml` of the study). It needs the hard example pools. Training and validation images only.
Results go to `outputs/<study>/<model>/p4_guided_retraining/hard_example_mining/<run_id>/`: `results.json`, `tables/`, `metrics/` (one record per run), and `checkpoints/`, `predictions/` (DVC). The figure goes to `figures/<run_id>/pdf/` beside the run folders (DVC).
