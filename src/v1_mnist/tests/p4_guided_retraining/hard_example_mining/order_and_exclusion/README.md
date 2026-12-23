# Tests: curriculum learning, order and exclusion apart (`src/v1_mnist/tests/p4_guided_retraining/hard_example_mining/order_and_exclusion/`)

Tests for the code in `component/p4_guided_retraining/hard_example_mining/order_and_exclusion/`. Run them with `python -m pytest src/v1_mnist/tests/p4_guided_retraining/hard_example_mining/order_and_exclusion -q` from the code root.

| File | What it is |
|---|---|
| `test_epoch_plans.py` | Order only shows every image equally often, exclusion only leaves the same images out throughout, and every epoch has the same size, with the real pool sizes of both datasets. |
| `test_settings_and_analysis.py` | Every study's config has the protocol's arms and comparisons; the t-interval, its reading and the pairing by seed. |
| `test_arms_and_stage.py` | The arms and their random controls on made-up data, and the whole step: train, continue, compare, never overwrite, stop if the rules changed. |
