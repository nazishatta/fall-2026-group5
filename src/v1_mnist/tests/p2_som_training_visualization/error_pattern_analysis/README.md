# Tests: error pattern analysis (`src/v1_mnist/tests/p2_som_training_visualization/error_pattern_analysis/`)

Tests for the code in `component/p2_som_training_visualization/error_pattern_analysis/`. Run them with `python -m pytest src/v1_mnist/tests/p2_som_training_visualization/error_pattern_analysis -q` from the code root.

## Folders

| Folder | What is inside |
|---|---|
| [`baselines/`](baselines/README.md) | Tests for the code in `component/p2_som_training_visualization/error_pattern_analysis/baselines/`. |
| [`cross_fitting/`](cross_fitting/README.md) | Tests for the code in `component/p2_som_training_visualization/error_pattern_analysis/cross_fitting/`. |

## Files

| File | What it is |
|---|---|
| `test_error_metrics.py` | Error Pattern Analysis: support-aware error-rate helpers. |
| `test_frozen_settings.py` | The analysis settings fixed in advance keep their values in every SOM config. |
| `test_hotspot_rule.py` | Error Pattern Analysis: the project's one hotspot rule (utils/hotspots.py). |
