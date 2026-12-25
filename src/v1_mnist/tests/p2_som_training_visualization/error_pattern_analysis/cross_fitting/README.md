# Tests: cross-fitting (`src/v1_mnist/tests/p2_som_training_visualization/error_pattern_analysis/cross_fitting/`)

Tests for the code in `component/p2_som_training_visualization/error_pattern_analysis/cross_fitting/`. Run them with `python -m pytest src/v1_mnist/tests/p2_som_training_visualization/error_pattern_analysis/cross_fitting -q` from the code root.

## Files

| File | What it is |
|---|---|
| `test_statistics.py` | Each image is measured once by hotspots chosen without it; the interval holds the true ratio of made-up maps as often as it should; the AUROC matches scikit-learn. |
| `test_settings_and_verdict.py` | Every study uses the settings fixed in the protocol, and the pass rule needs both conditions. |
