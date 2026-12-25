# Cross-fitted hotspot statistics (`src/v1_mnist/component/p2_som_training_visualization/error_pattern_analysis/cross_fitting/`)

Are the CNN's mistakes concentrated in the SOM's hotspot cells, with an honest interval? The validation images are split once; hotspots chosen on one half are measured on the other, in both directions, so every image is measured exactly once. The same halves score the error detectors.
Rules: `src/v1_mnist/docs/p2_som_training_visualization/error_pattern_analysis/HOTSPOT_CROSS_FITTING_PROTOCOL.md`.

| File | Responsibility |
|---|---|
| `settings.py` | Reads this run's config and the baseline and SOM configs it points to |
| `statistics.py` | The split, the ratio, its interval, the shuffled-label baseline, and the detectors' AUROC |
| `verdict.py` | The pass rule and the robustness verdict |
| `stage.py` | Checks the frozen inputs, analyses every map, and writes the results and tables |

Run it with `src/v1_mnist/component/pipeline/p2_som_training_visualization/run_hotspot_cross_fitting.py` (config: `hotspot_cross_fitting.yaml` of the study). It needs the finished error pattern analysis and the error-pattern baseline run.
Results go to `outputs/<study>/<model>/p2_som_training_visualization/error_pattern_analysis/hotspot_cross_fitting/<run_id>/`: `results.json`, `tables/hotspot_concentration.csv` and `tables/error_detection.csv`.
