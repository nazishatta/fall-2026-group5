# Cross-fitted hotspot statistics (`outputs/v1_fashion_mnist/lenet5/p2_som_training_visualization/error_pattern_analysis/hotspot_cross_fitting/`)

Are the CNN's mistakes concentrated in the hotspot cells of the map? The Fashion-MNIST validation images are split once; hotspots chosen on one half are measured on the other, in both directions, so every image is measured exactly once. Rules: `src/v1_mnist/docs/p2_som_training_visualization/error_pattern_analysis/HOTSPOT_CROSS_FITTING_PROTOCOL.md`. Runner: `pipeline/p2_som_training_visualization/run_hotspot_cross_fitting.py`. Config: `configs/hotspot_cross_fitting.yaml`. **Exploratory** for Fashion-MNIST: its hotspot results were known before the rule was written.

Run folder `hotspot_cross_fitting_som_15x15/`:

| File | What it is |
|---|---|
| `results.json` | Settings, input fingerprints and all results, with the earlier 100-split numbers as a stability check |
| `tables/hotspot_concentration.csv` | One row per map and per k-means seed: the ratio, the two shares, their 95% intervals, chance and p |
| `tables/error_detection.csv` | AUROC of each error detector and its difference from the SOM cells, with 95% intervals |

Main results on the headline 15x15 map:

- **Hotspots hold.** The 11 hotspot cells (3.6% of the images) hold 13.8% of the mistakes: 3.8 times their fair share (95% interval 3.1 to 4.6, chance 1.0, p = 0.001). 121 of the 876 mistakes fall in them.
- **They hold on the other maps too:** 4.0 (3.3 to 4.8) on 20x20 and 3.9 (3.2 to 4.7) on 10x10. Verdict: holds.
- **k-means cells do the same:** 3.1 to 4.6 over its 10 seeds.
- **As an error detector the SOM is not the best.** AUROC: SOM cells 0.802 (0.782 to 0.823), k-means cells 0.805, kNN impurity 0.876, max-softmax 0.906. The SOM and k-means do not differ clearly; the other two are clearly better.

The intervals cover the choice of validation images only, not another trained network, SOM or split (protocol, section 7).
