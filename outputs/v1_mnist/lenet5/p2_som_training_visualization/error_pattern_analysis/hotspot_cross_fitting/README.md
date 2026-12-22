# Cross-fitted hotspot statistics (`outputs/v1_mnist/lenet5/p2_som_training_visualization/error_pattern_analysis/hotspot_cross_fitting/`)

Are the CNN's mistakes concentrated in the hotspot cells of the map? The MNIST validation images are split once; hotspots chosen on one half are measured on the other, in both directions, so every image is measured exactly once. Rules: `src/v1_mnist/docs/p2_som_training_visualization/error_pattern_analysis/HOTSPOT_CROSS_FITTING_PROTOCOL.md`. Runner: `pipeline/p2_som_training_visualization/run_hotspot_cross_fitting.py`. Config: `configs/hotspot_cross_fitting.yaml`. **Exploratory** for MNIST: its hotspot results were known before the rule was written.

Run folder `hotspot_cross_fitting_som_15x15/`:

| File | What it is |
|---|---|
| `results.json` | Settings, input fingerprints and all results, with the earlier 100-split numbers as a stability check |
| `tables/hotspot_concentration.csv` | One row per map and per k-means seed: the ratio, the two shares, their 95% intervals, chance and p |
| `tables/error_detection.csv` | AUROC of each error detector and its difference from the SOM cells, with 95% intervals |

Main results on the headline 15x15 map:

- **Hotspots hold.** The 11 hotspot cells (1.6% of the images) hold 19.6% of the mistakes: 12.4 times their fair share (95% interval 5.5 to 20.1, chance 1.0, p = 0.001). 18 of the 92 mistakes fall in them.
- **They hold on the other maps too:** 13.6 (7.1 to 20.7) on 20x20 and 8.0 (2.4 to 14.3) on 10x10. Verdict: holds.
- **k-means cells also concentrate mistakes:** 4.1 to 6.0 over its 10 seeds. They catch a similar share of the mistakes (17% to 23%) but flag more images (3.7% to 4.4%).
- **As an error detector the SOM is not the best.** AUROC: SOM cells 0.677 (0.602 to 0.753), k-means cells 0.663, kNN impurity 0.874, max-softmax 0.981. The SOM and k-means do not differ clearly; the other two are clearly better.

With 92 mistakes the intervals are wide.

The intervals cover the choice of validation images only, not another trained network, SOM or split (protocol, section 7).
