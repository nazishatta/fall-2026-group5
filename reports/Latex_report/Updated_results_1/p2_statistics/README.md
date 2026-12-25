# Phase 2: hotspot statistics (`reports/Latex_report/Updated_results_1/p2_statistics/`)

New statistics for the error hotspots on MNIST and Fashion-MNIST: every validation image is measured exactly once, with intervals over the images. **Exploratory**, because the earlier hotspot results were known before the new procedure was written.

| Path | What it is |
|---|---|
| `p2_statistics.tex` / `p2_statistics.pdf` | Source and compiled report |
| `File_Setup.tex` | Page and package setup (same as the final report) |
| `references.bib` | The final report's list, plus three new entries at the end: `dietterich1998tests`, `nadeau2003inference`, `chernozhukov2018double` |
| `fig/` | The GW logo |

## Sections of the final report it covers

Abstract; 3.7 (new, on repeated data splits); 4.3.6 with Algorithm 2; 4.3.7; 5.1; Tables III, IV, VI and XVII; 6.1; 6.6; 7 with Table XVIII.

## Numbers that change (15x15 map)

| Measure | MNIST, before | MNIST, now | Fashion-MNIST, before | Fashion-MNIST, now |
|---|---|---|---|---|
| SOM concentration ratio | 11.1 (6.1 to 17.6) | 12.4 (5.5 to 20.1) | 3.9 (3.2 to 4.4) | 3.8 (3.1 to 4.6) |
| k-means concentration ratio (median of 10 seeds) | 5.6 | 5.0 | 4.0 | 4.0 |
| AUROC, SOM cells | 0.685 | 0.677 | 0.811 | 0.802 |
| AUROC, k-means cells | 0.693 | 0.663 | 0.812 | 0.805 |

The AUROC of kNN impurity and max-softmax stays the same to three decimals; only their intervals change. The ranges
in the "before" columns are spreads over repeated splits, not confidence intervals. The "Mistakes caught" columns of
Table VI were not measured again.

Source of the new numbers: `outputs/<study>/lenet5/p2_som_training_visualization/error_pattern_analysis/hotspot_cross_fitting/`.
Procedure: `src/v1_mnist/docs/p2_som_training_visualization/error_pattern_analysis/HOTSPOT_CROSS_FITTING_PROTOCOL.md`.

## How to build

BibTeX, as in the final report. From this folder:

```bash
latexmk -pdf p2_statistics.tex
```
