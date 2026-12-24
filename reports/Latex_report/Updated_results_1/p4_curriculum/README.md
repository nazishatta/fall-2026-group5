# Phase 4: curriculum learning, order and exclusion apart (`reports/Latex_report/Updated_results_1/p4_curriculum/`)

Two new curriculum arms on MNIST and Fashion-MNIST: one changes only the order of the images, the other only leaves images out. Every arm gets the same amount of training. **Exploratory**, because the earlier curriculum results were known before the arms were designed; measured on validation images.

| Path | What it is |
|---|---|
| `p4_curriculum.tex` / `p4_curriculum.pdf` | Source and compiled report |
| `File_Setup.tex` | Page and package setup (same as the final report) |
| `references.bib` | The final report's list, plus two new entries at the end: `hacohen2019power`, `wu2021curricula` |
| `fig/` | The GW logo |

## Sections of the final report it covers

Abstract; 3.6 (a second paragraph); 4.5.1; 4.5.2 (curriculum learning); 5.1; a new table after Table XIV; Table XVII; 6.2; 6.6; 6.7; 7 with Table XVIII.

The new table adds to the earlier curriculum results in Table XII; it does not replace them.

## Main results

Change in validation error against normal training, in percentage points (mean of 5 seeds):

| Arm | MNIST | Fashion-MNIST |
|---|---|---|
| Order only: hard images shown later, none left out | +0.02 (-0.07 to +0.11), no clear effect | +0.37 (+0.08 to +0.65) |
| Exclusion only: hardest images left out, normal order | +0.51 (+0.37 to +0.64) | +2.30 (+1.81 to +2.79) |

Source: `outputs/<study>/lenet5/p4_guided_retraining/hard_example_mining/curriculum_order_exclusion_<SOM run ID>/`.
Rules: `src/v1_mnist/docs/p4_guided_retraining/hard_example_mining/CURRICULUM_ORDER_EXCLUSION_PROTOCOL.md`.

## How to build

BibTeX, as in the final report. From this folder:

```bash
latexmk -pdf p4_curriculum.tex
```
