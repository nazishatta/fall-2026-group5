# Phase 4: curriculum learning, order and exclusion apart (`reports/Latex_report/Updated_results_1/p4_curriculum/`)

Two new curriculum arms on MNIST and Fashion-MNIST: one changes only the order of the images, the other only leaves images out. Values that are not measured yet are marked [TBD] in the report.

| Path | What it is |
|---|---|
| `p4_curriculum.tex` / `p4_curriculum.pdf` | Source and compiled report |
| `File_Setup.tex` | Page and package setup (same as the final report) |
| `references.bib` | The final report's list |
| `fig/` | The GW logo |

## Sections of the final report it covers

Abstract; 4.5.1; 4.5.2 (curriculum learning); 5.1; a new table after Table XIV; Table XVII; 6.2; 6.6; 6.7; 7 with Table XVIII.

The new table adds to the earlier curriculum results in Table XII; it does not replace them.

## How to build

BibTeX, as in the final report. From this folder:

```bash
latexmk -pdf p4_curriculum.tex
```
