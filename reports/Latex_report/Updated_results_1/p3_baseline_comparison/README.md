# Phase 3: the SOM and simple baselines (`reports/Latex_report/Updated_results_1/p3_baseline_comparison/`)

One view over every model and dataset: the SOM against max-softmax, energy, Mahalanobis and the nearest-neighbour distance, and what the error hotspot maps show that these scores cannot. Values that are not measured yet are marked [TBD] in the report.

| Path | What it is |
|---|---|
| `p3_baseline_comparison.tex` / `p3_baseline_comparison.pdf` | Source and compiled report |
| `File_Setup.tex` | Page and package setup (same as the final report) |
| `references.bib` | The final report's list |
| `fig/` | The GW logo |

## Sections of the final report it covers

Abstract; 4.3.7; 4.4 (comparison methods); 5.1; four new tables (A1 to A4); Table XVII; 5.4 (hotspot maps); 6.1; 6.3; 6.4; 7 with Table XVIII.

The numbers are taken from each model's saved results in `outputs/<study>/<model>/`; nothing is computed again here.

## How to build

BibTeX, as in the final report. From this folder:

```bash
latexmk -pdf p3_baseline_comparison.tex
```
