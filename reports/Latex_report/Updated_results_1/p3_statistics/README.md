# Phase 3: near-novelty statistics (`reports/Latex_report/Updated_results_1/p3_statistics/`)

Completed exploratory V6 near-novelty statistics for MNIST and Fashion-MNIST using two fixed class-disjoint assignments. Paired class-stratified bootstrap intervals are conditional on the assignments and fitted models. Historical far-novelty results remain unchanged. The project test split was not used.

| Path | What it is |
|---|---|
| `p3_statistics.tex` / `p3_statistics.pdf` | Source and compiled report |
| `File_Setup.tex` | Page and package setup (same as the final report) |
| `references.bib` | The final report's list |
| `fig/` | The GW logo |

## Sections of the final report it covers

Abstract; 4.4 (near novelty); 5.1; Tables VIII, IX, X and XVII; 6.1 to 6.4 (only if a finding changes); 6.6; 7 with Table XVIII.

## How to build

BibTeX, as in the final report. From this folder:

```bash
latexmk -pdf p3_statistics.tex
```
