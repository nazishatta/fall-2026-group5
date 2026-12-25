# Phase 3: near-novelty statistics (`reports/Latex_report/Updated_results_1/p3_statistics/`)

New statistics for near novelty (classes held out of training) on MNIST and Fashion-MNIST, with independent class splits. Values that are not measured yet are marked [TBD] in the report.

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
