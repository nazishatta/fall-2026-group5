# Combined capstone report: MNIST and Fashion-MNIST (`reports/Latex_report/Final_Report/`)

The formal capstone report for the whole project, on the theme of the project proposal
(`proposals/Project_proposal.md`): *Post-Training Analysis and Novelty Detection Using Neural Network
Self-Organizing Maps (NNSOM)*. It merges the results of both datasets, side by side. Its numbers and claims agree with
the journal paper ([`../../../research_paper/Latex/`](../../../research_paper/Latex/)), and it adds the detail of the two
per-dataset final reports, [`../v1_lenet5_mnist/`](../v1_lenet5_mnist/README.md) and
[`../v1_lenet5_fashion_mnist/`](../v1_lenet5_fashion_mnist/README.md), and of the saved result files in `outputs/`
(per-class metrics, per-split near-novelty scores, grid comparison).

The layout follows the program's sample capstone report: a title page with the abstract, a table of contents,
and the sections Introduction, Problem Statement, Related Work, Solution and Methodology, Results and Discussion
(Experimentation protocol, Data tables, Graphs), Discussion, Conclusion and References.

| Path | What it is |
|---|---|
| `Final_report.tex` | Source of the report (the earlier `combined_report.tex` was removed on 2026-11-26; it is in git history) |
| `File_Setup.tex` | Page and package setup from the sample report |
| `references.bib` | Every cited work (BibTeX, IEEEtran style; the same entries as the paper's `references.bib`) |
| `fig/` | PDF figures: the GW logo; the draw.io diagrams in `fig/diagrams/`; figures from both final reports and `outputs/`, prefixed `mnist_` or `fashion_mnist_`; and the print-size figures shared with the paper (`error_map_*_labeled.pdf`, `svhn_overlay_large.pdf`, `confusion_*_large.pdf`, `hotspot_examples_*_large.pdf`, made by `research_paper/scripts/`) |

## How to build

This report uses BibTeX (as the sample does), not biber. From this folder:

```bash
latexmk -pdf Final_report.tex
```

or `pdflatex Final_report`, `bibtex Final_report`, then `pdflatex Final_report` twice. Build files
(`.aux`, `.bbl`, `.blg`, …) are ignored by git.
