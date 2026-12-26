# Phase 3 — Novelty Detection: Statistical Evaluation

Standalone, editable LaTeX report for MNIST and Fashion-MNIST, December 25, 2026. The report is organized to fit the existing `reports/Latex_report/` directory structure but has **not** been committed or pushed to GitHub. The required reporting work is intended for a separate branch based on `docs/report-reorganization`, subject to project review.

## Files

| File | Purpose |
|---|---|
| `p3_statistics.tex` | Complete report source: historical far novelty, current class-disjoint V6 near novelty, statistics, hypotheses, limitations, leakage control, conclusions. |
| `p3_statistics.pdf` | Compiled 10-page A4 PDF, visually inspected. |
| `File_Setup.tex` | Unchanged combined-report package/page setup, byte-identical to GitHub `main`. |
| `references.bib` | Unchanged project bibliography, byte-identical to GitHub `main`; cited works are rendered in the PDF. |
| `fig/GW_logo.pdf` | **Only** externally sourced visual asset. Byte-identical to the GW logo in the GitHub combined-report source. |

## Build

From this directory, with a LaTeX distribution including `pdflatex`, `biber` and common TeX Live packages:

```bash
pdflatex -interaction=nonstopmode -halt-on-error p3_statistics.tex
biber p3_statistics
pdflatex -interaction=nonstopmode -halt-on-error p3_statistics.tex
pdflatex -interaction=nonstopmode -halt-on-error p3_statistics.tex
```

Build verified successfully in the report-generation environment. The PDF contains 10 A4 pages. The final LaTeX compile had no overfull-box, missing-citation, or unresolved-reference warnings. Build-intermediate files are deliberately omitted.

## Reference reviewed on GitHub (read-only)

- [Combined report folder, `main`](https://github.com/nazishatta/fall-2026-group5/tree/main/reports/Latex_report/Final_Report)
- [Combined report LaTeX source](https://github.com/nazishatta/fall-2026-group5/blob/main/reports/Latex_report/Final_Report/Final_report.tex)
- [File setup](https://github.com/nazishatta/fall-2026-group5/blob/main/reports/Latex_report/Final_Report/File_Setup.tex)
- [Project bibliography](https://github.com/nazishatta/fall-2026-group5/blob/main/reports/Latex_report/Final_Report/references.bib)
- [GW logo](https://github.com/nazishatta/fall-2026-group5/blob/main/reports/Latex_report/Final_Report/fig/GW_logo.pdf)
- [Per-dataset MNIST report](https://github.com/nazishatta/fall-2026-group5/tree/main/reports/Latex_report/v1_mnist_final)
- [Per-dataset Fashion-MNIST report](https://github.com/nazishatta/fall-2026-group5/tree/main/reports/Latex_report/v1_fashion_mnist_final)

The full `Final_report.tex` was inspected for its section structure, title page, methodological definitions, prior Phase 3 tables, caveats, and references. The main branch's historical five-overlapping-split near-novelty results are **not** presented as V6 findings.

Reference Git blob IDs verified against an existing repository archive:

- `Final_report.tex`: `0c71d83bff6d464449b142b5e7450f7129c4f0a2`
- `File_Setup.tex`: `096add8e4fc70649b2b8f9fedabb3738d77725a1`
- `references.bib`: `5a04d24cef1c0d2f4e2411696d9a84df389ae4f2`
- `GW_logo.pdf`: `75b1d37bf160e046c762765e3899b410314d46f0`

## V6 experiment references and provenance

Original shared frozen protocol:

`src/v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL_CLASS_DISJOINT_V6.md`

Exact completed run ID under each dataset's `outputs/` root:

`held_out_class_novelty_balanced_lenet5_som15x15_nb11_ep250_s42_class_disjoint_v6`

Each run has its `results.json`, `tables/`, per-split `metrics.json`, `metadata/inputs.json`, and registered `run_complete.json` in the saved local working copy. Historical near-novelty runs are preserved separately.

Recorded and previously verified SHA-256 fingerprints:

- Shared V6 protocol: `fdda390758963dd537e4ac076b57958d4db9db540b0486b4a2f6633cf6756722`
- MNIST V6 configuration: `114449ed2afaf1b4b4447a3bfd9b49561015209344e5aefac554398cf004f458`
- Fashion-MNIST V6 configuration: `2e3857635f081e0c92807c07ea1576afbe4f46ef12ff61bc3ca8cd82ec9eb8b5`

The report's V6 numbers were transcribed from the previously inspected experimental outputs and comparison summaries in the capstone work. The authorship of this standalone report does not constitute a new experiment or an independent replay of the saved JSON artifacts. Recheck numbers against the authoritative saved `results.json` before publishing or merging. Far-novelty numbers are labeled *historical*, directly taken from the existing combined report.

## Scientific limits

- The V6 revision evaluates two fixed assignments, with disjoint *unknown* classes; it does not cover all ten classes as unknown.
- The 95% paired, class-stratified bootstrap intervals use 2,000 resamples, conditional on the fixed class assignments and fitted networks. They do not estimate variability across seeds or independently sampled class assignments.
- Comparisons against historical five-split results are descriptive and confounded by different known/unknown class counts.
- The project's own MNIST/Fashion-MNIST test split was not read in the V6 experiment, according to run metadata.
- No figures were generated; the only graphic included is the existing GW logo in PDF form.

## Scope guarantee

This bundle was constructed entirely outside the repository. It does not change GitHub, a branch, a pull request, existing report sources, configurations, or trained artifacts. The `p3_statistics` report belongs on its **own reporting branch based on `docs/report-reorganization`**, not directly on `main`.
