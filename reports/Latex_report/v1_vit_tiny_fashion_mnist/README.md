# ViT-Tiny on Fashion-MNIST: full report (`reports/Latex_report/v1_vit_tiny_fashion_mnist/`)

The whole study of a pretrained ViT-Tiny on Fashion-MNIST in one report, with the same sections as the LeNet-5 reports: the baseline network, the SOM and its error patterns, novelty detection (SVHN and held-out classes), guided retraining and the SOM re-analysis, an end-to-end comparison, and a comparison with LeNet-5 on the same dataset ([`../v1_lenet5_fashion_mnist/`](../v1_lenet5_fashion_mnist/README.md)). Values that are not measured or fixed yet are marked [TBD] in the report.

| Path | What it is |
|---|---|
| `vit_tiny_fashion_mnist_report.tex` / `vit_tiny_fashion_mnist_report.pdf` | Source and compiled report |
| `File_Setup.tex` | Packages and page style (same as the LeNet-5 reports) |
| `references.bib` | Every cited work |
| `fig/` | The figures (PDF, kept in git so the report builds from a clean clone) |
| `tables/` | Tables kept in their own `.tex` files |

## Figures

The report shows a labelled box until a figure is in `fig/`. Copy these from `outputs/<study>/vit_tiny/` under these names:

| File in `fig/` | What it shows |
|---|---|
| `p2_u_matrix.pdf` | U-matrix of the SOM |
| `p2_validation_complex_error_map.pdf` | Validation error map |
| `p3_svhn_som_overlay.pdf` | Where the SVHN images land on the map |
| `p4_map_measures_by_arm.pdf` | Measures of the new SOMs after retraining |
| `p4_confusion_standard_vs_augmented_som.pdf` | CF1, CF2 and their difference |

## How to build

The report uses `biblatex` with the `biber` back end. From this folder:

```bash
latexmk -pdf vit_tiny_fashion_mnist_report.tex
```

or `pdflatex vit_tiny_fashion_mnist_report`, `biber vit_tiny_fashion_mnist_report`, then `pdflatex vit_tiny_fashion_mnist_report` twice. Build files (`.aux`, `.bbl`, `.bcf`, ...) are ignored by git; the compiled PDF is kept.
