# ResNet-18 on CIFAR-10: full report (`reports/Latex_report/v1_resnet18_cifar10/`)

The whole study of a pretrained ResNet-18 on CIFAR-10 in one report, with the same sections as the LeNet-5 reports: the baseline network, the SOM and its error patterns, novelty detection (SVHN and held-out classes), guided retraining and the SOM re-analysis, an end-to-end comparison, and a comparison with ViT-Tiny on the same dataset ([`../v1_vit_tiny_cifar10/`](../v1_vit_tiny_cifar10/README.md)). Values that are not measured or fixed yet are marked [TBD] in the report.

| Path | What it is |
|---|---|
| `resnet18_cifar10_report.tex` / `resnet18_cifar10_report.pdf` | Source and compiled report |
| `File_Setup.tex` | Packages and page style (same as the LeNet-5 reports) |
| `references.bib` | Every cited work |
| `fig/` | The figures (PDF, kept in git so the report builds from a clean clone) |
| `tables/` | Tables kept in their own `.tex` files |

## Figures

The report shows a labelled box until a figure is in `fig/`. Copy these from `outputs/<study>/resnet18/` under these names:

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
latexmk -pdf resnet18_cifar10_report.tex
```

or `pdflatex resnet18_cifar10_report`, `biber resnet18_cifar10_report`, then `pdflatex resnet18_cifar10_report` twice. Build files (`.aux`, `.bbl`, `.bcf`, ...) are ignored by git; the compiled PDF is kept.
