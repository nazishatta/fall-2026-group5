# Paper figures (`research_paper/Latex/Fig/`)

Files used by `neurocomputing_paper.tex`:

- `diagram_pipeline.pdf`, `diagram_som.pdf` and `diagram_cf1_cf2.pdf`: the diagrams (pipeline; how the SOM works; CF1 against CF2). Their TikZ sources are in `research_paper/scripts/diagrams/` (build each with `pdflatex pipeline.tex`, `som.tex`, `endtoend.tex` there and copy the PDF here).
- `error_map_mnist_labeled.pdf` and `error_map_fashion_mnist_labeled.pdf`: the project's own validation error maps (`.../error_pattern_analysis/figures/<run>/pdf/analysis_maps/validation_complex_error_map.pdf`), unchanged, on a larger page with hotspot outlines, hotspot labels (true class -> predicted class) and a key. Made by `research_paper/scripts/label_error_maps.py`.
- `mnist_p4_confusion_standard_vs_augmented_som.pdf` and `fashion_mnist_p4_confusion_standard_vs_augmented_som.pdf`: the project's own CF1 / CF2 confusion figures (unchanged).
- `svhn_som_overlay_mnist.pdf` and `svhn_som_overlay_fashion_mnist.pdf`: SVHN images on the frozen SOMs (the report's own figures; from `outputs/v1_fashion_mnist/lenet5/p3_novelty_detection/u_matrix_analysis/fashion_mnist_svhn_som_overlay_s42_v1/pdf/` and the MNIST copy that was in the final report's `fig/` folder, `mnist_p3_svhn_som_overlay.pdf`; that copy has since been replaced in the report by `svhn_overlay_large.pdf` and stays in the git history).
- `mnist_p2_u_matrix.pdf` and `fashion_mnist_p2_u_matrix.pdf`, `mnist_p4_map_measures_by_arm.pdf` and `fashion_mnist_p4_map_measures_by_arm.pdf`: U-matrices and measures of the new SOMs after retraining (the report's own figures, copied from `reports/Latex_report/Final_Report/fig/`).
- `hotspot_examples_mnist.pdf` and `hotspot_examples_fashion_mnist.pdf` (Appendix A): one representative error per hotspot cell (copied from `outputs/.../representative_samples/pdf/hotspot_representatives.pdf` and cropped to the figure area).

Figure titles: the guide for authors asks that a figure's title appear only in its caption. The title line printed at the top of the U-matrix, SVHN overlay, map-measure and hotspot-example figures was therefore removed by moving the page box (`research_paper/scripts/package_submission.py strip-titles`); nothing inside the plots changed. The originals in `outputs/` and `reports/` are untouched.

## Figures redrawn at print size (2026-12-05)

The paper page is 390 pt wide, so the wide multi-panel figures printed with 3-4 pt text. These files draw the same saved results at their final size (no new runs, no value changed), made by `research_paper/scripts/paper_figures.py`:

- `svhn_overlay_large.pdf` (Fig. 7): replaces `svhn_som_overlay_mnist.pdf` and `svhn_som_overlay_fashion_mnist.pdf` in the paper. Source: `tables/svhn_neuron_summary.csv` of the SVHN overlay runs and the cell positions in `val_error_geography.csv`.
- `confusion_mnist_large.pdf` (Fig. 10) and `confusion_fashion_mnist_large.pdf` (Fig. 11): replace the two `*_p4_confusion_standard_vs_augmented_som.pdf` files. One full-width figure per dataset, with CF1 and CF2 on one color scale, so that the counts fit in the cells. Source: `confusion_mean` in the Phase 4 `test_results.json`. (`confusion_large.pdf`, the earlier one-page version with both datasets, is no longer used.)
- `hotspot_examples_mnist_large.pdf` and `hotspot_examples_fashion_mnist_large.pdf` (Figs. A.1, A.2): the same images from `hotspot_representatives.pdf`, on a 4-column page with larger labels.

The error maps (`error_map_*_labeled.pdf`) were remade by `label_error_maps.py` with larger labels and key, and `diagram_pipeline.pdf` was rebuilt from `research_paper/scripts/diagrams/fig_pipeline.tex` in two rows with 8 pt text. The replaced files are kept here but are no longer used by the paper.

Run from the repository root: `python research_paper/scripts/paper_figures.py --out research_paper/Latex/Fig`.
