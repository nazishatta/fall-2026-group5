# Phase 3: Novelty Detection

Phase 3 evaluates whether CNN representations and Self-Organizing Map (SOM)
distances can help identify unfamiliar images. Far novelty uses frozen Phase 1
representations and SVHN as the external OOD dataset. Near novelty uses separately
trained networks and maps. The V6 near-novelty revision has been completed on
both MNIST and Fashion-MNIST.

The held-out MNIST test split (the project's own 10,500-image split, not the official
10,000-image MNIST test set) is not used in this evaluation. See `docs/DEVIATIONS.md`.

## Components and documentation

| Component | Scientific documentation |
|---|---|
| QE novelty detection | [Preregistration](qe_novelty_detection/PREREGISTRATION_qe_novelty.md), [random-control reproduction](qe_novelty_detection/RANDOM_CONTROL_REPRODUCTION.md), [historical provenance audit](qe_novelty_detection/HISTORICAL_PROVENANCE_AUDIT.md) |
| U-Matrix analysis | [U-Matrix reproduction](u_matrix_analysis/U_MATRIX_REPRODUCTION.md) |
| Novelty benchmark | [Consolidated evidence](novelty_benchmark/CONSOLIDATED_EVIDENCE.md), [why Isolation Forest and the autoencoder look odd on SVHN](novelty_benchmark/BASELINE_SCORE_ANALYSIS.md), [SVHN baseline diagnostic](novelty_benchmark/SVHN_BASELINE_DIAGNOSTIC.md) |
| Held-out-class novelty (V6: two class-disjoint assignments, each with 3 known and 2 unknown classes; Review #5, Issue #71) | [V6 protocol](held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL_CLASS_DISJOINT_V6.md); [Historical protocol](held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL.md) |
| Report | `reports/Latex_report/Final_Report/Final_report.tex` |

## Implementation and configuration

The code is in `src/v1_mnist/component/p3_novelty_detection/`, one folder per step of
the proposal's Phase 3:

- `qe_novelty_detection/`: BMU and quantization-error (QE) novelty scoring.
- `u_matrix_analysis/`: SOM neighborhood distances and the SOM-grid figures.
- `novelty_benchmark/`: comparison with the other novelty methods, and diagnostics.
- `held_out_class_novelty/`: near novelty. V6 trains a separate LeNet-5 and SOM for each of two class-disjoint
  assignments, each with 3 known and 2 unknown classes; runner
  `component/pipeline/p3_novelty_detection/run_held_out_class_novelty.py`.

Every step has one config in `src/v1_mnist/component/configs/`. A config's `run_id`
names its results folder; a new or re-tuned run always gets a new `run_id`. The
[component README](../../component/p3_novelty_detection/README.md) lists the scripts.

## V6 statistical design and leakage control

The two assignments use known classes [0,1,9] and [2,3,5], with unknown
classes [6,8] and [4,7], respectively. Training, validation selection and
validation evaluation samples are separate. Unknown classes are excluded
from training and model selection. The project test split is not used.

Paired class-stratified bootstrap intervals use 2,000 resamples and are
conditional on the fixed assignments and fitted models. They do not measure
uncertainty across new class assignments or training seeds. The revision is
exploratory and the historical five-split results remain preserved.

## Which code wrote each result

`outputs/v1_mnist/lenet5/p3_novelty_detection/run_manifest.csv` lists every Phase 3 run folder
with the step, script and config that wrote it, how that link was checked, and the docs
and report items that use it. The tables in `outputs/v1_mnist/lenet5/p3_novelty_detection/README.md`
show the same rows. `src/v1_mnist/tests/test_repository_rules.py`
fails if a folder has no row, if a listed script or config is missing, or if a result's
recorded config SHA-256 no longer matches its config.

Three original QE results (`mnist_svhn_qe_frozen_s42_initial`,
`qe_random_control_evaluation_initial`, `qe_u_matrix_validation_s42_initial`) were
written before their configs were kept in git. They are linked to today's code through
the `reorg_20261102_` reproductions, which repeat them with the current scripts; the
random-control repeat differs from its original in six per-seed counts. Details are in
the [historical provenance audit](qe_novelty_detection/HISTORICAL_PROVENANCE_AUDIT.md).

Each figure is the PDF a saved run wrote, copied by hand from the run's `pdf/` folder. The
final report keeps one Phase 3 figure, the SVHN overlay, redrawn at print size for both datasets
(`reports/Latex_report/Final_Report/fig/svhn_overlay_large.pdf`, drawn by `research_paper/scripts/paper_figures.py`
from the saved tables of the `svhn_som_overlay` run in the row below; no value changed). The earlier stand-alone Phase 3 report, which also used the
other four figures, is no longer in the working tree and stays in the git history; the table keeps
the source run of every figure it used. The framework diagram and the GWU logo are not run outputs.

| Earlier report figure (`fig/...`) | Source run folder (`outputs/v1_mnist/lenet5/p3_novelty_detection/...`) |
|---|---|
| `qe_novelty_detection/qe_score_distribution.pdf` | `qe_novelty_detection/qe_training_calibrated_v2/pdf/` |
| `u_matrix_analysis/u_matrix_novelty_som_grid.pdf` | `u_matrix_analysis/mnist_umatrix_hex_grid_s42_v2/pdf/` |
| `u_matrix_analysis/qe_u_matrix_validation_initial.pdf` | `u_matrix_analysis/mnist_qe_umatrix_validation_figure_s42_v2/pdf/` |
| `u_matrix_analysis/svhn_som_overlay.pdf` | `u_matrix_analysis/mnist_svhn_som_overlay_s42_v1/pdf/` |
| `novelty_benchmark/qe_missed_svhn_examples.pdf` | `novelty_benchmark/mnist_svhn_missed_qe_figure_s42_v2/pdf/` |

## Execution and verification

The step runners are in `src/v1_mnist/component/pipeline/p3_novelty_detection/`, one
per implementation folder: `run_qe_novelty_detection.py`, `run_u_matrix_analysis.py`
and `run_novelty_benchmark.py`. Each lists its steps with `--dry-run`, runs one step
with `--only STEP` (with `--config` for a new run ID), and skips steps whose results
already exist. `run_all.py --to novelty_detection` runs Phase 3 in the order its results
depend on each other (`ORDER` in `run_all.py`).

Tests are in `src/v1_mnist/tests/p3_novelty_detection/` (one folder per step),
`src/v1_mnist/tests/pipeline/test_run_all.py` (runners and their order) and `src/v1_mnist/tests/utils/` (shared code).
Run the full suite with `pytest src/v1_mnist/tests` from the repository root; every test
must pass before a merge. A passing suite verifies the code, not a numerical rerun of
every saved experiment.

## Leakage control and interpretation

MNIST training data support model fitting and training-derived calibration, including
the frozen QE threshold (95th percentile of training QE). MNIST validation and SVHN test
are used for evaluation only. SVHN has been examined, so new SVHN analyses are
exploratory. Historical benchmark results do not have equal fitting budgets or
independent CNN/SOM retraining seeds. See [DEVIATIONS.md](../DEVIATIONS.md) for protocol
deviations and historical configuration discrepancies.

## SVHN dataset setup

The OOD evaluation uses the SVHN test split at `data/ood_svhn/test_32x32.mat`
(official download: https://ufldl.stanford.edu/housenumbers/test_32x32.mat).
For a fresh checkout, run from the repository root only if the file is missing:

    mkdir -p data/ood_svhn
    curl -fL --retry 3 https://ufldl.stanford.edu/housenumbers/test_32x32.mat -o data/ood_svhn/test_32x32.mat
    sha256sum data/ood_svhn/test_32x32.mat

Expected SHA-256: `cdce80dfb2a2c4c6160906d0bd7c68ec5a99d7ca4831afa54f09182025b6a75b`
(also recorded in `configs/phase3_shared_provenance.yaml`). Do not overwrite an existing
dataset.

## Notes on two saved results

The consolidated table (`mnist_svhn_consolidated_evidence_s42_v1`) joins two source runs
rather than one new fit: QE and U-Matrix come from the five-method benchmark, and
max-softmax, energy, Mahalanobis and kNN from the later frozen-CNN baseline run. Each row
keeps its `source_run_id`.

The equal-fitting-budget diagnostic stores its five seeds under `seed_list` rather than
`seeds`. Its config is kept unchanged because the result records the config's SHA-256.
