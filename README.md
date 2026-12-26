<h1 align="center">Where Do Accurate CNNs Fail?</h1>

<h2 align="center">Post-Training Analysis and Novelty Detection<br>Using Neural Network Self-Organizing Maps</h2>

<p align="center">
  <a href="https://github.com/nazishatta/fall-2026-group5/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/nazishatta/fall-2026-group5/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.24875729"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24875729-1682D4?logo=doi&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: CC BY 4.0" src="https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-blue">
  <img alt="PyTorch 2.13" src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c">
  <img alt="Datasets" src="https://img.shields.io/badge/data-MNIST%20%7C%20Fashion--MNIST-informational">
</p>

<p align="center">
  Fyrooz Anika Khan · Nazish Atta · Dr. Amir Hossein Jafari<br>
  <sub>The George Washington University · DATS 6501 · Fall 2026 · Data Science Capstone Project · Group 5</sub>
</p>

<p align="center">
  <a href="research_paper/Latex/neurocomputing_paper.pdf"><b>Paper</b></a> ·
  <a href="reports/Latex_report/Final_Report/Final_report.pdf"><b>Final report</b></a> ·
  <a href="presentation/poster/Capstone_Group5_Final_Poster_48x36.pdf"><b>Poster</b></a> ·
  <a href="cookbooks/README.md"><b>Notebooks</b></a> ·
  <a href="demo/fig/video.mp4"><b>One-minute video</b></a>
</p>

<div align="center">

[![demo.gif](demo/fig/demo.gif)](demo/fig/video.mp4)

</div>

---

## Overview

A neural network can score high accuracy and still fail in a systematic way. Saliency maps, LIME and SHAP explain
one prediction at a time. This project asks a wider question: **where in a trained network's feature space do its
mistakes and its unfamiliar inputs gather?**

We train a LeNet-5 CNN, take its 84-dimensional features, and fit a self-organizing map (SOM) on them with the
[NNSOM](https://amir-jafari.github.io/SOM/) library. The map turns the feature space into a picture that can be read
at a glance, and we use it for three tasks:

1. **Error analysis:** find the regions of the map where mistakes gather (_hotspots_).
2. **Novelty detection:** flag inputs that do not look like the training data.
3. **Guided retraining:** retrain the network on the images that fall in the hotspots.

The same pipeline runs unchanged on **MNIST** and **Fashion-MNIST**.

## Key findings

<table align="center">
  <tr>
    <td align="center" width="25%"><h2>98.2%</h2>class purity of the map on MNIST<br><sub>(89.3% on Fashion-MNIST; about 17% with shuffled labels)</sub></td>
    <td align="center" width="25%"><h2>11.1×</h2>their share of the errors held by 11 hotspot cells on MNIST<br><sub>(3.9× on Fashion-MNIST)</sub></td>
    <td align="center" width="25%"><h2>0.885 / 0.683</h2>near-novelty AUROC using quantization error<br><sub>(MNIST / Fashion-MNIST, class-disjoint V6)</sub></td>
    <td align="center" width="25%"><h2>11.4% → 7.8%</h2>MNIST hotspot test error after guided retraining<br><sub>(mean of five seeds)</sub></td>
  </tr>
</table>

- 🗺️ **The map shows where the network fails.** Classes form clean, separate regions, and a small set of hotspot
  cells holds a large share of the mistakes. These hotspots point to the kinds of images the network confuses.
- 🔍 **The map detects unfamiliar inputs.** Its quantization error separates SVHN house numbers from MNIST digits
  with an AUROC of 0.981. In the class-disjoint V6 near-novelty evaluation, quantization error
  is inferior to max-softmax on MNIST; the comparison is inconclusive on Fashion-MNIST.
- 🔁 **The map can guide retraining.** Retraining on hotspot images cuts the MNIST hotspot error by about a third
  (mean of five seeds).
- 📏 **Experiments use prespecified success criteria,** baseline comparisons, confidence intervals
  and shuffled-label controls where applicable. The V6 near-novelty evaluation uses two
  class-disjoint assignments with a fixed training seed rather than five retraining seeds.

## Pipeline

```mermaid
flowchart LR
    D["MNIST / Fashion-MNIST split"] --> C["LeNet-5<br/>Train and evaluate"]
    C --> F["Extract 84-D features"]
    F --> S["Train 15×15 NNSOM"]

    S --> E["Analyze clusters and error hotspots"]
    E --> R["Select hard examples and matched controls"]
    R --> T["Retrain CNNs; evaluate and build new SOMs"]

    S --> V["Far novelty: SVHN on frozen CNN and SOM"]
    V --> VC["Compare QE and U-matrix with baselines"]

    D -.-> N["Two class-disjoint held-out-class splits"]
    N --> NC["Near novelty: new CNN and SOM per split"]
    NC --> NR["Score unseen classes and compare baselines"]

    classDef lavender fill:#F4F1FA,stroke:#AB9BCF,color:#252A36;
    classDef map fill:#F4F1FA,stroke:#AB9BCF,color:#252A36;
    class D,C,F,E,R,T,V,VC,N,NC,NR lavender;
    class S map;
```

## Results

LeNet-5 reaches **99.18%** test accuracy on MNIST and **90.90%** on Fashion-MNIST. Values below are
MNIST / Fashion-MNIST, and each SOM result is compared with the strongest standard method we tested.

| Task                                     | SOM result                                                                | Strongest baseline                        |
| ---------------------------------------- | ------------------------------------------------------------------------- | ----------------------------------------- |
| **Class structure and error location**   | Purity 98.2% / 89.3%; errors 11.1× / 3.9× their share in 11 hotspot cells | Unique to the map                         |
| **Near novelty**, unseen classes (AUROC) | Quantization error 0.8846 / 0.6825 (class-disjoint V6)                    | Nearest-neighbor distance (0.9693 / 0.7324) |
| **Far novelty**, SVHN (AUROC)            | Quantization error 0.981 / 0.789                                          | Energy score (0.9998 / 0.982)             |
| **Guided retraining** (hotspot error)    | MNIST 11.4% → 7.8%; Fashion-MNIST 36.0% → 34.0% (not significant)         | Least-confident selection (similar)       |
| **Error detection** (AUROC)              | 0.685 / 0.811 (k-means 0.693 / 0.812)                                     | Network confidence (0.981 / 0.906)        |
| **Curriculum learning**                  | Lowers accuracy on both datasets                                          | Plain training                            |

The class-disjoint V6 near-novelty evaluation uses two non-overlapping class assignments, each with three known and two unknown classes, and a fixed training seed (42).
It uses frozen training and validation partitions without accessing the project test set.
Paired class-stratified bootstrap intervals use 2,000 resamples and quantify uncertainty conditional on the two assignments and fitted models, not across class assignments or retraining seeds.
Quantization error is inferior to kNN on both datasets. Its comparison with max-softmax is inconclusive on Fashion-MNIST (mean difference -0.0077; 95% CI [-0.0202, 0.0057]).
The V6 findings supersede the earlier overlapping five-split near-novelty evaluation; historical results are retained.

The frozen V6 protocol is documented in the [class-disjoint held-out-class novelty protocol](src/v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL_CLASS_DISJOINT_V6.md).

For the earlier results and their intervals, controls and discussion, see the
[paper](research_paper/Latex/neurocomputing_paper.pdf) and the [final report](reports/Latex_report/Final_Report/Final_report.pdf).

## Quick start

```bash
git clone https://github.com/nazishatta/fall-2026-group5.git
cd fall-2026-group5
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "dvc[s3]"
```

Download the data and the trained models as described in [Data and model download](#data-and-model-download). Then,
from the project root:

```bash
python -m pytest src -q                                                          # tests, both datasets
python src/v1_mnist/component/pipeline/run_all.py --from data_pipeline --dry-run # list every step, run nothing
python src/v1_mnist/component/pipeline/run_all.py --skip-training                # MNIST analysis steps
bash src/v1_fashion_mnist/shellscripts/run_pipeline.sh                           # the same pipeline, Fashion-MNIST
```

Which runners to use, and the Phase 4 test-split stop point, are explained in
[`src/v1_mnist/component/pipeline/README.md`](src/v1_mnist/component/pipeline/README.md).

> [!TIP]
> To explore the results without running anything, open the notebooks in [`cookbooks/`](cookbooks/README.md), one
> per phase. Set `DATASET` at the top to switch between MNIST and Fashion-MNIST.

## Data and model download

**Datasets.** MNIST and Fashion-MNIST are downloaded by torchvision the first time the pipeline runs, into the folder
set by `paths.data_root` in `src/<dataset>/component/configs/base.yaml`. SVHN, the outside dataset for novelty
detection, is downloaded once by hand (the code checks its SHA-256 before every run):

```bash
mkdir -p data/ood_svhn
curl -fL --retry 3 https://ufldl.stanford.edu/housenumbers/test_32x32.mat -o data/ood_svhn/test_32x32.mat
sha256sum data/ood_svhn/test_32x32.mat   # cdce80dfb2a2c4c6160906d0bd7c68ec5a99d7ca4831afa54f09182025b6a75b
```

**Trained models and large results.** The trained networks, embeddings, SOM models, predictions, logs and figures
(about 8 GB for both datasets) are stored with DVC in the cloud, on Amazon S3. Git holds a small `.dvc` file for each
of them, and the remote `group5-s3` (`s3://dats-capstone/shared/group5/dvc-cache`) is set in `.dvc/config`. Reading it
needs AWS credentials with access to the `dats-capstone` bucket.

The MNIST and Fashion-MNIST class-disjoint V6 near-novelty artifacts are tracked locally with DVC and shared through Google Drive in `PHASE3_CLASS_DISJOINT_V6_RESULTS`. Their S3 synchronization remains pending; `dvc pull` cannot be relied upon to retrieve these V6 artifacts until synchronization is completed.

```bash
aws configure      # AWS access key with read access to the dats-capstone bucket
dvc pull           # everything, for both datasets
dvc pull outputs/v1_mnist/lenet5/p1_model_training_baseline/cnn_baseline_training/checkpoints.dvc   # one item, e.g. the MNIST baseline network
dvc status -c      # check that the local files match the cloud copy
```

The small result files (`.json`, `.csv`) that every table in the reports, the paper and the notebooks is built from
are kept in git, so they need no download.

## Repository map

Every folder has a README that says what is in it.

| Folder                                                         | Contents                                                                                      |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`src/v1_mnist/`](src/v1_mnist/docs/README.md)                 | Code, protocols and tests, by phase and step (p1 baseline, p2 SOM, p3 novelty, p4 retraining) |
| [`src/v1_fashion_mnist/`](src/v1_fashion_mnist/docs/README.md) | Fashion-MNIST settings, protocols and tests; it runs the same step code                       |
| [`outputs/`](outputs/README.md)                                | Results for each dataset, by model, phase and step (large files in DVC)                       |
| [`cookbooks/`](cookbooks/README.md)                            | One Jupyter notebook per phase that shows the saved results                                   |
| [`reports/`](reports/README.md)                                | LaTeX reports and the progress report                                                         |
| [`research_paper/`](research_paper/Latex/README.md)            | The journal paper: LaTeX source, figures and submission package                               |
| [`presentation/`](presentation/README.md)                      | Preliminary and final slides, and the poster                                                  |
| [`demo/`](demo/README.md)                                      | Pipeline diagram, interactive SOM reports and the one-minute project video                    |
| [`proposals/`](proposals/README.md)                            | The project proposal, the group proposal and its additions                                    |
| [`.github/workflows/`](.github/workflows/README.md)            | The automatic test run on every push and pull request                                         |

## Reproducibility

- **Traceable numbers:** every reported value traces back through config → raw result → processed metric → table or figure.
- **No hidden settings:** all settings live in `component/configs/*.yaml`, and every package version is pinned in `requirements.txt`.
- **Recorded runs:** each run has its own ID and records its seed, config, library versions and SHA-256 input hashes.
- **Fixed rules:** success criteria and thresholds were fixed before the test split was used, and every change to a
  written rule is logged in [`DEVIATIONS.md`](src/v1_mnist/docs/DEVIATIONS.md) (MNIST) and
  [`DEVIATIONS.md`](src/v1_fashion_mnist/docs/DEVIATIONS.md) (Fashion-MNIST).
- **Tested:** the full test suite runs on every push and pull request.

The full statement is in [`src/v1_mnist/docs/REPRODUCIBILITY.md`](src/v1_mnist/docs/REPRODUCIBILITY.md).

<details>
<summary><b>Scope and limitations</b></summary>

- One CNN (LeNet-5) and two small grayscale datasets; the results may not carry over to other networks or data.
- The headline SOM and the SVHN results use one network and one SOM seed. SVHN differs from the normal images
  mainly in embedding length, which partly explains the novelty scores.
- Hotspots are defined by the SOM, which gives the SOM-guided retraining arms a built-in advantage on hotspot error.
- With five seeds, only large differences can be resolved; the MNIST retraining gain is suggestive, not conclusive,
  and the Fashion-MNIST gain is not significant.
- The training loop of NNSOM was modified (the winning cells are recomputed every epoch); this is stated in the paper.

</details>

## Citation and license

The code and results of release v1.0.0 are archived on Zenodo:
[10.5281/zenodo.24875729](https://doi.org/10.5281/zenodo.24875729) (all versions:
[10.5281/zenodo.24875728](https://doi.org/10.5281/zenodo.24875728)). To cite this work, use the DOI or
[`CITATION.cff`](CITATION.cff) (GitHub's **Cite this repository** button reads it).

Licensed under [CC BY 4.0](LICENSE).

## Built with

PyTorch · [NNSOM](https://amir-jafari.github.io/SOM/) · scikit-learn · NumPy · Matplotlib · Plotly · pytest · DVC (S3) · LaTeX

<p align="center">
  <sub>Supervised by <b>Dr. Amir Hossein Jafari</b> · Data Science Program · The George Washington University</sub>
</p>
