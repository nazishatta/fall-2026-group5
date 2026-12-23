# Proposal Additions 1: New Models, a New Dataset and Stronger Statistics

|                |                                                                                                |
| -------------- | ---------------------------------------------------------------------------------------------- |
| **Date**       | 2026-12-20 (details on models and layout settled by 2026-12-22)                                |
| **Group**      | Group 5                                                                                        |
| **Members**    | Fyrooz Anika Khan, Nazish Atta                                                                 |
| **Supervisor** | Dr. Amir Hossein Jafari                                                                        |
| **Project**    | Post-Training Analysis and Novelty Detection Using Neural Network Self-Organizing Maps (NNSOM) |
| **Repository** | https://github.com/nazishatta/fall-2026-group5                                                 |

This document adds to [`Group_proposal.md`](Group_proposal.md), which stays as it is. The four phases, their names and
the research questions do not change. Where the two differ on datasets, models or statistics, this document applies.

---

## 1. Why we are adding to the plan

The first version of the project tested one network (LeNet-5) on two small datasets (MNIST and Fashion-MNIST). That
leaves three gaps:

1. **Reach.** We do not know if the findings hold for a harder dataset or for a modern network.
2. **Statistics.** Some splits reused the same images or classes, so their ranges are not true confidence intervals.
3. **The curriculum experiment.** It changed the order of the images and also left some images out, so its result cannot
   be put down to either one.

---

## 2. What we add

- **A new dataset:** CIFAR-10 (colour photographs, 10 classes).
- **Two new models:** ResNet-18 and ViT-Tiny (a small vision transformer). Both start from weights already trained on
  ImageNet and are then trained further on our data. LeNet-5 is still trained from scratch.
- **Independent splits** in the Phase 2 and Phase 3 statistics.
- **A curriculum experiment** in which each arm changes one thing only.

New models are added next to LeNet-5, not in its place.

| Dataset       | LeNet-5 (from scratch) | ResNet-18 (pretrained) | ViT-Tiny (pretrained) |
| ------------- | ---------------------- | ---------------------- | --------------------- |
| MNIST         | already done           | no                     | **new**               |
| Fashion-MNIST | already done           | no                     | **new**               |
| CIFAR-10      | no                     | **new**                | **new**               |

SVHN is the outside (novel) dataset for every row. Each new model and dataset goes through all four phases with the same
code; only the settings change.

**Data preparation for the new runs** (as in [`Project_proposal.md`](Project_proposal.md)):

- **Split:** CIFAR-10 is split 70/15/15 into train, validation and test, with the same class mix in each part: 42,000,
  9,000 and 9,000 of its 60,000 images. MNIST and Fashion-MNIST keep their saved splits.
- **Pixel values:** ResNet-18 and ViT-Tiny use the mean and standard deviation that their ImageNet weights were trained
  with. LeNet-5 keeps pixels scaled to [0, 1].
- **Training images:** random crop and horizontal flip are used when training on CIFAR-10. Validation and test images are
  not changed this way.

---

## 3. Plan of work

The steps are done in this order. Steps 1 and 2 can run at the same time.

| Step | Phase                           | What we do                                                                                                                                                               | Owner                                                   |
| ---- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| 0a   | All                             | Group the results by model: `outputs/<study>/<model>/<phase>/<step>/`                                                                                                    | Fyrooz                                                  |
| 0b   | Report and paper                | Reorganize the reports: add one report folder for each new model and dataset, and add `Updated_results_1/` for the sections of the final report that new results change  | Fyrooz                                                  |
| 1    | 2: SOM Training & Visualization | Fix the hotspot statistics: measure each validation image once, with hotspots chosen without it, and give an interval over the images                                    | Fyrooz                                                  |
| 2    | 3: Novelty Detection            | Fix the held-out-class statistics: use class splits that are independent of each other                                                                                   | Nazish                                                  |
| 3    | 4: Guided Retraining            | Redesign the curriculum experiment: one arm changes only the order of the images, one arm only leaves images out                                                         | Fyrooz                                                  |
| 4    | All                             | Remove the parts of the code that assume LeNet-5, so that any model can be used. LeNet-5 must give the same results as before.                                           | Phases 1, 2, 4 and shared code: Fyrooz. Phase 3: Nazish |
| 5    | 1 to 4                          | Add CIFAR-10, ResNet-18 and ViT-Tiny, and run all four phases on AWS                                                                                                     | Phases 1, 2 and 4: Fyrooz. Phase 3: Nazish              |
| 6    | 3: Novelty Detection            | Compare the SOM again with max-softmax, energy, Mahalanobis and nearest-neighbour scores on the new results, and say clearly where the SOM is better and where it is not | Nazish                                                  |
| 7    | 2: SOM Training & Visualization | Show what the map gives that these scores cannot: error hotspot maps compared across models and datasets                                                                 | Fyrooz                                                  |
| 8    | Report and paper                | Update the final report and the paper with the new results                                                                                                               | Both                                                    |

Step 4 meets the project's aim of one pipeline that can be used with any dataset and model.

In steps 5 and 6, Isolation Forest, One-Class SVM and the autoencoder stay in the comparison next to the four scores in
step 6. Every method is measured with AUROC, AUPR and the false positive rate at 95% true positive rate (FPR95).

Steps 1 to 3 come before step 5, so that the long runs use the corrected statistics and are done only once.

**Who does Phase 3.** From step 4 onwards, Nazish does everything that belongs to Phase 3: removing the LeNet-5
assumptions from its code, making it work with the new models and CIFAR-10, fixing any problem in it, and its runs and
results. Fyrooz does the same for Phases 1, 2 and 4 and for the code that all phases share. Each of us reviews the
other's pull requests.

---

## 4. Rules for the new runs

- **Criteria first.** Thresholds, success criteria and the way settings are chosen are written in a protocol and
  committed before the test images are used.
- **Validation for choices, test once.** Settings are tuned on validation images only. The test images of each new model
  and dataset are used once, at the end.
- **Label what is exploratory.** LeNet-5 on MNIST and Fashion-MNIST has known results, so new analyses on it are
  exploratory. On CIFAR-10 the criteria are fixed before any result is seen.
- **Seeds.** At least 5 training seeds where the training itself is compared (Phases 2 and 4), with intervals over the seeds.
- **Fair comparisons.** Every arm and every method gets the same data, seeds and training budget, next to a random control.
- **No overwriting.** Every new run gets a new run ID. Earlier results stay as they are.
- **Licences.** The licences of CIFAR-10 and of the pretrained weights are checked and recorded before use.

---

## 5. Choices still open

These are decided on validation data, or before training starts, and recorded in the protocols:

- which pretrained weights to use, and how much of each network to train further;
- how the images are resized for the pretrained models;
- whether to shorten the embeddings with PCA (to 50 to 100 values) before training the SOM. LeNet-5 gives 84 values per
  image, ResNet-18 gives 512 and ViT-Tiny gives 192. PCA makes training faster but can lose information, so it would be
  fitted on training images only, and the share of variance kept would be reported;
- the SOM grid size and training settings for the new embeddings;
- the rule that decides which images are hard, for each new model and dataset.

---

## 6. What we will deliver

- One full report for each new model and dataset: `reports/Latex_report/v1_<model>_<dataset>/`.
- Short reports for the changes to the LeNet-5 results: `reports/Latex_report/Updated_results_1/`.
- One table that compares the SOM with the simple baselines across every model and dataset.
- Updated notebooks (one per phase), READMEs and pinned `requirements.txt` that cover the new models and dataset.
- An updated final report and paper.

---

## 7. Risks

| Risk                                                           | What we do about it                                                                                   |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Pretrained and from-scratch models are not directly comparable | State it as a limitation; compare each model with its own baselines, not only with the other models   |
| Larger models need more memory and time                        | Load images in batches; run on AWS; make a short trial run before each full run                       |
| Changing the shared code could change the LeNet-5 results      | Compare the LeNet-5 results before and after, in a separate pull request, before adding any new model |
| The SOM may again not beat simple baselines                    | Report it as it is, and show what the map adds as an explanation                                      |
