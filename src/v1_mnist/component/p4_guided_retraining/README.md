# Phase 4: Guided Retraining

Uses the SOM's error hotspots to choose what the CNN is retrained on, then checks whether the map improves. `hard_example_mining` decides which training images are hard and compares standard training with curricula; `targeted_augmentation` adds altered copies of those images and retrains. `som_reanalysis` re-trains the SOM on the retrained networks and compares the maps.

```
p4_guided_retraining/
├── hard_example_mining/           1. pools of hard images, curriculum comparison (see its README)
├── targeted_augmentation/         2. augment only those images, retrain (see its README)
├── som_reanalysis/                3. retrain, rebuild the SOM, compare before/after
└── novelty_after_retraining/      4. does the SOM still detect SVHN after retraining? (see its README)
```

**Order:** `hard_example_mining` → `targeted_augmentation` → `som_reanalysis` → `novelty_after_retraining`.
Compare against a random-selection control over at least 5 seeds.
Runners are in `pipeline/p4_guided_retraining/`, tests in `tests/p4_guided_retraining/`, results in `outputs/v1_mnist/lenet5/p4_guided_retraining/`. Code used by both steps (frozen split, CNN trainer, metrics, paired statistics, protocol stamp) is in `utils/`.

**Protocol:** `docs/p4_guided_retraining/RETRAINING_PROTOCOL.md`, frozen before any test use.

**Running it:** the runners are in `pipeline/p4_guided_retraining/` (see [its README](../pipeline/p4_guided_retraining/README.md)); the stages of each runner, in order, are listed in [`pipeline/README.md`](../pipeline/README.md).
