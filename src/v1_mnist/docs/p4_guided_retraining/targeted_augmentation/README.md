# Documents: targeted augmentation (`src/v1_mnist/docs/p4_guided_retraining/targeted_augmentation/`)

This step retrains the network with altered copies of the pool images, 5 seeds per arm. Its rules (the arms, the ranges of the alterations, the transform check and the success criteria) are in the shared, frozen [`../RETRAINING_PROTOCOL.md`](../RETRAINING_PROTOCOL.md), sections 3 to 5, so this folder has no protocol of its own. Changes to the ranges are logged in `docs/DEVIATIONS.md`.

Code: `component/p4_guided_retraining/targeted_augmentation/`. Results: `outputs/v1_mnist/lenet5/p4_guided_retraining/targeted_augmentation/`.
