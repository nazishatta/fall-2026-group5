# Documentation, `held_out_class_novelty` (Fashion-MNIST)

Protocol and results notes for near novelty. The historical design used 6 known and 4 unknown classes over 5 splits. The current V6 design uses two class-disjoint assignments, each with 3 known and 2 unknown classes.


## Current protocol: class-disjoint V6

The current [V6 protocol](../../../../v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/HELD_OUT_CLASS_NOVELTY_PROTOCOL_CLASS_DISJOINT_V6.md) supersedes the historical five-split design for Issue #71. Both datasets use two class-disjoint assignments, each with 3 known and 2 unknown classes. Paired class-stratified bootstrap intervals are conditional on the fixed assignments and fitted models. The project test split was not used. Historical protocols and results remain preserved.
