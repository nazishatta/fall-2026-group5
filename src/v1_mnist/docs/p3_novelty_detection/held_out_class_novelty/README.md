# Documents: held-out-digit novelty test (`src/v1_mnist/docs/p3_novelty_detection/held_out_class_novelty/`)

Written documents for this step: protocols written before the runs, results and explanations. Documents marked as protocols or pre-registrations are not edited after their runs; changes are logged in `docs/DEVIATIONS.md`.

## Files

| File | What it is |
|---|---|
| `HELD_OUT_CLASS_NOVELTY_PROTOCOL.md` | Protocol: novelty detection on held-out classes (Phase 3, near novelty) |


## Current protocol: class-disjoint V6

The current [V6 protocol](HELD_OUT_CLASS_NOVELTY_PROTOCOL_CLASS_DISJOINT_V6.md) supersedes the historical five-split design for Issue #71. Both datasets use two class-disjoint assignments, each with 3 known and 2 unknown classes. Paired class-stratified bootstrap intervals are conditional on the fixed assignments and fitted models. The project test split was not used. Historical protocols and results remain preserved.
