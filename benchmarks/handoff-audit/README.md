# Model handoff fault detection

[Protocol, complete results, limitations and reproduction](../../docs/positioning-experiment.md).

16/16 injected contract or package faults were rejected across two synthetic tasks. All six normal, missing-input and empty-input controls passed the handoff. Both unit-scale errors were accepted: valid tensor shapes and hashes do not establish correct physical units.

Synthetic engineering tasks. This tests accidental corruption and contract mismatches, not adversarial provenance or signatures. A self-consistent replacement package can pass; hashes do not authenticate its publisher.
