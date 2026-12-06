# Semantic handoff experiment

[Interpretation and API](../../docs/input-semantics.md). `protocol.json` was recorded locally before execution. `results.json` contains all 48 requests, graph/package hashes and matched-control outcomes. No latency comparison is made between Python and C++.

Prepare the existing fusion-study-v2 artifacts and build the native runtime plus `ambit_tensor_api_test`, then run from the repository root:

```sh
sdk/python/.venv/bin/python benchmarks/semantic-handoff/run.py
```

The runner refuses an existing `artifacts/semantic-handoff-v1`. Preserve it before a new replication. DSADS channels use a dataset-native schema, and the preprocessing ID pins the actual in-graph training normalization hash. No physical SI conversion is inferred.
