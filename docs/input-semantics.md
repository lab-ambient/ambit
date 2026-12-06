# Declared input semantics at the native handoff

Package format **0.3** adds a required contract for every input: `unit`, `preprocessing_id` and `feature_schema_id`. Each identifier is a nonempty string of at most 200 UTF-8 bytes without ASCII control characters. The exact graph input set must be covered. JSON and typed C++ calls must match the package's declarations before execution; missing or mismatched semantics fail with `E_SEMANTICS`. Older 0.2 packages keep their previous behavior and cannot silently carry 0.3 declarations.

Authors must derive declarations from training and preprocessing provenance. This is contract enforcement, not automatic unit discovery. Do not label a mixed-channel sensor tensor with a single physical unit unless the schema actually establishes it.

```python
from ambit_sdk.semantics import bind_semantics

# Include EVERY active graph input, using its actual meaning.
contracts = {"x": {"unit": "m/s2", "preprocessing_id": "identity-v1",
                   "feature_schema_id": "xyz-accelerometer-v1"}}
bind_semantics("old-package", "semantic-package", contracts)
```

`export_package(..., input_semantics=contracts)` creates format 0.3 directly. `bind_semantics` copies a verified package, updates golden requests and hashes, and leaves graph weights unchanged. It refuses an existing destination. JSON requests add a top-level `semantics` map alongside `inputs`. C++ callers set each `TensorView.semantics` to an `InputSemantics` with the same three identifiers. Model construction checks the package; requests check the caller declaration. Upgrade runtimes before deploying 0.3 packages; old runtimes reject the unknown format.

## Real-model handoff comparison

Three previously trained DSADS fusion models (concat/gated/latent, seed 7), with normal/missing/empty-input golden cases. The experiment tests 48 requests across format 0.2, format 0.3 and a direct ORT adapter with equivalent name, dtype, shape, finite-value and semantic checks. Nine valid controls were accepted with identical outputs. All 36 declared faults were rejected by both 0.3 and checked ORT, while the legacy interface accepted them.

**Three negative controls changed numeric units without changing declarations: all were accepted.** Neither Ambit nor an equivalent adapter can infer whether a caller tells the truth. This study does not establish protection against mislabeled real sensors, faster inference, better model accuracy or less integration work. Its measured improvement is closing a concrete declared-contract mismatch in the previous interface. Checked ORT remains an equally capable control; Ambit supplies a reusable package/runtime boundary.

[Protocol, runner, hashes and all 48 outcomes](../benchmarks/semantic-handoff/). These are real trained graphs with injected faults and a few golden inputs, not a new predictive-quality benchmark. Prior native tensor and fusion studies remain separate and unchanged.
