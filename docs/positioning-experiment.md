# Model handoff fault detection

## Question and scope

Which handoff faults are detected by package validation versus loading the same graph directly?

**Engineering experiment with synthetic inputs.** Synthetic engineering tasks. This tests accidental corruption and contract mismatches, not adversarial provenance or signatures. A self-consistent replacement package can pass; hashes do not authenticate its publisher.

## Recorded result

16/16 injected contract or package faults were rejected across two synthetic tasks. All six normal, missing-input and empty-input controls passed the handoff. Both unit-scale errors were accepted: valid tensor shapes and hashes do not establish correct physical units.

The minimal direct Python ORT adapter rejected 6/16 faults through tensor checks; it does not implement package integrity or golden-reference validation. This measures the added checks, not superiority to an equally configured application. Python ORT was 1.32.0; the native executable hash is recorded. No cross-runtime latency comparison is made. An altered reference with a recomputed file hash was still rejected by native golden validation. Hashes do not authenticate a package publisher.

| Task | Intervention | Native handoff accepted | Minimal graph adapter accepted |
|---|---|---|---|
| classification | normal | True | True |
| classification | missing | True | True |
| classification | empty | True | True |
| classification | missing_tensor | False | False |
| classification | wrong_shape | False | False |
| classification | wrong_dtype | False | False |
| classification | extra_tensor | False | True |
| classification | changed_graph_stale_hash | False | True |
| classification | changed_model_card | False | True |
| classification | changed_expected_stale_hash | False | True |
| classification | changed_expected_rehashed | False | True |
| classification | input_unit_scale | True | True |
| regression | normal | True | True |
| regression | missing | True | True |
| regression | empty | True | True |
| regression | missing_tensor | False | False |
| regression | wrong_shape | False | False |
| regression | wrong_dtype | False | False |
| regression | extra_tensor | False | True |
| regression | changed_graph_stale_hash | False | True |
| regression | changed_model_card | False | True |
| regression | changed_expected_stale_hash | False | True |
| regression | changed_expected_rehashed | False | True |
| regression | input_unit_scale | True | True |

## Protocol and provenance

The protocol was committed locally before the first execution. This is an internally frozen protocol, not an external preregistration or independent replication. Results were recorded on macOS-27.2.1-arm64-arm-64bit. The final run used source commit `1193661bfd75baf397cd3d6e8b2e4cefd04a6b6e` and protocol SHA-256 `1b720cc34fe008e0af53a887a11af9a9ea44e3ee448d05a3abe6762575936d41`.

The committed report includes every declared case and failure. The first completed run is retained as `prior-results.json`; the final run follows runner formatting and recording hardening. Neither run is selected for better metrics. Where a preflight setup failed, `PILOT.md` and `pilot-results.json` retain the failure and explain the correction. Production implementation and acceptance thresholds were not changed to obtain these results.

- [Frozen protocol](../benchmarks/handoff-audit/protocol.json)
- [Complete final records](../benchmarks/handoff-audit/results.json)
- [First completed records](../benchmarks/handoff-audit/prior-results.json)
- [Executable experiment](../benchmarks/handoff-audit/run.py)

## Reproduce

Run from the repository root. Use a fresh output directory; the script refuses to overwrite an earlier run. Dependencies and native prerequisites are documented in the project README. No private data or paid service is required.

```sh
uv sync --project sdk/python --all-extras --locked --python 3.12
export PATH="$PWD/sdk/python/.venv/bin:$PATH"
python scripts/bootstrap_native.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
python benchmarks/handoff-audit/run.py --out artifacts/handoff-audit-new
```

## Interpretation

These observations support the implemented workflow within the stated cases. They do not measure external user adoption, integration time saved, production reliability or overall superiority. Existing public-data studies and their negative outcomes remain separate evidence; this experiment does not replace or relabel them.
