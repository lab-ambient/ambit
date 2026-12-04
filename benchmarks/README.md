# Reproducible Ambit experiments

Ambit uses ONNX Runtime for inference. These studies measure **paired-input behavior, native
handoff and the cost of the runtime contract**. They do not assume a faster inference kernel
or a novel fusion algorithm. Every arm and seed is reported, including failures.

## Real paired sensors: five body locations

[UCI Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily%2Band%2Bsports%2Bactivities)
contains synchronized data from torso, right/left arms and right/left legs. Each unit has
accelerometer, gyroscope and magnetometer axes. The study uses the provided 125-sample windows;
it does not synthesize sensor pairing or claim automatic clock alignment.

```sh
uv sync --project sdk/python --all-extras --locked --python 3.12
export PATH="$PWD/sdk/python/.venv/bin:$PATH"
python scripts/bootstrap_native.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAMBIT_BUILD_BENCHMARKS=ON
cmake --build build --parallel 4
python benchmarks/fusion/study.py --out artifacts/fusion-study
```

Preparation downloads the 163 MB archive and verifies the pinned SHA-256. No GPU or API key
is required. Use a fresh output folder. Models and input data remain in ignored artifacts;
the repository contains source, protocols and result records, not pretrained weights.

- Train subjects 1–4; validation 5–6; test 7–8. Train-only per-channel normalization is included
  in every exported graph. The task head defines all 19 classes outside the runtime.
- Five arms × two seeds: hand-written concat trained clean, hand-written concat with sensor
  dropout, SDK concat with identical dropout, SDK gated dropout, SDK latent dropout.
- The manual-dropout control and SDK concat have identical active initialization, equations,
  batch order and masks. Matching outcomes are evidence of implementation equivalence, **not
  an accuracy advantage over hand-written PyTorch**. Dropout is a conventional training method.
- Fixed 16 epochs; no best-checkpoint/seed selection. All training finishes before any test
  outputs are evaluated. Every arm uses five independent small Conv1D encoders. Fusion
  strategies differ in active parameter counts; these counts are reported.
- Report clean, five single-location losses, both arms lost, both legs lost, torso-only,
  all-empty and standardized noise. Empty inputs have zero coverage and null accuracy;
  predicting class zero is not treated as successful sensing. Masks are caller-supplied;
  Ambit does not detect physical outages automatically.
- Missing inputs use finite train-mean placeholders with false masks. Labels are assumed
  unchanged under simulated loss/noise. These are not measured real radio failures, clock
  drift, clinical validation or exhaustive subset guarantees.
- Every model is exported at batch 1, then checked natively on normal/missing/empty reference
  cases. Export and native-conformance failures remain in the record. This native check
  is separate from full-test-set task accuracy, which is measured in PyTorch.

Frozen [fusion protocol](fusion/protocol.json). The DSADS test subjects were used in prior
Kerneloom studies: this is a new model comparison, **not a fresh external cohort**. Cross-host
training may produce different weights; model hashes and results are separate per platform.

Dataset attribution: Billur Barshan and Kerem Altun (2010),
[DOI 10.24432/C5C59F](https://doi.org/10.24432/C5C59F), CC BY 4.0. Normalization, masking,
model training and evaluation are the modifications in this study. Original source data is
not redistributed. Study code is Apache-2.0; trained experimental artifacts are not a
certified sensor model release.

## Native cost, conformance and recovery

After building with `AMBIT_BUILD_BENCHMARKS=ON` and preparing the synthetic examples:

```sh
python examples/synthetic/train_export.py --output artifacts
python benchmarks/native/run.py --out artifacts/native-study \
  artifacts/classification artifacts/regression \
  artifacts/fusion-study/ambit_concat_dropout-seed-7/package \
  artifacts/fusion-study/ambit_gated_dropout-seed-7/package \
  artifacts/fusion-study/ambit_latent_dropout-seed-7/package
```

Each package runs in a fresh worker. Its three arms share the **exact graph and native ORT
library**, one intra/inter-op thread, sequential execution and default ORT optimizations:

| Arm | Included work |
|---|---|
| `direct_ort_tensors` | Resident tensors → ORT → output tensors; compute-path lower bound |
| `direct_ort_json` | Parse the same JSON → convert tensors → ORT → same JSON output schema |
| `ambit_json` | JSON transport plus package/request/output contracts, explicit status and provenance |

The minimal JSON baseline deliberately has fewer validation checks. It is not a production
server. A difference against it measures implementation/contract cost, not inference-engine
quality. Each arm has 100 warmups and 1,000 invocations per round, seven shuffled rounds;
all samples, p50 and p95 are saved. Timing repeats the normal reference request for each package;
it is not the full-dataset latency distribution. Warming excludes loading and startup. No network, capture,
clock alignment or request concurrency is timed.

Then execute 10,000 alternating golden inputs and insert 100 malformed-shape requests. Every
valid response must match the direct reference, including immediately after an error. Capture
RSS before/after and every 1,000 requests. Both sessions remain loaded, so process RSS is
**not an isolated framework memory comparison**. An RSS plateau in this finite workload does
not prove the absence of all leaks. Constructor durations are single observations, not
statistically established cold-start advantages.

Frozen [native protocol](native/protocol.json). The direct baseline links the same pinned
native ORT 1.23.2 as Ambit; it does not compare Python ORT 1.32.0 against native 1.23.2.
[ORT threading documentation](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).

The manual `reproduce-benchmarks` GitHub Actions workflow runs the full training and native
sequence on Linux. Result records retain protocol hashes, source revisions, environments,
model hashes, failures and timings. No quality or speedup threshold is changed after results.

## Published records

[Complete tables](https://lab-ambient.github.io/ambit/benchmarks.html) and [machine-readable summaries](summary.json)
are derived by `publish.py` from `results/*.json`. Each record links a lossless gzip with both
compressed and uncompressed hashes. Raw logs retain every seed, condition, round and failure.
Linux reproduction: [Actions run 47268307689](https://github.com/lab-ambient/ambit/actions/runs/47268307689).
The source state and model hashes are recorded; each platform trains separately.
