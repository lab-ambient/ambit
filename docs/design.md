# Architecture and design

**Status:** target specification · **Revision:** 0.2 · **Maintainer:** Lab Ambient

Ambit connects multimodal model development to native deployment through a versioned model package. The Python SDK provides trainable fusion and export tools; the C++ Runtime executes exported models without Python.

This document defines the intended architecture, including capabilities beyond the current experimental alpha. The [implementation status](roadmap.md), [package contract](model-package.md), and [deployment guide](deployment.md) describe what the code supports today. Interfaces explicitly marked **proposed** are not current APIs.

## 1. Product model

Ambit has three parts:

| Component | Responsibility | Primary user |
| --- | --- | --- |
| SDK | Train, evaluate, fuse representations, and export packages | Model developer |
| Model package | Carry the graph, input/output contract, compatibility information, and validation cases | Shared deployment artifact |
| Runtime | Validate packages and execute them through a native library, CLI, or local API | Application developer |

Fusion is a component of the SDK. Its trained computation graph runs in the Runtime; the neural network is not reimplemented in C++. Packages may use custom fusion or a single input stream without adopting Ambit's fusion layers.

The development path is data and encoders → training and evaluation → package export and validation → native execution → application. Application developers can use an existing package without installing the SDK or retraining a model.

The fusion core produces representations. Task heads define classes, retrieval spaces, regression targets, or other application outputs. No activity, health condition, or device-specific class belongs in the core interface. Matching dimensions alone do not make two encoder representations compatible.

## 2. Motivation and scope

Multimodal teams repeatedly implement masks, missing-input handling, temporal alignment, feature interfaces, and failure tests. Ambit's intended contribution is a shared contract and deployment path across interchangeable fusion strategies.

ORBIT motivates changing sensor combinations, variable signal quality, and different sampling rates. The public interfaces must also work with other devices and public datasets. ORBIT hardware protocols are outside the core.

A wrapper around concatenation or cross-attention is insufficient justification for a separate framework. The project must demonstrate reduced integration work, explicit failure behavior, and reuse across tasks. No novelty or performance advantage is assumed.

The initial architecture targets windowed, stateless fusion of encoded inputs, two or three registered modalities, and a fixed output-token budget. At least one complete package should include preprocessing, encoders, fusion, and a task head.

The current alpha is narrower: fixed-shape ONNX graphs, prealigned windows, synthetic classification and regression examples, and CPU execution. It does not implement the full temporal contract below.

Out of scope for the initial release: arbitrary encoder compatibility, zero-shot fusion of unknown modalities, distributed inference, custom CUDA kernels, online learning, medical diagnosis, unrestricted streaming services, and a public model marketplace.

Continuous ingestion, ordering, watermarks, retries, and session caches belong to an external stream engine. A future stateful API requires a separate contract; modules must not silently retain cross-request state.

Robustness has two distinct meanings:

- **Engineering correctness:** shapes, masks, isolation, resource limits, and failure behavior can be tested against a contract.
- **Statistical reliability:** quality under missing inputs, noise, or distribution shift must be measured on defined datasets and perturbations. It cannot be guaranteed for arbitrary inputs.

## 3. System boundaries

```mermaid
flowchart LR
    A[Data and encoders] --> B[Python SDK]
    B --> C[Export and conformance checks]
    C --> D[Versioned model package]
    D --> E[C++ Runtime]
    E --> F[Application or local API]
```

```mermaid
flowchart LR
    A[Encoded modality batches] --> B[Validation and temporal filtering]
    B --> C[Projection and fusion]
    C --> D[Fused representations and validity]
    D --> E[Application task head]
```

| Layer | Ambit responsibility | Integrator responsibility |
| --- | --- | --- |
| Data | Schema validation and supported normalization interfaces | Licensing, pairing, clock mapping, subject identity |
| Encoding | Adapter contract and version compatibility | Encoder implementation, preprocessing, receptive-field declaration |
| Fusion | Trainable components, masks, alignment, missing-input policy | Configuration, training data, hyperparameters |
| Task | Output contract and test utilities | Heads, labels, losses, metrics, application actions |
| Serving | Documented execution and resource constraints | Scheduling, authentication, persistence, live capture |

## 4. Proposed representation contract

The types in this section describe the target contract. The current SDK uses tensor triples; consult its implementation and examples before integrating.

### ModalitySpec

Each registered modality declares its name, input dimension, encoder identifier and version, preprocessor version, temporal semantics, supported dtype, and quality-field definitions. Stable modality IDs come from configuration, not dictionary iteration order.

Changing an encoder changes its representation contract even when dimensions remain equal. Unsupported signatures must fail compatibility checks; the runtime must not truncate features, pad dimensions, or initialize replacement projections silently.

### ModalityBatch

| Field | Type or shape | Meaning |
| --- | --- | --- |
| `tokens` | float `[B, Tm, Dm]` | Encoded representations; lengths and widths may differ by modality |
| `valid_mask` | bool `[B, Tm]` | `true` means usable; invalid positions do not enter statistics or attention |
| `evidence_start_us`, `evidence_end_us` | int64 `[B, Tm]` | Full raw-input interval on which each token depends |
| `available_at_us` | int64 `[B, Tm]` | Availability on the declared replay or serving timeline |
| `sample_ids` | ordered list of length `B` | Shared sample or session-window identity across modalities |
| `encoder_signature` | string | Versioned encoder, preprocessing, and feature definition |
| `quality` | optional float `[B, Tm, Q]` | Defined quality features, not necessarily probabilities |
| `quality_known` | optional bool `[B, Tm, Q]` | Whether each quality feature is known |
| `clock_id` | string | Common mapped clock domain |

Quality fields must declare units, range, and computation. Unknown quality is distinct from zero quality or high quality. Quality derived from evaluation labels is invalid input.

Batch rows must correspond across modalities. Adapters must verify sample IDs rather than infer pairing from array positions. Padding timestamps are excluded from comparisons.

The target contract permits empty sequences and treats omitted modalities as equivalent to all-false masks after normalization. Current fixed-shape packages instead require declared tensors with finite placeholders and false masks. A zero-valued observation with a true mask is valid data.

### FusionRequest

A proposed request contains streams, sample IDs, query start/end times, decision time, mode, schema version, and resource limits. Times are per sample.

In `causal_online` mode, usable evidence must end no later than the query endpoint and be available by the decision time. The query endpoint cannot exceed the decision time. History and freshness policies also apply.

An encoder processing an entire recording bidirectionally must declare that full receptive field, including for tokens positioned near the start. Validation can check declarations, not discover every incorrect upstream claim; adapter tests remain necessary.

`offline_bidirectional` permits offline context. Reports must distinguish it from online evaluation.

### FusionOutput

The target representation output is `tokens [B, K, D]`, with `K` and `D` fixed by the checkpoint. Associated metadata includes output masks, per-sample status, reason codes, evidence intervals, source presence and age, schema/model/configuration versions, and diagnostics.

Latent tokens may attend to the same query window; they are not necessarily consecutive time segments. Evidence intervals describe available inputs, not causal attribution. Attention weights are not causal explanations.

Proposed statuses are `valid`, `degraded`, and `unavailable`. Structural errors and numerical failures are errors, not unavailable observations. `degraded` identifies a validated fallback path, not a guarantee of correct prediction. The current package profile exposes validity and unavailable status without the full degradation policy.

Task heads must not present predictions from invalid representations as usable results. Generative-model adapters require trained projections and the destination model's input contract.

## 5. Temporal alignment

The target approach uses fixed query windows and time-aware features rather than forcing every modality onto a common sampling rate.

Processing order:

1. Verify sample pairing and clock domains.
2. Validate evidence intervals.
3. Filter or reject future, late, and stale tokens according to policy.
4. Apply validity masks.
5. Project features and encode relative time.
6. Fuse the remaining representations.

Time features should encode relative position, duration, and observation age. Subtract int64 timestamps before scaling; converting large absolute timestamps directly to float32 loses precision.

Strict mode rejects temporal violations. An explicitly configured exclusion policy may remove invalid tokens but must report counts and reasons. It must never move timestamps silently.

Inputs must share a mapped clock domain. Unknown mappings or excessive clock error prevent alignment. Synthetic time-shift experiments do not establish correction of real device drift.

Late evidence does not mutate an already published output. Recompute under a new revision and preserve the old result's identity. Online evaluation must simulate arrival time as well as event time.

## 6. Fusion strategies

All strategies share the output contract, but their representation spaces are not interchangeable. Changing a strategy or checkpoint requires retraining or validating downstream heads.

### Pooled concatenation

Pool valid tokens within each modality, project to a common dimension, concatenate in registered order with presence information, and map to `K × D` outputs. The target design also carries quality-known metadata.

This is the baseline against which more complex fusion must justify its cost. Report parameter count, training budget, and output budget for each configuration.

### Quality gating

Compute gates over valid pooled representations. The target gate inputs may include observable quality, age, and missingness. Missing sources receive zero weight; normalization includes only valid sources.

All-missing samples take an explicit unavailable path. Unknown quality needs a separate encoding in the full contract. Learned gates are not assumed to decrease monotonically with noise; that behavior requires measurement.

### Latent cross-attention

Project input tokens, add modality information and, in the target temporal profile, relative-time features. A fixed set of learned queries attends to valid inputs.

Attention cost depends in part on the product of output queries and input tokens. End-to-end latency and memory still require measurement. The default over-limit policy is rejection; any truncation or downsampling is an explicit approximation with a quality evaluation.

## 7. Failure semantics

This table defines target behavior. Temporal, subset-policy, and rich typed-error handling are not fully implemented in the alpha.

| Condition | Target behavior | Required invariant |
| --- | --- | --- |
| Missing modality | Normalize to missing; execute only supported subsets | Equivalent to all-false mask |
| All inputs missing | Zero placeholders, invalid output, unavailable status | No valid prediction or nonfinite attention |
| Unsupported subset | Reject; explicit research override may label unsupported | Never label as validated support |
| NaN/Inf in valid tokens | Reject with safe location information | No nonfinite propagation |
| NaN/Inf in padding | Sanitize before arithmetic in SDK | Padding changes do not affect output |
| Shape, dtype, or device mismatch | Explicit error | No silent large copy or precision conversion |
| Batch identity mismatch | Reject | No cross-person fusion |
| Unknown clock or future evidence | Reject or explicitly exclude | Accurate violation diagnostics |
| Resource limit exceeded | Reject before execution where possible | No silent truncation |
| Allocation or operator failure | Return an error | Never return a previous result |
| Unknown encoder | Compatibility error | No new projection initialized at inference |
| Unknown or invalid quality | Preserve unknown state; reject invalid ranges | Missing quality is not a perfect score |
| Stale evidence | Invalidate and report age | Never refresh an old observation's timestamp |
| Interrupted request | Discard partial result | No shared-session contamination |

The native JSON profile rejects nonfinite serialized inputs, including padding. SDK sanitization does not imply that the transport accepts nonstandard JSON numbers.

Errors should carry a code, field, sample index where appropriate, and a safe summary. Raw audio and feature contents must not be logged by default.

## 8. Numerical rules

Masks use `true = valid`. Backend adapters must translate operator-specific mask conventions, with semantic tests rather than shape-only checks. PyTorch's scaled-dot-product attention API also requires explicit inference dropout configuration; see the reference below.

Masked means divide by valid counts and handle empty sets separately. Invalid values must be replaced before arithmetic: multiplying NaN by zero does not remove it. Attention must have a defined all-invalid path.

FP32 is the reference profile. Lower precision needs a separate backend/configuration acceptance result, including accumulation and normalization policy. Evaluation disables stochastic dropout; perturbation experiments record seeds.

Cross-device results need not be bitwise identical. Define tolerances before evaluation and record dependencies, hardware, and kernels. Export currently checks FP32 results with absolute tolerance `1e-5` and relative tolerance `1e-4`.

## 9. Training and evaluation

Begin with frozen user encoders and train projections, fusion, and task heads. End-to-end encoder updates are an explicit experiment.

Training must record modality/token dropout distributions and supported subsets. Random dropout does not cover every real outage pattern. Do not claim exhaustive validation of all `2^M` subsets for large modality registries.

Exclude all-missing samples from supervised loss and report them in coverage statistics. If an entire batch is unavailable, skip the optimizer update and record why.

Tasks define their own heads, losses, and metrics. Optional distillation or cross-subset consistency losses require separate ablations and must not leak teacher-only information into evaluation inputs.

Fit normalization, quality thresholds, rejection thresholds, and calibration on training/validation data only. Split by subject, session, time, and original recording as appropriate, checking overlapping windows and near duplicates. Perturbations that change the true task semantics cannot reuse labels without justification.

Record dataset manifests and licenses, split hashes, encoder versions, configuration, seeds, source commit, dependencies, weights, logs, and model cards. Do not redistribute datasets or weights without verified rights.

## 10. Native execution and compatibility

Training checkpoints are not runtime inputs. Export produces a graph and versioned package; native execution does not load Python, pickle, or package-provided scripts.

C++ owns package and request validation, backend invocation, output validation, and error wrapping. Neural computations remain in the ONNX graph. Shared schemas and golden cases prevent independent implementations from drifting.

The target loader checks package/schema versions, modality registry, encoder signatures, dimensions, normalization, supported subsets, graph bindings, and backend capabilities. Important compatibility fields must not be silently overridden.

ONNX Runtime is the execution engine. The initial supported profile is CPU FP32 with a pinned dependency and opset. GPU, mobile, and low-precision execution each need a distinct support matrix. Backend fallback must be explicit and report the actual backend.

Requests must not mutate caller inputs or retain hidden state. Threading and concurrency guarantees are documented per implementation; the current instance serializes inference. Future caches must include subject/content, encoder, and configuration identity.

Static input limits cannot bound every intermediate allocation or execution time. Cancellation does not necessarily preempt a backend kernel. A timeout must prevent stale output from being committed to another request, not imply compute has stopped.

## 11. Proposed SDK interface

The following is a target API, not executable alpha code. Use [the synthetic example](../examples/synthetic/train_export.py) for the current API.

```python
fusion = FusionModel.from_config(config)
request = FusionRequest(
    streams={"audio": audio_batch, "motion": motion_batch},
    sample_ids=sample_ids,
    query_start_us=start,
    query_end_us=end,
    decision_time_us=decision_time,
    mode="causal_online",
)
result = fusion(request)
usable = result.valid_mask.any(dim=1)
predictions = task_head(result.tokens[usable], result.valid_mask[usable])
```

Proposed public objects: `ModalitySpec`, `ModalityBatch`, `FusionRequest`, `FusionOutput`, `FusionConfig`, `FusionModel`, and `FusionError`.

A new encoder supplies representations, actual temporal receptive fields, a signature, and adapter contract tests. A new task adds a head, loss, and metrics without changing the core. A new fusion strategy must satisfy the same validity and empty-input rules.

## 12. Cross-task validation

The complete release target includes two independently trained real-data examples:

- Synchronized acceleration/angular-velocity inputs with an activity-classification head. Classes live only in the example package.
- Truly paired audio/video clips with a retrieval objective. Dataset, encoders, licenses, positive/negative construction, and duplicate controls must be documented.

Both must share the core contracts, missing-input semantics, and conformance protocol, and execute through the same Runtime without core changes. Different configurations and checkpoints are expected; a common runtime does not imply a common embedding space.

The alpha includes synthetic classification/regression and a real DSADS paired-sensor classification study. These establish an executable cross-task path and scoped sensor evidence, not a second real task or audio/video retrieval validation. If the second real task requires core changes, document the incompatibility and revise the contract before expanding scope.

## 13. Verification and release gates

### Engineering invariants

- Invalid padding does not affect valid outputs or gradients.
- Modality identity and parameter binding do not depend on request ordering.
- Missing inputs have deterministic semantics; all-empty input is finite and unavailable.
- Batched and individual evaluation agree within tolerance without sample mixing.
- Temporal policies reject or explicitly exclude future/late evidence.
- Dtype, size, clock, and compatibility violations produce expected errors.
- Repeated calls and interrupted requests do not retain hidden state.
- Every trainable strategy has finite-gradient and training checks.

Use unit, property, fault-injection, and schema-fuzz tests where applicable. Do not widen tolerances merely to hide a regression.

### Statistical evaluation

Evaluate full inputs, supported missing subsets, random and contiguous outages, noise levels, timestamp shifts, unknown quality, subject/device shifts, and sequence lengths.

Report task quality, coverage, unavailable rate, selective risk, calibration where relevant, and worst subgroup performance. Do not report only accuracy after dropping failed samples. Include single-modality and simple-fusion baselines, plus negative results.

### Performance evaluation

Record hardware, dependencies, dtype, batch/sequence/output dimensions, modality count, warmup, repetitions, and concurrency. Report median and p95 latency, variability, and memory. Synchronize accelerator timing when relevant.

Separate encoder, alignment/projection, fusion, task-head, and end-to-end costs. Precomputed features do not eliminate encoder cost in deployed systems. Compare equal output budgets and disclose parameter/training-budget differences.

### Blocking failures

Cross-sample pairing errors, future leakage, valid predictions from empty inputs, nonfinite propagation, cross-user contamination, silent truncation, and undetected checkpoint incompatibility block the corresponding supported release profile.

Unproven statistical benefit does not prevent an explicitly experimental release. It does prevent superiority or production-reliability claims.

## 14. Observability and privacy

Target diagnostics include received/used token counts, per-modality missing/stale counts, coverage, rejection reasons, strategy, model signature, and execution time.

Do not log raw data, embeddings, or identifiable sample IDs by default. Hashes and short-lived correlation IDs may reduce exposure but are not proof of anonymization. Retention, deletion, and access control belong to the serving environment.

Separate metadata-only traces from explicitly enabled feature-bearing debug traces. Health and audio examples should use synthetic or appropriately licensed public data.

## 15. Relationship to existing systems

| System | Reused capability or boundary | Ambit's intended contribution |
| --- | --- | --- |
| PyTorch | Tensors, autograd, attention | Shared multimodal representation and failure contracts |
| Transformers processors | Model-specific input preparation | Fusion of user-encoded representations; no replacement for model processors |
| MediaPipe | Streaming synchronization concepts | Trainable representation fusion and common failure evaluation |
| vLLM | Model serving and multimodal processing | Potential integration, not a replacement serving engine |
| Ambient Stream Engine | Ingestion, sessions, scheduling | One-window fusion and package execution |
| ModuleBench / TraceBench | Perturbation and system experiments | Component under evaluation |
| Distill | Teacher/student training | Optional fusion teacher; separate losses and experiments |
| TokenBudget / Precision | Compression and numerical policy | Future explicit approximation plugins |
| SplitGuard / StateCheck | Leakage and execution audits | Shared test principles without prerequisite projects |

The Lab Ambient project names beyond Ambit describe research directions, not dependencies or shipped integrations.

## 16. Repository and distribution

The current repository separates `sdk/python/ambit_sdk`, `runtime`, `schemas`, `conformance`, `tests`, `examples`, and `docs`. SDK and Runtime remain independently installable while sharing package compatibility rules.

CMake builds the Runtime. Python dependencies do not enter its distribution. Linux x64 and macOS arm64 are CI targets; other platforms require independent validation.

Prebuilt distributions are planned. Each must state native dependencies, linking choices, licenses, and reproduction steps. “No Python at runtime” does not mean “no native dependencies.”

Source code uses Apache-2.0. Weights, datasets, and backend dependencies retain their own licensing and redistribution requirements.

## 17. Model package design

A package is a versioned directory; compression is a transport concern. Local loading must not depend on a registry.

Current formats `0.2` and `0.3` use a self-contained ONNX graph and JSON golden cases; `0.3` also requires declared input semantics. The target design may add binary tensors with explicit dtype, shape, offset, byte length, byte order, and hashes. Such an addition requires format versioning and overflow/bounds checks; it is not implemented now.

Target manifest categories:

| Category | Contents |
| --- | --- |
| Identity | Package format and artifact version, name, content identity |
| Compatibility | Runtime API and backend support |
| Graph | Location, opset, input/output bindings |
| Tensors | Dtypes, dimensions, units, limits, semantic meaning |
| Modality registry | Encoder signatures, stable IDs, supported subsets |
| Preprocessing | Versioned operations, parameters, ordering |
| Temporal policy | Clock, causality, receptive field, freshness |
| Resources | Input bounds and measured target environment |
| Task | Head type, labels or representation-space version |
| Artifacts | Relative paths, sizes, SHA-256 hashes |
| Validation | Golden cases, tolerances, report version |
| Provenance | Model/data licenses, training sources, limitations |

Content identity must avoid self-referential hashing. The current runtime reports the manifest hash, whose artifact records cover package files. Hashes detect changes; they do not authenticate publishers. Signing and remote trust policy are separate future work.

Two intended profiles:

- `end_to_end`: declared raw input format through preprocessing, encoding, fusion, and task output.
- `feature_only`: externally encoded inputs with explicit encoder compatibility. It must not be described as self-contained raw-input inference.

Prefer a single graph initially. Multi-graph DAG execution is deferred. Preprocessing outside the graph would need an implemented, versioned allowlist. Packages must not execute arbitrary Python, shell, or native plugins.

Classes may be fixed within a package; they are not fixed in the Runtime. Representation packages must declare normalization and space identity so incompatible embeddings are not compared as if interchangeable.

Validate paths, sizes, and hashes before creating the backend session. Reject traversal, symlinks, missing/undeclared artifacts, and unsupported external-weight references. The current implementation only supports self-contained graphs. A native runtime is not a sandbox: run reviewed models and use process isolation where required.

## 18. Runtime interfaces

The target pipeline is package validation → backend creation → request validation → temporal/missing policy → preprocessing → execution → output validation. The alpha delegates preprocessing to the graph and requires prealigned windows.

The C ABI uses opaque handles and explicit string ownership. Exceptions must not cross the ABI boundary. Copying inputs is the initial correctness baseline; zero-copy APIs require separate lifetime and device-synchronization rules.

Current CLI:

```bash
ambit inspect ./model-package
ambit validate ./model-package
ambit run ./model-package --input ./request.json
ambit serve ./model-package --port 8080
```

The current local service exposes `GET /v1/health`, `GET /v1/model`, and `POST /v1/infer`. It binds to loopback. Authentication, TLS, process isolation, cancellation, and hard inference deadlines are not implemented production features.

The target response includes request identity, package identity, actual backend, status, payload, evidence intervals, and structured errors. The alpha has a narrower response documented in the package/deployment guides. Transport adapters must preserve tensor and mask semantics.

## 19. Export and conformance

The target export path is training → evaluation/freeze → graph export → structural checks → package assembly → backend compatibility → golden cases → task regression → distribution.

1. Freeze inference behavior and establish checkpoint-to-package provenance.
2. Use finite placeholder inputs and false masks where zero-length attention is unsupported.
3. Reject unsupported Python-dependent behavior; do not silently fall back to Python execution.
4. Include normal, missing, empty, boundary, and invalid cases appropriate to the declared profile.
5. Compare shapes, validity, and numerical values, not only final predicted labels. Add intermediate checks when needed to locate divergence.
6. Treat quantization and other backends as separate variants with their own tolerances and quality reports.
7. Record dependencies, unsupported operators, shape limits, actual backend, environment, and measured resources.

Shared cases define behavioral equivalence; implementation languages need not share source. Keep the initial operator surface narrow enough to maintain and test.

## 20. Milestones and acceptance

| Milestone | Deliverable | Acceptance target |
| --- | --- | --- |
| M0: contract feasibility | Schema, minimal model, native loader | Establish export/operator/mask behavior and supported versions |
| M1: SDK and package | Fusion, training, exporter, golden cases | Train and export a complete real-data model |
| M2: native alpha | Runtime, CLI, validation | Inference and conformance without Python on the execution path |
| M3: operational hardening | Fault tests, native API, service, performance report | Verify declared temporal, missing-input, resource, and concurrency behavior |
| M4: broader release | Second real task, documentation, binary distributions | Same Runtime, no core changes, measured platform support |

The experimental alpha demonstrates the M2 execution path and selected later interfaces; it does not imply completion of earlier real-data targets or all later gates.

A broader release must demonstrate complete model execution, cross-language agreement, real cross-task reuse, package rejection behavior, long-running resource stability, measured performance, and successful integration by a developer outside the core implementation team.

Installation simplicity is a product goal. Ollama is a reference for developer experience, not a claim of equivalent ecosystem, model coverage, or maturity.

Reconsider scope if useful packages cannot be legally distributed, export effort exceeds user benefit, tasks cannot share contracts, complex fusion fails simple baselines, or existing tools already satisfy the need.

## 21. Decisions and open work

Confirmed: one development-to-deployment system; independent SDK and Runtime installation; shared package format; application-owned classes; Python training/export; C++ deployment; initial ONNX Runtime backend; cross-language conformance.

Current implementation choices include opset 18, ONNX Runtime 1.23.2, CPU execution, fixed shapes, in-graph preprocessing, prealigned windows, and bounded JSON tensors. These are profile constraints, not permanent architectural requirements.

Open work includes licensed real datasets, encoder selection, full temporal/quality semantics, supported-subset policies, dynamic-shape profiles, benchmark workloads, binary distribution, and production serving.

Future accelerator/mobile paths must independently validate operators, builds, resources, adapters, and device behavior. Rust bindings or another backend may be useful later; maintaining multiple native cores before establishing value would add unnecessary cost.

The operational meaning of robustness is conformance within a published support boundary, detectable failure outside it, and honest uncertainty about statistical generalization. Native compilation alone establishes neither real-time performance nor clinical suitability.

## References

These upstream references provide implementation context; Ambit's interfaces and acceptance criteria are defined by this repository.

- [PyTorch scaled-dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [Transformers multimodal templates](https://huggingface.co/docs/transformers/main/chat_templating_multimodal)
- [MediaPipe synchronization](https://developers.google.com/edge/mediapipe/framework/framework_concepts/synchronization)
- [vLLM multimodal processing](https://docs.vllm.ai/en/stable/design/mm_processing/)
- [ONNX Runtime APIs](https://onnxruntime.ai/docs/api/)
- [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/)
- [ONNX Runtime mobile deployment](https://onnxruntime.ai/docs/tutorials/mobile/)
- [ExecuTorch C++ Runtime](https://docs.pytorch.org/executorch/stable/using-executorch-cpp.html)
- [Ollama model import](https://docs.ollama.com/import)
