# Changelog

## 0.1.0-alpha.1 — unreleased

### Reproducible paired-sensor and runtime evidence

- Fixed DSADS protocol: five fusion/training controls, two seeds, subject-separated training and test, complete missing-input metrics.
- Hand-written dropout control with matching initialization, computation and gradients; all model/seed outcomes retained.
- Native ORT compute-only and JSON controls using the same graph/library as Ambit, with seven timing rounds and full raw samples.
- 10,000-request recovery/RSS soaks per package, including invalid requests and post-error output checks.
- Linux reproduction workflow, evidence-integrity tests, full result tables and homepage visualizations.

### Correctness and integration hardening

- Fix masked-softmax underflow when valid logits fall below the old padding sentinel.
- Preserve caller model modes, parameters, devices, and input tensors during export.
- Validate export case names, fixed input/output contracts, and package profiles before publication; clean up failed exports.
- Align SDK/native checks for backend compatibility, tensor limits, validity shape, and golden-case metadata.
- Reject ambiguous request fields and noninteger dimensions; validate causal query timestamp types and bounds.
- Test every fusion strategy through native export conformance, HTTP recovery, and repeated C ABI failure/success cycles.
- Install and exercise the built wheel outside the checkout in CI, including training/export and native validation.

### Initial implementation

- Add concat, quality-gated and latent fusion modules with explicit masks.
- Add causal-window reference filtering and fixed-shape ONNX package export.
- Add reproducible synthetic classification and regression training examples.
- Add C++ ONNX Runtime CPU execution, package integrity/shape validation and golden-vector checks.
- Add native CLI, loopback HTTP service, C++ interface and experimental C ABI.
- Add negative tests, cross-language conformance tests, native build/install checks and CI.
- Add the Ambit brand banner, English architecture documentation, and a structured onboarding guide.
- Adopt Apache-2.0; document unsupported features and deployment limitations.

No tagged release, PyPI publication or pretrained production model has been published.
