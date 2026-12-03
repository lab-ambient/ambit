# Model-package contract draft 0.1

The package is the boundary between SDK and Runtime. `schemas/model-package.schema.json` describes the initial distribution contract; native execution bindings will be frozen in M0.

A package has a JSON manifest and declared files. Each artifact declares a relative POSIX path, exact byte size and SHA-256. The graph must be one declared artifact. Paths cannot traverse parents or reference symlinks. Files not in the manifest (except manifest.json) are rejected by the prototype validator.

Required metadata includes profile (`end_to_end` or `feature_only`), package version, graph/opset, encoder/modalities, input/output schemas, preprocessing, runtime compatibility, resource limits and temporal policy. These nested execution contracts are currently draft objects; the validator does not claim full semantic validation of them.

The Python checker uses a 1 MiB manifest limit, rejects duplicate JSON keys and non-finite constants, and hashes files incrementally. Verification is for a stable local directory, not a security sandbox or protection against concurrent file replacement. SHA-256 verifies integrity, not publisher trust.

ONNX external-data references, graph operator/shape support and numerical output checks require the upcoming backend validator. Do not run an untrusted model merely because this checker passes.

No real model weights are shipped in the scaffold. `conformance/` builds tiny opaque fixture files solely to test package integrity. They are not ONNX models and are never executed.
