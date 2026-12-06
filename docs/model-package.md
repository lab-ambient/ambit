# Model-package contract: formats 0.2 and 0.3

The package is a local immutable directory, not executable Python. It includes `manifest.json`, one self-contained `pipeline.onnx`, request/expected-output JSON test cases and a model card. Every non-manifest file must be declared with a normalized relative path, byte size and SHA-256.

Format 0.3 adds mandatory [declared input semantics](input-semantics.md) to every graph input and request. The example below is the legacy 0.2 request; 0.3 also requires the `semantics` map. Rebuild C++ consumers against the updated header/runtime when adopting the extended TensorView.

The base manifest includes package name/version, format `0.2` or `0.3`, profile, opset 18, graph path, tensor input/output maps, runtime API `0.2`, resource profile, `in_graph` preprocessing, `prealigned_window` temporal policy, task metadata and golden-vector tolerances. See [the schema](../schemas/model-package.schema.json). SDK and native loading reject unsupported minimum backend versions, malformed tensor specifications, invalid tolerances, duplicate/unsafe golden-case names, and undeclared golden files. Output tensors share a batch dimension; `valid` must be bool `[B]`. Tensor element limits apply to the product of dimensions, not only each dimension.

Input/request representation:

```json
{"inputs":{"example":{"dtype":"float32","shape":[1,2],"data":[0.1,0.2]}}}
```

Requests contain exactly an `inputs` object; each tensor contains exactly `dtype`, `shape`, and `data`. Shape dimensions must be JSON integers. `data` is flat row-major. Shapes and dtypes must match the package exactly; missing graph inputs, extra names, duplicate JSON keys and non-finite inputs are rejected. The runtime does not accept file paths or URLs in requests. Quality and mask meanings are defined by each model. The example fusion treats mask false as absent and emits `valid=false` if all inputs are absent.

Output includes `outputs` using the same tensor representation, per-sample `status` derived from the model's bool `valid` output, `backend` and `manifest_sha256`. The manifest hash identifies these manifest bytes, not a signature or independent proof of model correctness. `valid` is a model contract, not prediction confidence.

Golden cases compare values with bounded atol/rtol and masks exactly. They are checked by both Python export and the native `validate` command. Model authors control their vectors; independently evaluate unfamiliar packages.

The SDK checker also reads legacy scaffold format `0.1`, which cannot be executed by Runtime. SDK contract validation checks metadata/integrity; native loading additionally verifies actual graph bindings. Neither is a sandbox. External-data graphs, custom plugins and preprocessing scripts are unsupported. Models are loaded from verified graph bytes, not an arbitrary path resolved by the ONNX graph.

Keep package files stable during validation and execution. The checks do not defend against concurrent malicious filesystem replacement. Paths cannot traverse parents or reference symlinks. Hashes protect integrity, not publisher identity.

## Exporting your model

`ambit_sdk.export.export_package` accepts an ordered input mapping and a model returning `(values, valid)`. Values must be float32 with a leading batch dimension; validity is bool `[B]`. Inputs and golden cases must have identical fixed shapes and dtypes. Case names use letters, digits, underscores or hyphens; `normal` is reserved for the reference input.

The exporter deep-copies the model and copies detached CPU inputs, preserving caller devices, training modes, parameters and autograd history. Custom modules must support Python deep copying and ONNX export. Set `profile="feature_only"` when encoders remain outside the graph. Supply `model_card=` with your training provenance, evaluation and licensing information; the default card makes no dataset or accuracy claims.

Validation runs before publishing the staging directory. Failures clean up staging files; existing destinations are never intentionally overwritten. Concurrent writers to the same destination are unsupported. The pinned export path currently uses PyTorch's legacy ONNX exporter, which emits deprecation warnings; migration requires the same native conformance checks.
