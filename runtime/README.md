# Ambit Runtime

C++17 native deployment component. First backend: ONNX Runtime (not yet integrated).

The current binary implements help/version only. Run/serve commands fail explicitly. It does not load Python or pretend to execute a model.

Public C ABI, tensor ownership, error codes, package loading and backend binding are specified in ../docs/design.md and remain implementation work. Do not expose the internal CLI scaffold as a stable API.
