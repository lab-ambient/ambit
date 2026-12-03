# Ambit Runtime

C++17 + ONNX Runtime 1.23.2 CPU backend, independent of Python at execution time.

Implemented: package validation, fixed-shape inference, golden-vector validation, CLI, local HTTP service, C++ API and experimental C ABI. See [deployment](../docs/deployment.md) for build/install requirements and limitations.

Supports package format 0.2, opset 18 and prealigned windows. This is an experimental development runtime, not a production sandbox or arbitrary-model deployment platform.
