# Implementation status

## Implemented experimental alpha

- PyTorch concat, gated and latent fusion; explicit masks and all-empty zero outputs.
- SDK causal-window helper (separate from native inference).
- Synthetic classification and regression training/export examples; seeds and metrics reported.
- ONNX opset-18 self-contained packages with fixed input shapes, hashed artifacts and golden vectors.
- C++ ONNX Runtime CPU execution, inspect/validate/run, loopback service, C++ API and experimental C ABI.
- Shared numerical cases, input/package fault tests, concurrency checks, install checks and CI configuration.
- Apache-2.0 and contributor/security documentation.

## Before a broader release

1. Run CI on advertised targets and resolve platform differences; build reproducible distributable binaries.
2. Select licensed real continuous IMU and paired audio/video datasets. The current second synthetic task is not a substitute for a real cross-modal benchmark.
3. Implement the full time/quality/availability contract across SDK and native code, including explicit clock mapping and supported missing-subset policies.
4. Add dynamic-shape and variable-modality profiles with backend capability checks.
5. Measure end-to-end performance and long-running resource usage on representative workloads.
6. Harden service error mapping, process isolation, deadlines and lifecycle management before production serving.

## Deferred

Public model registry, arbitrary models/LLMs, mobile/accelerator backends, distributed execution, online learning and custom kernels. No performance advantage over existing frameworks is claimed.
