# Implementation status

## Implemented experimental alpha

- PyTorch concat, gated and latent fusion; explicit masks and all-empty zero outputs.
- SDK causal-window helper (separate from native inference).
- Synthetic classification and regression training/export examples; seeds and metrics reported.
- ONNX opset-18 self-contained packages with fixed input shapes, hashed artifacts and golden vectors; optional format 0.3 enforces declared unit, preprocessing and feature-schema identities across JSON and typed C++ calls.
- C++ ONNX Runtime CPU execution, inspect/validate/run, loopback service, checked typed-tensor C++ API, relocatable CMake package and experimental C ABI.
- Shared numerical cases, input/package fault tests, concurrency checks, install checks and CI configuration.
- Ten-model DSADS paired-sensor studies on ARM/x86, matched native ORT controls and 10,000-request recovery soaks.
- Apache-2.0 and contributor/security documentation.

## Before a broader release

1. Maintain Linux/macOS CI and installed-wheel checks; build reproducible distributable binaries.
2. Extend the paired-sensor DSADS study to new external cohorts, real outage distributions and paired audio/video. The second synthetic task is not a substitute for a second real task.
3. Implement the full time/quality/availability contract across SDK and native code, including explicit clock mapping and supported missing-subset policies.
4. Add dynamic-shape and variable-modality profiles with backend capability checks.
5. Extend the completed tensor-native parity/latency study to live ingestion, concurrent clients and longer production-like sessions; measure external developer integration effort.
6. Harden service error mapping, process isolation, deadlines and lifecycle management before production serving.

## Deferred

Public model registry, arbitrary models/LLMs, mobile/accelerator backends, distributed execution, online learning and custom kernels. No performance advantage over existing frameworks is claimed.
