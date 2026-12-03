# Ambit implementation roadmap

## Current local foundation

- Single Git repository with independently installable SDK and native runtime directories.
- Versioned package contract, Python manifest/artifact checks, negative contract tests.
- Native C++17 CLI builds without Python; inference commands explicitly unavailable.
- Full architecture migrated from the library design and named Ambit.

## M0 — Export feasibility

Choose one legal continuous dataset, one small model, one target platform and fixed dependency versions. Test ONNX export, masks, dynamic lengths, empty-input handling and operator support. Lock an opset and resource limits only after this experiment.

## M1 — End-to-end package

Implement trainable fusion adapters, training example, export and package builder. Include preprocessing, encoder, fusion and task head in the first deployable package. Generate positive and negative golden vectors.

## M2 — Native execution

Implement package/schema validation in C++, ONNX Runtime backend, task-independent input/output binding and actual CLI inspect/validate/run. Compare native and Python outputs. Test in an environment without Python.

## M3 — Robust execution and API

Implement bounded resources, error protocol, concurrency, optional loopback-only service and performance/fault tests. Test package damage, missing inputs, invalid timestamps and cancellation behavior.

## M4 — Cross-task release

A second task must export and run without modifying the runtime core. Publish only verified platforms and measured performance. Confirm code/model/data licenses before public release.

## Deferred

Public model registry, pull/push, arbitrary LLM adapters, mobile backends, custom kernels and distributed serving. No schedule or performance multiplier is promised before M0.
