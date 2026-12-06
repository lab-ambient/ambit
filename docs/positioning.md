# Ambit positioning and public copy

## Positioning

**Ship the model. Check the handoff.**

ONNX model packages and native validation for sensor-fusion workflows.

## Who it serves

Developers moving fixed-shape sensor-fusion models from Python into a native application, with input windows already aligned by the caller.

## Practical value

Carry the graph, tensor schema, validity rules and reference outputs through the Python-to-native handoff. Explicit missing-input behavior and package checks make integration assumptions inspectable.

## When to choose it

Use it when a shared package contract and reference checks would help your model and application teams work together. Direct ONNX Runtime is a simpler choice if your application already owns these checks and interfaces.

## Current boundary

Experimental alpha, built from source. Current execution is ORT CPU with fixed shapes. Capture, automatic clock alignment, mobile accelerators and production HTTP serving are outside the current implementation. Native execution still requires native dependencies.

## Evidence behind the claim

The DSADS study retains manual-dropout controls that match Ambit concat. Gains over clean-only training belong to the training recipe. Matched native measurements expose contract overhead rather than claiming faster inference kernels.

[Package contract](model-package.md) · [Implementation status](roadmap.md) · [Paired-sensor study](../benchmarks/README.md)

## Reusable public copy

Repository description:

> Package ONNX models with tensor contracts, artifact hashes and reference cases, then validate and run them through C++ using ONNX Runtime.

Directory or launch introduction:

> Carry the graph, tensor schema, validity rules and reference outputs through the Python-to-native handoff. Explicit missing-input behavior and package checks make integration assumptions inspectable. Experimental alpha, built from source. Current execution is ORT CPU with fixed shapes. Capture, automatic clock alignment, mobile accelerators and production HTTP serving are outside the current implementation. Native execution still requires native dependencies.

Feedback request:

> Try the documented workflow with your own supported inputs. Tell us what you were trying to do, where setup or integration failed, and whether the output was useful. Reproducible failures are useful feedback.

## Claims to avoid

A new inference engine; a pretrained sensing model; unique missing-sensor accuracy gains; automatic device capture or stream synchronization; production-ready serving.

Describe implemented capabilities as implemented, repository measurements as scoped measurements, and hoped-for user benefits as hypotheses until externally tested. Keep the baseline, hardware, quality rule and failure count beside performance claims. Do not turn a synthetic fixture, local multi-node demo or compilation check into a real-world deployment claim.

## Next validation priority

Have an external developer package an existing model and embed it in a native application; document the integration errors caught and work still required.

## New workflow experiment

16/16 injected contract or package faults were rejected across two synthetic tasks. All six normal, missing-input and empty-input controls passed the handoff. Both unit-scale errors were accepted: valid tensor shapes and hashes do not establish correct physical units.

Synthetic engineering cases. [Protocol and complete outcomes](positioning-experiment.md). External adoption and time-saving claims still need external validation.

## Implemented core improvement (December 6, 2026)

See [native-tensors](native-tensors.md) for the shipped feature, real-data comparison, measured costs and explicit limits. Preserve the earlier synthetic audits as separate engineering evidence.

## Current core capability update

See [input-semantics](input-semantics.md) for the new opt-in capability, its executable matched comparison, negative controls and adoption limits. Earlier experiment records above remain historical evidence; they do not imply superiority over equivalently configured tools.
