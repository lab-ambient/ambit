# Ambit

Ambit is Lab Ambient's experimental toolkit for ONNX model packaging and native handoff validation. It consists of a Python/PyTorch fusion SDK, versioned self-contained ONNX packages,
and a C++ Runtime using ONNX Runtime CPU. SDK and Runtime remain independently installable.

The public website serves developers and technical collaborators evaluating a runnable
source workflow. Their primary action is to follow the quick start, then inspect the package
contract or integrate the native Runtime. README serves developers arriving through GitHub.

Current product truth: trainable concat/gated/latent fusion, explicit validity masks, fixed
shapes, caller-prealigned windows, hashed artifacts, golden cases, native C++ / experimental
C ABI / CLI / loopback HTTP. No Python on the inference path does not mean no native dependencies.
All-empty inputs in supplied fusion components are invalid. Partial-input accuracy requires
training and evaluation. A scoped DSADS paired-sensor study and matched native ORT cost/recovery measurements are published.
Manual dropout matches SDK concat: no unique learning algorithm or faster-kernel claim. Automatic
clock alignment, production serving and accelerator support remain outside current capabilities.

Kerneloom is the related offline ONNX optimization project. Its bridge can export compatible
graphs to Ambit with conformance gates. The projects share a visual language; their mechanisms
and compositions remain distinct.

## Public positioning contract

ONNX model packages and native validation for sensor-fusion workflows.

Primary audience: Developers moving fixed-shape sensor-fusion models from Python into a native application, with input windows already aligned by the caller.

Lead with this user value: Carry the graph, tensor schema, validity rules and reference outputs through the Python-to-native handoff. Explicit missing-input behavior and package checks make integration assumptions inspectable.

Experimental alpha, built from source. Current execution is ORT CPU with fixed shapes. Capture, automatic clock alignment, mobile accelerators and production HTTP serving are outside the current implementation. Native execution still requires native dependencies.

The maintained [positioning and public copy](docs/positioning.md) defines supported claims, fit, evidence and the next external validation priority. User time savings and adoption advantages remain hypotheses until measured.
