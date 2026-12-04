# Ambit

Ambit is Lab Ambient's experimental toolkit for multimodal model development and native
inference. It consists of a Python/PyTorch fusion SDK, versioned self-contained ONNX packages,
and a C++ Runtime using ONNX Runtime CPU. SDK and Runtime remain independently installable.

The public website serves developers and technical collaborators evaluating a runnable
source workflow. Their primary action is to follow the quick start, then inspect the package
contract or integrate the native Runtime. README serves developers arriving through GitHub.

Current product truth: trainable concat/gated/latent fusion, explicit validity masks, fixed
shapes, caller-prealigned windows, hashed artifacts, golden cases, native C++ / experimental
C ABI / CLI / loopback HTTP. No Python on the inference path does not mean no native dependencies.
All-empty inputs in supplied fusion components are invalid. Partial-input accuracy requires
training and evaluation. Real-data accuracy, comparative performance, automatic clock alignment,
production serving and accelerator support are not established shipped capabilities.

Kerneloom is the related offline ONNX optimization project. Its bridge can export compatible
graphs to Ambit with conformance gates. The projects share a visual language; their mechanisms
and compositions remain distinct.
