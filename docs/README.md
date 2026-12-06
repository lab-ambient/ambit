# Ambit documentation

New: [Checked native tensor inference](native-tensors.md), with real-data comparisons and explicit limitations.

Ambit connects Python model development to native C++ inference through a versioned model package. Start with the [repository quick start](../README.md#quick-start) to train the synthetic examples and execute them locally.

## Use Ambit

| Goal | Read |
| --- | --- |
| Understand package inputs, outputs, and validation | [Model package contract](model-package.md) |
| Install the Runtime or embed its native API | [Native deployment](deployment.md) |
| Train and export a complete example | [Synthetic training example](../examples/synthetic/train_export.py) |
| Check current capabilities and limitations | [Implementation status](roadmap.md) |

## Develop Ambit

| Goal | Read |
| --- | --- |
| Build and test changes | [Contributing](../CONTRIBUTING.md) |
| Understand architectural decisions | [Architecture and design](design.md) |
| Inspect the machine-readable package schema | [Package schema](../schemas/model-package.schema.json) |
| Review changes | [Changelog](../CHANGELOG.md) |
| Report a security concern | [Security policy](../SECURITY.md) |

## How to read the specifications

The package and deployment guides describe the implemented experimental profile. The architecture document also includes future contracts, explicitly marked as proposed or target behavior. A design proposal does not establish runtime support.

The project validates its execution path with synthetic classification/regression and a real
[paired-sensor study with native ORT controls](../benchmarks/README.md). The synthetic examples demonstrate the workflow; the DSADS results establish scoped paired-sensor accuracy, without generalizing to arbitrary sensing tasks. APIs and package formats may change before a stable release.

## Reproducible measurements

[Full results](https://lab-ambient.github.io/ambit/benchmarks.html) cover every arm and seed,
including the equivalent hand-written dropout control, native JSON overhead and recovery/RSS
observations. [Run the studies](../benchmarks/README.md) without a GPU or private data.

- [Positioning, audience and reusable public copy](positioning.md)

- [Positioning experiment: protocol and complete outcomes](positioning-experiment.md)
