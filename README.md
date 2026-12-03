# Ambit

Multimodal model development and native deployment — by Lab Ambient.

**Status: development scaffold. No trained models or working inference backend are included yet.**

Ambit is one project with two independently installable components:

- **Ambit SDK**: Python tools for model development, fusion, evaluation and export.
- **Ambit Runtime**: a C++ runtime, CLI and optional service; ONNX Runtime is the planned first execution backend.
- **Ambit Model Package**: the versioned contract between development and deployment.

The fusion interface operates on representations, timestamps and availability, not fixed activity classes. Task heads and output semantics belong to each model package.

## Repository

```text
sdk/python/       SDK package and model-package contract validator
runtime/          C++ runtime interface and CLI scaffold
schemas/          Versioned package schema
conformance/      Contract tests
examples/         Example-package documentation
benchmarks/       Evaluation protocol
docs/            Architecture and implementation roadmap
```

## Local checks

Python 3.9+; no third-party dependencies for the contract checks:

```bash
PYTHONPATH=sdk/python python3 -m unittest discover -s conformance -v
PYTHONPATH=sdk/python python3 -m ambit_sdk --help
```

C++17 CLI scaffold:

```bash
c++ -std=c++17 -Wall -Wextra -Werror -Iruntime/include runtime/src/cli.cpp -o /tmp/ambit
/tmp/ambit --version
/tmp/ambit --help
```

CMake 3.16+ is an alternative:

```bash
cmake -S . -B build
cmake --build build
```

`ambit run` and `ambit serve` are reserved commands and currently fail explicitly. They do not execute inference. Package validation checks the distribution contract and hashes; it does not prove ONNX operator compatibility or numerical equivalence.

## Design and next milestone

Read [the full design](docs/design.md), [the roadmap](docs/roadmap.md), and [the package contract](docs/model-package.md).

First milestone: export one small end-to-end model, run it with ONNX Runtime in a Python-free environment, and compare outputs against SDK golden vectors. A second task must use the same runtime without changing its core before claiming cross-task support.

## License

License selection is pending. This repository is not yet a public open-source release. Code, model weights, datasets and dependencies require separate license review before publication.
