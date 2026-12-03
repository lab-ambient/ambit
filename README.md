# Ambit

**Train multimodal models. Package once. Run natively.**

An open-source SDK and native inference runtime from **Lab Ambient**.

[![CI](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml/badge.svg)](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Status: experimental alpha.** The SDK-to-runtime workflow is executable today. APIs and package formats may change before a stable release. See [implementation status](docs/roadmap.md) for supported capabilities and release criteria.

Ambit separates model development from deployment:

```text
Python SDK                  Model package                 Native Runtime
train / fuse / evaluate  →  ONNX + contract + vectors  →  C++ / CLI / local API
```

Application classes belong to each model, not the runtime. A classification package and a regression package run through the same native executable. The Runtime does not load Python.

## Capabilities

- Three trainable, task-independent fusion strategies: pooled concatenation, quality gating and latent cross-attention.
- Explicit masks, all-missing behavior, SDK causal-window filtering and numerical tests.
- ONNX export with input/output bindings, artifact hashes and golden vectors.
- Native CPU inference with ONNX Runtime 1.23.2, package validation and bounded fixed-shape JSON inputs.
- `inspect`, `validate`, `run` and loopback-only `serve` commands.
- C++ interface and experimental C ABI with explicit ownership.
- Cross-language output checks, fault tests and a CI workflow for Linux x64 and macOS arm64.

## Quick start: train once, run natively

Build requirements: Git, Python 3.12, [uv](https://docs.astral.sh/uv/), a C++17 compiler and OpenSSL development libraries. SDK dependencies are locked in `sdk/python/uv.lock`.

On macOS: `brew install openssl@3`. On Ubuntu: `sudo apt-get install build-essential libssl-dev`.

```bash
git clone https://github.com/lab-ambient/ambit.git
cd ambit
uv sync --project sdk/python --all-extras --locked --python 3.12
# Set PATH for the following build/development commands only:
export PATH="$PWD/sdk/python/.venv/bin:$PATH"
python scripts/bootstrap_native.py
python examples/synthetic/train_export.py --output artifacts
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4

./build/ambit inspect artifacts/classification
./build/ambit validate artifacts/classification
./build/ambit run artifacts/classification \
  --input artifacts/classification/normal.request.json
./build/ambit run artifacts/regression \
  --input artifacts/regression/normal.request.json
```

If CMake cannot find Homebrew OpenSSL, add `-DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"` when configuring.

Export refuses to overwrite existing output directories. Use a new output path for another training run. Synthetic example metrics are engineering checks only, not claims about real sensor accuracy.

## Deploy without Python

```bash
cmake --install build --prefix "$PWD/dist/ambit"
env -i PATH=/usr/bin:/bin ./dist/ambit/bin/ambit validate artifacts/classification
```

Copy the install directory and model package to a compatible machine; OpenSSL 3 and system C++ libraries must also be available. Cross-platform binaries are not interchangeable. No prebuilt release is published yet. See [deployment](docs/deployment.md).

## Local API

```bash
./build/ambit serve artifacts/classification --port 8080
curl --fail http://127.0.0.1:8080/v1/health
curl --fail http://127.0.0.1:8080/v1/infer \
  -H 'Content-Type: application/json' \
  --data-binary @artifacts/classification/normal.request.json
```

The development server binds only to loopback. It has bounded payload/queue sizes but no authentication, process sandbox or hard inference deadline. Do not expose it to the public internet. See [security](SECURITY.md).

## Package contract

Format `0.2` bundles a self-contained ONNX graph, fixed tensor schemas, SHA-256 artifact records and golden cases. Runtime supports float32/bool/int64 inputs and float32/bool outputs. Every package supplies a `valid` output; all-missing examples return `unavailable`, not a fabricated class.

Current profiles use **prealigned windows**: callers align clocks before inference. Native automatic clock synchronization, arbitrary dynamic shapes and device capture adapters are not implemented. The SDK includes a separate causal-filter helper; do not mistake that for native timestamp validation. [Full contract](docs/model-package.md).

## Verify

```bash
python -m pytest tests conformance -q
ctest --test-dir build --output-on-failure
```

Native integration tests require the build and exported examples; missing prerequisites cause explicit skips. CI generates both, and treats skipped tests as a failure. [Contributing](CONTRIBUTING.md) · [Roadmap](docs/roadmap.md) · [Design](docs/design.md) · [Changelog](CHANGELOG.md).

## Documentation

| Guide | Purpose |
| --- | --- |
| [Documentation index](docs/README.md) | Choose a path through the project |
| [Model package](docs/model-package.md) | Understand the implemented deployment contract |
| [Deployment](docs/deployment.md) | Build, install, embed, and serve the Runtime |
| [Architecture](docs/design.md) | Review design decisions and target contracts |
| [Implementation status](docs/roadmap.md) | Track current support and remaining release work |
| [Contributing](CONTRIBUTING.md) | Set up development and validate changes |

## Scope and license

Still planned: real paired-data benchmarks, full temporal/quality schema, dynamic-shape packages, public registry, accelerator/mobile backends and production serving. A second synthetic task demonstrates runtime independence; it does not validate real audio/video retrieval.

Apache-2.0. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Models and datasets have separate licenses.
