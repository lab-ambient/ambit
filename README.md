<p align="center">
  <img src="docs/assets/ambit-banner.png" alt="Ambit by Lab Ambient — softly layered forms converging into a shared structure" width="100%">
</p>

<h1 align="center">Ambit</h1>

<p align="center"><strong>Train multimodal models. Package once. Run natively.</strong></p>

<p align="center">
  <a href="https://github.com/lab-ambient/ambit/actions/workflows/ci.yml"><img src="https://github.com/lab-ambient/ambit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache-2.0 license"></a>
</p>

<p align="center">
  <a href="https://lab-ambient.github.io/ambit/">Project website</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/design.md">Architecture</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

Ambit is an open-source toolkit for **multimodal model development and native inference**, built by Lab Ambient. Train fusion models in Python, export a versioned ONNX package, and execute it through a C++ library, CLI, or local HTTP API.

Task definitions belong to the model package. Classification and regression use the same Runtime, with no application classes hardcoded into the framework and no Python dependency on the inference path.

> **Experimental alpha.** The end-to-end workflow is available today. APIs and package formats may change before a stable release. Examples use synthetic data; real-world benchmarks and production serving remain on the [roadmap](docs/roadmap.md).

## From model to application

```text
Python SDK                     Model package                    Native Runtime
Train · fuse · evaluate   →   ONNX · schema · golden cases   →   C++ · CLI · local API
```

| Component | What it provides |
| --- | --- |
| **SDK** | Trainable concatenation, quality gating, and latent cross-attention; explicit validity masks; export validation |
| **Model package** | A self-contained graph, fixed input/output schemas, SHA-256 artifact records, and reference outputs |
| **Runtime** | ONNX Runtime CPU execution, package checks, native interfaces, and a loopback HTTP service |

Missing inputs are represented explicitly. The included fusion models return invalid outputs when all inputs are absent, and the Runtime reports `unavailable`. Shared test cases check numerical agreement between Python export and native execution.

## Quick start

This walkthrough trains two small synthetic models, exports their packages, and runs them natively. Build from source; prebuilt binaries and published package releases are not available yet.

### 1. Prepare the environment

You need Git, Python 3.12, [uv](https://docs.astral.sh/uv/), a C++17 compiler, and OpenSSL 3 development libraries. CMake and Python tooling are supplied by the locked development environment.

| Platform | Native prerequisites |
| --- | --- |
| macOS | Xcode Command Line Tools and `brew install openssl@3` |
| Ubuntu | `sudo apt-get install build-essential libssl-dev` |

```bash
git clone https://github.com/lab-ambient/ambit.git
cd ambit
uv sync --project sdk/python --all-extras --locked --python 3.12
export PATH="$PWD/sdk/python/.venv/bin:$PATH"
```

### 2. Train, export, and build

```bash
python scripts/bootstrap_native.py
python examples/synthetic/train_export.py --output artifacts
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

The bootstrap script downloads checksum-pinned native dependencies. Training produces `artifacts/classification` and `artifacts/regression`, each with a graph, manifest, model card, and validation cases. Exports are immutable: use a new output directory for another training run.

<details>
<summary>CMake cannot find OpenSSL on macOS</summary>

Configure with Homebrew's OpenSSL path, then repeat the build command:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
```

</details>

### 3. Validate and run

```bash
./build/ambit inspect artifacts/classification
./build/ambit validate artifacts/classification
./build/ambit run artifacts/classification \
  --input artifacts/classification/normal.request.json
./build/ambit run artifacts/regression \
  --input artifacts/regression/normal.request.json
```

`validate` checks the package's reference cases. `run` returns JSON tensors, per-sample status, the actual backend, and the manifest hash. Both tasks execute through the same binary. See the [package contract](docs/model-package.md) for input and output details.

## Deploy without Python

```bash
cmake --install build --prefix "$PWD/dist/ambit"
env -i PATH=/usr/bin:/bin ./dist/ambit/bin/ambit validate artifacts/classification
```

The install includes the CLI, static library, public headers, ONNX Runtime library, and dependency notices. The target machine must have compatible OpenSSL 3 and system C++ libraries. Build for the target platform and architecture; see [native deployment](docs/deployment.md) for linking and installation constraints.

## Local HTTP API

Start the development server:

```bash
./build/ambit serve artifacts/classification --port 8080
```

In a second terminal, from the repository directory:

```bash
curl --fail http://127.0.0.1:8080/v1/health
curl --fail http://127.0.0.1:8080/v1/infer \
  -H 'Content-Type: application/json' \
  --data-binary @artifacts/classification/normal.request.json
```

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/health` | Check service availability |
| `GET /v1/model` | Inspect the loaded model's metadata |
| `POST /v1/infer` | Run a request against the loaded model |

The server binds to `127.0.0.1` and is intended for local integration. Authentication, TLS, process isolation, and hard inference deadlines are outside the current implementation. See [deployment](docs/deployment.md#http-service) before designing a service around it.

## Supported profile

| Area | Current support |
| --- | --- |
| Execution | ONNX Runtime 1.23.2, CPU, opset 18 |
| Package | Format `0.2`, self-contained graph, preprocessing inside the graph |
| Tensors | Fixed shapes; float32/bool/int64 inputs; float32/bool outputs |
| Time alignment | Caller-provided, prealigned windows; separate SDK causal-filter helper |
| Native integration | C++ API and experimental C ABI with explicit ownership |
| CI platforms | Ubuntu 24.04 x64 and macOS 15 arm64 |

Dynamic shapes, automatic clock alignment, device capture, accelerator/mobile backends, and real paired-data benchmarks are planned. The [implementation status](docs/roadmap.md) separates available features from the broader [architecture](docs/design.md).

## Development and validation

After completing the build and export steps:

```bash
python -m pytest tests conformance -q
ctest --test-dir build --output-on-failure
```

The suite covers masks and missing inputs, invalid requests, package integrity, cross-language output agreement, and native API behavior. CI also checks installation without Python on `PATH` and builds the SDK distribution. Native integration tests require generated packages and the compiled Runtime; CI treats skipped tests as failures.

Contributions are welcome. Start with a focused bug fix, a reproducible failure case, or a documentation improvement. Discuss schema and backend changes in an issue before implementation. Read [Contributing](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md), and the [Security Policy](SECURITY.md).

## Documentation

| Guide | Purpose |
| --- | --- |
| [Documentation index](docs/README.md) | Find the right integration or development guide |
| [Model package contract](docs/model-package.md) | Input/output representation, validation, and compatibility |
| [Native deployment](docs/deployment.md) | Installation, embedding, and service boundaries |
| [Architecture and design](docs/design.md) | Design decisions and proposed future contracts |
| [Implementation status](docs/roadmap.md) | Supported capabilities and remaining release work |
| [Changelog](CHANGELOG.md) | Changes and release status |

## License

Ambit is licensed under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies. Models and datasets retain their own licenses.
