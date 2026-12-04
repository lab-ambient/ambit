<a href="https://lab-ambient.github.io/ambit/">
  <img src="docs/assets/ambit-readme.svg" alt="Ambit — many signals, one native path. Multimodal development and native inference by Lab Ambient." width="100%">
</a>

# Ambit

**Many signals. One native runtime. Your application.**

[![CI](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml/badge.svg)](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml)
[Apache-2.0](LICENSE) · [Experimental alpha](docs/roadmap.md)

Ambit brings **multimodal model development, validated ONNX packages and native inference**
into one workflow. Train fusion models in Python. Export their graph and contract together.
Run them through C++, the CLI or a local HTTP API — **without Python on the inference path**.

[Explore the website](https://lab-ambient.github.io/ambit/) · [Quick start](#quick-start) ·
[Documentation](docs/README.md) · [Package format](docs/model-package.md) · [FAQ](https://lab-ambient.github.io/ambit/faq.html)

## Quick start

This walkthrough trains two small synthetic models, exports their packages, and runs them natively. Build from source; prebuilt binaries and published package releases are not available yet.

### 1. Prepare the environment

You need Git, Python 3.12, [uv](https://docs.astral.sh/uv/), a C++17 compiler, and OpenSSL 3 development libraries. CMake and Python tooling are supplied by the locked development environment.

| Platform | Native prerequisites                                  |
| -------- | ----------------------------------------------------- |
| macOS    | Xcode Command Line Tools and `brew install openssl@3` |
| Ubuntu   | `sudo apt-get install build-essential libssl-dev`     |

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

## Why Ambit?

- **Keep the model and its contract together.** Packages include a self-contained ONNX graph, fixed tensor schemas, artifact hashes and reference outputs.
- **Make absence explicit.** Validity masks travel through the supplied fusion components. All-empty inputs produce invalid outputs; the Runtime reports `unavailable`.
- **Validate the handoff.** Compare Python export with native execution through shared reference cases before embedding the package.
- **Keep task definitions in the model.** Classification and regression use the same binary, with no application classes hardcoded into the Runtime.
- **Integrate through familiar interfaces.** Use C++, the experimental C ABI, CLI or loopback HTTP. The SDK and native Runtime are independently installable.

## From development to native execution

[![Python SDK exports an ONNX graph, tensor schema, artifact hashes and golden cases into a model package, which the native Runtime executes through C++, CLI or local HTTP.](docs/assets/ambit-contract.svg)](docs/model-package.md)

| Layer              | What it provides                                                                                      |
| :----------------- | :---------------------------------------------------------------------------------------------------- |
| **Python SDK**     | Trainable concatenation, quality gating and latent cross-attention; explicit masks; export validation |
| **Model package**  | A self-contained graph, input/output schemas, SHA-256 records and golden cases                        |
| **Native Runtime** | ONNX Runtime CPU execution, package checks, C++ / C / CLI interfaces and local HTTP                   |

**Input:** caller-prealigned tensors and explicit validity masks, defined by the package.

**Output:** JSON tensors, per-sample status, actual backend and manifest hash.

Partial-input accuracy depends on the model and its training. Automatic clock alignment,
device capture and real paired-data benchmarks remain future work. Ambit uses ONNX Runtime;
it is not a new inference engine or a pretrained sensing model.

<details>
<summary><strong>Deploy without Python and use the local HTTP API</strong></summary>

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

| Endpoint         | Purpose                                |
| ---------------- | -------------------------------------- |
| `GET /v1/health` | Check service availability             |
| `GET /v1/model`  | Inspect the loaded model's metadata    |
| `POST /v1/infer` | Run a request against the loaded model |

The server binds to `127.0.0.1` and is intended for local integration. Authentication, TLS, process isolation, and hard inference deadlines are outside the current implementation. See [deployment](docs/deployment.md#http-service) before designing a service around it.

</details>

## Supported today

| Area               | Current support                                                        |
| ------------------ | ---------------------------------------------------------------------- |
| Execution          | ONNX Runtime 1.23.2, CPU, opset 18                                     |
| Package            | Format `0.2`, self-contained graph, preprocessing inside the graph     |
| Tensors            | Fixed shapes; float32/bool/int64 inputs; float32/bool outputs          |
| Time alignment     | Caller-provided, prealigned windows; separate SDK causal-filter helper |
| Native integration | C++ API and experimental C ABI with explicit ownership                 |
| CI platforms       | Ubuntu 24.04 x64 and macOS 15 arm64                                    |

Dynamic shapes, automatic clock alignment, device capture, accelerator/mobile backends, and real paired-data benchmarks are planned. The [implementation status](docs/roadmap.md) separates available features from the broader [architecture](docs/design.md).

## Evidence, with a clear scope

At [c2976a6](https://github.com/lab-ambient/ambit/commit/c2976a617ef736f98a6f6b8a403b9eabb55d4add),
**64 Python/conformance tests and 4 CTest cases** passed in the
[verified Linux/macOS CI run](https://github.com/lab-ambient/ambit/actions/runs/47200294399).
The workflow checks missing inputs, malformed requests, package integrity, cross-language
agreement, installed-wheel export and native validation with no Python on `PATH`.
The CI badge above tracks the current branch.

Synthetic examples establish engineering behavior, **not real-world accuracy or a speedup
over other frameworks**. APIs and package formats may change before a stable release.
See the [implementation status](docs/roadmap.md) and [comparison](https://lab-ambient.github.io/ambit/compare.html).

## Built to work together

[**Kerneloom**](https://github.com/lab-ambient/kerneloom) runs offline ONNX optimization
experiments under quality and resource budgets. **Ambit** packages models and runs inference.
Compatible Kerneloom outputs can be exported through a gated Ambit bridge; support is checked
per graph. Read the [integration guide](https://lab-ambient.github.io/kerneloom/docs/ambit/).

## Build with us

Try a model, [report a reproducible issue](https://github.com/lab-ambient/ambit/issues/new/choose),
or contribute a focused example. If this workflow is useful to you, **star the repository**.

After building the Runtime and generating example packages:

```sh
python -m pytest tests conformance -q
ctest --test-dir build --output-on-failure
```

[Contributing](CONTRIBUTING.md) · [Roadmap](docs/roadmap.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)

Built by **[Lab Ambient](https://github.com/lab-ambient)**. Code is [Apache-2.0](LICENSE).
Models, datasets and [third-party dependencies](THIRD_PARTY_NOTICES.md) retain their own licenses.
