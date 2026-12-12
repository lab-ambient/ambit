<a href="https://lab-ambient.github.io/ambit/">
  <img src="docs/assets/ambit-readme.svg" alt="Ambit — ONNX model packages and native validation by Lab Ambient." width="100%">
</a>

# Ambit

**Ship the model. Check the handoff.**

[![CI](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml/badge.svg)](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml)
[Apache-2.0](LICENSE) · [Experimental alpha](docs/roadmap.md)

Ambit helps developers **carry a sensor-fusion model from Python into a native application
with its contract intact**. Export a self-contained ONNX graph with tensor schemas, artifact
hashes and reference cases. Validate the handoff and run inference through C++, the CLI or
a local HTTP API using ONNX Runtime CPU, without Python on the inference path.

The Python SDK also provides trainable fusion components and explicit validity masks.
The package and checks are the integration layer; ONNX Runtime executes the graph.

[Explore the website](https://lab-ambient.github.io/ambit/) · [Quick start](#quick-start) ·
[Documentation](docs/README.md) · [Package format](docs/model-package.md) · [FAQ](https://lab-ambient.github.io/ambit/faq.html)

## Declared input semantics

Format 0.3 checks units, preprocessing IDs and feature-schema IDs at both JSON and typed native boundaries. On three trained DSADS models it rejected all 36 declared faults, matching an equally checked ORT adapter. Three hidden value-scale changes with unchanged declarations still passed.

[Use the feature, inspect the controls and all outcomes](docs/input-semantics.md).

## Core improvement with real data

For applications that can pipe JSON lines, `ambit stream PACKAGE` keeps one CPU session open. It emits one result per request and stops on the first invalid line. [Pipe integration and DSADS parity](docs/native-tensors.md#stream-requests-from-another-process).

New: **checked native tensor inputs** avoid JSON parsing. Three trained DSADS models matched all 6,840 heldout outputs exactly. Typed calls measured 0.097–0.107 ms p50 versus 0.680–0.689 ms through our JSON interface; an equally checked direct ORT adapter measured 0.097–0.106 ms. No faster-than-ORT or accuracy gain is claimed.

[Implementation, fair controls, full results and reproduction](docs/native-tensors.md).

## Earlier workflow experiment

16/16 injected contract or package faults were rejected across two synthetic tasks. All six normal, missing-input and empty-input controls passed the handoff. Both unit-scale errors were accepted: valid tensor shapes and hashes do not establish correct physical units.

Synthetic engineering cases; no user-adoption or general superiority claim. [Protocol, all outcomes and reproduction](docs/positioning-experiment.md).

## Who this is for

Developers moving fixed-shape sensor-fusion models from Python into a native application, with input windows already aligned by the caller.

Use it when a shared package contract and reference checks would help your model and application teams work together. Direct ONNX Runtime is a simpler choice if your application already owns these checks and interfaces.

**Current scope:** Experimental alpha, built from source. Current execution is ORT CPU with fixed shapes. Capture, automatic clock alignment, mobile accelerators and production HTTP serving are outside the current implementation. Native execution still requires native dependencies.

[Positioning and reusable public copy](docs/positioning.md)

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

## Measured with real paired sensors

**Ten trained models per platform. Five synchronized sensor units. Two held-out subjects.**
The DSADS study evaluates five fusion/training controls × two seeds, with all outcomes retained.

| Test accuracy, mean of two seeds | Manual concat, clean training | Ambit concat, sensor-dropout training |
|---|---:|---:|
| All five inputs present | 77.92% | **83.03% · +5.11 percentage points** |
| One unit missing, averaged across all five losses | 58.48% | **80.52% · +22.04 percentage points** |

These rounded results reproduce on macOS ARM and Linux x86_64. **The hand-written dropout
control matches Ambit concat:** the gain comes from conventional dropout training, not a
proprietary learning algorithm. Gated and latent variants use fewer active parameters with
accuracy trade-offs. The task study has 2,280 windows from subjects 7–8; these public subjects
were used in earlier Kerneloom studies, so this is not a new external cohort.

**Native execution, with the overhead included:**

| Five-input trained models, seed 7 | macOS ARM | Linux x86_64 |
|---|---:|---:|
| Ambit JSON p50 across concat/gated/latent | 0.711–0.721 ms | 1.287–1.300 ms |
| Minimal direct-ORT JSON p50 | 0.704–0.720 ms | 1.224–1.246 ms |
| Direct-ORT resident tensors p50 | 0.091–0.100 ms | 0.116–0.132 ms |

All native arms use the **same graph and ORT 1.23.2 library**, one thread, seven shuffled rounds,
with no network or loading in warmed timings. These are repeated normal reference requests,
not a full-dataset latency distribution. The minimal JSON adapter lacks Ambit's strict checks.
There is no inference-kernel speedup claim.

Each platform also runs five packages through 10,000 alternating requests and 100 malformed
requests each: **100,000 correct responses and 1,000 rejected bad requests across both platforms**,
with recovery checked after errors. Worker RSS increases by 0.34–0.72 MiB across these finite
soaks; this is not an isolated framework-memory comparison or proof of leak-free production use.
All 20 model/platform exports pass three native golden cases each; full task accuracy above
is evaluated in PyTorch, separately from native conformance.

[Visualizations and complete tables](https://lab-ambient.github.io/ambit/benchmarks.html) ·
[Protocols, reproduction commands and raw records](benchmarks/README.md)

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
device capture and paired audio/video retrieval remain future work. A real five-unit sensor study is now included. Ambit uses ONNX Runtime;
it is not a new inference engine or a pretrained sensing model.

<details>
<summary><strong>Deploy without Python and use the local HTTP API</strong></summary>

```bash
cmake --install build --prefix "$PWD/dist/ambit"
env -i PATH=/nonexistent ./dist/ambit/bin/ambit validate artifacts/classification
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

Dynamic shapes, automatic clock alignment, device capture, accelerator/mobile backends, and paired audio/video retrieval benchmarks are planned. The [implementation status](docs/roadmap.md) separates available features from the broader [architecture](docs/design.md).

## Evidence, with a clear scope

The current suite contains **77 Python/conformance tests and 4 CTest cases**.
[Linux/macOS CI](https://github.com/lab-ambient/ambit/actions/workflows/ci.yml) checks missing
inputs, malformed requests, package integrity, cross-language agreement, installed-wheel
export and native validation without Python on `PATH`. It also builds the matched native
benchmark and exercises its recovery checks. Evidence tests recompute accuracy and timing
summaries and verify both hashes of every lossless raw record.

Synthetic examples establish engineering behavior. The separate [paired-sensor study](benchmarks/README.md)
adds scoped real-data measurements; neither establishes universal accuracy or a speedup over other frameworks. APIs and package formats may change before a stable release.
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

## Integration improvements

[Install and relocate the native CMake SDK](docs/cmake-consumer.md). Includes reproducible checks, current limitations and an external comparison protocol that has not yet been run.
