# Checked C++ tensor inference

`Runtime::infer_tensors` accepts non-owning, contiguous tensor buffers instead of parsing a JSON request. It uses the same package and ORT session, checks input names/counts, shapes, dtypes, byte counts, alignment, finite floats and boolean values, then checks and copies outputs into owned results. Calls remain serialized per Runtime instance. The JSON and C ABI v1 interfaces remain available.

```cpp
#include <ambit/runtime.hpp>
#include <vector>
ambit::Runtime runtime("model-package");
// Supply every input declared in runtime.metadata(), including validity masks.
std::vector<float> signal(128); // Replace with actual aligned measurements.
std::vector<ambit::TensorView> inputs{
    ambit::tensor_view("signal", {1, 128}, signal)
};
auto result = runtime.infer_tensors(inputs);
```

The helper borrows a named vector and derives the byte count and dtype. Use float for float32, uint8_t for boolean masks (0 or 1), and int64_t for int64. Temporary vectors are rejected at compile time. Do not resize the vector while using its view. Pass required InputSemantics as the fourth argument.

The example shape/name are illustrative; use your package's exact schema. Caller-owned inputs must remain alive and unchanged until return. A C++ pointer's actual allocation size cannot be verified by the library: correct lifetime and truthful buffer length are caller obligations. Outputs have named `floats` or `booleans` storage and shape metadata. There is no promise of zero-copy output or a stable binary ABI for these experimental C++ structs.

## Real-model comparison

Three existing trained DSADS fusion packages (concat, gated and latent; seed 7). All **2,280 heldout windows** from subjects 7–8 per model, plus packaged missing/empty cases, agreed across JSON Ambit, typed Ambit, a minimal checked ORT adapter and raw resident-tensor ORT. Maximum output difference was **0**. Existing test accuracy was **83.73%, 80.79%, 81.23%**, respectively; changing the interface does not improve model accuracy.

| Model | Ambit JSON p50 ms | Ambit tensors p50 ms | Checked ORT p50 ms | Unchecked ORT p50 ms |
|---|---:|---:|---:|---:|
| Concat | 0.6895 | 0.0994 | 0.0995 | 0.0953 |
| Gated | 0.6879 | 0.1068 | 0.1062 | 0.1023 |
| Latent | 0.6804 | 0.0971 | 0.0968 | 0.0926 |

Same native ORT library **1.23.2**, graphs, inputs and CPU threads (1). Seven shuffled-arm rounds over the same 128 seeded selected test windows, 32 warmups per arm/round. Numbers are medians of round p50s; raw samples and p95s are published. Inputs and JSON strings are prepared before timing; JSON parsing inside `infer` is included. Package construction and verification are outside every timed arm. The independent checked adapter retains comparable per-request checks and owned output copies. Unchecked ORT is a lower bound with fewer checks.

The measured benefit is **6.4–7.0× less call time than our JSON interface** when callers already hold native tensors. Typed Ambit is approximately tied with the equally checked direct adapter. This does not establish faster kernels, broad hardware superiority, application-level speedup or better predictive accuracy.

[Protocol, runner and all measurements](../benchmarks/tensor-native). Public DSADS data attribution and existing training instructions are in [the fusion study](../benchmarks/fusion). No trained weights are committed. An initial input-preparation invocation was interrupted because it repeatedly decompressed the NPZ archive; loading each array once fixed the harness before timing began. No measurements or models were selected away.

## Reproduce

Prepare the existing `artifacts/fusion-study-v2` packages/data with the frozen fusion-study protocol, then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAMBIT_BUILD_BENCHMARKS=ON
cmake --build build --parallel 4
sdk/python/.venv/bin/python benchmarks/tensor-native/run.py
```

Use a fresh `artifacts/tensor-native-v1` directory. The JSONL input file consumes about 242 MiB; the study is a reproducibility harness, not a recommended application transport.

## Stream requests from another process

Run one CPU session for a sequence of compact JSON requests over stdin. Each successful request emits one JSON line immediately. This path uses the same validation and JSON parsing as single-file inference.

```sh
python3 -c 'import json,sys
for path in sys.argv[1:]:
    with open(path) as f:
        print(json.dumps(json.load(f)))' artifacts/classification/*.request.json |
    ./build/ambit stream artifacts/classification
```

Use one request per line (maximum 16 MiB). Empty lines, embedded NULs and invalid requests stop the process with a nonzero exit and a one-based line number on stderr. Previously emitted results remain valid. A parent application should read each result before sending the next request or drain stdout concurrently.

After building the CLI and preparing the [DSADS tensor study](../benchmarks/tensor-native/run.py), run `python benchmarks/tensor-native/stream_parity.py` from the repository root. [Observed results](../benchmarks/tensor-native/stream-results.json) cover 2,280 held-out windows per model across concat, gated and latent seed 7. All 6,840 responses matched direct Python ONNX Runtime CPU values and validity masks exactly after dtype conversion. This checks output parity only. It does not measure integration time or throughput.
