# Native deployment

## Supported implementation profile

Experimental `0.2` packages: self-contained ONNX, opset 18, CPU float32 computation, fixed shapes, prealigned input windows. Input tensors support float32, bool and int64; outputs support float32 and bool. A boolean `valid` output is required.

Each tensor has at most 1,048,576 elements and rank 1–6. Manifest size is at most 1 MiB, request JSON 16 MiB, each artifact 128 MiB, and total declared artifact bytes 512 MiB. These limits do not prove bounded ONNX intermediate allocations or execution time.

## Build and install

Follow README. `scripts/bootstrap_native.py` obtains checksum-pinned ONNX Runtime 1.23.2 headers/libraries and JSON/HTTP headers. Python is used for development/bootstrap only.

```bash
cmake --install build --prefix "$PWD/dist/ambit"
env -i PATH=/usr/bin:/bin ./dist/ambit/bin/ambit validate artifacts/classification
```

The install includes the native executable, static library, public headers, ONNX Runtime library and third-party notices. OpenSSL 3 and system C++ libraries remain platform dependencies. Package on the same platform/architecture as the intended target. On macOS the OpenSSL install path is recorded by the linker; this is a developer install, not a relocatable signed macOS application.

No Docker image, signed installer, mobile bundle or binary release is provided yet. CI defines Linux x64/macOS arm64 builds; actual passing runs establish support, not the presence of the workflow file alone.

CLI failures return exit code 2 and a single JSON error object on stderr. Backend diagnostic logging is suppressed to preserve this machine-readable channel; failed ONNX operations still propagate their exception messages. The HTTP server writes its startup address to stderr.

## C/C++ embedding

`runtime/include/ambit/runtime.hpp` exposes a C++ class using JSON request/results. `runtime/include/ambit/ambit.h` exposes an experimental C ABI. Link the static Ambit library, ONNX Runtime, OpenSSL Crypto and platform thread libraries. Returned C strings must be released with `ambit_string_free`; handles with `ambit_close`. Do not free a handle while another call uses it.

The instance serializes inference. Separate instances have separate sessions. This is not zero-copy tensor I/O or high-throughput serving; that requires later profiling and API design.

## HTTP service

Routes: GET `/v1/health`, GET `/v1/model`, POST `/v1/infer`. The server binds only to 127.0.0.1, uses two worker threads, a bounded task queue and request-size limits. Inference is serialized per model instance. It rejects inference requests carrying a browser Origin header.

No authentication, TLS, hard model deadline or worker-process isolation. A socket timeout is not an inference deadline. Clients disconnecting do not forcibly cancel ONNX compute. Errors currently return HTTP 400 with an error string; richer error/status mapping is future work.

## Contract versus design

The full architecture document is a target specification. Dynamic shapes, online timestamp synchronization, missing-subset policy metadata, quality-known fields and interchangeable serving backends are not part of the implemented native profile. Do not infer support from planned APIs.
