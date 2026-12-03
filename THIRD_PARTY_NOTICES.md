# Third-party dependencies

Ambit code is Apache-2.0. Dependencies retain their own licenses; this document is not a replacement for their full notices.

| Dependency | Version used | License | Source |
|---|---|---|---|
| ONNX Runtime native | 1.23.2 | MIT | https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.23.2 |
| nlohmann/json | 3.12.0 | MIT | https://github.com/nlohmann/json |
| cpp-httplib | 0.20.0 | MIT | https://github.com/yhirose/cpp-httplib |
| OpenSSL | system dependency | Apache-2.0 for 3.x | https://www.openssl.org/ |
| PyTorch | SDK extra | BSD-style | https://github.com/pytorch/pytorch |
| ONNX | SDK extra | Apache-2.0 | https://github.com/onnx/onnx |
| NumPy | SDK extra | BSD-3-Clause | https://github.com/numpy/numpy |

Native headers and libraries are downloaded into ignored `.deps/` with pinned SHA-256 checks; they are not committed. Native binary distributions must include full dependency notices. The bootstrap script extracts ONNX Runtime notices, and retains the license comments in downloaded JSON/HTTP headers. The installation includes these attribution materials.

Synthetic examples are generated locally. No third-party model weights or real personal datasets are distributed in this repository.
