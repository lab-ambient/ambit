# Use the installed native library from CMake

Build Ambit with its verified native dependencies as described in [deployment](deployment.md), then install it:

```sh
cmake --install build --prefix "$PWD/dist/ambit"
cmake -S examples/native-consumer -B consumer-build -DCMAKE_PREFIX_PATH="$PWD/dist/ambit"
cmake --build consumer-build
./consumer-build/consumer /path/to/model-package
```

Consumers use `find_package(Ambit 0.1 CONFIG REQUIRED)` and link `Ambit::runtime`. The package exports C++17, public headers, its installed ONNX Runtime library, OpenSSL Crypto and Threads requirements. OpenSSL 3 development files and a C++ toolchain are still required. Python is not required by the installed native consumer. This is an experimental source-distributed SDK, not a promise of binary ABI stability.

The installation can be moved as a whole. `scripts/check_installed_native.py PREFIX PACKAGE...` copies it to a temporary path containing spaces, checks exported CMake files for checkout path leaks, builds the standalone example and runs its package reference cases. Linux/macOS CI repeats this with synthetic classification/regression packages. On macOS ARM, the relocated consumer also passed three reference cases each for the real DSADS concat/gated/latent seed-7 packages. These are reference-case executions, not a fresh full-dataset accuracy study; the [tensor-native study](../benchmarks/tensor-native/README.md) remains the broader parity measurement.

Use [typed tensors](native-tensors.md) for application input. Runtime contracts validate tensor structure, values and package integrity; they do not infer physical units, synchronize clocks or collect sensors. Mobile deployment, deadlines and production lifecycle management remain unresolved.

## External integration comparison — not yet run

Give independent C++ developers the same model, invalid-input cases and golden cases. Compare this installed package against a plain ORT project with equivalent shape/type/value/hash/reference-case checks. Randomize task order; record successful builds, time to a correct integration, code maintained, support interventions and failures. Include the cost of packaging/exporting the model and installing dependencies. No measured external developer time savings are claimed.
