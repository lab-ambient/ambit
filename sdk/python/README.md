# Ambit SDK

Python model development and package export for [Ambit](https://github.com/lab-ambient/ambit), by Lab Ambient.

Experimental alpha. Includes task-independent concat, gated and latent fusion, causal-window filtering, model-package integrity validation and ONNX export. Runtime execution uses a separate C++ component and does not require Python.

Install from this repository:

```bash
pip install './sdk/python[export]'
```

Contract-only tools have no third-party runtime dependencies. Install the `train` or `export` extra for neural-network functionality. See the repository README for native build instructions and current limitations.
