"""Run from the checkout after preparing the DSADS study and building the CLI."""

import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort


def compare(package):
    session = ort.InferenceSession(str(package / "pipeline.onnx"), providers=["CPUExecutionProvider"])
    count = 0
    max_error = 0.0
    mismatches = 0
    with subprocess.Popen(
        ["build/ambit", "stream", str(package)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as cli, Path("artifacts/tensor-native-v1/requests.jsonl").open() as source:
        for line in source:
            request = json.loads(line)["request"]
            cli.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            cli.stdin.flush()
            actual = json.loads(cli.stdout.readline())["outputs"]
            inputs = {
                name: np.asarray(spec["data"], dtype=spec["dtype"]).reshape(spec["shape"])
                for name, spec in request["inputs"].items()
            }
            expected = session.run(["values", "valid"], inputs)
            equal = True
            for name, reference in zip(("values", "valid"), expected, strict=True):
                data = actual[name]
                observed = np.asarray(data["data"], dtype=data["dtype"]).reshape(data["shape"])
                if reference.dtype != observed.dtype or reference.shape != observed.shape:
                    raise ValueError("output contract mismatch")
                equal &= np.array_equal(observed, reference)
                if name == "values":
                    max_error = max(max_error, float(np.abs(observed - reference).max()))
            mismatches += int(not equal)
            count += 1
        cli.stdin.close()
        if cli.stdout.read() or cli.wait() or count != 2280:
            raise ValueError("unexpected stream length or process failure")
    return dict(model=package.parent.name, requests=count, different=mismatches, max_abs_error=max_error)


if __name__ == "__main__":
    results = [
        compare(Path(f"artifacts/fusion-study-v2/ambit_{arm}_dropout-seed-7/package"))
        for arm in ("concat", "gated", "latent")
    ]
    print(json.dumps({"python_ort": ort.__version__, "results": results}, indent=2))
