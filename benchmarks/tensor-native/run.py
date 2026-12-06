"""Compare native interfaces on the same trained DSADS packages and heldout windows."""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    work = ROOT / "artifacts/tensor-native-v1"
    work.mkdir(exist_ok=False)
    data_path = ROOT / "artifacts/fusion-study-v2/data.npz"
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    indices = np.flatnonzero(np.isin(data["subjects"], [7, 8]))
    timed = set(
        np.random.default_rng(20261206).permutation(len(indices))[:128].tolist()
    )
    requests = work / "requests.jsonl"
    streams = ["torso", "right_arm", "left_arm", "right_leg", "left_leg"]
    with requests.open("w") as file:
        for order, index in enumerate(indices):
            inputs = {}
            for j, name in enumerate(streams):
                inputs[name] = {
                    "dtype": "float32",
                    "shape": [1, 125, 9],
                    "data": data["x"][index, j].ravel().tolist(),
                }
                inputs[name + "_present"] = {
                    "dtype": "bool",
                    "shape": [1, 1],
                    "data": [True],
                }
            file.write(
                json.dumps(
                    {
                        "request": {"inputs": inputs},
                        "label": int(data["y"][index]),
                        "timing": order in timed,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    result = {
        "protocol_sha256": sha(HERE / "protocol.json"),
        "data_sha256": sha(data_path),
        "requests_sha256": sha(requests),
        "platform": platform.platform(),
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "runs": [],
    }
    for name in protocol["models"]:
        package = ROOT / "artifacts/fusion-study-v2" / name / "package"
        destination = work / (name + ".json")
        subprocess.run(
            [
                str(ROOT / "build/ambit_tensor_benchmark"),
                str(package),
                str(requests),
                str(destination),
            ],
            check=True,
        )
        value = json.loads(destination.read_text())
        value["model"] = name
        result["runs"].append(value)
        (work / "partial-results.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
