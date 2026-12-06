"""Paired package/graph fault injection. No performance or security superiority claim."""

import argparse
import copy
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((HERE / "protocol.json").read_text())
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/synthetic/train_export.py"),
            "--output",
            str(args.out / "source"),
            "--steps",
            "120",
        ],
        check=True,
    )
    result = {
        "protocol_sha256": hashlib.sha256(
            (HERE / "protocol.json").read_bytes()
        ).hexdigest(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "platform": platform.platform(),
        "python_ort": ort.__version__,
        "native_binary_sha256": hashlib.sha256(
            (ROOT / "build/ambit").read_bytes()
        ).hexdigest(),
        "scope": protocol["limitations"],
        "rows": [],
    }
    for task in protocol["tasks"]:
        for case in protocol["cases"]:
            package = args.out / f"{task}-{case}"
            shutil.copytree(args.out / "source" / task, package)
            request = json.loads(
                (
                    package
                    / (
                        "normal.request.json"
                        if case not in ("missing", "empty")
                        else case + ".request.json"
                    )
                ).read_text()
            )
            manifest = json.loads((package / "manifest.json").read_text())
            if case == "missing_tensor":
                request["inputs"].pop("b")
            if case == "wrong_shape":
                request["inputs"]["a"]["shape"] = [1, 4, 6]
            if case == "wrong_dtype":
                request["inputs"]["a"]["dtype"] = "int64"
            if case == "extra_tensor":
                request["inputs"]["unexpected"] = copy.deepcopy(request["inputs"]["a"])
            if case == "input_unit_scale":
                request["inputs"]["a"]["data"] = [
                    v * 100 for v in request["inputs"]["a"]["data"]
                ]
            if case == "changed_graph_stale_hash":
                graph = onnx.load(package / "pipeline.onnx")
                for i, t in enumerate(graph.graph.initializer):
                    a = numpy_helper.to_array(t)
                    if a.dtype == np.float32:
                        graph.graph.initializer[i].CopyFrom(
                            numpy_helper.from_array(a + 0.1, t.name)
                        )
                        break
                onnx.save(graph, package / "pipeline.onnx")
            if case == "changed_model_card":
                (package / "MODEL_CARD.md").write_text("Changed deployment notes\n")
            if case.startswith("changed_expected"):
                expected = json.loads((package / "normal.expected.json").read_text())
                expected["values"]["data"][0] += 10
                (package / "normal.expected.json").write_text(json.dumps(expected))
                if case.endswith("rehashed"):
                    for a in manifest["artifacts"]:
                        if a["path"] == "normal.expected.json":
                            b = (package / a["path"]).read_bytes()
                            a.update(
                                size_bytes=len(b), sha256=hashlib.sha256(b).hexdigest()
                            )
                    (package / "manifest.json").write_text(json.dumps(manifest))
            req = args.out / f"{task}-{case}.request.json"
            req.write_text(json.dumps(request))
            checked = subprocess.run(
                [str(ROOT / "build/ambit"), "validate", str(package)],
                check=False,
                capture_output=True,
                text=True,
            )
            ran = subprocess.run(
                [str(ROOT / "build/ambit"), "run", str(package), "--input", str(req)],
                check=False,
                capture_output=True,
                text=True,
            )
            row = {
                "task": task,
                "case": case,
                "expected_reject": case in protocol["expected_reject"],
                "native_validate_code": checked.returncode,
                "native_run_code": ran.returncode,
                "native_validate_output": checked.stdout + checked.stderr,
                "native_run_output": ran.stdout + ran.stderr,
            }
            row["native_handoff_accepted"] = (
                checked.returncode == 0 and ran.returncode == 0
            )
            try:
                session = ort.InferenceSession(
                    str(package / "pipeline.onnx"), providers=["CPUExecutionProvider"]
                )
                # Minimal adapter follows graph names; it deliberately has no package rules.
                feed = {
                    i.name: np.asarray(
                        request["inputs"][i.name]["data"],
                        dtype=request["inputs"][i.name]["dtype"],
                    ).reshape(request["inputs"][i.name]["shape"])
                    for i in session.get_inputs()
                }
                outputs = session.run(None, feed)
                row.update(
                    direct_graph_accepted=True,
                    direct_outputs=[v.tolist() for v in outputs],
                )
            except Exception as error:  # noqa: BLE001 -- malformed cases are recorded, not discarded
                row.update(direct_graph_accepted=False, direct_error=str(error))
            row["matches_declared_expectation"] = (
                row["native_handoff_accepted"] != row["expected_reject"]
            )
            result["rows"].append(row)
            (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
            print(
                task,
                case,
                row["native_handoff_accepted"],
                row["direct_graph_accepted"],
                flush=True,
            )
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
