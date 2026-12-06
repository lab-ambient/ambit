"""Agent-operated out-of-checkout integration; never a human time-saving claim."""

import copy
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
work = Path(tempfile.mkdtemp(prefix="ambit external integration "))
prefix = work / "relocated SDK"
shutil.copytree(ROOT / "artifacts/integration-install", prefix, symlinks=True)
source = work / "consumer"
shutil.copytree(HERE / "consumer", source)
deps = work / "dependencies"
deps.mkdir()
shutil.copytree(ROOT / ".deps/onnxruntime/include", deps / "include")
shutil.copyfile(ROOT / ".deps/json.hpp", deps / "json.hpp")
lib = next(
    p
    for p in (prefix / "lib").iterdir()
    if p.name in ["libonnxruntime.dylib", "libonnxruntime.so"]
)
report = {
    "protocol_sha256": hashlib.sha256(
        (HERE / "protocol.json").read_bytes()
    ).hexdigest(),
    "platform": platform.platform(),
    "operator": "agent; not independent human",
    "build": [],
    "cases": [],
    "failures": [],
}


def command(args):
    start = time.perf_counter()
    r = subprocess.run(args, check=False, text=True, capture_output=True)
    report["build"].append(
        {
            "command": args[0:4],
            "seconds": time.perf_counter() - start,
            "returncode": r.returncode,
            "error": r.stderr[-2000:] if r.returncode else None,
        }
    )
    if r.returncode:
        raise RuntimeError(r.stderr)


try:
    command(
        [
            "uv",
            "tool",
            "run",
            "--from",
            "cmake",
            "cmake",
            "-S",
            str(source),
            "-B",
            str(work / "build"),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f"-DORT_HEADERS={deps / 'include'}",
            f"-DJSON_HEADERS={deps}",
            f"-DORT_LIBRARY={lib}",
        ]
    )
    command(
        [
            "uv",
            "tool",
            "run",
            "--from",
            "cmake",
            "cmake",
            "--build",
            str(work / "build"),
            "--parallel",
            "2",
        ]
    )
    packages = [
        (name, ROOT / "artifacts/semantic-handoff-v1" / name)
        for name in ["concat", "gated", "latent"]
    ] + [("regression", ROOT / "artifacts/regression")]
    for name, package in packages:
        m = json.loads((package / "manifest.json").read_text())
        request = json.loads((package / "normal.request.json").read_text())
        variants = {
            case: (
                package,
                json.loads((package / (case + ".request.json")).read_text()),
                True,
            )
            for case in m["validation"]["cases"]
        }
        first = next(iter(request["inputs"]))
        for field, value in [("shape", [999]), ("dtype", "float64")]:
            bad = copy.deepcopy(request)
            bad["inputs"][first][field] = value
            variants["wrong_" + field] = (package, bad, False)
        if m["package_format_version"] == "0.3":
            bad = copy.deepcopy(request)
            bad["semantics"][first]["unit"] = "incompatible"
            variants["wrong_semantics"] = (package, bad, False)
        corrupt = work / (name + "-corrupt")
        shutil.copytree(package, corrupt)
        graph = corrupt / m["graph"]
        graph.write_bytes(graph.read_bytes() + b"changed")
        variants["changed_graph"] = (corrupt, request, False)
        wrong = work / (name + "-golden")
        shutil.copytree(package, wrong)
        expected = wrong / "normal.expected.json"
        value = json.loads(expected.read_text())
        value["values"]["data"][0] += 100
        expected.write_text(json.dumps(value))
        manifest = json.loads((wrong / "manifest.json").read_text())
        for a in manifest["artifacts"]:
            if a["path"] == "normal.expected.json":
                a.update(
                    sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
                    size_bytes=expected.stat().st_size,
                )
        (wrong / "manifest.json").write_text(json.dumps(manifest))
        variants["wrong_golden"] = (wrong, request, False)
        for scenario, (p, req, allowed) in variants.items():
            input_file = work / "request.json"
            input_file.write_text(json.dumps(req))
            outcomes = {}
            outputs = {}
            for arm in ["ambit", "ort"]:
                r = subprocess.run(
                    [
                        str(work / "build" / (arm + "_consumer")),
                        str(p),
                        str(input_file),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                outcomes[arm] = {
                    "accepted": r.returncode == 0,
                    "returncode": r.returncode,
                }
                if r.returncode == 0:
                    outputs[arm] = json.loads(r.stdout)["outputs"]
            row = {
                "model": name,
                "scenario": scenario,
                "expected_accept": allowed,
                "outcomes": outcomes,
                "outputs_equal": outputs.get("ambit") == outputs.get("ort")
                if allowed
                else None,
            }
            report["cases"].append(row)
            if any(v["accepted"] != allowed for v in outcomes.values()) or (
                allowed and not row["outputs_equal"]
            ):
                report["failures"].append(row)
    report["inventory"] = {
        "shared_main_lines": len((source / "main.cpp").read_text().splitlines()),
        "direct_adapter_lines": sum(
            len((source / f).read_text().splitlines())
            for f in ["checked_package.hpp", "ort_adapter.hpp"]
        ),
        "installed_sdk_bytes": sum(
            f.stat().st_size
            for f in prefix.rglob("*")
            if f.is_file() and not f.is_symlink()
        ),
        "note": "Adapter lines are maintained here for this bounded study. Ambit moves implementation to a dependency; it does not eliminate it. Build time is machine time, not human integration effort.",
    }
except Exception as error:
    report["failures"].append({"type": type(error).__name__, "message": str(error)})
    raise
finally:
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "work": str(work),
                "cases": len(report["cases"]),
                "failures": len(report["failures"]),
            }
        )
    )
if report["failures"]:
    raise SystemExit(1)
