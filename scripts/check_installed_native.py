"""Relocate an installed SDK and compile an independent consumer against it."""

import argparse
import json
import platform
import pathlib
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("prefix", type=pathlib.Path)
parser.add_argument("packages", nargs="+", type=pathlib.Path)
parser.add_argument("--report", type=pathlib.Path)
args = parser.parse_args()
results = {
    "platform": platform.platform(),
    "scope": "Relocated CMake consumer; package reference cases, not a user study",
    "packages": [],
}
root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="ambit-consumer-") as tmp:
    tmp = pathlib.Path(tmp)
    prefix = tmp / "relocated SDK with spaces"
    shutil.copytree(args.prefix, prefix, symlinks=True)
    shutil.copytree(root / "examples/native-consumer", tmp / "consumer")
    for path in (prefix / "lib/cmake/Ambit").glob("*.cmake"):
        assert str(root) not in path.read_text(), f"Build path leaked into {path.name}"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp / "consumer"),
            "-B",
            str(tmp / "build"),
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(tmp / "build")], check=True)
    for package in args.packages:
        completed = subprocess.run(
            [str(tmp / "build/consumer"), str(package.resolve())],
            check=True,
            capture_output=True,
            text=True,
        )
        result = json.loads(completed.stdout)
        print(completed.stdout, end="")
        results["packages"].append({"package": str(package), **result})
if args.report:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
