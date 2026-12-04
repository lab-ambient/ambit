"""Run each model in a fresh native worker; retain all timing samples."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--binary", type=Path, default=Path("build/ambit_native_benchmark")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("packages", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = {
        "protocol": json.loads((ROOT / "protocol.json").read_text()),
        "protocol_sha256": hashlib.sha256(
            (ROOT / "protocol.json").read_bytes()
        ).hexdigest(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "runs": [],
    }
    for index, package in enumerate(args.packages):
        target = args.out / f"run-{index}.json"
        process = subprocess.run(
            [str(args.binary.resolve()), str(package.resolve()), str(target.resolve())],
            capture_output=True,
            check=False,
            text=True,
            timeout=600,
        )
        if process.returncode:
            result["runs"].append(
                {
                    "package": package.name,
                    "failed": True,
                    "returncode": process.returncode,
                    "stderr": process.stderr,
                }
            )
        else:
            result["runs"].append(json.loads(target.read_text()))
        (args.out / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(process.stdout if not process.returncode else process.stderr, flush=True)
    if any(row.get("failed") for row in result["runs"]):
        raise SystemExit("one or more native comparisons failed; records retained")


if __name__ == "__main__":
    main()
