"""Derive every public benchmark number from retained result records."""

import argparse
import gzip
import hashlib
import html
import json
import re
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/lab-ambient/ambit"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, name):
    raw = ROOT / "results" / f"raw-{name}.json.gz"
    raw.parent.mkdir(exist_ok=True)
    with (
        path.open("rb") as source,
        raw.open("wb") as dest,
        gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as sink,
    ):
        shutil.copyfileobj(source, sink)
    record = read(path)
    record["raw"] = {
        "file": raw.name,
        "sha256": digest(raw),
        "uncompressed_sha256": digest(path),
    }
    # Raw timings remain lossless in gzip; compact records keep every round's percentiles.
    for row in record["runs"]:
        for arm in row.get("arms", {}).values():
            for round in arm["rounds"]:
                round.pop("samples_ms", None)
    (ROOT / "results" / f"{name}.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


def table(headers, rows):
    return (
        '<div class="table-wrap" tabindex="0" aria-label="Scrollable experiment results"><table><thead><tr>'
        + "".join(f'<th scope="col">{html.escape(str(h))}</th>' for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def render():
    content = []
    fusion_ui = []
    native_ui = []
    for path in sorted((ROOT / "results").glob("*.json")):
        record = read(path)
        name = path.stem
        content += [
            f"<h2>{html.escape(name)}</h2>",
            f"<p>{html.escape(record['environment']['platform'])}</p>",
        ]
        if name.startswith("fusion"):
            rows = []
            for row in record["runs"]:
                clean = row["test"]["clean"]
                single = row["single_loss_mean_accuracy"]
                empty = row["test"]["all_empty"]
                passed = row.get("native_conformance", {}).get("returncode") == 0
                rows.append(
                    [
                        row["arm"],
                        row["seed"],
                        f"{clean['accuracy'] * 100:.2f}%",
                        f"{single * 100:.2f}%",
                        f"{row['test']['missing_arms']['accuracy'] * 100:.2f}%",
                        f"{row['test']['missing_legs']['accuracy'] * 100:.2f}%",
                        f"{row['test']['torso_only']['accuracy'] * 100:.2f}%",
                        row["parameters_active"],
                        "PASS" if passed else "FAIL",
                    ]
                )
                fusion_ui.append(
                    {
                        "record": name,
                        "arm": row["arm"],
                        "seed": row["seed"],
                        "clean": clean["accuracy"],
                        "single_loss_mean": single,
                        "empty_coverage": empty["coverage"],
                        "native_pass": passed,
                    }
                )
            content += [
                table(
                    [
                        "Model / training",
                        "Seed",
                        "Clean accuracy",
                        "Mean single loss",
                        "Both arms lost",
                        "Both legs lost",
                        "Torso only",
                        "Active parameters",
                        "Native golden cases",
                    ],
                    rows,
                ),
                "<p>Task accuracy is measured on 2,280 test windows in PyTorch. Native golden checks cover three cases per model, not the complete test set. All-empty input has zero coverage; accuracy is undefined. Noise, macro-F1, per-class confusion matrices, every individual loss and training costs are in the complete record.</p>",
            ]
        else:
            rows = []
            soaks = []
            for row in record["runs"]:
                if row.get("failed"):
                    rows.append([row["package"], "FAILED", row["stderr"], "", "", ""])
                    continue
                for arm, v in row["arms"].items():
                    rows.append(
                        [
                            row["package"],
                            arm,
                            f"{v['p50_ms']:.6f}",
                            f"{v['p95_ms']:.6f}",
                            row["request_bytes"],
                            row["onnxruntime"],
                        ]
                    )
                s = row["soak"]
                delta = (s["rss_after_bytes"] - s["rss_before_bytes"]) / 1024**2
                soaks.append(
                    [
                        row["package"],
                        s["successful_requests"],
                        s["invalid_requests_rejected"],
                        f"{delta:+.2f} MiB",
                        f"{s['process_peak_rss_bytes'] / 1024**2:.2f} MiB",
                    ]
                )
                native_ui.append(
                    {
                        "record": name,
                        "model": row["package"],
                        "ambit_p50_ms": row["arms"]["ambit_json"]["p50_ms"],
                        "direct_p50_ms": row["arms"]["direct_ort_tensors"]["p50_ms"],
                        "json_p50_ms": row["arms"]["direct_ort_json"]["p50_ms"],
                        "successful_requests": s["successful_requests"],
                        "rejected_requests": s["invalid_requests_rejected"],
                        "rss_delta_bytes": s["rss_after_bytes"] - s["rss_before_bytes"],
                    }
                )
            content += [
                table(
                    [
                        "Package",
                        "Arm",
                        "p50 ms",
                        "p95 ms",
                        "Request bytes",
                        "Native ORT",
                    ],
                    rows,
                ),
                table(
                    [
                        "Package",
                        "Correct responses",
                        "Bad requests rejected",
                        "RSS change during soak",
                        "Worker peak RSS",
                    ],
                    soaks,
                ),
                "<p>Compute-only ORT excludes transport and validation; the minimal JSON adapter omits Ambit’s strict contract checks. Warming excludes loading; no network is timed. Worker RSS includes both loaded sessions, so this is not a per-framework memory comparison or proof against all leaks.</p>",
            ]
        content += [
            f'<p><a href="{REPO}/blob/main/benchmarks/results/{name}.json">Complete record</a> · <a href="{REPO}/blob/main/benchmarks/results/{record["raw"]["file"]}">Lossless raw evidence</a></p>'
        ]
    ui = {"fusion": fusion_ui, "native": native_ui}
    (ROOT / "summary.json").write_text(json.dumps(ui, indent=2) + "\n")
    # Homepage uses all predefined arms, not only the best observed model.
    groups = {}
    for row in fusion_ui:
        groups.setdefault(row["record"], {}).setdefault(row["arm"], []).append(
            row["single_loss_mean"]
        )
    cards = []
    labels = {
        "manual_concat_clean": "Manual concat · clean training",
        "manual_concat_dropout": "Manual concat · dropout",
        "ambit_concat_dropout": "Ambit concat · dropout",
        "ambit_gated_dropout": "Ambit gated · dropout",
        "ambit_latent_dropout": "Ambit latent · dropout",
    }
    for record, arms in groups.items():
        bars = []
        best = max(statistics.mean(values) for values in arms.values()) * 100
        for arm, values in arms.items():
            score = statistics.mean(values) * 100
            bars.append(
                f'<div class="benchmark-bar-row{" best" if abs(score - best) < 1e-9 else ""}"><div><span>{labels[arm]}</span><strong>{score:.2f}%</strong></div><div class="benchmark-track" aria-hidden="true"><i style="width:{score:.4f}%"></i></div></div>'
            )
        cards.append(
            f'<div class="benchmark-platform" data-platform="{record.removeprefix("fusion-")}"><h3>DSADS · {"Linux x86_64" if record.endswith("linux") else "macOS ARM"}</h3>'
            + "".join(bars)
            + "</div>"
        )
    snippet = (
        '<section class="benchmark-section" aria-labelledby="benchmark-title"><div class="section-intro"><h2 id="benchmark-title">Real signals.<br>Measured resilience.</h2><p>Five paired body locations. Ten trained models per platform. Mean test accuracy when one sensor unit is missing, averaged across all five losses and both seeds.</p></div><div class="benchmark-platforms">'
        + "".join(cards)
        + '</div><p class="benchmark-boundary"><strong>The manual-dropout control matches Ambit concat.</strong> Improvements over clean-only training come from the training recipe; no proprietary learning advantage is claimed. All-empty inputs have zero coverage. Native ORT comparisons include contract overhead, all timing rounds and 10,000-request recovery soaks per package.</p><a class="text-link" href="benchmarks.html">Explore every result and runtime cost ↗</a></section>'
    )
    home = ROOT.parent / "docs/index.html"
    home.write_text(
        re.sub(
            r"<!-- BENCHMARK START -->.*?<!-- BENCHMARK END -->",
            "<!-- BENCHMARK START -->\n" + snippet + "\n<!-- BENCHMARK END -->",
            home.read_text(),
            flags=re.DOTALL,
        )
    )
    template = (ROOT / "report-template.html").read_text()
    (ROOT.parent / "docs/benchmarks.html").write_text(
        template.replace("<!-- RESULTS -->", "\n".join(content))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--name",
        choices=["fusion-macos", "fusion-linux", "native-macos", "native-linux"],
    )
    args = parser.parse_args()
    if args.input:
        if not args.name:
            parser.error("--name required")
        publish(args.input, args.name)
    render()
