"""Published claims must agree with the complete records and controls."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"


@pytest.mark.parametrize("kind", ["fusion", "native"])
@pytest.mark.parametrize("platform", ["macos", "linux"])
def test_records_keep_lossless_provenance_and_fixed_protocol(kind, platform):
    path = RESULTS / f"{kind}-{platform}.json"
    record = json.loads(path.read_text())
    assert (
        record["protocol_sha256"]
        == hashlib.sha256(
            (ROOT / f"benchmarks/{kind}/protocol.json").read_bytes()
        ).hexdigest()
    )
    raw = RESULTS / record["raw"]["file"]
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == record["raw"]["sha256"]
    data = gzip.decompress(raw.read_bytes())
    assert hashlib.sha256(data).hexdigest() == record["raw"]["uncompressed_sha256"]
    complete = json.loads(data)
    assert (
        len(record["runs"]) == len(complete["runs"]) == (10 if kind == "fusion" else 5)
    )
    for compact, original in zip(record["runs"], complete["runs"], strict=True):
        if kind == "fusion":
            assert compact == original
        else:
            for arm, measurement in compact["arms"].items():
                rounds = original["arms"][arm]["rounds"]
                assert len(rounds) == 7
                for r in rounds:
                    assert len(r["samples_ms"]) == 1000
                    values = sorted(r["samples_ms"])
                    assert r["p50_ms"] == values[500] and r["p95_ms"] == values[950]
                assert measurement["p50_ms"] == sorted(r["p50_ms"] for r in rounds)[3]
                assert measurement["p95_ms"] == sorted(r["p95_ms"] for r in rounds)[3]


@pytest.mark.parametrize("platform", ["macos", "linux"])
def test_fusion_metrics_recompute_and_manual_control_is_equivalent(platform):
    record = json.loads((RESULTS / f"fusion-{platform}.json").read_text())
    assert record["data"]["samples"] == {
        "train": 4560,
        "validation": 2280,
        "test": 2280,
    }
    assert {(r["arm"], r["seed"]) for r in record["runs"]} == {
        (a, s) for a in record["protocol"]["arms"] for s in record["protocol"]["seeds"]
    }
    for row in record["runs"]:
        assert row["native_conformance"]["returncode"] == 0
        assert json.loads(row["native_conformance"]["stdout"])["passed"] == 3
        assert len(row["test"]) == 11
        assert len(row["training_losses"]) == 16
        for name, metric in row["test"].items():
            m = np.asarray(metric["confusion_matrix"])
            support = m.sum(1)
            assert m.shape == (19, 19) and (m >= 0).all()
            assert (
                metric["nonfinite_outputs"]
                == metric["nonzero_unavailable_outputs"]
                == 0
            )
            assert metric["samples"] == 2280
            if name == "all_empty":
                assert (
                    metric["coverage"] == 0
                    and m.sum() == 0
                    and metric["accuracy"] is None
                )
                continue
            assert metric["coverage"] == 1 and (support == 120).all()
            assert metric["accuracy"] == pytest.approx(m.trace() / m.sum())
            precision = m.diagonal() / np.maximum(m.sum(0), 1)
            recall = m.diagonal() / support
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
            assert metric["macro_f1"] == pytest.approx(f1.mean())
        assert row["single_loss_mean_accuracy"] == pytest.approx(
            np.mean(
                [
                    row["test"]["missing_" + n]["accuracy"]
                    for n in record["protocol"]["streams"]
                ]
            )
        )
    for seed in record["protocol"]["seeds"]:
        manual = next(
            r
            for r in record["runs"]
            if r["arm"] == "manual_concat_dropout" and r["seed"] == seed
        )
        sdk = next(
            r
            for r in record["runs"]
            if r["arm"] == "ambit_concat_dropout" and r["seed"] == seed
        )
        assert manual["test"] == sdk["test"]
        assert manual["training_losses"] == sdk["training_losses"]
        assert manual["parameters_active"] == sdk["parameters_active"]


@pytest.mark.parametrize("platform", ["macos", "linux"])
def test_native_workload_uses_trained_graphs_and_retains_recovery_cost(platform):
    native = json.loads((RESULTS / f"native-{platform}.json").read_text())
    fusion = json.loads((RESULTS / f"fusion-{platform}.json").read_text())
    models = {r["name"]: r["graph_sha256"] for r in fusion["runs"]}
    for row in native["runs"]:
        assert row["onnxruntime"] == "1.23.2" and row["threads"] == 1
        assert set(row["arms"]) == {
            "ambit_json",
            "direct_ort_json",
            "direct_ort_tensors",
        }
        if row["package"].startswith("ambit_"):
            assert row["graph_sha256"] == models[row["package"]]
        assert row["soak"]["successful_requests"] == 10000
        assert row["soak"]["invalid_requests_rejected"] == 100
        assert len(row["soak"]["rss_snapshots"]) == 11
        assert row["soak"]["rss_snapshots"][-1]["completed"] == 10000
