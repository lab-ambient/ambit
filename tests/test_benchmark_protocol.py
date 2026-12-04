"""Controls for real-data benchmark validity, independent of favorable outcomes."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fusion_study", ROOT / "benchmarks/fusion/study.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_protocol_keeps_subjects_disjoint_and_manual_dropout_control():
    groups = [set(v) for v in study.PROTOCOL["subjects"].values()]
    assert all(
        not a.intersection(b) for i, a in enumerate(groups) for b in groups[i + 1 :]
    )
    assert study.PROTOCOL["arms"][:3] == [
        "manual_concat_clean",
        "manual_concat_dropout",
        "ambit_concat_dropout",
    ]
    assert len(study.PROTOCOL["seeds"]) == 2


@pytest.mark.parametrize("missing", [(), (1, 2), tuple(range(5))])
def test_manual_control_matches_sdk_forward_and_parameter_gradients(missing):
    mean, std = np.zeros((5, 9), "f4"), np.ones((5, 9), "f4")
    torch.manual_seed(7)
    manual = study.SensorModel("manual_concat_dropout", mean, std)
    torch.manual_seed(7)
    sdk = study.SensorModel("ambit_concat_dropout", mean, std)
    x = torch.randn(2, 5, 125, 9)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[:, list(missing)] = False
    a, av = manual(*study.inputs(x, mask).values())
    b, bv = sdk(*study.inputs(x, mask).values())
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(av, bv)
    a.sum().backward()
    b.sum().backward()
    params = dict(sdk.named_parameters())
    for name, p in manual.named_parameters():
        torch.testing.assert_close(p.grad, params[name].grad, rtol=0, atol=0)
    if len(missing) == 5:
        assert not av.any()
        assert torch.equal(a, torch.zeros_like(a))


def test_unavailable_is_coverage_not_correct_class_zero():
    metrics = study.metrics(np.array([0, 1]), np.array([0, 0]), [False, False])
    assert (
        metrics["coverage"] == 0
        and metrics["accuracy"] is None
        and metrics["macro_f1"] is None
    )
    metrics = study.metrics(np.array([0, 1]), np.array([0, 0]), [True, False])
    assert metrics["coverage"] == 0.5 and metrics["accuracy"] == 1
