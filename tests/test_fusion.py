import pytest
import torch
from ambit_sdk.fusion import FusionModel
from ambit_sdk.temporal import causal_mask
import numpy as np


@pytest.mark.parametrize('strategy', ['concat', 'gated', 'latent'])
def test_mask_invariance_and_empty(strategy):
    torch.manual_seed(3)
    model = FusionModel([3, 2], strategy=strategy).eval()
    a, b = torch.randn(2, 8, 3), torch.randn(2, 5, 2)
    am, bm = torch.ones(2, 8, dtype=torch.bool), torch.ones(2, 5, dtype=torch.bool)
    am[:, 3:] = False
    aq, bq = torch.ones(2, 8), torch.ones(2, 5)
    reference, _ = model(a, am, aq, b, bm, bq)
    a[:, 3:] = float('nan')
    aq[:, 3:] = float('nan')
    actual, valid = model(a, am, aq, b, bm, bq)
    torch.testing.assert_close(reference, actual)
    assert valid.all()
    am[:] = False
    bm[:] = False
    result, valid = model(a, am, aq, b, bm, bq)
    assert torch.isfinite(result).all() and torch.count_nonzero(result) == 0
    assert not valid.any()


@pytest.mark.parametrize('strategy', ['concat', 'gated', 'latent'])
def test_batch_isolation_and_gradients(strategy):
    model = FusionModel([3, 2], strategy=strategy).eval()
    a = torch.randn(2, 8, 3, requires_grad=True)
    am = torch.ones(2, 8, dtype=torch.bool)
    am[:, 4:] = False
    b = torch.randn(2, 5, 2, requires_grad=True)
    args = [a, am, torch.ones(2, 8), b, torch.ones(2, 5, dtype=torch.bool), torch.ones(2, 5)]
    out, _ = model(*args)
    single, _ = model(*(x[:1] for x in args))
    torch.testing.assert_close(out[:1], single)
    out.square().mean().backward()
    assert torch.isfinite(a.grad).all()
    assert torch.count_nonzero(a.grad[:, 4:]) == 0


def test_causal_availability():
    valid = np.array([True, True, True])
    result = causal_mask(valid, np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([1, 4, 3]), query_start=0, query_end=2, decision_time=2)
    np.testing.assert_array_equal(result, [True, False, False])
    with pytest.raises(ValueError):
        causal_mask(valid, np.array([2, 1, 2]), np.array([1, 2, 3]), np.array([1, 2, 3]), query_start=0, query_end=2, decision_time=2)


def test_reject_invalid_valid_data():
    model = FusionModel([3])
    x = torch.ones(1, 2, 3)
    x[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        model(x, torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2))
