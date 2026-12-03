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


@pytest.mark.parametrize('strategy', ['gated', 'latent'])
def test_extreme_negative_valid_logits_not_overridden_by_padding(strategy):
    model = FusionModel([1, 1], hidden_dim=1, output_tokens=1, strategy=strategy)
    with torch.no_grad():
        model.modality.zero_()
        for projection in model.projections:
            projection.weight.fill_(1)
            projection.bias.zero_()
        for gate in model.gates:
            gate.weight.zero_()
            gate.bias.fill_(-20000)
        model.expand.weight.fill_(1)
        model.expand.bias.zero_()
        model.queries.fill_(1)
    x = torch.tensor([[[-20000.0]]], requires_grad=True)
    result, valid = model(x, torch.tensor([[True]]), torch.ones(1, 1),
                          torch.zeros(1, 1, 1), torch.tensor([[False]]), torch.zeros(1, 1))
    torch.testing.assert_close(result, x)
    assert valid.item()
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize('strategy', ['concat', 'gated', 'latent'])
def test_all_empty_backward_finite(strategy):
    model = FusionModel([2], strategy=strategy)
    x = torch.full((2, 3, 2), float('nan'), requires_grad=True)
    out, valid = model(x, torch.zeros(2, 3, dtype=torch.bool), torch.full((2, 3), float('nan')))
    out.sum().backward()
    assert not valid.any()
    assert torch.isfinite(x.grad).all() and not x.grad.any()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize('query', [0.5, True, 2**63, float('nan')])
def test_causal_query_type_and_range(query):
    with pytest.raises(ValueError, match='int64'):
        causal_mask(np.array([True]), np.array([0]), np.array([1]), np.array([1]),
                    query_start=query, query_end=1, decision_time=1)
