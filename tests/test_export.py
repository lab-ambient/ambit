"""Exporter transactions, ownership, and native conformance for every strategy."""
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch
from ambit_sdk.export import export_package
from ambit_sdk.fusion import FusionModel
from ambit_sdk.package import validate_package


def inputs():
    return {'tokens': torch.randn(1, 3, 2, requires_grad=True), 'mask': torch.ones(1, 3, dtype=torch.bool),
            'quality': torch.ones(1, 3)}


@pytest.mark.parametrize('strategy', ['concat', 'gated', 'latent'])
def test_export_native_roundtrip_and_model_ownership(tmp_path, strategy):
    model = FusionModel([2], strategy=strategy).train()
    # Preserve mixed module modes as well as weights and parameter identity.
    model.projections[0].eval()
    modes = [module.training for module in model.modules()]
    parameters = list(model.parameters())
    weights = {key: value.clone() for key, value in model.state_dict().items()}
    sample = inputs()
    empty = {key: value.clone() for key, value in sample.items()}
    empty['mask'].fill_(False)
    path = export_package(model, sample, tmp_path / 'model', name='fusion', task={},
                          profile='feature_only', cases={'empty': empty})
    assert [module.training for module in model.modules()] == modes
    assert all(a is b for a, b in zip(parameters, model.parameters()))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[key])
    assert validate_package(path)['profile'] == 'feature_only'
    assert 'not supplied' in (path / 'MODEL_CARD.md').read_text()
    binary = Path(os.environ.get('AMBIT_BINARY', Path(__file__).resolve().parents[1] / 'build/ambit'))
    if not binary.exists():
        pytest.skip('native roundtrip requires a compiled Runtime')
    result = subprocess.run([str(binary), 'validate', str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['passed'] == 2
    with pytest.raises(FileExistsError):
        export_package(model, sample, path, name='fusion', task={})


@pytest.mark.parametrize('case', ['../escaped', '/absolute', 'a/b', '', 'normal'])
def test_export_rejects_unsafe_or_reserved_cases(tmp_path, case):
    with pytest.raises(ValueError):
        export_package(FusionModel([2]), inputs(), tmp_path / 'model', name='test', task={}, cases={case: inputs()})
    assert list(tmp_path.iterdir()) == []


def test_export_failure_cleans_staging_and_preserves_model(tmp_path):
    class Broken(torch.nn.Module):
        def forward(self, value):
            raise RuntimeError('intentional export failure')
    model = Broken().train()
    with pytest.raises(RuntimeError, match='intentional'):
        export_package(model, {'x': torch.ones(1, 2)}, tmp_path / 'model', name='test', task={})
    assert model.training
    assert list(tmp_path.iterdir()) == []


def test_export_rejects_wrong_validity_shape(tmp_path):
    class Wrong(torch.nn.Module):
        def forward(self, x):
            return x * 2, x > 0
    with pytest.raises(ValueError, match='valid'):
        export_package(Wrong(), {'x': torch.ones(1, 2)}, tmp_path / 'model', name='test', task={})
    assert list(tmp_path.iterdir()) == []
