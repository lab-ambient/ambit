import copy
import json
import subprocess

import pytest
from test_native import ARTIFACTS, BINARY, command
from ambit_sdk.package import PackageError, validate_package
from ambit_sdk.semantics import bind_semantics


def test_semantic_contract_native_and_sdk(tmp_path):
    original = ARTIFACTS / 'classification'
    manifest = validate_package(original)
    semantics = {name: {'unit': 'dimensionless', 'preprocessing_id': 'fixture-v1', 'feature_schema_id': name + '-v1'} for name in manifest['inputs']}
    target = bind_semantics(original, tmp_path / 'bound', semantics)
    assert validate_package(target)['package_format_version'] == '0.3'
    assert command('validate', target).returncode == 0
    result = subprocess.run([str(BINARY.parent / 'ambit_tensor_api_test'), str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    request = json.loads((target / 'normal.request.json').read_text())
    for field in ('unit', 'preprocessing_id', 'feature_schema_id'):
        bad = copy.deepcopy(request)
        bad['semantics'][next(iter(semantics))][field] = 'wrong'
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(bad))
        result = command('run', target, '--input', path)
        assert result.returncode != 0 and 'E_SEMANTICS' in result.stderr
    # Prevent silent downgrade of the mandatory semantic profile.
    mpath = target / 'manifest.json'
    changed = json.loads(mpath.read_text()); changed['package_format_version'] = '0.2'
    mpath.write_text(json.dumps(changed))
    with pytest.raises(PackageError, match='E_VERSION'):
        validate_package(target)
    assert command('validate', target).returncode != 0


def test_semantic_export_roundtrip(tmp_path):
    import torch
    from ambit_sdk.export import export_package
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x, torch.ones(x.shape[0], dtype=torch.bool)
    sem = {'x': {'unit': 'm/s2', 'preprocessing_id': 'identity-v1', 'feature_schema_id': 'acceleration-xyz-v1'}}
    path = export_package(Identity(), {'x':torch.ones(1,3)}, tmp_path/'export', name='semantic-example', task={}, input_semantics=sem)
    assert validate_package(path)['input_semantics'] == sem
    result = command('validate', path)
    assert result.returncode == 0, result.stderr
