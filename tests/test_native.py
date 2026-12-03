"""Run after bootstrap, native build, and synthetic model export."""
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.request
import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get('AMBIT_BINARY', ROOT / 'build/ambit'))
ARTIFACTS = Path(os.environ.get('AMBIT_ARTIFACTS', ROOT / 'artifacts'))
pytestmark = pytest.mark.skipif(not BINARY.exists() or not (ARTIFACTS / 'classification').exists(), reason='native integration requires build + exported packages')


def command(*args):
    return subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_native_golden(task):
    result = command('validate', ARTIFACTS / task)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['passed'] == 3
    result = command('run', ARTIFACTS / task, '--input', ARTIFACTS / task / 'empty.request.json')
    assert json.loads(result.stdout)['status'] == ['unavailable']


@pytest.mark.parametrize('mutation', ['shape', 'nonfinite', 'extra', 'dtype', 'length', 'duplicate'])
def test_invalid_requests(tmp_path, mutation):
    request = json.loads((ARTIFACTS / 'classification/normal.request.json').read_text())
    first = next(iter(request['inputs']))
    if mutation == 'shape': request['inputs'][first]['shape'] = [999999999]
    if mutation == 'nonfinite': request['inputs'][first]['data'][0] = float('inf')
    if mutation == 'extra': request['inputs']['unexpected'] = request['inputs'][first]
    if mutation == 'dtype': request['inputs'][first]['dtype'] = 'float64'
    if mutation == 'length': request['inputs'][first]['data'].pop()
    raw = json.dumps(request)
    if mutation == 'duplicate': raw = '{"inputs": {}, "inputs": {}}'
    path = tmp_path / 'request.json'
    path.write_text(raw)
    result = command('run', ARTIFACTS / 'classification', '--input', path)
    assert result.returncode == 2 and 'error' in json.loads(result.stderr)


def test_damaged_package(tmp_path):
    package = tmp_path / 'package'
    shutil.copytree(ARTIFACTS / 'classification', package)
    model = package / 'pipeline.onnx'
    model.write_bytes(b'x' + model.read_bytes()[1:])
    result = command('inspect', package)
    assert result.returncode == 2 and 'E_INTEGRITY' in result.stderr


def test_traversal_package(tmp_path):
    package = tmp_path / 'package'
    shutil.copytree(ARTIFACTS / 'classification', package)
    path = package / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['artifacts'][0]['path'] = '../outside'
    path.write_text(json.dumps(manifest))
    result = command('inspect', package)
    assert result.returncode == 2 and 'E_PATH' in result.stderr


def test_golden_wrong_expected(tmp_path):
    package = tmp_path / 'package'
    shutil.copytree(ARTIFACTS / 'classification', package)
    expected = package / 'normal.expected.json'
    data = json.loads(expected.read_text())
    data['values']['data'][0] += 10
    expected.write_text(json.dumps(data))
    manifest_path = package / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for item in manifest['artifacts']:
        if item['path'] == expected.name:
            item['size_bytes'] = expected.stat().st_size
            item['sha256'] = hashlib.sha256(expected.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    result = command('validate', package)
    assert result.returncode == 2 and 'E_VALIDATION' in result.stderr


def test_http_and_concurrency():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([str(BINARY), 'serve', str(ARTIFACTS / 'classification'), '--port', str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f'http://127.0.0.1:{port}'
    try:
        for _ in range(100):
            if process.poll() is not None: pytest.fail(process.stderr.read().decode())
            try:
                with urllib.request.urlopen(base + '/v1/health', timeout=.5) as response:
                    assert json.load(response)['status'] == 'ok'
                break
            except OSError: time.sleep(.05)
        else: pytest.fail('server startup timed out')
        body = (ARTIFACTS / 'classification/normal.request.json').read_bytes()
        def infer(_):
            req = urllib.request.Request(base + '/v1/infer', data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=10) as response: return json.load(response)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(infer, range(12)))
        assert all(item == results[0] for item in results)
    finally:
        process.terminate()
        process.wait(timeout=10)
        process.stderr.close()


def test_exported_packages_match_schema():
    import jsonschema
    from ambit_sdk.package import validate_package
    schema = json.loads((ROOT / 'schemas/model-package.schema.json').read_text())
    for task in ['classification', 'regression']:
        manifest = validate_package(ARTIFACTS / task)
        jsonschema.validate(manifest, schema)


def test_http_schema_outputs_match_graph():
    # Both tasks share the same native executable; task-specific widths differ.
    a = json.loads(command('inspect', ARTIFACTS / 'classification').stdout)
    b = json.loads(command('inspect', ARTIFACTS / 'regression').stdout)
    assert a['outputs']['values']['shape'] == [1, 2]
    assert b['outputs']['values']['shape'] == [1, 1]
