"""Local package integrity checks, not ONNX/backend validation."""
import hashlib
import json
import re
import math
from pathlib import Path, PurePosixPath


class PackageError(ValueError):
    pass


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PackageError(f"E_MANIFEST: duplicate key {key}")
        result[key] = value
    return result


def _constant(value):
    raise PackageError(f"E_MANIFEST: non-finite constant {value}")


def _path(root, value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise PackageError('E_PATH: invalid artifact path')
    p = PurePosixPath(value)
    if p.is_absolute() or any(part in ('..', '.') for part in value.split('/')) or '' in value.split('/'):
        raise PackageError('E_PATH: path must be normalized and relative')
    target = root
    for part in p.parts:
        target = target / part
        if target.is_symlink():
            raise PackageError('E_PATH: symlinks are not allowed')
    if not target.is_file():
        raise PackageError(f'E_ARTIFACT: missing file {value}')
    return target


def validate_package(directory):
    try:
        return _validate(Path(directory))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise PackageError(f'E_IO: {error}') from error


def _validate(root):
    if root.is_symlink() or not root.is_dir():
        raise PackageError('E_PATH: expected a real directory')
    manifest_path = _path(root, 'manifest.json')
    with manifest_path.open('rb') as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise PackageError('E_LIMIT: manifest exceeds 1 MiB')
    manifest = json.loads(raw.decode('utf-8'), object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(manifest, dict):
        raise PackageError('E_MANIFEST: expected object')
    for field in ('name', 'package_version', 'graph'):
        if not isinstance(manifest.get(field), str) or not manifest[field]:
            raise PackageError(f'E_MANIFEST: invalid {field}')
    if manifest.get('package_format_version') not in ('0.1', '0.2', '0.3'):
        raise PackageError('E_VERSION: unsupported package format')
    if manifest.get('profile') not in ('end_to_end', 'feature_only'):
        raise PackageError('E_MANIFEST: invalid profile')
    if type(manifest.get('opset')) is not int or manifest['opset'] < 1:
        raise PackageError('E_MANIFEST: invalid opset')
    for field in ('inputs', 'outputs', 'modality_registry', 'preprocessing', 'runtime_compatibility', 'resources', 'temporal_policy'):
        if not isinstance(manifest.get(field), dict):
            raise PackageError(f'E_MANIFEST: missing object {field}')
    artifacts = manifest.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        raise PackageError('E_MANIFEST: artifacts must be a nonempty list')
    if manifest['package_format_version'] in ('0.2', '0.3'):
        _profile(manifest)
    if 'input_semantics' in manifest and manifest['package_format_version'] != '0.3':
        raise PackageError('E_VERSION: input semantics require format 0.3')
    if manifest['package_format_version'] == '0.3':
        validate_semantics(manifest.get('input_semantics'), manifest['inputs'])
    declared = set()
    total = 0
    for artifact in artifacts:
        if not isinstance(artifact, dict) or set(artifact) != {'path', 'size_bytes', 'sha256'}:
            raise PackageError('E_MANIFEST: invalid artifact record')
        name = artifact['path']
        target = _path(root, name)
        if name == 'manifest.json' or name in declared:
            raise PackageError('E_MANIFEST: duplicate or self-referencing artifact')
        declared.add(name)
        size, digest = artifact['size_bytes'], artifact['sha256']
        if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise PackageError('E_MANIFEST: invalid size or hash')
        total += size
        if size > 128 * 1024 * 1024 or total > 512 * 1024 * 1024:
            raise PackageError('E_LIMIT: artifact or package exceeds size limit')
        if target.stat().st_size != size:
            raise PackageError(f'E_INTEGRITY: size mismatch {name}')
        actual = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise PackageError(f'E_INTEGRITY: hash mismatch {name}')
    if manifest['package_format_version'] in ('0.2', '0.3'):
        for case in manifest['validation']['cases']:
            if any(case + suffix not in declared for suffix in ('.request.json', '.expected.json')):
                raise PackageError('E_VALIDATION: golden files must be declared')
    if manifest['graph'] not in declared:
        raise PackageError('E_MANIFEST: graph must be declared as an artifact')
    for entry in root.rglob('*'):
        if entry.is_symlink():
            raise PackageError('E_PATH: symlinks are not allowed')
        if entry.is_file() and entry.relative_to(root).as_posix() not in declared | {'manifest.json'}:
            raise PackageError('E_ARTIFACT: undeclared file')
    return manifest


def _profile(manifest):
    def require(condition, message):
        if not condition:
            raise PackageError('E_MANIFEST: ' + message)

    require(manifest['opset'] == 18, 'only opset 18 is supported')
    require(manifest['preprocessing'].get('mode') == 'in_graph', 'unsupported preprocessing')
    require(manifest['temporal_policy'].get('mode') == 'prealigned_window', 'unsupported temporal policy')
    compatibility = manifest['runtime_compatibility']
    require(compatibility.get('api') == '0.2' and compatibility.get('backend') == 'onnxruntime', 'incompatible runtime')
    version = compatibility.get('minimum_version')
    require(isinstance(version, str) and re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version), 'invalid minimum backend version')
    require(tuple(map(int, version.split('.'))) <= (1, 23, 2), 'minimum backend version exceeds supported profile')
    require(manifest['resources'] == {'max_tensor_elements': 1048576, 'max_request_bytes': 16777216}, 'unsupported resources')
    require(isinstance(manifest.get('task'), dict), 'task must be an object')
    for side in ('inputs', 'outputs'):
        require(bool(manifest[side]), 'tensor maps must not be empty')
        for name, spec in manifest[side].items():
            require(bool(name) and '\x00' not in name, 'invalid tensor name')
            require(isinstance(spec, dict) and set(spec) == {'dtype', 'shape'}, 'invalid tensor specification')
            allowed = ('float32', 'bool', 'int64') if side == 'inputs' else ('float32', 'bool')
            require(spec['dtype'] in allowed, 'unsupported tensor dtype')
            shape = spec['shape']
            require(isinstance(shape, list) and 1 <= len(shape) <= 6, 'invalid tensor rank')
            require(all(type(d) is int and 1 <= d <= 1048576 for d in shape), 'invalid tensor dimension')
            require(math.prod(shape) <= 1048576, 'tensor exceeds element limit')
    valid = manifest['outputs'].get('valid', {})
    require(valid.get('dtype') == 'bool' and len(valid.get('shape', [])) == 1, 'valid output must be bool[B]')
    batch = valid['shape'][0]
    require(all(spec['shape'][0] == batch for spec in manifest['outputs'].values()), 'output batch dimensions must agree')
    validation = manifest.get('validation')
    require(isinstance(validation, dict), 'validation must be an object')
    cases = validation.get('cases')
    require(isinstance(cases, list) and bool(cases), 'golden cases required')
    require(all(isinstance(c, str) and re.fullmatch(r'[A-Za-z0-9_-]+', c) for c in cases), 'invalid case name')
    require(len(cases) == len(set(cases)), 'duplicate golden case')
    for field in ('atol', 'rtol'):
        value = validation.get(field)
        require(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1e-3, 'invalid tolerance')


def validate_semantics(semantics, inputs):
    """Exact declared units and representation identities; no inferred conversion."""
    if not isinstance(semantics, dict) or set(semantics) != set(inputs):
        raise PackageError('E_SEMANTICS: every input needs a semantic contract')
    for value in semantics.values():
        if not isinstance(value, dict) or set(value) != {'unit', 'preprocessing_id', 'feature_schema_id'}:
            raise PackageError('E_SEMANTICS: unit, preprocessing_id and feature_schema_id required')
        if any(not isinstance(v, str) or not 1 <= len(v.encode('utf-8')) <= 200 or any(ord(c) < 32 for c in v) for v in value.values()):
            raise PackageError('E_SEMANTICS: bounded non-control text required')
    return semantics
