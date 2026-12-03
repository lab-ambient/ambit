"""Local package integrity checks, not ONNX/backend validation."""
import hashlib
import json
import re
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
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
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
    if manifest.get('package_format_version') not in ('0.1', '0.2'):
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
    declared = set()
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
        if target.stat().st_size != size:
            raise PackageError(f'E_INTEGRITY: size mismatch {name}')
        actual = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise PackageError(f'E_INTEGRITY: hash mismatch {name}')
    if manifest['graph'] not in declared:
        raise PackageError('E_MANIFEST: graph must be declared as an artifact')
    for entry in root.rglob('*'):
        if entry.is_symlink():
            raise PackageError('E_PATH: symlinks are not allowed')
        if entry.is_file() and entry.relative_to(root).as_posix() not in declared | {'manifest.json'}:
            raise PackageError('E_ARTIFACT: undeclared file')
    return manifest
