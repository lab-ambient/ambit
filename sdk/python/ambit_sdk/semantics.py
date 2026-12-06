"""Author-declared input semantics for existing, verified packages."""
import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .package import PackageError, validate_package, validate_semantics


def bind_semantics(source, destination, semantics):
    """Copy a verified package into format 0.3 without changing graph weights.

    The model author must establish these declarations from training/preprocessing
    provenance. This function does not discover units or validate their truth.
    """
    source, destination = Path(source), Path(destination)
    manifest = validate_package(source)
    if manifest['package_format_version'] not in ('0.2', '0.3'):
        raise PackageError('E_VERSION: semantic binding requires format 0.2 or 0.3')
    semantics = copy.deepcopy(validate_semantics(semantics, manifest['inputs']))
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ambit-semantics-', dir=destination.parent) as tmp:
        staging = Path(tmp) / 'package'
        shutil.copytree(source, staging, symlinks=True)
        manifest = validate_package(staging)  # detect concurrent source changes
        manifest['package_format_version'] = '0.3'
        manifest['input_semantics'] = semantics
        for case in manifest['validation']['cases']:
            path = staging / (case + '.request.json')
            request = json.loads(path.read_text())
            request['semantics'] = semantics
            path.write_text(json.dumps(request, allow_nan=False) + '\n')
        for artifact in manifest['artifacts']:
            path = staging / artifact['path']
            artifact['size_bytes'] = path.stat().st_size
            artifact['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        validate_package(staging)
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    return destination
