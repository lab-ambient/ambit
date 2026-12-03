#!/usr/bin/env python3
"""Run from outside the checkout with a fresh, wheel-only Python environment."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import ambit_sdk
from ambit_sdk.package import PackageError, validate_package

if 'site-packages' not in str(Path(ambit_sdk.__file__).resolve()):
    raise RuntimeError('SDK must be imported from the installed wheel')
with tempfile.TemporaryDirectory() as directory:
    Path(directory, 'manifest.json').write_text(json.dumps({'name': 'invalid'}))
    try:
        validate_package(directory)
    except PackageError:
        pass
    else:
        raise RuntimeError('invalid package was accepted')
    result = subprocess.run([sys.executable, '-m', 'ambit_sdk', 'validate-package', directory], capture_output=True, text=True)
    if result.returncode != 2 or 'Traceback' in result.stderr:
        raise RuntimeError('installed CLI error contract failed')
print('Installed SDK import, validator and CLI: OK (no training dependencies)')
