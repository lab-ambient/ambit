#!/usr/bin/env python3
"""Fetch exact, checksum-verified native development dependencies (not needed to run)."""
import hashlib
import platform
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / '.deps'
FILES = {
 'ort.nupkg': ('https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.23.2/microsoft.ml.onnxruntime.1.23.2.nupkg', '25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a'),
 'json.hpp': ('https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp', 'aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63'),
 'httplib.h': ('https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.20.0/httplib.h', '2831f48258d8e20ea88ea82c63f15014ced0a584cbdb1cd3bea1a60b6fb971e5'),
}


def main():
    DEPS.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = DEPS / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            temporary = path.with_suffix('.download')
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as out:
                shutil.copyfileobj(response, out)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                temporary.unlink()
                raise RuntimeError(f'Checksum mismatch: {name}')
            temporary.replace(path)
    target = {('Darwin', 'arm64'): 'osx-arm64', ('Darwin', 'x86_64'): 'osx-x64', ('Linux', 'x86_64'): 'linux-x64'}.get((platform.system(), platform.machine()))
    if not target:
        raise RuntimeError('Bootstrap supports macOS arm64/x64 and Linux x64 only')
    include = DEPS / 'onnxruntime/include'
    lib = DEPS / 'onnxruntime/lib'
    include.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DEPS / 'ort.nupkg') as archive:
        for name in archive.namelist():
            destination = None
            if name.startswith('build/native/include/') and name.endswith('.h'):
                destination = include / Path(name).name
            elif name.startswith(f'runtimes/{target}/native/') and not name.endswith('/'):
                destination = lib / Path(name).name
            if destination:
                with archive.open(name) as src, destination.open('wb') as out:
                    shutil.copyfileobj(src, out)
    # SONAME compatibility for platforms whose NuGet archive omits symlinks.
    for suffix in ['.so', '.dylib']:
        base = lib / ('libonnxruntime' + suffix)
        if base.exists():
            aliases = ['libonnxruntime.so.1', 'libonnxruntime.so.1.23.2'] if suffix == '.so' else ['libonnxruntime.1.23.2.dylib']
            for alias in aliases:
                p = lib / alias
                if not p.exists():
                    p.symlink_to(base.name)
    notices = DEPS / 'notices'
    notices.mkdir(exist_ok=True)
    with zipfile.ZipFile(DEPS / 'ort.nupkg') as archive:
        for name in archive.namelist():
            if any(term in Path(name).name.lower() for term in ('license', 'thirdpartynotice')) and not name.endswith('/'):
                (notices / ('onnxruntime-' + Path(name).name)).write_bytes(archive.read(name))
    for name in ('json.hpp', 'httplib.h'):
        # Include the upstream header with its embedded license in distributions.
        shutil.copyfile(DEPS / name, notices / name)
    print(f'Native dependencies ready: {target}; ONNX Runtime 1.23.2')


if __name__ == '__main__':
    main()
