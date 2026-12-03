import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from ambit_sdk.package import PackageError, validate_package


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = b'opaque test fixture, not an ONNX model'
        (self.root / 'model.fixture').write_bytes(self.payload)
        self.manifest = dict(package_format_version='0.1', name='fixture', package_version='0.0.1', profile='feature_only', graph='model.fixture', opset=1,
                             artifacts=[dict(path='model.fixture', size_bytes=len(self.payload), sha256=hashlib.sha256(self.payload).hexdigest())])
        for field in ('inputs', 'outputs', 'modality_registry', 'preprocessing', 'runtime_compatibility', 'resources', 'temporal_policy'):
            self.manifest[field] = {}
        self.save()

    def save(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))

    def test_contract_fixture(self):
        self.assertEqual(validate_package(self.root)['name'], 'fixture')

    def test_corrupted_artifact(self):
        (self.root / 'model.fixture').write_bytes(b'x' * len(self.payload))
        with self.assertRaisesRegex(PackageError, 'hash mismatch'):
            validate_package(self.root)

    def test_path_escape(self):
        for name in ('../model.fixture', '/tmp/model.fixture', 'a/../model.fixture'):
            with self.subTest(name=name):
                self.manifest['artifacts'][0]['path'] = name
                self.save()
                with self.assertRaisesRegex(PackageError, 'E_PATH'):
                    validate_package(self.root)

    def test_symlink(self):
        (self.root / 'model.fixture').unlink()
        (self.root / 'model.fixture').symlink_to(self.root / 'manifest.json')
        with self.assertRaisesRegex(PackageError, 'symlink'):
            validate_package(self.root)

    def test_duplicate_key(self):
        (self.root / 'manifest.json').write_text('{"name":"a","name":"b"}')
        with self.assertRaisesRegex(PackageError, 'duplicate'):
            validate_package(self.root)

    def test_nonfinite(self):
        (self.root / 'manifest.json').write_text('{"value":NaN}')
        with self.assertRaisesRegex(PackageError, 'non-finite'):
            validate_package(self.root)

    def test_unsupported_version(self):
        self.manifest['package_format_version'] = '99'
        self.save()
        with self.assertRaisesRegex(PackageError, 'E_VERSION'):
            validate_package(self.root)

    def test_undeclared_file(self):
        (self.root / 'extra').write_text('extra')
        with self.assertRaisesRegex(PackageError, 'undeclared'):
            validate_package(self.root)

    def test_boolean_size(self):
        self.manifest['artifacts'][0]['size_bytes'] = True
        self.save()
        with self.assertRaisesRegex(PackageError, 'invalid size'):
            validate_package(self.root)

    def test_missing_graph_declaration(self):
        self.manifest['graph'] = 'other.onnx'
        self.save()
        with self.assertRaisesRegex(PackageError, 'graph must'):
            validate_package(self.root)

    def test_oversized_manifest(self):
        (self.root / 'manifest.json').write_bytes(b' ' * (1024 * 1024 + 1))
        with self.assertRaisesRegex(PackageError, 'E_LIMIT'):
            validate_package(self.root)


if __name__ == '__main__':
    unittest.main()
