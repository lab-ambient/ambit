# Contributing to Ambit

Ambit is experimental. Discuss substantial schema, backend or architecture changes in an issue before implementation. Small correctness fixes and documentation improvements can go directly to a pull request.

## Development

Follow README's locked environment, bootstrap, export and build steps. Then run:

```bash
python -m pytest tests conformance -q
ctest --test-dir build --output-on-failure
python -m build sdk/python
```

Add contract tests for behavioral changes and native tests when changing deployment code. Keep core interfaces task-independent. Never replace missing data with a plausible prediction without an explicit validity result. Fix the underlying behavior rather than weakening tolerances to make tests pass.

## Pull requests

Explain the problem, the resulting behavior and validation. Include relevant failed cases, supported platforms and performance methodology. Don't commit model weights, downloaded dependencies, API keys or private data. Keep unrelated changes separate.

## Compatibility

Package format 0.2 and ABI v1 are experimental; document breaking changes in CHANGELOG.md. Manifest changes require coordinated exporter, SDK validator, native loader, schema and conformance updates. Never silently reinterpret an older format.

## License

Contributions are provided under Apache-2.0. Only submit code and assets you have the right to contribute. Preserve upstream attribution. No CLA is currently required.
