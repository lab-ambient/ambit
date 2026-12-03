# Ambit development rules

- Read docs/design.md and docs/roadmap.md before changing architecture.
- Keep SDK and native Runtime independently installable; Runtime must not require Python.
- Do not claim inference works until an actual backend and conformance tests run.
- Do not hardcode application classes into core interfaces.
- Treat package paths, tensor sizes, timestamps and external weights as untrusted inputs.
- Never silently ignore invalid shapes, absent modalities, incompatible versions or unsupported operators.
- Keep pretrained weights and private datasets out of Git.
- Add tests for contract changes; compare SDK/native behavior with shared vectors.
- The team selected Apache-2.0. Preserve attribution and review third-party licenses. Publishing a tagged release is separate from pushing code.
