# Security policy

## Status and reporting

This is experimental research/development software with no production security guarantee or response-time SLA. Supported security fixes target the main branch.

Use GitHub's private vulnerability reporting for this repository if available. If unavailable, open a non-sensitive issue asking for a private contact; do not include exploit details, personal data or credentials in public issues.

## Trust boundaries

- Model packages are executable computation. Hash validation detects corruption, not malicious publishers. Use reviewed packages only and isolate execution at the process/container/OS level when appropriate.
- ONNX graphs may allocate intermediate memory or run for long periods despite input caps. The runtime does not implement a kernel sandbox, hard execution deadline or full graph resource proof.
- Native models are loaded from verified graph bytes; external-data graphs and custom plugins are not supported. Package files must remain immutable during validation/use; the loader is not a defense against an attacker concurrently changing files on disk.
- The HTTP server is loopback-only, without authentication/TLS. It rejects browser Origin requests to infer, but this is not a complete local-hostile-process defense. Never expose it through a public reverse proxy as-is.
- Golden vectors are not an attestation of model quality. A package author controls them; independently evaluate third-party models.
- Actual dependency versions and behavior must be tested before upgrading. Bootstrap downloads use pinned SHA-256 values.

Do not use the synthetic examples for medical, safety-critical or production decisions.
