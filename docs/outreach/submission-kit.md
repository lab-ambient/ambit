# Ambit submission kit

Use this factual description for directories that allow project submissions. Adapt it to the platform's scope and rules. Do not imply a stable release, pretrained model availability, production readiness or measured superiority.

## Identity

- Name: Ambit
- Publisher: Lab Ambient
- Website: https://lab-ambient.github.io/ambit/
- Repository: https://github.com/lab-ambient/ambit
- Quick start: https://lab-ambient.github.io/ambit/guide.html
- FAQ: https://lab-ambient.github.io/ambit/faq.html
- License: Apache-2.0
- Stage: experimental alpha
- Suggested categories: developer tools, machine learning, multimodal AI, SDKs, model deployment
- Banner: https://lab-ambient.github.io/ambit/assets/ambit-banner.png

## Short description

Package ONNX models with tensor contracts, artifact hashes and reference cases, then validate and run them through C++ using ONNX Runtime.

## Directory description

Carry the graph, tensor schema, validity rules and reference outputs through the Python-to-native handoff. Explicit missing-input behavior and package checks make integration assumptions inspectable.

Experimental alpha, built from source. Current execution is ORT CPU with fixed shapes. Capture, automatic clock alignment, mobile accelerators and production HTTP serving are outside the current implementation. Native execution still requires native dependencies.

A published DSADS paired-sensor study includes a matching manual-dropout control. Native measurements report package overhead and recovery checks. See [maintained positioning](../positioning.md) and [all results](../../benchmarks/README.md).

## Historical CI evidence

At commit c2976a6, Linux and macOS CI passed source builds, 64 Python/conformance tests, 4 CTest cases, native installation checks and installed-wheel training/export outside the checkout.

Evidence: https://github.com/lab-ambient/ambit/actions/runs/47200294399

These are engineering checks, not comparative speed, accuracy or sensor-quality benchmarks.

## Useful feedback topics

- Is the package contract sufficient for integrating your own encoder and head?
- Which missing-input cases occur in your application?
- What deployment target would justify extending the current CPU/fixed-shape profile?

## Publication boundaries

Do not use this generated copy for Hacker News: its rules require human-authored posts and prohibit automated posting. DEV's AI-content rules also restrict promotional articles. Do not create false competitor claims to qualify for proprietary-alternative directories. Do not submit repeatedly when a directory has acknowledged receipt.
