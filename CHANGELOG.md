# Changelog

All notable changes to `sciml-precision-audit` are documented in this file.

## [Unreleased]

### Added
- Split the test suite into 1:1 domain test modules (`test_stagnation.py`, `test_invariants.py`, `test_krylov.py`, `test_attribution.py`, `test_guard.py`, `test_gate.py`, `test_demo.py`, `test_presets.py`, `test_cli.py`) and separated preset reporting into `_presets_report.py`.
- Added runnable `examples/01_quickstart.py` and `examples/02_custom_array_audit.py` verified in CI.
- Added `NOTICE`, 2-line Apache-2.0 SPDX headers enforced by `scripts/check_spdx.py`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `.typos.toml`, `.github/pull_request_template.md`, `zizmor` workflow auditing, and `actions/attest-build-provenance` in PyPI publishing.

## [0.2.2] - 2026-12-08

### Added
- Composite GitHub Action (`action.yml`) and torch-free `sciml-audit --audit-json` release gate with `GITHUB_OUTPUT` and `GITHUB_STEP_SUMMARY` support.
- Live `esm2-8m` Hugging Face preset auditing masked PPPL drift, missense mutation Kendall tau-b, and long-range Top-L contact Jaccard under selective `fp32` guarding.
- Pure-PyTorch deterministic `QuantizedLinear` (`weight_only` W8A32 and `dynamic` W8A8), `layer_group_quantization_audit`, and `selective_fp32_guard`.
