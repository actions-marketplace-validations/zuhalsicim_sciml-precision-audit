# Architecture

`sciml-precision-audit` separates pure-Python physical and ordinal invariant checks from PyTorch submodule-group quantization attribution so CI release gates can run without installing PyTorch while training pipelines can diagnose and repair neural surrogates in place.

## Dataflow

```mermaid
flowchart LR
  Model["FP32 PyTorch Surrogate"] --> Attr["attribution.py (layer_group_quantization_audit)"]
  Attr --> Culprit["Ranked Submodule Groups"]
  Culprit --> Guard["guard.py (selective_fp32_guard)"]
  Model --> Guard
  Guard --> Eval["Sweep & Design Predictions"]
  JSON["Serialized JSON Arrays"] --> Gate["gate.py (audit_json_file / evaluate_gate)"]
  Eval --> Inv["invariants.py (sweep_monotonicity_audit / ranking_fidelity_audit)"]
  Inv --> Gate
  Gate --> Verdict["CLI Exit Code + GITHUB_OUTPUT + Step Summary"]
```

## Module Layout

| Module | Dependencies | Responsibility |
| :--- | :--- | :--- |
| `src/sciml_precision_audit/_constants.py` | Python stdlib | Shared mode constants (`weight_only`, `dynamic`) and lazy export resolver (`PEP 562`). |
| `src/sciml_precision_audit/invariants.py` | Python stdlib | 1D coordinate-sweep monotonicity, zero-step plateau counting, finite-difference slope MAE, tie-adjusted Kendall tau-b, Spearman rho, and top-1 preservation. |
| `src/sciml_precision_audit/gate.py` | Python stdlib | Threshold validation, JSON fixture parsing, GitHub Actions output serialization, and Markdown step summary rendering. |
| `src/sciml_precision_audit/guard.py` | `torch` | Deterministic symmetric int8 linear projection (`QuantizedLinear` for `W8A32` and `W8A8`) and `selective_fp32_guard`. |
| `src/sciml_precision_audit/attribution.py` | `torch` | One-group-at-a-time quantization perturbation (`layer_group_quantization_audit`) ranking submodule groups by mean absolute drift. |
| `src/sciml_precision_audit/demo.py` | `torch` | Deterministic 6-group `[AoA, Mach]` aerodynamic surrogate (`MultiScaleAeroSurrogate`) reproducing coordinate-scale quantization collapse. |
| `src/sciml_precision_audit/presets.py` & `_presets_report.py` | `torch`, optional `transformers` | Live `facebook/esm2_t6_8M_UR50D` missense-mutation and long-range Top-L contact Jaccard audit. |
| `src/sciml_precision_audit/cli.py` | Python stdlib (lazy `torch`) | `sciml-audit` command-line entrypoint supporting `--audit-json`, `--demo`, and `--preset`. |

## Extension Guide

1. **Custom Submodule Grouping:** Pass `group_fn=lambda name, mod: ...` to `layer_group_quantization_audit` to group transformer blocks, Fourier modes, or conditioning MLPs under domain-specific prefixes, or return `None` to skip frozen layers.
2. **Adding a New Foundation-Model Preset:** Register the preset identifier in `AVAILABLE_PRESETS` in `_constants.py`, implement an evaluator returning structured regime metrics in `presets.py`, and add a deterministic offline unit test in `tests/test_presets.py`.
3. **Adding a New Pure-Stdlib Invariant:** Implement the check in `invariants.py` using `_to_float_list` so Python lists, NumPy arrays, and PyTorch tensors all work without importing NumPy or PyTorch at module load time, then wire optional thresholds into `GateThresholds` in `gate.py`.
