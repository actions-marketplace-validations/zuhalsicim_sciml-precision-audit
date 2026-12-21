# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for pure-PyTorch int8 linear quantization and selective fp32 guarding."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sciml_precision_audit import (
    QuantizedLinear,
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)
from sciml_precision_audit.demo import MultiScaleAeroSurrogate, build_demo_inputs


@pytest.mark.parametrize("mode", ["dynamic", "weight_only"])
def test_multiscale_surrogate_attribution_and_selective_fp32_guard(mode: str) -> None:
    model = MultiScaleAeroSurrogate(hidden_dim=32, seed=42)
    model.eval()
    original_embedder_weight = model.c_embedder[0].weight.detach().clone()

    mach_grid, sweep_cond, sweep_geom, design_cond, design_geom = build_demo_inputs()

    def eval_sweep(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(sweep_cond, sweep_geom)

    def eval_designs(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(design_cond, design_geom)

    ref_sweep = eval_sweep(model)
    ref_designs = eval_designs(model)

    ref_check = sweep_monotonicity_audit(mach_grid, ref_sweep, ref_sweep, "increasing")
    assert ref_check.violations == 0
    assert ref_check.zero_step_plateaus == 0

    entries = layer_group_quantization_audit(model, eval_sweep, mode=mode)
    assert len(entries) == 6
    assert entries[0].group == "c_embedder"
    assert entries[0].drift > entries[1].drift * 10.0

    assert isinstance(model.c_embedder[0], nn.Linear)
    assert torch.equal(model.c_embedder[0].weight, original_embedder_weight)

    full_quant = selective_fp32_guard(model, keep_fp32_prefixes=(), mode=mode)
    guarded = selective_fp32_guard(model, keep_fp32_prefixes=["c_embedder"], mode=mode)

    for name, module in guarded.named_modules():
        if name.startswith("c_embedder.") and isinstance(module, (nn.Linear, QuantizedLinear)):
            assert isinstance(module, nn.Linear)
            assert module.weight.dtype == torch.float32
        elif isinstance(module, nn.Linear):
            pytest.fail(f"Expected non-guarded linear layer {repr(name)} to be quantized.")

    quantized_layers = [m for m in guarded.modules() if isinstance(m, QuantizedLinear)]
    assert len(quantized_layers) == 8

    full_sweep_report = sweep_monotonicity_audit(
        mach_grid, ref_sweep, eval_sweep(full_quant), "increasing"
    )
    guarded_sweep_report = sweep_monotonicity_audit(
        mach_grid, ref_sweep, eval_sweep(guarded), "increasing"
    )

    assert full_sweep_report.mean_abs_drift > 3.0 * guarded_sweep_report.mean_abs_drift
    assert guarded_sweep_report.zero_step_plateaus == 0
    assert guarded_sweep_report.violations == 0

    if mode == "dynamic":
        assert full_sweep_report.zero_step_plateaus >= 10
        full_rank = ranking_fidelity_audit(ref_designs, eval_designs(full_quant))
        guarded_rank = ranking_fidelity_audit(ref_designs, eval_designs(guarded))
        assert full_rank.pairwise_inversions > 0
        assert guarded_rank.pairwise_inversions == 0
        assert guarded_rank.top1_preserved is True
