# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Quickstart example: isolate int8 surrogate drift and restore sweep invariants."""

from __future__ import annotations

import torch
import torch.nn as nn

from sciml_precision_audit import (
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)
from sciml_precision_audit.demo import MultiScaleAeroSurrogate, build_demo_inputs


def main() -> None:
    model = MultiScaleAeroSurrogate(hidden_dim=32, seed=42).eval()
    mach_grid, sweep_cond, sweep_geom, design_cond, design_geom = build_demo_inputs()

    def eval_sweep(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(sweep_cond, sweep_geom)

    def eval_designs(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(design_cond, design_geom)

    entries = layer_group_quantization_audit(model, eval_sweep, mode="dynamic")
    top_group = entries[0].group

    full_int8 = selective_fp32_guard(model, keep_fp32_prefixes=(), mode="dynamic")
    guarded = selective_fp32_guard(model, keep_fp32_prefixes=[top_group], mode="dynamic")

    ref_sweep = eval_sweep(model)
    ref_designs = eval_designs(model)
    full_sweep = sweep_monotonicity_audit(mach_grid, ref_sweep, eval_sweep(full_int8))
    guard_sweep = sweep_monotonicity_audit(mach_grid, ref_sweep, eval_sweep(guarded))
    guard_rank = ranking_fidelity_audit(ref_designs, eval_designs(guarded))

    assert top_group == "c_embedder"
    assert full_sweep.zero_step_plateaus > 0
    assert guard_sweep.zero_step_plateaus == 0
    assert guard_rank.top1_preserved is True

    print(
        f"Top culprit: {top_group} | "
        f"plateaus: {full_sweep.zero_step_plateaus} -> {guard_sweep.zero_step_plateaus} | "
        f"Kendall tau-b: {guard_rank.kendall_tau_b:.4f}"
    )


if __name__ == "__main__":
    main()
