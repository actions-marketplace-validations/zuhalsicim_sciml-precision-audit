# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for Krylov-like ill-conditioned residual stages under selective fp32 guarding."""

from __future__ import annotations

import torch
import torch.nn as nn

from sciml_precision_audit import (
    layer_group_quantization_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)


class KrylovDefectBlock(nn.Module):
    """Two-stage operator pairing an ill-conditioned defect projection with a smooth mixer."""

    def __init__(self) -> None:
        super().__init__()
        self.defect_proj = nn.Linear(2, 8, bias=True)
        self.smooth_mixer = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Tanh(),
            nn.Linear(8, 1, bias=False),
        )
        with torch.no_grad():
            # Large background column paired with fine residual column mimics b - A x defect cancellation.
            self.defect_proj.weight[:, 0] = torch.linspace(0.02, 0.05, 8)
            self.defect_proj.weight[:, 1] = torch.linspace(35.0, 55.0, 8)
            self.defect_proj.bias.copy_(-self.defect_proj.weight[:, 0] * 100.0)
            self.smooth_mixer[0].weight.copy_(0.25 * torch.eye(8))
            self.smooth_mixer[2].weight.fill_(0.125)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.smooth_mixer(self.defect_proj(x)).squeeze(-1)


def test_krylov_defect_projection_attribution_and_fp32_guard_restoration() -> None:
    model = KrylovDefectBlock().eval()
    residual_grid = torch.linspace(0.0, 0.02, 21)
    background = torch.full_like(residual_grid, 100.0)
    inputs = torch.stack([background, residual_grid], dim=-1)

    def eval_fn(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(inputs)

    entries = layer_group_quantization_audit(model, eval_fn=eval_fn, mode="dynamic")
    assert entries[0].group == "defect_proj"
    assert entries[0].drift > entries[1].drift * 5.0

    ref_out = eval_fn(model)
    full_int8 = selective_fp32_guard(model, keep_fp32_prefixes=(), mode="dynamic")
    guarded = selective_fp32_guard(model, keep_fp32_prefixes=["defect_proj"], mode="dynamic")

    full_sweep = sweep_monotonicity_audit(residual_grid, ref_out, eval_fn(full_int8), "increasing")
    guard_sweep = sweep_monotonicity_audit(residual_grid, ref_out, eval_fn(guarded), "increasing")

    assert full_sweep.zero_step_plateaus > 0
    assert guard_sweep.zero_step_plateaus == 0
    assert guard_sweep.violations == 0
    assert guard_sweep.mean_abs_drift < full_sweep.mean_abs_drift * 0.25
