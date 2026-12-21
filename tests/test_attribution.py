# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for submodule-group quantization attribution."""

from __future__ import annotations

import torch
import torch.nn as nn

from sciml_precision_audit import layer_group_quantization_audit
from sciml_precision_audit.demo import MultiScaleAeroSurrogate, build_demo_inputs


def test_custom_group_fn_and_scalar_eval_fn() -> None:
    model = MultiScaleAeroSurrogate(hidden_dim=16, seed=7)
    model.eval()
    _, sweep_cond, sweep_geom, _, _ = build_demo_inputs()

    def scalar_eval(candidate: nn.Module) -> float:
        with torch.no_grad():
            return float(candidate(sweep_cond, sweep_geom).mean().item())

    def custom_group(name: str) -> str | None:
        if name.startswith("c_embedder"):
            return "conditioning"
        if name.startswith("trunk_"):
            return "trunk"
        return "io"

    entries = layer_group_quantization_audit(
        model,
        eval_fn=scalar_eval,
        group_fn=custom_group,
        mode="weight_only",
    )
    assert {e.group for e in entries} == {"conditioning", "trunk", "io"}
    assert entries[0].group == "conditioning"
    assert entries[0]["group"] == "conditioning"
    assert entries[0].to_dict()["mode"] == "weight_only"
