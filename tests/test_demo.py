# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in multi-scale aerodynamic demo report formatting."""

from __future__ import annotations

from sciml_precision_audit import ranking_fidelity_audit
from sciml_precision_audit.attribution import LayerGroupAuditEntry
from sciml_precision_audit.demo import DemoAuditResult, format_demo_report
from sciml_precision_audit.invariants import SweepMonotonicityReport


def _make_demo_result(
    full_drift: float,
    guarded_drift: float,
    quantized_layers: int = 8,
    total_layers: int = 10,
) -> DemoAuditResult:
    def _sweep(drift: float) -> SweepMonotonicityReport:
        return SweepMonotonicityReport(
            n_steps=4,
            violations=0,
            violation_rate=0.0,
            zero_step_plateaus=0,
            derivative_rel_mae=0.0,
            max_abs_drift=drift,
            mean_abs_drift=drift,
        )

    ranking = ranking_fidelity_audit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    factor = (
        float("inf")
        if guarded_drift == 0.0 and full_drift > 0.0
        else (1.0 if guarded_drift == 0.0 else full_drift / guarded_drift)
    )
    return DemoAuditResult(
        mode="dynamic",
        full_quant_sweep=_sweep(full_drift),
        guarded_sweep=_sweep(guarded_drift),
        full_quant_ranking=ranking,
        guarded_ranking=ranking,
        attribution=[
            LayerGroupAuditEntry(
                group="c_embedder",
                n_linear_layers=2,
                drift=full_drift,
                max_abs_drift=full_drift,
                rel_drift=0.0,
                layer_names=("c_embedder.0", "c_embedder.2"),
                mode="dynamic",
            )
        ],
        drift_reduction_factor=factor,
        total_linear_layers=total_layers,
        quantized_linear_layers=quantized_layers,
        fp32_linear_layers=total_layers - quantized_layers,
    )


def test_format_demo_report_compares_drift_direction_and_pluralizes_layers() -> None:
    reduced = format_demo_report(_make_demo_result(full_drift=0.10, guarded_drift=0.02))
    assert "kept 8/10 linear layers quantized and reduced mean abs drift by 5.00x." in reduced

    reduced_to_zero = format_demo_report(_make_demo_result(full_drift=0.10, guarded_drift=0.0))
    assert "reduced mean abs drift by infx." in reduced_to_zero

    unchanged = format_demo_report(
        _make_demo_result(full_drift=0.05, guarded_drift=0.05, quantized_layers=1)
    )
    assert "kept 1/10 linear layer quantized and left mean abs drift unchanged at 0.050000." in unchanged
    assert "reduced mean abs drift" not in unchanged

    both_zero = format_demo_report(_make_demo_result(full_drift=0.0, guarded_drift=0.0))
    assert "left mean abs drift unchanged at 0.000000." in both_zero
    assert "reduced mean abs drift" not in both_zero

    increased = format_demo_report(_make_demo_result(full_drift=0.02, guarded_drift=0.10))
    assert "increased mean abs drift by 5.00x (from 0.020000 to 0.100000)." in increased
    assert "reduced mean abs drift" not in increased

    increased_from_zero = format_demo_report(_make_demo_result(full_drift=0.0, guarded_drift=0.05))
    assert "increased mean abs drift from 0.000000 to 0.050000." in increased_from_zero
    assert "reduced mean abs drift" not in increased_from_zero
