# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for pure-stdlib JSON gate evaluation and GitHub output serialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sciml_precision_audit import (
    GateAuditResult,
    GateThresholds,
    audit_json_file,
    evaluate_gate,
)
from sciml_precision_audit.cli import main


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_audit_json_single_section_and_non_finite_derivative(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sweep_only = _write_json(
        tmp_path / "sweep_only.json",
        {
            "sweep": {
                "x": [0.0, 1.0, 2.0],
                "fp32": [5.0, 5.0, 5.0],
                "quantized": [5.0, 4.0, 3.0],
                "expected_direction": "decreasing",
            }
        },
    )
    rc = main(["--audit-json", str(sweep_only), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["sweep"]["derivative_rel_mae"] == "inf"
    assert payload["ranking"] is None

    result = audit_json_file(sweep_only)
    assert isinstance(result, GateAuditResult)
    assert result.github_outputs()["kendall_tau"] == ""
    assert result.github_outputs()["top1_preserved"] == ""

    ranking_only = _write_json(
        tmp_path / "ranking_only.json",
        {
            "ranking": {
                "fp32": [1.0, 2.0, 3.0],
                "quantized": [1.1, 2.2, 3.3],
                "lower_is_better": False,
            }
        },
    )
    rank_result = audit_json_file(ranking_only, thresholds=GateThresholds(min_kendall_tau=0.95))
    assert rank_result.passed is True
    assert rank_result.github_outputs()["monotonicity_violations"] == ""
    assert rank_result.github_outputs()["plateau_count"] == ""

    with pytest.raises(ValueError, match="At least one of sweep or ranking"):
        evaluate_gate(None, None)
