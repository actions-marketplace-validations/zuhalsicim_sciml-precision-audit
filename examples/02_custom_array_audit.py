# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib array and JSON gate audit without importing PyTorch."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sciml_precision_audit import (
    GateThresholds,
    audit_json_file,
    evaluate_gate,
    ranking_fidelity_audit,
    sweep_monotonicity_audit,
)


def main() -> None:
    mach_grid = [0.68, 0.71, 0.74, 0.77, 0.80]
    cd_fp32 = [0.0118, 0.0142, 0.0195, 0.0294, 0.0460]
    cd_quant_guarded = [0.0119, 0.0144, 0.0197, 0.0296, 0.0463]

    design_fp32 = [0.0131, 0.0154, 0.0178, 0.0212, 0.0265]
    design_quant_guarded = [0.0132, 0.0155, 0.0179, 0.0214, 0.0267]

    sweep_report = sweep_monotonicity_audit(mach_grid, cd_fp32, cd_quant_guarded, "increasing")
    rank_report = ranking_fidelity_audit(design_fp32, design_quant_guarded, lower_is_better=True)
    thresholds = GateThresholds(
        max_monotonicity_violations=0,
        max_plateaus=0,
        max_drift=0.002,
        min_kendall_tau=0.95,
        require_top1=True,
    )
    direct_gate = evaluate_gate(sweep_report, rank_report, thresholds=thresholds)
    assert direct_gate.passed is True

    payload = {
        "sweep": {"x": mach_grid, "fp32": cd_fp32, "quantized": cd_quant_guarded},
        "ranking": {"fp32": design_fp32, "quantized": design_quant_guarded},
    }
    with tempfile.TemporaryDirectory() as tmp:
        audit_path = Path(tmp) / "surrogate_audit.json"
        audit_path.write_text(json.dumps(payload), encoding="utf-8")
        file_gate = audit_json_file(audit_path, thresholds=thresholds)

    assert file_gate.passed is True
    print(file_gate.summary)


if __name__ == "__main__":
    main()
