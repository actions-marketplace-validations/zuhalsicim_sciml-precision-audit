# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for the sciml-audit CLI, GitHub Action artifacts, and torch-free execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import sciml_precision_audit
from sciml_precision_audit import cli as cli_mod
from sciml_precision_audit.cli import build_parser, main


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_demo_in_process_and_subprocess(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--demo"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "c_embedder" in captured.out
    assert "Zero-step plateaus" in captured.out
    assert "reduced mean abs drift by" in captured.out

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "sciml_precision_audit.cli", "--demo"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Layer-Group Quantization Attribution" in proc.stdout
    assert "Selective fp32 Guard" in proc.stdout


def test_cli_preset_argument_parsing() -> None:
    parser = build_parser()
    default_args = parser.parse_args([])
    assert default_args.preset is None
    assert default_args.demo is False
    assert default_args.mode == "dynamic"
    assert default_args.device == "cpu"

    preset_args = parser.parse_args(["--preset", "esm2-8m", "--mode", "weight_only", "--device", "cpu"])
    assert preset_args.preset == "esm2-8m"
    assert preset_args.mode == "weight_only"
    assert preset_args.device == "cpu"

    with pytest.raises(SystemExit):
        parser.parse_args(["--preset", "unknown-model"])


def test_audit_json_passing_json_github_output_and_step_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _write_json(
        tmp_path / "pass.json",
        {
            "sweep": {
                "x": [0.68, 0.72, 0.76, 0.80],
                "fp32": [0.012, 0.018, 0.031, 0.054],
                "quantized": [0.0125, 0.0185, 0.0315, 0.0545],
            },
            "ranking": {
                "fp32": [0.10, 0.20, 0.30, 0.40],
                "quantized": [0.11, 0.21, 0.31, 0.41],
            },
        },
    )
    gh_out = tmp_path / "github_output.txt"
    gh_summary = tmp_path / "github_summary.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_summary))

    rc = main(
        [
            "--audit-json",
            str(fixture),
            "--max-drift",
            "0.01",
            "--json",
            "--github-output",
            "--github-step-summary",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    parsed = json.loads(captured.out)
    assert parsed["status"] == "pass"
    assert parsed["passed"] is True
    assert parsed["failures"] == []
    assert parsed["sweep"]["violations"] == 0
    assert parsed["sweep"]["zero_step_plateaus"] == 0
    assert parsed["ranking"]["kendall_tau_b"] == pytest.approx(1.0)
    assert parsed["ranking"]["top1_preserved"] is True

    outputs = dict(
        line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["status"] == "pass"
    assert outputs["passed"] == "true"
    assert outputs["monotonicity_violations"] == "0"
    assert outputs["plateau_count"] == "0"
    assert outputs["kendall_tau"] == "1.000000"
    assert outputs["top1_preserved"] == "true"
    assert outputs["summary"].startswith("PASS:")

    summary_md = gh_summary.read_text(encoding="utf-8")
    assert "## SciML Precision Audit Gate: PASS" in summary_md
    assert "| Sweep | Monotonicity violations | `0` |" in summary_md
    assert "| Ranking | Kendall tau-b | `1.0000` |" in summary_md


def test_audit_json_threshold_failures_warn_only_and_explicit_github_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _write_json(
        tmp_path / "fail.json",
        {
            "sweep": {
                "x": [0.0, 1.0, 2.0, 3.0, 4.0],
                "fp32": [1.0, 2.0, 3.0, 4.0, 5.0],
                "quantized": [1.0, 2.0, 2.0, 1.5, 5.0],
            },
            "ranking": {
                "fp32": [0.10, 0.20, 0.30, 0.40],
                "quantized": [0.25, 0.12, 0.45, 0.35],
            },
        },
    )

    rc_fail = main(["--audit-json", str(fixture), "--max-drift", "0.5"])
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert "sciml-precision-audit gate: FAIL" in out_fail
    assert "monotonicity violations 1 > max 0" in out_fail
    assert "zero-step plateaus 1 > max 0" in out_fail
    assert "max abs drift 2.5 > max 0.5" in out_fail
    assert "top-1 design not preserved" in out_fail

    out_file = tmp_path / "out.txt"
    sum_file = tmp_path / "sum.md"
    rc_warn = main(
        [
            "--audit-json",
            str(fixture),
            "--warn-only",
            "--github-output",
            str(out_file),
            "--github-step-summary",
            str(sum_file),
        ]
    )
    capsys.readouterr()
    assert rc_warn == 0
    outputs = dict(
        line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["status"] == "fail"
    assert outputs["passed"] == "false"
    assert outputs["monotonicity_violations"] == "1"
    assert outputs["plateau_count"] == "1"
    assert outputs["top1_preserved"] == "false"
    assert "## SciML Precision Audit Gate: FAIL" in sum_file.read_text(encoding="utf-8")

    rc_relaxed = main(
        [
            "--audit-json",
            str(fixture),
            "--max-monotonicity-violations",
            "1",
            "--max-plateaus",
            "1",
            "--max-drift",
            "3.0",
            "--min-kendall-tau",
            "0.2",
            "--no-require-top1",
        ]
    )
    capsys.readouterr()
    assert rc_relaxed == 0


def test_audit_json_invalid_inputs_and_thresholds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")

    bad_cases = [
        tmp_path / "does_not_exist.json",
        malformed,
        _write_json(tmp_path / "root_list.json", [1, 2, 3]),
        _write_json(tmp_path / "empty_obj.json", {}),
        _write_json(tmp_path / "bad_sweep_type.json", {"sweep": [1, 2]}),
        _write_json(tmp_path / "missing_x.json", {"sweep": {"fp32": [1, 2], "quantized": [1, 2]}}),
        _write_json(
            tmp_path / "mismatched.json",
            {"sweep": {"x": [0, 1], "fp32": [1, 2, 3], "quantized": [1, 2]}},
        ),
        _write_json(
            tmp_path / "bool_in_array.json",
            {"ranking": {"fp32": [True, 2.0], "quantized": [1.0, 2.0]}},
        ),
        _write_json(
            tmp_path / "bad_ranking_flag.json",
            {"ranking": {"fp32": [1.0, 2.0], "quantized": [1.0, 2.0], "lower_is_better": "yes"}},
        ),
    ]

    for bad_path in bad_cases:
        rc = main(["--audit-json", str(bad_path)])
        err = capsys.readouterr().err
        assert rc == 1
        assert "Error:" in err

    valid_path = _write_json(
        tmp_path / "valid.json",
        {"ranking": {"fp32": [1.0, 2.0], "quantized": [1.0, 2.0]}},
    )
    for bad_flags in (
        ["--max-monotonicity-violations", "-1"],
        ["--max-plateaus", "-1"],
        ["--max-drift", "-0.1"],
        ["--min-kendall-tau", "1.5"],
    ):
        rc = main(["--audit-json", str(valid_path), *bad_flags])
        err = capsys.readouterr().err
        assert rc == 1
        assert "Error:" in err


def test_demo_backward_compat_and_fail_on_violation(capsys: pytest.CaptureFixture[str]) -> None:
    rc_default = main(["--demo", "--max-drift", "0.0"])
    capsys.readouterr()
    assert rc_default == 0

    rc_strict = main(["--demo", "--max-drift", "0.0", "--fail-on-violation", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_strict == 1
    assert payload["passed"] is False
    assert payload["top_culprit"] == "c_embedder"


def test_lazy_torch_import_and_cli_without_torch(tmp_path: Path) -> None:
    fixture = _write_json(
        tmp_path / "no_torch.json",
        {
            "sweep": {
                "x": [0.0, 1.0, 2.0],
                "fp32": [1.0, 2.0, 3.0],
                "quantized": [1.01, 2.01, 3.01],
            },
            "ranking": {
                "fp32": [0.1, 0.2, 0.3],
                "quantized": [0.11, 0.21, 0.31],
            },
        },
    )
    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = (
        "import sys\n"
        "class BlockTorch:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('No module named torch (blocked in test)')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockTorch())\n"
        "import sciml_precision_audit as spa\n"
        "from sciml_precision_audit import cli\n"
        "assert 'torch' not in sys.modules\n"
        f"rc = cli.main(['--audit-json', {str(fixture)!r}, '--json'])\n"
        "assert rc == 0\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'QuantizedLinear' in dir(spa)\n"
        "assert 'run_demo' in dir(cli)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"status": "pass"' in proc.stdout

    with pytest.raises(AttributeError):
        getattr(sciml_precision_audit, "not_a_real_export")
    with pytest.raises(AttributeError):
        getattr(cli_mod, "not_a_real_export")
