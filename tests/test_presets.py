# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for foundation-model presets, contact Top-L Jaccard, and report formatting."""

from __future__ import annotations

import sys

import pytest
import torch

from sciml_precision_audit import (
    Esm2PresetResult,
    Esm2RegimeMetrics,
    __version__,
    format_esm2_preset_report,
    ranking_fidelity_audit,
    run_esm2_8m_preset,
)
from sciml_precision_audit.cli import main
from sciml_precision_audit.presets import (
    ESM2_8M_MODEL_ID,
    ESM2_CANONICAL_PANEL,
    ESM2_FP32_GUARD_PREFIXES,
    compute_contact_top_l_jaccard,
)


def test_version_and_canonical_esm2_panel_integrity() -> None:
    assert __version__ == "0.2.2"
    assert len(ESM2_CANONICAL_PANEL) == 2
    assert len(ESM2_CANONICAL_PANEL[0].sequence) == 76
    assert len(ESM2_CANONICAL_PANEL[1].sequence) == 30
    total_mutations = sum(len(spec.mutations) for spec in ESM2_CANONICAL_PANEL)
    assert total_mutations == 8
    for spec in ESM2_CANONICAL_PANEL:
        for pos, wt_aa, mut_aa, _role in spec.mutations:
            assert 1 <= pos <= len(spec.sequence)
            assert spec.sequence[pos - 1] == wt_aa
            assert not (wt_aa == mut_aa)


def test_esm2_preset_missing_transformers_raises_clean_import_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(ImportError) as exc_info:
        run_esm2_8m_preset(device="cpu")
    assert 'pip install "sciml-precision-audit[hf]"' in str(exc_info.value)

    exit_code = main(["--preset", "esm2-8m"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert 'pip install "sciml-precision-audit[hf]"' in captured.err


def test_contact_top_l_jaccard_and_esm2_report_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator().manual_seed(0)
    ref_mat = torch.rand((60, 60), generator=gen)
    ref_mat = 0.5 * (ref_mat + ref_mat.T)
    same_mean, same_per = compute_contact_top_l_jaccard(
        {"Human_Ubiquitin": ref_mat},
        {"Human_Ubiquitin": ref_mat},
        min_sep=24,
    )
    assert same_mean == pytest.approx(1.0)
    assert same_per["Human_Ubiquitin"] == pytest.approx(1.0)

    inv_mean, _ = compute_contact_top_l_jaccard(
        {"Human_Ubiquitin": 1.0 - ref_mat},
        {"Human_Ubiquitin": ref_mat},
        min_sep=24,
    )
    assert inv_mean < 0.05

    perfect_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    drifted_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
    dummy = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=2,
        n_residues=106,
        n_mutations=8,
        elapsed_seconds=1.25,
        regimes=[
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("int8_dynamic", 39, 39, 14.4, 0.008, drifted_rank, 0.46, {"Human_Ubiquitin": 0.22}),
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.50, {"Human_Ubiquitin": 0.18}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.017, drifted_rank, 0.89, {"Human_Ubiquitin": 0.85}
            ),
        ],
    )
    report_text = format_esm2_preset_report(dummy)
    assert ESM2_8M_MODEL_ID in report_text
    assert "only contact_head" in report_text
    assert "selective_fp32_guard" in report_text
    assert "Contact head isolation:" in report_text
    assert "1/39 linear layer)" in report_text
    assert "drops from 1.0000 to 0.1800" in report_text
    assert "raises Ubiquitin long-range Top-L contact Jaccard from 0.2200 to 0.8500" in report_text
    assert "(2-protein mean: 0.4600 -> 0.8900)" in report_text
    assert f"Guard prefixes: {list(ESM2_FP32_GUARD_PREFIXES)!r}" in report_text
    assert f"keeping {list(ESM2_FP32_GUARD_PREFIXES)!r} in fp32" in report_text
    monkeypatch.setattr(
        "sciml_precision_audit.presets.ESM2_FP32_GUARD_PREFIXES",
        ("custom_head",),
    )
    patched = format_esm2_preset_report(dummy)
    assert "Guard prefixes: ['custom_head']" in patched
    assert "keeping ['custom_head'] in fp32" in patched
    assert "['lm_head', 'esm.contact_head']" not in patched


def test_format_esm2_preset_report_directions_regime_lookup_pluralization_and_n_proteins() -> None:
    perfect_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    drifted_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])

    reordered = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="weight_only",
        n_proteins=5,
        n_residues=300,
        n_mutations=20,
        elapsed_seconds=2.5,
        regimes=[
            Esm2RegimeMetrics("only contact_head", 2, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("selective_fp32_guard", 1, 39, 14.4, 0.01, drifted_rank, 0.40, {"Human_Ubiquitin": 0.30}),
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("int8_weight_only", 39, 39, 14.4, 0.008, drifted_rank, 0.65, {"Human_Ubiquitin": 0.60}),
        ],
    )
    report_reordered = format_esm2_preset_report(reordered)
    assert "(2/39 linear layers)" in report_reordered
    assert "Top-L contact Jaccard stays at 1.0000." in report_reordered
    assert "drops" not in report_reordered
    assert "keeps 1/39 linear layer quantized" in report_reordered
    assert "lowers Ubiquitin long-range Top-L contact Jaccard from 0.6000 to 0.3000" in report_reordered
    assert "raises" not in report_reordered
    assert "(5-protein mean: 0.6500 -> 0.4000)" in report_reordered

    rises_and_unchanged = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=1,
        n_residues=76,
        n_mutations=4,
        elapsed_seconds=0.8,
        regimes=[
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 0.80, {"Human_Ubiquitin": 0.80}),
            Esm2RegimeMetrics("int8_dynamic", 39, 39, 14.4, 0.01, drifted_rank, 0.50, {"Human_Ubiquitin": 0.50}),
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.90, {"Human_Ubiquitin": 0.90}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.01, drifted_rank, 0.50, {"Human_Ubiquitin": 0.50}
            ),
        ],
    )
    report_rises = format_esm2_preset_report(rises_and_unchanged)
    assert "(1/39 linear layer)" in report_rises
    assert "Top-L contact Jaccard rises from 0.8000 to 0.9000." in report_rises
    assert "leaves Ubiquitin long-range Top-L contact Jaccard unchanged at 0.5000" in report_rises
    assert "(1-protein mean: 0.5000 -> 0.5000)" in report_rises

    missing_baselines = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=3,
        n_residues=150,
        n_mutations=10,
        elapsed_seconds=1.0,
        regimes=[
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.50, {"Human_Ubiquitin": 0.42}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.01, drifted_rank, 0.80, {"Human_Ubiquitin": 0.75}
            ),
        ],
    )
    report_missing = format_esm2_preset_report(missing_baselines)
    assert "Top-L contact Jaccard is 0.4200." in report_missing
    assert "drops" not in report_missing
    assert "Selective fp32 guard:" not in report_missing
