"""Tests for the cross-domain SciML & AI precision drift + OpenCL LBM benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import cross_domain_precision_drift_bench as bench  # noqa: E402


def test_domain1_triclinic_pbc_precision_ordering():
    res = bench.run_domain1_triclinic_pbc(n_pairs=1024)
    p = res["precisions"]
    assert p["fp64"]["neighbor_list_flips"] == 0
    assert p["fp64"]["wrong_periodic_image_count"] == 0
    assert p["fp16"]["neighbor_list_flips"] > 0 or p["fp16"]["wrong_periodic_image_count"] > 0
    assert p["bf16"]["neighbor_list_flips"] > 0


def test_domain2_lbm_conserves_mass():
    res = bench.run_domain2_d2q9_lbm(nx=64, ny=64, steps=20)
    assert res["fp64"]["relative_mass_drift"] < 1e-12
    assert res["fp32"]["relative_mass_drift"] < 1e-5
    assert res["fp64"]["mlups"] > 0.0
    assert res["fp32"]["mlups"] > 0.0


def test_domain3_quantum_and_llr_underflow():
    res = bench.run_domain3_quantum_and_llr(n_qubits=8, depth=16)
    sv = res["statevector_precisions"]
    assert sv["fp64"]["state_infidelity"] < 1e-12
    assert sv["bf16"]["state_infidelity"] > sv["fp32"]["state_infidelity"]

    llr = res["syndrome_llr_audit"]
    assert llr["fp64"]["first_underflow_to_inf_p"] is None
    assert llr["fp16"]["first_underflow_to_inf_p"] is not None


def test_domain4_layernorm_kendall_tau_collapse_under_low_mse():
    res = bench.run_domain4_layernorm_lse_ranking(batch=64, dim=1024, top_k=16)
    p = res["precisions"]
    assert p["fp64"]["top16_mean_kendall_tau"] > 0.999
    assert p["bf16"]["layernorm_mse"] < 1e-2
    assert p["bf16"]["top16_mean_kendall_tau"] < p["fp32"]["top16_mean_kendall_tau"]
    assert p["fp16"]["naive_lse_overflow_rate"] == 1.0


def test_markdown_renderer_smoke():
    report = bench.run_all(lbm_nx=64, lbm_ny=64, lbm_steps=10)
    md = bench.render_markdown(report)
    assert "Triclinic Crystal PBC" in md
    assert "D2Q9 Lattice Boltzmann Method" in md
    assert "Quantum 12-Qubit Statevector" in md
    assert "Kendall-tau Collapse" in md
