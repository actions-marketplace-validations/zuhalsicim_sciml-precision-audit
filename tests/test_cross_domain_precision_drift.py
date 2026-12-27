# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for the cross-domain SciML & AI precision drift + OpenCL LBM benchmark."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

_MISSING = [pkg for pkg in ("numpy", "scipy") if importlib.util.find_spec(pkg) is None]
if not _MISSING:
    import cross_domain_precision_drift_bench as bench  # noqa: E402
else:
    bench = None  # type: ignore[assignment]


@unittest.skipIf(bool(_MISSING), f"Optional scientific deps not installed: {_MISSING}")
class TestCrossDomainPrecisionDrift(unittest.TestCase):
    def test_domain1_triclinic_pbc_precision_ordering(self) -> None:
        res = bench.run_domain1_triclinic_pbc(n_pairs=1024)
        p = res["precisions"]
        self.assertEqual(p["fp64"]["neighbor_list_flips"], 0)
        self.assertEqual(p["fp64"]["wrong_periodic_image_count"], 0)
        self.assertTrue(p["fp16"]["neighbor_list_flips"] > 0 or p["fp16"]["wrong_periodic_image_count"] > 0)
        self.assertGreater(p["bf16"]["neighbor_list_flips"], 0)

    def test_domain2_lbm_conserves_mass(self) -> None:
        res = bench.run_domain2_d2q9_lbm(nx=64, ny=64, steps=20)
        self.assertLess(res["fp64"]["relative_mass_drift"], 1e-12)
        self.assertLess(res["fp32"]["relative_mass_drift"], 1e-5)
        self.assertGreater(res["fp64"]["mlups"], 0.0)
        self.assertGreater(res["fp32"]["mlups"], 0.0)

    def test_domain3_quantum_and_llr_underflow(self) -> None:
        res = bench.run_domain3_quantum_and_llr(n_qubits=8, depth=16)
        sv = res["statevector_precisions"]
        self.assertLess(sv["fp64"]["state_infidelity"], 1e-12)
        self.assertGreater(sv["bf16"]["state_infidelity"], sv["fp32"]["state_infidelity"])

        llr = res["syndrome_llr_audit"]
        self.assertIsNone(llr["fp64"]["first_underflow_to_inf_p"])
        self.assertIsNotNone(llr["fp16"]["first_underflow_to_inf_p"])

    def test_domain4_layernorm_kendall_tau_collapse_under_low_mse(self) -> None:
        res = bench.run_domain4_layernorm_lse_ranking(batch=64, dim=1024, top_k=16)
        p = res["precisions"]
        self.assertGreater(p["fp64"]["top16_mean_kendall_tau"], 0.999)
        self.assertLess(p["bf16"]["layernorm_mse"], 1e-2)
        self.assertLess(p["bf16"]["top16_mean_kendall_tau"], p["fp32"]["top16_mean_kendall_tau"])
        self.assertEqual(p["fp16"]["naive_lse_overflow_rate"], 1.0)

    def test_markdown_renderer_smoke(self) -> None:
        report = bench.run_all(lbm_nx=64, lbm_ny=64, lbm_steps=10)
        md = bench.render_markdown(report)
        self.assertIn("Triclinic Crystal PBC", md)
        self.assertIn("D2Q9 Lattice Boltzmann Method", md)
        self.assertIn("Quantum 12-Qubit Statevector", md)
        self.assertIn("Kendall-tau Collapse", md)


if __name__ == "__main__":
    unittest.main()
