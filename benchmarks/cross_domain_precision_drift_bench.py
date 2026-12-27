# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Cross-domain SciML & AI precision drift + real AMD Radeon RX 6950 XT OpenCL benchmark.

Measures numerical drift across FP64, FP32, TF32, BF16, and FP16 in four
production scientific/AI domains:
  1. Triclinic crystal periodic boundary cell-shift & neighbor-list flips
  2. D2Q9 Lattice Boltzmann Method (LBM) conservation & OpenCL GPU MLUPS
  3. Quantum 12-qubit statevector fidelity drift & surface-code LLR underflow
  4. LayerNorm + Log-Sum-Exp Top-16 Kendall-tau ranking collapse under low MSE
"""

from __future__ import annotations

import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau


def quantize_tf32(arr: np.ndarray) -> np.ndarray:
    """Round float64 array to IEEE TF32 (1 sign, 8 exp, 10 mantissa bits) via RNE."""
    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32).copy()
    # Keep NaN/Inf untouched; round mantissa bits [12:0] using round-to-nearest-even.
    is_finite = (bits & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(13)) & np.uint32(1)
    rounding_bias = np.uint32(0x00000FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFFE000)
    bits = np.where(is_finite, rounded, bits)
    return bits.view(np.float32).astype(np.float64)


def quantize_bf16(arr: np.ndarray) -> np.ndarray:
    """Round float64 array to IEEE BF16 (1 sign, 8 exp, 7 mantissa bits) via RNE."""
    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32).copy()
    is_finite = (bits & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x00007FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    bits = np.where(is_finite, rounded, bits)
    return bits.view(np.float32).astype(np.float64)


def quantize(arr: np.ndarray, precision: str) -> np.ndarray:
    if precision == "fp64":
        return np.asarray(arr, dtype=np.float64)
    if precision == "fp32":
        return np.asarray(arr, dtype=np.float32).astype(np.float64)
    if precision == "tf32":
        return quantize_tf32(arr)
    if precision == "bf16":
        return quantize_bf16(arr)
    if precision == "fp16":
        return np.asarray(arr, dtype=np.float16).astype(np.float64)
    raise ValueError(f"Unknown precision: {precision}")


def _triclinic_cell_matrix(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    alpha, beta, gamma = np.deg2rad([alpha_deg, beta_deg, gamma_deg])
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sg = math.sin(gamma)
    ax, ay, az = a, 0.0, 0.0
    bx, by, bz = b * cg, b * sg, 0.0
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(1e-12, c * c - cx * cx - cy * cy))
    return np.array([[ax, bx, cx], [ay, by, cy], [az, bz, cz]], dtype=np.float64)


def run_domain1_triclinic_pbc(n_pairs: int = 4096) -> dict[str, Any]:
    """Domain 1: Triclinic periodic boundary minimum-image distance & neighbor-list flip audit."""
    rng = np.random.default_rng(202601)
    cell = _triclinic_cell_matrix(11.4, 12.1, 13.7, 68.0, 74.0, 62.0)
    inv_cell = np.linalg.inv(cell)

    # Atomic coordinates spanning large unwrapped MD trajectories (250-500 unit cells away)
    # where boundary wrap sensitivity magnifies mantissa truncation errors.
    base_frac = rng.uniform(-0.5, 0.5, size=(n_pairs, 3))
    image_shifts = rng.integers(-400, 400, size=(n_pairs, 3)).astype(np.float64)
    dr_cart_true = ((base_frac + image_shifts) @ cell.T).astype(np.float64)

    def _mic_vectors(dr: np.ndarray, h: np.ndarray, h_inv: np.ndarray, prec: str) -> tuple[np.ndarray, np.ndarray]:
        dr_q = quantize(dr, prec)
        h_q = quantize(h, prec)
        hinv_q = quantize(h_inv, prec)
        frac = quantize(dr_q @ hinv_q.T, prec)
        frac_wrapped = quantize(frac - np.round(frac), prec)
        mic = quantize(frac_wrapped @ h_q.T, prec)
        dist = np.linalg.norm(mic, axis=1)
        return mic, dist

    ref_mic, ref_dist = _mic_vectors(dr_cart_true, cell, inv_cell, "fp64")
    cutoff = 5.0
    ref_neighbors = ref_dist < cutoff

    results: dict[str, Any] = {}
    for prec in ["fp64", "fp32", "tf32", "bf16", "fp16"]:
        mic, dist = _mic_vectors(dr_cart_true, cell, inv_cell, prec)
        disp_err = np.linalg.norm(mic - ref_mic, axis=1)
        finite_mask = np.isfinite(dist) & np.isfinite(disp_err)
        neighbors = np.where(finite_mask, dist < cutoff, False)
        flips = int(np.sum(neighbors != ref_neighbors))
        # Catastrophic cell-wrap jumps (> 2.0 A error means wrong periodic image selected)
        wrong_image_count = int(np.sum((~finite_mask) | (disp_err > 2.0)))
        results[prec] = {
            "max_displacement_error_angstrom": float(np.max(disp_err[finite_mask])) if np.any(finite_mask) else None,
            "p99_displacement_error_angstrom": float(np.percentile(disp_err[finite_mask], 99))
            if np.any(finite_mask)
            else None,
            "neighbor_list_flips": flips,
            "neighbor_flip_rate": round(flips / n_pairs, 6),
            "wrong_periodic_image_count": wrong_image_count,
            "non_finite_count": int(np.sum(~finite_mask)),
        }

    return {
        "domain": "triclinic_crystal_pbc",
        "n_pairs": n_pairs,
        "cutoff_angstrom": cutoff,
        "cell_params": {"a": 11.4, "b": 12.1, "c": 13.7, "alpha": 68.0, "beta": 74.0, "gamma": 62.0},
        "precisions": results,
    }


_LBM_CL_SRC = r"""
#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#define ZERO 0.0
#define ONE 1.0
#define THREE 3.0
#define FOUR_FIVE 4.5
#define ONE_FIVE 1.5
#define W0 (4.0 / 9.0)
#define W1 (1.0 / 9.0)
#define W2 (1.0 / 36.0)
#else
typedef float real;
#define ZERO 0.0f
#define ONE 1.0f
#define THREE 3.0f
#define FOUR_FIVE 4.5f
#define ONE_FIVE 1.5f
#define W0 (4.0f / 9.0f)
#define W1 (1.0f / 9.0f)
#define W2 (1.0f / 36.0f)
#endif

__constant int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

__kernel void lbm_step(
    __global const real *f_in,
    __global real *f_out,
    const int nx,
    const int ny,
    const real omega
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= nx || y >= ny) return;

    int stride = nx * ny;
    int idx = y * nx + x;
    real f[9];
    real rho = ZERO;
    real ux = ZERO;
    real uy = ZERO;

    for (int q = 0; q < 9; ++q) {
        real fq = f_in[q * stride + idx];
        f[q] = fq;
        rho += fq;
        ux += fq * (real)CX[q];
        uy += fq * (real)CY[q];
    }
    real inv_rho = ONE / rho;
    ux *= inv_rho;
    uy *= inv_rho;
    real u2 = ux * ux + uy * uy;

    real w[9] = {W0, W1, W1, W1, W1, W2, W2, W2, W2};
    for (int q = 0; q < 9; ++q) {
        real cu = (real)CX[q] * ux + (real)CY[q] * uy;
        real feq = w[q] * rho * (ONE + THREE * cu + FOUR_FIVE * cu * cu - ONE_FIVE * u2);
        real fpost = f[q] + omega * (feq - f[q]);
        int xn = (x + CX[q] + nx) % nx;
        int yn = (y + CY[q] + ny) % ny;
        f_out[q * stride + yn * nx + xn] = fpost;
    }
}
"""


def _init_lbm_taylor_green(nx: int, ny: int) -> np.ndarray:
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.float64)
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.float64)
    w = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=np.float64)

    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    kx = 2.0 * math.pi / nx
    ky = 2.0 * math.pi / ny
    u0 = 0.04
    ux = -u0 * np.cos(kx * xx) * np.sin(ky * yy)
    uy = u0 * np.sin(kx * xx) * np.cos(ky * yy)
    rho = 1.0 - 0.75 * (u0**2) * (np.cos(2.0 * kx * xx) + np.cos(2.0 * ky * yy))
    u2 = ux * ux + uy * uy

    f = np.empty((9, ny, nx), dtype=np.float64)
    for q in range(9):
        cu = cx[q] * ux + cy[q] * uy
        f[q] = w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
    return f


def _lbm_cpu_fallback(f0: np.ndarray, steps: int, omega: float, dtype: Any) -> tuple[np.ndarray, float]:
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=dtype)
    f = f0.astype(dtype, copy=True)
    om = dtype(omega)
    t0 = time.perf_counter()
    for _ in range(steps):
        rho = np.sum(f, axis=0)
        ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
        uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
        u2 = ux * ux + uy * uy
        f_next = np.empty_like(f)
        for q in range(9):
            cu = dtype(cx[q]) * ux + dtype(cy[q]) * uy
            feq = w[q] * rho * (dtype(1.0) + dtype(3.0) * cu + dtype(4.5) * cu * cu - dtype(1.5) * u2)
            fpost = f[q] + om * (feq - f[q])
            f_next[q] = np.roll(np.roll(fpost, cx[q], axis=1), cy[q], axis=0)
        f = f_next
    elapsed = time.perf_counter() - t0
    return f.astype(np.float64), elapsed


def run_domain2_d2q9_lbm(nx: int = 512, ny: int = 512, steps: int = 200) -> dict[str, Any]:
    """Domain 2: D2Q9 LBM mass/momentum conservation & real Radeon RX 6950 XT OpenCL MLUPS."""
    omega = 1.65
    f0 = _init_lbm_taylor_green(nx, ny)
    initial_mass = float(np.sum(f0, dtype=np.float64))

    backend = "cpu_numpy"
    device_name = platform.processor() or "CPU"
    global_mem_gb = None

    cl_dev = None
    try:
        import pyopencl as cl  # type: ignore

        devs = []
        for p in cl.get_platforms():
            for d in p.get_devices():
                if d.type & cl.device_type.GPU:
                    devs.append((d.global_mem_size, d))
        if devs:
            devs.sort(key=lambda pair: pair[0], reverse=True)
            cl_dev = devs[0][1]
            device_name = cl_dev.name.strip()
            global_mem_gb = round(cl_dev.global_mem_size / 1e9, 2)
            backend = "pyopencl_gpu"
    except (ImportError, RuntimeError, OSError):
        cl_dev = None

    def _run_opencl(dtype: Any, use_fp64: bool) -> tuple[np.ndarray, float]:
        import pyopencl as cl  # type: ignore

        ctx = cl.Context([cl_dev])
        queue = cl.CommandQueue(ctx)
        opts = ["-DUSE_FP64"] if use_fp64 else []
        prg = cl.Program(ctx, _LBM_CL_SRC).build(options=opts)
        krn = prg.lbm_step

        host_in = np.ascontiguousarray(f0.astype(dtype))
        mf = cl.mem_flags
        buf_a = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=host_in)
        buf_b = cl.Buffer(ctx, mf.READ_WRITE, host_in.nbytes)

        gsize = (nx, ny)
        # Warmup 10 steps on fresh buffer, then reset and time exact `steps`
        krn(queue, gsize, None, buf_a, buf_b, np.int32(nx), np.int32(ny), dtype(omega))
        queue.finish()
        cl.enqueue_copy(queue, buf_a, host_in)
        queue.finish()

        t0 = time.perf_counter()
        src, dst = buf_a, buf_b
        for _ in range(steps):
            krn(queue, gsize, None, src, dst, np.int32(nx), np.int32(ny), dtype(omega))
            src, dst = dst, src
        queue.finish()
        elapsed = time.perf_counter() - t0

        out = np.empty_like(host_in)
        cl.enqueue_copy(queue, out, src)
        queue.finish()
        return out.astype(np.float64), elapsed

    if cl_dev is not None:
        f64, dt64 = _run_opencl(np.float64, True)
        f32, dt32 = _run_opencl(np.float32, False)
    else:
        # Keep fallback fast if OpenCL GPU is absent (e.g., headless CI runner)
        fallback_steps = min(steps, 40)
        steps = fallback_steps
        f64, dt64 = _lbm_cpu_fallback(f0, steps, omega, np.float64)
        f32, dt32 = _lbm_cpu_fallback(f0, steps, omega, np.float32)

    def _macro(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho = np.sum(f, axis=0)
        ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
        uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
        return rho, ux, uy

    rho64, ux64, uy64 = _macro(f64)
    rho32, ux32, uy32 = _macro(f32)
    mlups64 = (nx * ny * steps) / (dt64 * 1e6)
    mlups32 = (nx * ny * steps) / (dt32 * 1e6)

    return {
        "domain": "d2q9_lbm_cfd",
        "backend": backend,
        "device": device_name,
        "device_global_mem_gb": global_mem_gb,
        "grid": [nx, ny],
        "steps": steps,
        "omega": omega,
        "fp64": {
            "elapsed_sec": round(dt64, 4),
            "mlups": round(mlups64, 2),
            "relative_mass_drift": float(abs(np.sum(f64) - initial_mass) / initial_mass),
            "net_momentum_x_abs": float(abs(np.sum(rho64 * ux64))),
        },
        "fp32": {
            "elapsed_sec": round(dt32, 4),
            "mlups": round(mlups32, 2),
            "speedup_vs_fp64": round(mlups32 / mlups64, 2),
            "relative_mass_drift": float(abs(np.sum(f32) - initial_mass) / initial_mass),
            "net_momentum_x_abs": float(abs(np.sum(rho32 * ux32))),
            "max_velocity_l_inf_error_vs_fp64": float(max(np.max(np.abs(ux32 - ux64)), np.max(np.abs(uy32 - uy64)))),
            "max_density_error_vs_fp64": float(np.max(np.abs(rho32 - rho64))),
        },
    }


def _apply_1q_gate(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int, prec: str) -> np.ndarray:
    shape = (2,) * n_qubits
    psi = state.reshape(shape)
    psi = np.moveaxis(psi, qubit, 0)
    flat = psi.reshape(2, -1)
    # Apply complex matmul with explicit real/imag quantization per step
    gr, gi = quantize(gate.real, prec), quantize(gate.imag, prec)
    fr, fi = quantize(flat.real, prec), quantize(flat.imag, prec)
    out_r = quantize(gr @ fr - gi @ fi, prec)
    out_i = quantize(gr @ fi + gi @ fr, prec)
    out = (out_r + 1j * out_i).reshape(psi.shape)
    return np.moveaxis(out, 0, qubit).reshape(-1)


def _apply_cz(state: np.ndarray, q0: int, q1: int, n_qubits: int) -> np.ndarray:
    idx = np.arange(1 << n_qubits)
    mask = ((idx >> (n_qubits - 1 - q0)) & 1) & ((idx >> (n_qubits - 1 - q1)) & 1)
    out = state.copy()
    out[mask == 1] *= -1.0
    return out


def run_domain3_quantum_and_llr(n_qubits: int = 12, depth: int = 48) -> dict[str, Any]:
    """Domain 3: 12-qubit statevector fidelity drift & surface-code syndrome LLR underflow."""
    rng = np.random.default_rng(202603)
    angles_y = rng.uniform(-math.pi, math.pi, size=(depth, n_qubits))
    angles_z = rng.uniform(-math.pi, math.pi, size=(depth, n_qubits))

    def _simulate(prec: str) -> np.ndarray:
        psi = np.zeros(1 << n_qubits, dtype=np.complex128)
        psi[0] = 1.0 + 0.0j
        for d in range(depth):
            for q in range(n_qubits):
                th = float(angles_y[d, q])
                ph = float(angles_z[d, q])
                c, s = math.cos(th / 2.0), math.sin(th / 2.0)
                ry = np.array([[c, -s], [s, c]], dtype=np.complex128)
                rz = np.array(
                    [
                        [math.cos(-ph / 2.0) + 1j * math.sin(-ph / 2.0), 0.0],
                        [0.0, math.cos(ph / 2.0) + 1j * math.sin(ph / 2.0)],
                    ],
                    dtype=np.complex128,
                )
                psi = _apply_1q_gate(psi, rz @ ry, q, n_qubits, prec)
            offset = d % 2
            for q in range(offset, n_qubits - 1, 2):
                psi = _apply_cz(psi, q, q + 1, n_qubits)
        return psi

    ref_psi = _simulate("fp64")
    idx = np.arange(1 << n_qubits)
    z0 = np.where((idx >> (n_qubits - 1)) & 1, -1.0, 1.0)
    z1 = np.where((idx >> (n_qubits - 2)) & 1, -1.0, 1.0)
    zz_diag = z0 * z1
    ref_zz = float(np.real(np.sum(np.abs(ref_psi) ** 2 * zz_diag)))

    sv_results: dict[str, Any] = {}
    for prec in ["fp64", "fp32", "tf32", "bf16"]:
        psi = _simulate(prec)
        norm_sq = float(np.sum(np.abs(psi) ** 2))
        overlap = abs(complex(np.vdot(ref_psi, psi))) / math.sqrt(max(norm_sq, 1e-30))
        infidelity = max(0.0, 1.0 - overlap * overlap)
        zz_val = float(np.real(np.sum(np.abs(psi) ** 2 * zz_diag))) / max(norm_sq, 1e-30)
        sv_results[prec] = {
            "norm_sq_drift": float(abs(1.0 - norm_sq)),
            "state_infidelity": float(infidelity),
            "zz_observable_error": float(abs(zz_val - ref_zz)),
        }

    # Part B: Surface-code MWPM edge weight LLR = log((1 - p) / p) across error rates
    p_rates = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    llr_audit: dict[str, Any] = {}
    for prec in ["fp64", "fp32", "tf32", "bf16", "fp16"]:
        rows = []
        first_inf_p = None
        max_rel_err = 0.0
        for p in p_rates:
            ref_llr = math.log((1.0 - p) / p)
            pq = float(quantize(np.array([p]), prec)[0])
            one_minus_pq = float(quantize(np.array([1.0 - pq]), prec)[0])
            if pq <= 0.0 or one_minus_pq <= 0.0:
                val_str: float | str = "Inf/Underflow"
                rel_err: float | None = None
                if first_inf_p is None:
                    first_inf_p = p
            else:
                val = math.log(one_minus_pq / pq)
                val_str = round(val, 6)
                rel_err = abs(val - ref_llr) / ref_llr
                max_rel_err = max(max_rel_err, rel_err)
            rows.append({"p": p, "llr": val_str, "rel_error": None if rel_err is None else round(rel_err, 6)})
        llr_audit[prec] = {
            "first_underflow_to_inf_p": first_inf_p,
            "max_finite_rel_error": round(max_rel_err, 6),
            "samples": rows,
        }

    return {
        "domain": "quantum_statevector_and_qec_llr",
        "n_qubits": n_qubits,
        "circuit_depth": depth,
        "statevector_precisions": sv_results,
        "syndrome_llr_audit": llr_audit,
    }


def run_domain4_layernorm_lse_ranking(batch: int = 256, dim: int = 4096, top_k: int = 16) -> dict[str, Any]:
    """Domain 4: LayerNorm + Log-Sum-Exp Top-16 Kendall-tau collapse despite low MSE."""
    rng = np.random.default_rng(202604)
    # Realistic transformer logits with tight top-k spacing + outlier channels
    logits = rng.normal(loc=0.0, scale=1.0, size=(batch, dim)).astype(np.float64)
    # Inject closely spaced top-24 candidates (typical in retrieval/reranking/LLM heads)
    top_cand_base = 11.5 + np.linspace(0.0, 0.08, 24)
    for i in range(batch):
        perm = rng.permutation(24)
        logits[i, :24] = top_cand_base[perm]
    # Inject heavy outlier channel (common in quantized LLM activations)
    logits[:, -1] = 28.0

    def _layernorm(x: np.ndarray, prec: str) -> np.ndarray:
        xq = quantize(x, prec)
        mean = quantize(np.mean(xq, axis=-1, keepdims=True), prec)
        diff = quantize(xq - mean, prec)
        var = quantize(np.mean(quantize(diff * diff, prec), axis=-1, keepdims=True), prec)
        inv_std = quantize(1.0 / np.sqrt(var + 1e-5), prec)
        return quantize(diff * inv_std, prec)

    def _naive_lse_overflow_rate(x: np.ndarray, prec: str) -> float:
        xq = quantize(x, prec)
        with np.errstate(over="ignore", invalid="ignore"):
            if prec == "fp16":
                ex = np.exp(xq.astype(np.float16))
                lse = np.log(np.sum(ex, axis=-1))
            else:
                ex = quantize(np.exp(xq), prec)
                lse = quantize(np.log(np.sum(ex, axis=-1)), prec)
        return float(np.mean(~np.isfinite(lse)))

    ref_ln = _layernorm(logits, "fp64")
    ref_topk_idx = np.argsort(-ref_ln, axis=-1)[:, :top_k]

    prec_results: dict[str, Any] = {}
    for prec in ["fp64", "fp32", "tf32", "bf16", "fp16"]:
        ln = _layernorm(logits, prec)
        mse = float(np.mean((ln - ref_ln) ** 2))
        max_abs = float(np.max(np.abs(ln - ref_ln)))

        cand_topk_idx = np.argsort(-ln, axis=-1)[:, :top_k]
        recalls = []
        taus = []
        exact_top1_matches = 0
        for b in range(batch):
            ref_set = set(ref_topk_idx[b].tolist())
            cand_set = set(cand_topk_idx[b].tolist())
            recalls.append(len(ref_set & cand_set) / top_k)
            if int(ref_topk_idx[b, 0]) == int(cand_topk_idx[b, 0]):
                exact_top1_matches += 1
            # Rank correlation of candidate scores on the true top-16 items
            ref_scores = ref_ln[b, ref_topk_idx[b]]
            cand_scores = ln[b, ref_topk_idx[b]]
            tau_val = kendalltau(ref_scores, cand_scores).statistic
            taus.append(0.0 if (tau_val is None or math.isnan(tau_val)) else float(tau_val))

        prec_results[prec] = {
            "layernorm_mse": float(mse),
            "layernorm_max_abs_err": float(max_abs),
            "top1_exact_match_rate": round(exact_top1_matches / batch, 4),
            "top16_set_recall": round(float(np.mean(recalls)), 4),
            "top16_mean_kendall_tau": round(float(np.mean(taus)), 4),
            "top16_p05_kendall_tau": round(float(np.percentile(taus, 5)), 4),
            "naive_lse_overflow_rate": round(_naive_lse_overflow_rate(logits, prec), 4),
        }

    return {
        "domain": "layernorm_lse_topk_ranking",
        "batch": batch,
        "dim": dim,
        "top_k": top_k,
        "precisions": prec_results,
    }


def run_all(lbm_nx: int = 512, lbm_ny: int = 512, lbm_steps: int = 200) -> dict[str, Any]:
    return {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "domain1_triclinic_pbc": run_domain1_triclinic_pbc(),
        "domain2_d2q9_lbm": run_domain2_d2q9_lbm(nx=lbm_nx, ny=lbm_ny, steps=lbm_steps),
        "domain3_quantum_and_llr": run_domain3_quantum_and_llr(),
        "domain4_layernorm_lse_ranking": run_domain4_layernorm_lse_ranking(),
    }


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    d1 = report["domain1_triclinic_pbc"]
    d2 = report["domain2_d2q9_lbm"]
    d3 = report["domain3_quantum_and_llr"]
    d4 = report["domain4_layernorm_lse_ranking"]

    lines = [
        "# Cross-Domain SciML & AI Precision Drift Benchmark (AMD Radeon RX 6950 XT + CPU)",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Platform:** `{meta['platform']}` (`Python {meta['python']}`, `NumPy {meta['numpy']}`)",
        (
            f"- **GPU Accelerator (Domain 2 LBM):** `{d2['device']}` "
            f"(`{d2['backend']}`, `{d2['device_global_mem_gb']} GB` VRAM)"
        ),
        "",
        "## 1. Triclinic Crystal PBC Cell-Shift & Neighbor-List Flip Audit",
        "",
        (
            "| Precision | Max Disp Error (Å) | p99 Disp Error (Å) "
            "| Neighbor Flips (`< 5.0 Å`) | Wrong Periodic Image | Non-Finite |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p, row in d1["precisions"].items():
        mx = (
            f"{row['max_displacement_error_angstrom']:.3e}"
            if row["max_displacement_error_angstrom"] is not None
            else "NaN"
        )
        p99 = (
            f"{row['p99_displacement_error_angstrom']:.3e}"
            if row["p99_displacement_error_angstrom"] is not None
            else "NaN"
        )
        lines.append(
            f"| `{p}` | `{mx}` | `{p99}` | `{row['neighbor_list_flips']}` "
            f"(`{row['neighbor_flip_rate'] * 100:.2f}%`) "
            f"| `{row['wrong_periodic_image_count']}` | `{row['non_finite_count']}` |"
        )

    lines += [
        "",
        "## 2. D2Q9 Lattice Boltzmann Method (LBM) Conservation & GPU MLUPS",
        "",
        f"- **Grid:** `{d2['grid'][0]} x {d2['grid'][1]}` (`{d2['steps']}` steps, `omega={d2['omega']}`)",
        "",
        (
            "| Precision | Elapsed (s) | Throughput (MLUPS) | Speedup vs FP64 "
            "| Relative Mass Drift | Max Velocity L-inf Error |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `fp64` | `{d2['fp64']['elapsed_sec']:.4f}` | `{d2['fp64']['mlups']:.2f}` "
            f"| `1.00x` | `{d2['fp64']['relative_mass_drift']:.3e}` | `0.000e+00` |"
        ),
        (
            f"| `fp32` | `{d2['fp32']['elapsed_sec']:.4f}` | `{d2['fp32']['mlups']:.2f}` "
            f"| `{d2['fp32']['speedup_vs_fp64']:.2f}x` | `{d2['fp32']['relative_mass_drift']:.3e}` "
            f"| `{d2['fp32']['max_velocity_l_inf_error_vs_fp64']:.3e}` |"
        ),
        "",
        "## 3. Quantum 12-Qubit Statevector Fidelity & Surface-Code Syndrome LLR Audit",
        "",
        (
            f"Circuit: `{d3['n_qubits']}` qubits, depth `{d3['circuit_depth']}` "
            "parameterized RY/RZ + alternating CZ layers."
        ),
        "",
        (
            "| Precision | Norm-Squared Drift | State Infidelity | `<Z0 Z1>` Abs Error "
            "| First LLR Underflow `p` | Max Finite LLR Rel Error |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in ["fp64", "fp32", "tf32", "bf16", "fp16"]:
        sv = d3["statevector_precisions"].get(p)
        llr = d3["syndrome_llr_audit"][p]
        nd = f"{sv['norm_sq_drift']:.3e}" if sv else "N/A"
        infid = f"{sv['state_infidelity']:.3e}" if sv else "N/A"
        zz = f"{sv['zz_observable_error']:.3e}" if sv else "N/A"
        lines.append(
            f"| `{p}` | `{nd}` | `{infid}` | `{zz}` "
            f"| `{llr['first_underflow_to_inf_p']}` | `{llr['max_finite_rel_error']:.6f}` |"
        )

    lines += [
        "",
        "## 4. LayerNorm & Rolling Log-Sum-Exp Top-16 Kendall-tau Collapse Under Low MSE",
        "",
        (
            f"Workload: `batch={d4['batch']}`, `dim={d4['dim']}`, `top_k={d4['top_k']}` "
            "with tight candidate spacing + outlier channel."
        ),
        "",
        (
            "| Precision | LayerNorm MSE | Max Abs Err | Top-1 Exact "
            "| Top-16 Set Recall | Mean Kendall-tau | Naive LSE Overflow Rate |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p, row in d4["precisions"].items():
        lines.append(
            f"| `{p}` | `{row['layernorm_mse']:.3e}` | `{row['layernorm_max_abs_err']:.3e}` "
            f"| `{row['top1_exact_match_rate']:.4f}` | `{row['top16_set_recall']:.4f}` "
            f"| `{row['top16_mean_kendall_tau']:.4f}` | `{row['naive_lse_overflow_rate']:.4f}` |"
        )

    lines += [
        "",
        "## Reproducing",
        "```bash",
        "python benchmarks/cross_domain_precision_drift_bench.py",
        "pytest tests/test_cross_domain_precision_drift.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_json = root / "benchmarks" / "results" / "cross_domain_precision_drift.json"
    out_md = root / "docs" / "CROSS_DOMAIN_PRECISION_BENCHMARK.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    report = run_all()
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print("Domain 2 LBM:", json.dumps(report["domain2_d2q9_lbm"]))
    print("Domain 4 Ranking:", json.dumps(report["domain4_layernorm_lse_ranking"]["precisions"]))


if __name__ == "__main__":
    main()
