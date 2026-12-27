# Cross-Domain SciML & AI Precision Drift Benchmark (AMD Radeon RX 6950 XT + CPU)

- **Generated (UTC):** `2026-12-27T13:37:37.091365+00:00`
- **Platform:** `Windows-11-10.0.26300-SP0` (`Python 3.12.10`, `NumPy 2.5.5`)
- **GPU Accelerator (Domain 2 LBM):** `gfx1030` (`pyopencl_gpu`, `17.16 GB` VRAM)

## 1. Triclinic Crystal PBC Cell-Shift & Neighbor-List Flip Audit

| Precision | Max Disp Error (Å) | p99 Disp Error (Å) | Neighbor Flips (`< 5.0 Å`) | Wrong Periodic Image | Non-Finite |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `0.000e+00` | `0.000e+00` | `0` (`0.00%`) | `0` | `0` |
| `fp32` | `6.219e-04` | `4.638e-04` | `0` (`0.00%`) | `0` | `0` |
| `tf32` | `2.117e+01` | `1.615e+01` | `736` (`17.97%`) | `2102` | `0` |
| `bf16` | `2.131e+01` | `1.531e+01` | `2143` (`52.32%`) | `3954` | `0` |
| `fp16` | `2.117e+01` | `1.615e+01` | `736` (`17.97%`) | `2102` | `0` |

## 2. D2Q9 Lattice Boltzmann Method (LBM) Conservation & GPU MLUPS

- **Grid:** `512 x 512` (`200` steps, `omega=1.65`)

| Precision | Elapsed (s) | Throughput (MLUPS) | Speedup vs FP64 | Relative Mass Drift | Max Velocity L-inf Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `0.0251` | `2087.13` | `1.00x` | `1.843e-14` | `0.000e+00` |
| `fp32` | `0.0245` | `2136.54` | `1.02x` | `2.467e-06` | `7.710e-07` |

## 3. Quantum 12-Qubit Statevector Fidelity & Surface-Code Syndrome LLR Audit

Circuit: `12` qubits, depth `48` parameterized RY/RZ + alternating CZ layers.

| Precision | Norm-Squared Drift | State Infidelity | `<Z0 Z1>` Abs Error | First LLR Underflow `p` | Max Finite LLR Rel Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `4.663e-15` | `4.441e-15` | `6.245e-17` | `None` | `0.000000` |
| `fp32` | `1.799e-07` | `5.578e-13` | `3.392e-08` | `None` | `0.000000` |
| `tf32` | `6.044e-03` | `3.355e-05` | `2.723e-05` | `None` | `0.000062` |
| `bf16` | `2.953e-02` | `2.151e-03` | `7.087e-04` | `None` | `0.001235` |
| `fp16` | `N/A` | `N/A` | `N/A` | `1e-08` | `0.010901` |

## 4. LayerNorm & Rolling Log-Sum-Exp Top-16 Kendall-tau Collapse Under Low MSE

Workload: `batch=256`, `dim=4096`, `top_k=16` with tight candidate spacing + outlier channel.

| Precision | LayerNorm MSE | Max Abs Err | Top-1 Exact | Top-16 Set Recall | Mean Kendall-tau | Naive LSE Overflow Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `0.000e+00` | `0.000e+00` | `1.0000` | `1.0000` | `1.0000` | `0.0000` |
| `fp32` | `2.552e-15` | `2.236e-06` | `1.0000` | `1.0000` | `1.0000` | `0.0000` |
| `tf32` | `1.733e-07` | `1.818e-02` | `1.0000` | `0.9434` | `0.9262` | `0.0000` |
| `bf16` | `1.131e-05` | `1.265e-01` | `1.0000` | `0.8984` | `0.3536` | `0.0000` |
| `fp16` | `1.733e-07` | `1.818e-02` | `1.0000` | `0.9434` | `0.9262` | `1.0000` |

## Reproducing
```bash
python benchmarks/cross_domain_precision_drift_bench.py
pytest tests/test_cross_domain_precision_drift.py
```
