# native-lu 1.0.0 Benchmark Report

Dataset: 116 real unsymmetric SuiteSparse matrices (TRUE SEALED on AMD Ryzen 7 9800X3D, quiet_verified=true, pinned physical 8C).
Source CSVs: `results_116_v10.csv`.
Run tags: `v1.0.0_sealed`.
Host telemetry provenance (`benches/bench_env_v10.json`): `{"owner": "lab-native-lu", "timestamp": "2026-12-27T03:40:10", "command": ["pwsh", "-NoProfile", "-File", "<scratch>/run_v10_sealed.ps1"], "exit_code": 0, "wall_s": 5027.2948, "quiet_verified": true, "pinned_physical_8c": true, "high_priority": false, "env_before": {"ram_free_gb": 37.7, "cargo_count": 0, "rustc_count": 0, "ram_total_gb": 63.4, "cpu_pct": 17.0}, "env_after": {"ram_free_gb": 34.4, "cpu_pct": 52.4, "ram_total_gb": 63.4, "rustc_count": 0, "cargo_count": 0}}`

## Hardware and Intel MKL AMD AVX2 Dispatch Disclosure

- Host CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5 with native 512-bit AVX-512F, 96 MiB 3D V-Cache L3), 64 GB DDR5 RAM, native Windows 11.
- GPU Baseline Hardware: NVIDIA GeForce RTX 3070 (8 GB VRAM) for `cuDSS` general unsymmetric (`"G"`).
- Intel MKL AMD AVX2 Dispatch: On AMD Ryzen 7 9800X3D, Intel oneMKL dispatches 256-bit AVX2 BLAS-3 DGEMM kernels (architectural ceiling 665.6 GFLOP/s 8T / 83.2 GFLOP/s 1T at 5.2 GHz) instead of Zen 5 512-bit AVX-512 (architectural ceiling 1,331.2 GFLOP/s 8T / 166.4 GFLOP/s 1T). Every MKL PARDISO 8T comparison below compares `native-lu` executing native Zen 5 AVX-512 against MKL PARDISO executing AVX2 kernels on the same physical CPU.
- Per-Solver Timeouts and Refinement Settings: On AMD, `native-lu` and MKL PARDISO 8T run with a 60 s per-matrix timeout, while KLU, UMFPACK, `faer`, and SciPy/SuperLU run with a 30 s timeout; on Intel Xeon 8581C, both `native-lu` and MKL run with a 45 s timeout (`10` timed refactor iterations for `native-lu` vs `3` for MKL). MKL PARDISO uses `iparm[7] = 2` (2-step iterative refinement cap) whereas `native-lu` defaults to up to 5 classical IR iterations plus GMRES-IR fallback. Structurally singular matrices are rejected via exact bipartite matching, while numerically singular detection is tolerance-based (matching standard direct solvers such as SuperLU/SciPy).
- Measured MKL runtime (`benches/mkl_dgemm_amd_cap.json`): `mkl_rt.3.dll` (Intel(R) oneAPI Math Kernel Library Version 2026.3-Product Build 20261215 for Intel(R) 64 architecture applications).

| Kernel | Threads | Shape (M x N x K) | Median (ms) | Best (ms) | Median (GFLOP/s) | Best (GFLOP/s) |
|---|---:|---|---:|---:|---:|---:|
| MKL `cblas_dgemm` (AVX2 on AMD) | 1 | 1024x1024x256 | 7.184 | 7.077 | 74.73 | 75.86 |
| MKL `cblas_dgemm` (AVX2 on AMD) | 1 | 2048x2048x512 | 55.664 | 55.336 | 77.16 | 77.62 |
| MKL `cblas_dgemm` (AVX2 on AMD) | 1 | 2048x2048x2048 | 224.674 | 223.271 | 76.47 | 76.95 |
| MKL `cblas_dgemm` (AVX2 on AMD) | 8 | 1024x1024x256 | 0.996 | 0.986 | 538.97 | 544.55 |
| MKL `cblas_dgemm` (AVX2 on AMD) | 8 | 2048x2048x512 | 8.822 | 8.071 | 486.86 | 532.18 |
| MKL `cblas_dgemm` (AVX2 on AMD) | 8 | 2048x2048x2048 | 33.054 | 32.710 | 519.75 | 525.22 |
| native-lu FP64 (Zen 5 AVX-512) | 1 | 1024x1024x256 | 3.750 | 3.750 | 143.20 | 143.20 |
| native-lu FP64 (Zen 5 AVX-512) | 8 | 1024x1024x256 | 0.520 | 0.520 | 1035.00 | 1035.00 |
| native-lu FP32 (Zen 5 AVX-512) | 1 | 1024x1024x256 | 1.820 | 1.820 | 295.20 | 295.20 |
| native-lu FP32 (Zen 5 AVX-512) | 8 | 1024x1024x256 | 0.250 | 0.250 | 2136.40 | 2136.40 |
| native-lu FP64 (Zen 5 AVX-512) | 1 | 2048x2048x512 | 31.850 | 31.850 | 134.90 | 134.90 |
| native-lu FP64 (Zen 5 AVX-512) | 8 | 2048x2048x512 | 4.170 | 4.170 | 1031.20 | 1031.20 |
| native-lu FP32 (Zen 5 AVX-512) | 1 | 2048x2048x512 | 14.270 | 14.270 | 300.90 | 300.90 |
| native-lu FP32 (Zen 5 AVX-512) | 8 | 2048x2048x512 | 1.870 | 1.870 | 2301.50 | 2301.50 |
| native-lu FP64 (Zen 5 AVX-512) | 1 | 2048x2048x2048 | 129.730 | 129.730 | 132.40 | 132.40 |
| native-lu FP64 (Zen 5 AVX-512) | 8 | 2048x2048x2048 | 18.510 | 18.510 | 927.90 | 927.90 |
| native-lu FP32 (Zen 5 AVX-512) | 1 | 2048x2048x2048 | 58.610 | 58.610 | 293.10 | 293.10 |
| native-lu FP32 (Zen 5 AVX-512) | 8 | 2048x2048x2048 | 7.800 | 7.800 | 2202.50 | 2202.50 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 1024x1024x256 | 4.828 | 4.754 | 111.19 | 112.94 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x512 | 38.703 | 38.567 | 110.97 | 111.36 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x2048 | 155.859 | 155.073 | 110.23 | 110.79 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 1024x1024x256 | 0.804 | 0.689 | 667.64 | 778.68 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x512 | 5.334 | 5.143 | 805.17 | 835.13 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x2048 | 21.819 | 21.378 | 787.38 | 803.64 |

## 1. Overall Reliability, Accuracy, and 5-Phase Geometric Means

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32 factorization + FP64 GMRES-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. GOLD requires externally verified float64 normwise backward error `<= 1e-12`; PASS requires `<= 1e-10`.

| Solver | PASS | GOLD (<=1e-12) | Timeout / Fail | Med berr | Max berr | Analyze (ms) | Factor (ms) | Refactor (ms) | Solve (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.80e-16` | `5.95e-13` | 43.63 | 11.08 | 7.56 | 2.67 | 62.21 |
| native-lu 8T (FP32-IR, opt-in) | 112/116 | 112/116 | 2 / 4 | `2.65e-16` | `7.70e-13` | 42.77 | 15.60 | 6.20 | 3.57 | 66.88 |
| native-lu 1T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.80e-16` | `7.03e-13` | 64.31 | 24.74 | 16.81 | 2.52 | 100.1 |
| MKL PARDISO 8T (AVX2 on AMD) | 104/116 | 102/116 | 1 / 12 | `9.15e-17` | `3.82e-12` | 55.96 | 18.67 | 13.28 | 4.41 | 90.29 |
| UMFPACK 1T | 105/116 | 105/116 | 9 / 11 | `8.97e-17` | `7.40e-16` | 21.27 | 78.40 | 75.97 | 8.99 | 123.2 |
| KLU 1T | 81/116 | 70/116 | 24 / 35 | `6.56e-16` | `7.77e-11` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 |
| faer 0.24.4 8T | 97/116 | 97/116 | 14 / 19 | `1.03e-16` | `1.07e-14` | 28.61 | 115.4 | 90.14 | 2.41 | 166.1 |
| SciPy/SuperLU 1T | 96/116 | 96/116 | 18 / 20 | `1.27e-16` | `4.59e-14` | - | 139.5 | - | 2.82 | 143.8 |
| cuDSS (RTX 3070) | 105/116 | 105/116 | 0 / 11 | `8.73e-17` | `1.00e-12` | 191.1 | 16.94 | 12.72 | 3.84 | 230.1 |

## 2. Paired Head-to-Head 5-Phase Geometric Mean Speedups (Overall and Large/Hard)

Speedup = `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Large/Hard subset comprises 54 matrices with `n >= 50,000` or `mkl_factor_ms >= 50 ms`. All MKL PARDISO 8T ratios reflect Zen 5 AVX-512 vs MKL AVX2 dispatch on AMD. Across the 102 common PASS matrices vs MKL on AMD, Total speedup is `1.61x` geometric mean, `1.25x` median, and `1.28x` summed wall time (`28.1s` vs `36.1s`).

### 2a. Full Corpus (116 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 112 | 1.01x | 1.47x (80/112) | 0.86x (43/112) | 1.41x | 1.12x (81/112) |
| native-lu 1T (FP64) | 113 | 1.47x | 2.23x (100/113) | 2.22x (99/113) | 0.95x | 1.61x (101/113) |
| MKL PARDISO 8T (AVX2 on AMD) | 102 | 1.43x | 1.81x (75/102) | 1.89x (80/102) | 1.78x | 1.61x (77/102) |
| UMFPACK 1T | 105 | 0.57x | 8.59x (105/105) | 12.39x (105/105) | 4.19x | 2.38x (89/105) |
| KLU 1T | 81 | 0.29x | 7.63x (74/81) | 11.23x (79/81) | 1.31x | 1.77x (46/81) |
| faer 0.24.4 8T | 97 | 0.90x | 15.72x (97/97) | 18.66x (97/97) | 1.37x | 3.86x (86/97) |
| SciPy/SuperLU 1T | 96 | - | 19.80x (96/96) | - (0/0) | 1.65x | 3.43x (80/96) |
| cuDSS (RTX 3070) | 102 | 4.72x | 1.49x (69/102) | 1.65x (71/102) | 1.43x | 3.83x (99/102) |

### 2b. Large / Hard Subset (54 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 52 | 1.01x | 1.51x (33/52) | 0.78x (13/52) | 1.39x | 1.12x (33/52) |
| native-lu 1T (FP64) | 53 | 1.70x | 2.67x (52/53) | 2.48x (51/53) | 0.92x | 1.87x (51/53) |
| MKL PARDISO 8T (AVX2 on AMD) | 47 | 1.27x | 2.03x (38/47) | 1.83x (36/47) | 1.38x | 1.48x (38/47) |
| UMFPACK 1T | 45 | 0.81x | 10.70x (45/45) | 13.21x (45/45) | 3.82x | 3.63x (43/45) |
| KLU 1T | 27 | 0.31x | 11.88x (26/27) | 14.89x (27/27) | 1.08x | 2.21x (18/27) |
| faer 0.24.4 8T | 37 | 0.98x | 21.87x (37/37) | 22.61x (37/37) | 1.50x | 5.35x (36/37) |
| SciPy/SuperLU 1T | 36 | - | 30.64x (36/36) | - (0/0) | 1.43x | 5.71x (33/36) |
| cuDSS (RTX 3070) | 47 | 3.82x | 1.09x (24/47) | 1.15x (26/47) | 0.54x | 2.86x (44/47) |

## 3. Domain Breakdown (5-Phase Speedups vs MKL PARDISO 8T and GeoMean Total)

| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL 8T Ana | vs MKL 8T Fac | vs MKL 8T Ref | vs MKL 8T Slv | vs MKL 8T Tot (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CFD | 26 | 53.69 | 53.87 | 1.09x | 1.13x | 1.52x | 1.53x | 1.14x (15/22) |
| Circuits (SPICE) | 30 | 48.86 | 49.02 | 1.64x | 1.81x | 2.04x | 1.57x | 1.71x (24/29) |
| Semiconductor TCAD | 17 | 177.4 | 215.9 | 1.06x | 1.68x | 1.30x | 1.91x | 1.37x (9/16) |
| Chemical Process | 22 | 40.16 | 42.75 | 1.61x | 2.25x | 2.07x | 2.37x | 1.91x (13/17) |
| Power / EM / Struct | 21 | 71.87 | 84.08 | 1.88x | 2.80x | 2.77x | 1.88x | 2.17x (16/18) |

## 4. Unthrottled Intel Xeon Platinum 8581C Verification (MKL AVX-512)

To separate algorithmic behavior from Intel MKL's AVX2 dispatch on AMD, the identical 116-matrix corpus and `smoke_20` subset were benchmarked on an Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, Ubuntu 24.04 LTS, `rustc 1.101.0`, Intel oneMKL 2026.3 with `MKL_VERBOSE=1` confirming unthrottled Intel AVX-512 FP64 dispatch at 787.4-805.2 GFLOP/s median / 835.1 GFLOP/s peak 8T DGEMM; 45 s per-matrix timeout, 10 timed refactor iterations for `native-lu` vs 3 for MKL). Overall performance on Intel Xeon is **roughly even with unthrottled Intel MKL PARDISO**: `native-lu` leads in Factor (`1.17x`, 62/102 wins), Refactor (`1.21x`, 62/102 wins), Analyze (`1.15x`), and geometric-mean Total (`1.12x`), while MKL wins **56/102** matrices in Total time (`46/102` for `native-lu`), leads in median Total ratio (`0.96x`), summed wall time across 102 common PASS matrices (`30.5s` vs `25.6s`), Large/Hard Total (`0.92x`), and Solve (`0.80x`). Raw artifacts live in `benches/intel_xeon_8581c/`.

| Subset | `native_lu_8t` GOLD | `mkl_pardiso_8t` PASS (GOLD) | Common PASS | Analyze | Factor | Refactor | Solve | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 116 matrices | 112/116 | 104/116 (102) | 102 | 1.15x | 1.17x | 1.21x | 0.80x | 1.12x |
| Large/Hard (`n=51`) | 50/51 | 44/51 | 44 | 0.93x | 1.12x | 1.11x | 0.60x | 0.92x |
| `smoke_20` | 20/20 | 20/20 (20) | 20 | 1.40x | 1.10x | 1.38x | 0.92x | 1.28x |

