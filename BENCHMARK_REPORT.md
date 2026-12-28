# native-lu 1.0.0 Benchmark Report

Dataset: 116 real unsymmetric SuiteSparse matrices (`benches/manifest_unsym_100.json`) + 48 previously held-out file-disjoint real unsymmetric SuiteSparse validation matrices (`benches/manifest_heldout_unsym.json`), both TRUE SEALED on AMD Ryzen 7 9800X3D (`quiet_verified=true`, pinned physical 8C).
Source CSVs: `benches/results_116_v10.csv` (`run_tag = v10_sealed_same_session` for `native-lu` and `mkl_pardiso_8t`; `v1.0.0_sealed` for merged KLU/UMFPACK/`faer`/SuperLU/cuDSS rows), `benches/results_heldout_v10.csv` (`run_tag = v10_heldout_48_same_session` for `native-lu` and both MKL configs; `v10_heldout_48` for merged KLU/UMFPACK/`faer`/SuperLU rows).
Host telemetry provenance: `benches/bench_env_v10.json` (`2026-12-27T19:06:21`, `quiet_verified=true`, `cpu_pct=6.3%`, `ram_free_gb=34.2`, `pinned_physical_8c=true`) and `benches/bench_env_heldout_v10.json` (`2026-12-27T21:14:30`, `quiet_verified=true`, `cpu_pct=1.4%`, `ram_free_gb=39.2`, `pinned_physical_8c=true`).

## Hardware and Intel MKL AMD AVX2 Dispatch Disclosure

- Host CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5 with native 512-bit AVX-512F, 96 MiB 3D V-Cache L3), 64 GB DDR5 RAM, native Windows 11.
- GPU Baseline Hardware: NVIDIA GeForce RTX 3070 (8 GB VRAM) for `cuDSS` general unsymmetric (`"G"`).
- Intel MKL AMD AVX2 Dispatch: On AMD Ryzen 7 9800X3D, Intel oneMKL dispatches 256-bit AVX2 BLAS-3 DGEMM kernels (architectural ceiling 665.6 GFLOP/s 8T / 83.2 GFLOP/s 1T at 5.2 GHz) instead of Zen 5 512-bit AVX-512 (architectural ceiling 1,331.2 GFLOP/s 8T / 166.4 GFLOP/s 1T). Every MKL PARDISO 8T comparison below compares `native-lu` executing native Zen 5 AVX-512 against MKL PARDISO executing AVX2 kernels on the same physical CPU.
- Per-Solver Timeouts, Repeat Protocol, Refactor Benchmark Scope, and Refinement Settings: On AMD 116-matrix, `native-lu` (`1T`, `8T`, `8T FP32`) and `mkl_pardiso_8t` ran together in the same quiet-box session under a 60 s per-matrix timeout and an equal 3-repeat refactor protocol (`0` single-refactor exceptions on `native-lu` or `mkl_pardiso_8t` in this session; merged `v1.0.0_sealed` rows for KLU, UMFPACK, `faer`, and SciPy/SuperLU ran under a 30 s timeout and have single-refactor exceptions on `15` `faer`, `14` UMFPACK, `11` KLU [`7` PASS], and `1` cuDSS `cage12`). On AMD 48-matrix validation, `native-lu` (`1T`, `8T`, `8T FP32`) and both MKL configs (`iparm[23]=0`, `iparm[23]=10`) ran together in the same quiet-box session under an equal 60 s timeout and 3-repeat refactor protocol (`0` exceptions), while merged baseline rows have 1 refactor iteration on `6` KLU, `5` `faer`, and `4` UMFPACK passing rows. On both Intel Xeon 8581C corpora (116-matrix and 48-matrix validation, sealed on commit `2f5ce6b`), all 5 solvers ran interleaved per matrix in a single session under an equal 60 s timeout and strict 3v3 refactor protocol (`0` exceptions across all passing rows). Existing refactor timings in these CSVs reuse unchanged numerical values (`mat.values`), and `src/bin/bench_cli.rs` keeps and verifies initial and post-refactor solutions distinctly without overwriting. MKL PARDISO uses `iparm[7] = 2` (2-step iterative refinement cap) whereas `native-lu` defaults to up to 5 classical IR iterations plus GMRES-IR fallback (targeting `ir_tol = 1e-12` and returning `NumericalBreakdown` if backward error exceeds the `1e-4` failure floor). Structurally singular matrices are rejected via exact bipartite matching, numerically singular detection is tolerance-based (matching standard direct solvers such as SuperLU/SciPy), and subnormal entries (`< f64::MIN_POSITIVE`, e.g., `[1e-310]`) are treated as below the normal-range floor and rejected as singular. Single-threaded (`1T`) solves are bit-identical across runs; `8T` solves exhibit normal floating-point rounding-level non-determinism in parallel reductions while staying GOLD (`<= 1e-12`). Core 116 includes `pre2` FP64 8T solve at `39.9 ms` (FP32-IR cleanly falls back to FP64 GOLD). For `--precision fp32`, `native-lu` records the actual precision used (`fp32` vs `fp64_fallback`) in `LuStats::precision_used`, CLI JSON (`"precision_used"`), and the CSV `precision` column.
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
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 1024x1024x256 | 6.205 | 5.292 | 86.52 | 101.44 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x512 | 49.680 | 48.075 | 86.45 | 89.34 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x2048 | 197.990 | 196.491 | 86.77 | 87.43 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 1024x1024x256 | 1.007 | 0.970 | 532.97 | 553.26 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x512 | 6.932 | 6.746 | 619.60 | 636.64 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x2048 | 27.973 | 27.387 | 614.15 | 627.29 |

## 1. Overall Reliability, Accuracy, and 5-Phase Geometric Means

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32 factorization + FP64 GMRES-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. GOLD (`<= 1e-12`) and PASS (`<= 1e-10`) measure **normwise backward stability** (externally verified in Python float64), not forward error on severely ill-conditioned matrices such as `shyy161`/`shyy41` (for example, `shyy161` attains `berr = 1.15e-20` with a huge condition number and large forward error).

| Solver | PASS | GOLD (<=1e-12) | Timeout / Fail | Med berr | Max berr | Analyze (ms) | Factor (ms) | Refactor (ms) | Solve (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.80e-16` | `7.43e-13` | 35.50 | 9.98 | 6.66 | 1.51 | 50.27 |
| native-lu 8T (FP32-IR, opt-in; 40 fp32 + 73 fp64_fallback) | 113/116 | 113/116 | 1 / 3 | `2.36e-16` | `5.96e-13` | 35.20 | 15.60 | 5.75 | 1.82 | 56.61 |
| native-lu 1T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.63e-16` | `6.01e-13` | 51.27 | 22.14 | 15.33 | 2.20 | 81.89 |
| MKL PARDISO 8T (AVX2 on AMD, same-session) | 104/116 | 102/116 | 1 / 12 | `9.20e-17` | `7.05e-12` | 40.00 | 10.28 | 8.61 | 2.74 | 58.71 |
| UMFPACK 1T | 105/116 | 105/116 | 9 / 11 | `8.97e-17` | `7.40e-16` | 21.27 | 78.40 | 75.97 | 8.99 | 123.24 |
| KLU 1T | 81/116 | 70/116 | 24 / 35 | `6.56e-16` | `7.77e-11` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 |
| faer 0.24.4 8T | 97/116 | 97/116 | 14 / 19 | `1.03e-16` | `1.07e-14` | 28.61 | 115.45 | 90.14 | 2.41 | 166.08 |
| SciPy/SuperLU 1T | 96/116 | 96/116 | 18 / 20 | `1.27e-16` | `4.59e-14` | - | 139.50 | - | 2.82 | 143.78 |
| cuDSS (RTX 3070) | 105/116 | 105/116 | 0 / 11 | `8.73e-17` | `1.00e-12` | 191.11 | 16.94 | 12.72 | 3.84 | 230.09 |

## 2. Paired Head-to-Head 5-Phase Geometric Mean Speedups (Overall and Large/Hard)

Speedup = `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Large/Hard subset comprises 51 matrices with `n >= 50,000` or `mkl_factor_ms >= 50 ms`. All MKL PARDISO 8T ratios reflect same-session Zen 5 AVX-512 vs MKL AVX2 dispatch on AMD. Across the 102 common PASS matrices vs MKL on AMD, Total speedup is `1.29x` geometric mean, `1.14x` median, and `1.05x` summed wall time (`18.69s` vs `19.59s`), while summed Solve time is `2.27x` (`0.54s` vs `1.23s`). For opt-in FP32-IR vs FP64 (`n=113`), FP32-IR achieves `1.16x` faster Refactor overall (`1.56x` on the `40` true-`fp32` matrices), while summed Solve is `0.99s` vs `0.61s` (`0.62x`) and summed Total is `29.44s` vs `22.36s` (`0.76x`).

### 2a. Full Corpus (116 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 113 | 0.99x | 1.56x (87/113) | 0.86x (39/113) | 1.21x | 1.13x (79/113) |
| native-lu 1T (FP64) | 113 | 1.44x | 2.22x (100/113) | 2.30x (101/113) | 1.46x | 1.63x (101/113) |
| MKL PARDISO 8T (AVX2 on AMD, same-session) | 102 | 1.25x | 1.11x (62/102) | 1.40x (76/102) | 1.93x | 1.29x (69/102) |
| UMFPACK 1T | 105 | 0.70x | 9.43x (105/105) | 13.93x (105/105) | 7.03x | 2.91x (95/105) |
| KLU 1T | 81 | 0.36x | 8.21x (71/81) | 12.38x (79/81) | 2.22x | 2.19x (52/81) |
| faer 0.24.4 8T | 97 | 1.10x | 17.01x (97/97) | 20.69x (97/97) | 2.24x | 4.67x (87/97) |
| SciPy/SuperLU 1T | 96 | - | 21.21x (96/96) | - (0/0) | 2.71x | 4.16x (85/96) |
| cuDSS (RTX 3070) | 102 | 5.76x | 1.68x (78/102) | 1.89x (82/102) | 2.53x | 4.73x (100/102) |

### 2b. Large / Hard Subset (51 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 50 | 0.99x | 1.79x (42/50) | 0.88x (17/50) | 1.18x | 1.18x (39/50) |
| native-lu 1T (FP64) | 50 | 1.63x | 2.81x (49/50) | 2.82x (49/50) | 1.72x | 1.93x (48/50) |
| MKL PARDISO 8T (AVX2 on AMD, same-session) | 43 | 1.01x | 1.19x (28/43) | 1.38x (34/43) | 1.90x | 1.13x (27/43) |
| UMFPACK 1T | 42 | 1.11x | 13.92x (42/42) | 18.22x (42/42) | 8.57x | 5.13x (41/42) |
| KLU 1T | 25 | 0.45x | 13.60x (24/25) | 18.90x (25/25) | 2.77x | 3.09x (19/25) |
| faer 0.24.4 8T | 34 | 1.28x | 27.81x (34/34) | 30.61x (34/34) | 3.35x | 7.35x (33/34) |
| SciPy/SuperLU 1T | 33 | - | 39.74x (33/33) | - (0/0) | 3.34x | 8.23x (32/33) |
| cuDSS (RTX 3070) | 43 | 4.81x | 1.30x (29/43) | 1.44x (32/43) | 1.20x | 3.78x (41/43) |

## 3. Domain Breakdown (5-Phase Speedups vs MKL PARDISO 8T and GeoMean Total)

| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL 8T Ana | vs MKL 8T Fac | vs MKL 8T Ref | vs MKL 8T Slv | vs MKL 8T Tot (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CFD | 26 | 43.56 | 47.83 | 1.18x | 1.19x | 1.47x | 1.87x | 1.23x (17/22) |
| Circuits (SPICE) | 30 | 39.93 | 45.20 | 1.44x | 0.90x | 1.37x | 1.86x | 1.36x (21/29) |
| Semiconductor TCAD | 17 | 139.09 | 165.98 | 0.89x | 1.11x | 1.14x | 1.86x | 1.05x (10/16) |
| Chemical Process | 22 | 33.63 | 36.76 | 1.57x | 1.07x | 1.24x | 2.00x | 1.53x (12/17) |
| Power / EM / Struct | 21 | 55.92 | 63.45 | 1.18x | 1.45x | 1.82x | 2.10x | 1.29x (9/18) |

On the 24 common PASS circuits vs KLU 1T (`benches/results_116_v10.csv`), `native_lu_8t` achieves **1.10x geomean Total** (`9/24` wins, median `0.82x`) / **1.42x Solve / 3.59x Factor / 5.96x Refactor** (`0.39x` Analyze); on the 9 common PASS validation circuits, `native_lu_8t` vs KLU is `1.00x` geomean Total (`3/9` wins, median `0.71x`).

## 4. Intel Xeon Platinum 8581C Verification (MKL AVX-512, Core 116 + Validation 48, Commit `2f5ce6b`)

To separate algorithmic behavior from Intel MKL's AVX2 dispatch on AMD, both the 116-matrix core corpus and the 48-matrix previously held-out file-disjoint validation corpus were benchmarked on an Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, Ubuntu 24.04 LTS, `rustc 1.101.0`, Intel oneMKL 2026.3 with AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at 614.2-619.6 GFLOP/s median / 636.6 GFLOP/s peak 8T DGEMM) on frozen commit `2f5ce6b`. All 5 solvers (`native_lu_1t`, `native_lu_8t`, `native_lu_8t_fp32`, `mkl_pardiso_8t` `iparm[23]=0`, and `mkl_pardiso_8t_ip24_10` `iparm[23]=10`) ran interleaved per matrix in a single session under an equal 60 s timeout and strict 3v3 refactor protocol (`1` warmup, `3` small/medium repeats / `1` large repeat, `3` timed refactor iterations with `0` exceptions across all passing rows). On Core 116, `pre2` FP64 8T solves in `73.5 ms` vs MKL `112.8 ms` (summed Solve vs MKL `iparm[23]=0` is `1.39x` at `0.83s` vs `1.16s`), and `native_lu_8t_fp32` achieves `113/116` GOLD (`40` `fp32` + `73` `fp64_fallback`). Raw artifacts live in `benches/intel_xeon_8581c/`.

| Corpus & Comparison (`native_lu_8t` vs Baseline) | `native-lu` GOLD | Baseline PASS (GOLD) | Common PASS | Analyze | Factor | Refactor | Solve | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| Core 116 vs MKL `iparm[23]=0` | 113/116 | 104/116 (102) | 102 | 1.23x | 1.05x | 1.11x | 1.24x | 1.20x / 0.96x / 0.96x (1.05x, 53/102) | 27.00s vs 25.93s | 1.16x / 0.95x / 0.95x (64/102) |
| Core 116 Large/Hard (`n=51`) vs MKL `iparm[23]=0` | 50/51 | 44/51 | 44 | 0.96x | 1.14x | 1.11x | 1.31x | 1.02x / 0.96x / 0.96x (0.97x, 17/44) | 24.56s vs 23.49s | 1.10x / 0.95x / 0.95x (25/44) |
| Core 116 vs MKL `iparm[23]=10` | 113/116 | 91/116 (91) | 91 | 1.26x | 0.87x | 0.89x | 1.61x | 1.25x / 1.01x / 1.01x (1.08x, 53/91) | 20.97s vs 21.21s | 1.18x / 1.07x / 1.07x (56/91) |
| Core 116 Large/Hard vs MKL `iparm[23]=10` | 50/51 | 41/51 | 41 | 0.96x | 0.88x | 0.85x | 1.57x | 1.02x / 1.01x / 1.01x (1.00x, 20/41) | 18.97s vs 19.07s | 1.03x / 1.07x / 1.03x (22/41) |
| Validation 48 vs MKL `iparm[23]=0` | 46/48 | 45/48 (42) | 43 | 1.33x | 0.97x | 0.98x | 1.16x | 1.27x / 1.03x / 1.03x (1.06x, 23/43) | 14.97s vs 15.45s | 1.11x / 1.03x / 1.03x (24/43) |
| Validation 48 Large/Hard (`n=21`) vs MKL `iparm[23]=0` | 21/21 | 19/21 | 19 | 1.04x | 1.32x | 1.31x | 1.28x | 1.11x / 1.03x / 1.03x (0.98x, 8/19) | 14.01s vs 14.48s | 1.23x / 1.04x / 1.04x (12/19) |
| Validation 48 vs MKL `iparm[23]=10` | 46/48 | 38/48 (38) | 38 | 1.35x | 0.74x | 0.72x | 1.52x | 1.27x / 1.07x / 1.07x (1.05x, 21/38) | 14.85s vs 15.82s | 1.06x / 1.09x / 1.06x (19/38) |
| Validation 48 Large/Hard vs MKL `iparm[23]=10` | 21/21 | 19/21 | 19 | 1.04x | 1.01x | 1.01x | 1.73x | 1.11x / 1.07x / 1.07x (0.99x, 9/19) | 14.01s vs 15.04s | 1.18x / 1.10x / 1.10x (12/19) |

## 5. Previously Held-Out File-Disjoint 48-Matrix Validation Corpus (File-Disjoint by Name and Hash)

To guard against corpus overfitting, 48 real square unsymmetric SuiteSparse matrices (`benches/manifest_heldout_unsym.json`, file-disjoint by name and file hash from `benches/manifest_unsym_100.json`; 8 matrices share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.53x` AMD and `1.26x` Intel [`1.05x` summed; `T10` `1.08x` GM / `1.05x` summed]; spanning CFD, circuits, semiconductor TCAD, chemical engineering, economics/optimization, and power/EM/structural, `n = 1,048` to `321,821`) were benchmarked on AMD Ryzen 7 9800X3D (`quiet_verified=true`, `benches/results_heldout_v10.csv`, `benches/bench_env_heldout_v10.json`) with an equal 60 s timeout across all 9 solvers (1 warmup, 3 repeats / 1 for large; `native-lu` + both MKL configs ran in the same quiet-box session with 3 timed refactors and `0` exceptions, while merged baseline rows used 1 refactor iteration on `6` KLU, `5` `faer`, and `4` UMFPACK passing rows). Across the 42 common PASS matrices vs MKL `iparm[23]=0`, `native_lu_8t` achieves `1.56x` geomean Total (`1.52x` median, `35/42` wins, `1.26x` summed wall time at `10.67s` vs `13.49s`).

Two matrices (`bips07_1998` [numerically singular], `bips07_2476` [structurally singular]) are genuinely singular and cleanly rejected by `native-lu`, KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10` (while default MKL `iparm[23]=0` perturbs the zero pivot). On all 46 nonsingular matrices, `native_lu_8t` and `native_lu_8t_fp32` (`14` `fp32`, `32` `fp64_fallback`; `6/22` Large/Hard true `fp32`; Refactor `1.11x` overall / `1.40x` true-`fp32`, summed Solve `0.34s` vs `0.32s` [`0.94x`], summed Total `14.77s` vs `11.16s` [`0.76x`]) both achieve **46/46 (100%) GOLD** (`med berr = 1.40e-16` FP64, `1.62e-16` FP32-IR, 0 timeouts).

### 5a. Paired Head-to-Head (`native_lu_8t` vs All Baselines, 48 Validation Matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 46 | 1.01x | 1.51x | 0.90x | 1.23x | 1.17x (35/46) |
| native-lu 1T (FP64) | 46 | 1.36x | 2.07x | 1.99x | 1.37x | 1.59x (37/46) |
| MKL PARDISO 8T (`iparm[23]=0`, AVX2, same-session) | 42 | 1.58x | 1.15x | 1.26x | 1.94x | 1.56x (35/42) |
| MKL PARDISO 8T (`iparm[23]=10`, AVX2, same-session) | 38 | 1.61x | 0.89x | 0.90x | 2.19x | 1.57x (34/38) |
| UMFPACK 1T | 44 | 0.86x | 7.58x | 9.77x | 5.49x | 3.24x (37/44) |
| KLU 1T | 37 | 0.32x | 7.52x | 10.04x | 1.76x | 2.45x (20/37) |
| faer 0.24.4 8T | 41 | 1.04x | 8.95x | 9.04x | 1.49x | 3.50x (33/41) |
| SciPy/SuperLU 1T | 39 | - | 21.70x | - | 2.48x | 5.19x (30/39) |

### 5b. Validation Large / Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50 ms`, 22 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 22 | 1.02x | 1.97x | 0.96x | 1.18x | 1.30x (20/22) |
| native-lu 1T (FP64) | 22 | 1.47x | 2.89x | 2.80x | 1.63x | 1.91x (22/22) |
| MKL PARDISO 8T (`iparm[23]=0`, same-session) | 20 | 1.40x | 1.71x | 1.73x | 1.90x | 1.56x (17/20) |
| MKL PARDISO 8T (`iparm[23]=10`, same-session) | 20 | 1.34x | 1.35x | 1.35x | 2.62x | 1.50x (18/20) |
| KLU 1T | 14 | 0.32x | 15.85x | 20.15x | 1.82x | 3.87x (9/14) |
| UMFPACK 1T | 20 | 1.71x | 10.91x | 12.79x | 6.46x | 5.91x (20/20) |
| faer 0.24.4 8T | 17 | 1.39x | 15.92x | 15.89x | 2.37x | 6.36x (17/17) |
| SciPy/SuperLU 1T | 15 | - | 74.62x | - | 3.06x | 15.82x (15/15) |

### 5c. Validation Domain Breakdown (`native_lu_8t` vs `mkl_pardiso_8t`)

| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL Ana | vs MKL Fac | vs MKL Ref | vs MKL Slv | vs MKL Tot (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CFD | 8 | 40.29 | 45.56 | 1.64x | 1.36x | 1.49x | 1.82x | 1.66x (8/8) |
| Chemical Process | 7 | 9.99 | 9.84 | 1.89x | 0.84x | 0.83x | 2.82x | 1.67x (5/6) |
| Circuits (SPICE) | 10 | 30.09 | 36.92 | 1.72x | 0.92x | 1.25x | 2.08x | 1.58x (8/10) |
| Economic / Opt | 6 | 194.02 | 258.24 | 1.33x | 1.49x | 1.08x | 0.91x | 1.38x (3/3) |
| Power / EM / Struct | 10 | 22.94 | 24.95 | 1.81x | 1.78x | 1.93x | 2.11x | 1.92x (6/8) |
| Semiconductor TCAD | 7 | 291.71 | 383.66 | 1.08x | 0.95x | 0.99x | 1.71x | 1.10x (5/7) |


## `1.1.0` Server Certification Update (AMD EPYC Turin & Intel Xeon 8581C, 8 Threads)

With the `1.1.0` performance improvements (front/CB pool recycling with zero-UB fresh-allocation zeroing skip, BTF depth-0 fair-share multifrontal dispatch, deterministic parallel MC64 with lazy Ruiz + seeded reverse probe, and ND `d^2 <= n` dense separator guard), interleaved same-session 8-thread certifications (60 s timeout, 3v3 refactors; 0 exceptions for `native-lu` and default `mkl_pardiso_8t` `iparm[23]=0`, while `mkl_pardiso_8t_ip24_10` ran 1 refactor iteration on held-out `torso3` on both Xeon and EPYC) achieve `min(G, W) >= 1.10x` across both Core 116 and Validation 48 on both server CPUs against Intel oneMKL PARDISO 2026.3 (`iparm[23]=0`):

| Platform (8T, Ubuntu 24.04) | Corpus | `native_lu_8t` GOLD | Common PASS | Cold `G` / `W` / `min(G,W)` (Wins) | `T10` `G` / `W` / `min(G,W)` (Wins) | Report |
|---|---|---:|---:|---|---|---|
| AMD EPYC 9B45 Turin (`c4d-standard-16`) | Core 116 | 113/116 | 103 | **1.53x / 1.30x / 1.30x** (90/103) | **1.71x / 1.53x / 1.53x** (97/103) | [EPYC_SUMMARY.md](benches/amd_epyc_turin/EPYC_SUMMARY.md) |
| AMD EPYC 9B45 Turin (`c4d-standard-16`) | Validation 48 | 46/48 | 42 | **1.59x / 1.39x / 1.39x** (37/42) | **1.61x / 1.50x / 1.50x** (40/42) | [EPYC_SUMMARY.md](benches/amd_epyc_turin/EPYC_SUMMARY.md) |
| Intel Xeon Platinum 8581C (`c4-standard-16`, MKL AVX-512) | Core 116 | 113/116 | 102 | **1.32x / 1.10x / 1.10x** (68/102) | **1.33x / 1.20x / 1.20x** (80/102) | [INTEL_SUMMARY.md](benches/intel_xeon_8581c/INTEL_SUMMARY.md) |
| Intel Xeon Platinum 8581C (`c4-standard-16`, MKL AVX-512) | Validation 48 | 46/48 | 43 | **1.36x / 1.16x / 1.16x** (30/43) | **1.29x / 1.19x / 1.19x** (31/43) | [INTEL_SUMMARY.md](benches/intel_xeon_8581c/INTEL_SUMMARY.md) |

End-to-end 10-step changing-values Python refactor results are recorded in [benches/results_python_refactor.csv](benches/results_python_refactor.csv) (AMD Ryzen 7 9800X3D) and [benches/amd_epyc_turin/results_python_refactor_epyc.csv](benches/amd_epyc_turin/results_python_refactor_epyc.csv) (AMD EPYC 9B45 Turin).

## `1.2.0` ARM64 NEON Certification (GCP Axion `c4a-standard-16`) & Perf Round 2

`1.2.0` adds native ARM64 NEON SIMD kernels (`SimdLevel::Neon`, `NATIVE_LU_SIMD_NEON = 3`) and Performance Round 2 (generation-tagged ND coarsening and FM heap optimizations giving `1.07x` ND dev speedup and `1.31x` Cold / `1.25x` `T10` on `rajat29`, hoisted AVX-512/AVX2/NEON extend-add dispatch, BTF `est_flops` and equal-share scheduling fixes, and bounded delay-bloat reduction cutting delayed pivots by `-22%` to `-48%`).

On GCP Axion (`c4a-standard-16`, ARM Neoverse-V2 @ 3.0 GHz, 8 physical cores, portable build), NEON GEMM measures `305.2 GFLOP/s` FP64 and `680.4 GFLOP/s` FP32 (`2048x2048x2048`), and Core 116 (`113/116` GOLD) head-to-head results are:

| Solver (GCP Axion `c4a-standard-16`) | PASS | GOLD | Common PASS | `native_lu_neon_8t` Speedup (Tot / Fac / Ref) |
|---|---:|---:|---:|---|
| `native_lu_neon_8t` (8T) | **113/116** | **113/116** | - | 1.00x (ref) |
| `native_lu_scalar_8t` (8T) | 113/116 | 113/116 | 113 | **1.14x / 1.38x / 1.41x** |
| `klu` (1T) | 84/116 | 73/116 | 84 | **2.59x / 9.93x / 11.48x** |
| `umfpack` (1T) | 105/116 | 105/116 | 105 | **3.09x / 10.23x / 11.54x** |
| `faer_8t` (8T) | 103/116 | 103/116 | 103 | **3.29x / 11.25x / 10.86x** |
| `scipy_superlu` (1T) | 97/116 | 97/116 | 97 | **5.38x / 30.03x / -** |

Full Axion logs and per-matrix CSVs are in [benches/arm64_axion_c4a/AXION_SUMMARY.md](benches/arm64_axion_c4a/AXION_SUMMARY.md).
