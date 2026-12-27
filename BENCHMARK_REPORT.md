# native-lu 1.0.0 Benchmark Report

Dataset: 116 real unsymmetric SuiteSparse matrices (`benches/manifest_unsym_100.json`) + 48 file-disjoint unseen held-out real unsymmetric SuiteSparse matrices (`benches/manifest_heldout_unsym.json`), both TRUE SEALED on AMD Ryzen 7 9800X3D (`quiet_verified=true`, pinned physical 8C).
Source CSVs: `benches/results_116_v10.csv` (`run_tag = v10_post_crush`), `benches/results_heldout_v10.csv` (`run_tag = v10_heldout_48`).
Host telemetry provenance: `benches/bench_env_v10.json` (`2026-12-27T17:32:26`, `quiet_verified=true`, `cpu_pct=7.0%`, `ram_free_gb=36.0`, `pinned_physical_8c=true`) and `benches/bench_env_heldout_v10.json` (`2026-12-27T17:42:58`, `quiet_verified=true`, `cpu_pct=6.1%`, `ram_free_gb=35.8`, `pinned_physical_8c=true`).

## Hardware and Intel MKL AMD AVX2 Dispatch Disclosure

- Host CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5 with native 512-bit AVX-512F, 96 MiB 3D V-Cache L3), 64 GB DDR5 RAM, native Windows 11.
- GPU Baseline Hardware: NVIDIA GeForce RTX 3070 (8 GB VRAM) for `cuDSS` general unsymmetric (`"G"`).
- Intel MKL AMD AVX2 Dispatch: On AMD Ryzen 7 9800X3D, Intel oneMKL dispatches 256-bit AVX2 BLAS-3 DGEMM kernels (architectural ceiling 665.6 GFLOP/s 8T / 83.2 GFLOP/s 1T at 5.2 GHz) instead of Zen 5 512-bit AVX-512 (architectural ceiling 1,331.2 GFLOP/s 8T / 166.4 GFLOP/s 1T). Every MKL PARDISO 8T comparison below compares `native-lu` executing native Zen 5 AVX-512 against MKL PARDISO executing AVX2 kernels on the same physical CPU.
- Per-Solver Timeouts, Repeat Protocol, Refactor Benchmark Scope, and Refinement Settings: On AMD 116-matrix, `native-lu` and MKL PARDISO 8T run with a 60 s per-matrix timeout, while KLU, UMFPACK, `faer`, and SciPy/SuperLU run with a 30 s timeout; on both AMD corpora, `native-lu` (`1T`, `8T`, `8T FP32`) ran under an equal 3-repeat refactor protocol (`--native-refactor-iters 3`) and merged the unchanged sealed baseline rows from commit `71250a9` (`696/1,044` core rows, `288/432` held-out rows; on AMD held-out, 6 KLU, 5 `faer`, and 4 UMFPACK passing rows used 1 refactor iteration). On both Intel Xeon 8581C corpora (116-matrix and 48-matrix held-out, measured on commit `71250a9`; re-verification pending on the new commit), all 5 solvers ran in a single session under an equal 60 s timeout / 3v3 refactor protocol across all passing rows. Existing refactor timings in these CSVs reuse unchanged numerical values (`mat.values`), and `src/bin/bench_cli.rs` keeps and verifies initial and post-refactor solutions distinctly without overwriting. MKL PARDISO uses `iparm[7] = 2` (2-step iterative refinement cap) whereas `native-lu` defaults to up to 5 classical IR iterations plus GMRES-IR fallback (targeting `ir_tol = 1e-12` and returning `NumericalBreakdown` if backward error exceeds the `1e-4` failure floor). Structurally singular matrices are rejected via exact bipartite matching, numerically singular detection is tolerance-based (matching standard direct solvers such as SuperLU/SciPy), and subnormal entries (`< f64::MIN_POSITIVE`, e.g., `[1e-310]`) are treated as below the normal-range floor and rejected as singular. Single-threaded (`1T`) solves are bit-identical across runs; `8T` solves exhibit normal floating-point rounding-level non-determinism in parallel reductions while staying GOLD (`<= 1e-12`). Both AMD corpora include the updated `pre2` timings (`pre2` FP64 8T solve `45.6 ms`, FP32-IR cleanly falls back to FP64 GOLD). For `--precision fp32`, `native-lu` records the actual precision used (`fp32` vs `fp64_fallback`) in `LuStats::precision_used`, CLI JSON (`"precision_used"`), and the CSV `precision` column.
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
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 1024x1024x256 | 5.170 | 4.841 | 103.85 | 110.90 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x512 | 42.794 | 39.295 | 100.36 | 109.30 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 1 | 2048x2048x2048 | 172.796 | 165.687 | 99.42 | 103.69 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 1024x1024x256 | 1.721 | 1.698 | 311.92 | 316.15 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x512 | 6.416 | 5.909 | 669.38 | 726.83 |
| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | 8 | 2048x2048x2048 | 26.658 | 26.278 | 644.45 | 653.78 |

## 1. Overall Reliability, Accuracy, and 5-Phase Geometric Means

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32 factorization + FP64 GMRES-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. GOLD (`<= 1e-12`) and PASS (`<= 1e-10`) measure **normwise backward stability** (externally verified in Python float64), not forward error on severely ill-conditioned matrices such as `shyy161`/`shyy41` (for example, `shyy161` attains `berr = 1.15e-20` with a huge condition number and large forward error).

| Solver | PASS | GOLD (<=1e-12) | Timeout / Fail | Med berr | Max berr | Analyze (ms) | Factor (ms) | Refactor (ms) | Solve (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.52e-16` | `4.98e-13` | 33.94 | 9.57 | 6.44 | 1.47 | 48.05 |
| native-lu 8T (FP32-IR, opt-in; 67 fp32 + 46 fp64_fallback) | 113/116 | 113/116 | 1 / 3 | `7.32e-16` | `8.23e-13` | 33.66 | 12.49 | 5.12 | 2.32 | 52.12 |
| native-lu 1T (FP64) | 113/116 | 113/116 | 1 / 3 | `1.63e-16` | `6.01e-13` | 49.84 | 21.44 | 14.81 | 2.20 | 79.34 |
| MKL PARDISO 8T (AVX2 on AMD) | 104/116 | 102/116 | 1 / 12 | `9.15e-17` | `3.82e-12` | 55.96 | 18.67 | 13.28 | 4.41 | 90.29 |
| UMFPACK 1T | 105/116 | 105/116 | 9 / 11 | `8.97e-17` | `7.40e-16` | 21.27 | 78.40 | 75.97 | 8.99 | 123.24 |
| KLU 1T | 81/116 | 70/116 | 24 / 35 | `6.56e-16` | `7.77e-11` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 |
| faer 0.24.4 8T | 97/116 | 97/116 | 14 / 19 | `1.03e-16` | `1.07e-14` | 28.61 | 115.45 | 90.14 | 2.41 | 166.08 |
| SciPy/SuperLU 1T | 96/116 | 96/116 | 18 / 20 | `1.27e-16` | `4.59e-14` | - | 139.50 | - | 2.82 | 143.78 |
| cuDSS (RTX 3070) | 105/116 | 105/116 | 0 / 11 | `8.73e-17` | `1.00e-12` | 191.11 | 16.94 | 12.72 | 3.84 | 230.09 |

## 2. Paired Head-to-Head 5-Phase Geometric Mean Speedups (Overall and Large/Hard)

Speedup = `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Large/Hard subset comprises 54 matrices with `n >= 50,000` or `mkl_factor_ms >= 50 ms`. All MKL PARDISO 8T ratios reflect Zen 5 AVX-512 vs MKL AVX2 dispatch on AMD. Across the 102 common PASS matrices vs MKL on AMD, Total speedup is `2.08x` geometric mean, `1.69x` median, and `1.99x` summed wall time (`18.19s` vs `36.12s`), while summed Solve time is `3.50x` (`0.53s` vs `1.87s`).

### 2a. Full Corpus (116 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 113 | 0.99x | 1.30x (76/113) | 0.79x (22/113) | 1.58x | 1.08x (78/113) |
| native-lu 1T (FP64) | 113 | 1.47x | 2.24x (99/113) | 2.30x (95/113) | 1.50x | 1.65x (102/113) |
| MKL PARDISO 8T (AVX2 on AMD) | 102 | 1.83x | 2.11x (86/102) | 2.23x (89/102) | 3.20x | 2.08x (92/102) |
| UMFPACK 1T | 105 | 0.73x | 9.92x (105/105) | 14.46x (105/105) | 7.23x | 3.06x (95/105) |
| KLU 1T | 81 | 0.37x | 8.44x (70/81) | 12.56x (79/81) | 2.24x | 2.26x (51/81) |
| faer 0.24.4 8T | 97 | 1.15x | 17.81x (97/97) | 21.20x (97/97) | 2.28x | 4.89x (88/97) |
| SciPy/SuperLU 1T | 96 | - | 22.20x (96/96) | - (0/0) | 2.75x | 4.35x (85/96) |
| cuDSS (RTX 3070) | 102 | 5.99x | 1.75x (83/102) | 1.95x (87/102) | 2.58x | 4.92x (102/102) |

### 2b. Large / Hard Subset (54 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 53 | 0.99x | 1.34x (36/53) | 0.81x (11/53) | 1.86x | 1.12x (40/53) |
| native-lu 1T (FP64) | 53 | 1.65x | 2.81x (51/53) | 2.78x (50/53) | 1.79x | 1.94x (53/53) |
| MKL PARDISO 8T (AVX2 on AMD) | 47 | 1.71x | 2.71x (45/47) | 2.56x (44/47) | 3.45x | 2.12x (45/47) |
| UMFPACK 1T | 45 | 1.14x | 14.40x (45/45) | 18.69x (45/45) | 9.09x | 5.28x (44/45) |
| KLU 1T | 27 | 0.46x | 15.35x (26/27) | 21.03x (27/27) | 3.03x | 3.30x (20/27) |
| faer 0.24.4 8T | 37 | 1.38x | 28.94x (37/37) | 31.05x (37/37) | 3.48x | 7.69x (36/37) |
| SciPy/SuperLU 1T | 36 | - | 39.64x (36/36) | - (0/0) | 3.32x | 8.25x (35/36) |
| cuDSS (RTX 3070) | 47 | 5.10x | 1.47x (37/47) | 1.61x (40/47) | 1.39x | 4.06x (47/47) |

## 3. Domain Breakdown (5-Phase Speedups vs MKL PARDISO 8T and GeoMean Total)

| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL 8T Ana | vs MKL 8T Fac | vs MKL 8T Ref | vs MKL 8T Slv | vs MKL 8T Tot (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CFD | 26 | 41.01 | 44.16 | 1.35x | 1.43x | 1.96x | 2.21x | 1.45x (19/22) |
| Circuits (SPICE) | 30 | 38.84 | 42.78 | 2.09x | 1.92x | 2.08x | 3.47x | 2.18x (27/29) |
| Semiconductor TCAD | 17 | 124.95 | 136.43 | 1.46x | 2.17x | 1.74x | 3.66x | 1.94x (15/16) |
| Chemical Process | 22 | 32.23 | 33.54 | 2.03x | 2.47x | 2.24x | 3.60x | 2.41x (15/17) |
| Power / EM / Struct | 21 | 55.92 | 62.39 | 2.37x | 3.31x | 3.60x | 3.48x | 2.77x (16/18) |

On the 24 common PASS circuits vs KLU 1T (`benches/results_116_v10.csv`), `native_lu_8t` achieves **1.15x geomean Total** (`8/24` wins, median `0.78x`) / **1.53x Solve / 3.72x Factor / 5.95x Refactor** (`0.40x` Analyze); on the 9 common PASS held-out circuits, `native_lu_8t` vs KLU is `0.95x` geomean Total (`3/9` wins, median `0.72x`).

## 4. Intel Xeon Platinum 8581C Verification (MKL AVX-512, Core 116 + Held-Out 48, Commit `71250a9`)

To separate algorithmic behavior from Intel MKL's AVX2 dispatch on AMD, both the 116-matrix core corpus and the 48-matrix file-disjoint unseen held-out corpus were benchmarked on an Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, Ubuntu 24.04 LTS, `rustc 1.101.0`, Intel oneMKL 2026.3 with AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at 644.5-669.4 GFLOP/s median / 726.8 GFLOP/s peak 8T DGEMM) on commit `71250a9` (**Intel Xeon re-verification is pending on the new commit**). All 5 solvers (`native_lu_1t`, `native_lu_8t`, `native_lu_8t_fp32`, `mkl_pardiso_8t` `iparm[23]=0`, and `mkl_pardiso_8t_ip24_10` `iparm[23]=10`) ran in a single session under an equal 60 s timeout / 3v3 refactor protocol (1 warmup, equal timed repeats, equal 3 timed refactor iterations across all passing rows). On Core 116, summed Solve time vs MKL `iparm[23]=0` was `0.90x` (`1.28s` vs `1.15s`) due to the `pre2` outlier (prior to the new commit). Raw artifacts live in `benches/intel_xeon_8581c/`.

| Corpus & Comparison (`native_lu_8t` vs Baseline) | `native-lu` GOLD | Baseline PASS (GOLD) | Common PASS | Analyze | Factor | Refactor | Solve | Total (GM / Med / Wins) | Summed Wall Time (native vs base) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Core 116 vs MKL `iparm[23]=0` | 113/116 | 104/116 (102) | 102 | 1.31x | 1.14x | 1.16x | 1.28x | 1.26x / 1.07x (61/102) | 28.07s vs 25.19s (0.90x) |
| Core 116 Large/Hard (`n=51`) vs MKL `iparm[23]=0` | 50/51 | 44/51 | 44 | 0.98x | 1.08x | 1.08x | 1.26x | 0.99x / 0.96x (21/44) | 25.70s vs 22.73s (0.88x) |
| Core 116 vs MKL `iparm[23]=10` | 113/116 | 91/116 (91) | 91 | 1.30x | 0.93x | 0.91x | 1.61x | 1.28x / 1.07x (50/91) | 21.90s vs 20.52s (0.94x) |
| Core 116 Large/Hard vs MKL `iparm[23]=10` | 50/51 | 41/51 | 41 | 0.97x | 0.83x | 0.81x | 1.57x | 0.99x / 0.96x (17/41) | 19.94s vs 18.45s (0.93x) |
| Held-Out 48 vs MKL `iparm[23]=0` | 46/48 | 45/48 (42) | 43 | 1.42x | 1.03x | 1.03x | 1.19x | 1.32x / 1.07x (25/43) | 15.64s vs 14.73s (0.94x) |
| Held-Out 48 Large/Hard (`n=21`) vs MKL `iparm[23]=0` | 21/21 | 19/21 | 19 | 1.06x | 1.20x | 1.20x | 1.24x | 1.07x / 0.96x (9/19) | 14.67s vs 13.75s (0.94x) |
| Held-Out 48 vs MKL `iparm[23]=10` | 46/48 | 38/48 (38) | 38 | 1.44x | 0.76x | 0.74x | 1.53x | 1.32x / 1.04x (23/38) | 15.52s vs 15.00s (0.97x) |
| Held-Out 48 Large/Hard vs MKL `iparm[23]=10` | 21/21 | 19/21 | 19 | 1.06x | 0.91x | 0.93x | 1.69x | 1.07x / 1.01x (10/19) | 14.67s vs 14.21s (0.97x) |

## 5. Unseen Held-Out 48-Matrix SuiteSparse Unsymmetric Corpus (File-Disjoint by Name and Hash)

To guard against corpus overfitting, 48 genuinely unseen real square unsymmetric SuiteSparse matrices (`benches/manifest_heldout_unsym.json`, file-disjoint by name and file hash from `benches/manifest_unsym_100.json`; 8 matrices share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.99x` AMD and `1.31x` Intel; spanning CFD, circuits, semiconductor TCAD, chemical engineering, economics/optimization, and power/EM/structural, `n = 1,048` to `321,821`) were benchmarked on AMD Ryzen 7 9800X3D (`quiet_verified=true`, `benches/results_heldout_v10.csv`, `benches/bench_env_heldout_v10.json`) with an equal 60 s timeout across all 9 solvers (1 warmup, 3 repeats / 1 for large, 3 timed refactors on `native-lu`/MKL while 6 KLU, 5 `faer`, and 4 UMFPACK passing rows used 1 refactor iteration; including both default MKL `iparm[23]=0` and two-level parallel MKL `iparm[23]=10`). Across the 42 common PASS matrices vs MKL `iparm[23]=0`, `native_lu_8t` achieves `1.92x` geomean Total (`1.82x` median, `38/42` wins, `1.29x` summed wall time at `10.83s` vs `13.96s`).

Two matrices (`bips07_1998` [numerically singular], `bips07_2476` [structurally singular]) are genuinely singular and cleanly rejected by `native-lu`, KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10` (while default MKL `iparm[23]=0` perturbs the zero pivot). On all 46 nonsingular matrices, `native_lu_8t` and `native_lu_8t_fp32` (`27` `fp32`, `19` `fp64_fallback`; `19/23` Large/Hard true `fp32`) both achieve **46/46 (100%) GOLD** (`med berr = 1.39e-16` FP64, `3.39e-16` FP32-IR, 0 timeouts).

### 5a. Paired Head-to-Head (`native_lu_8t` vs All Baselines, 48 Unseen Matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 8T (FP32-IR, opt-in) | 46 | 0.98x | 1.11x | 0.79x | 1.68x | 1.06x (25/46) |
| native-lu 1T (FP64) | 46 | 1.33x | 2.04x | 2.03x | 1.37x | 1.56x (37/46) |
| MKL PARDISO 8T (`iparm[23]=0`, AVX2) | 42 | 1.81x | 1.64x | 1.86x | 3.11x | 1.92x (38/42) |
| MKL PARDISO 8T (`iparm[23]=10`, AVX2) | 38 | 1.80x | 1.36x | 1.37x | 2.97x | 1.91x (35/38) |
| UMFPACK 1T | 44 | 0.85x | 7.46x | 10.23x | 5.35x | 3.19x (37/44) |
| KLU 1T | 37 | 0.31x | 7.36x | 10.65x | 1.69x | 2.41x (20/37) |
| faer 0.24.4 8T | 41 | 1.03x | 8.81x | 9.50x | 1.45x | 3.45x (33/41) |
| SciPy/SuperLU 1T | 39 | - | 21.50x | - | 2.41x | 5.14x (30/39) |

### 5b. Held-Out Large / Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50 ms`, 23 matrices)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
|---|---:|---:|---:|---:|---:|---:|
| native-lu 1T (FP64) | 23 | 1.45x | 2.91x | 2.81x | 1.70x | 1.91x (23/23) |
| MKL PARDISO 8T (`iparm[23]=0`) | 21 | 1.35x | 1.95x | 2.21x | 2.52x | 1.63x (18/21) |
| MKL PARDISO 8T (`iparm[23]=10`) | 21 | 1.27x | 1.46x | 1.62x | 2.74x | 1.49x (18/21) |
| KLU 1T | 15 | 0.33x | 19.65x | 26.44x | 2.07x | 5.03x (10/15) |
| UMFPACK 1T | 21 | 1.67x | 11.39x | 13.81x | 7.07x | 6.13x (21/21) |
| faer 0.24.4 8T | 18 | 1.44x | 16.19x | 17.11x | 2.64x | 6.57x (18/18) |
| SciPy/SuperLU 1T | 16 | - | 80.09x | - | 3.37x | 17.73x (16/16) |

### 5c. Held-Out Domain Breakdown (`native_lu_8t` vs `mkl_pardiso_8t`)

| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL Ana | vs MKL Fac | vs MKL Ref | vs MKL Slv | vs MKL Tot (Wins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CFD | 8 | 41.75 | 50.39 | 1.76x | 1.77x | 2.24x | 2.89x | 1.91x (8/8) |
| Chemical Process | 7 | 10.28 | 10.13 | 2.31x | 1.16x | 1.25x | 4.35x | 2.11x (5/6) |
| Circuits (SPICE) | 10 | 31.62 | 34.04 | 1.79x | 1.09x | 1.44x | 2.31x | 1.67x (9/10) |
| Economic / Opt | 6 | 182.38 | 169.76 | 1.39x | 2.20x | 2.19x | 2.17x | 1.72x (3/3) |
| Power / EM / Struct | 10 | 23.39 | 26.01 | 2.70x | 3.41x | 3.60x | 5.18x | 3.11x (8/8) |
| Semiconductor TCAD | 7 | 281.32 | 287.09 | 1.09x | 1.39x | 1.33x | 2.54x | 1.32x (5/7) |

