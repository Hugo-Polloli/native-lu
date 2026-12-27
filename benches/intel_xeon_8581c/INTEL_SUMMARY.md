# Intel Xeon AVX-512 Verification Report: `native-lu 1.0.0` vs Intel oneMKL PARDISO 2026.3

## 1. Test Environment

- **OS**: Ubuntu 24.04 LTS
- **CPU**: `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz` (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, 60 GB RAM)
- **AVX-512 ISA Flags (FP64-relevant)**: `avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq`
- **Compilers / Runtime**: `rustc 1.101.0 (4fe83d837 2026-12-22)` (`RUSTFLAGS="-C target-cpu=native" cargo build --release --offline`), Intel oneMKL `2026.3-Product Build 20261215` (`libmkl_rt.so.3`)
- **Benchmark Protocol (Equal 60 s Timeout / 3v3 Refactor Protocol)**: Equal **60 s** per-matrix timeout across all 5 solvers, **1 warmup**, equal timed repeats (`3` for small/medium, `1` for large), equal **`3` timed refactor iterations** across all passing rows for both `native-lu` and MKL PARDISO, externally verified float64 normwise backward error (`GOLD <= 1e-12`, `PASS <= 1e-10`; measures normwise backward stability, not forward error on severely ill-conditioned matrices like `shyy161`/`shyy41`, e.g., `shyy161` has `berr = 1.15e-20` with huge condition number and forward error).
- **Solvers**: `native_lu_1t` (FP64), `native_lu_8t` (FP64), `native_lu_8t_fp32` (opt-in FP32 factorization + FP64 GMRES-IR), `mkl_pardiso_8t` (`mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` IR cap vs `native-lu`'s 5 classical IR + GMRES-IR targeting `ir_tol = 1e-12` with `1e-4` failure floor, `iparm[9] = 13`, `iparm[10] = 1`, `iparm[12] = 1`, `iparm[23] = 0`, `iparm[34] = 1`, `MKL_DYNAMIC=FALSE`), and `mkl_pardiso_8t_ip24_10` (same with two-level parallel factorization `iparm[23] = 10`).

---

## 2. AVX-512 DGEMM Dispatch Verified via `MKL_VERBOSE=1` & DGEMM GFLOP/s

Raw `MKL_VERBOSE=1` output (`benches/intel_xeon_8581c/mkl_verbose.txt`) confirms Intel oneMKL dispatches 512-bit AVX-512 FP64 DGEMM kernels on Xeon 8581C (note that Intel AMX is INT8/BF16-only and has no FP64 instructions).

| Threads | Shape (M x N x K) | Intel Xeon 8581C MKL Median (GFLOP/s) | Intel Xeon 8581C MKL Best (GFLOP/s) | AMD 9800X3D MKL AVX2 Median (GFLOP/s) | Intel vs AMD MKL Gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1024 x 1024 x 256 | 103.85 | 110.90 | 74.73 | +39.0% |
| 1 | 2048 x 2048 x 512 | 100.36 | 109.30 | 77.16 | +30.1% |
| 1 | 2048 x 2048 x 2048 | 99.42 | 103.69 | 76.47 | +30.0% |
| 8 | 1024 x 1024 x 256 | 311.92 | 316.15 | 538.97 | -42.1% |
| 8 | 2048 x 2048 x 512 | 669.38 | 726.83 | 486.86 | +37.5% |
| 8 | 2048 x 2048 x 2048 | 644.45 | 653.78 | 519.75 | +24.0% |

Intel oneMKL runs full 512-bit AVX-512 on Xeon 8581C, delivering **+24.0% to +37.5% higher 8T DGEMM throughput** on `2048x2048` shapes and **+30.0% to +39.0% higher 1T DGEMM throughput** than on AMD Zen 5 where MKL dispatches AVX2 kernels.

---

## 3. Core 116-Matrix Unsymmetric Corpus (`lu_116_intel.csv`, 60 s timeout, equal 3 refactor repeats)

On Intel Xeon 8581C against AVX-512 MKL PARDISO (dispatch verified via `MKL_VERBOSE=1`), default FP64 `native_lu_8t` achieves **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices, `med berr = 1.63e-16`), compared to **104/116 PASS (102/116 GOLD)** for default MKL `iparm[23]=0` and **91/116 PASS (91/116 GOLD, 25 failures)** for two-level parallel MKL `iparm[23]=10`. Note: sealed `pre2` timings predate the `1e-6` delayed-pivot floor fix (which cut `pre2` 8T solve ~10x).

Across the 102 common PASS matrices vs `mkl_pardiso_8t`, `native_lu_8t` leads in every phase by geometric mean: **1.26x Total** (median **1.07x**, **61/102** head-to-head Total wins), **1.31x Analyze** (`60/102`), **1.14x Factor** (`60/102`), **1.16x Refactor** (`59/102`), and **1.28x Solve** (**`77/102`** wins, median `1.31x`; summed Solve time is `0.90x` at `1.28s vs 1.15s` due to the `pre2` outlier). MKL retains a small edge in summed wall time (`28.07s` for `native-lu` vs `25.19s` for MKL, `0.90x`) due to a few heavy TCAD and circuit matrices, while Large/Hard Total is essentially tied (`0.99x` geomean, `0.96x` median, `21/44` wins, `1.08x` Factor, `1.08x` Refactor, **`1.26x` Solve** with `33/44` wins). Against MKL `iparm[23]=10` (`n=91` common PASS), `native_lu_8t` leads **1.28x Total** (`50/91` wins, median `1.07x`, summed `21.90s vs 20.52s` = `0.94x`) and **1.61x Solve** (`84/91` wins), while MKL `iparm[23]=10` is faster in Factor (`0.93x`) and Refactor (`0.91x`) on the 91 matrices where it does not fail with `pardiso_error_-15`.

| Solver | PASS | GOLD (<=1e-12) | FAIL / TO | Med berr | GM Analyze (ms) | GM Factor (ms) | GM Refactor (ms) | GM Solve (ms) | GM Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **113/116** | **113/116** | 3 | 1.63e-16 | 46.82 | 12.90 | 10.70 | 2.67 | 67.94 |
| `native_lu_8t_fp32` | 112/116 | 112/116 | 4 | 2.69e-16 | 45.52 | 17.85 | **8.66** | 4.02 | 73.39 |
| `native_lu_1t` | **113/116** | **113/116** | 3 | 1.65e-16 | 69.35 | 30.80 | 26.69 | 4.24 | 116.85 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 104/116 | 102/116 | 12 | 1.01e-16 | 55.02 | 13.91 | 11.61 | 3.27 | 78.01 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 91/116 | 91/116 | 25 | 8.73e-17 | 54.69 | 11.37 | 9.22 | 4.11 | 79.11 |

**Pairwise Speedup (`native_lu_8t` vs Baseline, >1.0x = `native_lu_8t` faster)**:

| Comparison / Subset | Common PASS | Analyze | Factor | Refactor | Solve | Total (GM / Med) | Total Wins | Summed Wall Time (native vs base) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vs `mkl_pardiso_8t` (All 116) | 102 | **1.31x** | **1.14x** | **1.16x** | **1.28x** | **1.26x** / **1.07x** | **61/102** | 28.07s vs 25.19s (0.90x) |
| vs `mkl_pardiso_8t` (Large/Hard, 51 mats) | 44 | 0.98x | **1.08x** | **1.08x** | **1.26x** | 0.99x / 0.96x | 21/44 | 25.70s vs 22.73s (0.88x) |
| vs `mkl_pardiso_8t_ip24_10` (All 116) | 91 | **1.30x** | 0.93x | 0.91x | **1.61x** | **1.28x** / **1.07x** | **50/91** | 21.90s vs 20.52s (0.94x) |
| vs `mkl_pardiso_8t_ip24_10` (Large/Hard) | 41 | 0.97x | 0.83x | 0.81x | **1.57x** | 0.99x / 0.96x | 17/41 | 19.94s vs 18.45s (0.93x) |
| vs `native_lu_1t` (8T scaling, All 116) | 113 | **1.48x** | **2.39x** | **2.49x** | **1.59x** | **1.72x** / **1.76x** | 97/113 | 33.41s vs 89.62s (2.68x) |
| vs `native_lu_8t_fp32` (All 116) | 112 | 1.00x | **1.45x** | 0.85x | **1.57x** | **1.12x** / **1.07x** | 88/112 | 29.27s vs 35.76s (1.22x) |

**Domain Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfd` | 26 | 25/26 | 22/26 | 22 | 1.16x | 1.06x | 1.03x | 1.17x | **1.13x** (11/22) |
| `chem` | 22 | 22/22 | 17/22 | 17 | 1.77x | 1.14x | 1.20x | 1.15x | **1.62x** (12/17) |
| `circuits` | 30 | 30/30 | 29/30 | 29 | 1.56x | 1.18x | 1.29x | 1.49x | **1.46x** (22/29) |
| `power_em_struct` | 21 | 19/21 | 20/21 | 18 | 1.16x | 1.47x | 1.47x | 1.47x | **1.23x** (10/18) |
| `tcad` | 17 | 17/17 | 16/17 | 16 | 0.93x | 0.89x | 0.82x | 1.04x | 0.90x (6/16) |

**Size-Tier Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Size Tier | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Total (Wins) | Factor | Refactor | Solve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 42 | 42/42 | 38/42 | 38 | **1.85x** (33/38) | **1.31x** | **1.40x** | **1.45x** |
| `medium` | 43 | 41/43 | 38/43 | 36 | **1.01x** (14/36) | **1.01x** | 0.96x | 1.00x |
| `large` | 31 | 30/31 | 28/31 | 28 | **1.01x** (14/28) | **1.11x** | **1.14x** | **1.48x** |

- **Non-PASS breakdown (116-matrix corpus)**:
  - `native_lu_8t` & `native_lu_1t` (3): 2 structurally singular (`bips07_3078`, `bauru5727`), 1 timeout (`cage12` at 60 s). **0 accuracy failures** on solved matrices (113/113 solved achieved GOLD `<= 1e-12`).
  - `native_lu_8t_fp32` (4): same 3 plus `pre2` (memory-budget error: FP32 front `4,062.3 MiB` exceeds budget).
  - `mkl_pardiso_8t` (12): 1 timeout (`cage12` at 60 s), **11 backward-error FAILs** (`hydr1` 5.35e-9, `Hamrle2` 8.81e-5, `goodwin` 3.57e-8, `sinc15` 1.71e-8, `rim` 1.54e-9, `mark3jac060` 4.07e-10, `av41092` 6.78e-4, `mark3jac120` 8.97e-9, `lhr71` 1.79e-10, `shyy161` 2.81e-8, `mac_econ_fwd500` 4.53e-7).
  - `mkl_pardiso_8t_ip24_10` (25): 1 timeout (`cage12`), **24 `pardiso_error_-15` failures**.

---

## 4. Unseen Held-Out 48-Matrix Corpus (`lu_heldout48_intel.csv`, file-disjoint by name and hash, equal 60 s timeout / 3v3 refactor protocol)

On the brand-new 48-matrix unseen SuiteSparse corpus (`benches/manifest_heldout_unsym.json`, file-disjoint by name and file hash from the 116-matrix corpus; 8 matrices share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Intel Total essentially unchanged at `1.31x`), both `native_lu_8t` (FP64) and `native_lu_8t_fp32` (FP32-IR) achieve **46/46 (100%) GOLD** on all 46 nonsingular matrices (`med berr = 1.46e-16` FP64, `2.50e-16` FP32-IR; 0 timeouts), cleanly rejecting the 2 genuinely singular Brazilian power matrices (`bips07_1998` [numerically singular, zero pivot in `2x2` dense block] and `bips07_2476` [structurally singular, rank `16,860 < 16,861`]). Default MKL `iparm[23]=0` gets 45/48 PASS (42/48 GOLD, 3 backward-error FAILs on `mark3jac040`, `mark3jac100`, `mark3jac140`, plus perturbs the 2 singular matrices); MKL `iparm[23]=10` gets 38/48 PASS (10 `pardiso_error_-15` failures).

Across the 43 common PASS matrices vs `mkl_pardiso_8t`, `native_lu_8t` leads in every phase: **1.32x Total** (median **1.07x**, **25/43** wins, summed `15.64s vs 14.73s` = `0.94x`), **1.42x Analyze**, **1.03x Factor**, **1.03x Refactor**, and **1.19x Solve** (`31/43` wins, summed `0.48s vs 0.65s` = `1.37x`). On the unseen Large/Hard subset (`n=19` common PASS), `native_lu_8t` leads every phase: **1.07x Total** (`9/19` wins, median `0.96x`, summed `14.67s vs 13.75s` = `0.94x`), **1.06x Analyze**, **1.20x Factor**, **1.20x Refactor**, and **1.24x Solve** (`16/19` wins, summed `1.42x`). Against MKL `iparm[23]=10` (`n=38` common PASS), `native_lu_8t` leads **1.32x Total** (`23/38` wins, median `1.04x`, summed `15.52s vs 15.00s` = `0.97x`), **1.44x Analyze**, and **1.53x Solve** (`33/38` wins, summed `1.88x`), while MKL `iparm[23]=10` leads Factor (`0.76x`) and Refactor (`0.74x`).

| Solver | PASS | GOLD (<=1e-12) | FAIL / TO | Med berr | GM Analyze (ms) | GM Factor (ms) | GM Refactor (ms) | GM Solve (ms) | GM Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **46/48** | **46/48** | 2 | 1.46e-16 | 40.16 | 16.69 | 14.41 | **2.86** | **65.51** |
| `native_lu_8t_fp32` | **46/48** | **46/48** | 2 | 2.50e-16 | 40.66 | 21.16 | **12.23** | 4.80 | 75.41 |
| `native_lu_1t` | **46/48** | **46/48** | 2 | 1.56e-16 | 55.25 | 36.65 | 33.09 | 4.46 | 109.69 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 45/48 | 42/48 | 3 | 8.73e-17 | 49.48 | 15.04 | 12.82 | 3.09 | 75.55 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | 10 | 6.91e-17 | 57.71 | 14.43 | 12.08 | 4.82 | 90.83 |

**Pairwise Speedup (`native_lu_8t` vs Baseline, >1.0x = `native_lu_8t` faster)**:

| Comparison / Subset | Common PASS | Analyze | Factor | Refactor | Solve | Total (GM / Med) | Total Wins | Summed Wall Time (native vs base) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vs `mkl_pardiso_8t` (All 48) | 43 | **1.42x** | **1.03x** | **1.03x** | **1.19x** | **1.32x** / **1.07x** | **25/43** | 15.64s vs 14.73s (0.94x) |
| vs `mkl_pardiso_8t` (Large/Hard, 21 mats) | 19 | **1.06x** | **1.20x** | **1.20x** | **1.24x** | **1.07x** / 0.96x | 9/19 | 14.67s vs 13.75s (0.94x) |
| vs `mkl_pardiso_8t_ip24_10` (All 48) | 38 | **1.44x** | 0.76x | 0.74x | **1.53x** | **1.32x** / **1.04x** | **23/38** | 15.52s vs 15.00s (0.97x) |
| vs `mkl_pardiso_8t_ip24_10` (Large/Hard) | 19 | **1.06x** | 0.91x | 0.93x | **1.69x** | **1.07x** / **1.01x** | **10/19** | 14.67s vs 14.21s (0.97x) |
| vs `native_lu_1t` (8T scaling, All 48) | 46 | **1.38x** | **2.20x** | **2.30x** | **1.56x** | **1.67x** / **1.59x** | 40/46 | 16.29s vs 48.22s (2.96x) |
| vs `native_lu_8t_fp32` (All 48) | 46 | 1.01x | **1.27x** | 0.85x | **1.68x** | **1.15x** / **1.06x** | 34/46 | 16.29s vs 23.76s (1.46x) |

**Domain Breakdown (48-matrix unseen held-out corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfd` | 8 | 8/8 | 8/8 | 8 | 1.38x | 1.11x | 1.06x | 1.18x | **1.31x** (5/8) |
| `chem` | 7 | 7/7 | 7/7 | 7 | 1.91x | 0.79x | 0.79x | 1.14x | **1.63x** (6/7) |
| `circuits` | 10 | 10/10 | 10/10 | 10 | 1.61x | 1.02x | 1.06x | 1.46x | **1.47x** (7/10) |
| `econ_opt` | 6 | 6/6 | 3/6 | 3 | 1.04x | 1.05x | 1.02x | 0.47x | **1.02x** (2/3) |
| `power_em_struct` | 10 | 8/10 | 10/10 | 8 | 1.47x | 1.69x | 1.76x | 1.34x | **1.55x** (4/8) |
| `tcad` | 7 | 7/7 | 7/7 | 7 | 1.00x | 0.71x | 0.68x | 1.24x | 0.86x (1/7) |

---

## 5. Saved Artifacts

All raw files in `benches/intel_xeon_8581c/`:
- `lscpu.txt`
- `mkl_dgemm_intel.json`, `mkl_verbose.txt`
- `lu_116_intel.csv`, `lu_116_intel.md`
- `lu_heldout48_intel.csv`, `lu_heldout48_intel.md`
