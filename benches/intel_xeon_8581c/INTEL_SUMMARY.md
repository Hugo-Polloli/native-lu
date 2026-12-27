# Intel Xeon AVX-512 Verification Report: `native-lu 1.0.0` vs Intel oneMKL PARDISO 2026.3

## 1. Test Environment

- **Commit / Version**: `native-lu 1.0.0` at frozen commit `2f5ce6b` (`benches/intel_xeon_8581c/bench_env_intel.json`)
- **Host / OS**: GCP `c4-standard-16` (`us-central1-a`, image family `dl-labs-bench`), Ubuntu 24.04 LTS (`Linux 7.0.0-1022-gcp`)
- **CPU**: `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz` (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, 60 GB RAM)
- **AVX-512 ISA Flags (FP64-relevant)**: `avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq`
- **Compilers / Runtime**: `rustc 1.101.0 (4fe83d837 2026-12-22)` (`RUSTFLAGS="-C target-cpu=native" cargo build --release --offline`), Intel oneMKL `2026.3-Product Build 20261215` (`libmkl_rt.so.3`)
- **Benchmark Protocol (Same-Session Interleaved, Equal 60 s Timeout, Strict 3v3 Refactors)**: All 5 solvers ran interleaved per matrix in a single session with equal **60 s** per-matrix timeout, **1 warmup**, equal timed repeats (`3` for small/medium, `1` for large, `adaptive_sec = 999`), and strict **`3` timed refactor iterations** across all passing rows for all 5 solvers (`0` exceptions on Core 116 and `0` exceptions on Validation 48). Backward error is externally verified in Python float64 (`GOLD <= 1e-12`, `PASS <= 1e-10`; measures normwise backward stability, not forward error on severely ill-conditioned matrices such as `shyy161`/`shyy41`).
- **Solvers**: `native_lu_1t` (FP64), `native_lu_8t` (FP64), `native_lu_8t_fp32` (opt-in FP32 factorization + FP64 GMRES-IR), `mkl_pardiso_8t` (`mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` IR cap vs `native-lu`'s 5 classical IR + GMRES-IR targeting `ir_tol = 1e-12` with `1e-4` failure floor, `iparm[9] = 13`, `iparm[10] = 1`, `iparm[12] = 1`, `iparm[23] = 0`, `iparm[34] = 1`, `MKL_DYNAMIC=FALSE`), and `mkl_pardiso_8t_ip24_10` (same with two-level parallel factorization `iparm[23] = 10`).
- **North-Star Metrics**: For each comparison (`baseline / native_lu_8t`, `> 1.00x` = `native_lu_8t` faster), we report both **Cold `A + F + S`** and **Reuse `T10 = A + F + S + 10 * (R + S)`**, each with geometric mean speedup **`G`**, summed wall-time speedup **`W`**, and North-Star **`min(G, W)`**.

---

## 2. AVX-512 DGEMM Dispatch Verified via `MKL_VERBOSE=1` & DGEMM GFLOP/s

Raw `MKL_VERBOSE=1` output (`benches/intel_xeon_8581c/mkl_verbose.txt`) confirms Intel oneMKL dispatches 512-bit AVX-512 FP64 DGEMM kernels on Xeon 8581C (with AMX INT8/BF16 capability reported in the MKL header; AMX has no FP64 instructions).

| Threads | Shape (M x N x K) | Intel Xeon 8581C MKL Median (GFLOP/s) | Intel Xeon 8581C MKL Best (GFLOP/s) | AMD 9800X3D MKL AVX2 Median (GFLOP/s) | Intel vs AMD MKL Gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1024 x 1024 x 256 | 86.52 | 101.44 | 74.73 | +15.8% |
| 1 | 2048 x 2048 x 512 | 86.45 | 89.34 | 77.16 | +12.0% |
| 1 | 2048 x 2048 x 2048 | 86.77 | 87.43 | 76.47 | +13.5% |
| 8 | 1024 x 1024 x 256 | 532.97 | 553.26 | 538.97 | -1.1% |
| 8 | 2048 x 2048 x 512 | 619.60 | 636.64 | 486.86 | +27.3% |
| 8 | 2048 x 2048 x 2048 | 614.15 | 627.29 | 519.75 | +18.2% |

Intel oneMKL runs full 512-bit AVX-512 on Xeon 8581C, delivering **+18.2% to +27.3% higher 8T DGEMM throughput** on `2048x2048` shapes and **+12.0% to +15.8% higher 1T DGEMM throughput** than on AMD Zen 5 where MKL dispatches AVX2 kernels.

---

## 3. Core 116-Matrix Unsymmetric Corpus (`lu_116_intel.csv`, 60 s timeout, strict 3v3 refactors)

On Intel Xeon 8581C against AVX-512 MKL PARDISO (dispatch verified via `MKL_VERBOSE=1`), default FP64 `native_lu_8t`, `native_lu_1t`, and opt-in `native_lu_8t_fp32` (`40` `fp32` + `73` `fp64_fallback`) all achieve **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices, `med berr = 1.74e-16` FP64, `2.39e-16` FP32-IR), compared to **104/116 PASS (102/116 GOLD)** for default MKL `iparm[23]=0` and **91/116 PASS (91/116 GOLD, 25 failures)** for two-level parallel MKL `iparm[23]=10`. On `pre2`, `native_lu_8t` solves in `73.5 ms` vs MKL `112.8 ms` (`berr = 5.63e-14` GOLD), and `native_lu_8t_fp32` cleanly falls back to `fp64_fallback` (`berr = 9.41e-14` GOLD).

Across the 102 common PASS matrices vs `mkl_pardiso_8t`, `native_lu_8t` leads every phase in geometric mean: **1.20x Total** (`G = 1.20x`, `W = 0.96x` at `27.00s vs 25.93s`, `min(G,W) = 0.96x`, median `1.05x`, `53/102` wins), **1.23x Analyze**, **1.05x Factor**, **1.11x Refactor**, and **1.24x Solve** (`74/102` wins, summed Solve **1.39x** at `0.83s vs 1.16s`). On Reuse **`T10 = A + F + S + 10*(R + S)`**, `native_lu_8t` achieves **`G = 1.16x`**, **`W = 0.95x`** (`136.92s vs 129.66s`), **`min(G,W) = 0.95x`**, median `1.11x`, **`64/102` wins**. On Large/Hard (`n=44` common PASS), Cold is **`G = 1.02x`**, `W = 0.96x` (`24.56s vs 23.49s`), `min(G,W) = 0.96x`, `1.14x` Factor, `1.11x` Refactor, **`1.31x` Solve** (`34/44` wins, summed Solve `1.43x`); `T10` is **`G = 1.10x`**, `W = 0.95x`, `min(G,W) = 0.95x`, `25/44` wins. Against MKL `iparm[23]=10` (`n=91` common PASS), `native_lu_8t` wins on BOTH `G` and `W` for Cold (**`G = 1.25x`**, **`W = 1.01x`**, **`min(G,W) = 1.01x`**, `53/91` wins) and Reuse `T10` (**`G = 1.18x`**, **`W = 1.07x`**, **`min(G,W) = 1.07x`**, `56/91` wins).

| Solver | PASS | GOLD (<=1e-12) | FAIL / TO | Med berr | GM Analyze (ms) | GM Factor (ms) | GM Refactor (ms) | GM Solve (ms) | GM Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **113/116** | **113/116** | 3 | 1.74e-16 | 49.94 | 13.13 | 11.00 | **2.66** | **70.83** |
| `native_lu_8t_fp32` (`40 fp32`, `73 fp64_fb`) | **113/116** | **113/116** | 3 | 2.39e-16 | 49.93 | 20.03 | **9.48** | 3.12 | 78.94 |
| `native_lu_1t` | **113/116** | **113/116** | 3 | 1.80e-16 | 75.86 | 33.25 | 29.04 | 4.27 | 125.92 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 104/116 | 102/116 | 12 | 8.93e-17 | 54.95 | 13.02 | 11.42 | 3.15 | 77.13 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 91/116 | 91/116 | 25 | 8.73e-17 | 56.23 | 10.79 | 9.25 | 4.15 | 80.41 |

**Pairwise Speedup (`native_lu_8t` vs Baseline, `> 1.0x` = `native_lu_8t` faster)**:

| Comparison / Subset | Common PASS | Analyze | Factor | Refactor | Solve | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| vs `mkl_pardiso_8t` (All 116) | 102 | **1.23x** | **1.05x** | **1.11x** | **1.24x** | **1.20x** / 0.96x / 0.96x (1.05x, 53/102) | 27.00s vs 25.93s | **1.16x** / 0.95x / 0.95x (1.11x, **64/102**) |
| vs `mkl_pardiso_8t` (Large/Hard, 51 mats) | 44 | 0.96x | **1.14x** | **1.11x** | **1.31x** | **1.02x** / 0.96x / 0.96x (0.97x, 17/44) | 24.56s vs 23.49s | **1.10x** / 0.95x / 0.95x (1.08x, **25/44**) |
| vs `mkl_pardiso_8t_ip24_10` (All 116) | 91 | **1.26x** | 0.87x | 0.89x | **1.61x** | **1.25x** / **1.01x** / **1.01x** (1.08x, **53/91**) | 20.97s vs 21.21s | **1.18x** / **1.07x** / **1.07x** (1.07x, **56/91**) |
| vs `mkl_pardiso_8t_ip24_10` (Large/Hard) | 41 | 0.96x | 0.88x | 0.85x | **1.57x** | **1.02x** / **1.01x** / **1.01x** (1.00x, 20/41) | 18.97s vs 19.07s | **1.03x** / **1.07x** / **1.03x** (1.01x, **22/41**) |
| vs `native_lu_1t` (8T scaling, All 116) | 113 | **1.52x** | **2.53x** | **2.64x** | **1.60x** | **1.78x** / **2.74x** / **1.78x** (1.75x, 98/113) | 32.59s vs 89.43s | **2.19x** / **3.86x** / **2.19x** (2.22x, 104/113) |
| vs `native_lu_8t_fp32` (All 116) | 113 | 1.00x | **1.53x** | 0.86x | **1.17x** | **1.11x** / **1.29x** / **1.11x** (1.07x, 87/113) | 32.59s vs 41.90s | 1.00x / **1.05x** / 1.00x (1.02x, 67/113) |

On the `40` true-`fp32` matrices of Core 116, `native_lu_8t_fp32` achieves **1.51x faster Refactor** (`37/40` wins) and **1.06x `T10` geomean** (`W = 1.00x`, `25/40` wins) over default FP64 `native_lu_8t`.

**Domain Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Analyze | Factor | Refactor | Solve | Cold `G` / `W` (Wins) | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cfd` | 26 | 25/26 | 22/26 | 22 | 1.11x | 1.04x | 1.04x | 1.14x | **1.09x** / **1.02x** (10/22) | **1.07x** / **1.07x** (13/22) |
| `chem` | 22 | 22/22 | 17/22 | 17 | 1.62x | 0.96x | 1.09x | 1.11x | **1.48x** / **1.10x** (11/17) | **1.22x** / **1.02x** (11/17) |
| `circuits` | 30 | 30/30 | 29/30 | 29 | 1.44x | 1.04x | 1.17x | 1.45x | **1.35x** / 0.97x (20/29) | **1.26x** / 0.81x (21/29) |
| `power_em_struct` | 21 | 19/21 | 20/21 | 18 | 1.10x | 1.28x | 1.36x | 1.32x | **1.15x** / 0.95x (7/18) | **1.28x** / **1.18x** (13/18) |
| `tcad` | 17 | 17/17 | 16/17 | 16 | 0.88x | 0.98x | 0.90x | 1.11x | 0.94x / 0.88x (5/16) | 0.92x / 0.94x (6/16) |

**Size-Tier Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Size Tier | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Cold `G` / `W` (Wins) | Factor | Refactor | Solve | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `small` | 42 | 42/42 | 38/42 | 38 | **1.59x** / **1.28x** (29/38) | **1.02x** | **1.20x** | **1.28x** | **1.34x** / **1.22x** (28/38) |
| `medium` | 43 | 41/43 | 38/43 | 36 | 1.00x / 0.92x (11/36) | **1.03x** | 1.00x | **1.02x** | **1.01x** / 0.97x (17/36) |
| `large` | 31 | 30/31 | 28/31 | 28 | **1.04x** / 0.96x (13/28) | **1.14x** | **1.14x** | **1.55x** (28/28) | **1.13x** / 0.93x (19/28) |

- **Non-PASS breakdown (116-matrix corpus)**:
  - `native_lu_8t`, `native_lu_1t`, `native_lu_8t_fp32` (3 each): 2 structurally singular (`bips07_3078`, `bauru5727`), 1 timeout (`cage12` at 60 s). **0 accuracy failures** on solved matrices (113/113 solved achieved GOLD `<= 1e-12`).
  - `mkl_pardiso_8t` (12): 1 timeout (`cage12` at 60 s), **11 backward-error FAILs** (`hydr1` 7.14e-9, `Hamrle2` 8.81e-5, `goodwin` 3.58e-8, `sinc15` 1.52e-8, `rim` 1.52e-9, `mark3jac060` 3.13e-10, `av41092` 6.78e-4, `mark3jac120` 6.26e-9, `lhr71` 1.79e-10, `shyy161` 2.81e-8, `mac_econ_fwd500` 6.56e-7).
  - `mkl_pardiso_8t_ip24_10` (25): 1 timeout (`cage12`), **24 `pardiso_error_-15` failures**.

---

## 4. File-Disjoint 48-Matrix Validation Corpus (`lu_heldout48_intel.csv`, equal 60 s timeout, strict 3v3 refactors)

On the 48-matrix file-disjoint SuiteSparse validation corpus (`benches/manifest_heldout_unsym.json`; excluding the 6 matrices with identical `(n, nnz)` shape to a core matrix leaves Cold `G = 1.23x`, `W = 1.04x`, `min(G,W) = 1.04x` and `T10` `G = 1.08x`, `W = 1.04x`), `native_lu_8t` (FP64), `native_lu_1t` (FP64), and `native_lu_8t_fp32` (`14` `fp32` + `32` `fp64_fallback`) all achieve **46/46 (100%) GOLD** on all 46 nonsingular matrices (`med berr = 1.59e-16` FP64, `1.47e-16` FP32-IR; 0 timeouts), cleanly rejecting the 2 genuinely singular Brazilian power matrices (`bips07_1998` [numerically singular] and `bips07_2476` [structurally singular]). Default MKL `iparm[23]=0` gets 45/48 PASS (42/48 GOLD, 3 backward-error FAILs on `mark3jac040`, `mark3jac100`, `mark3jac140`, plus perturbs the 2 singular matrices); MKL `iparm[23]=10` gets 38/48 PASS (10 `pardiso_error_-15` failures).

Across the 43 common PASS matrices vs `mkl_pardiso_8t`, `native_lu_8t` beats AVX-512 MKL on BOTH `G` and `W` for Cold and Reuse `T10`:
- **Cold `A+F+S`**: **`G = 1.27x`**, **`W = 1.03x`** (`14.97s vs 15.45s`), **`min(G,W) = 1.03x`**, median `1.06x`, `23/43` wins (`1.33x` Analyze, `0.97x` Factor, `0.98x` Refactor, **`1.16x` Solve**, summed Solve **`1.42x`** at `0.46s vs 0.65s`).
- **Reuse `T10`**: **`G = 1.11x`**, **`W = 1.03x`** (`96.14s vs 99.35s`), **`min(G,W) = 1.03x`**, median `1.05x`, **`24/43` wins**.
- **Large/Hard (`n=19` common PASS)**: Cold **`G = 1.11x`**, **`W = 1.03x`** (`14.01s vs 14.48s`), **`min(G,W) = 1.03x`** (`1.04x` Analyze, **`1.32x` Factor, `1.31x` Refactor, `1.28x` Solve**, summed Solve `1.47x`); `T10`: **`G = 1.23x`**, **`W = 1.04x`** (`92.25s vs 95.98s`), **`min(G,W) = 1.04x`**, median `1.06x`, **`12/19` wins**.
- **vs MKL `iparm[23]=10` (`n=38` common PASS)**: Cold **`G = 1.27x`**, **`W = 1.07x`** (`14.85s vs 15.82s`), **`min(G,W) = 1.07x`**, `21/38` wins; `T10`: **`G = 1.06x`**, **`W = 1.09x`** (`95.76s vs 104.71s`), **`min(G,W) = 1.06x`**, `19/38` wins.

| Solver | PASS | GOLD (<=1e-12) | FAIL / TO | Med berr | GM Analyze (ms) | GM Factor (ms) | GM Refactor (ms) | GM Solve (ms) | GM Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **46/48** | **46/48** | 2 | 1.59e-16 | 42.17 | 16.13 | 14.17 | **2.71** | **66.29** |
| `native_lu_8t_fp32` (`14 fp32`, `32 fp64_fb`) | **46/48** | **46/48** | 2 | 1.47e-16 | 42.14 | 23.14 | **12.54** | 3.14 | 76.03 |
| `native_lu_1t` | **46/48** | **46/48** | 2 | 1.56e-16 | 59.18 | 38.02 | 34.43 | 4.15 | 114.59 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 45/48 | 42/48 | 3 | 7.04e-17 | 48.68 | 13.55 | 12.02 | 2.86 | 73.21 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | 10 | 6.91e-17 | 56.89 | 13.50 | 11.56 | 4.53 | 88.63 |

**Pairwise Speedup (`native_lu_8t` vs Baseline, `> 1.0x` = `native_lu_8t` faster)**:

| Comparison / Subset | Common PASS | Analyze | Factor | Refactor | Solve | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| vs `mkl_pardiso_8t` (All 48) | 43 | **1.33x** | 0.97x | 0.98x | **1.16x** | **1.27x** / **1.03x** / **1.03x** (1.06x, **23/43**) | 14.97s vs 15.45s | **1.11x** / **1.03x** / **1.03x** (1.05x, **24/43**) |
| vs `mkl_pardiso_8t` (Large/Hard, 21 mats) | 19 | **1.04x** | **1.32x** | **1.31x** | **1.28x** | **1.11x** / **1.03x** / **1.03x** (0.98x, 8/19) | 14.01s vs 14.48s | **1.23x** / **1.04x** / **1.04x** (1.06x, **12/19**) |
| vs `mkl_pardiso_8t_ip24_10` (All 48) | 38 | **1.35x** | 0.74x | 0.72x | **1.52x** | **1.27x** / **1.07x** / **1.07x** (1.05x, **21/38**) | 14.85s vs 15.82s | **1.06x** / **1.09x** / **1.06x** (1.00x, 19/38) |
| vs `mkl_pardiso_8t_ip24_10` (Large/Hard) | 19 | **1.04x** | **1.01x** | **1.01x** | **1.73x** | **1.11x** / **1.07x** / **1.07x** (0.99x, 9/19) | 14.01s vs 15.04s | **1.18x** / **1.10x** / **1.10x** (1.06x, **12/19**) |
| vs `native_lu_1t` (8T scaling, All 48) | 46 | **1.40x** | **2.36x** | **2.43x** | **1.53x** | **1.73x** / **3.22x** / **1.73x** (1.61x, 40/46) | 15.66s vs 50.44s | **2.11x** / **4.49x** / **2.11x** (2.05x, 40/46) |
| vs `native_lu_8t_fp32` (All 48) | 46 | 1.00x | **1.43x** | 0.88x | **1.16x** | **1.15x** / **1.46x** / **1.15x** (1.13x, 35/46) | 15.66s vs 22.89s | **1.01x** / **1.11x** / **1.01x** (1.03x, 27/46) |

On the `14` true-`fp32` matrices of Validation 48, `native_lu_8t_fp32` achieves **1.52x faster Refactor** (`12/14` wins) and **1.05x `T10` geomean** (`8/14` wins) over default FP64 `native_lu_8t`.

**Domain Breakdown (48-matrix validation corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Analyze | Factor | Refactor | Solve | Cold `G` / `W` (Wins) | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cfd` | 8 | 8/8 | 8/8 | 8 | 1.28x | 1.08x | 1.02x | 1.04x | **1.23x** / **1.04x** (4/8) | **1.09x** / **1.07x** (6/8) |
| `chem` | 7 | 7/7 | 7/7 | 7 | 1.80x | 0.69x | 0.72x | 1.08x | **1.53x** / **1.54x** (6/7) | **1.02x** / **1.05x** (5/7) |
| `circuits` | 10 | 10/10 | 10/10 | 10 | 1.48x | 0.92x | 0.98x | 1.52x | **1.36x** / 1.00x (6/10) | **1.18x** / **1.07x** (7/10) |
| `econ_opt` | 6 | 6/6 | 3/6 | 3 | 1.01x | 1.09x | 1.03x | 0.48x | **1.02x** / **1.05x** (2/3) | 0.99x / 1.00x (1/3) |
| `power_em_struct` | 10 | 8/10 | 10/10 | 8 | 1.37x | 1.47x | 1.56x | 1.29x | **1.44x** / **2.47x** (4/8) | **1.51x** / **3.91x** (4/8) |
| `tcad` | 7 | 7/7 | 7/7 | 7 | 0.97x | 0.79x | 0.76x | 1.24x | 0.93x / 0.89x (1/7) | 0.84x / 0.90x (1/7) |

---

## 5. Saved Artifacts

All raw files in `benches/intel_xeon_8581c/`:
- `bench_env_intel.json`, `lscpu.txt`
- `mkl_dgemm_intel.json`, `mkl_verbose.txt`
- `lu_116_intel.csv`, `lu_116_intel.md`
- `lu_heldout48_intel.csv`, `lu_heldout48_intel.md`
