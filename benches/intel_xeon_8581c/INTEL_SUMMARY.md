# Intel Xeon AVX-512 Verification Report: `native-lu 1.1.0` vs Intel oneMKL PARDISO 2026.3

## 1. Test Environment

- **Version**: `native-lu 1.1.0` (`benches/intel_xeon_8581c/bench_env_intel.json`, includes MC64 reverse-orientation probe and ND `d^2 <= n` dense separator guard)
- **Host / OS**: GCP `c4-standard-16` Spot (`us-central1-a`), Ubuntu 24.04 LTS (`Linux 7.0.0-1022-gcp`)
- **CPU**: `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz` (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, 60 GB RAM)
- **AVX-512 ISA Flags (FP64-relevant)**: `avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq`
- **Compilers / Runtime**: `rustc 1.101.0 (4fe83d837 2026-12-22)` (`RUSTFLAGS="-C target-cpu=native" cargo build --release --offline`), Intel oneMKL `2026.3-Product Build 20261215` (`libmkl_rt.so.3`)
- **Benchmark Protocol (Same-Session Interleaved, Equal 60 s Timeout, 3v3 Refactors)**: All 5 solvers ran interleaved per matrix in a single session with equal **60 s** per-matrix timeout, **1 warmup**, equal timed repeats (`3` for small/medium, `1` for large, `adaptive_sec = 999`), and **`3` timed refactor iterations** across all passing rows (0 exceptions for `native-lu` and default `mkl_pardiso_8t` `iparm[23]=0`; on held-out `torso3`, `mkl_pardiso_8t_ip24_10` ran `1` refactor iteration at row 236). Backward error is externally verified in Python float64 (`GOLD <= 1e-12`, `PASS <= 1e-10`).
- **MKL AVX-512 Dispatch**: `MKL_VERBOSE=1` (`benches/intel_xeon_8581c/mkl_verbose.txt`) confirms Intel oneMKL dispatches 512-bit AVX-512 FP64 DGEMM kernels on Xeon 8581C.

---

## 2. Core 116-Matrix Unsymmetric Corpus (`lu_116_intel.csv`, 60 s timeout, strict 3v3 refactors)

With the `1.1.0` performance sprint (front/CB pool recycling with zero-UB fresh-allocation zeroing skip, BTF depth-0 fair-share multifrontal dispatch, and deterministic parallel MC64 with lazy Ruiz + seeded reverse probe, alongside the ND `d^2 <= n` dense separator guard), default FP64 `native_lu_8t` achieves **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices) and leads AVX-512 MKL PARDISO (`iparm[23]=0`) cleanly across both geometric mean and summed wall time:
- **Cold `A+F+S`**: **`G = 1.32x`**, **`W = 1.10x`** (`20.70s vs 22.79s`), **`min(G,W) = 1.10x`**, **`68/102` wins**.
- **Reuse `T10`**: **`G = 1.33x`**, **`W = 1.20x`** (`87.75s vs 105.23s`), **`min(G,W) = 1.20x`**, **`80/102` wins**.
- **vs MKL `iparm[23]=10` (`n=91`)**: Cold **`G = 1.36x`**, **`W = 1.14x`**, **`min(G,W) = 1.14x`** (`57/91` wins); `T10` **`G = 1.32x`**, **`W = 1.27x`**, **`min(G,W) = 1.27x`** (`64/91` wins).
- **Kernel `perf stat` spot-check (8T, `--warmup 0 --repeats 1 --refactor-iters 2`)**: `matrix-new_3` page faults `3.89M -> 1.86M` (**-52.1%**), `sys` CPU `7.12s -> 3.29s` (**-53.7%**), Factor `1147ms -> 893ms` (**-22.2%**); `pre2` page faults `4.67M -> 2.49M` (**-46.6%**), `sys` CPU `8.50s -> 4.36s` (**-48.8%**), Refactor `1277ms -> 999ms` (**-21.7%**).

| Comparison | Common PASS | Cold `G` / `W` / `min(G,W)` (Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Wins) | `T10` Wall (native vs base) |
| --- | ---: | --- | --- | --- | --- |
| vs `mkl_pardiso_8t` (`iparm[23]=0`) | 102 | **1.32x** / **1.10x** / **1.10x** (**68/102**) | 20.70s vs 22.79s | **1.33x** / **1.20x** / **1.20x** (**80/102**) | 87.75s vs 105.23s |
| vs `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 91 | **1.36x** / **1.14x** / **1.14x** (**57/91**) | 16.43s vs 18.65s | **1.32x** / **1.27x** / **1.27x** (**64/91**) | 71.92s vs 91.21s |
| vs `native_lu_1t` | 113 | **1.77x** / **2.78x** / **1.77x** (98/113) | 25.68s vs 71.44s | **2.21x** / **3.99x** / **2.21x** (98/113) | 96.91s vs 386.53s |
| vs `native_lu_8t_fp32` | 113 | **1.14x** / **1.30x** / **1.14x** (89/113) | 25.68s vs 33.38s | **1.03x** / **1.12x** / **1.03x** (75/113) | 96.91s vs 108.61s |

**Domain Breakdown (Core 116, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` (Wins) | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cfd` | 26 | 22 | 1.17x | 1.25x | 1.19x | 1.14x | **1.22x** / **1.16x** (14/22) | **1.20x** / **1.37x** (17/22) |
| `chem` | 22 | 17 | 1.74x | 1.45x | 1.65x | 1.12x | **1.64x** / **1.26x** (14/17) | **1.53x** / **1.13x** (14/17) |
| `circuits` | 30 | 29 | 1.53x | 1.27x | 1.45x | 1.50x | **1.48x** / **1.15x** (23/29) | **1.46x** / **1.22x** (26/29) |
| `power_em_struct` | 21 | 18 | 1.14x | 1.46x | 1.52x | 1.48x | **1.22x** / 0.95x (8/18) | **1.39x** / **1.21x** (12/18) |
| `tcad` | 17 | 16 | 0.98x | 1.10x | 1.01x | 1.08x | **1.05x** / **1.05x** (9/16) | **1.04x** / **1.12x** (11/16) |

---

## 3. File-Disjoint 48-Matrix Validation Corpus (`lu_heldout48_intel.csv`, equal 60 s timeout, 3v3 refactors; 1 refactor iter for `ip24_10` on `torso3`)

All three `native-lu` modes achieve **46/46 (100%) GOLD** on the 46 nonsingular matrices (`med berr = 1.51e-16` FP64), rejecting `bips07_1998` and `bips07_2476`.

| Solver | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **46/48** | **46/48** | `1.51e-16` | 37.09 | 12.59 | 11.01 | **2.45** | **56.61** |
| `native_lu_8t_fp32` | **46/48** | **46/48** | `1.60e-16` | 37.02 | 18.83 | **9.78** | 2.83 | 66.16 |
| `native_lu_1t` | **46/48** | **46/48** | `1.56e-16` | 51.74 | 32.08 | 28.79 | 3.64 | 98.26 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 45/48 | 42/48 | `7.22e-17` | 44.26 | 13.19 | 11.64 | 2.68 | 67.21 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | `6.91e-17` | 52.21 | 12.81 | 11.06 | 4.24 | 81.89 |

**Pairwise Speedup (`native_lu_8t` vs Baseline)**:

| Comparison | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| vs `mkl_pardiso_8t` | 43 | **1.37x** | **1.21x** | **1.22x** | **1.20x** | **1.36x** / **1.16x** / **1.16x** (1.20x, **30/43**) | 12.42s vs 14.36s | **1.29x** / **1.19x** / **1.19x** (1.14x, **31/43**) |
| vs `mkl_pardiso_8t_ip24_10` | 38 | **1.43x** | 0.92x | 0.91x | **1.57x** | **1.41x** / **1.20x** / **1.20x** (1.21x, **27/38**) | 12.29s vs 14.79s | **1.25x** / **1.28x** / **1.25x** (1.11x, **26/38**) |
| vs `native_lu_1t` | 46 | **1.39x** | **2.55x** | **2.62x** | **1.49x** | **1.74x** / **3.33x** / **1.74x** (1.45x, 42/46) | 13.01s vs 43.26s | **2.18x** / **4.45x** / **2.18x** (2.20x, 40/46) |

---

## 4. Saved Artifacts

All raw files in `benches/intel_xeon_8581c/`:
- `bench_env_intel.json`, `lscpu.txt`
- `mkl_dgemm_intel.json`, `mkl_verbose.txt`
- `lu_116_intel.csv`, `lu_116_intel.md`
- `lu_heldout48_intel.csv`, `lu_heldout48_intel.md`
