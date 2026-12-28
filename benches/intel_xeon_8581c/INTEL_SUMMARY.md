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

With the `1.1.0` MC64 reverse-orientation probe and ND `d^2 <= n` dense separator guard, default FP64 `native_lu_8t` achieves **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices) and **flips summed wall time `W` above `1.00x` on both Cold and Reuse `T10`** against AVX-512 MKL PARDISO (`iparm[23]=0`):
- **Cold `A+F+S`**: **`G = 1.27x`**, **`W = 1.01x`** (`25.79s vs 25.93s`, up from `1.20x / 0.96x` in `1.0.0`), **`min(G,W) = 1.01x`**, **`60/102` wins**.
- **Reuse `T10`**: **`G = 1.23x`**, **`W = 1.03x`** (`124.59s vs 128.91s`, up from `1.16x / 0.95x` in `1.0.0`), **`min(G,W) = 1.03x`**, **`67/102` wins**.
- **vs MKL `iparm[23]=10` (`n=91`)**: Cold **`G = 1.29x`**, **`W = 1.02x`**, **`min(G,W) = 1.02x`** (`54/91` wins); `T10` **`G = 1.22x`**, **`W = 1.10x`**, **`min(G,W) = 1.10x`** (`59/91` wins).

| Comparison | Common PASS | Cold `G` / `W` / `min(G,W)` (Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Wins) | `T10` Wall (native vs base) |
| --- | ---: | --- | --- | --- | --- |
| vs `mkl_pardiso_8t` (`iparm[23]=0`) | 102 | **1.27x** / **1.01x** / **1.01x** (**60/102**) | 25.79s vs 25.93s | **1.23x** / **1.03x** / **1.03x** (**67/102**) | 124.59s vs 128.91s |
| vs `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 91 | **1.29x** / **1.02x** / **1.02x** (**54/91**) | 20.64s vs 21.06s | **1.22x** / **1.10x** / **1.10x** (**59/91**) | 102.30s vs 112.06s |
| vs `native_lu_1t` | 113 | **1.78x** / **2.69x** / **1.78x** (100/113) | 31.57s vs 84.93s | **2.21x** / **3.85x** / **2.21x** (104/113) | 135.78s vs 523.05s |
| vs `native_lu_8t_fp32` | 113 | **1.12x** / **1.25x** / **1.12x** (89/113) | 31.57s vs 39.44s | **1.01x** / **1.04x** / **1.01x** (74/113) | 135.78s vs 141.09s |

**Domain Breakdown (Core 116, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` (Wins) | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cfd` | 26 | 22 | 1.13x | 1.10x | 1.08x | 1.20x | **1.13x** / **1.03x** (12/22) | **1.13x** / **1.11x** (14/22) |
| `chem` | 22 | 17 | 1.69x | 1.07x | 1.17x | 1.18x | **1.56x** / **1.06x** (11/17) | **1.31x** / **1.01x** (12/17) |
| `circuits` | 30 | 29 | 1.53x | 1.17x | 1.28x | 1.57x | **1.45x** / **1.08x** (22/29) | **1.36x** / **1.04x** (22/29) |
| `power_em_struct` | 21 | 18 | 1.14x | 1.40x | 1.44x | 1.40x | **1.20x** / 0.94x (9/18) | **1.34x** / **1.18x** (13/18) |
| `tcad` | 17 | 16 | 0.94x | 0.99x | 0.94x | 1.08x | 0.98x / 0.92x (6/16) | 0.96x / 0.96x (6/16) |

---

## 3. File-Disjoint 48-Matrix Validation Corpus (`lu_heldout48_intel.csv`, equal 60 s timeout, 3v3 refactors; 1 refactor iter for `ip24_10` on `torso3`)

All three `native-lu` modes achieve **46/46 (100%) GOLD** on the 46 nonsingular matrices (`med berr = 1.36e-16` FP64), rejecting `bips07_1998` and `bips07_2476`.

| Solver | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **46/48** | **46/48** | `1.36e-16` | 42.67 | 15.76 | 13.78 | **2.62** | **66.22** |
| `native_lu_8t_fp32` | **46/48** | **46/48** | `1.60e-16` | 42.14 | 22.41 | **12.15** | 3.03 | 75.20 |
| `native_lu_1t` | **46/48** | **46/48** | `1.56e-16` | 59.45 | 37.42 | 33.85 | 3.96 | 114.10 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 45/48 | 42/48 | `7.22e-17` | 50.09 | 14.84 | 12.82 | 2.95 | 76.01 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | `6.91e-17` | 58.59 | 14.39 | 12.19 | 4.54 | 91.78 |

**Pairwise Speedup (`native_lu_8t` vs Baseline)**:

| Comparison | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| vs `mkl_pardiso_8t` | 43 | **1.36x** | **1.08x** | **1.09x** | **1.23x** | **1.32x** / **1.04x** / **1.04x** (1.01x, **23/43**) | 14.48s vs 15.00s | **1.19x** / **1.06x** / **1.06x** (1.13x, **26/43**) |
| vs `mkl_pardiso_8t_ip24_10` | 38 | **1.37x** | 0.81x | 0.79x | **1.57x** | **1.33x** / **1.07x** / **1.07x** (1.03x, 19/38) | 14.36s vs 15.30s | **1.13x** / **1.11x** / **1.11x** (1.03x, **22/38**) |
| vs `native_lu_1t` | 46 | **1.39x** | **2.38x** | **2.46x** | **1.51x** | **1.72x** / **3.25x** / **1.72x** (1.68x, 39/46) | 15.22s vs 49.42s | **2.13x** / **4.54x** / **2.13x** (1.96x, 40/46) |

---

## 4. Saved Artifacts

All raw files in `benches/intel_xeon_8581c/`:
- `bench_env_intel.json`, `lscpu.txt`
- `mkl_dgemm_intel.json`, `mkl_verbose.txt`
- `lu_116_intel.csv`, `lu_116_intel.md`
- `lu_heldout48_intel.csv`, `lu_heldout48_intel.md`
