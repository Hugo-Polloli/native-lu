# AMD EPYC Turin (Zen 5) 8-Thread Certification: `native-lu 1.1.0` vs Intel oneMKL PARDISO 2026.3

## 1. Test Environment

- **Version**: `native-lu 1.1.0` (`benches/amd_epyc_turin/bench_env_epyc.json`)
- **Host / OS**: GCP `c4d-standard-16` Spot (`us-central1-a`), Ubuntu 24.04 LTS (`Linux 7.0.0-1022-gcp`)
- **CPU**: `AMD EPYC 9B45` (5th Gen Zen 5 Turin, 8 physical cores / 16 vCPU, 1 socket, NUMA node 0)
- **AVX-512 ISA Flags (FP64-relevant)**: `avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq`
- **Compilers / Runtime**: `rustc 1.101.0 (4fe83d837 2026-12-22)` (`RUSTFLAGS="-C target-cpu=native"` for `native-lu-bench`; portable `-C target-cpu=x86-64` for the Linux wheel), Intel oneMKL `2026.3-Product Build 20261215` (`libmkl_rt.so.3`)
- **Benchmark Protocol (8-Thread EPYC Turin, Same-Session Interleaved, Equal 60 s Timeout, 3v3 Refactors)**: All 5 solvers ran interleaved per matrix in a single session with equal **60 s** per-matrix timeout, **1 warmup**, equal timed repeats (`3` for small/medium, `1` for large, `adaptive_sec = 999`), and **`3` timed refactor iterations** across all passing rows (0 exceptions for `native-lu` and default `mkl_pardiso_8t` `iparm[23]=0`; on held-out `torso3`, `mkl_pardiso_8t_ip24_10` ran `1` refactor iteration at row 236). Backward error is externally verified in Python float64 (`GOLD <= 1e-12`, `PASS <= 1e-10`).
- **MKL AMD Dispatch Disclosure**: `MKL_VERBOSE=1` (`mkl_verbose.txt`, `mkl_dgemm_epyc.json`) records `Intel(R) 64 architecture Intel(R) Architecture processors` (non-AVX-512 dispatch on AMD EPYC 9B45, measuring `357.5-455.8 GFLOP/s` median / `458.5 GFLOP/s` peak 8T DGEMM), while `native-lu` executes native Zen 5 512-bit AVX-512 kernels.

---

## 2. Core 116-Matrix Unsymmetric Corpus (`lu_116_epyc.csv`, 8-Thread EPYC Turin)

Default FP64 `native_lu_8t`, `native_lu_1t`, and opt-in `native_lu_8t_fp32` all achieve **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices, `med berr = 1.52e-16` FP64), compared to **105/116 PASS (102/116 GOLD)** for `mkl_pardiso_8t` (`iparm[23]=0`) and **91/116 PASS (91/116 GOLD)** for `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`).

| Solver | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **113/116** | **113/116** | `1.68e-16` | 32.61 | 6.87 | 5.83 | **1.62** | **44.85** |
| `native_lu_8t_fp32` | **113/116** | **113/116** | `2.11e-16` | 32.37 | 11.16 | **4.92** | 1.97 | 50.01 |
| `native_lu_1t` | **113/116** | **113/116** | `1.65e-16` | 51.42 | 18.74 | 16.45 | 2.66 | 79.82 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 105/116 | 102/116 | `9.32e-17` | 41.60 | 11.31 | 10.12 | 2.62 | 61.91 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 91/116 | 91/116 | `8.59e-17` | 41.70 | 9.25 | 8.00 | 3.04 | 62.92 |

**Pairwise Speedup (`native_lu_8t` vs Baseline, `> 1.0x` = `native_lu_8t` faster)**:

| Comparison | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| vs `mkl_pardiso_8t` | 103 | **1.42x** | **1.77x** | **1.87x** | **1.70x** | **1.53x** / **1.30x** / **1.30x** (1.36x, **90/103**) | 16.73s vs 21.73s | **1.71x** / **1.53x** / **1.53x** (1.60x, **97/103**) |
| vs `mkl_pardiso_8t_ip24_10` | 91 | **1.46x** | **1.44x** | **1.46x** | **1.97x** | **1.58x** / **1.34x** / **1.34x** (1.31x, **79/91**) | 13.07s vs 17.57s | **1.66x** / **1.64x** / **1.64x** (1.59x, **85/91**) |
| vs `native_lu_1t` | 113 | **1.58x** | **2.73x** | **2.82x** | **1.64x** | **1.78x** / **2.60x** / **1.78x** (1.73x, 105/113) | 20.74s vs 54.03s | **2.21x** / **3.24x** / **2.21x** (2.44x, 106/113) |
| vs `native_lu_8t_fp32` | 113 | 0.99x | **1.62x** | 0.84x | **1.22x** | **1.12x** / **1.24x** / **1.12x** (1.06x, 79/113) | 20.74s vs 25.70s | **1.01x** / **1.03x** / **1.01x** (1.02x, 66/113) |

**Domain Breakdown (Core 116, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` (Wins) | `T10` `G` / `W` (Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cfd` | 26 | 22 | 1.26x | 1.91x | 1.96x | 1.66x | **1.43x** / **1.37x** (21/22) | **1.72x** / **1.68x** (22/22) |
| `chem` | 22 | 18 | 1.84x | 1.84x | 2.06x | 1.47x | **1.78x** / **1.38x** (14/18) | **1.77x** / **1.29x** (17/18) |
| `circuits` | 30 | 29 | 1.70x | 1.52x | 1.75x | 1.83x | **1.69x** / **1.31x** (27/29) | **1.74x** / **1.45x** (27/29) |
| `power_em_struct` | 21 | 18 | 1.23x | 2.15x | 2.16x | 1.80x | **1.42x** / **1.10x** (13/18) | **1.83x** / **1.80x** (16/18) |
| `tcad` | 17 | 16 | 1.09x | 1.59x | 1.51x | 1.72x | **1.30x** / **1.34x** (15/16) | **1.46x** / **1.49x** (15/16) |

---

## 3. File-Disjoint 48-Matrix Validation Corpus (`lu_heldout48_epyc.csv`, 8-Thread EPYC Turin)

All three `native-lu` modes achieve **46/46 (100%) GOLD** on the 46 nonsingular matrices (`med berr = 1.60e-16` FP64), rejecting the 2 singular matrices (`bips07_1998`, `bips07_2476`).

| Solver | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **46/48** | **46/48** | `1.60e-16` | 27.82 | 8.72 | 7.73 | **1.65** | **42.65** |
| `native_lu_8t_fp32` | **46/48** | **46/48** | `1.60e-16` | 27.68 | 12.80 | **6.72** | 2.01 | 48.42 |
| `native_lu_1t` | **46/48** | **46/48** | `1.56e-16` | 40.26 | 21.16 | 19.13 | 2.55 | 72.22 |
| `mkl_pardiso_8t` (`iparm[23]=0`) | 44/48 | 43/48 | `8.19e-17` | 36.56 | 11.57 | 10.60 | 2.47 | 59.48 |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | `7.74e-17` | 42.34 | 11.53 | 10.32 | 3.42 | 71.36 |

**Pairwise Speedup (`native_lu_8t` vs Baseline)**:

| Comparison | Common PASS | Ana | Fac | Ref | Slv | Cold `G` / `W` / `min(G,W)` (Med, Wins) | Cold Wall (native vs base) | `T10` `G` / `W` / `min(G,W)` (Med, Wins) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| vs `mkl_pardiso_8t` | 42 | **1.51x** | **1.52x** | **1.57x** | **1.64x** | **1.59x** / **1.39x** / **1.39x** (1.38x, **37/42**) | 10.07s vs 14.02s | **1.61x** / **1.50x** / **1.50x** (1.48x, **40/42**) |
| vs `mkl_pardiso_8t_ip24_10` | 38 | **1.57x** | **1.19x** | **1.20x** | **1.91x** | **1.64x** / **1.43x** / **1.43x** (1.37x, **35/38**) | 9.98s vs 14.32s | **1.54x** / **1.56x** / **1.54x** (1.35x, **35/38**) |
| vs `native_lu_1t` | 46 | **1.45x** | **2.43x** | **2.47x** | **1.54x** | **1.69x** / **2.86x** / **1.69x** (1.44x, 42/46) | 10.53s vs 30.17s | **2.08x** / **3.31x** / **2.08x** (2.30x, 44/46) |

---

## 4. Linux Wheel Verification & Python 10-Step Refactor Benchmark

- **Wheel Verification (`wheel_verify_linux.log`)**: Built portable `-C target-cpu=x86-64` wheel `native_lu-1.1.0-py3-none-manylinux_2_34_x86_64.whl` on Ubuntu 24.04 and verified in an isolated clean venv outside the checkout (no `PYTHONPATH`, no `NATIVE_LU_LIB`): `pkg_version = 1.1.0`, `native_ver = 1.1.0`, `simd_level = avx512`, `WHEEL_VERIFY_OK: all 10 checks passed`.
- **Python 10-Step Changing-Values Refactor (`results_python_refactor_epyc.csv`, `OPENBLAS=MKL=OMP=1`)**:
  - Generated Jacobian (4/4): `native_lu_refactor_8t` vs `scipy_splu_rebuild` **8.41x G / 12.05x W** (`0.25s vs 3.07s`, `4/4` wins); vs `native_lu_rebuild_8t` **4.18x G / 4.65x W** (`4/4` wins).
  - Chemical Process 22 (`22/22` native-lu OK; SciPy timed out on 2/22): `native_lu_refactor_8t` vs `scipy_splu_rebuild` **7.32x G / 17.67x W** (`7.80s vs 137.85s`, `20/20` wins); vs `native_lu_rebuild_8t` **4.17x G / 2.84x W** (`11.71s vs 33.24s`, `22/22` wins).

---

## 5. Saved Artifacts

All raw files in `benches/amd_epyc_turin/`:
- `bench_env_epyc.json`, `lscpu.txt`
- `mkl_dgemm_epyc.json`, `mkl_verbose.txt`
- `lu_116_epyc.csv`, `lu_116_epyc.md`
- `lu_heldout48_epyc.csv`, `lu_heldout48_epyc.md`
- `results_python_refactor_epyc.csv`, `wheel_verify_linux.log`
