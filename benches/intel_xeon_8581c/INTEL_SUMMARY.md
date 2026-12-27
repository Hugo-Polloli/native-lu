# Intel Xeon AVX-512 Verification Report: `native-lu 1.0.0` vs Intel oneMKL PARDISO 2026.3

## 1. Test Environment

- **OS**: Ubuntu 24.04 LTS
- **CPU**: `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz` (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, 60 GB RAM)
- **AVX-512 ISA Flags (FP64-relevant)**: `avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq`
- **Compilers / Runtime**: `rustc 1.101.0` (`RUSTFLAGS="-C target-cpu=native" cargo build --release --offline`), Intel oneMKL `2026.3-Product Build 20261215` (`libmkl_rt.so.3`)
- **Benchmark Protocol**: 45 s per-matrix timeout, 1 warmup pass, median of repeats (`10` timed refactor iterations for `native-lu` vs `3` for MKL PARDISO), externally verified float64 backward error (`GOLD <= 1e-12`, `PASS <= 1e-10`). MKL PARDISO uses `mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` (2-step IR cap vs `native-lu`'s 5 classical IR + GMRES-IR), `iparm[9] = 13`, `iparm[10] = 1`, `iparm[12] = 1`, `iparm[34] = 1`, `MKL_DYNAMIC=FALSE`.

---

## 2. Proof of Unthrottled Intel AVX-512 MKL Dispatch & DGEMM GFLOP/s

Raw `MKL_VERBOSE=1` output (`benches/intel_xeon_8581c/mkl_verbose.txt`) confirms Intel oneMKL dispatches 512-bit AVX-512 FP64 DGEMM kernels on Xeon 8581C (note that Intel AMX is INT8/BF16-only and has no FP64 instructions).

| Threads | Shape (M x N x K) | Intel Xeon 8581C MKL Median (GFLOP/s) | Intel Xeon 8581C MKL Best (GFLOP/s) | AMD 9800X3D MKL AVX2 Median (GFLOP/s) | Intel vs AMD MKL Gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1024 x 1024 x 256 | 111.19 | 112.94 | 74.73 | +48.8% |
| 1 | 2048 x 2048 x 512 | 110.97 | 111.36 | 77.16 | +43.8% |
| 1 | 2048 x 2048 x 2048 | 110.23 | 110.79 | 76.47 | +44.1% |
| 8 | 1024 x 1024 x 256 | 667.64 | 778.68 | 538.97 | +23.9% |
| 8 | 2048 x 2048 x 512 | 805.17 | 835.13 | 486.86 | +65.4% |
| 8 | 2048 x 2048 x 2048 | 787.38 | 803.64 | 519.75 | +51.5% |

Intel oneMKL runs full 512-bit AVX-512 on Xeon 8581C, delivering **+51.5% higher 8T DGEMM throughput** at `2048x2048x2048` than on AMD Zen 5 where MKL dispatches AVX2 kernels.

---

## 3. `native-lu 1.0.0` vs Intel AVX-512 MKL PARDISO (`mtype=11`, `iparm[1]=3`)

### 3a. Full 116-Matrix Unsymmetric Corpus (8T vs 8T, 45 s timeout)

Overall performance on Intel Xeon 8581C is **roughly even with unthrottled Intel MKL PARDISO**: `native-lu` leads in geometric-mean Factor (`1.17x`, `62/102` wins), Refactor (`1.21x`, `62/102` wins), Analyze (`1.15x`), and geometric-mean Total (`1.12x`), while MKL PARDISO wins **56/102** matrices in Total time (`46/102` for `native-lu`), leads in median Total ratio (`0.96x`), summed wall time across the 102 common PASS matrices (`30.5s` for `native-lu` vs `25.6s` for MKL), Large/Hard Total (`0.92x`), and single-RHS Solve (`0.80x`).

| Solver | PASS | GOLD (<=1e-12) | FAIL / TO | Med berr | GM Analyze (ms) | GM Factor (ms) | GM Refactor (ms) | GM Solve (ms) | GM Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_lu_8t` | **112/116** | **112/116** | 4 | 2.20e-16 | 56.80 | 13.26 | 10.87 | 4.59 | 81.98 |
| `mkl_pardiso_8t` | 104/116 | 102/116 | 12 | 9.11e-17 | 58.32 | 14.47 | 12.27 | 3.48 | 82.48 |

**Pairwise Geometric Mean Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = `native-lu` faster)**:

| Subset | Common PASS | Analyze | Factor | Refactor | Solve | Total | Head-to-Head Wins (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **All 116 matrices** | 102 | **1.15x** | **1.17x** | **1.21x** | 0.80x | **1.12x** | 46/102 / **62/102** / **62/102** |
| **Large/Hard (`n>=50k` or `mkl_fac>=50ms`)** | 44 | 0.93x | **1.12x** | **1.11x** | 0.60x | 0.92x | - |
| `smoke_20` (20 matrices, 20/20 GOLD both) | 20 | **1.40x** | **1.10x** | **1.38x** | 0.92x | **1.28x** | 10/20 / **12/20** / **14/20** |

**Domain Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Domain | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfd` | 26 | 24/26 | 22/26 | 22 | 1.15x | 1.01x | 0.96x | 0.80x | **1.05x** |
| `chem` | 22 | 22/22 | 17/22 | 17 | 1.42x | 1.11x | 1.24x | 0.80x | **1.32x** |
| `circuits` | 30 | 30/30 | 29/30 | 29 | 1.34x | 1.32x | 1.48x | 0.95x | **1.29x** |
| `power_em_struct` | 21 | 19/21 | 20/21 | 18 | 1.06x | 1.47x | 1.50x | 0.88x | **1.11x** |
| `tcad` | 17 | 17/17 | 16/17 | 16 | 0.78x | 0.93x | 0.89x | 0.52x | 0.78x |

**Size-Tier Breakdown (116-matrix corpus, `native_lu_8t` vs `mkl_pardiso_8t`)**:

| Size Tier | Matrices | `native-lu` PASS | MKL PASS | Common PASS | Total | Factor | Refactor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 42 | 42/42 | 38/42 | 38 | **1.56x** | **1.32x** | **1.47x** |
| `medium` | 43 | 40/43 | 38/43 | 36 | 0.89x | **1.04x** | **1.00x** |
| `large` | 31 | 30/31 | 28/31 | 28 | 0.94x | **1.16x** | **1.18x** |

- **Non-PASS breakdown (116-matrix corpus)**:
  - `native-lu 8T` (4): 2 structurally singular (`bips07_3078`, `bauru5727`), 1 false singularity / numerical edge case (`rim` tripped the default `4e-15` pivot tolerance on Linux `rustc 1.101.0`, whereas Windows AMD 9800X3D solves `rim` to `6.82e-21` GOLD), 1 timeout (`cage12` at 45 s). **0 accuracy failures** on solved matrices (112/112 solved achieved GOLD `<= 1e-12`).
  - MKL PARDISO 8T (12): 1 timeout (`cage12` at 45 s), **11 backward-error FAILs** (`hydr1` 7.14e-9, `Hamrle2` 8.81e-5, `goodwin` 3.49e-8, `sinc15` 1.02e-8, `rim` 1.52e-9, `mark3jac060` 4.49e-10, `av41092` 6.78e-4, `mark3jac120` 1.30e-8, `lhr71` 1.79e-10, `shyy161` 2.81e-8, `mac_econ_fwd500` 6.89e-7).

---

## 4. Saved Artifacts

All raw files in `benches/intel_xeon_8581c/`:
- `lscpu.txt`
- `mkl_dgemm_intel.json`, `mkl_verbose.txt`
- `lu_smoke20_intel.csv`, `lu_smoke20_intel.md`
- `lu_116_intel.csv`, `lu_116_intel.md`
