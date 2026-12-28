# GCP Axion (`c4a-standard-16`) ARM64 NEON Certification Summary

## Environment & Configuration

- **Machine**: GCP `c4a-standard-16` Spot (`us-central1-a`), Google Axion (ARM Neoverse-V2 @ 3.0 GHz, 16 physical cores, 1 MiB L1d / 32 MiB L2 / 80 MiB L3, 64 GiB RAM)
- **OS & Toolchain**: Ubuntu 24.04 LTS (`aarch64`), `rustc 1.101.0 (4fe83d837 2026-12-22)`, default portable target (no `-C target-cpu=native`), `--features bench-force-scalar` for single-binary NEON vs Scalar A/B
- **Affinity & Threading**: `taskset -c 0-7` (8 physical cores) for 8T solvers (`native_lu_neon_8t`, `native_lu_scalar_8t`, `faer_8t`), `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1` for 1T baselines (`klu`, `umfpack`, `scipy_superlu`)
- **Verification**: Independent Python FP64 normwise backward error against raw `.mtx` (`GOLD <= 1e-12`, `PASS <= 1e-10`), alternating NEON/Scalar order per matrix, JSON `simd` field asserted (`"neon"` vs `"scalar"`)
- **Coverage**: `smoke_20` (20/20) and `core_116` (116/116 staged, 113/116 GOLD). Note: `manifest_heldout_unsym.json` expected a separate `matrices_heldout/` directory not populated in this run and is omitted.

## 1. Native ARM64 Tests & Linux `aarch64` Wheel

- **`cargo test --release --locked` (native `aarch64`)**: **161 passed, 0 failed** (135 unit + 7 `btf_mc64` + 5 `correctness_suite` + 3 `ffi_tests` including Python `scipy_dropin` + 5 `kernel_bench` + 6 `redteam_adversarial`; doc tests 0 failed).
- **Linux `aarch64` wheel**: Built via `scripts/build_wheel.py`, verified ELF AArch64 (`readelf -h`), installed into a fresh venv outside the repo checkout with `PYTHONPATH` and `NATIVE_LU_LIB` unset. `scripts/verify_wheel.py --expected-version 1.1.0 --expected-simd neon` passed all 10 checks (`simd_level = neon`) and `examples/refactor.py` passed all 6 steps (`berr <= 3.79e-16`).

## 2. Dense GEMM Throughput on Axion (`c4a-standard-16`)

| Kernel & Shape (`pad=8`) | NEON 1T | Scalar 1T | 1T Speedup | NEON 8T | Scalar 8T | 8T Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dgemm_sub` 1024x1024x256 | 35.8 GFLOP/s | 14.3 GFLOP/s | **2.50x** | 325.6 GFLOP/s | 115.9 GFLOP/s | **2.81x** |
| `dgemm_sub` 2048x2048x512 | 35.6 GFLOP/s | 14.2 GFLOP/s | **2.51x** | 305.8 GFLOP/s | 116.0 GFLOP/s | **2.64x** |
| `dgemm_sub` 2048x2048x2048 | 35.4 GFLOP/s | 14.1 GFLOP/s | **2.51x** | 305.2 GFLOP/s | 115.3 GFLOP/s | **2.65x** |
| `sgemm_sub` 1024x1024x256 | 82.9 GFLOP/s | 3.8 GFLOP/s | **21.82x** | 655.3 GFLOP/s | 30.0 GFLOP/s | **21.84x** |
| `sgemm_sub` 2048x2048x512 | 83.5 GFLOP/s | 3.8 GFLOP/s | **21.97x** | 682.0 GFLOP/s | 30.3 GFLOP/s | **22.51x** |
| `sgemm_sub` 2048x2048x2048 | 83.0 GFLOP/s | 3.8 GFLOP/s | **21.84x** | 680.4 GFLOP/s | 30.4 GFLOP/s | **22.38x** |

## 3. Core 116 Direct NEON vs Scalar A/B (`n = 113` Matched Verified Pairs)

| Phase | GeoMean (`scalar / neon`) | Median | Min | Max | Wins / Ties / Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| `factor_ms` | **1.384x** | 1.263x | 0.913x | 2.283x | 97 / 2 / 14 |
| `refactor_ms` | **1.407x** | 1.358x | 0.867x | 2.356x | 94 / 4 / 15 |
| `total_ms` | **1.137x** | 1.052x | 0.943x | 2.017x | 90 / 9 / 14 |
| `solve_ms` | **1.022x** | 1.018x | 0.594x | 1.158x | 80 / 11 / 22 |
| `analyze_ms` | 1.001x | 1.001x | 0.909x | 1.105x | 44 / 23 / 46 |

On the Large/Hard subset (`n = 38` matched pairs), NEON delivers **1.51x** Factor, **1.54x** Refactor, and **1.19x** Total speedup over Scalar (e.g. `stomach` 2.15x factor, `twotone` 2.01x factor / 2.19x refactor, `mark3jac120` 1.91x factor).

## 4. Core 116 Head-to-Head vs ARM64 Open Baselines (8T `native_lu_neon_8t`)

| Solver | PASS | GOLD | FAIL/TO | Med `berr` | GM Factor (ms) | GM Refactor (ms) | GM Total (ms) | `native_lu_neon_8t` Speedup (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_lu_neon_8t` | **113/116** | **113/116** | 3 | 1.80e-16 | 10.67 | 9.39 | 56.27 | 1.00x (ref) |
| `native_lu_scalar_8t` | 113/116 | 113/116 | 3 | 1.78e-16 | 14.77 | 13.22 | 63.99 | **1.14x / 1.38x / 1.41x** (n=113) |
| `klu` (1T) | 84/116 | 73/116 | 32 | 6.98e-16 | 48.21 | 47.46 | 74.23 | **2.59x / 9.93x / 11.48x** (n=84) |
| `umfpack` (1T) | 105/116 | 105/116 | 11 | 8.01e-17 | 87.07 | 86.04 | 143.78 | **3.09x / 10.23x / 11.54x** (n=105) |
| `faer_8t` (8T) | 103/116 | 103/116 | 13 | 1.40e-16 | 102.95 | 87.54 | 156.32 | **3.29x / 11.25x / 10.86x** (n=103) |
| `scipy_superlu` (1T) | 97/116 | 97/116 | 19 | 1.37e-16 | 209.45 | - | 214.97 | **5.38x / 30.03x / -** (n=97) |

Raw CSVs and full per-matrix tables are saved alongside this summary in `axion_core116.csv`, `axion_core116.md`, `axion_smoke20.csv`, `axion_smoke20.md`, `gemm_neon.log`, `gemm_scalar.log`, `wheel_verify.log`, and `sysinfo.txt`.
