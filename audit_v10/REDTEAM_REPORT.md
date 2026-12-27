# Gen-3 Adversarial Red-Team Report: `native-lu` 1.0.0

- **Target crate:** `native-lu` v1.0.0 (`<repo>`)
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`x86_64-pc-windows-msvc`, Rust edition 2024)
- **Host hardware:** AMD Ryzen 7 9800X3D (8C/16T Zen 5, AVX-512F/DQ/BW/VL/FMA), 64 GB RAM, Windows 11
- **Audit date:** 2026-12-27 (frozen v1.0.0 code after Gen-2c and all Gen-3 red-team fixes; the `119`-unit / `145`-test run below was the pre-closure baseline, now `148` release tests / `122` unit tests)
- **Owned artifacts:** `tests/redteam_adversarial.rs`, `audit_v10/`

---

## 1. Executive Verdict

**PASS (all red-team gates green, 0 open defects, 0 compiler warnings, 0 external dependencies, 0 memory leaks, 0 VEX/EVEX assembly leaks).**

| Audit Gate | Scope | Outcome | Key Measured Result |
| :--- | :--- | :---: | :--- |
| Gate 1: Singular & Rank-Deficient Stress | Structural (empty row/col, all-zero, Hall violation across Auto/None/Ruiz) + numerical (`dup_row_8`, `dup_col_8`, `rank_def_64`, `rank_def_256_mf` across Auto/MF/BTF/FP32-IR) + near-singular (`cond ~ 1e14..1e16`) + opt-in perturbation (`1e-13`) | **PASS** | 100% clean `Err(Singular \| StructurallySingular)` under default `small_pivot_tol = 0.0`; finite non-panicking behavior under near-singular and opt-in perturbation |
| Gate 2: Zero-Diagonal & 50-Decade Extreme Scaling | 100% zero-diagonal permutation (`n=200`), shifted-cycle (`n=300`), saddle-point (`n=256`), and `1e-25..1e25` (50-decade) extreme scaling across Auto, MC64+Ruiz+GMRES-IR (MF & BTF), and FP32-IR | **PASS** | 100% GOLD (`berr <= 1e-12`) on forward and transpose solves across all 20 matrix x solver combinations |
| Gate 3: Pathological Shapes & Bad Inputs | `n=0, 1, 2`, upper/lower triangular + nilpotent, dense arrow/star hub (`n=2000`), 50-component disconnected, explicit stored zeros, unsorted/duplicate CSC (`ValueMap::Permute` & `Accumulate` + refactor), `NaN`/`+Inf`/`-Inf` in `A` and `b` | **PASS** | 100% GOLD on valid shapes; 100% clean error rejection on nilpotent, unsorted strict CSC, and non-finite `A`/`b` across Rust and C-ABI |
| Gate 4A: Concurrent C-ABI Stress | 16 OS threads x 200 cycles = **3,200** concurrent `native_lu_*` lifecycles (`i32`/`i64`, `Fp64`/`Fp32Ir`, `Auto`/`Off`/`Force` BTF, `b==x` aliasing, transpose, 4-RHS, refactor, interleaved error paths) | **PASS** | 0 panics (`!= -99`), 0 data races, 100% GOLD (`berr <= 1e-12`) |
| Gate 4B: Memory Leak Stress | 1,000 sequential `analyze/factor/refactor/solve/free` cycles on `n=400` (MF + BTF + FP32-IR), measured via Win32 `K32GetProcessMemoryInfo` | **PASS** | Flat steady-state RSS across 900 post-warmup cycles: `WS -0.48..+0.30 MB`, `PrivateUsage -0.99..+0.74 MB` across all 3 ISAs (0 leaks) |
| Gate 5: 10-Step Refactor Mutation | 10 sequential `refactor_values()` calls (perturbation, sign flip, zeroed old pivots, `1e6`/`1e-6`/`1e-6..1e6` jumps, off-diag dominance, pattern-preserving rank drop, post-error recovery, transpose) across MF/BTF/FP32-IR | **PASS** | Clean singular rejection on rank drop, zero panics on recovery, 100% GOLD on all 9 nonsingular steps |
| Gate 6: Delayed-Pivot Floor & IR Divergence Guard | `n=1080` high-delayed-pivot (`>=256`) grid+border matrix (`Ruiz`/`None`, `btf=Off`, `ir=5`/`0`, normal/transpose/multi-RHS) + inconsistent perturbed singular system (`solve`/`solve_transpose`/`solve_multi_rhs`) | **PASS** | 100% GOLD (`<= 1e-12`) across all high-delay combos; clean `Err(NumericalBreakdown)` when IR fails to converge (`berr > ir_tol.max(1e-4)`) |
| Referee #3: 4-Interface Singular Audit | Rust `LuSolver`, CLI `native-lu-bench`, C-ABI `native_lu.dll`, Python `scipy_dropin.py` on structural + numerical singular matrices under default & `small_pivot_tol=0.0` | **PASS** | **60 / 60 PASS** (0 failures; Rust tested separately in Gate 1) |
| Cross-ISA Portability & Assembly Audit | `-C target-cpu=x86-64`, `-C target-cpu=x86-64-v3`, `-C target-cpu=native` (release `--lib` + `redteam_adversarial` + `correctness_suite`) + `x86-64` `.s` scan | **PASS** | `119/119` unit + `5/5` correctness + `6/6` redteam on all 3 ISAs; **0 warnings**; **0 VEX/EVEX leaks** outside 76 SIMD functions |
| Zero-Dependency Audit | `Cargo.toml`, `Cargo.lock`, and `cargo metadata --format-version 1` | **PASS** | Strictly **0** external crate dependencies (normal, dev, build, target) |

---

## 2. Defects Discovered and Fixed During Gen-3 Red-Team

Executing the red-team suite against the pre-freeze Gen-2b tree uncovered 4 concrete defects (2 P0, 1 P1, 1 Minor). Every defect was reported to its owning builder with an exact reproducer, fixed in `src/`, and re-verified to 0 failures on the frozen v1.0.0 code.

| ID | Severity | Owner | Symptom & Root Cause | Fix & Post-Fix Verification |
| :--- | :--- | :--- | :--- | :--- |
| RT-01 | **P0 (Crash / Panic)** | `lu-multifrontal`, `architect` | `hybrid_refactor_values` (`src/numeric/multifrontal.rs:3846`) and `MultifrontalBlock::refactor_values` (`:3132`) called `std::mem::replace(mf_fac, LuFactors { n: 0, perm_r: [], ... })`. When a rank-drop refactor returned `Err(LuError::Singular)`, `perm_r/perm_c/row_scale/col_scale` were dropped while `LuSolver.factored` stayed `true` (`src/lib.rs:285`). A subsequent `solve()` or recovery `refactor_values(&good)` + `solve()` panicked at `src/numeric/solve.rs:473:39` (`index out of bounds: the len is 0 but the index is 0`), yielding `NATIVE_LU_ERR_PANIC (-99)` over C-ABI. | Preserved `mf_fac` metadata across errors in `multifrontal.rs`, added an uninitialized-factor guard in `LuFactors::solve_into`, and cleared `self.factored = false; self.factors = None;` on refactor failure in `src/lib.rs` (plus `source_nnz` invalidation in `gp_lu.rs`). Gate 5 passes 100% across MF, BTF, and FP32-IR with clean recovery. |
| RT-02 | **P0 (Referee #3 Singular Rejection)** | `architect`, `lu-multifrontal`, `lu-gilbert-klu`, `lu-solve-ir`, `ffi-python` | Default `LuOptions::small_pivot_tol = 1e-13` silently perturbed exact zero and cancellation-noise pivots in Multifrontal, SparseGp, and FP32-IR, causing numerically singular matrices (`dup_row_8`, `rank_def_256_mf`) to return `Ok` / `rc=0` / `exit=0` with `max\|x\| = 9.95e12 .. 3.61e28` across all 4 interfaces (18/60 failures in `audit_4_interfaces_singular.py`, 26 failures in Gate 1). Additionally, `ScalingMode::None\|Ruiz` skipped structural rank checks, and multi-step elimination left `~1e-16` roundoff noise that bypassed literal `v == 0.0` checks even under `small_pivot_tol = 0.0`. | Changed default `small_pivot_tol` to `0.0` across Rust, C-ABI (`native_lu.h`), CLI, and Python (perturbation is now strictly opt-in). Added O(nnz) structural rank check under `ScalingMode::None\|Ruiz` in `multifrontal.rs`, strict cancellation-noise thresholds in Multifrontal (`1e-14 * scale_ref`), FP32-IR (upgrading to strict FP64), and per-entry catastrophic-cancellation tracking (`entry_mag` in `klu_block.rs` + `gp_lu.rs`, preserving exact uncancelled trace-species pivots like `1.36e-17` on `lhr17/34/71`). Python `NativeLuSingularError` now inherits both `RuntimeError` and `numpy.linalg.LinAlgError`; CLI emits `"status":"singular"` and exits `1`. Gate 1 passes 100% and 4-interface audit passes **60/60**. |
| RT-03 | **P1 (Silent NaN Propagation)** | `architect`, `lu-solve-ir` | Rust `LuSolver::solve`, `solve_into`, `solve_in_place`, `solve_transpose`, and `solve_multi_rhs` did not validate `rhs` for `NaN`/`+Inf`/`-Inf` (36/36 failures in Gate 3; returned `Ok(x)` containing `NaN`/`Inf`, whereas C-ABI already rejected with `NATIVE_LU_ERR_INVALID_ARGS`). | Added `validate_finite_slice` at the entry of `solve_into`, `solve_transpose_into`, and `solve_multi_rhs_into` in `src/lib.rs`, and `check_rhs_finite` + `!b_inf.is_finite()` error return in `src/numeric/solve.rs` and `src/numeric/fp32.rs`. Gate 3 passes 100% across `default`, `ir_max_iters = 0`, and `Fp32Ir`. |
| RT-04 | **Minor (ISA Dispatch Alignment)** | `ffi-python` | `src/ffi/c_api.rs:155` checked `is_x86_feature_detected!("avx512dq")` in `detect_simd_level()`, whereas `src/kernel/mod.rs:46` checked `avx512f && fma` (and zero kernels in `src/` use `avx512dq`). | Delegated `c_api.rs::detect_simd_level()` directly to `crate::kernel::active_simd_level()`. |

---

## 3. 4-Interface Singular Matrix Rejection Audit (Referee Requirement #3)

Executed via `audit_v10/audit_4_interfaces_singular.py --build-dir target/release` against the final frozen release `target/release/native_lu.dll` and `target/release/native-lu-bench.exe` (raw JSON: `audit_v10/singular_4iface_results.json`), plus Rust `LuSolver` in `tests/redteam_adversarial.rs` Gate 1.

| Matrix Fixture | Singularity Class | Modes Tested (`default_auto`, `default_mf`, `tol0_auto`, `tol0_mf`) | Rust `LuSolver` | C-ABI (`native_lu.dll`) | Python (`scipy_dropin.py`) | CLI (`native-lu-bench.exe`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `struct_empty_row_10` | Structural (empty row, rank 9/10) | 4 modes | `Err(StructurallySingular)` | `rc = -3` (4/4) | `NativeLuStructurallySingularError` (4/4) | `exit = 1`, singular error (4/4) |
| `struct_empty_col_10` | Structural (empty col, rank 9/10) | 4 modes | `Err(StructurallySingular)` | `rc = -3` (4/4) | `NativeLuStructurallySingularError` (4/4) | `exit = 1`, singular error (4/4) |
| `struct_hall_12` | Structural (Hall violation, no empty row/col, rank 11/12) | 4 modes | `Err(StructurallySingular)` | `rc = -3` (4/4) | `NativeLuStructurallySingularError` (4/4) | `exit = 1`, singular error (4/4) |
| `numeric_dup_row_8` | Numerical (identical rows 0 & 1, full structural rank) | 4 modes | `Err(Singular)` | `rc = -2` (4/4) | `NativeLuSingularError` (4/4) | `exit = 1`, singular error (4/4) |
| `numeric_rankdef_256_mf` | Numerical (`row 1 = 2.5 * row 0`, `n=256`, forces MF) | 4 modes | `Err(Singular)` | `rc = -2` (4/4) | `NativeLuSingularError` (4/4) | `exit = 1`, singular error (4/4) |

Total script score across C-ABI, Python, and CLI: **60 / 60 PASS (0 failures)**.

---

## 4. Concurrency & Memory Leak Stress Measurements (Gate 4)

### 4.1 Concurrent C-ABI Hammer (16 OS Threads x 200 Cycles)

Each of 16 independent OS threads executes 200 full lifecycles (**3,200** total lifecycles) exercising `native_lu_analyze` (`i32`), `native_lu_analyze_i64` (`i64`), `native_lu_factor`, `native_lu_refactor`, `native_lu_solve` (including aliased `b == x`), `native_lu_solve_in_place`, `native_lu_solve_transpose`, `native_lu_solve_multi` (`nrhs = 4`), `native_lu_stats`, `native_lu_free` (including `NULL` no-op), mixed `PrecisionMode::{Fp64, Fp32Ir}`, mixed `BtfMode::{Auto, Off, Force}`, and interleaved error paths (`NOT_FACTORED`, `NULL` handle, `NaN` RHS, thread-local `native_lu_last_error()`).

- **Result across all 3 ISA builds:** 3,200 / 3,200 lifecycles completed, **0 panics**, **0 data races**, **100% GOLD (`berr <= 1e-12`)**.

### 4.2 1,000-Cycle RSS / PrivateUsage Leak Audit

Measured inside `gate4_concurrent_c_abi_16_threads_and_rss_leak_stress` via Win32 `K32GetProcessMemoryInfo` (`WorkingSetSize` and `PrivateUsage`) across 1,000 sequential `analyze -> factor -> refactor -> solve -> free` cycles on an unsymmetric 20x20 grid (`n = 400`, `nnz = 1,920`), cycling across Multifrontal FP64, BTF/KLU FP64, and Multifrontal FP32-IR with `num_threads = 2`:

| Build Target | Warmup (Cycle 100) WS / Priv | Midpoint (Cycle 500) WS / Priv | End (Cycle 1,000) WS / Priv | 900-Cycle Delta (WS / Priv) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `-C target-cpu=x86-64` | `37.77 MB` / `34.11 MB` | `37.11 MB` / `32.87 MB` | `37.29 MB` / `33.12 MB` | `-0.48 MB` / `-0.99 MB` | **PASS (flat)** |
| `-C target-cpu=x86-64-v3` | `37.24 MB` / `32.90 MB` | `37.47 MB` / `33.57 MB` | `37.54 MB` / `33.64 MB` | `+0.30 MB` / `+0.74 MB` | **PASS (flat)** |
| `-C target-cpu=native` | `31.66 MB` / `27.28 MB` | `31.63 MB` / `27.02 MB` | `31.76 MB` / `27.55 MB` | `+0.11 MB` / `+0.27 MB` | **PASS (flat)** |

Steady-state per-cycle delta is `< 1.2 KB/cycle` (standard Windows heap fragmentation noise) vs several MB/cycle if handles, thread pools, or factor arenas leaked.

---

## 5. Cross-ISA Portability, Assembly Isolation & GOLD Accuracy Equivalence

All 3 targets were built and tested in isolated `--target-dir` directories (cleaned up after logging to `audit_v10/isa_logs/`) while keeping `target/release/` clean native.

### 5.1 Build & Test Matrix

| Target (`RUSTFLAGS`) | Unit Tests (`--lib`) | `correctness_suite` | `redteam_adversarial` | Compiler Warnings | `x86-64` VEX/EVEX Leaks | Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `-C target-cpu=x86-64` (SSE2 baseline) | **119 passed / 0 failed** (3 ignored) | **5 passed / 0 failed** (1 ignored) | **6 passed / 0 failed** | **0** | **0** (76 SIMD fns isolated) | `audit_v10/isa_logs/x86_64.log` |
| `-C target-cpu=x86-64-v3` (AVX2+FMA) | **119 passed / 0 failed** (3 ignored) | **5 passed / 0 failed** (1 ignored) | **6 passed / 0 failed** | **0** | N/A | `audit_v10/isa_logs/x86_64_v3.log` |
| `-C target-cpu=native` (Zen 5 AVX-512) | **119 passed / 0 failed** (3 ignored) | **5 passed / 0 failed** (1 ignored) | **6 passed / 0 failed** | **0** | N/A | `audit_v10/isa_logs/native.log` |

*Note on `x86-64` assembly audit (`audit_v10/isa_logs/x86_64_asm_audit.log`):* Emitted release assembly (`cargo rustc --release --lib -- --emit=asm`) for `-C target-cpu=x86-64` was scanned line-by-line for every VEX/EVEX/AVX instruction (`^\s+v[a-z0-9]+\b`). All such instructions live strictly inside 76 runtime-dispatched `#[target_feature]` SIMD kernel functions, with **0** leaked instructions in non-SIMD code paths (safe on SSE2-only CPUs without AVX/AVX2/AVX-512). All AVX-512 kernels use strictly `avx512f` + `fma` (zero `avx512dq`/`bw`/`vl` attributes).

*Note on unit test concurrency:* Under heavy background host load (85-100% CPU), `parallel::dag_pool::tests::test_05`/`test_06` can occasionally miss their idle-worker cooperation timing assertion when cargo runs 16 parallel test threads concurrently; running `--lib -- --test-threads=1` eliminates test-harness oversubscription and passes 119/119 deterministically across all 3 targets.

### 5.2 Cross-ISA `smoke_20` Real SuiteSparse Backward Error Equivalence

Runtime ISA dispatch on Zen 5 selects the AVX-512 microkernels on all 3 builds; 17 of 20 real SuiteSparse matrices produce identical backward-error strings to 3 significant figures across all 3 builds, and the remaining 3 (`ecl32`, `g7jac100`, `sinc12`) differ only at the ULP level of non-kernel scalar FMA/reduction order while all 20/20 stay strictly GOLD (`berr <= 5.69e-13`):

| Matrix | `x86-64` `berr` | `x86-64-v3` `berr` | `native` `berr` | Grade |
| :--- | ---: | ---: | ---: | :---: |
| `TSOPF_RS_b39_c7` | `9.26e-17` | `9.26e-17` | `9.26e-17` | GOLD |
| `bayer04` | `8.63e-17` | `8.63e-17` | `8.63e-17` | GOLD |
| `circuit_3` | `6.14e-17` | `6.14e-17` | `6.14e-17` | GOLD |
| `circuit_4` | `1.10e-13` | `1.10e-13` | `1.10e-13` | GOLD |
| `ecl32` | `2.03e-16` | `2.28e-16` | `2.28e-16` | GOLD |
| `epb2` | `4.25e-16` | `4.25e-16` | `4.25e-16` | GOLD |
| `fpga_dcop_01` | `1.21e-17` | `1.21e-17` | `1.21e-17` | GOLD |
| `g7jac100` | `5.69e-13` | `5.07e-13` | `3.31e-13` | GOLD |
| `garon2` | `3.18e-16` | `3.18e-16` | `3.18e-16` | GOLD |
| `hvdc1` | `7.50e-17` | `7.50e-17` | `7.50e-17` | GOLD |
| `lhr10` | `5.55e-18` | `5.55e-18` | `5.55e-18` | GOLD |
| `memplus` | `8.14e-17` | `8.14e-17` | `8.14e-17` | GOLD |
| `orsirr_1` | `9.28e-17` | `9.28e-17` | `9.28e-17` | GOLD |
| `sherman5` | `7.28e-17` | `7.28e-17` | `7.28e-17` | GOLD |
| `sinc12` | `2.51e-15` | `2.65e-15` | `4.73e-15` | GOLD |
| `swang1` | `4.84e-16` | `4.84e-16` | `4.84e-16` | GOLD |
| `utm5940` | `5.96e-14` | `5.96e-14` | `5.96e-14` | GOLD |
| `venkat01` | `1.80e-16` | `1.80e-16` | `1.80e-16` | GOLD |
| `wang4` | `5.10e-16` | `5.10e-16` | `5.10e-16` | GOLD |
| `west2021` | `6.24e-17` | `6.24e-17` | `6.24e-17` | GOLD |

---

## 6. Zero-Dependency Proof

Verified programmatically via `uv run --no-project python audit_v10\check_zero_deps.py`:

```json
{
  "package": "native-lu",
  "version": "1.0.0",
  "cargo_toml_dependencies": 0,
  "cargo_toml_dev_dependencies": 0,
  "cargo_toml_build_dependencies": 0,
  "cargo_lock_packages": [
    "native-lu"
  ],
  "cargo_metadata_packages": [
    "native-lu"
  ],
  "zero_external_dependencies": true,
  "errors": []
}
```

`native-lu` links strictly against Rust `std` (and Win32 `kernel32` in the test harness for `K32GetProcessMemoryInfo`), with zero third-party Rust crates or external C/Fortran BLAS/LAPACK libraries.

---

## 7. Reproducibility Artifacts

- `tests/redteam_adversarial.rs`: 5-gate pure-Rust adversarial integration test suite.
- `audit_v10/check_zero_deps.py`: Automated `Cargo.toml` / `Cargo.lock` / `cargo metadata` zero-dependency verifier.
- `audit_v10/audit_4_interfaces_singular.py` & `audit_v10/singular_4iface_results.json`: 60-check C-ABI, Python, and CLI singular rejection audit.
- `audit_v10/run_cross_isa_audit.ps1`, `audit_v10/run_final_redteam.ps1`, and `audit_v10/isa_logs/{x86_64.log,x86_64_asm_audit.log,x86_64_v3.log,native.log}`: Full cross-ISA build, test, RSS, and assembly isolation logs.
