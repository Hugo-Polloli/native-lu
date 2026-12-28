# Changelog

All notable changes to `native-lu` are documented in this file.

## [1.1.0] - 2026-12-28

### Packaging, Examples, and Benchmarks

- **Python binary wheel packaging (`pyproject.toml`, `scripts/build_wheel.py`, `scripts/verify_wheel.py`, `.github/workflows/wheels.yml`)**:
  - Fixed shared library discovery precedence in `python/native_lu/_ffi.py`: `NATIVE_LU_LIB` override first, bundled `native_lu/_libs/` second, developer `target/release/` fallback third, system library lookup fourth. Added `loaded_library_path()` and package `__version__ = "1.1.0"`.
  - Added stdlib-only wheel builder producing `py3-none-win_amd64` and `py3-none-manylinux_2_28_x86_64` wheels bundling the portable baseline `-C target-cpu=x86-64` Rust `cdylib` (preserving runtime AVX2/AVX-512 dispatch, zero Rust dependencies, declaring `numpy` and `scipy`).
  - Added GitHub Actions workflow `.github/workflows/wheels.yml` building, auditing (`<= GLIBC_2.28`), and clean-venv verifying Windows and Linux wheels outside the checkout (10 checks: versions, bundled binary path, solve, refactor, multi-RHS, transpose, complex RHS, singular rejection, pattern reanalysis, and failure recovery).
- **Runnable refactor examples (`examples/refactor.rs`, `examples/refactor.py`, `.github/workflows/ci.yml`, `.github/workflows/wheels.yml`)**:
  - Added Rust and Python changing-values refactorization examples asserting normwise backward error `<= 1e-12` before and after `refactor_values()` / `lu.refactor(...)` (`examples/refactor.rs` runs in `ci.yml`; `examples/refactor.py` runs in `wheels.yml`).
- **End-to-end Python changing-values refactor benchmark (`benches/bench_python_refactor.py`, `benches/results_python_refactor.csv`, `benches/amd_epyc_turin/results_python_refactor_epyc.csv`)**:
  - Measures 10 changing-value solves (including Python update/conversion, factorization/refactorization, and solve) on a 4-size deterministic nonsymmetric Jacobian family and all 22 chemical-process matrices (`OPENBLAS=MKL=OMP=1`).
  - On AMD Ryzen 7 9800X3D (Windows): `native_lu_refactor_8t` leads `scipy_splu_rebuild` by **6.92x G / 9.52x W** (`0.34s vs 3.23s`, `4/4` wins) on generated Jacobians and **5.83x G / 12.77x W** (`11.07s vs 141.28s`, `20/20` wins; SciPy timed out on 2/22) on `chem_22`, and beats `native_lu_rebuild_8t` by **4.20x G / 4.28x W** (generated) and **3.76x G / 2.78x W** (`chem_22`).
  - On AMD EPYC 9B45 Turin (Linux): `native_lu_refactor_8t` leads `scipy_splu_rebuild` by **8.28x G / 11.89x W** (`0.26s vs 3.05s`, `4/4` wins) on generated Jacobians and **6.71x G / 16.11x W** (`8.51s vs 137.07s`, `20/20` wins) on `chem_22`.

### Preprocessing & Ordering Improvements

- **MC64 budgeted reverse-orientation (`A^T`) probe (`src/preproc/mc64.rs`)**: When warmed Dijkstra spends more than 2 full matrix scans with more than 50% of augmentations remaining, probes `A^T` under a 4-scan budget and swaps duals/permutations back when full rank (`mosfet2` Dijkstra scans drop `62.7M -> 1.9M`).
- **Adaptive ND dense-separator guard (`src/ordering/nd_aat.rs`)**: Applies bulk dense-row stripping only when `dense_count^2 <= g.n`, avoiding oversized trailing hub separators (`pre2` L+U nonzeros `-19.4%`, FLOPs `-38.5%`).
- Added unit tests for reverse-orientation MC64 dual feasibility/complementary slackness/bijectivity, the `d^2 <= n` dense separator guard, and dense `n = 2000` ND leaf fallback (`151/151` release tests pass, `0` warnings).

### 8-Thread Server Certifications (`native-lu 1.1.0` vs Intel oneMKL PARDISO 2026.3, 60 s timeout, 3v3 refactors; 0 exceptions for default `iparm[23]=0`, 1 refactor iteration for `mkl_pardiso_8t_ip24_10` on held-out `torso3`)

- **AMD EPYC 9B45 (Turin Zen 5, `c4d-standard-16`, 8C/16T, Ubuntu 24.04; `benches/amd_epyc_turin/EPYC_SUMMARY.md`)**:
  - Core 116 (`113/116` GOLD, `n=103` pairs): Cold **1.52x G / 1.21x W** (`18.01s vs 21.77s`, `90/103` wins); `T10` **1.63x G / 1.39x W** (`93/103` wins).
  - Validation 48 (`46/46` GOLD, `n=42` pairs): Cold **1.57x G / 1.28x W** (`10.89s vs 13.97s`, `36/42` wins); `T10` **1.52x G / 1.41x W** (`37/42` wins).
- **Intel Xeon Platinum 8581C (Emerald Rapids, `c4-standard-16`, 8C/16T, Ubuntu 24.04, MKL AVX-512 verified; `benches/intel_xeon_8581c/INTEL_SUMMARY.md`)**:
  - Core 116 (`113/116` GOLD, `n=102` pairs): Cold **1.27x G / 1.01x W** (`25.79s vs 25.93s`, `60/102` wins — at parity / slightly ahead in summed wall time); `T10` **1.23x G / 1.03x W** (`124.59s vs 128.91s`, `67/102` wins).
  - Validation 48 (`46/46` GOLD, `n=43` pairs): Cold **1.32x G / 1.04x W** (`14.48s vs 15.00s`, `23/43` wins); `T10` **1.19x G / 1.06x W** (`92.08s vs 97.98s`, `26/43` wins).

## [1.0.0] - 2026-12-26

Initial public release of `native-lu`, a pure-Rust, zero-dependency, AVX-512 and multi-threaded general unsymmetric sparse direct LU solver (`PAQ = LU`).

### Solver Architecture

- Matrix formats and preprocessing (`src/matrix.rs`, `src/preproc/`):
  - General square and rectangular 0-based CSC (`CscMatrix`), CSR (`CsrMatrix`), triplet assembly (`TripletMatrix`), Matrix Market I/O, SpMV, exact `||A||_inf`, and normwise backward error evaluation.
  - Duff-Koster MC64 Job 5 maximum-product bipartite matching and dual scaling (`mc64.rs`) featuring an O(nnz) diagonal fast path, ratio-domain Phase 1 without unconditional logarithms, lazy per-column log-cost evaluation for Dijkstra, greedy tight-edge matching, Hopcroft-Karp tight-edge augmentation, compact `u32` indexed binary min-heap shortest augmenting paths with fallback Ruiz warm-start, Hall-component dead-row pruning, and reusable `Mc64Workspace`.
  - Iterative `L_inf` Ruiz row and column equilibration (`equilibrate.rs`) with Pass-0 norm reuse, branchless `fmax_fast` loops, and single-barrier parallel sweeps (`nnz >= 250,000`), plus automatic scaling dispatch (`ScalingMode::Auto`).
- BTF decomposition and fill-reducing orderings (`src/ordering/`):
  - Dulmage-Mendelsohn Block Triangular Form via iterative (stack-safe) Tarjan SCC (`btf.rs`), inline `1x1` singleton handling, compact extracted diagonal blocks with `val_map` indices into `A.values`, and `BtfMode::Auto` bypass for irreducible matrices.
  - Pure-Rust COLAMD (`colamd.rs`), AMD on `G(P_m A + (P_m A)^T)` (`amd_aat.rs`), parallel Multilevel Nested Dissection on `G(P_m A + (P_m A)^T)` (`nd_aat.rs`), exact identical-adjacency graph compression, and automatic graph-based ordering selector (`mod.rs`).
- Symbolic analysis (`src/symbolic/`):
  - Symmetric-envelope and column elimination trees (`etree.rs`), parallel nnz-balanced bucket edge construction for large graphs (`nnz >= 250,000`), postordering, Gilbert-Ng-Peyton column counts, and relaxed supernode amalgamation (`supernode.rs`, default `supernode_relax = 16`).
- Dense frontal kernels and SIMD microkernels (`src/kernel/`):
  - Runtime-dispatched BLIS-packed rectangular GEMM (`gemm_avx512.rs`, NN/NT/TN layouts, 2D tiled and parallel execution): AVX-512 (`avx512f,fma`) `24x8` FP64 and `48x8` FP32 ZMM register-blocked microkernels with 8x K-unrolling and in-register `8x8` transpose packers; AVX2 (`avx2,fma`) `8x6` FP64 and `16x6` FP32 YMM microkernels; portable `4x4` scalar fallback.
  - Blocked threshold-pivoted rectangular frontal panel LU, blocked TRSM, TRSV, and GEMV in both `f64` and `f32` (`dense_lu.rs`).
- Hybrid numeric factorization and solves (`src/numeric/`, `src/parallel/`):
  - Lock-free Chase-Lev work-stealing DAG pool (`dag_pool.rs`) with assembly-tree scheduling and nested 2D intra-front parallelism.
  - KLU-style BTF orchestrator (`klu_block.rs`) extracting unscaled diagonal blocks to eliminate global off-diagonal scaling distortion, dispatching `1x1` singletons, locally row-equilibrated contiguous-arena dense LU for small blocks (`dim <= 64`) with per-entry catastrophic-cancellation tracking, Gilbert-Peierls left-looking sparse LU (`gp_lu.rs`) with zero-DFS `refactor_same_pivots()` and automatic pivot-growth fallback, and parallel per-block locally equilibrated AVX-512 multifrontal factorization on large dense irreducible blocks, with `Arc`-shared zero-clone block plans on fresh `factor()`.
  - Parallel bottom-up supernodal rectangular multifrontal engine (`multifrontal.rs`) with inter-nodal delayed-pivot promotion, dynamic delayed-pivot anti-bloat guard on large fronts, parallel `UnsymPermMap::build_par`, 64-byte aligned frontal buffers, single-child `DirectDense` zero-pack handoff, adaptive temporal/non-temporal AVX-512 stores (80 MiB L3 threshold), strict singular rejection by default (`small_pivot_tol = 0.0`), and reusable `FactorWorkspace` (`workspace.rs`) for zero-allocation `refactor_values()`.
  - Vectorized forward/backward, transpose (`A^T x = b`), and multi-RHS BLAS-3 solves with caller-owned `SolveWorkspace`, finite-RHS validation across all entry points, classical FP64 iterative refinement, and Carson-Higham right-preconditioned equilibrated DD-GMRES-IR with unequilibrated fallback (`solve.rs`).
  - Opt-in mixed-precision FP32 multifrontal factorization (`PrecisionMode::Fp32Ir`, `fp32.rs`) using AVX-512 `48x8` SGEMM, dynamic `f64` RHS normalization, and FP64 GMRES-IR refinement.

### C-ABI v1.0, Language Bindings, and CLI

- Stable C-ABI v1.0 (`src/ffi/c_api.rs`, `include/native_lu.h`):
  - 16 exported C symbols (`sizeof(NativeLuOptions) == 64`, `sizeof(NativeLuStats) == 136`) with `catch_unwind` panic guards, thread-local `native_lu_last_error()`, both `int32_t` and `int64_t` CSC index analysis entry points, `native_lu_refactor`, `native_lu_solve_in_place`, `native_lu_solve_transpose`, `native_lu_solve_multi`, and optional explicit `(L, U)` CSC extraction.
- Python / SciPy drop-in (`python/native_lu/`):
  - Zero-copy `ctypes` wrapper (`_ffi.py`) plus `scipy.sparse.linalg`-compatible `splu`, `spsolve`, `factorized`, and `NativeSuperLU` (`scipy_dropin.py`) with `.refactor()` fast path and complex-RHS support.
- Julia adapter (`adapters/julia/NativeLU.jl`):
  - Idiomatic `LinearAlgebra` / `SparseArrays` `NativeLuFactorization` supporting `lu`, `lu!`, `refactor!`, `ldiv!`, `\`, `transpose(F) \ b`, multi-RHS matrices, `Int32`/`Int64` CSC, and atomic GC finalization.
- Benchmark and verification CLI (`native-lu-bench`, `src/bin/bench_cli.rs`):
  - Matrix Market runner with `--threads`, `--precision fp64|fp32`, `--ordering`, `--btf`, `--scaling`, `--warmup`, `--repeats`, `--refactor-iters`, `--rhs`, `--dump-x`, and `--json`.

### Verification and Benchmark Record

- Frozen release regression and red-team gates (`audit_v10/REDTEAM_REPORT.md`, `rustc 1.100.0`, 0 compiler warnings, strictly 0 external crate dependencies):
  - 148 passing fresh-clone release tests: 122 unit (`--lib`), 7 BTF/MC64 (`tests/btf_mc64_tests.rs`), 5 correctness (`tests/correctness_suite.rs`), 3 FFI/Python (`tests/ffi_tests.rs`), 5 kernel accuracy/throughput (`tests/kernel_bench.rs`), and 6 adversarial red-team gates (`tests/redteam_adversarial.rs`, including Gate 6 delayed-pivot floor and IR divergence guard), plus 5 `#[ignore]` tests (3 microbenchmarks and 2 optional SuiteSparse `.mtx` suites including 20/20 `smoke_20` GOLD).
  - 60/60 4-interface singular rejection audit (`audit_v10/audit_4_interfaces_singular.py`) across Rust, C-ABI, Python `scipy_dropin.py`, and CLI `native-lu-bench.exe` under default `small_pivot_tol = 0.0`.
  - 16-thread x 200-cycle (3,200 concurrent C-ABI lifecycles) stress test with 0 panics, 0 races, and 100% GOLD; 1,000-cycle RSS audit showing flat steady-state memory (0 memory leaks).
  - Cross-ISA audit (`-C target-cpu=x86-64`, `x86-64-v3`, `native`): 122/122 unit + 20/20 `smoke_20` GOLD on all 3 builds, with 0 VEX/EVEX assembly leaks outside runtime-dispatched SIMD functions on baseline `x86-64`.
- Sealed 116-matrix core + 48-matrix file-disjoint validation SuiteSparse benchmarks (`BENCHMARK_REPORT.md`, `benches/results_116_v10.csv`, `benches/results_heldout_v10.csv`, `benches/bench_env_v10.json`, `benches/bench_env_heldout_v10.json`, `benches/mkl_dgemm_amd_cap.json`, `benches/intel_xeon_8581c/`):
  - AMD Ryzen 7 9800X3D Core 116 (TRUE SEALED, `quiet_verified = true`, pinned physical 8C, 9 solvers; same-session 60 s timeout and equal 3v3 refactor repeats for `native-lu` and MKL with `0` exceptions; merged rows for KLU/UMFPACK/`faer`/SuperLU under 30 s timeout and cuDSS): default FP64 `native_lu_8t` achieves **113/116 GOLD** (99.1% GOLD on 114 structurally nonsingular matrices, median `berr = 1.80e-16`), outperforming Intel MKL PARDISO 8T (MKL dispatches AVX2 kernels on this CPU: `525.2-544.6` vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s` 8T DGEMM; `iparm[7]=2` IR cap) by **1.29x geomean Total** (median `1.14x`, summed wall time `1.05x` at `18.69s vs 19.59s`; summed Solve `2.27x` at `0.54s vs 1.23s`) / **1.25x Analyze / 1.11x Factor / 1.40x Refactor / 1.93x Solve** (`n=102`, `69/102` wins; Large/Hard `n=43`: **1.13x Tot / 1.19x Fac / 1.38x Ref / 1.90x Slv**), NVIDIA RTX 3070 cuDSS by **4.73x Tot / 1.68x Fac / 1.89x Ref**, UMFPACK 1T by **2.91x / 9.43x / 13.93x**, KLU 1T by **2.19x / 8.21x / 12.38x** (Circuits Total `1.10x` geomean, `9/24` wins, `0.82x` median), `faer 0.24.4` 8T by **4.67x / 17.01x / 20.69x**, and SciPy/SuperLU 1T by **4.16x / 21.21x**. Opt-in FP32-IR (`native_lu_8t_fp32`, 113/116 GOLD) is **1.16x** faster on Refactor overall (`1.56x` on the 40 true-`fp32` matrices) and **1.13x** faster on Large/Hard Refactor than FP64.
  - AMD Ryzen 7 9800X3D Validation 48 (same-session equal 60 s timeout & 3v3 refactor repeats for `native-lu` and both MKL configs, disjoint by name & hash; excluding 8 pattern-shared matrices leaves Total at `1.53x`): `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD** (`med berr = 1.40e-16` FP64, `1.62e-16` FP32-IR; cleanly rejecting `bips07_1998` [numerically singular] and `bips07_2476` [structurally singular]), leading MKL `iparm[23]=0` by **1.56x Total** (`1.52x` median, `35/42` wins, `1.26x` summed wall time, `1.94x` Solve; Large/Hard `1.56x` Total) and MKL `iparm[23]=10` by **1.57x Total** (`34/38` wins).
  - Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, AVX-512 DGEMM verified via `MKL_VERBOSE=1` at `614.2-619.6` median / `636.6 GFLOP/s` peak 8T DGEMM, same-session interleaved across all 5 solvers, equal 60 s timeout & strict 3v3 refactor repeats with `0` exceptions):
    - Core 116 (`lu_116_intel.csv`): `native_lu_8t` and `native_lu_8t_fp32` both achieve **113/116 GOLD** (`med berr = 1.74e-16` FP64) vs MKL `iparm[23]=0` **104/116 PASS (102 GOLD)**, leading every phase in geomean: Cold **1.20x Total** (median `1.05x`, `53/102` wins, summed wall time `27.00s vs 25.93s` = `0.96x`, summed Solve `1.39x` at `0.83s vs 1.16s`) / **1.23x Analyze / 1.05x Factor / 1.11x Refactor / 1.24x Solve** (`74/102` wins; Large/Hard `1.02x` Total / `1.31x` Solve); reuse `T10` `1.16x` geomean / `0.95x` summed (`64/102` wins).
    - Validation 48 (`lu_heldout48_intel.csv`, excluding 8 pattern-shared matrices leaves Total `1.26x` GM / `1.05x` summed, `T10` `1.08x` GM / `1.05x` summed): `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD**, leading MKL `iparm[23]=0` on both geomean and summed wall time: Cold **1.27x Total** (median `1.06x`, `23/43` wins, summed `14.97s vs 15.45s` = `1.03x`, `1.16x` Solve; Large/Hard **1.11x Total / 1.32x Factor / 1.31x Refactor / 1.28x Solve**); reuse `T10` **1.11x** geomean / **1.03x** summed (`24/43` wins).
