# Changelog

All notable changes to `native-lu` are documented in this file.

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
  - 145 passing fresh-clone release tests: 119 unit (`--lib`), 7 BTF/MC64 (`tests/btf_mc64_tests.rs`), 5 correctness (`tests/correctness_suite.rs`), 3 FFI/Python (`tests/ffi_tests.rs`), 5 kernel accuracy/throughput (`tests/kernel_bench.rs`), and 6 adversarial red-team gates (`tests/redteam_adversarial.rs`, including Gate 6 delayed-pivot floor and IR divergence guard), plus 5 `#[ignore]` tests (3 microbenchmarks and 2 optional SuiteSparse `.mtx` suites including 20/20 `smoke_20` GOLD).
  - 60/60 4-interface singular rejection audit (`audit_v10/audit_4_interfaces_singular.py`) across Rust, C-ABI, Python `scipy_dropin.py`, and CLI `native-lu-bench.exe` under default `small_pivot_tol = 0.0`.
  - 16-thread x 200-cycle (3,200 concurrent C-ABI lifecycles) stress test with 0 panics, 0 races, and 100% GOLD; 1,000-cycle RSS audit showing flat steady-state memory (0 memory leaks).
  - Cross-ISA audit (`-C target-cpu=x86-64`, `x86-64-v3`, `native`): 119/119 unit + 20/20 `smoke_20` GOLD on all 3 builds, with 0 VEX/EVEX assembly leaks outside runtime-dispatched SIMD functions on baseline `x86-64`.
- Sealed 116-matrix core + 48-matrix unseen held-out SuiteSparse benchmarks (`BENCHMARK_REPORT.md`, `benches/results_116_v10.csv`, `benches/results_heldout_v10.csv`, `benches/bench_env_v10.json`, `benches/bench_env_heldout_v10.json`, `benches/mkl_dgemm_amd_cap.json`, `benches/intel_xeon_8581c/`):
  - AMD Ryzen 7 9800X3D Core 116 (TRUE SEALED, `quiet_verified = true`, pinned physical 8C, 9 solvers; 60 s timeout for `native-lu`/MKL, 30 s for KLU/UMFPACK/`faer`/SuperLU; `native-lu` ran 10 refactor repeats on 77 matrices vs 3 for baselines and 696/1,044 baseline rows came from an earlier sealed session on the same code): default FP64 `native_lu_8t` achieves **113/116 GOLD** (99.1% GOLD on 114 structurally nonsingular matrices, median `berr = 1.68e-16`), outperforming Intel MKL PARDISO 8T (MKL dispatches AVX2 kernels on this CPU: `525.2-544.6` vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s` 8T DGEMM; `iparm[7]=2` IR cap) by **1.90x geomean Total** (median `1.53x`, summed wall time `1.35x` at `26.7s vs 36.1s`; summed Solve `0.92x` due to `pre2`) / **1.71x Analyze / 1.88x Factor / 2.13x Refactor / 3.03x Solve** (`n=102`, `87/102` wins; Large/Hard `n=47`: **1.81x Tot / 2.19x Fac / 2.15x Ref / 3.02x Slv**), NVIDIA RTX 3070 cuDSS by **4.47x Tot / 1.55x Fac / 1.85x Ref**, UMFPACK 1T by **2.86x / 9.07x / 14.07x**, KLU 1T by **2.14x / 7.91x / 12.72x** (Circuits Total `1.05x` geomean, `9/24` wins, `0.74x` median), `faer 0.24.4` 8T by **4.61x / 16.54x / 21.06x**, and SciPy/SuperLU 1T by **4.10x / 20.62x**. Opt-in FP32-IR (`native_lu_8t_fp32`, 112/116 GOLD) is **1.20x** faster on Refactor overall and **1.19x** faster on Large/Hard Refactor than FP64.
  - AMD Ryzen 7 9800X3D Held-Out 48 (single-session equal 60 s timeout & 3v3 refactor repeats, disjoint by name & hash; 8 share a sparsity pattern with a core matrix and excluding them leaves Total at `1.62x`): `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD** (`med berr = 1.39e-16` FP64, `3.38e-16` FP32-IR; cleanly rejecting `bips07_1998` [numerically singular] and `bips07_2476` [structurally singular]), leading MKL `iparm[23]=0` by **1.58x Total** (`1.45x` median, `34/42` wins, `2.39x` Solve; Large/Hard `1.36x` Total) and MKL `iparm[23]=10` by **1.56x Total** (`32/38` wins).
  - Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, unthrottled Intel MKL AVX-512 FP64 at `644.5-669.4` median / `726.8 GFLOP/s` peak 8T DGEMM, single-session equal 60 s timeout & equal 3v3 refactor repeats across all 5 solvers):
    - Core 116 (`lu_116_intel.csv`): `native_lu_8t` achieves **113/116 GOLD** (`med berr = 1.63e-16`) vs MKL `iparm[23]=0` **104/116 PASS (102 GOLD)**, leading every phase in geomean: **1.26x Total** (median `1.07x`, `61/102` wins, summed wall time `28.07s vs 25.19s` = `0.90x`, summed Solve `0.90x` due to `pre2`) / **1.31x Analyze / 1.14x Factor / 1.16x Refactor / 1.28x Solve** (`77/102` wins; Large/Hard `0.99x` Total / `1.26x` Solve).
    - Held-Out 48 (`lu_heldout48_intel.csv`, excluding 8 shared-pattern matrices leaves Total `1.31x`): `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD**, leading MKL `iparm[23]=0` by **1.32x Total** (median `1.07x`, `25/43` wins, summed `0.94x`, `1.19x` Solve; Large/Hard **1.07x Total / 1.20x Factor / 1.20x Refactor / 1.24x Solve**).
