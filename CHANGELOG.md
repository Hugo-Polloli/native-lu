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
  - 144 passing fresh-clone release tests: 119 unit (`--lib`), 7 BTF/MC64 (`tests/btf_mc64_tests.rs`), 5 correctness (`tests/correctness_suite.rs`), 3 FFI/Python (`tests/ffi_tests.rs`), 5 kernel accuracy/throughput (`tests/kernel_bench.rs`), and 5 adversarial red-team gates (`tests/redteam_adversarial.rs`), plus 5 `#[ignore]` tests (3 microbenchmarks and 2 optional SuiteSparse `.mtx` suites including 20/20 `smoke_20` GOLD).
  - 60/60 4-interface singular rejection audit (`audit_v10/audit_4_interfaces_singular.py`) across Rust, C-ABI, Python `scipy_dropin.py`, and CLI `native-lu-bench.exe` under default `small_pivot_tol = 0.0`.
  - 16-thread x 200-cycle (3,200 concurrent C-ABI lifecycles) stress test with 0 panics, 0 races, and 100% GOLD; 1,000-cycle RSS audit showing flat steady-state memory (`+0.39..+0.71 MB` WS / `+0.32..+1.03 MB` PrivateUsage across 900 post-warmup cycles, 0 memory leaks).
  - Cross-ISA audit (`-C target-cpu=x86-64`, `x86-64-v3`, `native`): 118/118 unit + 20/20 `smoke_20` GOLD (`berr <= 5.69e-13`) on all 3 builds, with 0 VEX/EVEX assembly leaks outside 74 runtime-dispatched SIMD functions on baseline `x86-64`.
- Sealed 116-matrix SuiteSparse benchmarks (`BENCHMARK_REPORT.md`, `benches/results_116_v10.csv`, `benches/bench_env_v10.json`, `benches/mkl_dgemm_amd_cap.json`, `benches/intel_xeon_8581c/`):
  - AMD Ryzen 7 9800X3D (TRUE SEALED, `quiet_verified = true`, pinned physical 8C, 9 solvers; 60 s timeout for `native-lu`/MKL, 30 s for KLU/UMFPACK/`faer`/SuperLU): default FP64 `native_lu_8t` achieves **113/116 GOLD** (99.1% GOLD on 114 structurally nonsingular matrices, median `berr = 1.80e-16`), outperforming Intel MKL PARDISO 8T (MKL dispatches AVX2 kernels on this CPU: `525.2-544.6` vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s` 8T DGEMM; `iparm[7]=2` IR cap) by **1.61x geomean Total** (median `1.25x`, summed time `1.28x`) / **1.43x Analyze / 1.81x Factor / 1.89x Refactor / 1.78x Solve** (`n=102`; Large/Hard `n=47`: **1.48x Tot / 2.03x Fac / 1.83x Ref**), NVIDIA RTX 3070 cuDSS by **3.83x Tot / 1.49x Fac / 1.65x Ref**, UMFPACK 1T by **2.38x / 8.59x / 12.39x**, KLU 1T by **1.77x / 7.63x / 11.23x**, `faer 0.24.4` 8T by **3.86x / 15.72x / 18.66x**, and SciPy/SuperLU 1T by **3.43x / 19.80x**. Opt-in FP32-IR (`native_lu_8t_fp32`, 112/116 GOLD) is **1.16x** faster on Refactor overall and **1.28x** faster on Large/Hard Refactor than FP64.
  - Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, unthrottled Intel MKL AVX-512 FP64 at `787.4-805.2` median / `835.1 GFLOP/s` peak 8T DGEMM, 45 s timeout, 10 native vs 3 MKL refactor repeats): `native_lu_8t` achieves **112/116 GOLD** vs MKL **104/116 PASS (102/116 GOLD)**, roughly even overall with unthrottled MKL PARDISO 8T (**1.17x Factor / 1.21x Refactor** with `62/102` wins each, `1.15x` Analyze, `1.12x` geomean Total; MKL wins `56/102` Total, median `0.96x`, summed time `30.5s vs 25.6s`, Large/Hard Total `0.92x`, Solve `0.80x`; `smoke_20`: **1.28x Tot / 1.40x Ana / 1.10x Fac / 1.38x Ref**).
