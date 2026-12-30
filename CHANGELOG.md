# Changelog

All notable changes to `native-lu` are documented in this file.

## [1.3.0-alpha.2] - Unreleased

- Refine inaccurate inverse columns with the existing factors before retrying with stronger pivoting. Bound real panel growth along the assembly tree and reuse compensation storage for small sibling joins.
- Check entrywise cancellation in complex dense and sparse block factors. Equilibrate dense block columns as well as rows.
- Retry suspect complex single-precision factors in double precision. Check the solution growth using the residual norms. Extend inverse checks to larger complex FP64 fronts when their factorization work covers the cost of the probe.
- Compare AMD and nested dissection on medium high-degree graphs in Auto ordering. Run smaller real elimination trees in parallel and share unchanged block data during numerical refactorization.

## [1.3.0-alpha.1]

- Added complex128 CSC factorization, numerical refactorization, normal, transpose and adjoint solves in Rust, C and Python. The CLI accepts complex coordinate Matrix Market files.
- Added blocked complex panels, parallel triangular solves and an AVX-512 1m update. Complex solves process blocks of four or eight right-hand sides and refine each column against the original matrix.
- Added guarded transpose-symmetric and Hermitian factorizations. Subtrees with exactly real entries can use real front storage and arithmetic. Numerical refactorization checks these conditions again.
- Added optional complex64 multifrontal preconditioning, double-precision refinement and a full precision retry. Large real block triangular systems can use FP32 on the dominant diagonal block. C and Python now report the precision of the active factors.
- Kept mixed complex factors and their inter-front updates in single precision. Binary scaling balances the multipliers and upper panel. Triangular solves widen coefficients on demand, including real subtrees. Hermitian blocks can retry in double precision before general LU.
- Added a check for equations hidden by a small normwise residual. Real and complex refinement can use the remaining iteration budget to correct individual right-hand sides, including transpose and adjoint solves. A mixed solve retries in double precision when that check stalls. Real batched refinement now reuses the initial block solution. The first real residual now computes the operator norm in the same pass.
- Changed Auto ordering to exploit verified lattices, repeated equation groups, exact graph twins, weighted separators and low-degree elimination on irregular graphs. Reused the elimination tree, symbolic counts, assembly maps and eligible child updates.
- Overlapped structural decomposition and diagonal matching for large sparse circuits. Nested block preprocessing respects the solver's thread limit. Block solves reuse scratch space and distinguish an invalid input from overflow during substitution.
- Reused unchanged edges after sparse matching, revisited low-degree vertices at partition boundaries, shortened the Auto block decomposition probe and pruned redundant Gilbert-Peierls searches. A same-pivot update that leaves the saved support now triggers fresh pivoting.
- Real Auto analysis can omit stored zeros on large sparse inputs. A value change that activates an omitted entry rebuilds the plan on the original pattern.
- Fixed false singularity reports after rescaling small dense blocks with independent trace entries. Used binary row scaling and direct division in strict dense blocks of order three and above. Retained strict pivot rejection and propagated cancellation scales. Corrected strict pivot rejection on unscaled triangular systems and applied configured small-pivot perturbations to block triangular singletons.
- Preserved small entries during cancellation across multiple children. Strict multifrontal factorization checks suspicious pivots using both the original matrix and its transpose, including pairs that share a common component. On systems of order 2 through 4096, an additional solve checks for cancellation amplified by successive triangular updates. A loss of precision can trigger a retry with smaller fronts, a stronger pivot threshold or double precision.
- Applied the requested perturbation policy to dense blocks and sparse block refactors. Extreme divisors now use direct division when forming a reciprocal would lose precision.
- Limited pivot threshold relaxation on fronts with moderate inherited delays. Low-level block and multifrontal solves now reject incomplete factors after a numerical refactor failure. A subsequent successful refactor restores them.
- Matched the accumulation order of short AVX-512 FP64 updates across full and partial tiles so a triangular solve can split a column range without changing the last bits of that update.
- Reused the AVX2 full kernel for partial tiles in both precisions. Partial tiles now load their active destination before the multiply-add sequence and write back only the active cells.
- Removed changes to MXCSR control bits from FP32 factorization. FP32 solves use direct division when a subnormal right-hand side would overflow the reciprocal used for normalization. Transposed batches reject nonfinite scaled columns. Tightened mixed-precision acceptance for caller tolerances below `1e-12` and protected the backward-error calculation against overflow in the denominator.
- Corrected statistics after failed updates and precision retries. The SciPy wrapper discards cached complex factors after a solve that could have changed them. The real and complex C interfaces check buffer alignment and representable lengths before use. Python accepts misaligned NumPy inputs by copying them when needed. The complex C solve accepts an empty batch on a factored handle.
- Checked caller-editable low-level Rust plans, scatter maps and block layouts before factorization. A new pattern with the same dimensions and entry count now rebuilds its scatter map. Parallel solves guard shared values and per-worker scratch.
- Checked dense kernel extents before pointer arithmetic. Invalid task graphs are rejected before any task starts.
- Python rejects invalid CSC indices that previously wrapped or truncated during conversion. In the standard-library-only Python path, a real adjoint solve now calls the transpose solver.
- Protected each Python solver from concurrent close or replacement during a call. A native owner cannot be copied or reentered through an array conversion. Fixed shifted, overlapping output in real transpose batches. A failed batch leaves the output intact. Python checks integer options, the transpose flag and the signed 32-bit right-hand side count before dispatch. Empty batches require factored handles.
- Rejected use of poisoned real C handles after a caught panic. Complex handle cleanup preserves the preceding diagnostic. The real vector solve borrows the two existing scratch buffers throughout the call.
- Read the archive version from `Cargo.toml` by default, included wheel tooling and the paired benchmark files in source packages, and added `--checksums-only` to refresh the root manifest without a ZIP.
- Added independent refactor checks on 164 real and 23 complex matrices. The [paired SuiteSparse benchmarks](benches/complex_suitesparse/) at `fd8049d` cover cold solves, refactors and multiple right-hand sides against `a0e182e` and external solvers.

## [1.2.0] - 2026-12-28

### ARM64 NEON SIMD Backend & Wheels

- **ARM64 NEON kernels (`src/kernel/gemm_neon.rs`, `src/kernel/dense_lu.rs`, `src/kernel/mod.rs`, `src/numeric/multifrontal.rs`)**:
  - Added `SimdLevel::Neon` and C-ABI constant `NATIVE_LU_SIMD_NEON = 3` (`include/native_lu.h`, `src/ffi/c_api.rs`, `python/native_lu/_ffi.py`).
  - Implemented BLIS-packed ARM64 NEON `8x8` FP64 and `16x8` FP32 GEMM microkernels, NEON dense panel LU / TRSM / TRSV / GEMV kernels, and hoisted NEON multifrontal extend-add (`extend_add_range_neon` calling `add_contiguous_neon`).
- **ARM64 wheel packaging (`.github/workflows/wheels.yml`, `scripts/build_wheel.py`, `scripts/verify_wheel.py`)**:
  - Added `manylinux_2_28_aarch64` (ELF AArch64 + `<= GLIBC_2.28` audit) and `macosx_11_0_arm64` (Mach-O arm64 audit) wheel build and clean-venv verification jobs with `--expected-simd neon`.
- **GCP Axion ARM64 certification (`benches/arm64_axion_c4a/AXION_SUMMARY.md`)**:
  - On GCP `c4a-standard-16` (Google Axion, ARM Neoverse-V2, 8 physical cores, portable build): NEON GEMM reaches **305 GFLOP/s** FP64 and **680 GFLOP/s** FP32 (`2048x2048x2048`, `2.65x` FP64 / `22.38x` FP32 over scalar).
  - Core 116 (`113/116` GOLD): `native_lu_neon_8t` beats `native_lu_scalar_8t` by **1.38x** Fac / **1.41x** Ref (**1.14x** Tot), `faer_8t` by **3.29x** Tot / **11.25x** Fac, `umfpack` (1T) by **3.09x** Tot / **10.23x** Fac, `klu` (1T) by **2.59x** Tot / **9.93x** Fac, and `scipy_superlu` (1T) by **5.38x** Tot / **30.03x** Fac.

### Performance Round 2 (`src/ordering/`, `src/numeric/`)

- **Nested Dissection coarsening & FM refinement (`src/ordering/nd_aat.rs`, `src/ordering/mod.rs`)**:
  - Replaced repeated per-level hash clears with a generation-tagged hash table, streamlined FM gain heap updates, and tuned the hub-aware automatic ordering selector (`1.07x` ND dev speedup; `rajat29` `1.31x` Cold / `1.25x` `T10`).
- **Hoisted multifrontal extend-add dispatch (`src/numeric/multifrontal.rs`)**:
  - Hoisted SIMD ISA dispatch (`extend_add_range_avx512`, `extend_add_range_avx2`, `extend_add_range_neon`, `extend_add_range_scalar`) outside column and segment loops so contiguous accumulation kernels inline directly without per-segment feature-dispatch boundaries.
- **BTF `est_flops` & equal-share scheduling (`src/numeric/klu_block.rs`)**:
  - Corrected BTF block work estimation (`est_flops`) and equal-share parallel dispatch across multifrontal and sparse BTF blocks.
- **Bounded delay-bloat reduction (`src/numeric/multifrontal.rs`)**:
  - Tightened delayed-pivot anti-bloat control with a 16-delay floor, cutting delayed pivots by **-22% to -48%** on high-delay fronts while passing all 6 adversarial red-team gates (including Gates 1 & 6).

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
  - On AMD EPYC 9B45 Turin (Linux): `native_lu_refactor_8t` leads `scipy_splu_rebuild` by **8.41x G / 12.05x W** (`0.25s vs 3.07s`, `4/4` wins) on generated Jacobians and **7.32x G / 17.67x W** (`7.80s vs 137.85s`, `20/20` wins) on `chem_22`.

### Performance, Preprocessing, and Ordering Improvements

- **Front & contribution-block recycling with zero-UB fresh-allocation tracking (`src/numeric/workspace.rs`, `src/numeric/multifrontal.rs`)**:
  - Closed the `128 KiB-512 KiB` CB recycling gap (`CB_POOL_MIN_ELEMS = 16,384`), added capacity-based byte accounting and smaller-buffer eviction under pool mutexes (`512 MiB` active CB / large-front pools; `128 MiB` global idle CB / `256 MiB` global idle large-front caches), replaced destructive TLS `shrink_to()` with `LargeFrontPool::release(...)`, and skipped redundant `zero_rect_par` on freshly `alloc_zeroed` slabs (`matrix-new_3` page faults `-52.1%`, `sys` CPU `-53.7%`; `pre2` page faults `-46.6%`, `sys` CPU `-48.8%`).
- **BTF depth-0 fair-share multifrontal dispatch (`src/numeric/klu_block.rs`, `src/numeric/multifrontal.rs`)**:
  - Dispatches dominant multifrontal BTF blocks (`weight * num_threads >= total_work`) directly on the calling thread at pool depth 0 across all three numeric dispatch sites (`klu_factor_blocks`, `klu_factor_with_plan`, `KluBlockFactors::refactor_values`) and multi-candidate preanalysis, unlocking full `execute_tree_dag` + `TopLevel` intra-front parallelism while running smaller blocks in parallel.
- **Deterministic parallel MC64 + lazy Ruiz + seeded reverse probe (`src/preproc/mc64.rs`, `src/preproc/equilibrate.rs`)**:
  - Added pool-aware MC64 parallel passes (`pass1`, raw row maxima, Ruiz sweeps, scaled maxima, costs) for `nnz >= 500_000` with fixed nnz-balanced partitions and `64 MiB` row-scratch cap, raised parallel immediate-warm threshold from `1e12` to `1e18` with underflow-triggered warm retry, and seeded the reverse-orientation (`A^T`) probe with swapped forward Ruiz scales (`RuizSeed`) to skip redundant Ruiz sweeps.
- **Adaptive ND dense-separator guard (`src/ordering/nd_aat.rs`)**: Applies bulk dense-row stripping only when `dense_count^2 <= g.n`, avoiding oversized trailing hub separators (`pre2` L+U nonzeros `-19.4%`, FLOPs `-38.5%`).
- Added unit tests for CB boundary recycling, NaN-filled pooled front clearing, pool eviction/budgets, singular refactor recovery, BTF depth-0 dispatch and worker participation, parallel MC64 bit-exact 1T/2T/4T/8T repeatability, seeded reverse duals, spread boundaries, and underflow retry (`159/159` release tests pass, `0` warnings).

### 8-Thread Server Certifications (`native-lu 1.1.0` vs Intel oneMKL PARDISO 2026.3, 60 s timeout, 3v3 refactors; 0 exceptions for default `iparm[23]=0`, 1 refactor iteration for `mkl_pardiso_8t_ip24_10` on held-out `torso3`)

- **AMD EPYC 9B45 (Turin Zen 5, `c4d-standard-16`, 8C/16T, Ubuntu 24.04; `benches/amd_epyc_turin/EPYC_SUMMARY.md`)**:
  - Core 116 (`113/116` GOLD, `n=103` pairs): Cold **1.53x G / 1.30x W** (`16.73s vs 21.73s`, `90/103` wins); `T10` **1.71x G / 1.53x W** (`75.58s vs 115.31s`, `97/103` wins).
  - Validation 48 (`46/46` GOLD, `n=42` pairs): Cold **1.59x G / 1.39x W** (`10.07s vs 14.02s`, `37/42` wins); `T10` **1.61x G / 1.50x W** (`63.93s vs 95.70s`, `40/42` wins).
- **Intel Xeon Platinum 8581C (Emerald Rapids, `c4-standard-16`, 8C/16T, Ubuntu 24.04, MKL AVX-512 verified; `benches/intel_xeon_8581c/INTEL_SUMMARY.md`)**:
  - Core 116 (`113/116` GOLD, `n=102` pairs): Cold **1.32x G / 1.10x W** (`20.70s vs 22.79s`, `68/102` wins); `T10` **1.33x G / 1.20x W** (`87.75s vs 105.23s`, `80/102` wins).
  - Validation 48 (`46/46` GOLD, `n=43` pairs): Cold **1.36x G / 1.16x W** (`12.42s vs 14.36s`, `30/43` wins); `T10` **1.29x G / 1.19x W** (`71.78s vs 85.27s`, `31/43` wins).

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
