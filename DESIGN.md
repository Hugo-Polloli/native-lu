# native-lu 1.0 Design

`native-lu` is a pure-Rust, zero-dependency, AVX-512 and multi-threaded general unsymmetric sparse direct LU solver (`PAQ = LU`) targeting high accuracy (`<= 1e-12` normwise backward error) and competitive throughput across CFD, circuit simulation (SPICE), semiconductor TCAD, chemical process simulation, electromagnetics, and power-grid workloads.

## 1. Crate Structure and Zero-Dependency Policy

- Package: `native-lu` v1.0.0, Rust edition 2024, strictly zero `[dependencies]` (`std` + `core::arch` only).
- Crate outputs: `rlib` and `cdylib` (`native_lu`) plus benchmark CLI binary `native-lu-bench` (`src/bin/bench_cli.rs`).
- Runtime ISA dispatch via `is_x86_feature_detected!` (`avx512f + avx512dq + fma` -> `avx2 + fma` -> portable scalar), compiling cleanly on baseline `x86-64` without `-C target-cpu=native`.

```
src/
  types.rs            Public enums, LuOptions, LuStats, LuError, MatchingResult, BtfDecomposition
  matrix.rs           CscMatrix, CsrMatrix, TripletMatrix, SpMV, norms, backward error, .mtx I/O
  lib.rs              High-level LuSolver orchestrator and crate exports
  preproc/
    mc64.rs           Duff-Koster MC64 Job 5 max-product matching + dual scaling
    equilibrate.rs    Iterative Ruiz L_inf equilibration and auto-scaling dispatch
  ordering/
    btf.rs            Iterative Tarjan SCC BTF (Dulmage-Mendelsohn) + block extraction
    colamd.rs         Pure-Rust COLAMD on the column-row bipartite graph
    amd_aat.rs        AMD on symmetrized graph G(P_m A + (P_m A)^T)
    nd_aat.rs         Parallel Multilevel Nested Dissection on G(P_m A + (P_m A)^T)
  symbolic/
    etree.rs          Symmetric-envelope etree, column etree, postorder, column counts
    supernode.rs      Relaxed supernode amalgamation, SymbolicLu, AssemblyMap
  kernel/
    gemm_avx512.rs    AVX-512 24x8 dgemm_sub / 48x8 sgemm_sub, 2D tiled & parallel GEMM
    dense_lu.rs       Threshold-pivoted panel LU, blocked TRSM, TRSV, GEMV (f64 and f32)
  parallel/
    dag_pool.rs       Lock-free Chase-Lev work-stealing pool, tree DAG, nested 2D parallelism
  numeric/
    workspace.rs      64-byte aligned reusable FactorWorkspace for zero-alloc refactorization
    gp_lu.rs          Gilbert-Peierls left-looking sparse LU + same-pivot refactor fast path
    klu_block.rs      KLU-style BTF orchestrator (singletons, dense <=64, GP-LU, multifrontal)
    multifrontal.rs   Supernodal rectangular multifrontal PAQ = LU with delayed pivoting
    solve.rs          Forward/backward, transpose, multi-RHS solves, FP64 IR and GMRES-IR
    fp32.rs           Opt-in FP32 multifrontal factorization + FP64 GMRES-IR refinement
  ffi/
    c_api.rs          Opaque NativeLuHandle C-ABI with catch_unwind boundary protection
  bin/
    bench_cli.rs      CLI runner for external verification and cross-solver benchmarking
```

## 2. Mathematical Formulation and Index Conventions

Given a square nonsingular sparse matrix `A` of order `n`:

1. **Matching and Equilibration (`D_r`, `D_c`, `P_m`)**:
   - `MatchingResult` stores `col_to_row` (`P_m`), `row_to_col` (`P_m^{-1}`), `row_scale` (`D_r`), and `col_scale` (`D_c`).
   - Scaled, matched matrix: `A_s[k, j] = row_scale[col_to_row[k]] * A[col_to_row[k], j] * col_scale[j]`.
   - Under MC64 Job 5 optimality, every off-diagonal entry satisfies `|A_s[k, j]| <= 1 + 1e-12` and every matched diagonal entry satisfies `|A_s[j, j]| = 1.0`.
   - If `structural_rank < n`, analysis returns `LuError::StructurallySingular { rank, n }`.

2. **Permutation Convention (`perm[new] = old`)**:
   - Every permutation vector across `native-lu` maps new index to original index:
     `A_perm[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]`.
   - Inverse permutations satisfy `inv_perm[perm[k]] = k`.

3. **Block Triangular Form (BTF)**:
   - On the directed graph of `P_m A` (edge `i -> j` for each nonzero `(i, j)`), iterative Tarjan SCC computes strongly connected components in reverse topological order so that `A_btf[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]` is **block upper triangular**.
   - Diagonal blocks `B_k` are independent during factorization and solved in reverse block order `k = num_blocks - 1 .. 0`, updating upper RHS entries via `rhs_upper -= A_{upper, k} * x_k`.
   - Each extracted block stores a `val_map: Vec<usize>` back into `A.values` for `O(nnz)` zero-allocation `refactor_values()`.
   - When a matrix is irreducible (`num_blocks == 1`) or BTF yields negligible reduction (`max_block_size >= 0.85 * n` and `singletons <= 0.05 * n` in `BtfMode::Auto`), BTF extraction is bypassed directly.

4. **Hybrid Factorization Dispatch**:
   - `1x1` BTF singletons: direct reciprocal pass.
   - Small BTF blocks (`size <= btf_small_block_limit`, default 64): dense partial-pivoting LU in thread-local buffers.
   - Sparse/highly asymmetric blocks (where symmetric envelope `G(P_m A Q + (P_m A Q)^T)` would inflate fill excessively): Gilbert-Peierls left-looking sparse LU (`gp_lu`) with topological `reach`, threshold partial pivoting, and same-pivot fast refactorization.
   - Large irreducible blocks (CFD, TCAD, FEM, electromagnetics): supernodal rectangular multifrontal LU (`multifrontal`) with symmetric-pattern relaxed supernodes (`supernode_relax` default 16), threshold partial pivoting inside fully summed rows/columns, exact delayed-pivot promotion to parent fronts, AVX-512 `24x8` Schur-complement GEMM, and 2D nested parallel fronts via `DagPool`.

5. **Dense Front Memory Layout**:
   - All dense fronts and BLAS-3 kernels use **column-major** storage (`F[i, j] = front[j * ld + i]`), matching BLAS/LAPACK conventions.
   - For a front `F` of dimension `m_f x n_f` with `k_f` fully-summed rows and columns:
     - `F11` (`k_elim x k_elim`) stores unit-lower `L11` and upper `U11`.
     - `F21` (`(m_f - k_elim) x k_elim`) stores `L21 = F21 * U11^{-1}`.
     - `F12` (`k_elim x (n_f - k_elim)`) stores `U12 = L11^{-1} * F12`.
     - `S22 = F22 - L21 * U12` (`(m_f - k_elim) x (n_f - k_elim)`) forms the contribution block passed to the parent front (with delayed rows/columns placed first).

6. **Solve, Transpose, Multi-RHS, and Iterative Refinement**:
   - Direct solve applies `D_r`, `P`, `L^{-1}`, `U^{-1}`, `Q`, `D_c`.
   - Transpose solve solves `A^T x = b` via `D_c`, `Q^T`, `U^{-T}`, `L^{-T}`, `P^T`, `D_r` without refactorizing.
   - Multi-RHS solve accepts column-major `n x nrhs` buffers and uses blocked BLAS-3 `TRSM`/`GEMM` inside fronts.
   - Iterative refinement verifies exact FP64 normwise backward error
     `berr = ||A x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`
     against the original unscaled `CscMatrix`, applying standard FP64 IR and falling back to right-preconditioned GMRES-IR when `use_gmres_ir` is enabled or in `PrecisionMode::Fp32Ir`.

7. **Refactorization (`refactor_values`)**:
   - Updates `A.values` in place (validating length and finiteness) and re-runs numeric factorization reusing symbolic structures, BTF maps, and preallocated 64-byte aligned `FactorWorkspace` slabs.
   - In `gp_lu`, attempts same-pivot refactorization first and automatically falls back to full pivoting if pivot growth exceeds threshold.

8. **Thread Safety and C-ABI**:
   - `LuSolver` holds no global mutable solver state; multiple independent `LuSolver` / `NativeLuHandle` instances can execute concurrently across threads.
   - Every `extern "C"` function wraps Rust calls in `std::panic::catch_unwind` and returns structured integer status codes.
