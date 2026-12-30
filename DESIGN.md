# Native LU Design

## Complex Solver, Sparse Reductions, and Safeguards

This section documents the 1.3 complex solver, sparse-graph reductions, rowwise refinement, and numerical rank safeguards; the core 1.0 architecture follows below. Ordering, arithmetic, and pivoting decisions depend solely on matrix structure and values.

### Reusable sparse structure

The input remains a fixed, zero-based CSC pattern. A real Auto analysis can omit explicitly stored zeros internally when they occupy at least one eighth of a large pattern. The solver retains the original column pointers, row indices and a map of both kept and omitted positions. Every factorization checks the omitted positions. If any becomes nonzero, the solver rebuilds the plan on the full pattern and keeps it for subsequent updates. A failed compact analysis also retries on the full pattern. The public value order and input nonzero count stay unchanged.

The matching shortcut for sparse, nearly diagonal patterns scales columns and then rows. It takes tight matches, completes the missing pairs with shortest augmenting paths and checks both the permutation and the scaled entries. The certificate requires all absolute entries to be at most `1 + 1e-9` and matched magnitudes to be at least `1 - 1e-9`. Inconclusive cases use the full matching path. A separate Auto shortcut for zero-free diagonals accepts row and column max scaling when every scaled diagonal has magnitude at least 0.05. It skips that shortcut for comparable row and column maxima to retain congruence scaling on symmetric inputs.

For sparse circuits, the solver can run this numerical check while a second task finds a structural matching and block triangular form (BTF). Both tasks read the original pattern. Structural rank takes precedence. If the decomposition is useful the solver discards the global numerical probe and analyzes each block. Otherwise it reuses the certified matching or the row and column maxima. This path requires Auto scaling and BTF, at least two workers, order at least 65,536, three to nine stored entries per column on average and at most four million entries. Scoped thread teams for equilibration, nested dissection and symbolic edge bucketing run serially inside a DAG worker. Parallel kernels using the same pool can still borrow idle workers.

The structural probe uses the identity transversal when every diagonal entry is nonzero. Its iterative Tarjan traversal stores a vertex's current stack position and a low link. A completed component with at least 95% of the vertices rules out both Auto decomposition tests. At that point the probe can skip writing the full block permutation. With explicit zeros the structural matching still checks the active entries. A request to force BTF always builds the full decomposition.

In sparse blocks of a block triangular system, Gilbert-Peierls factorization prunes the graph searched for a new column. Suppose column `j` is reached in column `k` and contains the pivot row of `k`. The unpivoted rows of `j` are already reachable through `k`. Partition the row and value slices of `j` together once and retain the prefix through prior pivots and `k` for future searches. The numerical update still visits the full column. This is the symmetric pruning rule of [Eisenstat and Liu](https://epubs.siam.org/doi/abs/10.1137/0914016), also described in the [sparse direct methods survey](https://people.engr.tamu.edu/davis/publications_files/survey_tech_report.pdf#page=38). On same-pivot refactorization, any unresolved entry outside the saved support forces a fresh search. A failed operation invalidates the partial factors. Replaying a perturbed pivot requires a fresh pivot decision.

When very few rows move during matching, the symmetric ordering graph can reuse most of the original CSC. Two cursors traverse opposing triangles. If both endpoints kept their labels, a mirrored pair already occupies its final positions. The solver records missing mirrors and both directions of relabeled edges. It sorts and deduplicates these additions before merging them into the unchanged columns. For a graph with at most eight entries per column on average, the attempt stops once the list exceeds a quarter of the input entries. The fallback constructs the complete permuted graph. Both paths give the same graph, including the treatment of the diagonal.

The ordering policy has several distinct reductions.

- A verified layered lattice or masked square lattice admits geometric nested dissection. Every observed edge must agree with the inferred coordinates. A rotated coordinate system permits diagonal cuts on irregular four-neighbor grids. See [George's regular finite element mesh analysis](https://epubs.siam.org/doi/abs/10.1137/0710032).
- An eliminated connected component induces a clique on its remaining neighbors. The sparse prefix records these boundaries, then materializes the reduced graph once. In the parallel variant, a fixed partition retains one endpoint of every cross-partition edge on the boundary. Interiors then eliminate independently. A single worker visits the same interiors in order and reuses the marks and component storage. After the interiors join, a second degree-ordered pass can eliminate endpoints that no longer need to separate them. It checks each degree on the current graph before elimination. A recorded boundary gives both the column count and the earliest remaining adjacent pivot, its tree parent. The full graph is available if the reduction is too small or the reduced edges exceed its storage budget. This uses the fill-path characterization in [Rose, Tarjan and Lueker](https://epubs.siam.org/doi/10.1137/0205021) and the graph reduction approach discussed by [Ost, Schulz and Strash](https://arxiv.org/abs/2004.11315).
- Exact twins have identical closed neighborhoods. The fingerprint just filters candidates. Comparison of the sorted neighborhoods determines membership. Every edge between two classes is complete bipartite, so the representative pair determines the quotient edge. For dense symmetric patterns with a complete diagonal, the original CSC columns are already the closed neighborhoods. A monotone cursor checks both triangles before the solver borrows those columns.
- Consecutive twins form a chain in the scalar elimination tree. The final twin points to the first vertex of the parent class. Postordering the expanded tree retains scalar subtree sizes. The first twin initially connects to all later twins and all later members of neighboring classes. Its elimination restores all dropped edges before their columns are processed. This gives the same filled columns as a full symbolic analysis. The tests compare the parent forest, column counts, supernodes and every child scatter map.
- Repeated equation groups found in a zero-rich input are a separate heuristic. Their quotient uses the union of active neighbors for ordering. The solver expands the permutation and runs symbolic analysis on the actual matched graph. A group never certifies equal columns or forces numerical pivots.
- For ungrouped graphs of order 4,000 through 7,999 and mean degree 18 through 128, Auto first estimates the fill and work of approximate minimum degree (AMD). If that ordering exceeds the compact-factor limits, Auto compares both estimates with nested dissection. The chosen symbolic analysis is reused for factorization.
- Weighted nested dissection keeps the member counts of contracted vertices in each subgraph. On sufficiently compressed meshes it tests a vertex cut on the separator and its neighbors. The cut must preserve the partition and balance constraints. See [KaHIP](https://github.com/KaHIP/KaHIP) for flow-based partition refinement.

The elimination forest is postordered in linear time. Subtree sizes come from accumulating in the existing order when children precede parents, or from a leaf queue otherwise. A parent has strictly greater subtree size than any child. Processing size buckets from largest to smallest therefore establishes each parent's interval before placing its children at its right edge. Descending vertex order within a bucket reproduces the previous ascending size and index order in the finished traversal.

The real and complex C interfaces validate dimensions, alignment, addressable byte counts, pointer monotonicity and row ranges before handing a canonical pattern to analysis. Unsorted columns and duplicate rows retain a map to the caller's value order. The real zero filter counts per range before splitting the output into disjoint slices. The numeric assembly map similarly uses column ranges and private upper-triangle counts. The public Rust entry points still validate user-supplied matrices.

### Complex fronts

The general path uses threshold row pivoting with delayed columns and a blocked panel update. A parent can inherit its first child's strided Schur complement when the child already covers all parent rows in order and there are no delayed variables. Other children add into that storage in the original order. Incompatible layouts use explicit scatter maps. Worker tasks write disjoint output columns or row ranges.

The [1m method](https://www.cs.utexas.edu/~flame/pubs/blis6_sisc_rev1.pdf) maps a complex update to a real matrix product. The AVX-512 packer generates the columns `[ar, ai]` and `[-ai, ar]` from the left panel. The right and output panels are already interleaved. The existing real microkernels handle full tiles and edges. In mixed precision, each inner block starts and ends on a complete real/imaginary pair. A further exact test permits a real product when both operands are real even if the destination has an imaginary part.

The following decisions are recomputed from the current numerical values.

- Real subtrees require zero imaginary parts on every owned input and every child contribution. Their fronts and intermediate updates use `f64` or `f32` in the active factor precision. The first edge to a complex parent introduces imaginary components. Saved panels keep the real representation for these subtrees. The operation count credits one real multiply-add per real trailing entry and four for a complex entry. It estimates work from the panel shape and symmetry. It excludes packing, division and pivot searches.
- For `A = Aᵀ`, equal pivot maps and compatible diagonal scales permit lower-triangle `LDLᵀ`. For an exact Hermitian subtree, paired entries must satisfy `Aᵢⱼ = conj(Aⱼᵢ)`, both endpoints must use congruent scales and every child must qualify. The corresponding factor is `LDLᴴ`. On an edge to a general parent, the update materializes the missing conjugate triangle. An unpaired nonzero prevents admission. A weak diagonal delays both coordinates. At a root, a rejected pivot can expand the remaining block and continue with general LU.
- With Auto scaling and refinement enabled, an almost symmetric input can use the lower triangle as a preconditioner. The sum of absolute skew in **each column** must be bounded by `min(16 ε, 0.1 ir_tol)` times that column's norm, before and after scaling. This test uses `|re| + |im|` for individual entries. Excessive delays, a weak pivot or a failed residual check trigger a fresh general factorization. The original, full matrix is retained for every residual.

One RHS uses triangular solves and matrix-vector updates. Blocks of four or eight RHSs use row-major panels that reuse each factor coefficient across columns. Independent subtrees have private local vectors. Overlapping updates reduce in fixed order. Solve and refinement distinguish normal, transpose and adjoint operations. Each RHS has a separate convergence decision, including the final partial batch.

### Precision and failure behavior

The default is double precision. `PrecisionMode::Fp32Ir` requests a single-precision preconditioner and double-precision refinement. Real BTF can use a mixed dominant diagonal block while retaining double precision elsewhere. Complex multifrontal plans can use mixed precision. Other complex plans use double precision. Refinement evaluates the original full system. The solver retries in double precision when a guarded factor or solve fails, including numerical rank and dynamic-range checks. Large inexpensive real factors have a short GMRES cycle to bound the cost before retrying. The FP32 acceptance target is no looser than `1e-12`. A double retry uses the caller's tolerance.

Complex mixed panels preserve their working type from initial scatter to the outgoing Schur block. The entries are real or complex binary32. A real update that meets a complex parent acquires a zero imaginary component. Multiple children accumulate their contributions in at least binary64. The solver saves each panel in its original arithmetic type. Real coefficients use four or eight bytes and complex coefficients use eight or sixteen. These sizes exclude row and column maps, spare capacity and solve workspace. `NATIVE_LU_PROFILE=1` reports the number of stored coefficients, their payload and the allocated capacity at each factorization. The report includes panel factors inside block triangular plans and excludes off-diagonal blocks and standalone singleton pivots. A blocked triangular solve updates the remaining rows with the same complex product kernel used for the trailing matrix.

Two exact powers of two redistribute the available exponent range. Let `Aₛ` denote the equilibrated matrix. Scale it by `q` so the largest component has binary exponent 88 under normal pivot thresholds. A small pivot threshold lowers the target by up to 20 bits. Let `S = 2^44`. In an explicit complex panel store `S L` below the diagonal and `(q/S) U` on and above it. The unit diagonal of L is implicit. Each outer product therefore has the units of `q Aₛ`. In a symmetric panel the stored diagonal is `(q/S) D`, and the implicit upper entry uses the product of the stored multiplier and diagonal divided by `S`. Hermitian panels conjugate the multiplier. A real subtree uses `S = 1`, which leaves its outgoing update in the same units. Substitution reads one triangle at a time. It converts each loaded coefficient to binary64 and applies `1/S` below the diagonal or `S/q` to the stored U and D. The triangular arithmetic stays in double precision for every right-hand side. Explicit extraction applies the same conversions. Refactoring recomputes `q` and releases panels whose arithmetic type has changed before the workers start. Out-of-range exponents and nonfinite updates cause a double precision retry. A representable quotient may still be computed directly when the reciprocal alone is unusable.

A small mixed pivot can be the residual of much larger updates. The solver compares it with the original scale and with earlier contributions to the column. Each child records the largest outgoing entry and an estimate of the largest term that formed it. Taking the maximum over children is independent of task order. Within a panel, the comparison includes the multiplier as well as the upper entry. A large upper entry with a zero multiplier leaves the diagonal intact.

### Refining small equations

A normwise check can miss an entire equation. For example, take rows `(2,0,1)`, `(0,2,1)` and `(1,1,0)` with right-hand side `(1,1,1e-20)`. The vector `(0,0,1)` has normwise backward error `2.5e-21`, but its last equation has relative error one. The first two solution components should each be close to `5e-21`.

With refinement enabled, the solver also checks the following componentwise measure after meeting the normwise target. Here `M` is the original operator for the requested normal, transpose or adjoint solve. Absolute values for complex numbers denote moduli.

```text
r     = b - M x
s_i   = |b_i| + sum_j |M_ij| |x_j|
omega = max_i |r_i| / s_i
tau   = max(ir_tol, 1e-10) for real products, ir_tol for compensated complex products
```

This follows the componentwise approach of [Arioli, Demmel and Duff](https://epubs.siam.org/doi/10.1137/0610013). The denominator is similar to the one in [LAPACK DGERFS](https://netlib.org/lapack/explore-html/df/d32/dgerfs_8f_source.html). The safeguards differ. A zero residual passes even for an empty row. A nonzero residual with a zero denominator fails. An overflowing sum is recomputed in units of the largest finite double. A subnormal right-hand side can remain significant. The `1e-10` floor applies only to the extra real row check. It limits work due to rounding in the ordinary sparse product. The complex path already accumulates the products with compensation.

The test `|r_i| <= tau |b_i|` for all rows suffices to skip a sparse pass. The complex screen uses an upper bound on the residual modulus and a lower bound on the right-hand side modulus. For transposed products a partial column sum can already certify a row. A correction must keep the normwise error within the requested tolerance and reduce the row error. For a tie within 32 binary64 machine epsilons in relative terms, the solver can also retain a step that more than halves the largest absolute residual among equations still failing the row test. This happens when both the residual and its denominator shrink while their ratio still rounds to one. Each right-hand side has its own check and uses only its remaining classical refinement steps.

For both real and complex systems the solver first suppresses residuals at or below one hundredth of the row target in the correction right-hand side. On stagnation it can try the full residual if the restriction changed any entries and the caller's budget permits. This helps when the largest absolute residual comes from cancellation in an already accurate equation. Both the full and restricted corrections use compensated residuals, and acceptance always retests every original equation. If the single-precision factors cannot satisfy the row check, the high-level solve retries in double precision. A double solve can keep the best normwise solution when a correction stalls. The row test improves that solution where possible. It does not certify forward accuracy or numerical rank.

### Pivot and update safeguards

Dense real BTF blocks of order at least three use powers of two for strict local row scaling. Within the normal range this preserves exact binary ratios. Multipliers use division directly. Multiplying by a rounded reciprocal can perturb an exact ratio such as one half and create a spurious residual larger than an independent trace entry. The largest pivot candidate still has to pass the entrywise cancellation test. The scale used to judge cancellation follows the numerator, the pivot and both factors of a trailing update. This matters when an earlier pivot or multiplier has already lost significant digits. Tests cover a genuine trace pivot and dependent rows that otherwise gain apparently large pivots.

Complex dense blocks use power-of-two row and column scaling. The cancellation bound follows row swaps, multipliers and the larger terms in each update. An entire trailing row below its entrywise bounds also signals rank loss. A sparse complex GP block first checks a column-wide upper bound. Only a suspect column needs a second pass over its contributing entries to distinguish cancellation from a small original coefficient. In strict mode GP also applies the general inverse probe for orders 2 through 4096.

The design follows the distinction between factor, solve and residual arithmetic in [Carson and Higham](https://epubs.siam.org/doi/abs/10.1137/17M1140819) and the [five-precision GMRES refinement analysis](https://www-pequan.lip6.fr/~tmary/doc/GMRESIR5.pdf). The implementation provides the modes above. It does not expose five independently configurable precisions.

In real FP64 factorization, a front that inherits 16 through 63 delayed pivots can lower the acceptance threshold by at most one decimal order to handle those delays. The previous jump to `1e-6` could produce large multipliers and magnify differences in the last bits between serial and parallel dense updates. At 64 or more inherited delays the solver retains the original `1e-6` rule to restrain growth of the front. Both rules require refinement to be enabled and the initial threshold to be at most 0.15. Memory pressure has a separate bound.

For short inner dimensions, the unpacked AVX-512 FP64 update forms the negative dot product from zero and adds the old destination at the end. Previously the last one through seven columns started the reduction with the old destination. A split in a parallel triangular solve could therefore change the rounded result at every task boundary. Both loops now use the same order, and FP64 triangular tasks start on eight-column boundaries. AVX2 follows its full-tile convention instead. For each partial tile it copies the active destination into padded local storage, runs the same multiply-add sequence used by the full kernel, and copies back only valid entries. The AVX2 change covers FP64 and FP32. Ordering choices, other kernels and solves can still differ across machines or thread counts.

An in-place BTF update invalidates the block factors after the new values are accepted. They become usable again only when all blocks finish. Failed FP32 updates clear partial panels and the parallel solve schedule. FP64 workspace solves check that numerical panels and both permutations are present on nonempty systems. A subsequent refactor can reuse the symbolic analysis.

The BTF solve reuses its outer workspace for the inner normal, transpose and batched solves. An invalid incoming right-hand side is rejected before substitution. A nonfinite value created during scaling or substitution is a numerical failure and permits a retry of the full mixed system in double precision.

The first refinement residual can accumulate the operator norm while scanning the matrix for the product. Further right-hand sides and later solves reuse the cached norm. Transpose operations have their own cache entry. A change of values invalidates both entries.

Single and batched FP32 solves normalize each right-hand side by its peak magnitude before narrowing it. A subnormal peak can have an infinite reciprocal. In that case the solver divides each entry directly by the peak. A zero column stays zero, and an infinite peak triggers numerical failure.

The real FP32 implementation no longer changes the floating-point environment. Rust documents changes to MXCSR control bits as [undefined behavior](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_setcsr.html). A failed numerical update invalidates obsolete solve statistics. The C precision queries report the current factor state without changing the existing statistics struct. Python exposes that state as `NativeLuSolver.stats().precision_used` and `NativeSuperLU.stats["precision_used"]`. The SciPy wrapper invalidates cached complex factors after a solve because a retry can change them.

A batched C solve on a factored complex handle accepts zero right-hand sides without reading either data pointer. Output buffers can be uninitialized. Extraction checks all destinations before writing any entry. Python copies misaligned inputs into aligned storage when necessary. Preallocated outputs must be aligned and writable. For a real transpose batch, the wrapper solves one column at a time into private storage and writes the caller's output only after all columns succeed. This also makes overlapping input and output safe. A zero-column solve still checks that numerical factors are present.

The Rust mutex serializes calls on a live C handle. A C caller must also protect its lifetime and prevent the factors from changing between the dimension query and the copy of the explicit factors. Python holds a lock on the owner for the complete operation, including both extraction calls or a handle replacement. Independent owners can run concurrently. A recursive call on the same instance during array conversion raises an exception. The Python owner cannot be copied and its real or complex ABI follows the installed handle. Array-like input is materialized once before checking its element type. Integer options must fit the corresponding ABI fields. If a panic poisons a native handle during mutation, subsequent requests fail and the owner can still release it. Freeing a real or complex handle preserves the previous error diagnostic on that thread.

### Cancellation across fronts

When several children update the same parent, an entry can lose all the low bits of its original value. For example, adding `2^54` to `0.5` and then subtracting `2^54` gives zero in ordinary binary64. For eight or more children, or for multiple children at a small separator or under a low pivot threshold, the solver accumulates a high and low word for each component. Large outgoing entries can also activate compensation. Real FP64 fronts of order at most 256 reuse a low-word buffer of at most 512 KiB per worker. Larger fronts map incoming columns to destinations and assign disjoint destination columns to workers. The scratch for each active worker scales with the front dimension. Binary32 contributions from multiple children always accumulate in at least binary64 before rounding back to the working format.

Large intermediate growth can also leave a false nonzero pivot in a singular matrix. The strict binary64 path selects up to two suspicious pivots from the panels. Each real update carries the largest panel bound in its subtree. On scaled matrices this lets the solver skip a scan of all factors when each pivot clears its own subtree bound. For a pivot in original row `r` and column `c`, solve `A x = h e_r` and `Aᵀ y = h e_c`. The common power of two `h` reduces the risk of underflow or overflow for uniformly scaled inputs. Exact solves satisfy `yᵀ A x = h x[c] = h y[r]`. These are ordinary transposes for complex matrices too. If the computed vectors instead point along right and left null vectors, both linear error terms vanish in the bilinear form. For a possible rejection, the diagnostic evaluates this form against the original entries with compensated products and a two-word sum. Rejection needs agreement between the inverse entries, cancellation relative to the absolute terms and an inferred pivot below the original strict floor. If growth leaves an inaccurate inverse column, the solver corrects both columns once using the existing factors and tests them again before requesting stronger pivoting. The projection is a numerical test. It cannot certify exact rank. An explicit perturbation threshold requests a different pivot policy.

A chain of triangular updates can amplify cancellation even when each pivot looks ordinary. Strict binary64 multifrontal factors of orders 2 through 4096 also solve for a nonconstant right-hand side. Larger complex multifrontal factors do so when the estimated factorization work is at least 64 flops per entry of L and U combined. Larger real factors and cheaper complex factors skip this general probe and can miss dependencies without a suspicious pivot. A large coefficient-weighted response selects a column for a transpose solve. If the transpose response is also large, it selects a row for the same compensated projection test. Amplification alone does not establish rank loss.

Strict complex FP32 multifrontal factors use one row-scaled probe at all orders above one. A large scaled residual or coefficient-weighted response triggers FP64. During a solve the existing residual calculation also supplies the norms for `||A||∞ ||x||∞ / ||b||∞`. A ratio above the reciprocal of single-precision epsilon triggers FP64 without another solve to estimate it. Real mixed factors keep the small-system scaled response check.

Panel extraction also tracks the largest absolute real or imaginary component. With `M` the larger of that maximum and one, the product of the individual component maxima of two factor entries in the growth estimate is at most `M²`. An implicit upper stores `D` and `L` and uses `M³` for the three factors. Dividing the largest bound by the minimum column reference gives an inexpensive way to skip the detailed scan when all the pivots are comfortably above the test threshold. The detailed scan propagates growth by column, including delayed columns. A chain may have every diagonal smaller than one while its last column grows at every step.

For a suspect pivot, a compensated sum screens projections that are large relative to both the inverse entries and the rounding error in the products. At high growth the same pass checks the two inverse residuals against the scale of their full matrix-vector products. This internal test differs from the rowwise test on solutions returned to the caller. The two real probes can run concurrently in the existing worker pool. A sparse right-hand side can skip front updates while all the local entries in the upward sweep are zero.

If the two probes share a regular component, their individual projections can both be nonzero even when the remaining direction is singular. When an inverse entry is small relative to the absolute terms, the solver can form the four projections `Yᵀ A X`, using the two columns in each of `X` and `Y`. It uses the largest entry to eliminate the common component. It then forms the new left and right vectors and evaluates their projection directly with the original matrix and transformed right-hand sides. The same cancellation and pivot tests apply. A small determinant alone cannot trigger a rejection.

If growth makes the inverse residuals unreliable or the projection is indistinguishable from accumulated rounding error, the solver can repeat the factorization once with a pivot threshold of one. A strict failure in a relaxed front may also come from absorbing one of two opposing updates into the panel. The solver can retry such a failure with fundamental supernodes when the postorder is unchanged. This preserves the scaling, matching and strict pivot floor.

These checks have finite precision and bounded coverage. Other suspect pivots can mask a dependency outside the selected directions. Conversely, a mathematically nonsingular system can have a final pivot below the numerical floor. In stress tests with two opposing lower bidiagonal chains (unit negative subdiagonal and respective diagonal pairs `3/16, 5/16` and `15/64, 1/4` repeated `m` times), the two contributions grow as `(256/15)^m` and cancel exactly. At pivot threshold `0.1`, the solver rejected both an exactly singular control and a control with a final Schur entry of `0.5` for `m = 24` and `32`. The latter systems have inverse entries of order `2 (256/15)^(2m)`.

### Reusable workspaces and parallel writes

A numeric scatter map binds input value indices to specific rows, columns and front offsets. Two matrices can have the same dimension and number of entries but require entirely different maps. A fresh call to `factor_multifrontal_with_workspace` rebuilds the map while keeping reusable buffers. The values-only operation checks the original permutations and the map against the supplied symbolic plan. The stateful solver owns the analysis and reuses it across value changes.

Public Rust callers can edit symbolic and block metadata. The low-level factorization checks postorder permutations, front ranges, parent links, child coverage and the relative destination of each update row. A block adapter can reuse its validation when both the symbolic plan and the map still have the same immutable ownership. Weak references retain the allocation identities so that editing through `Arc::make_mut` prevents reuse of the previous validation. FP32 uses the stored scatter length to validate the input. Editing a statistics field cannot change the accepted length. Before a parallel block factorization, task IDs and offsets must partition the output slots and dense arenas exactly once.

Independent subtrees of a real parallel solve share the vector of intermediate values. A valid schedule assigns each value a single writer in a wave. Relaxed atomic loads and stores preserve floating-point bits and prevent a malformed public schedule from creating a data race. A worker holds its scratch buffer for the duration of a task. Joining the wave precedes reduction of its boundary values. These memory safety checks cannot make arbitrary edits to numerical factors mathematically valid.

Dense kernels check the addressable extent of the final strided column with checked arithmetic before pointer arithmetic. A tree schedule must account for each nonroot exactly once in its parent's child list. Malformed graphs fail before a task starts.

The [paired benchmark protocol](benches/complex_suitesparse/) separates default precision, requested mixed precision and observed fallback. A normwise backward-error threshold alone cannot establish forward accuracy or a unique solution.

## Original 1.0 design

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
