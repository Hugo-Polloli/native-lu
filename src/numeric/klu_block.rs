//! KLU-style Block Triangular Form (BTF) block factorization engine.
//!
//! Dispatches each diagonal BTF block to the fastest engine for its size and structure:
//! - `1x1` singletons: single tight scalar reciprocal pass (zero heap allocs).
//! - `2x2..=small_block_limit` (default `64`): col-major partial-pivoting dense LU stored in
//!   one flat contiguous arena (`dense_lu_arena` + `dense_ipiv_arena`, zero heap allocs per block).
//! - Medium / sparse irreducible blocks: Gilbert-Peierls left-looking sparse LU (`gp_lu`) with
//!   fast no-DFS `refactor_same_pivots()` and automatic pivot-growth fallback.
//! - Large dense irreducible blocks (`dim > 256` with high degree/density): pluggable hook for
//!   the AVX-512 multifrontal engine (`multifrontal.rs`), falling back cleanly to `gp_lu` when
//!   declined or absent.
//!
//! Independent non-singleton diagonal blocks are factored in parallel using `DagPool::parallel_for_weighted`
//! (LPT scheduling with idle-worker nested cooperation for giant blocks).

use std::any::Any;
use std::cell::UnsafeCell;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::matrix::CscMatrix;
use crate::numeric::gp_lu::{
    GpFactors, GpPivotPolicy, GpWorkspace, RefactorOutcome, default_refactor_tol, gp_factor_into,
    refactor_with_policy, strict_singular_rel_tol,
};
use crate::ordering::btf::{BtfBlock, BtfExtractedBlocks};
use crate::ordering::compute_ordering;
use crate::parallel::DagPool;
use crate::types::{BtfDecomposition, LuError, LuOptions, LuStats, OrderingStrategy};

/// Minimum block dimension eligible for multifrontal AVX-512 dispatch.
pub const MULTIFRONTAL_BLOCK_MIN_DIM: usize = 256;

/// Minimum cumulative estimated FLOPs across non-singleton BTF blocks before dispatching
/// to `DagPool::parallel_for_weighted` (avoids wakeup/join overhead on tiny circuit matrices).
pub const KLU_PAR_WORK_THRESHOLD: f64 = 40_000.0;

/// Trait for pluggable external block factorizers (such as the AVX-512 multifrontal engine
/// `crate::numeric::multifrontal::LuFactors`) dispatched on large dense irreducible BTF blocks.
pub trait LargeBlockFactor: Send + Sync + fmt::Debug {
    fn dim(&self) -> usize;
    fn nnz_l(&self) -> usize;
    fn nnz_u(&self) -> usize;
    fn flops(&self) -> f64;
    fn tiny_pivots(&self) -> usize;
    fn delayed_pivots(&self) -> usize;
    fn num_supernodes(&self) -> usize;
    /// Optional symbolic FLOP estimate for fair-share depth-0 dispatch gating.
    fn symbolic_est_flops(&self) -> Option<f64> {
        None
    }
    fn solve_into(&self, rhs: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<(), LuError>;
    fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), LuError>;
    fn solve_multi_rhs_into(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
        work: &mut [f64],
    ) -> Result<(), LuError> {
        let n = self.dim();
        for c in 0..nrhs {
            self.solve_into(
                &rhs[c * n..(c + 1) * n],
                &mut sol[c * n..(c + 1) * n],
                work,
            )?;
        }
        Ok(())
    }
    fn refactor_values(
        &mut self,
        values: &[f64],
        opts: &LuOptions,
        pool: &DagPool,
    ) -> Result<(), LuError>;
    fn as_any(&self) -> &dyn Any;
}

/// Optional callbacks supplied to [`klu_factor_blocks`] to plug in inner fill-reducing column
/// ordering for sparse GP blocks and AVX-512 multifrontal factorization for large dense blocks.
#[derive(Default)]
pub struct KluFactorHooks<'a> {
    /// Optional column ordering for medium/sparse blocks factored with `gp_lu`.
    /// Returns `col_perm[new_col] = local_old_col`, or `None` for natural ordering.
    pub col_order: Option<&'a (dyn Fn(&CscMatrix, &LuOptions) -> Option<Vec<usize>> + Sync)>,
    /// Optional multifrontal dispatch hook for blocks where [`should_dispatch_multifrontal`]
    /// returns `true`. Return `Ok(Some(factor))` if handled, or `Ok(None)` to fall back to `gp_lu`.
    pub large_block: Option<
        &'a (dyn Fn(&CscMatrix, &LuOptions, &DagPool) -> Result<Option<Box<dyn LargeBlockFactor>>, LuError>
                 + Sync),
    >,
}

/// Fast O(min(n, 1024)) sampled pattern symmetry estimator (avoids O(nnz log deg) full scan
/// on huge circuit blocks like `circuit_4`).
fn fast_pattern_symmetry(mat: &CscMatrix) -> f64 {
    let n = mat.n_cols;
    if n == 0 {
        return 1.0;
    }
    let stride = (n / 1024).max(1);
    let mut off_diag = 0usize;
    let mut matched = 0usize;
    let mut j = 0usize;
    while j < n {
        for &r in &mat.row_idx[mat.col_ptr[j]..mat.col_ptr[j + 1]] {
            if r == j {
                continue;
            }
            off_diag += 1;
            let col_r = &mat.row_idx[mat.col_ptr[r]..mat.col_ptr[r + 1]];
            if col_r.binary_search(&j).is_ok() {
                matched += 1;
            }
        }
        j += stride;
    }
    if off_diag == 0 {
        1.0
    } else {
        matched as f64 / off_diag as f64
    }
}

/// Default fill-reducing column ordering callback for medium/sparse BTF blocks factored with `gp_lu`.
///
/// Matches SuiteSparse KLU's strategy: fast `AMD` on `A + A^T` for symmetric-like sparse blocks
/// (`pattern_symmetry >= 0.40`) and `COLAMD` for asymmetric blocks, avoiding expensive Nested
/// Dissection overhead on scalar left-looking GP blocks.
pub fn default_sparse_block_ordering(mat: &CscMatrix, opts: &LuOptions) -> Option<Vec<usize>> {
    if mat.n_cols <= 8 || opts.ordering == OrderingStrategy::Natural {
        return None;
    }
    let strategy = match opts.ordering {
        OrderingStrategy::Auto => {
            if mat.n_cols <= 256 {
                OrderingStrategy::Colamd
            } else if fast_pattern_symmetry(mat) >= 0.40 {
                OrderingStrategy::AmdAat
            } else {
                OrderingStrategy::Colamd
            }
        }
        other => other,
    };
    let ord = compute_ordering(mat, strategy, 1);
    Some(ord.perm_c)
}

/// Heuristic deciding whether an irreducible BTF diagonal block should be offered to the
/// multifrontal AVX-512 engine instead of Gilbert-Peierls sparse LU.
#[inline]
pub fn should_dispatch_multifrontal(mat: &CscMatrix) -> bool {
    let dim = mat.n_cols;
    if dim <= MULTIFRONTAL_BLOCK_MIN_DIM {
        return false;
    }
    let nnz = mat.nnz();
    let avg_deg = nnz as f64 / dim as f64;
    let density = nnz as f64 / (dim as f64 * dim as f64);
    avg_deg >= 6.0 || (dim >= 1024 && avg_deg >= 4.5) || density >= 0.02
}

/// Offset descriptor for a small dense block stored inside [`KluBlockFactors`]'s flat arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseBlockRef {
    pub dim: usize,
    pub lu_offset: usize,
    pub ipiv_offset: usize,
}

/// Standalone col-major dense partial-pivoting LU factor for a tiny block (`2 <= dim <= 64`)
/// with local row equilibration (`P * (diag(row_scale) * B) = L * U`).
#[derive(Clone, Debug)]
pub struct DenseBlockLu {
    pub dim: usize,
    pub lu: Vec<f64>,
    pub ipiv: Vec<u16>,
    /// Local row multipliers, powers of two for strict blocks of order at least 3.
    pub row_scale: Vec<f64>,
    pub tiny_pivots: usize,
    pub flops: f64,
}

impl DenseBlockLu {
    /// Factor a small square `CscMatrix` into a standalone `DenseBlockLu`.
    pub fn factor_csc(mat: &CscMatrix, opts: &LuOptions) -> Result<Self, LuError> {
        if !mat.is_square() {
            return Err(LuError::DimensionMismatch(format!(
                "DenseBlockLu requires square block, got {}x{}",
                mat.n_rows, mat.n_cols
            )));
        }
        let dim = mat.n_cols;
        if dim > u16::MAX as usize {
            return Err(LuError::InvalidOption(format!(
                "DenseBlockLu dimension {dim} exceeds u16::MAX"
            )));
        }
        let mut lu = vec![0.0; dim * dim];
        let mut ipiv = vec![0u16; dim];
        let mut row_scale = vec![1.0; dim];
        let _ = scatter_csc_to_dense_col_major(mat, &mut lu);
        let (tiny_pivots, flops) = equilibrate_and_factor_dense_col_major(
            &mut lu,
            &mut ipiv,
            &mut row_scale,
            dim,
            opts.small_pivot_tol,
        )?;
        Ok(Self {
            dim,
            lu,
            ipiv,
            row_scale,
            tiny_pivots,
            flops,
        })
    }

    /// Solve `B * x = rhs` in place (`rhs.len() == self.dim`).
    #[inline]
    pub fn solve_in_place(&self, rhs: &mut [f64]) {
        for i in 0..self.dim {
            rhs[i] *= self.row_scale[i];
        }
        solve_dense_col_major(&self.lu, &self.ipiv, self.dim, rhs);
    }

    /// Solve `B^T * x = rhs` in place (`rhs.len() == self.dim`).
    #[inline]
    pub fn solve_transpose_in_place(&self, rhs: &mut [f64]) {
        solve_dense_col_major_transpose(&self.lu, &self.ipiv, self.dim, rhs);
        for i in 0..self.dim {
            rhs[i] *= self.row_scale[i];
        }
    }
}

/// Per-block factorization stored inside [`KluBlockFactors`].
#[derive(Debug)]
pub enum BlockFactor {
    /// `1x1` singleton storing value and cached reciprocal.
    Singleton { val: f64, inv: f64 },
    /// Small dense block (`2 <= dim <= small_block_limit`) stored in `KluBlockFactors`'s flat arena.
    Dense(DenseBlockRef),
    /// Medium / sparse irreducible block factored with Gilbert-Peierls left-looking LU.
    SparseGp(Box<GpFactors>),
    /// Large dense irreducible block factored with an external engine (e.g. AVX-512 multifrontal).
    Multifrontal(Box<dyn LargeBlockFactor>),
}

/// Reusable multi-threaded scratch workspaces for [`klu_factor_blocks`] and
/// [`KluBlockFactors::refactor_values`].
#[derive(Debug, Default)]
pub struct KluWorkspace {
    /// One reusable `GpWorkspace` per worker slot (uncontended via `pool.current_worker_id()`).
    gp_workspaces: Vec<Mutex<GpWorkspace>>,
}

impl KluWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_threads(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let mut gp_workspaces = Vec::with_capacity(count);
        for _ in 0..count {
            gp_workspaces.push(Mutex::new(GpWorkspace::new()));
        }
        Self { gp_workspaces }
    }

    fn ensure_threads(&mut self, num_threads: usize) {
        let count = num_threads.max(1);
        while self.gp_workspaces.len() < count {
            self.gp_workspaces.push(Mutex::new(GpWorkspace::new()));
        }
    }

    /// Pre-size every worker's `GpWorkspace` for the largest sparse GP block in `plan` so
    /// the first numeric `klu_factor_with_plan` call avoids workspace growth allocations.
    pub fn preallocate_for_plan(&mut self, _plan: &KluBlockPlan, num_threads: usize) {
        // Only create the per-worker slots: each worker sizes its `GpWorkspace` lazily to the
        // blocks it actually runs. Pre-sizing all workers for the largest block would
        // page-fault `~8 * 6 * max_dim * 8` bytes on threads that only see tiny blocks.
        self.ensure_threads(num_threads);
    }
}

/// Pre-computed per-block analysis plan produced during `analyze()` by [`klu_plan_blocks`],
/// eliminating block classification, dense-arena offset calculation, and per-block AMD/COLAMD
/// ordering overhead from `factor()`.
#[derive(Clone, Debug)]
pub struct KluBlockPlan {
    pub btf: Arc<BtfDecomposition>,
    pub extracted: Arc<BtfExtractedBlocks>,
    /// Matrix values (original, unscaled) the plan's blocks were extracted from. When a later
    /// `klu_factor_with_plan` call passes identical values, the blocks are shared via `Arc`
    /// with zero deep copy. Empty until [`KluBlockPlan::bind_source_values`] is called.
    pub source_values: Vec<f64>,
    /// Pre-computed column ordering (`col_perm[new_c] = local_old_c`) per non-singleton task.
    pub task_col_perms: Vec<Option<Vec<usize>>>,
    /// Optional pre-analyzed multifrontal symbolic FLOP estimate per non-singleton task.
    pub task_mf_est_flops: Vec<Option<f64>>,
    /// Pre-computed dense arena offsets per non-singleton task (`Some` iff `2 <= dim <= small_limit`).
    task_dense_meta: Vec<Option<DenseTaskMeta>>,
    /// Block IDs of all non-singleton blocks in order.
    pub non_singleton_ids: Vec<usize>,
    /// Estimated FLOP weights per non-singleton task for LPT scheduling.
    pub non_singleton_weights: Vec<f64>,
    /// Total estimated FLOPs across all non-singleton tasks.
    pub total_non_singleton_work: f64,
    /// Total `f64` elements required for `dense_lu_arena`.
    pub total_dense_lu: usize,
    /// Total `u16` elements required for `dense_ipiv_arena`.
    pub total_dense_ipiv: usize,
    /// Largest non-dense block dimension (for workspace pre-sizing).
    pub max_gp_block_dim: usize,
}

impl KluBlockPlan {
    /// Record the original matrix values the plan was extracted from so that
    /// `klu_factor_with_plan` can share the extracted blocks (zero deep copy) whenever it is
    /// called again with identical values.
    pub fn bind_source_values(&mut self, a_values: &[f64]) {
        self.source_values.clear();
        self.source_values.extend_from_slice(a_values);
    }

    /// Record known symbolic FLOP estimates for pre-analyzed multifrontal blocks so small
    /// MF blocks (`est_flops < SMALL_MATRIX_1T_FLOP_THRESHOLD`) stay in the parallel remainder.
    pub fn bind_mf_est_flops(&mut self, mut est_flops_of: impl FnMut(&CscMatrix) -> Option<f64>) {
        self.task_mf_est_flops.resize(self.non_singleton_ids.len(), None);
        for (task_idx, &block_id) in self.non_singleton_ids.iter().enumerate() {
            if let BtfBlock::Block { matrix, .. } = &self.extracted.blocks[block_id] {
                self.task_mf_est_flops[task_idx] = est_flops_of(matrix);
            }
        }
    }
}

/// Pre-compute the complete BTF block plan (block classification, flat dense arena offsets,
/// LPT weights, and parallel per-block fill-reducing column orderings) during `analyze()`.
///
/// Pass the resulting [`KluBlockPlan`] to [`klu_factor_with_plan`] so `factor()` performs pure
/// numerical work with zero redundant ordering or classification overhead.
pub fn klu_plan_blocks(
    extracted: BtfExtractedBlocks,
    opts: &LuOptions,
    pool: &DagPool,
    col_order: Option<&(dyn Fn(&CscMatrix, &LuOptions) -> Option<Vec<usize>> + Sync)>,
) -> KluBlockPlan {
    let num_blocks = extracted.blocks.len();
    let small_limit = opts.btf_small_block_limit.min(u16::MAX as usize);
    let btf = BtfDecomposition {
        num_blocks,
        block_offsets: extracted.block_offsets.clone(),
        perm_r: extracted.perm_r.clone(),
        perm_c: extracted.perm_c.clone(),
        singletons: extracted.num_singletons,
        max_block_size: extracted.max_block_size,
    };

    let mut non_singleton_ids = Vec::new();
    let mut non_singleton_weights = Vec::new();
    let mut task_dense_meta = Vec::new();
    let mut layout = BlockLayout::default();
    let mut total_non_singleton_work = 0.0f64;
    let mut max_gp_block_dim = 0usize;
    let mut ord_tasks: Vec<usize> = Vec::new();
    let mut ord_weights: Vec<f64> = Vec::new();

    for (block_id, blk) in extracted.blocks.iter().enumerate() {
        if let BtfBlock::Block { matrix, .. } = blk {
            let dim = matrix.n_cols;
            let task_idx = non_singleton_ids.len();
            let w = estimate_block_weight(matrix, small_limit);
            non_singleton_ids.push(block_id);
            non_singleton_weights.push(w);
            total_non_singleton_work += w;
            if dim <= small_limit {
                task_dense_meta.push(Some(DenseTaskMeta {
                    lu_offset: layout.lu,
                    ipiv_offset: layout.piv,
                }));
                layout.reserve(dim).expect("BTF dense layout overflow");
            } else {
                task_dense_meta.push(None);
                if dim > max_gp_block_dim {
                    max_gp_block_dim = dim;
                }
                if col_order.is_some() {
                    ord_tasks.push(task_idx);
                    ord_weights.push(matrix.nnz() as f64 + dim as f64);
                }
            }
        }
    }

    let mut task_col_perms: Vec<Option<Vec<usize>>> =
        (0..non_singleton_ids.len()).map(|_| None).collect();

    if let Some(ord_fn) = col_order
        && !ord_tasks.is_empty()
    {
        if ord_tasks.len() == 1 || pool.num_threads() <= 1 {
            for &task_idx in &ord_tasks {
                let block_id = non_singleton_ids[task_idx];
                if let BtfBlock::Block { matrix, .. } = &extracted.blocks[block_id] {
                    task_col_perms[task_idx] = ord_fn(matrix, opts);
                }
            }
        } else {
            let perm_view = DisjointSlice::new(&mut task_col_perms);
            pool.parallel_for_weighted(&ord_weights, |i| {
                let task_idx = ord_tasks[i];
                let block_id = non_singleton_ids[task_idx];
                if let BtfBlock::Block { matrix, .. } = &extracted.blocks[block_id] {
                    let perm = ord_fn(matrix, opts);
                    // SAFETY: `ord_tasks` holds strictly distinct `task_idx` values.
                    unsafe {
                        *perm_view.get_mut(task_idx) = perm;
                    }
                }
            });
        }
    }

    let task_mf_est_flops = vec![None; non_singleton_ids.len()];

    KluBlockPlan {
        btf: Arc::new(btf),
        extracted: Arc::new(extracted),
        source_values: Vec::new(),
        task_col_perms,
        task_mf_est_flops,
        task_dense_meta,
        non_singleton_ids,
        non_singleton_weights,
        total_non_singleton_work,
        total_dense_lu: layout.lu,
        total_dense_ipiv: layout.piv,
        max_gp_block_dim,
    }
}

/// Reusable scratch buffers for [`KluBlockFactors`] forward, transpose, and multi-RHS solves.
#[derive(Clone, Debug, Default)]
pub struct KluSolveWorkspace {
    pub rhs_btf: Vec<f64>,
    pub sol_btf: Vec<f64>,
    pub block_work: Vec<f64>,
}

impl KluSolveWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn ensure_size(&mut self, n: usize, max_block: usize) {
        if self.rhs_btf.len() < n {
            self.rhs_btf.resize(n, 0.0);
        }
        if self.sol_btf.len() < n {
            self.sol_btf.resize(n, 0.0);
        }
        if self.block_work.len() < max_block {
            self.block_work.resize(max_block, 0.0);
        }
    }
}

/// Summary of a [`KluBlockFactors::refactor_values`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KluRefactorSummary {
    pub gp_blocks_reused: usize,
    pub gp_blocks_repivoted: usize,
    pub dense_blocks_refactored: usize,
    pub multifrontal_blocks_refactored: usize,
    pub singletons_refactored: usize,
}

/// Complete BTF block-upper-triangular LU factorization of `D_r * A * D_c`.
#[derive(Debug)]
pub struct KluBlockFactors {
    pub n: usize,
    pub btf: Arc<BtfDecomposition>,
    /// Extracted diagonal blocks + flat off-diagonal upper CSC + value maps for `O(nnz)` refactor.
    pub extracted: Arc<BtfExtractedBlocks>,
    /// Factor for each diagonal block `0..btf.num_blocks`.
    pub blocks: Vec<BlockFactor>,
    /// Flat contiguous arena storing col-major `LU` data for all `BlockFactor::Dense` blocks.
    pub dense_lu_arena: Vec<f64>,
    /// Flat contiguous arena storing `ipiv` swap indices for all `BlockFactor::Dense` blocks.
    pub dense_ipiv_arena: Vec<u16>,
    /// Flat contiguous arena storing local row equilibrations for
    /// all `BlockFactor::Dense` blocks, indexed with the same `dref.ipiv_offset..+dref.dim`
    /// range as `dense_ipiv_arena`.
    pub dense_row_scale_arena: Vec<f64>,
    /// Row scaling `D_r` in original matrix coordinates (`len == n`, empty = unscaled identity).
    pub row_scale: Vec<f64>,
    /// Column scaling `D_c` in original matrix coordinates (`len == n`, empty = unscaled identity).
    pub col_scale: Vec<f64>,
    /// Cached non-singleton block IDs, LPT weights, and total work for zero-alloc `refactor_values()`.
    non_singleton_ids: Vec<usize>,
    non_singleton_weights: Vec<f64>,
    total_non_singleton_work: f64,
    // Any in-place update may fail after modifying only some blocks.
    usable: bool,
    /// Cumulative factorization statistics.
    pub stats: LuStats,
}

// ============================================================================
// Dense Tiny-Block Fast Path (Col-Major Partial Pivoting, Zero Per-Block Alloc)
// ============================================================================

/// Scatter a small `dim x dim` `CscMatrix` into a col-major `dim * dim` dense buffer, returning
/// `max |a_ij|`. Zeroes `dst` first; performs zero heap allocations.
#[inline]
pub fn scatter_csc_to_dense_col_major(mat: &CscMatrix, dst: &mut [f64]) -> f64 {
    let dim = mat.n_cols;
    debug_assert_eq!(mat.n_rows, dim);
    debug_assert_eq!(dst.len(), dim * dim);
    dst.fill(0.0);
    let mut max_a = 0.0f64;
    for j in 0..dim {
        let base = j * dim;
        let start = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        for p in start..end {
            let v = mat.values[p];
            dst[base + mat.row_idx[p]] = v;
            let av = v.abs();
            if av > max_a {
                max_a = av;
            }
        }
    }
    max_a
}

#[inline]
fn replace_tiny(v: f64, floor: f64, count: &mut usize) -> f64 {
    if v.abs() < floor {
        *count += 1;
        floor.copysign(v)
    } else {
        v
    }
}

#[inline]
fn singleton(
    value: f64,
    block_id: usize,
    floor: f64,
    count: &mut usize,
) -> Result<BlockFactor, LuError> {
    if !value.is_finite() {
        return Err(LuError::NumericalBreakdown(format!(
            "non-finite 1x1 BTF singleton block {block_id}: {value}"
        )));
    }
    let val = replace_tiny(value, floor, count);
    let inv = 1. / val;
    if val == 0. || !inv.is_finite() {
        return Err(LuError::Singular(format!(
            "singular 1x1 BTF singleton block {block_id}: {val:e}"
        )));
    }
    Ok(BlockFactor::Singleton { val, inv })
}

fn singleton_threshold(blocks: &[BtfBlock], opts: &LuOptions) -> Result<f64, LuError> {
    opts.validate()?;
    // Avoid reading every non-singleton value twice in strict mode.
    if opts.small_pivot_tol == 0. {
        return Ok(0.);
    }
    let mut peak = 0.0_f64;
    for block in blocks {
        match block {
            BtfBlock::Singleton { value, .. } => peak = peak.max(value.abs()),
            BtfBlock::Block { matrix, .. } => {
                for &v in &matrix.values {
                    peak = peak.max(v.abs());
                }
            }
        }
    }
    super::perturbation_floor(opts.small_pivot_tol, peak)
}

/// In-place col-major partial-pivoting LU factorization (`P * B = L * U`) for a dense
/// `dim x dim` block (`dim >= 1`).
///
/// Stores unit-lower `L` strictly below the diagonal and upper `U` on and above the diagonal
/// in `lu`, and LAPACK-style row swap indices in `ipiv` (`ipiv[k] >= k`).
/// Returns `(tiny_pivots, flops)`.
#[inline]
pub fn factor_dense_col_major(
    lu: &mut [f64],
    ipiv: &mut [u16],
    dim: usize,
    small_pivot_tol: f64,
    max_a_abs: f64,
) -> Result<(usize, f64), LuError> {
    debug_assert_eq!(lu.len(), dim * dim);
    debug_assert_eq!(ipiv.len(), dim);

    let tiny_thresh = super::perturbation_floor(small_pivot_tol, max_a_abs)?;
    let strict_rel_tol = if small_pivot_tol == 0.0 {
        strict_singular_rel_tol(dim)
    } else {
        0.0
    };

    if dim == 0 {
        return Ok((0, 0.0));
    }
    if dim == 1 {
        let mut tiny = 0;
        let v = replace_tiny(lu[0], tiny_thresh, &mut tiny);
        lu[0] = v;
        let inv = 1.0 / v;
        if !v.is_finite() || !inv.is_finite() || v == 0.0 {
            return Err(LuError::Singular(format!(
                "singular 1x1 dense block: {v:e}"
            )));
        }
        ipiv[0] = 0;
        return Ok((tiny, 1.0));
    }
    if dim == 2 {
        // Unrolled 2x2 col-major partial-pivoting LU:
        // col 0: [lu[0], lu[1]], col 1: [lu[2], lu[3]]
        let a00 = lu[0];
        let a10 = lu[1];
        let a01 = lu[2];
        let a11 = lu[3];
        if !(a00.is_finite() && a10.is_finite() && a01.is_finite() && a11.is_finite()) {
            return Err(LuError::NumericalBreakdown("non-finite 2x2 dense block".into()));
        }
        let mut tiny = 0usize;
        if a10.abs() > a00.abs() {
            // Swap row 0 and row 1
            ipiv[0] = 1;
            lu[0] = a10;
            lu[1] = a00;
            lu[2] = a11;
            lu[3] = a01;
        } else {
            ipiv[0] = 0;
        }
        ipiv[1] = 1;
        let u00 = replace_tiny(lu[0], tiny_thresh, &mut tiny);
        lu[0] = u00;
        let inv0 = 1.0 / u00;
        if u00 == 0.0 || !inv0.is_finite() {
            return Err(LuError::Singular(format!(
                "singular 2x2 dense block (piv 0 = {u00:e})"
            )));
        }
        let l10 = lu[1] * inv0;
        lu[1] = l10;
        let prod = l10 * lu[2];
        let u11_mag = lu[3].abs().max(prod.abs());
        let u11 = replace_tiny(lu[3] - prod, tiny_thresh, &mut tiny);
        lu[3] = u11;
        let inv1 = 1.0 / u11;
        if !u11.is_finite() {
            return Err(LuError::NumericalBreakdown("non-finite 2x2 pivot 1".into()));
        }
        if u11 == 0.0
            || !inv1.is_finite()
            || (strict_rel_tol > 0.0 && u11.abs() <= strict_rel_tol * u11_mag)
        {
            return Err(LuError::Singular(format!(
                "singular 2x2 dense block (piv 1 = {u11:e})"
            )));
        }
        return Ok((tiny, 4.0));
    }

    // Track per-entry maximum contributing magnitude (stack-allocated for dim <= 64, zero heap
    // alloc) when small_pivot_tol == 0.0 so strict singular detection catches ONLY true
    // catastrophic cancellation (|entry| / entry_mag <= strict_rel_tol) while preserving exact
    // small-magnitude physical trace-species pivots (e.g. lhr17/34/71 8x8 blocks with 1.36e-17
    // pivots where |piv| / entry_mag == 1.0).
    let n2 = dim * dim;
    let mut stack_mag = [0.0f64; 4096];
    let mut heap_mag: Vec<f64> = Vec::new();
    let entry_mag: &mut [f64] = if strict_rel_tol > 0.0 {
        let buf = if dim <= 64 {
            &mut stack_mag[..n2]
        } else {
            heap_mag.resize(n2, 0.0);
            &mut heap_mag[..n2]
        };
        for idx in 0..n2 {
            buf[idx] = lu[idx].abs();
        }
        buf
    } else {
        &mut []
    };

    let mut tiny_pivots = 0usize;

    for k in 0..dim {
        let col_k_base = k * dim;
        // 1. Find partial pivot in rows k..dim down column k
        let mut piv_row = k;
        let mut max_val = lu[col_k_base + k].abs();
        if !lu[col_k_base + k].is_finite() {
            return Err(LuError::NumericalBreakdown(format!(
                "non-finite entry in dense block ({dim}x{dim}) col {k}"
            )));
        }
        for i in (k + 1)..dim {
            let v = lu[col_k_base + i];
            if !v.is_finite() {
                return Err(LuError::NumericalBreakdown(format!(
                    "non-finite entry in dense block ({dim}x{dim}) at ({i}, {k})"
                )));
            }
            let av = v.abs();
            if av > max_val {
                max_val = av;
                piv_row = i;
            }
        }

        let piv = replace_tiny(lu[col_k_base + piv_row], tiny_thresh, &mut tiny_pivots);
        lu[col_k_base + piv_row] = piv;
        let inv_piv = 1.0 / piv;
        let piv_cancelled =
            strict_rel_tol > 0.0 && max_val <= strict_rel_tol * entry_mag[col_k_base + piv_row];
        if piv == 0.0 || !inv_piv.is_finite() || piv_cancelled {
            return Err(LuError::Singular(format!(
                "singular dense block ({dim}x{dim}) at pivot {k}: {piv:e}"
            )));
        }

        ipiv[k] = piv_row as u16;

        // 2. Swap row k and row piv_row across all columns 0..dim (LAPACK convention)
        if piv_row != k {
            for j in 0..dim {
                let base = j * dim;
                lu.swap(base + k, base + piv_row);
            }
            if strict_rel_tol > 0.0 {
                for j in k..dim {
                    let base = j * dim;
                    entry_mag.swap(base + k, base + piv_row);
                }
            }
        }

        // 3. Scale multipliers below diagonal in column k
        let below = &mut lu[col_k_base + k + 1..col_k_base + dim];
        if strict_rel_tol > 0.0 {
            // Direct division preserves exact ratios such as v / (2*v).
            // A rounded reciprocal can move that ratio by an ulp, enough
            // to obscure an independent trace-scale pivot in a later column.
            let pivot_ratio = (entry_mag[col_k_base + k] * inv_piv.abs()).max(1.0);
            let mag = &mut entry_mag[col_k_base + k + 1..col_k_base + dim];
            for (x, bound) in below.iter_mut().zip(mag) {
                *x /= piv;
                // Scale the two first-order terms of d(x/p) separately.
                // Exact zeros never enter the update. A nonzero residual
                // can be magnified by division through a trace pivot.
                *bound = if *x == 0.0 {
                    0.0
                } else {
                    (*bound * inv_piv.abs()).max(x.abs() * pivot_ratio)
                };
            }
        } else {
            for x in below {
                *x *= inv_piv;
            }
        }

        // 4. Rank-1 trailing update: split_at_mut gives LLVM provably disjoint slices
        // for full AVX2/AVX-512 FMA vectorization down each column j > k.
        if k + 1 < dim {
            let split_idx = (k + 1) * dim;
            let (left, right) = lu.split_at_mut(split_idx);
            let col_k = &left[col_k_base + k + 1..col_k_base + dim];
            let rem_rows = dim - (k + 1);
            let rem_cols = dim - (k + 1);
            if strict_rel_tol > 0.0 {
                let (mag_left, mag_right) = entry_mag.split_at_mut(split_idx);
                let col_mag = &mag_left[col_k_base + k + 1..col_k_base + dim];
                for j_rel in 0..rem_cols {
                    let col_j = &mut right[j_rel * dim..(j_rel + 1) * dim];
                    let u_kj = col_j[k];
                    if u_kj == 0.0 {
                        continue;
                    }
                    let u_mag = mag_right[j_rel * dim + k];
                    let dst = &mut col_j[k + 1..k + 1 + rem_rows];
                    let mdst = &mut mag_right[j_rel * dim + k + 1..j_rel * dim + dim];
                    // Carry the largest scale through both first-order
                    // terms of d(L*U). Keeping only |L*U| can reset the
                    // scale after cancellation in either factor.
                    let u_bound = u_kj.abs().max(u_mag);
                    for i in 0..rem_rows {
                        dst[i] -= col_k[i] * u_kj;
                        let scale = (col_mag[i] * u_kj.abs()).max(col_k[i].abs() * u_bound);
                        mdst[i] = mdst[i].max(scale);
                    }
                }

                // Strict-mode vanishing-row check using per-entry cancellation ratio
                // |entry| <= strict_rel_tol * entry_mag: catches cancelled dependent rows
                // (e.g. rank_def_64 at k=0) while never falsely flagging untouched trace-species
                // entries (where |entry| == entry_mag).
                for i_rel in 0..rem_rows {
                    if col_k[i_rel] == 0.0 {
                        continue;
                    }
                    let row_i = k + 1 + i_rel;
                    if right[row_i].abs() <= strict_rel_tol * mag_right[row_i] {
                        let mut vanished = true;
                        for j_rel in 1..rem_cols {
                            let idx = j_rel * dim + row_i;
                            if right[idx].abs() > strict_rel_tol * mag_right[idx] {
                                vanished = false;
                                break;
                            }
                        }
                        if vanished {
                            return Err(LuError::Singular(format!(
                                "singular dense block ({dim}x{dim}): row {row_i} vanished after step {k}"
                            )));
                        }
                    }
                }
            } else {
                for j_rel in 0..rem_cols {
                    let col_j = &mut right[j_rel * dim..(j_rel + 1) * dim];
                    let u_kj = col_j[k];
                    if u_kj != 0.0 {
                        let dst = &mut col_j[k + 1..k + 1 + rem_rows];
                        for i in 0..rem_rows {
                            dst[i] -= col_k[i] * u_kj;
                        }
                    }
                }
            }
        }
    }

    let d = dim as f64;
    let flops = (2.0 / 3.0) * d * d * d;
    Ok((tiny_pivots, flops))
}

/// Locally row-equilibrate a col-major `dim x dim` dense block
/// before calling [`factor_dense_col_major`]. Gives scaled partial pivoting accuracy and prevents
/// global multi-decade row scale spread from distorting small BTF blocks (e.g. `lhr34`/`lhr71`).
#[inline]
pub fn equilibrate_and_factor_dense_col_major(
    lu: &mut [f64],
    ipiv: &mut [u16],
    row_scale: &mut [f64],
    dim: usize,
    small_pivot_tol: f64,
) -> Result<(usize, f64), LuError> {
    debug_assert_eq!(lu.len(), dim * dim);
    debug_assert_eq!(ipiv.len(), dim);
    debug_assert_eq!(row_scale.len(), dim);

    if dim == 0 {
        return Ok((0, 0.0));
    }

    // Pass 1: compute row infinity norms
    row_scale.fill(0.0);
    for j in 0..dim {
        let base = j * dim;
        for i in 0..dim {
            let v = lu[base + i];
            if !v.is_finite() {
                return Err(LuError::NumericalBreakdown(format!(
                    "non-finite entry in dense block ({dim}x{dim}) at ({i}, {j})"
                )));
            }
            let av = v.abs();
            if av > row_scale[i] {
                row_scale[i] = av;
            }
        }
    }

    // Pass 2: compute inverse row scales.
    for i in 0..dim {
        let rm = row_scale[i];
        let inv = 1.0 / rm;
        if rm == 0.0 || !inv.is_finite() {
            if small_pivot_tol > 0. {
                // A zero row has no natural scale. Leave it unscaled and
                // let the dense kernel perturb and count the pivot once.
                row_scale[i] = if rm == 0. { 1. } else { f64::MAX };
                continue;
            }
            return Err(LuError::Singular(format!(
                "zero or non-invertible row {i} in dense block ({dim}x{dim}): row_max={rm:e}"
            )));
        }
        row_scale[i] = if dim >= 3 && small_pivot_tol == 0.0 {
            // Keep exact dependencies exact through row scaling, within
            // the normal range. The exponent alone gives a row maximum
            // between 1/2 and 1 except at the extreme exponent limits.
            f64::from_bits(inv.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
        } else {
            inv
        };
    }

    // Pass 3: apply the same row scales that will be used in the solve.
    for j in 0..dim {
        let base = j * dim;
        for i in 0..dim {
            lu[base + i] *= row_scale[i];
        }
    }

    factor_dense_col_major(lu, ipiv, dim, small_pivot_tol, 1.0)
}

/// Solve `B * x = b` in place using col-major `lu` and `ipiv` produced by [`factor_dense_col_major`].
#[inline]
pub fn solve_dense_col_major(lu: &[f64], ipiv: &[u16], dim: usize, x: &mut [f64]) {
    debug_assert_eq!(lu.len(), dim * dim);
    debug_assert_eq!(ipiv.len(), dim);
    debug_assert_eq!(x.len(), dim);

    if dim == 0 {
        return;
    }
    if dim == 2 {
        if ipiv[0] != 0 {
            x.swap(0, 1);
        }
        x[1] -= lu[1] * x[0];
        let x1 = x[1] / lu[3];
        x[1] = x1;
        x[0] = (x[0] - lu[2] * x1) / lu[0];
        return;
    }

    // 1. Apply row swaps P forward
    for k in 0..dim {
        let p = ipiv[k] as usize;
        if p != k {
            x.swap(k, p);
        }
    }
    // 2. Forward solve L * y = P * b (unit lower, col-major)
    for j in 0..dim {
        let xj = x[j];
        if xj != 0.0 {
            let base = j * dim;
            for i in (j + 1)..dim {
                x[i] -= lu[base + i] * xj;
            }
        }
    }
    // 3. Backward solve U * z = y (upper, col-major)
    for j in (0..dim).rev() {
        let base = j * dim;
        let xj = x[j] / lu[base + j];
        x[j] = xj;
        if xj != 0.0 {
            for i in 0..j {
                x[i] -= lu[base + i] * xj;
            }
        }
    }
}

/// Solve `B^T * x = b` in place using col-major `lu` and `ipiv` produced by [`factor_dense_col_major`].
#[inline]
pub fn solve_dense_col_major_transpose(lu: &[f64], ipiv: &[u16], dim: usize, x: &mut [f64]) {
    debug_assert_eq!(lu.len(), dim * dim);
    debug_assert_eq!(ipiv.len(), dim);
    debug_assert_eq!(x.len(), dim);

    if dim == 0 {
        return;
    }
    if dim == 2 {
        let y0 = x[0] / lu[0];
        let y1 = (x[1] - lu[2] * y0) / lu[3];
        x[0] = y0 - lu[1] * y1;
        x[1] = y1;
        if ipiv[0] != 0 {
            x.swap(0, 1);
        }
        return;
    }

    // 1. Forward solve U^T * y = b
    for j in 0..dim {
        let base = j * dim;
        let mut s = x[j];
        for i in 0..j {
            s -= lu[base + i] * x[i];
        }
        x[j] = s / lu[base + j];
    }
    // 2. Backward solve L^T * z = y
    for j in (0..dim).rev() {
        let base = j * dim;
        let mut s = x[j];
        for i in (j + 1)..dim {
            s -= lu[base + i] * x[i];
        }
        x[j] = s;
    }
    // 3. Apply row swaps P^T in reverse
    for k in (0..dim).rev() {
        let p = ipiv[k] as usize;
        if p != k {
            x.swap(k, p);
        }
    }
}

// ============================================================================
// Sound Parallel Disjoint-Slot Helpers for Flat-Arena BTF Block Factorization
// ============================================================================

/// Wrapper allowing parallel workers to write strictly disjoint ranges of a pre-allocated slice
/// when each task index owns a non-overlapping sub-range.
struct DisjointSlice<'a, T> {
    ptr: *mut T,
    len: usize,
    _marker: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: Callers guarantee each parallel task accesses a strictly disjoint index range.
unsafe impl<T: Send> Sync for DisjointSlice<'_, T> {}

impl<'a, T> DisjointSlice<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// Caller must ensure `[offset..offset + count]` does not alias any other active borrow.
    #[inline]
    unsafe fn range_mut(&self, offset: usize, count: usize) -> &mut [T] {
        assert!(offset <= self.len && count <= self.len - offset);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), count) }
    }

    /// # Safety
    /// Caller must ensure no other thread concurrently accesses `idx`.
    #[inline]
    unsafe fn get_mut(&self, idx: usize) -> &mut T {
        assert!(idx < self.len);
        unsafe { &mut *self.ptr.add(idx) }
    }
}

/// Wrapper allowing parallel workers to write or mutate one unique element `slots[idx]` per task.
struct DisjointSlots<T> {
    slots: Vec<UnsafeCell<T>>,
}

// SAFETY: Callers guarantee each parallel task accesses a unique `idx` at most once.
unsafe impl<T: Send> Sync for DisjointSlots<T> {}

impl<T> DisjointSlots<T> {
    fn from_vec(v: Vec<T>) -> Self {
        Self {
            slots: v.into_iter().map(UnsafeCell::new).collect(),
        }
    }

    /// # Safety
    /// Caller must ensure no other thread concurrently accesses `idx`.
    #[inline]
    unsafe fn get_mut(&self, idx: usize) -> &mut T {
        unsafe { &mut *self.slots[idx].get() }
    }

    fn into_vec(self) -> Vec<T> {
        self.slots.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

// ============================================================================
// BTF Block Factorization Orchestrator
// ============================================================================

#[cold]
fn invalid_tasks() -> LuError {
    LuError::InvalidMatrix(
        "BTF block tasks or dense arena offsets do not match the extracted blocks".into(),
    )
}

// Plans, extracted blocks and dense descriptors are publicly editable.
// Verify the task order and exact arena partition in the singleton pass,
// before any raw pointers are shared with workers.
#[derive(Default)]
struct BlockLayout {
    next: usize,
    lu: usize,
    piv: usize,
}
impl BlockLayout {
    fn consume(
        &mut self,
        ids: &[usize],
        id: usize,
        matrix: &CscMatrix,
        dense: Option<DenseBlockRef>,
    ) -> Result<(), LuError> {
        let dim = matrix.n_cols;
        if ids.get(self.next) != Some(&id) || dim < 2 || dim != matrix.n_rows {
            return Err(invalid_tasks());
        }
        self.next += 1;
        if let Some(d) = dense {
            if d.dim != dim
                || dim > u16::MAX as usize
                || d.lu_offset != self.lu
                || d.ipiv_offset != self.piv
            {
                return Err(invalid_tasks());
            }
            self.reserve(dim)?;
        }
        Ok(())
    }

    fn reserve(&mut self, dim: usize) -> Result<(), LuError> {
        self.lu = self
            .lu
            .checked_add(dim.checked_mul(dim).ok_or_else(invalid_tasks)?)
            .ok_or_else(invalid_tasks)?;
        self.piv = self.piv.checked_add(dim).ok_or_else(invalid_tasks)?;
        Ok(())
    }

    fn finish(self, tasks: usize, lu: usize, piv: usize) -> Result<(), LuError> {
        if self.next == tasks && self.lu == lu && self.piv == piv {
            Ok(())
        } else {
            Err(invalid_tasks())
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DenseTaskMeta {
    lu_offset: usize,
    ipiv_offset: usize,
}

#[inline]
fn mf_can_use_workers(est: Option<f64>) -> bool {
    est.is_some_and(|x| {
        x.is_finite() && x >= crate::numeric::multifrontal::SMALL_MATRIX_1T_FLOP_THRESHOLD
    })
}

/// Partition non-singleton BTF tasks into `(dominant, remainder)`.
/// Dominant MF blocks (strictly exceeding an equal per-thread share) run at pool depth 0
/// largest-first; equal-share and non-MF blocks stay in the parallel remainder.
fn partition_btf_tasks<P>(
    num_tasks: usize,
    weights: &[f64],
    total_work: f64,
    n_threads: usize,
    mut is_mf_eligible: P,
) -> (Vec<usize>, Vec<usize>)
where
    P: FnMut(usize) -> bool,
{
    let n_threads_f = n_threads as f64;
    let threshold = total_work * (1.0 + 1e-12);
    let mut dominant: Vec<usize> = Vec::new();
    let mut remainder: Vec<usize> = Vec::new();
    for task_idx in 0..num_tasks {
        let is_mf = is_mf_eligible(task_idx);
        let dom = is_mf && weights[task_idx] * n_threads_f > threshold;
        if dom {
            dominant.push(task_idx);
        } else {
            remainder.push(task_idx);
        }
    }
    dominant.sort_unstable_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    (dominant, remainder)
}

/// Partition BTF non-singleton tasks so dominant multifrontal blocks run directly on the
/// calling thread at pool depth 0 (unlocking full `execute_tree_dag` + `TopLevel` intra-front
/// parallelism across all workers) while smaller blocks execute in parallel via `DagPool`.
fn dispatch_btf_tasks<F, P>(
    num_tasks: usize,
    weights: &[f64],
    total_work: f64,
    pool: &DagPool,
    aborted: &AtomicBool,
    is_mf_eligible: P,
    run_task: F,
) where
    F: Fn(usize) + Sync,
    P: FnMut(usize) -> bool,
{
    if num_tasks == 0 {
        return;
    }
    let n_threads = pool.num_threads();
    if num_tasks <= 1 || n_threads <= 1 || total_work < KLU_PAR_WORK_THRESHOLD {
        for task_idx in 0..num_tasks {
            if aborted.load(Ordering::Acquire) {
                break;
            }
            run_task(task_idx);
        }
        return;
    }

    let (dominant, remainder) =
        partition_btf_tasks(num_tasks, weights, total_work, n_threads, is_mf_eligible);

    for task_idx in dominant {
        if aborted.load(Ordering::Acquire) {
            break;
        }
        run_task(task_idx);
    }

    if aborted.load(Ordering::Acquire) || remainder.is_empty() {
        return;
    }
    if remainder.len() == 1 {
        run_task(remainder[0]);
    } else {
        let rem_weights: Vec<f64> = remainder.iter().map(|&idx| weights[idx]).collect();
        pool.parallel_for_weighted(&rem_weights, |rem_i| {
            run_task(remainder[rem_i]);
        });
    }
}

#[inline]
fn estimate_block_weight(mat: &CscMatrix, small_limit: usize) -> f64 {
    let dim = mat.n_cols;
    let d = dim as f64;
    if dim <= small_limit {
        (2.0 / 3.0) * d * d * d
    } else if should_dispatch_multifrontal(mat) {
        (mat.nnz() as f64) * d.sqrt() * 4.0 + d * d
    } else {
        (mat.nnz() as f64) * d.ln().max(1.0) * 2.0
    }
}

/// Factor all diagonal blocks of `extracted` into a [`KluBlockFactors`], exploiting:
/// - a single tight scalar loop for all `1x1` singletons,
/// - flat-arena col-major dense LU for `2x2..=opts.btf_small_block_limit` blocks,
/// - Gilbert-Peierls sparse LU (`gp_lu`) for medium/sparse irreducible blocks,
/// - optional AVX-512 multifrontal dispatch via `hooks.large_block` for large dense blocks,
/// - parallel LPT block factorization via `pool.parallel_for_weighted`.
///
/// `row_scale` and `col_scale` record the scaling already applied when constructing `extracted`
/// (pass empty slices if `extracted` is unscaled).
pub fn klu_factor_blocks(
    extracted: BtfExtractedBlocks,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    opts: &LuOptions,
    pool: &DagPool,
    hooks: &KluFactorHooks<'_>,
    ws: &mut KluWorkspace,
) -> Result<KluBlockFactors, LuError> {
    let n = extracted.n;
    if !row_scale.is_empty() && row_scale.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "klu_factor_blocks row_scale len {} != n ({n})",
            row_scale.len()
        )));
    }
    if !col_scale.is_empty() && col_scale.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "klu_factor_blocks col_scale len {} != n ({n})",
            col_scale.len()
        )));
    }

    let num_blocks = extracted.blocks.len();
    let small_limit = opts.btf_small_block_limit.min(u16::MAX as usize);
    let btf = BtfDecomposition {
        num_blocks,
        block_offsets: extracted.block_offsets.clone(),
        perm_r: extracted.perm_r.clone(),
        perm_c: extracted.perm_c.clone(),
        singletons: extracted.num_singletons,
        max_block_size: extracted.max_block_size,
    };

    let tiny_thresh = singleton_threshold(&extracted.blocks, opts)?;

    // Pass 1: Classify blocks, factor all 1x1 singletons in one tight pass, and pre-size
    // the flat dense LU arena so zero per-block heap allocations occur during factorization.
    let mut block_slots: Vec<Option<BlockFactor>> = (0..num_blocks).map(|_| None).collect();
    let mut non_singleton_ids: Vec<usize> = Vec::new();
    let mut dense_meta: Vec<Option<DenseTaskMeta>> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut layout = BlockLayout::default();
    let mut total_non_singleton_work = 0.0f64;
    let mut singleton_tiny = 0usize;
    let mut singleton_count = 0usize;

    for (id, blk) in extracted.blocks.iter().enumerate() {
        if blk.block_id() != id {
            return Err(invalid_tasks());
        }
        match blk {
            BtfBlock::Singleton {
                block_id, value, ..
            } => {
                block_slots[*block_id] = Some(singleton(
                    *value,
                    *block_id,
                    tiny_thresh,
                    &mut singleton_tiny,
                )?);
                singleton_count += 1;
            }
            BtfBlock::Block {
                block_id, matrix, ..
            } => {
                let dim = matrix.n_cols;
                if dim < 2 || dim != matrix.n_rows {
                    return Err(invalid_tasks());
                }
                let w = estimate_block_weight(matrix, small_limit);
                non_singleton_ids.push(*block_id);
                weights.push(w);
                total_non_singleton_work += w;
                if dim <= small_limit {
                    dense_meta.push(Some(DenseTaskMeta {
                        lu_offset: layout.lu,
                        ipiv_offset: layout.piv,
                    }));
                    layout.reserve(dim)?;
                } else {
                    dense_meta.push(None);
                }
            }
        }
    }

    let mut dense_lu_arena = vec![0.0f64; layout.lu];
    let mut dense_ipiv_arena = vec![0u16; layout.piv];
    let mut dense_row_scale_arena = vec![1.0f64; layout.piv];

    // Pass 2: Factor all non-singleton blocks in parallel via DagPool::parallel_for_weighted.
    ws.ensure_threads(pool.num_threads());
    let num_tasks = non_singleton_ids.len();
    let task_results: DisjointSlots<Option<(BlockFactor, f64, usize, usize, usize, usize, usize)>> =
        DisjointSlots::from_vec((0..num_tasks).map(|_| None).collect());

    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<LuError>> = Mutex::new(None);
    let dense_lu_view = DisjointSlice::new(&mut dense_lu_arena);
    let dense_ipiv_view = DisjointSlice::new(&mut dense_ipiv_arena);
    let dense_rscale_view = DisjointSlice::new(&mut dense_row_scale_arena);

    let run_task = |task_idx: usize| {
        if aborted.load(Ordering::Acquire) {
            return;
        }
        let block_id = non_singleton_ids[task_idx];
        let BtfBlock::Block { matrix, .. } = &extracted.blocks[block_id] else {
            unreachable!();
        };
        let dim = matrix.n_cols;

        let res: Result<(BlockFactor, f64, usize, usize, usize, usize, usize), LuError> =
            if let Some(meta) = dense_meta[task_idx] {
                // SAFETY: Each task_idx has a unique, disjoint [lu_offset..lu_offset+dim*dim]
                // and [ipiv_offset..ipiv_offset+dim] slice pre-assigned in Pass 1.
                let lu_slice = unsafe { dense_lu_view.range_mut(meta.lu_offset, dim * dim) };
                let ipiv_slice = unsafe { dense_ipiv_view.range_mut(meta.ipiv_offset, dim) };
                let rscale_slice = unsafe { dense_rscale_view.range_mut(meta.ipiv_offset, dim) };
                let _ = scatter_csc_to_dense_col_major(matrix, lu_slice);
                equilibrate_and_factor_dense_col_major(
                    lu_slice,
                    ipiv_slice,
                    rscale_slice,
                    dim,
                    opts.small_pivot_tol,
                )
                .map(
                    |(tiny, flops)| {
                        let nnz_l = dim * (dim + 1) / 2;
                        let nnz_u = dim * (dim + 1) / 2;
                        (
                            BlockFactor::Dense(DenseBlockRef {
                                dim,
                                lu_offset: meta.lu_offset,
                                ipiv_offset: meta.ipiv_offset,
                            }),
                            flops,
                            nnz_l,
                            nnz_u,
                            tiny,
                            0,
                            0,
                        )
                    },
                )
            } else {
                // Large dense block: offer to multifrontal AVX-512 hook if provided.
                let mut mf_done = None;
                if should_dispatch_multifrontal(matrix)
                    && let Some(hook) = hooks.large_block
                {
                    match hook(matrix, opts, pool) {
                        Ok(Some(mf)) => mf_done = Some(Ok(mf)),
                        Ok(None) => {}
                        Err(e) => mf_done = Some(Err(e)),
                    }
                }
                if let Some(mf_res) = mf_done {
                    mf_res.map(|mf| {
                        let flops = mf.flops();
                        let nnz_l = mf.nnz_l();
                        let nnz_u = mf.nnz_u();
                        let tiny = mf.tiny_pivots();
                        let delayed = mf.delayed_pivots();
                        let sn = mf.num_supernodes();
                        (BlockFactor::Multifrontal(mf), flops, nnz_l, nnz_u, tiny, delayed, sn)
                    })
                } else {
                    // Medium / sparse irreducible block: Gilbert-Peierls left-looking sparse LU.
                    let col_perm = hooks.col_order.and_then(|ord| ord(matrix, opts));
                    let tid = pool.current_worker_id() % ws.gp_workspaces.len();
                    let mut gp_ws = ws.gp_workspaces[tid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let mut gp_factors = GpFactors::default();
                    gp_factor_into(
                        matrix,
                        col_perm.as_deref(),
                        opts,
                        GpPivotPolicy::configured(opts),
                        &mut gp_ws,
                        &mut gp_factors,
                    )
                    .map(|()| {
                        let flops = gp_factors.flops;
                        let nnz_l = gp_factors.nnz_l;
                        let nnz_u = gp_factors.nnz_u;
                        let tiny = gp_factors.tiny_pivots;
                        (BlockFactor::SparseGp(Box::new(gp_factors)), flops, nnz_l, nnz_u, tiny, 0, 0)
                    })
                }
            };

        match res {
            Ok(tuple) => {
                // SAFETY: Each task_idx in 0..num_tasks is executed at most once.
                unsafe {
                    *task_results.get_mut(task_idx) = Some(tuple);
                }
            }
            Err(e) => {
                aborted.store(true, Ordering::Release);
                let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if guard.is_none() {
                    *guard = Some(e);
                }
            }
        }
    };

    dispatch_btf_tasks(
        num_tasks,
        &weights,
        total_non_singleton_work,
        pool,
        &aborted,
        |task_idx| {
            if dense_meta[task_idx].is_some() || hooks.large_block.is_none() {
                return false;
            }
            let block_id = non_singleton_ids[task_idx];
            match &extracted.blocks[block_id] {
                BtfBlock::Block { matrix, .. } => should_dispatch_multifrontal(matrix),
                BtfBlock::Singleton { .. } => false,
            }
        },
        run_task,
    );

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let mut total_flops = singleton_count as f64;
    let mut total_nnz_l = singleton_count;
    let mut total_nnz_u = singleton_count + extracted.nnz_upper;
    let mut total_tiny = singleton_tiny;
    let mut total_delayed = 0usize;
    let mut total_supernodes = 0usize;

    for (task_idx, item) in task_results.into_vec().into_iter().enumerate() {
        let block_id = non_singleton_ids[task_idx];
        let (bf, flops, nnz_l, nnz_u, tiny, delayed, sn) =
            item.expect("all non-singleton BTF tasks must complete when no error occurred");
        block_slots[block_id] = Some(bf);
        total_flops += flops;
        total_nnz_l += nnz_l;
        total_nnz_u += nnz_u;
        total_tiny += tiny;
        total_delayed += delayed;
        total_supernodes += sn;
    }

    let blocks: Vec<BlockFactor> = block_slots
        .into_iter()
        .map(|opt| opt.expect("every BTF block must have a factor"))
        .collect();

    let stats = LuStats {
        n,
        nnz_a: extracted.nnz_diag_blocks + extracted.nnz_upper,
        nnz_l: total_nnz_l,
        nnz_u: total_nnz_u,
        num_btf_blocks: num_blocks,
        max_btf_block: extracted.max_block_size,
        num_singletons: extracted.num_singletons,
        num_supernodes: total_supernodes,
        delayed_pivots: total_delayed,
        tiny_pivots: total_tiny,
        flops_factor: total_flops,
        ..LuStats::default()
    };

    Ok(KluBlockFactors {
        usable: true,
        n,
        btf: Arc::new(btf),
        extracted: Arc::new(extracted),
        blocks,
        dense_lu_arena,
        dense_ipiv_arena,
        dense_row_scale_arena,
        row_scale,
        col_scale,
        non_singleton_ids,
        non_singleton_weights: weights,
        total_non_singleton_work,
        stats,
    })
}

#[derive(Clone, Copy, Default)]
struct TaskStat {
    flops: f64,
    nnz_l: usize,
    nnz_u: usize,
    tiny: usize,
    delayed: usize,
    supernodes: usize,
}

/// Fast numeric factorization using a pre-computed [`KluBlockPlan`] from [`klu_plan_blocks`].
///
/// Avoids all per-block AMD/COLAMD ordering, block classification, dense-arena offset
/// calculation, and (when `updated_a_values` equals the values bound with
/// [`KluBlockPlan::bind_source_values`]) every deep copy of the extracted BTF blocks: the
/// returned factors share the plan's `Arc<BtfExtractedBlocks>`. Block factors are written
/// straight into their final slots (no intermediate result tuples, no second `Vec` collect).
pub fn klu_factor_with_plan(
    plan: &KluBlockPlan,
    updated_a_values: Option<&[f64]>,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    opts: &LuOptions,
    pool: &DagPool,
    large_block: Option<
        &(dyn Fn(&CscMatrix, &LuOptions, &DagPool) -> Result<Option<Box<dyn LargeBlockFactor>>, LuError>
              + Sync),
    >,
    ws: &mut KluWorkspace,
) -> Result<KluBlockFactors, LuError> {
    let n = plan.extracted.n;
    if !row_scale.is_empty() && row_scale.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "klu_factor_with_plan row_scale len {} != n ({n})",
            row_scale.len()
        )));
    }
    if !col_scale.is_empty() && col_scale.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "klu_factor_with_plan col_scale len {} != n ({n})",
            col_scale.len()
        )));
    }

    // Share the plan's blocks when values are unchanged; otherwise deep-copy and refresh once.
    let extracted: Arc<BtfExtractedBlocks> = match updated_a_values {
        None => Arc::clone(&plan.extracted),
        Some(vals) if !plan.source_values.is_empty() && plan.source_values.as_slice() == vals => {
            Arc::clone(&plan.extracted)
        }
        Some(vals) => {
            let mut e = (*plan.extracted).clone();
            if !row_scale.is_empty() && !col_scale.is_empty() {
                e.refresh_values_scaled(vals, &row_scale, &col_scale)?;
            } else {
                e.refresh_values(vals)?;
            }
            Arc::new(e)
        }
    };

    let num_blocks = extracted.blocks.len();
    let tiny_thresh = singleton_threshold(&extracted.blocks, opts)?;

    // Pass 1: Factor singletons in one tight pass directly into the final `blocks` vector;
    // non-singleton slots hold a cheap placeholder until pass 2 overwrites them.
    let mut blocks: Vec<BlockFactor> = Vec::with_capacity(num_blocks);
    let mut singleton_tiny = 0usize;
    let mut singleton_count = 0usize;
    let count = plan.non_singleton_ids.len();
    if plan.task_dense_meta.len() != count
        || plan.task_col_perms.len() != count
        || plan.non_singleton_weights.len() != count
        || plan.task_mf_est_flops.len() != count
    {
        return Err(invalid_tasks());
    }
    let mut layout = BlockLayout::default();
    for (id, blk) in extracted.blocks.iter().enumerate() {
        if blk.block_id() != id {
            return Err(invalid_tasks());
        }
        match blk {
            BtfBlock::Singleton {
                block_id, value, ..
            } => {
                blocks.push(singleton(
                    *value,
                    *block_id,
                    tiny_thresh,
                    &mut singleton_tiny,
                )?);
                singleton_count += 1;
            }
            BtfBlock::Block { matrix, .. } => {
                let dref = plan
                    .task_dense_meta
                    .get(layout.next)
                    .ok_or_else(invalid_tasks)?
                    .map(|m| DenseBlockRef {
                        dim: matrix.n_cols,
                        lu_offset: m.lu_offset,
                        ipiv_offset: m.ipiv_offset,
                    });
                layout.consume(&plan.non_singleton_ids, id, matrix, dref)?;
                blocks.push(BlockFactor::Singleton { val: 0., inv: 0. });
            }
        }
    }

    layout.finish(count, plan.total_dense_lu, plan.total_dense_ipiv)?;

    // Pass 2: Factor non-singleton blocks using pre-computed dense offsets and col_perms.
    let mut dense_lu_arena = vec![0.0f64; plan.total_dense_lu];
    let mut dense_ipiv_arena = vec![0u16; plan.total_dense_ipiv];
    let mut dense_row_scale_arena = vec![1.0f64; plan.total_dense_ipiv];
    ws.ensure_threads(pool.num_threads());

    let num_tasks = plan.non_singleton_ids.len();
    let mut task_stats = vec![TaskStat::default(); num_tasks];

    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<LuError>> = Mutex::new(None);
    {
        let dense_lu_view = DisjointSlice::new(&mut dense_lu_arena);
        let dense_ipiv_view = DisjointSlice::new(&mut dense_ipiv_arena);
        let dense_rscale_view = DisjointSlice::new(&mut dense_row_scale_arena);
        let blocks_view = DisjointSlice::new(&mut blocks);
        let stats_view = DisjointSlice::new(&mut task_stats);
        let policy = GpPivotPolicy::configured(opts);

        let run_task = |task_idx: usize| {
            if aborted.load(Ordering::Acquire) {
                return;
            }
            let block_id = plan.non_singleton_ids[task_idx];
            let BtfBlock::Block { matrix, .. } = &extracted.blocks[block_id] else {
                unreachable!();
            };
            let dim = matrix.n_cols;

            let res: Result<(BlockFactor, TaskStat), LuError> =
                if let Some(meta) = plan.task_dense_meta[task_idx] {
                    // SAFETY: disjoint arena ranges pre-assigned per task in `klu_plan_blocks`.
                    let lu_slice = unsafe { dense_lu_view.range_mut(meta.lu_offset, dim * dim) };
                    let ipiv_slice = unsafe { dense_ipiv_view.range_mut(meta.ipiv_offset, dim) };
                    let rscale_slice =
                        unsafe { dense_rscale_view.range_mut(meta.ipiv_offset, dim) };
                    let _ = scatter_csc_to_dense_col_major(matrix, lu_slice);
                    equilibrate_and_factor_dense_col_major(
                        lu_slice,
                        ipiv_slice,
                        rscale_slice,
                        dim,
                        opts.small_pivot_tol,
                    )
                    .map(|(tiny, flops)| {
                            let nnz_tri = dim * (dim + 1) / 2;
                            (
                                BlockFactor::Dense(DenseBlockRef {
                                    dim,
                                    lu_offset: meta.lu_offset,
                                    ipiv_offset: meta.ipiv_offset,
                                }),
                                TaskStat {
                                    flops,
                                    nnz_l: nnz_tri,
                                    nnz_u: nnz_tri,
                                    tiny,
                                    delayed: 0,
                                    supernodes: 0,
                                },
                            )
                        })
                } else {
                    let mut mf_done = None;
                    if should_dispatch_multifrontal(matrix)
                        && let Some(hook) = large_block
                    {
                        match hook(matrix, opts, pool) {
                            Ok(Some(mf)) => mf_done = Some(Ok(mf)),
                            Ok(None) => {}
                            Err(e) => mf_done = Some(Err(e)),
                        }
                    }
                    if let Some(mf_res) = mf_done {
                        mf_res.map(|mf| {
                            let st = TaskStat {
                                flops: mf.flops(),
                                nnz_l: mf.nnz_l(),
                                nnz_u: mf.nnz_u(),
                                tiny: mf.tiny_pivots(),
                                delayed: mf.delayed_pivots(),
                                supernodes: mf.num_supernodes(),
                            };
                            (BlockFactor::Multifrontal(mf), st)
                        })
                    } else {
                        let col_perm = plan.task_col_perms[task_idx].as_deref();
                        let tid = pool.current_worker_id() % ws.gp_workspaces.len();
                        let mut gp_ws = ws.gp_workspaces[tid]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let mut gp_factors = Box::<GpFactors>::default();
                        gp_factor_into(matrix, col_perm, opts, policy, &mut gp_ws, &mut gp_factors)
                            .map(|()| {
                                let st = TaskStat {
                                    flops: gp_factors.flops,
                                    nnz_l: gp_factors.nnz_l,
                                    nnz_u: gp_factors.nnz_u,
                                    tiny: gp_factors.tiny_pivots,
                                    delayed: 0,
                                    supernodes: 0,
                                };
                                (BlockFactor::SparseGp(gp_factors), st)
                            })
                    }
                };

            match res {
                Ok((bf, st)) => {
                    // SAFETY: `block_id` and `task_idx` are unique per task, each task runs once.
                    unsafe {
                        *blocks_view.get_mut(block_id) = bf;
                        *stats_view.get_mut(task_idx) = st;
                    }
                }
                Err(e) => {
                    aborted.store(true, Ordering::Release);
                    let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                }
            }
        };

        dispatch_btf_tasks(
            num_tasks,
            &plan.non_singleton_weights,
            plan.total_non_singleton_work,
            pool,
            &aborted,
            |task_idx| {
                if plan.task_dense_meta[task_idx].is_some() || large_block.is_none() {
                    return false;
                }
                let est = plan.task_mf_est_flops.get(task_idx).copied().flatten();
                if !mf_can_use_workers(est) {
                    return false;
                }
                let block_id = plan.non_singleton_ids[task_idx];
                match &extracted.blocks[block_id] {
                    BtfBlock::Block { matrix, .. } => should_dispatch_multifrontal(matrix),
                    BtfBlock::Singleton { .. } => false,
                }
            },
            run_task,
        );
    }

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let mut total_flops = singleton_count as f64;
    let mut total_nnz_l = singleton_count;
    let mut total_nnz_u = singleton_count + extracted.nnz_upper;
    let mut total_tiny = singleton_tiny;
    let mut total_delayed = 0usize;
    let mut total_supernodes = 0usize;
    for st in &task_stats {
        total_flops += st.flops;
        total_nnz_l += st.nnz_l;
        total_nnz_u += st.nnz_u;
        total_tiny += st.tiny;
        total_delayed += st.delayed;
        total_supernodes += st.supernodes;
    }

    let stats = LuStats {
        n,
        nnz_a: extracted.nnz_diag_blocks + extracted.nnz_upper,
        nnz_l: total_nnz_l,
        nnz_u: total_nnz_u,
        num_btf_blocks: num_blocks,
        max_btf_block: extracted.max_block_size,
        num_singletons: extracted.num_singletons,
        num_supernodes: total_supernodes,
        delayed_pivots: total_delayed,
        tiny_pivots: total_tiny,
        flops_factor: total_flops,
        ..LuStats::default()
    };

    Ok(KluBlockFactors {
        usable: true,
        n,
        btf: Arc::clone(&plan.btf),
        extracted,
        blocks,
        dense_lu_arena,
        dense_ipiv_arena,
        dense_row_scale_arena,
        row_scale,
        col_scale,
        non_singleton_ids: plan.non_singleton_ids.clone(),
        non_singleton_weights: plan.non_singleton_weights.clone(),
        total_non_singleton_work: plan.total_non_singleton_work,
        stats,
    })
}

impl KluBlockFactors {
    pub(super) fn check_factored(&self) -> Result<(), LuError> {
        if self.usable {
            Ok(())
        } else {
            Err(LuError::NumericalBreakdown(
                "incomplete BTF update requires a successful refactor".into(),
            ))
        }
    }

    /// Borrow `(lu, ipiv)` slices for a [`DenseBlockRef`] inside the flat arena.
    #[inline]
    pub fn dense_block_slices(&self, dref: DenseBlockRef) -> (&[f64], &[u16]) {
        let lu = &self.dense_lu_arena[dref.lu_offset..dref.lu_offset + dref.dim * dref.dim];
        let ipiv = &self.dense_ipiv_arena[dref.ipiv_offset..dref.ipiv_offset + dref.dim];
        (lu, ipiv)
    }

    /// Borrow local row multipliers, including binary scaling in strict mode, for a
    /// [`DenseBlockRef`] inside `dense_row_scale_arena`.
    #[inline]
    pub fn dense_block_row_scale(&self, dref: DenseBlockRef) -> &[f64] {
        &self.dense_row_scale_arena[dref.ipiv_offset..dref.ipiv_offset + dref.dim]
    }

    /// Solve `B * x = rhs` in place for a [`DenseBlockRef`] (applying local row equilibration).
    #[inline]
    pub fn solve_dense_block_in_place(&self, dref: DenseBlockRef, x: &mut [f64]) {
        let (lu, ipiv) = self.dense_block_slices(dref);
        let rs = self.dense_block_row_scale(dref);
        for i in 0..dref.dim {
            x[i] *= rs[i];
        }
        solve_dense_col_major(lu, ipiv, dref.dim, x);
    }

    /// Solve `B^T * x = rhs` in place for a [`DenseBlockRef`] (applying local row equilibration).
    #[inline]
    pub fn solve_dense_block_transpose_in_place(&self, dref: DenseBlockRef, x: &mut [f64]) {
        let (lu, ipiv) = self.dense_block_slices(dref);
        let rs = self.dense_block_row_scale(dref);
        solve_dense_col_major_transpose(lu, ipiv, dref.dim, x);
        for i in 0..dref.dim {
            x[i] *= rs[i];
        }
    }

    /// Fast zero-allocation numerical refactorization for updated `a_values` matching the
    /// original sparsity pattern:
    /// - Refreshes all diagonal block and off-diagonal upper values in `O(nnz)`.
    /// - Re-factors singletons in one tight loop.
    /// - Re-factors dense blocks in-place in the existing flat arena.
    /// - Re-factors `SparseGp` blocks via no-DFS `refactor_same_pivots()` with automatic
    ///   fallback to full pivoting on pivot growth/breakdown.
    /// - Re-factors `Multifrontal` blocks via `LargeBlockFactor::refactor_values`.
    ///
    /// A numerical failure invalidates the block solves until a successful refactor.
    pub fn refactor_values(
        &mut self,
        a_values: &[f64],
        opts: &LuOptions,
        pool: &DagPool,
        ws: &mut KluWorkspace,
    ) -> Result<KluRefactorSummary, LuError> {
        let extracted_mut = Arc::make_mut(&mut self.extracted);
        if !self.row_scale.is_empty() && !self.col_scale.is_empty() {
            extracted_mut.refresh_values_scaled(a_values, &self.row_scale, &self.col_scale)?;
        } else {
            extracted_mut.refresh_values(a_values)?;
        }
        self.refactor_extracted(opts, pool, ws)
    }

    pub(super) fn refactor_extracted(
        &mut self,
        opts: &LuOptions,
        pool: &DagPool,
        ws: &mut KluWorkspace,
    ) -> Result<KluRefactorSummary, LuError> {
        self.usable = false;

        if self.blocks.len() != self.extracted.blocks.len()
            || self.dense_ipiv_arena.len() != self.dense_row_scale_arena.len()
        {
            return Err(invalid_tasks());
        }
        let mut layout = BlockLayout::default();
        let tiny_thresh = singleton_threshold(&self.extracted.blocks, opts)?;

        // Pass 1: Re-factor singletons inline (zero allocations).
        let mut singletons_refactored = 0usize;
        let mut singleton_tiny = 0usize;

        for (block_id, blk) in self.extracted.blocks.iter().enumerate() {
            if blk.block_id() != block_id {
                return Err(invalid_tasks());
            }
            if let BtfBlock::Block { matrix, .. } = blk {
                let dref = match &self.blocks[block_id] {
                    BlockFactor::Dense(d) => Some(*d),
                    BlockFactor::Singleton { .. } => return Err(invalid_tasks()),
                    _ => None,
                };
                layout.consume(&self.non_singleton_ids, block_id, matrix, dref)?;
            } else if let BtfBlock::Singleton { value, .. } = blk {
                self.blocks[block_id] =
                    singleton(*value, block_id, tiny_thresh, &mut singleton_tiny)?;
                singletons_refactored += 1;
            }
        }

        layout.finish(
            self.non_singleton_ids.len(),
            self.dense_lu_arena.len(),
            self.dense_ipiv_arena.len(),
        )?;

        // Pass 2: Parallel in-place refactorization of all non-singleton blocks (zero allocations).
        ws.ensure_threads(pool.num_threads());
        let num_tasks = self.non_singleton_ids.len();
        let non_singleton_ids = &self.non_singleton_ids;
        let weights = &self.non_singleton_weights;
        let mf_eligible: Vec<bool> = non_singleton_ids
            .iter()
            .map(|&id| match &self.blocks[id] {
                BlockFactor::Multifrontal(mf) => mf_can_use_workers(mf.symbolic_est_flops()),
                _ => false,
            })
            .collect();
        let block_slots = DisjointSlice::new(&mut self.blocks);
        let dense_lu_view = DisjointSlice::new(&mut self.dense_lu_arena);
        let dense_ipiv_view = DisjointSlice::new(&mut self.dense_ipiv_arena);
        let dense_rscale_view = DisjointSlice::new(&mut self.dense_row_scale_arena);

        let gp_reused = AtomicUsize::new(0);
        let gp_repivoted = AtomicUsize::new(0);
        let dense_count = AtomicUsize::new(0);
        let mf_count = AtomicUsize::new(0);
        let dense_tiny = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let first_err: Mutex<Option<LuError>> = Mutex::new(None);

        let extracted_blocks = &self.extracted.blocks;
        let run_task = |task_idx: usize| {
            if aborted.load(Ordering::Acquire) {
                return;
            }
            let block_id = non_singleton_ids[task_idx];
            let BtfBlock::Block { matrix, .. } = &extracted_blocks[block_id] else {
                unreachable!();
            };

            // SAFETY: Each task_idx maps to a unique block_id, and each DenseBlockRef maps
            // to a strictly disjoint slice of dense_lu_arena / dense_ipiv_arena.
            let bf = unsafe { block_slots.get_mut(block_id) };
            let res: Result<(), LuError> = match bf {
                BlockFactor::Singleton { .. } => unreachable!(),
                BlockFactor::Dense(dref) => {
                    let dim = dref.dim;
                    let lu_slice = unsafe { dense_lu_view.range_mut(dref.lu_offset, dim * dim) };
                    let ipiv_slice = unsafe { dense_ipiv_view.range_mut(dref.ipiv_offset, dim) };
                    let rscale_slice =
                        unsafe { dense_rscale_view.range_mut(dref.ipiv_offset, dim) };
                    let _ = scatter_csc_to_dense_col_major(matrix, lu_slice);
                    match equilibrate_and_factor_dense_col_major(
                        lu_slice,
                        ipiv_slice,
                        rscale_slice,
                        dim,
                        opts.small_pivot_tol,
                    ) {
                        Ok((tiny, _)) => {
                            dense_count.fetch_add(1, Ordering::Relaxed);
                            dense_tiny.fetch_add(tiny, Ordering::Relaxed);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
                BlockFactor::SparseGp(gp) => {
                    let tid = pool.current_worker_id() % ws.gp_workspaces.len();
                    let mut gp_ws = ws.gp_workspaces[tid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    match refactor_with_policy(
                        matrix,
                        gp,
                        opts,
                        default_refactor_tol(opts),
                        GpPivotPolicy::configured(opts),
                        &mut gp_ws,
                    ) {
                        Ok(RefactorOutcome::ReusedPivots) => {
                            gp_reused.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        }
                        Ok(RefactorOutcome::Repivoted) => {
                            gp_repivoted.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
                BlockFactor::Multifrontal(mf) => {
                    match mf.refactor_values(&matrix.values, opts, pool) {
                        Ok(()) => {
                            mf_count.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
            };

            if let Err(e) = res {
                aborted.store(true, Ordering::Release);
                let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if guard.is_none() {
                    *guard = Some(e);
                }
            }
        };

        dispatch_btf_tasks(
            num_tasks,
            weights,
            self.total_non_singleton_work,
            pool,
            &aborted,
            |task_idx| mf_eligible[task_idx],
            run_task,
        );

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }

        // Refresh aggregate stats (GP blocks may have changed nnz on repivot).
        let mut nnz_l = singletons_refactored;
        let mut nnz_u = singletons_refactored + self.extracted.nnz_upper;
        let mut flops = singletons_refactored as f64;
        let mut tiny = singleton_tiny + dense_tiny.load(Ordering::Relaxed);
        let mut delayed = 0usize;
        for bf in &self.blocks {
            match bf {
                BlockFactor::Singleton { .. } => {}
                BlockFactor::Dense(dref) => {
                    let d = dref.dim;
                    nnz_l += d * (d + 1) / 2;
                    nnz_u += d * (d + 1) / 2;
                    flops += (2.0 / 3.0) * (d as f64).powi(3);
                }
                BlockFactor::SparseGp(gp) => {
                    nnz_l += gp.nnz_l;
                    nnz_u += gp.nnz_u;
                    flops += gp.flops;
                    tiny += gp.tiny_pivots;
                }
                BlockFactor::Multifrontal(mf) => {
                    nnz_l += mf.nnz_l();
                    nnz_u += mf.nnz_u();
                    flops += mf.flops();
                    tiny += mf.tiny_pivots();
                    delayed += mf.delayed_pivots();
                }
            }
        }
        self.stats.nnz_l = nnz_l;
        self.stats.nnz_u = nnz_u;
        self.stats.flops_factor = flops;
        self.stats.tiny_pivots = tiny;
        self.stats.delayed_pivots = delayed;

        self.usable = true;
        Ok(KluRefactorSummary {
            gp_blocks_reused: gp_reused.load(Ordering::Relaxed),
            gp_blocks_repivoted: gp_repivoted.load(Ordering::Relaxed),
            dense_blocks_refactored: dense_count.load(Ordering::Relaxed),
            multifrontal_blocks_refactored: mf_count.load(Ordering::Relaxed),
            singletons_refactored,
        })
    }

    /// Solve `A * x = rhs` (including `D_r`, `D_c`, `perm_r`, `perm_c`, and block back-sub).
    pub fn solve_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        ws: &mut KluSolveWorkspace,
    ) -> Result<(), LuError> {
        ws.with_solve_workspace(false, |inner| {
            super::solve::solve_btf_once_ws(self, rhs, x, true, inner)
        })
    }

    /// Solve `A_btf * sol_btf = rhs_btf` in BTF-permuted coordinates (mutates `rhs_btf` in place).
    pub fn solve_btf_permuted(
        &self,
        rhs_btf: &mut [f64],
        sol_btf: &mut [f64],
        block_work: &mut [f64],
    ) -> Result<(), LuError> {
        if rhs_btf.len() < self.n || sol_btf.len() < self.n {
            return Err(LuError::DimensionMismatch("short BTF work vector".into()));
        }
        let rhs_btf = &mut rhs_btf[..self.n];
        let sol_btf = &mut sol_btf[..self.n];
        super::solve::check_rhs_finite(rhs_btf)?;
        self.check_factored()?;
        let num_blocks = self.blocks.len();
        for blk in (0..num_blocks).rev() {
            let start = self.btf.block_offsets[blk];
            let end = self.btf.block_offsets[blk + 1];
            match &self.blocks[blk] {
                BlockFactor::Singleton { inv, .. } => {
                    sol_btf[start] = rhs_btf[start] * (*inv);
                }
                BlockFactor::Dense(dref) => {
                    let x_blk = &mut sol_btf[start..end];
                    x_blk.copy_from_slice(&rhs_btf[start..end]);
                    self.solve_dense_block_in_place(*dref, x_blk);
                }
                BlockFactor::SparseGp(gp) => {
                    gp.solve_into(&rhs_btf[start..end], &mut sol_btf[start..end], block_work)
                        .map_err(|e| super::solve::block_error(e, &rhs_btf[start..end]))?;
                }
                BlockFactor::Multifrontal(mf) => {
                    mf.solve_into(&rhs_btf[start..end], &mut sol_btf[start..end], block_work)
                        .map_err(|e| super::solve::block_error(e, &rhs_btf[start..end]))?;
                }
            }
            if start > 0 {
                self.extracted
                    .back_sub_upper(blk, &sol_btf[start..end], rhs_btf);
            }
        }
        Ok(())
    }

    /// Solve `A^T * x = rhs` (including `D_c`, `D_r`, `perm_c`, `perm_r`, and block forward-sub).
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        ws: &mut KluSolveWorkspace,
    ) -> Result<(), LuError> {
        ws.with_solve_workspace(false, |inner| {
            super::solve::solve_btf_transpose_ws(self, rhs, x, true, inner)
        })
    }

    /// Solve `A_btf^T * sol_btf = rhs_btf` in BTF-permuted coordinates.
    pub fn solve_btf_transpose_permuted(
        &self,
        rhs_btf: &mut [f64],
        sol_btf: &mut [f64],
        block_work: &mut [f64],
    ) -> Result<(), LuError> {
        if rhs_btf.len() < self.n || sol_btf.len() < self.n {
            return Err(LuError::DimensionMismatch("short BTF work vector".into()));
        }
        let rhs_btf = &mut rhs_btf[..self.n];
        let sol_btf = &mut sol_btf[..self.n];
        super::solve::check_rhs_finite(rhs_btf)?;
        self.check_factored()?;
        let num_blocks = self.blocks.len();
        for blk in 0..num_blocks {
            let start = self.btf.block_offsets[blk];
            let end = self.btf.block_offsets[blk + 1];
            if start > 0 {
                self.extracted
                    .forward_sub_upper_t(blk, sol_btf, &mut rhs_btf[start..end]);
            }
            match &self.blocks[blk] {
                BlockFactor::Singleton { inv, .. } => {
                    sol_btf[start] = rhs_btf[start] * (*inv);
                }
                BlockFactor::Dense(dref) => {
                    let x_blk = &mut sol_btf[start..end];
                    x_blk.copy_from_slice(&rhs_btf[start..end]);
                    self.solve_dense_block_transpose_in_place(*dref, x_blk);
                }
                BlockFactor::SparseGp(gp) => {
                    gp.solve_transpose_into(
                        &rhs_btf[start..end],
                        &mut sol_btf[start..end],
                        block_work,
                    )
                    .map_err(|e| super::solve::block_error(e, &rhs_btf[start..end]))?;
                }
                BlockFactor::Multifrontal(mf) => {
                    mf.solve_transpose_into(
                        &rhs_btf[start..end],
                        &mut sol_btf[start..end],
                        block_work,
                    )
                    .map_err(|e| super::solve::block_error(e, &rhs_btf[start..end]))?;
                }
            }
        }
        Ok(())
    }

    /// Solve `A * X = B` for `nrhs` column-major right-hand sides (`rhs.len() == n * nrhs`).
    pub fn solve_multi_rhs_into(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
        ws: &mut KluSolveWorkspace,
    ) -> Result<(), LuError> {
        ws.with_solve_workspace(nrhs > 1, |inner| {
            super::solve::solve_btf_multi_rhs_ws(self, rhs, sol, nrhs, inner)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;
    use crate::ordering::btf::{btf_decompose, extract_btf_blocks_scaled};

    /// Build a multi-block circuit-like BTF matrix containing:
    /// - 1x1 singletons,
    /// - 2x2, 5x5, and 16x16 dense blocks,
    /// - an 80x80 sparse irreducible GP block,
    /// - upper off-diagonal coupling between blocks,
    /// - scrambled by random row/col permutations!
    fn make_scrambled_btf_matrix() -> CscMatrix {
        let block_sizes = [1usize, 1, 2, 1, 5, 16, 1, 80, 3, 1];
        let n: usize = block_sizes.iter().sum();
        let mut tri = TripletMatrix::new(n, n);

        let mut offset = 0usize;
        let mut offsets = Vec::new();
        for &sz in &block_sizes {
            offsets.push((offset, sz));
            if sz == 1 {
                tri.push(offset, offset, 3.0 + 0.1 * (offset as f64));
            } else {
                // Strongly connected ring + unsymmetric chords
                for i in 0..sz {
                    let r = offset + i;
                    tri.push(r, r, 5.0 + 0.03 * (i as f64));
                    tri.push(r, offset + (i + 1) % sz, -1.2);
                    tri.push(r, offset + (i + sz - 1) % sz, 0.45);
                    if sz >= 5 {
                        tri.push(r, offset + (i + 3) % sz, -0.35);
                    }
                }
            }
            offset += sz;
        }

        // Add upper-block off-diagonal couplings
        for b_hi in 1..offsets.len() {
            let (c0, csz) = offsets[b_hi];
            let (r0, rsz) = offsets[b_hi - 1];
            for k in 0..csz.min(4) {
                tri.push(r0 + (k % rsz), c0 + k, 0.25 - 0.07 * (k as f64));
            }
            if b_hi >= 2 {
                let (r00, _) = offsets[0];
                tri.push(r00, c0, -0.4);
            }
        }

        let ordered = tri.to_csc().unwrap();
        // Scramble rows and columns via coprime stride bijections (n = 111, gcd(37, 111)=37 so use 17 and 29)
        let perm_r: Vec<usize> = (0..n).map(|i| (i * 17 + 5) % n).collect();
        let perm_c: Vec<usize> = (0..n).map(|i| (i * 29 + 11) % n).collect();
        ordered.permute(&perm_r, &perm_c).unwrap()
    }

    #[test]
    fn test_dense_block_lu_2x2_through_32x32() {
        let opts = LuOptions::default();
        for &dim in &[1usize, 2, 3, 7, 16, 32] {
            let mut tri = TripletMatrix::new(dim, dim);
            for j in 0..dim {
                for i in 0..dim {
                    // Unsymmetric matrix with zero diagonal at (0,0) for dim >= 2 to force pivoting
                    let v = if i == 0 && j == 0 && dim >= 2 {
                        0.0
                    } else if i == j {
                        (dim as f64) + 1.0
                    } else {
                        ((i * 7 + j * 13 + 1) as f64).sin() * 0.8
                    };
                    if v != 0.0 {
                        tri.push(i, j, v);
                    }
                }
            }
            let a = tri.to_csc().unwrap();
            let factor = DenseBlockLu::factor_csc(&a, &opts).unwrap();

            let x_true: Vec<f64> = (0..dim).map(|i| 1.0 + (0.5 * i as f64).cos()).collect();
            let mut b = vec![0.0; dim];
            a.spmv(&x_true, &mut b);
            let mut x = b.clone();
            factor.solve_in_place(&mut x);
            assert!(
                a.backward_error(&x, &b) < 1e-13,
                "dense dim={dim} forward berr={:e}",
                a.backward_error(&x, &b)
            );

            // Transpose solve
            let mut bt = vec![0.0; dim];
            a.spmv_t(&x_true, &mut bt);
            let mut xt = bt.clone();
            factor.solve_transpose_in_place(&mut xt);
            let at = a.transpose();
            assert!(
                at.backward_error(&xt, &bt) < 1e-13,
                "dense dim={dim} transpose berr={:e}",
                at.backward_error(&xt, &bt)
            );
        }
    }

    #[test]
    fn edited_block_plans_cannot_overlap_parallel_outputs() {
        let a = CscMatrix::from_triplets(
            4,
            4,
            &[0, 1, 0, 1, 2, 3, 2, 3],
            &[0, 0, 1, 1, 2, 2, 3, 3],
            &[4., 1., 1., 3., 5., 1., 2., 6.],
        )
        .unwrap();
        let opts = LuOptions {
            btf_small_block_limit: 8,
            num_threads: 2,
            ..Default::default()
        };
        let btf = btf_decompose(&a, None).unwrap();
        let pool = DagPool::new(2);
        let mut ws = KluWorkspace::with_threads(2);
        let extract = || extract_btf_blocks_scaled(&a, &btf, &[1.; 4], &[1.; 4], 8).unwrap();
        let mut plan = klu_plan_blocks(extract(), &opts, &pool, None);
        assert_eq!(plan.non_singleton_ids, [0, 1]);
        let mut run = |p: &KluBlockPlan| {
            klu_factor_with_plan(p, None, vec![], vec![], &opts, &pool, None, &mut ws)
        };
        plan.non_singleton_ids[1] = 0;
        assert!(run(&plan).is_err());
        plan.non_singleton_ids[1] = 1;
        plan.total_dense_lu -= 1;
        assert!(run(&plan).is_err());
        plan.total_dense_lu += 1;
        let mut factors = run(&plan).unwrap();
        let BlockFactor::Dense(second) = &mut factors.blocks[1] else {
            panic!()
        };
        let old = *second;
        second.ipiv_offset = 0;
        assert!(
            factors
                .refactor_values(&a.values, &opts, &pool, &mut ws)
                .is_err()
        );
        assert!(factors.check_factored().is_err());
        factors.blocks[1] = BlockFactor::Dense(old);
        factors
            .refactor_values(&a.values, &opts, &pool, &mut ws)
            .unwrap();
        assert!(factors.check_factored().is_ok());

        let mut malformed = extract();
        let BtfBlock::Block { block_id, .. } = &mut malformed.blocks[1] else {
            panic!()
        };
        *block_id = 0;
        let hooks = KluFactorHooks {
            col_order: None,
            large_block: None,
        };
        assert!(
            klu_factor_blocks(malformed, vec![], vec![], &opts, &pool, &hooks, &mut ws).is_err()
        );
    }

    #[test]
    fn perturbation_reaches_singletons_dense_and_sparse_blocks() {
        // Four independent blocks. The singleton is nonzero but tiny.
        // Each cycle I - P has exactly one null direction.
        let mut r = vec![0];
        let mut c = vec![0];
        let mut v = vec![1e-14];
        let mut off = 1;
        for size in [2, 3, 70] {
            for j in 0..size {
                r.extend([off + j, off + (j + 1) % size]);
                c.extend([off + j; 2]);
                v.extend([1., -1.]);
            }
            off += size;
        }
        let a = CscMatrix::from_triplets(off, off, &r, &c, &v).unwrap();
        let opts = LuOptions {
            small_pivot_tol: 1e-8,
            btf_small_block_limit: 8,
            num_threads: 2,
            ..Default::default()
        };
        let btf = btf_decompose(&a, None).unwrap();
        assert_eq!(btf.num_blocks, 4);
        let pool = DagPool::new(2);
        let mut ws = KluWorkspace::with_threads(2);
        let scales = vec![1.; off];
        let extract = || {
            extract_btf_blocks_scaled(&a, &btf, &scales, &scales, opts.btf_small_block_limit)
                .unwrap()
        };
        let plan = klu_plan_blocks(extract(), &opts, &pool, None);
        let hooks = KluFactorHooks {
            col_order: None,
            large_block: None,
        };
        let direct = klu_factor_blocks(
            extract(),
            scales.clone(),
            scales.clone(),
            &opts,
            &pool,
            &hooks,
            &mut ws,
        )
        .unwrap();
        let planned = klu_factor_with_plan(
            &plan,
            None,
            scales.clone(),
            scales.clone(),
            &opts,
            &pool,
            None,
            &mut ws,
        )
        .unwrap();
        for mut f in [direct, planned] {
            for step in 0..2 {
                if step != 0 {
                    f.refactor_values(&a.values, &opts, &pool, &mut ws).unwrap();
                }
                assert_eq!(f.stats.tiny_pivots, 4);
                assert!(f.blocks.iter().any(|b|matches!(b,BlockFactor::Singleton{val,..} if val.abs()==opts.small_pivot_tol)));
                assert!(
                    f.blocks
                        .iter()
                        .any(|b| matches!(b,BlockFactor::SparseGp(gp) if gp.tiny_pivots==1))
                );
                assert!(f.dense_lu_arena.iter().all(|v| v.is_finite()));
            }
            assert!(matches!(
                f.refactor_values(
                    &a.values,
                    &LuOptions {
                        small_pivot_tol: 0.,
                        ..opts.clone()
                    },
                    &pool,
                    &mut ws
                ),
                Err(LuError::Singular(_))
            ));
        }
    }

    #[test]
    fn test_klu_btf_parallel_factor_refactor_solve_and_transpose() {
        let mut a = make_scrambled_btf_matrix();
        let n = a.n_cols;
        let opts = LuOptions {
            btf_small_block_limit: 16,
            num_threads: 4,
            ..LuOptions::default()
        };

        let btf = btf_decompose(&a, None).unwrap();
        assert!(btf.num_blocks >= 8, "expected multi-block BTF, got {}", btf.num_blocks);

        // Non-trivial row & column scaling to verify D_r / D_c handling end-to-end
        let row_scale: Vec<f64> = (0..n).map(|i| 0.5 + 0.01 * (i as f64)).collect();
        let col_scale: Vec<f64> = (0..n).map(|i| 2.0 - 0.005 * (i as f64)).collect();

        let extracted = extract_btf_blocks_scaled(
            &a,
            &btf,
            &row_scale,
            &col_scale,
            opts.btf_small_block_limit,
        )
        .unwrap();

        let pool = DagPool::new(4);
        let mut klu_ws = KluWorkspace::with_threads(4);
        let hooks = KluFactorHooks {
            col_order: Some(&default_sparse_block_ordering),
            large_block: None,
        };
        let mut factors =
            klu_factor_blocks(extracted, row_scale, col_scale, &opts, &pool, &hooks, &mut klu_ws)
                .unwrap();

        assert_eq!(factors.stats.num_btf_blocks, btf.num_blocks);
        assert!(factors.stats.num_singletons >= 5);

        let x_true: Vec<f64> = (0..n)
            .map(|i| (0.7 * i as f64 + 1.0).sin() + 0.5 * (0.3 * i as f64).cos())
            .collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        let mut solve_ws = KluSolveWorkspace::new();
        let mut x = vec![0.0; n];
        factors.solve_into(&b, &mut x, &mut solve_ws).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "KLU BTF forward berr={berr:e}");

        // Transpose solve
        let mut b_t = vec![0.0; n];
        a.spmv_t(&x_true, &mut b_t);
        let mut x_t = vec![0.0; n];
        factors.solve_transpose_into(&b_t, &mut x_t, &mut solve_ws).unwrap();
        let at = a.transpose();
        let berr_t = at.backward_error(&x_t, &b_t);
        assert!(berr_t < 1e-13, "KLU BTF transpose berr={berr_t:e}");

        // Multi-RHS solve (nrhs = 4)
        let nrhs = 4usize;
        let mut x_true_multi = vec![0.0; n * nrhs];
        let mut b_multi = vec![0.0; n * nrhs];
        for c in 0..nrhs {
            for i in 0..n {
                x_true_multi[c * n + i] = ((i + 1) as f64 * (c + 1) as f64 * 0.13).sin();
            }
            a.spmv(
                &x_true_multi[c * n..(c + 1) * n],
                &mut b_multi[c * n..(c + 1) * n],
            );
        }
        let mut x_multi = vec![0.0; n * nrhs];
        factors
            .solve_multi_rhs_into(&b_multi, &mut x_multi, nrhs, &mut solve_ws)
            .unwrap();
        for c in 0..nrhs {
            let err = a.backward_error(
                &x_multi[c * n..(c + 1) * n],
                &b_multi[c * n..(c + 1) * n],
            );
            assert!(err < 1e-13, "KLU multi-RHS col {c} berr={err:e}");
        }

        // Refactor with smoothly mutated values -> GP block should reuse pivots!
        for (i, v) in a.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.04 * ((i as f64).cos());
        }
        let summary = factors
            .refactor_values(&a.values, &opts, &pool, &mut klu_ws)
            .unwrap();
        assert_eq!(summary.gp_blocks_reused, 1);
        assert_eq!(summary.gp_blocks_repivoted, 0);
        assert!(summary.dense_blocks_refactored >= 3);
        assert!(summary.singletons_refactored >= 5);

        a.spmv(&x_true, &mut b);
        factors.solve_into(&b, &mut x, &mut solve_ws).unwrap();
        let berr_ref = a.backward_error(&x, &b);
        assert!(berr_ref < 1e-13, "KLU BTF refactor berr={berr_ref:e}");
    }

    #[test]
    fn test_klu_large_block_hook_dispatch_and_fallback() {
        // Build a 300x300 banded unsymmetric irreducible block (avg_deg ~ 7 >= 6 -> triggers hook!)
        let dim = 300usize;
        let mut tri = TripletMatrix::with_capacity(dim, dim, 7 * dim);
        for i in 0..dim {
            tri.push(i, i, 12.0 + 0.01 * (i as f64));
            for &delta in &[1usize, 2, 5, 13, dim - 1, dim - 3] {
                let j = (i + delta) % dim;
                tri.push(i, j, if delta % 2 == 0 { 0.4 } else { -0.7 });
            }
        }
        let a = tri.to_csc().unwrap();
        assert!(should_dispatch_multifrontal(&a));

        let btf = btf_decompose(&a, None).unwrap();
        let opts = LuOptions::default();
        let extracted = crate::ordering::btf::extract_btf_blocks(&a, &btf).unwrap();

        let hook_called = AtomicUsize::new(0);
        let decline_hook = |_m: &CscMatrix, _o: &LuOptions, _p: &DagPool| {
            hook_called.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        };
        let hooks = KluFactorHooks {
            col_order: Some(&default_sparse_block_ordering),
            large_block: Some(&decline_hook),
        };
        let pool = DagPool::new(2);
        let mut klu_ws = KluWorkspace::with_threads(2);
        let factors =
            klu_factor_blocks(extracted, Vec::new(), Vec::new(), &opts, &pool, &hooks, &mut klu_ws)
                .unwrap();

        assert_eq!(hook_called.load(Ordering::Relaxed), 1);
        let x_true: Vec<f64> = (0..dim).map(|i| (0.11 * i as f64).sin()).collect();
        let mut b = vec![0.0; dim];
        a.spmv(&x_true, &mut b);
        let mut x = vec![0.0; dim];
        let mut solve_ws = KluSolveWorkspace::new();
        factors.solve_into(&b, &mut x, &mut solve_ws).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "large block GP fallback berr={berr:e}");
    }

    #[test]
    fn power_of_two_scaling_preserves_trace_pivots() {
        // r1 starts with exactly half of r0. Non-binary normalization
        // or a rounded reciprocal can produce a false dominant residual.
        let mut a = [
            0.9984586844315505,
            -0.49922934221577525,
            0.0,
            0.9981771932629968,
            -0.4990885966314984,
            2e-17,
            0.0,
            -0.9988913284268107,
            1.0,
        ];
        let mut piv = [0; 3];
        let mut scale = [0.0; 3];
        equilibrate_and_factor_dense_col_major(&mut a, &mut piv, &mut scale, 3, 0.0).unwrap();
        assert_eq!(piv[1], 2);
        assert_eq!(a[4], 2e-17 * scale[2]);
        assert_eq!(a[5], 0.);
    }

    #[test]
    fn cancellation_scales_follow_both_factors_and_a_partially_cancelled_pivot() {
        // r1 = r0 / 49 + r2. The residual from the first elimination
        // survives in U and feeds the last diagonal.
        let mut a = [49., 1., 0., 0., 1., 1., 49., 1., 0.];
        assert!(matches!(
            factor_dense_col_major(&mut a, &mut [0; 3], 3, 0.0, 49.0),
            Err(LuError::Singular(_))
        ));
        // e is dyadic so r1 = r0 / 49 + r2 + r3 holds exactly in the
        // supplied data. Partial cancellation at the second pivot can
        // hide rank loss two steps later.
        for exponent in [8, 16, 24, 27, 38, 48, 52] {
            let e = 2.0_f64.powi(-exponent);
            let mut a = [
                49.,
                1.,
                0.,
                0.,
                49.,
                1. + e,
                e,
                0.,
                0.,
                1.,
                0.,
                1.,
                0.,
                0.,
                1.,
                -1.,
            ];
            assert!(
                matches!(
                    factor_dense_col_major(&mut a, &mut [0; 4], 4, 0.0, 49.0),
                    Err(LuError::Singular(_))
                ),
                "e={e:e}"
            );
        }
    }

    #[test]
    fn trace_cannot_turn_cancellation_into_a_rank_pivot() {
        // Column-major. The second row is the first divided by 49,
        // plus the last row. A rounded 1/49 * 49 leaves a residual.
        let mut piv = [0; 4];
        // Exercise both orders of the trace entry and the residual.
        for trace in [5e-17, 2e-16, 1e-14, 1e-9, 1.0] {
            let mut a = [
                49., 1., 0., 0., 49., 1., trace, 0., 0., 1., 0., 1., 0., 0., 1., 0.,
            ];
            assert!(
                matches!(
                    factor_dense_col_major(&mut a, &mut piv, 4, 0.0, 49.0),
                    Err(LuError::Singular(_))
                ),
                "trace={trace:e}"
            );
        }
        // The same issue can arise *during* row equilibration. These
        // integer rows satisfy r1 = r0 + r3 before any scaling.
        let mut a = [
            7., 7., 0., 0., 49., 49., 5e-17, 0., 0., 64., 0., 64., 0., 0., 1., 0.,
        ];
        assert!(matches!(
            equilibrate_and_factor_dense_col_major(&mut a, &mut piv, &mut [0.; 4], 4, 0.0),
            Err(LuError::Singular(_))
        ));
    }

    #[test]
    fn test_dense_block_strict_singular_rounding_noise() {
        let strict_opts = LuOptions {
            small_pivot_tol: 0.0,
            ..LuOptions::default()
        };
        // 2x2 and 8x8 blocks where row 1 = 2.5 * row 0 with non-dyadic values (~1e-16 noise).
        for &dim in &[2usize, 8, 32] {
            let mut tri = TripletMatrix::new(dim, dim);
            for j in 0..dim {
                let v0 = ((j as f64) * 1.37 + 0.71).sin() + 2.3;
                tri.push(0, j, v0);
                tri.push(1, j, 2.5 * v0);
            }
            for i in 2..dim {
                for j in 0..dim {
                    let v = if i == j {
                        6.0 + 0.07 * (i as f64)
                    } else {
                        ((i * 11 + j * 17) as f64).sin() * 0.25
                    };
                    tri.push(i, j, v);
                }
            }
            let a = tri.to_csc().unwrap();
            assert!(
                matches!(DenseBlockLu::factor_csc(&a, &strict_opts), Err(LuError::Singular(_))),
                "dim={dim} duplicate-row dense block must be rejected under small_pivot_tol=0.0"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_smoke_circuits_real_matrices() {
        use std::path::Path;
        use std::time::Instant;
        use crate::ordering::btf::extract_btf_blocks_scaled;
        use crate::preproc::preprocess_matrix;
        use crate::types::ScalingMode;

        let names = [
            "fpga_dcop_01",
            "west2021",
            "lhr10",
            "circuit_3",
            "TSOPF_RS_b39_c7",
            "memplus",
            "bayer04",
            "circuit_4",
        ];
        let pool = DagPool::new(0);
        let opts = LuOptions::default();
        let mut klu_ws = KluWorkspace::with_threads(pool.num_threads());
        let mut solve_ws = KluSolveWorkspace::new();

        for name in names {
            let path = format!("benches/matrices/{name}.mtx");
            if !Path::new(&path).exists() {
                continue;
            }
            let a = CscMatrix::from_mtx_file(&path).unwrap();
            let n = a.n_cols;

            let t0 = Instant::now();
            let m = preprocess_matrix(&a, ScalingMode::Mc64).unwrap();
            let btf = btf_decompose(&a, Some(&m)).unwrap();
            let extracted = extract_btf_blocks_scaled(
                &a,
                &btf,
                &m.row_scale,
                &m.col_scale,
                opts.btf_small_block_limit,
            )
            .unwrap();
            let mut plan = klu_plan_blocks(
                extracted,
                &opts,
                &pool,
                Some(&default_sparse_block_ordering),
            );
            plan.bind_source_values(&a.values);
            klu_ws.preallocate_for_plan(&plan, pool.num_threads());
            let analyze_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let mut factors = klu_factor_with_plan(
                &plan,
                Some(&a.values),
                m.row_scale,
                m.col_scale,
                &opts,
                &pool,
                None,
                &mut klu_ws,
            )
            .unwrap();
            let factor_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            let ref_sum = factors
                .refactor_values(&a.values, &opts, &pool, &mut klu_ws)
                .unwrap();
            let refactor_ms = t2.elapsed().as_secs_f64() * 1000.0;

            let x_true: Vec<f64> = (0..n)
                .map(|i| (0.7 * i as f64 + 1.0).sin() + 0.5 * (0.3 * i as f64).cos())
                .collect();
            let mut b = vec![0.0; n];
            a.spmv(&x_true, &mut b);
            let mut x = vec![0.0; n];
            let t3 = Instant::now();
            factors.solve_into(&b, &mut x, &mut solve_ws).unwrap();
            let solve_ms = t3.elapsed().as_secs_f64() * 1000.0;
            let berr = a.backward_error(&x, &b);

            eprintln!(
                "{name:16} n={n:6} blks={:5} sing={:5} maxb={:5} | an={analyze_ms:6.2}ms fac={factor_ms:6.2}ms ref={refactor_ms:6.2}ms ({:.1}x) slv={solve_ms:5.2}ms | nnzL+U={} berr={berr:.2e} reused={}/repiv={}",
                btf.num_blocks,
                btf.singletons,
                btf.max_block_size,
                factor_ms / refactor_ms.max(1e-6),
                factors.stats.nnz_l + factors.stats.nnz_u,
                ref_sum.gp_blocks_reused,
                ref_sum.gp_blocks_repivoted,
            );
            assert!(berr < 1e-10, "{name} berr too large: {berr:e}");
        }
    }

    #[test]
    fn btf_depth0_dispatch_partition_and_worker_participation() {
        use std::collections::HashSet;

        let pool = DagPool::new(4);
        let aborted = AtomicBool::new(false);

        // 1. Dominant MF + dense/GP blocks: dominant MF runs on caller at depth 0 and engages workers.
        let weights = [100_000.0, 1_000.0, 2_000.0, 1_500.0];
        let total: f64 = weights.iter().sum();
        let caller_tid = std::thread::current().id();
        let dom_on_caller = AtomicBool::new(false);
        let worker_count = AtomicUsize::new(0);
        let executed = [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ];
        dispatch_btf_tasks(
            weights.len(),
            &weights,
            total,
            &pool,
            &aborted,
            |idx| idx == 0,
            |idx| {
                executed[idx].fetch_add(1, Ordering::Relaxed);
                if idx == 0 {
                    dom_on_caller.store(
                        std::thread::current().id() == caller_tid,
                        Ordering::Relaxed,
                    );
                    let seen: Mutex<HashSet<std::thread::ThreadId>> = Mutex::new(HashSet::new());
                    pool.parallel_for(16, |_| {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        seen.lock().unwrap().insert(std::thread::current().id());
                    });
                    worker_count.store(seen.lock().unwrap().len(), Ordering::Relaxed);
                }
            },
        );
        assert!(dom_on_caller.load(Ordering::Relaxed));
        assert!(
            worker_count.load(Ordering::Relaxed) >= 2,
            "depth-0 dominant MF block must engage multiple pool workers, saw {}",
            worker_count.load(Ordering::Relaxed)
        );
        for (i, c) in executed.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "task {i} must run once");
        }

        // 2. Two dominant MF + 1 remainder (runs largest first on caller, single remainder inline).
        let weights2 = [40_000.0, 60_000.0, 5_000.0];
        let total2: f64 = weights2.iter().sum();
        let order: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        dispatch_btf_tasks(
            weights2.len(),
            &weights2,
            total2,
            &pool,
            &aborted,
            |idx| idx == 0 || idx == 1,
            |idx| {
                order.lock().unwrap().push(idx);
            },
        );
        assert_eq!(*order.lock().unwrap(), vec![1, 0, 2]);

        // 3. Balanced MF blocks (8 equal blocks on 4 threads: each weight * 4 < total -> all remainder).
        let weights3 = [10_000.0; 8];
        let total3: f64 = weights3.iter().sum();
        let count3 = AtomicUsize::new(0);
        dispatch_btf_tasks(
            weights3.len(),
            &weights3,
            total3,
            &pool,
            &aborted,
            |_| true,
            |_| {
                count3.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(count3.load(Ordering::Relaxed), 8);

        // 4. GP-only (is_mf = false for all tasks): runs via parallel remainder.
        let count4 = AtomicUsize::new(0);
        dispatch_btf_tasks(
            weights.len(),
            &weights,
            total,
            &pool,
            &aborted,
            |_| false,
            |_| {
                count4.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(count4.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn btf_depth0_exact_residual_parity_factor_refactor_transpose_multi_rhs() {
        use crate::matrix::TripletMatrix;
        use crate::numeric::multifrontal::{hybrid_analyze, hybrid_factor, hybrid_refactor_values};
        use crate::types::BtfMode;

        // Build a block-upper-triangular matrix with 1 large dense-ish MF block (n=600, band=8)
        // plus 12 small dense/GP blocks (sizes 8..40) and upper-triangular coupling.
        let block_sizes: Vec<usize> = std::iter::once(600)
            .chain((0..12).map(|k| 12 + (k % 5) * 6))
            .collect();
        let mut offsets = Vec::with_capacity(block_sizes.len() + 1);
        offsets.push(0usize);
        for &sz in &block_sizes {
            offsets.push(*offsets.last().unwrap() + sz);
        }
        let n = *offsets.last().unwrap();
        let mut t = TripletMatrix::new(n, n);
        for (bi, &sz) in block_sizes.iter().enumerate() {
            let off = offsets[bi];
            let band = if bi == 0 { 8usize } else { 3usize };
            for j in 0..sz {
                t.push(off + j, off + j, 25.0 + (j % 7) as f64);
                for d in 1..=band {
                    if j + d < sz {
                        t.push(off + j + d, off + j, -0.4 / d as f64);
                        t.push(off + j, off + j + d, 0.3 / d as f64);
                    }
                }
            }
            // Upper-triangular coupling to next block (strictly block-upper-triangular).
            if bi + 1 < block_sizes.len() {
                let next_off = offsets[bi + 1];
                let next_sz = block_sizes[bi + 1];
                for c in 0..next_sz.min(8) {
                    t.push(off + (c * 3) % sz, next_off + c, 0.15);
                }
            }
        }
        let mat = t.to_csc().unwrap();
        let opts = LuOptions {
            btf: BtfMode::Force,
            ..LuOptions::default()
        };

        let pool_seq = DagPool::new(1);
        let pool_par = DagPool::new(4);

        let an_seq = hybrid_analyze(&mat, &opts, &pool_seq).unwrap();
        let an_par = hybrid_analyze(&mat, &opts, &pool_par).unwrap();
        let mut fac_seq = hybrid_factor(&mat, &an_seq, &opts, &pool_seq).unwrap();
        let mut fac_par = hybrid_factor(&mat, &an_par, &opts, &pool_par).unwrap();

        let rhs: Vec<f64> = (0..n).map(|i| ((i * 13 + 5) % 23) as f64 - 11.0).collect();
        let mut x_seq = vec![0.0_f64; n];
        let mut x_par = vec![0.0_f64; n];
        fac_seq.solve_once_into(&rhs, &mut x_seq).unwrap();
        fac_par.solve_once_into(&rhs, &mut x_par).unwrap();
        assert!(mat.backward_error(&x_par, &rhs) < 1e-12);
        let diff_fwd = x_seq
            .iter()
            .zip(&x_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_fwd < 1e-11, "forward parity diff {diff_fwd:e}");

        // Transpose solve parity.
        let mut xt_seq = vec![0.0_f64; n];
        let mut xt_par = vec![0.0_f64; n];
        fac_seq.solve_transpose_once_into(&rhs, &mut xt_seq).unwrap();
        fac_par.solve_transpose_once_into(&rhs, &mut xt_par).unwrap();
        let diff_tr = xt_seq
            .iter()
            .zip(&xt_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_tr < 1e-11, "transpose parity diff {diff_tr:e}");

        // Multi-RHS parity (nrhs = 3).
        let nrhs = 3usize;
        let mut b_multi = vec![0.0_f64; n * nrhs];
        for c in 0..nrhs {
            for i in 0..n {
                b_multi[c * n + i] = rhs[i] * (1.0 + 0.3 * c as f64) + (c as f64);
            }
        }
        let mut xm_seq = vec![0.0_f64; n * nrhs];
        let mut xm_par = vec![0.0_f64; n * nrhs];
        fac_seq
            .solve_multi_rhs_once_into(&b_multi, &mut xm_seq, nrhs)
            .unwrap();
        fac_par
            .solve_multi_rhs_once_into(&b_multi, &mut xm_par, nrhs)
            .unwrap();
        let diff_multi = xm_seq
            .iter()
            .zip(&xm_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_multi < 1e-11, "multi-RHS parity diff {diff_multi:e}");

        // Refactor parity.
        let vals2: Vec<f64> = mat
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| v * (1.0 + 0.05 * ((k % 5) as f64)))
            .collect();
        hybrid_refactor_values(&vals2, &an_seq, &mut fac_seq, &opts, &pool_seq).unwrap();
        hybrid_refactor_values(&vals2, &an_par, &mut fac_par, &opts, &pool_par).unwrap();
        let mut mat2 = mat.clone();
        mat2.values = vals2;
        let mut xr_seq = vec![0.0_f64; n];
        let mut xr_par = vec![0.0_f64; n];
        fac_seq.solve_once_into(&rhs, &mut xr_seq).unwrap();
        fac_par.solve_once_into(&rhs, &mut xr_par).unwrap();
        assert!(mat2.backward_error(&xr_par, &rhs) < 1e-12);
        let diff_ref = xr_seq
            .iter()
            .zip(&xr_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_ref < 1e-11, "refactor parity diff {diff_ref:e}");
    }

    #[test]
    fn btf_unknown_estimate() {
        let thresh = crate::numeric::multifrontal::SMALL_MATRIX_1T_FLOP_THRESHOLD;
        assert!(!mf_can_use_workers(None));
        assert!(!mf_can_use_workers(Some(f64::NAN)));
        assert!(!mf_can_use_workers(Some(f64::INFINITY)));
        assert!(!mf_can_use_workers(Some(f64::NEG_INFINITY)));
        assert!(!mf_can_use_workers(Some(-1.0)));
        assert!(!mf_can_use_workers(Some(0.0)));
        assert!(!mf_can_use_workers(Some(thresh * 0.999)));
        assert!(mf_can_use_workers(Some(thresh)));
        assert!(mf_can_use_workers(Some(thresh * 10.0)));
    }

    #[test]
    fn btf_equal_share() {
        // 4 equal blocks on 4 threads must all remain in the parallel remainder.
        let w4 = [25_000.0; 4];
        let tot4: f64 = w4.iter().sum();
        let (dom4, rem4) = partition_btf_tasks(w4.len(), &w4, tot4, 4, |_| true);
        assert!(dom4.is_empty(), "4 equal blocks on 4T must not be promoted: {dom4:?}");
        assert_eq!(rem4, vec![0, 1, 2, 3]);

        // 8 equal blocks on 8 threads must all remain in the parallel remainder.
        let w8 = [25_000.0; 8];
        let tot8: f64 = w8.iter().sum();
        let (dom8, rem8) = partition_btf_tasks(w8.len(), &w8, tot8, 8, |_| true);
        assert!(dom8.is_empty(), "8 equal blocks on 8T must not be promoted: {dom8:?}");
        assert_eq!(rem8, (0..8).collect::<Vec<_>>());

        // Nonintegral equal weights near floating-point rounding boundaries (3 equal on 3T).
        let w3 = [100_000.0 / 3.0; 3];
        let tot3: f64 = w3.iter().sum();
        let (dom3, rem3) = partition_btf_tasks(w3.len(), &w3, tot3, 3, |_| true);
        assert!(dom3.is_empty(), "3 equal nonintegral blocks on 3T must not be promoted: {dom3:?}");
        assert_eq!(rem3, vec![0, 1, 2]);

        // Verify actual parallel dispatch executes all 4 equal tasks on 4 threads.
        let pool = DagPool::new(4);
        let aborted = AtomicBool::new(false);
        let count = AtomicUsize::new(0);
        dispatch_btf_tasks(w4.len(), &w4, tot4, &pool, &aborted, |_| true, |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn btf_dominant_preserved() {
        use std::collections::HashSet;

        let pool = DagPool::new(4);

        // Dominant MF block (> 1/4 share) promoted largest-first and engages pool workers.
        let weights = [50_000.0, 90_000.0, 10_000.0, 10_000.0];
        let total: f64 = weights.iter().sum();
        let (dom, rem) = partition_btf_tasks(weights.len(), &weights, total, 4, |i| i < 2);
        assert_eq!(dom, vec![1, 0]);
        assert_eq!(rem, vec![2, 3]);

        let aborted = AtomicBool::new(false);
        let order: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let worker_count = AtomicUsize::new(0);
        dispatch_btf_tasks(
            weights.len(),
            &weights,
            total,
            &pool,
            &aborted,
            |i| i < 2,
            |idx| {
                order.lock().unwrap().push(idx);
                if idx == 1 {
                    let seen: Mutex<HashSet<std::thread::ThreadId>> = Mutex::new(HashSet::new());
                    pool.parallel_for(16, |_| {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        seen.lock().unwrap().insert(std::thread::current().id());
                    });
                    worker_count.store(seen.lock().unwrap().len(), Ordering::Relaxed);
                }
            },
        );
        let ran = order.lock().unwrap();
        assert_eq!(&ran[..2], &[1, 0], "dominant blocks must run largest-first");
        assert_eq!(ran.len(), 4);
        assert!(worker_count.load(Ordering::Relaxed) >= 2);

        // Abort during first dominant block skips remaining dominant and remainder tasks.
        let aborted2 = AtomicBool::new(false);
        let ran2 = AtomicUsize::new(0);
        dispatch_btf_tasks(
            weights.len(),
            &weights,
            total,
            &pool,
            &aborted2,
            |i| i < 2,
            |idx| {
                ran2.fetch_add(1, Ordering::Relaxed);
                if idx == 1 {
                    aborted2.store(true, Ordering::Release);
                }
            },
        );
        assert_eq!(ran2.load(Ordering::Relaxed), 1);
    }
}
