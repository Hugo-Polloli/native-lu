//! Parallel bottom-up unsymmetric multifrontal `PAQ = LU` engine with delayed pivots,
//! 64-byte aligned AVX-512 frontal matrices, single-child `DirectDense` zero-pack handoff,
//! zero-allocation `refactor_values()`, and hybrid MC64 + BTF + KLU + Multifrontal + GP dispatcher.

use std::any::Any;
use std::cell::RefCell;
use std::mem::size_of;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::kernel::dense_lu::{
    dgemv_n_sub, dgemv_t_sub, dtrsm_left_lower_unit, dtrsm_left_upper, dtrsv_lower_unit,
    dtrsv_lower_unit_t, dtrsv_upper, dtrsv_upper_t, factor_front_panel_threshold_par_with,
};
use crate::kernel::gemm_avx512::dgemm_sub;
use crate::kernel::{SimdLevel, active_simd_level};
use crate::matrix::{CscMatrix, TripletMatrix};
use crate::numeric::assembly;
use crate::numeric::gp_lu::{
    GpFactors, GpPivotPolicy, GpWorkspace, default_refactor_tol, gp_factor_into,
    refactor_with_policy,
};
use crate::numeric::klu_block::{
    KluBlockFactors, KluBlockPlan, KluSolveWorkspace, KluWorkspace, LargeBlockFactor,
    default_sparse_block_ordering, klu_factor_with_plan, klu_plan_blocks,
    should_dispatch_multifrontal,
};
use crate::numeric::workspace::{
    AbortGuard, AlignedFrontBuffer, CALLER_ROOT_RETAIN_MAX_BYTES, CbBufferPool, ChildHandoff,
    ContributionData, DisjointVec, FactorWorkspace, FrontWorkspace, LargeFrontPool,
    LocalFrontStats, SyncConstPtr, SyncMutPtr, TLS_FRONT_WS, UnsymPermMap,
};
use crate::ordering::btf::{BtfBlock, extract_btf_blocks_with_limit, matched_split};
use crate::ordering::compute_ordering_for_analysis;
#[cfg(test)]
use crate::ordering::compute_ordering_with_matching;
use crate::parallel::DagPool;
use crate::preproc::equilibrate::{
    diagonal_probe, finish_auto, preprocess_matrix_with_workspace_and_pool,
};
use crate::preproc::{Mc64Workspace, apply_scaling_in_place, apply_scaling_values};
use crate::symbolic::etree::NO_PARENT;
use crate::symbolic::{SymbolicLu, analyze_symbolic};
use crate::types::{
    BtfDecomposition, BtfMode, LuError, LuOptions, LuStats, MatchingResult, OrderingStrategy,
    ScalingMode,
};

// ============================================================================
// Tuning Constants & Thresholds
// ============================================================================

/// Small-matrix 1T gate: below 2.0e6 symbolic FLOPs, run postorder inline sequentially
/// with zero thread-pool wake/join latency.
pub const SMALL_MATRIX_1T_FLOP_THRESHOLD: f64 = 2.0e6;

/// Minimum root front dimension to defer to the caller thread for full top-level parallelism.
pub const INTRA_FRONT_PAR_THRESHOLD: usize = 128;

/// Minimum non-root front dimension to engage idle-aware nested intra-front parallelism.
pub const NONROOT_NESTED_PAR_THRESHOLD: usize = 256;

/// Minimum front dimension `n_f` to parallelize rectangular front zeroing.
const PAR_ZERO_THRESHOLD: usize = 192;

/// Minimum contribution-block dimension `n_cb` to parallelize `extend_add` and `pack_cb`.
const PAR_CB_THRESHOLD: usize = 128;

/// Minimum contiguous run length in `rel_map` to dispatch contiguous AVX-512/AVX2 `vaddpd`.
const CONTIG_RUN_MIN: usize = 8;

/// Adaptive L3-residency byte threshold (80 MiB) on Zen 5 (96 MiB 3D V-Cache L3):
/// - `<= 80 MiB`: temporal AVX-512 stores (`vmovupd`) keep front warm in L3.
/// - `> 80 MiB`: streaming non-temporal AVX-512 stores (`vmovntpd`) avoid DRAM RFO traffic.
const DEFAULT_NT_THRESHOLD_BYTES: usize = 80 * 1024 * 1024;

/// Below this dimension retaining an entire slab costs more than packing.
const DIRECT_REUSE_THRESHOLD: usize = 160;

/// Minimum `nnz` to parallelize fused scaling + permuted scatter.
const PAR_SCATTER_NNZ_THRESHOLD: usize = 48_000;

/// Cached `NATIVE_LU_PROFILE` environment flag.
static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var_os("NATIVE_LU_PROFILE").is_some())
}

/// 64-byte (8 `f64`) aligned leading dimension for AVX-512 column-major fronts.
#[inline(always)]
fn aligned_ld(m: usize) -> usize {
    if m < 8 {
        return m;
    }
    let aligned = (m + 7) & !7;
    // Keep successive panel columns from hitting the same L1 cache set.
    if aligned % 512 == 0 {
        aligned + 8
    } else {
        aligned
    }
}

// ============================================================================
// Public Multifrontal Factor Data Structures
// ============================================================================

/// Stored numeric LU factor data for a single supernode front `s`.
///
/// Layout (column-major BLAS/LAPACK convention):
/// - `lu_panel` (`m_f x k_elim`, stride `m_f`):
///   - Top `k_elim x k_elim`: LAPACK GETRF packed `L11` (unit lower triangular, implicit 1s on diag)
///     and `U11` (upper triangular, explicit diagonal).
///   - Bottom `(m_f - k_elim) x k_elim`: `L21 = F21 * U11^{-1}`.
/// - `u12` (`k_elim x (n_f - k_elim)`, stride `k_elim`): `U12 = L11^{-1} * F12`.
/// - `front_rows[0..k_elim]`: eliminated global postorder row indices.
/// - `front_rows[k_elim..m_f]`: delayed + update global postorder row indices.
/// - `front_cols[0..k_elim]`: eliminated global postorder col indices.
/// - `front_cols[k_elim..n_f]`: delayed + update global postorder col indices.
#[derive(Clone, Debug, Default)]
pub struct FrontLuData {
    pub front_rows: Vec<usize>,
    pub front_cols: Vec<usize>,
    pub k_elim: usize,
    pub m_f: usize,
    pub n_f: usize,
    pub lu_panel: Vec<f64>,
    pub u12: Vec<f64>,
}

impl FrontLuData {
    #[inline]
    pub fn empty() -> Self {
        Self::default()
    }
}

/// Precomputed two-level parallel solve schedule for `LuFactors`:
/// - `leaf_ranges`: independent contiguous postorder supernode ranges `[lo..hi)` whose eliminated
///   rows and columns are strictly disjoint across all ranges (executed in parallel).
/// - `top_nodes`: upper-closed ancestor supernodes in ascending postorder (executed bottom-up in
///   forward solve and top-down in backward solve with intra-front parallel GEMV/TRSV).
/// - `p_row_id[r]` / `p_orig_row`: compact mapping `0..p_orig_row.len()` for rows eliminated in
///   `top_nodes` (`u32::MAX` for rows owned exclusively by one leaf range).
/// - `p_col_id[c]` / `p_orig_col`: exact dual for transpose `U^T` forward solve.
#[derive(Clone, Debug)]
pub struct SolveSchedule {
    pub leaf_ranges: Vec<(usize, usize)>,
    pub leaf_weights: Vec<f64>,
    pub top_nodes: Vec<usize>,
    /// `top_nodes` grouped by tree depth (`0` = roots, `1` = children of roots, ...).
    /// All nodes within `top_levels[d]` belong to strictly disjoint subtrees.
    pub top_levels: Vec<Vec<usize>>,
    /// Per-level node NNZ weights aligned with `top_levels`.
    pub top_level_weights: Vec<Vec<f64>>,
    /// Number of `p_orig_row` entries strictly shallower than depth `d` (`p_row_prefix[0] == 0`).
    pub p_row_prefix: Vec<usize>,
    pub p_row_id: Vec<u32>,
    pub p_orig_row: Vec<usize>,
    pub p_col_id: Vec<u32>,
    pub p_orig_col: Vec<usize>,
}

/// Front dimension and index metadata shared by FP64 (`FrontLuData`) and FP32 (`FrontLuDataF32`)
/// for constructing two-level parallel [`SolveSchedule`]s.
pub(crate) trait FrontMeta {
    fn k_elim(&self) -> usize;
    fn m_f(&self) -> usize;
    fn n_f(&self) -> usize;
    fn front_rows(&self) -> &[usize];
    fn front_cols(&self) -> &[usize];
}

impl FrontMeta for FrontLuData {
    #[inline]
    fn k_elim(&self) -> usize {
        self.k_elim
    }
    #[inline]
    fn m_f(&self) -> usize {
        self.m_f
    }
    #[inline]
    fn n_f(&self) -> usize {
        self.n_f
    }
    #[inline]
    fn front_rows(&self) -> &[usize] {
        &self.front_rows
    }
    #[inline]
    fn front_cols(&self) -> &[usize] {
        &self.front_cols
    }
}

/// Build a two-level parallel solve schedule from postordered `fronts` and `snode_parent`.
/// Returns `None` for small factorizations (`nnz_lu < 300_000`) so tiny solves stay inline.
pub(crate) fn build_solve_schedule<F: FrontMeta>(
    n: usize,
    fronts: &[F],
    snode_parent: &[usize],
) -> Option<Arc<SolveSchedule>> {
    let num_sn = fronts.len();
    if n == 0 || num_sn == 0 || snode_parent.len() != num_sn {
        return None;
    }

    let mut node_nnz = vec![0.0f64; num_sn];
    let mut sub_nnz = vec![0.0f64; num_sn];
    let mut sub_start: Vec<usize> = (0..num_sn).collect();
    let mut sub_size = vec![1usize; num_sn];
    let mut has_child = vec![false; num_sn];
    let mut total_nnz = 0.0f64;

    for s in 0..num_sn {
        let f = &fronts[s];
        let k = f.k_elim();
        let nnz = (f.m_f() * k + k * f.n_f().saturating_sub(k)) as f64;
        node_nnz[s] = nnz;
        sub_nnz[s] += nnz;
        total_nnz += nnz;
        let p = snode_parent[s];
        if p != NO_PARENT {
            if p <= s || p >= num_sn {
                return None;
            }
            has_child[p] = true;
            sub_nnz[p] += sub_nnz[s];
            sub_size[p] += sub_size[s];
            if sub_start[s] < sub_start[p] {
                sub_start[p] = sub_start[s];
            }
        }
    }

    if total_nnz < 300_000.0 {
        return None;
    }

    // Verify postorder subtree contiguity invariant (`[sub_start[s]..=s]` has exact length `sub_size[s]`).
    for s in 0..num_sn {
        if s + 1 - sub_start[s] != sub_size[s] {
            return None;
        }
    }

    // Select an upper-closed top tree `in_top` so leaf subtrees below `in_top` are ~16..64 balanced
    // independent chunks while only giant fronts (>= 1M nnz = 8 MiB) or tree ancestors above the
    // leaf budget stay in `top_nodes` for level-parallel / intra-front parallel GEMV/TRSV.
    let target_leaf_nnz = (total_nnz / 32.0).max(128_000.0);
    let mut in_top = vec![false; num_sn];
    for s in 0..num_sn {
        if (has_child[s] && sub_nnz[s] > target_leaf_nnz) || node_nnz[s] >= 1_048_576.0 {
            in_top[s] = true;
        }
    }
    for s in 0..num_sn {
        if in_top[s] {
            let p = snode_parent[s];
            if p != NO_PARENT {
                in_top[p] = true;
            }
        }
    }

    let mut top_nodes = Vec::new();
    let mut leaf_ranges: Vec<(usize, usize)> = Vec::new();
    let mut leaf_weights: Vec<f64> = Vec::new();

    for s in 0..num_sn {
        if in_top[s] {
            top_nodes.push(s);
        } else {
            let p = snode_parent[s];
            if p == NO_PARENT || in_top[p] {
                let lo = sub_start[s];
                let hi = s + 1;
                let w = sub_nnz[s];
                if let (Some(last_r), Some(last_w)) =
                    (leaf_ranges.last_mut(), leaf_weights.last_mut())
                    && last_r.1 == lo
                    && (*last_w + w) <= target_leaf_nnz
                {
                    last_r.1 = hi;
                    *last_w += w;
                } else {
                    leaf_ranges.push((lo, hi));
                    leaf_weights.push(w);
                }
            }
        }
    }

    // Group `top_nodes` by tree depth (0 = roots) so sibling top separators run in parallel waves.
    let mut depth = vec![0usize; num_sn];
    let mut max_depth = 0usize;
    for &s in top_nodes.iter().rev() {
        let p = snode_parent[s];
        let d = if p == NO_PARENT { 0 } else { depth[p] + 1 };
        depth[s] = d;
        if d > max_depth {
            max_depth = d;
        }
    }
    let mut top_levels: Vec<Vec<usize>> = if top_nodes.is_empty() {
        Vec::new()
    } else {
        vec![Vec::new(); max_depth + 1]
    };
    let mut top_level_weights: Vec<Vec<f64>> = if top_nodes.is_empty() {
        Vec::new()
    } else {
        vec![Vec::new(); max_depth + 1]
    };
    for &s in &top_nodes {
        let d = depth[s];
        top_levels[d].push(s);
        top_level_weights[d].push(node_nnz[s].max(1.0));
    }

    // Order `p_orig_row` / `p_orig_col` by increasing depth so all update rows of `top_levels[d]`
    // strictly satisfy `p_row_id[r] < p_row_prefix[d]`, bounding per-level reduction work!
    let mut p_orig_row = Vec::new();
    let mut p_orig_col = Vec::new();
    let mut p_row_prefix = Vec::with_capacity(top_levels.len());
    for level in &top_levels {
        p_row_prefix.push(p_orig_row.len());
        for &s in level {
            let f = &fronts[s];
            let k = f.k_elim();
            p_orig_row.extend_from_slice(&f.front_rows()[..k]);
            p_orig_col.extend_from_slice(&f.front_cols()[..k]);
        }
    }

    // Cap thread-private top-row accumulator size (~1 MiB per thread = 131,072 f64s) so
    // pathological deep chains never blow L3 cache; fall back to intra-front-only top_nodes.
    if p_orig_row.len() > 131_072 {
        leaf_ranges.clear();
        leaf_weights.clear();
        top_nodes.clear();
        top_nodes.extend(0..num_sn);
        return Some(Arc::new(SolveSchedule {
            leaf_ranges,
            leaf_weights,
            top_nodes,
            top_levels: Vec::new(),
            top_level_weights: Vec::new(),
            p_row_prefix: Vec::new(),
            p_row_id: Vec::new(),
            p_orig_row: Vec::new(),
            p_col_id: Vec::new(),
            p_orig_col: Vec::new(),
        }));
    }

    let mut p_row_id = vec![u32::MAX; n];
    for (pid, &r) in p_orig_row.iter().enumerate() {
        p_row_id[r] = pid as u32;
    }
    let mut p_col_id = vec![u32::MAX; n];
    for (pid, &c) in p_orig_col.iter().enumerate() {
        p_col_id[c] = pid as u32;
    }

    // Verify strict ancestor-shallower invariant for every level before enabling parallel top waves.
    let mut levels_valid = !top_levels.is_empty();
    'verify: for (d, level) in top_levels.iter().enumerate() {
        let prefix = p_row_prefix[d];
        for &s in level {
            let f = &fronts[s];
            for &r in &f.front_rows()[f.k_elim()..f.m_f()] {
                let pid = p_row_id[r];
                if pid == u32::MAX || (pid as usize) >= prefix {
                    levels_valid = false;
                    break 'verify;
                }
            }
        }
    }
    if !levels_valid {
        top_levels.clear();
        top_level_weights.clear();
        p_row_prefix.clear();
    }

    Some(Arc::new(SolveSchedule {
        leaf_ranges,
        leaf_weights,
        top_nodes,
        top_levels,
        top_level_weights,
        p_row_prefix,
        p_row_id,
        p_orig_row,
        p_col_id,
        p_orig_col,
    }))
}

/// Complete unsymmetric multifrontal `PAQ = LU` factorization.
///
/// Represents the scaled, matched, postordered matrix:
/// `B[i, j] = row_scale[perm_r[i]] * A[perm_r[i], perm_c[j]] * col_scale[perm_c[j]]`
/// factored across postordered supernode fronts `fronts[0..num_sn]`.
#[derive(Clone, Debug)]
pub struct LuFactors {
    pub n: usize,
    /// Per-supernode factor data in postorder `0..num_sn`.
    pub fronts: Vec<FrontLuData>,
    /// Row permutation `perm_r[new_postorder_row] = orig_row`.
    pub perm_r: Vec<usize>,
    /// Column permutation `perm_c[new_postorder_col] = orig_col`.
    pub perm_c: Vec<usize>,
    /// Left scaling vector `D_r` in original row coordinates (`len == n`).
    pub row_scale: Vec<f64>,
    /// Right scaling vector `D_c` in original column coordinates (`len == n`).
    pub col_scale: Vec<f64>,
    /// Maximum `m_f` across all fronts (for zero-alloc solve scratch sizing).
    pub max_front_m: usize,
    /// Maximum `n_f` across all fronts (for zero-alloc solve scratch sizing).
    pub max_front_n: usize,
    /// Aggregated factorization diagnostics.
    pub stats: LuStats,
    /// Optional precomputed two-level parallel solve schedule (built when `nnz_lu >= 300_000`).
    pub solve_sched: Option<Arc<SolveSchedule>>,
}

impl LuFactors {
    pub(super) fn check_factored(&self) -> Result<(), LuError> {
        if self.fronts.is_empty() || self.perm_r.len() != self.n || self.perm_c.len() != self.n {
            return Err(LuError::NumericalBreakdown(
                "LuFactors is uninitialized or invalidated after a failed factorization".into(),
            ));
        }
        Ok(())
    }

    /// Forward + backward solve for `A x = rhs` into `x` using reusable scratch `work`
    /// (`work` will be grown lazily if smaller than `2 * n + max_front_m + max_front_n`).
    pub fn solve_into(&self, rhs: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<(), LuError> {
        let n = self.n;
        if rhs.len() != n || x.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "LuFactors::solve_into: rhs={}, x={}, expected n={n}",
                rhs.len(),
                x.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }

        self.check_factored()?;
        let need = 2 * n + self.max_front_m + self.max_front_n;
        let mut owned_work: Vec<f64>;
        let buf: &mut [f64] = if work.len() >= need {
            work
        } else {
            owned_work = vec![0.0; need];
            &mut owned_work
        };

        let (w_vec, rest) = buf.split_at_mut(n);
        let (x_hat, rest) = rest.split_at_mut(n);
        let (loc_m, loc_n) = rest.split_at_mut(self.max_front_m);

        // Permute and row-scale RHS: w[i] = row_scale[perm_r[i]] * rhs[perm_r[i]].
        for i in 0..n {
            let old_r = self.perm_r[i];
            w_vec[i] = self.row_scale[old_r] * rhs[old_r];
        }

        // Forward substitution (L y = b_hat) in postorder.
        for f in &self.fronts {
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m = f.m_f;
            let m_rem = m - k;
            let y1 = &mut loc_m[..k];
            for i in 0..k {
                y1[i] = w_vec[f.front_rows[i]];
            }
            // Inverse columns and other sparse RHS reach only a
            // subset of fronts during forward substitution.
            if y1.iter().all(|&x| x == 0.) {
                continue;
            }
            dtrsv_lower_unit(k, &f.lu_panel, m, y1);
            for i in 0..k {
                w_vec[f.front_rows[i]] = y1[i];
            }
            if m_rem > 0 {
                let upd = &mut loc_n[..m_rem];
                let r2 = &f.front_rows[k..m];
                for i in 0..m_rem {
                    upd[i] = w_vec[r2[i]];
                }
                dgemv_n_sub(m_rem, k, &f.lu_panel[k..], m, y1, upd);
                for i in 0..m_rem {
                    w_vec[r2[i]] = upd[i];
                }
            }
        }

        // Backward substitution (U x_hat = y) in reverse postorder.
        x_hat.fill(0.0);
        for f in self.fronts.iter().rev() {
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m = f.m_f;
            let n_rem = f.n_f - k;
            let y1 = &mut loc_m[..k];
            for i in 0..k {
                y1[i] = w_vec[f.front_rows[i]];
            }
            if n_rem > 0 {
                let x2 = &mut loc_n[..n_rem];
                let c2 = &f.front_cols[k..f.n_f];
                for j in 0..n_rem {
                    x2[j] = x_hat[c2[j]];
                }
                dgemv_n_sub(k, n_rem, &f.u12, k, x2, y1);
            }
            dtrsv_upper(k, &f.lu_panel, m, y1);
            let c1 = &f.front_cols[..k];
            for j in 0..k {
                x_hat[c1[j]] = y1[j];
            }
        }

        // Unpermute and column-scale solution: x[perm_c[j]] = col_scale[perm_c[j]] * x_hat[j].
        for j in 0..n {
            let old_c = self.perm_c[j];
            x[old_c] = self.col_scale[old_c] * x_hat[j];
        }
        Ok(())
    }

    /// Transpose solve `A^T x = rhs` into `x` (`(D_r A D_c)^T = D_c A^T D_r`, `U^T` then `L^T`).
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), LuError> {
        let n = self.n;
        if rhs.len() != n || x.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "LuFactors::solve_transpose_into: rhs={}, x={}, expected n={n}",
                rhs.len(),
                x.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }

        self.check_factored()?;
        let need = 2 * n + self.max_front_m + self.max_front_n;
        let mut owned_work: Vec<f64>;
        let buf: &mut [f64] = if work.len() >= need {
            work
        } else {
            owned_work = vec![0.0; need];
            &mut owned_work
        };

        let (v_vec, rest) = buf.split_at_mut(n);
        let (z_hat, rest) = rest.split_at_mut(n);
        let (loc_m, loc_n) = rest.split_at_mut(self.max_front_m);

        // Permute by column perm and col-scale RHS: v[j] = col_scale[perm_c[j]] * rhs[perm_c[j]].
        for j in 0..n {
            let old_c = self.perm_c[j];
            v_vec[j] = self.col_scale[old_c] * rhs[old_c];
        }

        // Forward U^T solve in postorder.
        for f in &self.fronts {
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m = f.m_f;
            let n_rem = f.n_f - k;
            let v1 = &mut loc_m[..k];
            let c1 = &f.front_cols[..k];
            for j in 0..k {
                v1[j] = v_vec[c1[j]];
            }
            if v1.iter().all(|&x| x == 0.) {
                continue;
            }
            dtrsv_upper_t(k, &f.lu_panel, m, v1);
            for j in 0..k {
                v_vec[c1[j]] = v1[j];
            }
            if n_rem > 0 {
                let upd = &mut loc_n[..n_rem];
                let c2 = &f.front_cols[k..f.n_f];
                for j in 0..n_rem {
                    upd[j] = v_vec[c2[j]];
                }
                dgemv_t_sub(k, n_rem, &f.u12, k, v1, upd);
                for j in 0..n_rem {
                    v_vec[c2[j]] = upd[j];
                }
            }
        }

        // Backward L^T solve in reverse postorder.
        z_hat.fill(0.0);
        for f in self.fronts.iter().rev() {
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m = f.m_f;
            let m_rem = m - k;
            let z1 = &mut loc_m[..k];
            let c1 = &f.front_cols[..k];
            for j in 0..k {
                z1[j] = v_vec[c1[j]];
            }
            if m_rem > 0 {
                let z2 = &mut loc_n[..m_rem];
                let r2 = &f.front_rows[k..m];
                for i in 0..m_rem {
                    z2[i] = z_hat[r2[i]];
                }
                dgemv_t_sub(m_rem, k, &f.lu_panel[k..], m, z2, z1);
            }
            dtrsv_lower_unit_t(k, &f.lu_panel, m, z1);
            let r1 = &f.front_rows[..k];
            for i in 0..k {
                z_hat[r1[i]] = z1[i];
            }
        }

        // Unpermute by row perm and row-scale: x[perm_r[i]] = row_scale[perm_r[i]] * z_hat[i].
        for i in 0..n {
            let old_r = self.perm_r[i];
            x[old_r] = self.row_scale[old_r] * z_hat[i];
        }
        Ok(())
    }

    /// Multi-RHS solve `A X = B` for `nrhs` column-major right-hand sides using BLAS-3 TRSM/GEMM.
    pub fn solve_multi_rhs_into(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
        work: &mut [f64],
    ) -> Result<(), LuError> {
        let n = self.n;
        let total = n.saturating_mul(nrhs);
        if rhs.len() != total || sol.len() != total {
            return Err(LuError::DimensionMismatch(format!(
                "LuFactors::solve_multi_rhs_into: rhs={}, sol={}, expected n*nrhs={total}",
                rhs.len(),
                sol.len()
            )));
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        if nrhs == 1 {
            return self.solve_into(rhs, sol, work);
        }

        self.check_factored()?;
        let block_nrhs = nrhs.min(64);
        let mut w_mat = vec![0.0f64; n * block_nrhs];
        let mut x_mat = vec![0.0f64; n * block_nrhs];
        let mut loc_k = vec![0.0f64; self.max_front_m * block_nrhs];
        let mut loc_rem = vec![0.0f64; self.max_front_m.max(self.max_front_n) * block_nrhs];

        let mut col0 = 0usize;
        while col0 < nrhs {
            let nb = (nrhs - col0).min(block_nrhs);
            // Permute + row-scale RHS block.
            for r_col in 0..nb {
                let src = &rhs[(col0 + r_col) * n..(col0 + r_col + 1) * n];
                let dst = &mut w_mat[r_col * n..(r_col + 1) * n];
                for i in 0..n {
                    let old_r = self.perm_r[i];
                    dst[i] = self.row_scale[old_r] * src[old_r];
                }
            }

            // Forward substitution (BLAS-3 TRSM + GEMM).
            for f in &self.fronts {
                let k = f.k_elim;
                if k == 0 {
                    continue;
                }
                let m = f.m_f;
                let m_rem = m - k;
                let y1 = &mut loc_k[..k * nb];
                let r1 = &f.front_rows[..k];
                for c in 0..nb {
                    let w_col = &w_mat[c * n..(c + 1) * n];
                    let y_col = &mut y1[c * k..(c + 1) * k];
                    for i in 0..k {
                        y_col[i] = w_col[r1[i]];
                    }
                }
                dtrsm_left_lower_unit(k, nb, &f.lu_panel, m, y1, k);
                for c in 0..nb {
                    let w_col = &mut w_mat[c * n..(c + 1) * n];
                    let y_col = &y1[c * k..(c + 1) * k];
                    for i in 0..k {
                        w_col[r1[i]] = y_col[i];
                    }
                }
                if m_rem > 0 {
                    let upd = &mut loc_rem[..m_rem * nb];
                    let r2 = &f.front_rows[k..m];
                    for c in 0..nb {
                        let w_col = &w_mat[c * n..(c + 1) * n];
                        let u_col = &mut upd[c * m_rem..(c + 1) * m_rem];
                        for i in 0..m_rem {
                            u_col[i] = w_col[r2[i]];
                        }
                    }
                    dgemm_sub(m_rem, nb, k, &f.lu_panel[k..], m, y1, k, upd, m_rem);
                    for c in 0..nb {
                        let w_col = &mut w_mat[c * n..(c + 1) * n];
                        let u_col = &upd[c * m_rem..(c + 1) * m_rem];
                        for i in 0..m_rem {
                            w_col[r2[i]] = u_col[i];
                        }
                    }
                }
            }

            // Backward substitution (BLAS-3 GEMM + TRSM).
            x_mat[..n * nb].fill(0.0);
            for f in self.fronts.iter().rev() {
                let k = f.k_elim;
                if k == 0 {
                    continue;
                }
                let m = f.m_f;
                let n_rem = f.n_f - k;
                let y1 = &mut loc_k[..k * nb];
                let r1 = &f.front_rows[..k];
                for c in 0..nb {
                    let w_col = &w_mat[c * n..(c + 1) * n];
                    let y_col = &mut y1[c * k..(c + 1) * k];
                    for i in 0..k {
                        y_col[i] = w_col[r1[i]];
                    }
                }
                if n_rem > 0 {
                    let x2 = &mut loc_rem[..n_rem * nb];
                    let c2 = &f.front_cols[k..f.n_f];
                    for c in 0..nb {
                        let x_col = &x_mat[c * n..(c + 1) * n];
                        let x2_col = &mut x2[c * n_rem..(c + 1) * n_rem];
                        for j in 0..n_rem {
                            x2_col[j] = x_col[c2[j]];
                        }
                    }
                    dgemm_sub(k, nb, n_rem, &f.u12, k, x2, n_rem, y1, k);
                }
                dtrsm_left_upper(k, nb, &f.lu_panel, m, y1, k);
                let c1 = &f.front_cols[..k];
                for c in 0..nb {
                    let x_col = &mut x_mat[c * n..(c + 1) * n];
                    let y_col = &y1[c * k..(c + 1) * k];
                    for j in 0..k {
                        x_col[c1[j]] = y_col[j];
                    }
                }
            }

            // Unpermute + col-scale solution block.
            for r_col in 0..nb {
                let src = &x_mat[r_col * n..(r_col + 1) * n];
                let dst = &mut sol[(col0 + r_col) * n..(col0 + r_col + 1) * n];
                for j in 0..n {
                    let old_c = self.perm_c[j];
                    dst[old_c] = self.col_scale[old_c] * src[j];
                }
            }
            col0 += nb;
        }
        Ok(())
    }

    /// Materialize global `(L, U)` as compact CSC matrices in global elimination order `0..n`
    /// (`L` unit lower triangular, `U` upper triangular).
    pub fn extract_lu_csc(&self) -> Result<(CscMatrix, CscMatrix), LuError> {
        let n = self.n;
        let mut row_to_elim = vec![0usize; n];
        let mut col_to_elim = vec![0usize; n];
        let mut cursor = 0usize;
        for f in &self.fronts {
            for i in 0..f.k_elim {
                row_to_elim[f.front_rows[i]] = cursor + i;
                col_to_elim[f.front_cols[i]] = cursor + i;
            }
            cursor += f.k_elim;
        }

        let mut l_trip = TripletMatrix::with_capacity(n, n, self.stats.nnz_l);
        let mut u_trip = TripletMatrix::with_capacity(n, n, self.stats.nnz_u);

        let mut elim_base = 0usize;
        for f in &self.fronts {
            let k = f.k_elim;
            let m = f.m_f;
            let n_rem = f.n_f - k;
            for j in 0..k {
                let ec = elim_base + j;
                l_trip.push(ec, ec, 1.0);
                let col_slice = &f.lu_panel[j * m..(j + 1) * m];
                for i in 0..=j {
                    let v = col_slice[i];
                    if v != 0.0 || i == j {
                        u_trip.push(elim_base + i, ec, v);
                    }
                }
                for i in (j + 1)..m {
                    let v = col_slice[i];
                    if v != 0.0 {
                        let er = row_to_elim[f.front_rows[i]];
                        l_trip.push(er, ec, v);
                    }
                }
            }
            for j in 0..n_rem {
                let ec = col_to_elim[f.front_cols[k + j]];
                let ucol = &f.u12[j * k..(j + 1) * k];
                for i in 0..k {
                    let v = ucol[i];
                    if v != 0.0 {
                        u_trip.push(elim_base + i, ec, v);
                    }
                }
            }
            elim_base += k;
        }

        Ok((l_trip.to_csc()?, u_trip.to_csc()?))
    }
}

// ============================================================================
// Permutation Composition & Parallel Dispatch Helpers
// ============================================================================

/// Compose matching row permutation `P_m` and symbolic postorder `postorder_perm` into
/// `(perm_r, perm_c)` where:
/// - `perm_c[new_j] = postorder_perm[new_j]`
/// - `perm_r[new_i] = col_to_row[postorder_perm[new_i]]` (or `postorder_perm[new_i]` if no matching).
///
/// With this convention, every matched entry `(col_to_row[j], j)` lands on the diagonal `(k, k)`
/// of the postordered matrix `B[i, j] = (D_r A D_c)[perm_r[i], perm_c[j]]`.
pub fn compose_postorder_perms(
    matching: Option<&MatchingResult>,
    postorder_perm: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let perm_c = postorder_perm.to_vec();
    let perm_r = if let Some(m) = matching {
        postorder_perm.iter().map(|&c| m.col_to_row[c]).collect()
    } else {
        postorder_perm.to_vec()
    };
    (perm_r, perm_c)
}

#[derive(Clone, Copy)]
enum ParDispatch<'a> {
    TopLevel(&'a DagPool),
    Nested(&'a DagPool),
}

impl<'a> ParDispatch<'a> {
    #[inline]
    fn pool(self) -> &'a DagPool {
        match self {
            ParDispatch::TopLevel(p) | ParDispatch::Nested(p) => p,
        }
    }

    #[inline]
    fn num_threads(self) -> usize {
        self.pool().num_threads()
    }

    #[inline]
    fn should_parallelize(self, work_dim: usize, min_dim: usize) -> bool {
        let p = self.pool();
        if p.num_threads() <= 1 || work_dim < min_dim {
            return false;
        }
        match self {
            ParDispatch::TopLevel(_) => true,
            ParDispatch::Nested(_) => {
                work_dim >= NONROOT_NESTED_PAR_THRESHOLD
                    && (work_dim >= 768 || p.has_idle_workers())
            }
        }
    }

    #[inline]
    fn dense_threads_for(self, front_dim: usize) -> usize {
        let p = self.pool();
        if p.num_threads() <= 1 {
            return 1;
        }
        match self {
            ParDispatch::TopLevel(_) => {
                if front_dim >= INTRA_FRONT_PAR_THRESHOLD {
                    p.num_threads()
                } else {
                    1
                }
            }
            ParDispatch::Nested(_) => {
                if front_dim >= NONROOT_NESTED_PAR_THRESHOLD
                    && (front_dim >= 768 || p.has_idle_workers())
                {
                    p.num_threads()
                } else {
                    1
                }
            }
        }
    }

    #[inline]
    fn parallel_for<F: Fn(usize) + Sync>(self, count: usize, f: F) {
        match self {
            ParDispatch::TopLevel(p) => p.parallel_for(count, f),
            ParDispatch::Nested(p) => p.parallel_for_nested(count, f),
        }
    }
}

/// Fast 8-way unrolled finiteness check for input matrix values.
pub(crate) fn validate_finite_values(vals: &[f64]) -> Result<(), LuError> {
    let mut i = 0usize;
    while i + 8 <= vals.len() {
        let ok = vals[i].is_finite()
            & vals[i + 1].is_finite()
            & vals[i + 2].is_finite()
            & vals[i + 3].is_finite()
            & vals[i + 4].is_finite()
            & vals[i + 5].is_finite()
            & vals[i + 6].is_finite()
            & vals[i + 7].is_finite();
        if !ok {
            for (offset, &v) in vals[i..i + 8].iter().enumerate() {
                if !v.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite matrix value at index {}: {v}",
                        i + offset
                    )));
                }
            }
        }
        i += 8;
    }
    while i < vals.len() {
        if !vals[i].is_finite() {
            return Err(LuError::InvalidMatrix(format!(
                "non-finite matrix value at index {i}: {}",
                vals[i]
            )));
        }
        i += 1;
    }
    Ok(())
}

/// Overflow-safe entry scaling `sr * v * sc`.
#[inline(always)]
fn safe_scale_entry(sr: f64, v: f64, sc: f64) -> f64 {
    if v == 0.0 {
        return 0.0;
    }
    let prod = (sr * v) * sc;
    if prod.is_finite() {
        return prod;
    }
    let alt = sr * (v * sc);
    if alt.is_finite() {
        return alt;
    }
    let log_mag = sr.ln() + v.abs().ln() + sc.ln();
    log_mag.clamp(-700.0, 700.0).exp().copysign(v)
}

/// Fused O(nnz) scaling + scatter into `ws.lower_vals` and `ws.upper_vals` using cached
/// `UnsymPermMap`. Returns `max_abs_b = max |B_ij|` for scale-invariant `small_pivot_tol`.
#[allow(clippy::too_many_arguments)]
fn scatter_scaled_unsym_vals(
    raw_vals: &[f64],
    row_scale: &[f64],
    col_scale: &[f64],
    perm_r: &[usize],
    perm_c: &[usize],
    map: &UnsymPermMap,
    pool: &DagPool,
    lower_vals: &mut Vec<f64>,
    upper_vals: &mut Vec<f64>,
    perm_row_scale: &mut Vec<f64>,
    perm_col_scale: &mut Vec<f64>,
) -> Result<f64, LuError> {
    let n = map.n;
    let nnz_low = map.lower_val_map.len();
    let nnz_up = map.upper_val_map.len();

    lower_vals.clear();
    if lower_vals.capacity() < nnz_low {
        lower_vals.try_reserve_exact(nnz_low).map_err(|_| {
            LuError::AllocationFailed(format!("OOM allocating lower_vals ({nnz_low})"))
        })?;
    }
    upper_vals.clear();
    if upper_vals.capacity() < nnz_up {
        upper_vals.try_reserve_exact(nnz_up).map_err(|_| {
            LuError::AllocationFailed(format!("OOM allocating upper_vals ({nnz_up})"))
        })?;
    }
    if nnz_low == 0 && nnz_up == 0 {
        return Ok(0.0);
    }

    let mut unit_scale = true;
    let mut safe_product = true;
    for &s in row_scale.iter().chain(col_scale.iter()) {
        if s != 1.0 {
            unit_scale = false;
        }
        if !(1e-100..=1e100).contains(&s) {
            safe_product = false;
        }
    }

    let use_par = (nnz_low + nnz_up) >= PAR_SCATTER_NNZ_THRESHOLD && pool.num_threads() > 1;

    if unit_scale {
        let mut max_abs = 0.0f64;
        if nnz_low > 0 {
            let dst_ptr = lower_vals.spare_capacity_mut()[..nnz_low].as_mut_ptr() as *mut f64;
            let vmap = &map.lower_val_map;
            if use_par {
                let chunk = (nnz_low / (pool.num_threads() * 4)).clamp(4_096, 32_768);
                let n_chunks = nnz_low.div_ceil(chunk);
                let dst_p = SyncMutPtr(dst_ptr);
                let mut local_max = vec![0.0f64; n_chunks];
                let lm_p = SyncMutPtr(local_max.as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let s = ci * chunk;
                    let e = (s + chunk).min(nnz_low);
                    let dst = dst_p.as_ptr();
                    let mut mx = 0.0f64;
                    for k in s..e {
                        unsafe {
                            let v = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                            *dst.add(k) = v;
                            let av = v.abs();
                            if av > mx {
                                mx = av;
                            }
                        }
                    }
                    unsafe {
                        *lm_p.as_ptr().add(ci) = mx;
                    }
                });
                for &mx in &local_max {
                    if mx > max_abs {
                        max_abs = mx;
                    }
                }
            } else {
                for k in 0..nnz_low {
                    unsafe {
                        let v = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                        *dst_ptr.add(k) = v;
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
            }
            unsafe {
                lower_vals.set_len(nnz_low);
            }
        }
        if nnz_up > 0 {
            let dst_ptr = upper_vals.spare_capacity_mut()[..nnz_up].as_mut_ptr() as *mut f64;
            let vmap = &map.upper_val_map;
            if use_par {
                let chunk = (nnz_up / (pool.num_threads() * 4)).clamp(4_096, 32_768);
                let n_chunks = nnz_up.div_ceil(chunk);
                let dst_p = SyncMutPtr(dst_ptr);
                let mut local_max = vec![0.0f64; n_chunks];
                let lm_p = SyncMutPtr(local_max.as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let s = ci * chunk;
                    let e = (s + chunk).min(nnz_up);
                    let dst = dst_p.as_ptr();
                    let mut mx = 0.0f64;
                    for k in s..e {
                        unsafe {
                            let v = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                            *dst.add(k) = v;
                            let av = v.abs();
                            if av > mx {
                                mx = av;
                            }
                        }
                    }
                    unsafe {
                        *lm_p.as_ptr().add(ci) = mx;
                    }
                });
                for &mx in &local_max {
                    if mx > max_abs {
                        max_abs = mx;
                    }
                }
            } else {
                for k in 0..nnz_up {
                    unsafe {
                        let v = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                        *dst_ptr.add(k) = v;
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
            }
            unsafe {
                upper_vals.set_len(nnz_up);
            }
        }
        return Ok(max_abs);
    }

    // Build permuted scale vectors in O(n) reusing workspace capacity.
    perm_row_scale.clear();
    perm_col_scale.clear();
    if perm_row_scale.capacity() < n {
        perm_row_scale.reserve(n);
    }
    if perm_col_scale.capacity() < n {
        perm_col_scale.reserve(n);
    }
    for i in 0..n {
        perm_row_scale.push(row_scale[perm_r[i]]);
        perm_col_scale.push(col_scale[perm_c[i]]);
    }

    let prs: &[f64] = perm_row_scale;
    let pcs: &[f64] = perm_col_scale;
    let mut max_abs = 0.0f64;

    if nnz_low > 0 {
        let dst_ptr = lower_vals.spare_capacity_mut()[..nnz_low].as_mut_ptr() as *mut f64;
        let col_ptr = &map.lower_col_ptr;
        let new_rows = &map.lower_new_row;
        let vmap = &map.lower_val_map;
        if use_par && n >= 64 {
            let n_chunks = (pool.num_threads() * 4).clamp(1, n.min(64));
            let chunk_cols = n.div_ceil(n_chunks);
            let actual_chunks = n.div_ceil(chunk_cols);
            let dst_p = SyncMutPtr(dst_ptr);
            let mut local_max = vec![0.0f64; actual_chunks];
            let lm_p = SyncMutPtr(local_max.as_mut_ptr());
            pool.parallel_for(actual_chunks, |ci| {
                let c0 = ci * chunk_cols;
                let c1 = (c0 + chunk_cols).min(n);
                let dst = dst_p.as_ptr();
                let mut mx = 0.0f64;
                for c in c0..c1 {
                    let sc = unsafe { *pcs.get_unchecked(c) };
                    for k in col_ptr[c]..col_ptr[c + 1] {
                        unsafe {
                            let r = *new_rows.get_unchecked(k) as usize;
                            let sr = *prs.get_unchecked(r);
                            let raw = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                            let val = if safe_product {
                                raw * (sr * sc)
                            } else {
                                safe_scale_entry(sr, raw, sc)
                            };
                            *dst.add(k) = val;
                            let av = val.abs();
                            if av > mx {
                                mx = av;
                            }
                        }
                    }
                }
                unsafe {
                    *lm_p.as_ptr().add(ci) = mx;
                }
            });
            for &mx in &local_max {
                if mx > max_abs {
                    max_abs = mx;
                }
            }
        } else {
            for c in 0..n {
                let sc = unsafe { *pcs.get_unchecked(c) };
                for k in col_ptr[c]..col_ptr[c + 1] {
                    unsafe {
                        let r = *new_rows.get_unchecked(k) as usize;
                        let sr = *prs.get_unchecked(r);
                        let raw = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                        let val = if safe_product {
                            raw * (sr * sc)
                        } else {
                            safe_scale_entry(sr, raw, sc)
                        };
                        *dst_ptr.add(k) = val;
                        let av = val.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
            }
        }
        unsafe {
            lower_vals.set_len(nnz_low);
        }
    }

    if nnz_up > 0 {
        let dst_ptr = upper_vals.spare_capacity_mut()[..nnz_up].as_mut_ptr() as *mut f64;
        let row_ptr = &map.upper_row_ptr;
        let new_cols = &map.upper_new_col;
        let vmap = &map.upper_val_map;
        if use_par && n >= 64 {
            let n_chunks = (pool.num_threads() * 4).clamp(1, n.min(64));
            let chunk_rows = n.div_ceil(n_chunks);
            let actual_chunks = n.div_ceil(chunk_rows);
            let dst_p = SyncMutPtr(dst_ptr);
            let mut local_max = vec![0.0f64; actual_chunks];
            let lm_p = SyncMutPtr(local_max.as_mut_ptr());
            pool.parallel_for(actual_chunks, |ci| {
                let r0 = ci * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n);
                let dst = dst_p.as_ptr();
                let mut mx = 0.0f64;
                for r in r0..r1 {
                    let sr = unsafe { *prs.get_unchecked(r) };
                    for k in row_ptr[r]..row_ptr[r + 1] {
                        unsafe {
                            let c = *new_cols.get_unchecked(k) as usize;
                            let sc = *pcs.get_unchecked(c);
                            let raw = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                            let val = if safe_product {
                                raw * (sr * sc)
                            } else {
                                safe_scale_entry(sr, raw, sc)
                            };
                            *dst.add(k) = val;
                            let av = val.abs();
                            if av > mx {
                                mx = av;
                            }
                        }
                    }
                }
                unsafe {
                    *lm_p.as_ptr().add(ci) = mx;
                }
            });
            for &mx in &local_max {
                if mx > max_abs {
                    max_abs = mx;
                }
            }
        } else {
            for r in 0..n {
                let sr = unsafe { *prs.get_unchecked(r) };
                for k in row_ptr[r]..row_ptr[r + 1] {
                    unsafe {
                        let c = *new_cols.get_unchecked(k) as usize;
                        let sc = *pcs.get_unchecked(c);
                        let raw = *raw_vals.get_unchecked(*vmap.get_unchecked(k));
                        let val = if safe_product {
                            raw * (sr * sc)
                        } else {
                            safe_scale_entry(sr, raw, sc)
                        };
                        *dst_ptr.add(k) = val;
                        let av = val.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
            }
        }
        unsafe {
            upper_vals.set_len(nnz_up);
        }
    }

    Ok(max_abs)
}

// ============================================================================
// Public Multifrontal Factorization Entry Points
// ============================================================================

/// Factor a general unsymmetric sparse matrix using the parallel AVX-512 multifrontal
/// engine with a fresh temporary `FactorWorkspace`.
pub fn factor_multifrontal(
    mat: &CscMatrix,
    sym: &SymbolicLu,
    matching: Option<&MatchingResult>,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<LuFactors, LuError> {
    let mut ws = FactorWorkspace::new();
    factor_multifrontal_with_workspace(mat, sym, matching, opts, pool, &mut ws)
}

/// Factor a general unsymmetric sparse matrix using the parallel AVX-512 multifrontal
/// engine while populating / reusing `ws` for zero-allocation `refactor_values()`.
pub fn factor_multifrontal_with_workspace(
    mat: &CscMatrix,
    sym: &SymbolicLu,
    matching: Option<&MatchingResult>,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut FactorWorkspace,
) -> Result<LuFactors, LuError> {
    opts.validate()?;
    ws.invalidate_perm_map();
    if !mat.is_square() || mat.n_cols != sym.n {
        return Err(LuError::DimensionMismatch(format!(
            "factor_multifrontal: matrix {}x{} does not match symbolic n={}",
            mat.n_rows, mat.n_cols, sym.n
        )));
    }
    let n = mat.n_cols;
    mat.validate()?;
    super::validate::symbolic(sym)?;
    if let Some(m) = matching {
        super::validate::matching(n, m)?;
    }
    let (perm_r, perm_c) = compose_postorder_perms(matching, &sym.postorder_perm);
    let (row_scale, col_scale) = if let Some(m) = matching {
        (m.row_scale.clone(), m.col_scale.clone())
    } else {
        (vec![1.0; n], vec![1.0; n])
    };

    // A new matrix can have the same size and nnz as the old one
    // but place those entries in different fronts. Only the explicit
    // values-only operation below may reuse this map.
    ws.perm_map = Some(UnsymPermMap::build_par(
        mat,
        &perm_r,
        &perm_c,
        &sym.snode_col_ptr,
        &sym.snode_row_ptr,
        &sym.snode_row_idx,
        pool,
    )?);
    ws.value_order = Some((perm_r.clone(), perm_c.clone()));

    let mc64_scaled =
        matching.is_some() && !matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz);

    let perm_map = ws.perm_map.take().unwrap();
    let res = factor_multifrontal_core(
        &mat.values,
        sym,
        &perm_map,
        perm_r,
        perm_c,
        row_scale,
        col_scale,
        opts,
        mc64_scaled,
        pool,
        ws,
        true,
    );
    ws.perm_map = Some(perm_map);
    res
}

/// Zero-allocation numeric refactorization fast path reusing `SymbolicLu` and `FactorWorkspace`
/// (with prebuilt `UnsymPermMap` and stashed `FrontLuData` buffers).
#[allow(clippy::too_many_arguments)]
pub fn refactor_multifrontal_values(
    values: &[f64],
    sym: &SymbolicLu,
    perm_r: Vec<usize>,
    perm_c: Vec<usize>,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut FactorWorkspace,
) -> Result<LuFactors, LuError> {
    opts.validate()?;
    let (Some((pr, pc)), Some(map)) = (&ws.value_order, &ws.perm_map) else {
        return Err(LuError::InvalidOption(
            "refactor_multifrontal_values requires a prior factorization".into(),
        ));
    };
    if pr != &perm_r
        || pc != &perm_c
        || pc != &sym.postorder_perm
        || row_scale.len() != sym.n
        || col_scale.len() != sym.n
    {
        return Err(LuError::InvalidOption(
            "value-only refactor changed the permutation or scale dimensions".into(),
        ));
    }
    super::validate::symbolic(sym)?;
    super::validate::scatter(sym, map, None)?;
    let perm_map = ws.perm_map.take().unwrap();
    let mc64_scaled = !matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz);
    let res = factor_multifrontal_core(
        values,
        sym,
        &perm_map,
        perm_r,
        perm_c,
        row_scale,
        col_scale,
        opts,
        mc64_scaled,
        pool,
        ws,
        false,
    );
    ws.perm_map = Some(perm_map);
    res
}

#[allow(clippy::too_many_arguments)]
fn factor_multifrontal_core(
    raw_vals: &[f64],
    sym: &SymbolicLu,
    perm_map: &UnsymPermMap,
    perm_r: Vec<usize>,
    perm_c: Vec<usize>,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    opts: &LuOptions,
    mc64_scaled: bool,
    pool: &DagPool,
    ws: &mut FactorWorkspace,
    skip_finite_check: bool,
) -> Result<LuFactors, LuError> {
    let t0 = Instant::now();
    let prof = profile_enabled();
    let n = sym.n;
    let num_sn = sym.num_supernodes;

    if raw_vals.len() != perm_map.nnz_a {
        return Err(LuError::DimensionMismatch(format!(
            "values.len() = {} != analyzed nnz = {}",
            raw_vals.len(),
            perm_map.nnz_a
        )));
    }

    if n == 0 || num_sn == 0 {
        return Ok(LuFactors {
            n,
            fronts: Vec::new(),
            perm_r,
            perm_c,
            row_scale,
            col_scale,
            max_front_m: 0,
            max_front_n: 0,
            stats: LuStats {
                n,
                nnz_a: raw_vals.len(),
                factor_ms: t0.elapsed().as_secs_f64() * 1e3,
                ..LuStats::default()
            },
            solve_sched: None,
        });
    }
    if !skip_finite_check {
        validate_finite_values(raw_vals)?;
    }

    let max_front_bytes = ws.effective_max_front_bytes();
    let sym_max_ld = aligned_ld(sym.max_front_dim);
    let sym_max_bytes = sym_max_ld
        .checked_mul(sym.max_front_dim)
        .and_then(|e| e.checked_mul(size_of::<f64>()))
        .ok_or_else(|| {
            LuError::AllocationFailed(format!(
                "symbolic max_front_dim={} overflows memory budget",
                sym.max_front_dim
            ))
        })?;
    if sym_max_bytes > max_front_bytes {
        return Err(LuError::AllocationFailed(format!(
            "front memory budget exceeded: symbolic max front {} requires {:.2} MiB > limit {:.2} MiB",
            sym.max_front_dim,
            (sym_max_bytes as f64) / (1024.0 * 1024.0),
            (max_front_bytes as f64) / (1024.0 * 1024.0),
        )));
    }

    let max_abs_b = scatter_scaled_unsym_vals(
        raw_vals,
        &row_scale,
        &col_scale,
        &perm_r,
        &perm_c,
        perm_map,
        pool,
        &mut ws.lower_vals,
        &mut ws.upper_vals,
        &mut ws.perm_row_scale,
        &mut ws.perm_col_scale,
    )?;

    if max_abs_b == 0.0 {
        return Err(LuError::Singular("matrix is identically zero".into()));
    }

    // MC64-aware adaptive pivot threshold: when MC64 dual scaling already equilibrated
    // the matched diagonal to 1.0 and off-diagonals <= 1.0 AND FP64 IR is enabled,
    // relaxing default pivot_tol (0.1 -> 1e-3) on LARGE fronts (`max_front_dim >= 512`,
    // like `sinc12`, `g7jac100`, `ecl32`) dramatically cuts O(m^3) delayed-pivot bloat,
    // while small fronts (`< 512`, like ill-conditioned chemical Jacobians `lhr34`/`lhr71`)
    // keep full `opts.pivot_tol` (0.1) to prevent factor growth and IR blowup!
    let base_pivot_tol = if mc64_scaled
        && opts.ir_max_iters > 0
        && opts.pivot_tol <= 0.15
        && sym.max_front_dim >= 512
    {
        if n >= 100_000 && sym.est_flops >= 5.0e10 {
            opts.pivot_tol.min(1e-5)
        } else {
            opts.pivot_tol.min(1e-3)
        }
    } else {
        opts.pivot_tol
    };

    // Scale-invariant small_pivot_tol relative to max entry magnitude of scaled B.
    // Under strict mode (`small_pivot_tol == 0.0`), enforce machine-noise singular floor
    // `2.8e-15 * scale_ref` (~12.6 * f64::EPSILON) so exact algebraic rank deficiency
    // (linear-combination rows/cols leaving ~1.5e-15..2.5e-15 cancellation noise) is rejected
    // cleanly while preserving real ill-conditioned matrices up to `cond ~ 1e14` (e.g. `rim`
    // whose legitimate pressure-mode pivot sits at `3.9e-15..5.3e-15` across compilers/ISAs).
    let scale_ref = if mc64_scaled {
        max_abs_b.max(1.0)
    } else {
        max_abs_b
    };
    let scaled_small_pivot_tol = if opts.small_pivot_tol > 0.0 {
        super::perturbation_floor(opts.small_pivot_tol, max_abs_b)?
    } else if opts.scaling == ScalingMode::None {
        // Without scaling, entries across rows/columns can legitimately span >15 orders
        // of magnitude (e.g. scaled permutation matrices); keep panel tolerance at 0.0 and
        // enforce per-(row,col) local cancellation floor in the post-panel pivot check below.
        0.0
    } else {
        (2.8e-15 * scale_ref).max(f64::MIN_POSITIVE * 1e6)
    };

    // Under `ScalingMode::None` + strict singular mode (`small_pivot_tol == 0.0`), compute exact
    // per-row and per-column entry norms in postordered coordinates so rank-deficient cancellation
    // (e.g. `row 1 = 2.5 * row 0`) is rejected cleanly while scaled permutation / wildly unbalanced
    // triangular matrices (`|piv| == min(row_max, col_max)`) pass without false positives.
    let strict_rc_norms_owned: Option<(Vec<f64>, Vec<f64>, bool)> =
        if opts.small_pivot_tol == 0.0 && opts.scaling == ScalingMode::None {
            let mut rm = vec![0.0f64; n];
            let mut cm = vec![0.0f64; n];
            for col in 0..n {
                let mut cmax = cm[col];
                for k in perm_map.lower_col_ptr[col]..perm_map.lower_col_ptr[col + 1] {
                    let av = ws.lower_vals[k].abs();
                    if av > cmax {
                        cmax = av;
                    }
                    let r = perm_map.lower_new_row[k] as usize;
                    if av > rm[r] {
                        rm[r] = av;
                    }
                }
                cm[col] = cmax;
            }
            for row in 0..n {
                let mut rmax = rm[row];
                for k in perm_map.upper_row_ptr[row]..perm_map.upper_row_ptr[row + 1] {
                    let av = ws.upper_vals[k].abs();
                    if av > rmax {
                        rmax = av;
                    }
                    let c = perm_map.upper_new_col[k] as usize;
                    if av > cm[c] {
                        cm[c] = av;
                    }
                }
                rm[row] = rmax;
            }
            let mut min_n = f64::INFINITY;
            let mut max_n = 0.0f64;
            for &v in rm.iter().chain(cm.iter()) {
                if v > 0.0 && v.is_finite() {
                    if v < min_n {
                        min_n = v;
                    }
                    if v > max_n {
                        max_n = v;
                    }
                }
            }
            // Only apply local per-(row,col) cancellation floor when the unscaled matrix's
            // row/column norms do not span >8 decades (on 1e+-12 unscaled matrices, a valid
            // pivot dr[i]*dc[i] can legitimately be 1e-16 smaller than min(row_max, col_max)).
            Some((
                rm,
                cm,
                min_n.is_finite() && min_n > 0. && max_n / min_n <= 1e8,
            ))
        } else {
            None
        };
    let input_norms = strict_rc_norms_owned
        .as_ref()
        .map(|(rm, cm, _)| (rm.as_slice(), cm.as_slice()));
    let panel_peak = super::rank::Peak::default();
    let peak = &panel_peak;
    let strict_rc_norms = input_norms.filter(|_| strict_rc_norms_owned.as_ref().unwrap().2);

    let _ = prof;

    let lower_vals: &[f64] = &ws.lower_vals;
    let upper_vals: &[f64] = &ws.upper_vals;
    let total_flops = sym.est_flops;

    // Recycle `contribs`, `fronts`, and `stats_slots` from `ws`.
    let contribs_vec = {
        let mut v = std::mem::take(&mut ws.contribs);
        if v.len() != num_sn {
            v.clear();
            v.resize_with(num_sn, || None);
        }
        v
    };
    let fronts_vec = {
        let mut v = std::mem::take(&mut ws.fronts);
        if v.len() != num_sn {
            v.clear();
            v.reserve_exact(num_sn);
            for _ in 0..num_sn {
                v.push(FrontLuData::empty());
            }
        }
        v
    };
    let stats_vec = {
        let mut v = std::mem::take(&mut ws.stats_slots);
        if v.len() == num_sn {
            v.fill(LocalFrontStats::default());
        } else {
            v.clear();
            v.resize(num_sn, LocalFrontStats::default());
        }
        v
    };

    let contribs: DisjointVec<Option<ChildHandoff>> = DisjointVec::from_vec(contribs_vec);
    let fronts_slots: DisjointVec<FrontLuData> = DisjointVec::from_vec(fronts_vec);
    let stats_slots: DisjointVec<LocalFrontStats> = DisjointVec::from_vec(stats_vec);

    let cb_pool = CbBufferPool::new(24);
    let large_front_pool = LargeFrontPool::new(4);
    let abort_guard = AbortGuard::new();
    let eff_threads = pool.num_threads().max(1);
    let soft_retain_bytes =
        (64 * 1024 * 1024 / eff_threads).clamp(4 * 1024 * 1024, 32 * 1024 * 1024);
    let root_retain_bytes = soft_retain_bytes.max(CALLER_ROOT_RETAIN_MAX_BYTES);

    if num_sn == 1 {
        let base_dim = sym.snode_front_dim(0);
        let dispatch = if base_dim >= INTRA_FRONT_PAR_THRESHOLD
            && total_flops >= SMALL_MATRIX_1T_FLOP_THRESHOLD
            && pool.num_threads() > 1
        {
            Some(ParDispatch::TopLevel(pool))
        } else {
            None
        };
        TLS_FRONT_WS.with(|cell| {
            let mut fws = cell.borrow_mut();
            fws.configure(soft_retain_bytes);
            if let Err(err) = factor_supernode(
                0,
                sym,
                perm_map,
                lower_vals,
                upper_vals,
                opts,
                base_pivot_tol,
                scaled_small_pivot_tol,
                scale_ref,
                strict_rc_norms,
                input_norms.map(|(_, cm)| cm),
                peak,
                dispatch,
                max_front_bytes,
                &mut fws,
                &cb_pool,
                &large_front_pool,
                &abort_guard,
                &contribs,
                &fronts_slots,
                &stats_slots,
            ) {
                abort_guard.record_error(err);
            }
            fws.trim_to_cap(root_retain_bytes, &large_front_pool);
        });
    } else if total_flops < SMALL_MATRIX_1T_FLOP_THRESHOLD || pool.num_threads() <= 1 {
        TLS_FRONT_WS.with(|cell| {
            let mut fws = cell.borrow_mut();
            fws.configure(soft_retain_bytes);
            for s in 0..num_sn {
                if abort_guard.is_aborted() {
                    break;
                }
                if let Err(err) = factor_supernode(
                    s,
                    sym,
                    perm_map,
                    lower_vals,
                    upper_vals,
                    opts,
                    base_pivot_tol,
                    scaled_small_pivot_tol,
                    scale_ref,
                    strict_rc_norms,
                    input_norms.map(|(_, cm)| cm),
                    peak,
                    None,
                    max_front_bytes,
                    &mut fws,
                    &cb_pool,
                    &large_front_pool,
                    &abort_guard,
                    &contribs,
                    &fronts_slots,
                    &stats_slots,
                ) {
                    abort_guard.record_error(err);
                    break;
                }
                fws.release_and_trim(&large_front_pool);
            }
            fws.trim_to_cap(root_retain_bytes, &large_front_pool);
        });
    } else {
        // Defer large root supernodes to run on caller thread with full top-level parallelism
        // while non-root large fronts use idle-aware nested intra-front parallelism inside DAG.
        let is_deferred_root = &mut ws.is_deferred_root;
        if is_deferred_root.len() == num_sn {
            is_deferred_root.fill(false);
        } else {
            is_deferred_root.clear();
            is_deferred_root.resize(num_sn, false);
        }
        let deferred_roots = &mut ws.deferred_roots;
        deferred_roots.clear();
        for s in 0..num_sn {
            if sym.is_root(s) && sym.snode_front_dim(s) >= INTRA_FRONT_PAR_THRESHOLD {
                is_deferred_root[s] = true;
                deferred_roots.push(s);
            }
        }
        let is_deferred_root_ref: &[bool] = is_deferred_root;

        let dag_weights: &[f64] = if sym.cp_weight.len() == num_sn {
            &sym.cp_weight
        } else {
            &sym.subtree_flops
        };

        let nested_dispatch = Some(ParDispatch::Nested(pool));
        pool.execute_tree_dag(
            num_sn,
            &sym.snode_parent,
            &sym.snode_children_ptr,
            &sym.snode_children,
            dag_weights,
            |s| {
                if is_deferred_root_ref[s] || abort_guard.is_aborted() {
                    return;
                }
                TLS_FRONT_WS.with(|cell| {
                    let mut fws = cell.borrow_mut();
                    fws.configure(soft_retain_bytes);
                    if let Err(err) = factor_supernode(
                        s,
                        sym,
                        perm_map,
                        lower_vals,
                        upper_vals,
                        opts,
                        base_pivot_tol,
                        scaled_small_pivot_tol,
                        scale_ref,
                        strict_rc_norms,
                        input_norms.map(|(_, cm)| cm),
                        peak,
                        nested_dispatch,
                        max_front_bytes,
                        &mut fws,
                        &cb_pool,
                        &large_front_pool,
                        &abort_guard,
                        &contribs,
                        &fronts_slots,
                        &stats_slots,
                    ) {
                        abort_guard.record_error(err);
                    }
                    let is_terminal_dag_node = sym.is_root(s)
                        || is_deferred_root_ref[sym.snode_parent[s]]
                        || abort_guard.is_aborted();
                    if is_terminal_dag_node {
                        fws.trim_to_cap(soft_retain_bytes, &large_front_pool);
                    } else {
                        fws.release_and_trim(&large_front_pool);
                    }
                });
            },
        );

        if !abort_guard.is_aborted() && !deferred_roots.is_empty() {
            let top_dispatch = Some(ParDispatch::TopLevel(pool));
            TLS_FRONT_WS.with(|cell| {
                let mut fws = cell.borrow_mut();
                fws.configure(soft_retain_bytes);
                for &s in deferred_roots.iter() {
                    if abort_guard.is_aborted() {
                        break;
                    }
                    if let Err(err) = factor_supernode(
                        s,
                        sym,
                        perm_map,
                        lower_vals,
                        upper_vals,
                        opts,
                        base_pivot_tol,
                        scaled_small_pivot_tol,
                        scale_ref,
                        strict_rc_norms,
                        input_norms.map(|(_, cm)| cm),
                        peak,
                        top_dispatch,
                        max_front_bytes,
                        &mut fws,
                        &cb_pool,
                        &large_front_pool,
                        &abort_guard,
                        &contribs,
                        &fronts_slots,
                        &stats_slots,
                    ) {
                        abort_guard.record_error(err);
                        break;
                    }
                }
                fws.trim_to_cap(root_retain_bytes, &large_front_pool);
            });
        }
    }

    cb_pool.return_to_global();
    large_front_pool.return_to_global();

    let mut contribs_done = contribs.into_vec();
    let fronts = fronts_slots.into_vec();
    let stats_done = stats_slots.into_vec();

    if let Some(err) = abort_guard.take_error() {
        let split = matches!(err, LuError::Singular(_))
            && opts.small_pivot_tol == 0.
            && opts.supernode_relax > 1
            && num_sn < n;
        drop(contribs_done);
        drop(fronts);
        drop(stats_done);
        ws.fronts.clear();
        if split
            && let Some((fundamental, scatter, retry)) =
                assembly::split_plan(sym, perm_map, &perm_r, &perm_c, opts, pool)?
        {
            let mut result = factor_multifrontal_core(
                raw_vals,
                &fundamental,
                &scatter,
                perm_r,
                perm_c,
                row_scale,
                col_scale,
                &retry,
                mc64_scaled,
                pool,
                ws,
                skip_finite_check,
            )?;
            result.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(result);
        }
        return Err(err);
    }

    for slot in &mut contribs_done {
        if slot.is_some() {
            *slot = None;
        }
    }
    ws.contribs = contribs_done;

    let mut stats = LuStats {
        n,
        nnz_a: raw_vals.len(),
        num_btf_blocks: 1,
        max_btf_block: n,
        num_singletons: usize::from(n == 1),
        num_supernodes: num_sn,
        ..LuStats::default()
    };
    let mut max_front_m = 0usize;
    let mut max_front_n = 0usize;
    let mut total_elim = 0usize;

    for (s, ls) in stats_done.iter().enumerate() {
        if !ls.factored {
            ws.stats_slots = stats_done;
            return Err(LuError::NumericalBreakdown(format!(
                "supernode {s} was not factored"
            )));
        }
        stats.nnz_l += ls.nnz_l;
        stats.nnz_u += ls.nnz_u;
        stats.delayed_pivots += ls.delayed_pivots;
        stats.tiny_pivots += ls.tiny_pivots;
        stats.flops_factor += ls.flops;
        max_front_m = max_front_m.max(ls.m_f);
        max_front_n = max_front_n.max(ls.n_f);
        total_elim += ls.k_elim;
    }
    ws.stats_slots = stats_done;

    if total_elim != n {
        return Err(LuError::NumericalBreakdown(format!(
            "eliminated pivot count mismatch: {total_elim} != {n}"
        )));
    }

    let solve_sched = if pool.num_threads() > 1 && (stats.nnz_l + stats.nnz_u) >= 300_000 {
        build_solve_schedule(n, &fronts, &sym.snode_parent)
    } else {
        None
    };

    stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    if prof {
        eprintln!(
            "[MF-PROFILE] n={n} sn={num_sn} max_f={max_front_m}x{max_front_n} nnzL={} nnzU={} del={} tiny={} flops={:.2e} fac={:.2}ms",
            stats.nnz_l,
            stats.nnz_u,
            stats.delayed_pivots,
            stats.tiny_pivots,
            stats.flops_factor,
            stats.factor_ms
        );
    }

    let mut factors = LuFactors {
        n,
        fronts,
        perm_r,
        perm_c,
        row_scale,
        col_scale,
        max_front_m,
        max_front_n,
        stats,
        solve_sched,
    };
    if opts.small_pivot_tol == 0. && (peak.value() > 0. || super::rank::probe_small_system(opts, n))
    {
        let diag = factors.fronts.iter().flat_map(|f| {
            (0..f.k_elim).map(move |j| {
                let r = f.front_rows[j];
                let c = f.front_cols[j];
                let bound = input_norms.map_or(scale_ref, |(rm, cm)| rm[r].min(cm[c]));
                (r, c, f.lu_panel[j * (f.m_f + 1)].abs(), bound)
            })
        });
        let (pr, pc) = (&factors.perm_r, &factors.perm_c);
        let least = input_norms.map_or(scale_ref, |(_, cm)| {
            cm.iter().copied().fold(f64::INFINITY, f64::min)
        });
        let entries = (0..n).flat_map(|j| {
            let lo = perm_map.lower_col_ptr[j]..perm_map.lower_col_ptr[j + 1];
            let hi = perm_map.upper_row_ptr[j]..perm_map.upper_row_ptr[j + 1];
            lo.map(move |p| {
                (
                    pr[perm_map.lower_new_row[p] as usize],
                    pc[j],
                    raw_vals[perm_map.lower_val_map[p]],
                )
            })
            .chain(hi.map(move |p| {
                (
                    pr[j],
                    pc[perm_map.upper_new_col[p] as usize],
                    raw_vals[perm_map.upper_val_map[p]],
                )
            }))
        });
        let apply = |b: &[f64], t: bool| {
            let mut x = vec![0.; n];
            if t {
                factors.solve_transpose_into(b, &mut x, &mut [])?;
            } else {
                factors.solve_into(b, &mut x, &mut [])?;
            }
            Ok(x)
        };
        if let Some(pivot) = super::rank::Candidates::weakest(
            diag,
            pr,
            pc,
            base_pivot_tol,
            peak.bound(least),
            |growth| {
                for f in &factors.fronts {
                    super::rank::update_growth(
                        f.m_f,
                        &f.front_cols,
                        f.k_elim,
                        &f.lu_panel,
                        &f.u12,
                        false,
                        f64::abs,
                        |j| input_norms.map_or(scale_ref, |(_, cm)| cm[j]),
                        growth,
                    );
                }
            },
        ) {
            if pivot.needs_repivot(
                n,
                Some(pool),
                |r, c| {
                    let r = pr.iter().position(|&i| i == r).unwrap();
                    let c = pc.iter().position(|&j| j == c).unwrap();
                    if let Some((rm, cm)) = input_norms {
                        return rm[r].min(cm[c]);
                    }
                    // One side of each line is contiguous. Find the other
                    // half by streaming the compact indices. Only entries
                    // on these two lines need a gather from the raw matrix.
                    let lo = &perm_map.lower_val_map;
                    let hi = &perm_map.upper_val_map;
                    let peak =
                        |ids: &[usize]| ids.iter().map(|&p| raw_vals[p].abs()).fold(0., f64::max);
                    let mut row =
                        peak(&hi[perm_map.upper_row_ptr[r]..perm_map.upper_row_ptr[r + 1]]);
                    let mut col =
                        peak(&lo[perm_map.lower_col_ptr[c]..perm_map.lower_col_ptr[c + 1]]);
                    for (p, &i) in perm_map.lower_new_row.iter().enumerate() {
                        if i as usize == r {
                            row = row.max(raw_vals[lo[p]].abs());
                        }
                    }
                    for (p, &j) in perm_map.upper_new_col.iter().enumerate() {
                        if j as usize == c {
                            col = col.max(raw_vals[hi[p]].abs());
                        }
                    }
                    row.min(col)
                },
                apply,
                entries.clone(),
            )? {
                debug_assert!(opts.pivot_tol < 1.);
                let mut retry = opts.clone();
                retry.pivot_tol = 1.;
                ws.fronts = factors.fronts;
                let mut result = factor_multifrontal_core(
                    raw_vals,
                    sym,
                    perm_map,
                    factors.perm_r,
                    factors.perm_c,
                    factors.row_scale,
                    factors.col_scale,
                    &retry,
                    mc64_scaled,
                    pool,
                    ws,
                    skip_finite_check,
                )?;
                result.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
                return Ok(result);
            }
        }
        if super::rank::probe_small_system(opts, n) {
            super::rank::check_inverse(n, scale_ref, apply, entries)?;
        }
    }
    factors.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(factors)
}

// ============================================================================
// Per-Supernode Assembly, Partial LU with Delayed Pivots & CB Handoff
// ============================================================================

/// Dynamic delayed-pivot anti-bloat & memory-pressure pivot threshold:
/// - Moderate inherited delays permit at most a tenfold reduction in the
///   threshold. Jumping straight from 1e-3 to 1e-6 permits multipliers
///   near a million and amplifies small differences in update order.
/// - At 64 or more inherited delays, limit further cubic growth by
///   allowing the 1e-6 floor when iterative refinement is enabled.
/// - Also applies graduated relaxation under front memory pressure (`>= 50%` of budget).
#[inline]
fn effective_pivot_tol(
    base_tol: f64,
    ld: usize,
    n_f: usize,
    num_child_delayed: usize,
    ir_enabled: bool,
    max_front_bytes: usize,
) -> f64 {
    let mut tol = base_tol;
    if ir_enabled && base_tol <= 0.15 && num_child_delayed >= 16 {
        let target = if num_child_delayed < 64 {
            (base_tol * 0.1).max(1e-6)
        } else {
            1e-6
        };
        tol = tol.min(target);
    }
    let front_bytes = ld.saturating_mul(n_f).saturating_mul(size_of::<f64>());
    let half = max_front_bytes / 2;
    if front_bytes < half {
        return tol;
    }
    let three_quarters = (max_front_bytes / 4).saturating_mul(3);
    let min_tol = 1e-4f64;
    if front_bytes >= three_quarters {
        (tol * 0.01).max(min_tol).min(tol)
    } else {
        (tol * 0.1).max(min_tol).min(tol)
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_supernode(
    s: usize,
    sym: &SymbolicLu,
    perm_map: &UnsymPermMap,
    lower_vals: &[f64],
    upper_vals: &[f64],
    opts: &LuOptions,
    base_pivot_tol: f64,
    scaled_small_pivot_tol: f64,
    scale_ref: f64,
    strict_rc_norms: Option<(&[f64], &[f64])>,
    input_columns: Option<&[f64]>,
    peak: &super::rank::Peak,
    dispatch: Option<ParDispatch<'_>>,
    max_front_bytes: usize,
    fws: &mut FrontWorkspace,
    cb_pool: &CbBufferPool,
    large_front_pool: &LargeFrontPool,
    abort_guard: &AbortGuard,
    contribs: &DisjointVec<Option<ChildHandoff>>,
    fronts_slots: &DisjointVec<FrontLuData>,
    stats_slots: &DisjointVec<LocalFrontStats>,
) -> Result<(), LuError> {
    if abort_guard.is_aborted() {
        return Ok(());
    }

    let col_start = sym.snode_col_ptr[s];
    let col_end = sym.snode_col_ptr[s + 1];
    let base_k = col_end - col_start;
    let base_upd = sym.snode_update_rows(s);
    let children = sym.snode_children_of(s);
    let parent = sym.snode_parent[s];
    let is_root = parent == NO_PARENT;

    // 1. Collect all child contribution blocks (lock-free via DAG happens-before edge).
    // Own the handoffs locally until assembly completes. An allocation
    // failure must not retain child slabs in the worker workspace.
    let mut child_blocks = std::mem::take(&mut fws.child_blocks);
    debug_assert!(child_blocks.is_empty());
    let mut subtree_peak = 1.0f64;
    let mut update_bound = scale_ref;
    let mut num_child_delayed = 0usize;
    let mut all_fast_path = true;

    for &c in children {
        // SAFETY: Child `c` finished before `s` started, and `s` is `c`'s unique parent.
        if let Some(cb) = unsafe { contribs.take(c) } {
            debug_assert_eq!(cb.delayed_rows.len(), cb.delayed_cols.len());
            if !cb.delayed_rows.is_empty() {
                all_fast_path = false;
                num_child_delayed += cb.delayed_rows.len();
            }
            subtree_peak = subtree_peak.max(cb.subtree_peak);
            update_bound += cb.update_bound;
            child_blocks.push((c, cb));
        }
    }

    // 2. Construct `front_rows` and `front_cols` directly, reusing recycled capacities.
    //    Layout: [own_cols (base_k)] ++ [child delayed rows/cols (num_child_delayed)] ++ [base_upd]
    let k_f = base_k + num_child_delayed;
    let m_f = k_f + base_upd.len();
    let n_f = m_f;
    let ld = aligned_ld(m_f);

    // SAFETY: Supernode `s` is executed at most once; `fronts_slots[s]` is exclusively ours.
    let front_slot: &mut FrontLuData = unsafe { fronts_slots.slot_mut(s) };
    let mut front_rows = std::mem::take(&mut front_slot.front_rows);
    let mut front_cols = std::mem::take(&mut front_slot.front_cols);
    front_rows.clear();
    front_cols.clear();
    if front_rows.capacity() > m_f.saturating_mul(4).max(1024) {
        front_rows = Vec::new();
    }
    if front_cols.capacity() > n_f.saturating_mul(4).max(1024) {
        front_cols = Vec::new();
    }
    if front_rows.capacity() < m_f {
        front_rows
            .try_reserve_exact(m_f)
            .map_err(|_| LuError::AllocationFailed(format!("OOM allocating front_rows ({m_f})")))?;
    }
    if front_cols.capacity() < n_f {
        front_cols
            .try_reserve_exact(n_f)
            .map_err(|_| LuError::AllocationFailed(format!("OOM allocating front_cols ({n_f})")))?;
    }
    fws.child_delayed_offsets.clear();

    for idx in col_start..col_end {
        front_rows.push(idx);
        front_cols.push(idx);
    }
    if !all_fast_path {
        let mut cursor = base_k;
        for &(_, ref cb) in &child_blocks {
            fws.child_delayed_offsets.push(cursor);
            front_rows.extend_from_slice(&cb.delayed_rows);
            front_cols.extend_from_slice(&cb.delayed_cols);
            cursor += cb.delayed_rows.len();
        }
    }
    front_rows.extend_from_slice(base_upd);
    front_cols.extend_from_slice(base_upd);
    debug_assert_eq!(front_rows.len(), m_f);
    debug_assert_eq!(front_cols.len(), n_f);

    // 3. Adopt the first child's slab when its update is exactly the
    // parent's front. Subsequent siblings can add into that same slab.
    // Taking the first child preserves the order of the floating-point sum.
    let mut front_ld = ld;
    let mut front_offset = 0usize;
    let many = assembly::compensated(child_blocks.len(), n_f, opts.pivot_tol)
        || child_blocks.len() >= 2
            && child_blocks.iter().any(|(child, cb)| {
                if input_columns.is_none() && cb.update_bound * f64::EPSILON.sqrt() <= scale_ref {
                    return false;
                }
                let (data, stride) = cb.view();
                assembly::update_growth(
                    data,
                    stride,
                    &cb.delayed_cols,
                    sym.snode_update_rows(*child),
                    false,
                    f64::abs,
                    |j| input_columns.map_or(scale_ref, |cm| cm[j]),
                )
            });
    let adopt = !many
        && all_fast_path
        && child_blocks.first().is_some_and(|(child, cb)| {
            cb.dim == m_f
                && matches!(cb.data, ContributionData::Direct { .. })
                && sym.rel_map_of(*child).iter().copied().eq(0..m_f)
        });
    let by_column = n_f > 256 && many;
    if adopt {
        let (_, cb) = child_blocks.remove(0);
        let ContributionData::Direct {
            buf,
            ld: child_ld,
            offset,
        } = cb.data
        else {
            unreachable!()
        };
        if child_ld <= ld.saturating_mul(2) {
            let old = std::mem::replace(&mut fws.front, buf);
            large_front_pool.release(old);
            front_ld = child_ld;
            front_offset = offset;
            fws.last_front_bytes = fws.front.capacity_bytes();
        } else {
            fws.prepare_front(ld, n_f, max_front_bytes, large_front_pool)?;
            direct_compact_rect_par(
                buf.as_slice(),
                child_ld,
                offset,
                fws.front.as_mut_slice(),
                ld,
                m_f,
                n_f,
                dispatch,
            );
            large_front_pool.release(buf);
        }
    } else {
        let fresh = fws.prepare_front(ld, n_f, max_front_bytes, large_front_pool)?;
        if !fresh {
            let front = fws.front.as_mut_slice();
            if by_column {
                // Original entries occupy only the leading rows and
                // columns. The column assembly clears the trailing block.
                front[..base_k * ld].fill(0.);
                for col in front[base_k * ld..n_f * ld].chunks_exact_mut(ld) {
                    col[..base_k].fill(0.);
                }
            } else {
                zero_rect_par(front, ld, m_f, n_f, dispatch);
            }
        }
    }

    // 4. Assemble original matrix entries for supernode `s` (zero binary searches!).
    {
        let front = &mut fws.front.as_mut_slice()[front_offset..];
        let low_ptr = &perm_map.lower_col_ptr;
        let low_lr = &perm_map.lower_local_row;
        let up_ptr = &perm_map.upper_row_ptr;
        let up_lc = &perm_map.upper_local_col;

        if num_child_delayed == 0 {
            for col in col_start..col_end {
                let col_base = (col - col_start) * front_ld;
                for k in low_ptr[col]..low_ptr[col + 1] {
                    unsafe {
                        let lr = *low_lr.get_unchecked(k) as usize;
                        *front.get_unchecked_mut(col_base + lr) += *lower_vals.get_unchecked(k);
                    }
                }
            }
            for row in col_start..col_end {
                let local_row = row - col_start;
                for k in up_ptr[row]..up_ptr[row + 1] {
                    unsafe {
                        let lc = *up_lc.get_unchecked(k) as usize;
                        *front.get_unchecked_mut(lc * front_ld + local_row) +=
                            *upper_vals.get_unchecked(k);
                    }
                }
            }
        } else {
            for col in col_start..col_end {
                let col_base = (col - col_start) * front_ld;
                for k in low_ptr[col]..low_ptr[col + 1] {
                    unsafe {
                        let blr = *low_lr.get_unchecked(k) as usize;
                        let lr = if blr < base_k {
                            blr
                        } else {
                            blr + num_child_delayed
                        };
                        *front.get_unchecked_mut(col_base + lr) += *lower_vals.get_unchecked(k);
                    }
                }
            }
            for row in col_start..col_end {
                let local_row = row - col_start;
                for k in up_ptr[row]..up_ptr[row + 1] {
                    unsafe {
                        let lc = *up_lc.get_unchecked(k) as usize + num_child_delayed;
                        *front.get_unchecked_mut(lc * front_ld + local_row) +=
                            *upper_vals.get_unchecked(k);
                    }
                }
            }
        }
    }

    // 5. Delayed pivots affect the local map, never the source stride.
    // Consume dense and packed children in their original symbolic order.
    {
        if many {
            let blocks = child_blocks.iter().enumerate().map(|(i, (child, cb))| {
                let (data, stride) = cb.view();
                let offset = fws.child_delayed_offsets.get(i).copied().unwrap_or(base_k);
                assembly::Block::new(
                    sym.rel_map_of(*child),
                    data,
                    stride,
                    base_k,
                    num_child_delayed,
                    offset,
                    cb.delayed_rows.len(),
                )
            });
            let dst = &mut fws.front.as_mut_slice()[front_offset..];
            let pool = dispatch
                .filter(|d| d.should_parallelize(n_f, PAR_CB_THRESHOLD))
                .map(ParDispatch::pool);
            assembly::accumulate_real(
                dst,
                front_ld,
                n_f,
                blocks,
                pool,
                &mut fws.assembly_lo,
                base_k,
            );
            for (_, cb) in child_blocks.drain(..) {
                match cb.data {
                    ContributionData::Packed(data) => fws.recycle_cb_buf(data, cb_pool),
                    ContributionData::Direct { buf, .. } => large_front_pool.release(buf),
                }
            }
        }
        for (i, (child, cb)) in child_blocks.drain(..).enumerate() {
            let rel = sym.rel_map_of(child);
            let map = if all_fast_path {
                rel
            } else {
                let first = fws.child_delayed_offsets[i];
                fws.map_buf.clear();
                fws.map_buf.reserve(cb.dim);
                fws.map_buf.extend(first..first + cb.delayed_rows.len());
                fws.map_buf.extend(
                    rel.iter()
                        .map(|&p| if p < base_k { p } else { p + num_child_delayed }),
                );
                &fws.map_buf
            };
            debug_assert_eq!(map.len(), cb.dim);
            let dst = &mut fws.front.as_mut_slice()[front_offset..];
            match cb.data {
                ContributionData::Packed(data) => {
                    extend_add_rect_par(dst, front_ld, &data, cb.dim, cb.dim, map, dispatch);
                    fws.recycle_cb_buf(data, cb_pool);
                }
                ContributionData::Direct {
                    buf,
                    ld: child_ld,
                    offset,
                } => {
                    extend_add_rect_unpacked_par(
                        dst,
                        front_ld,
                        buf.as_slice(),
                        child_ld,
                        offset,
                        cb.dim,
                        cb.dim,
                        map,
                        dispatch,
                    );
                    large_front_pool.release(buf);
                }
            }
        }
        fws.child_blocks = child_blocks;
    }

    // 6. Blocked right-looking partial LU of the first `k_f` candidates with delayed pivoting
    //    and AVX-512 2D parallel Schur complement update (`F22 -= L21 * U12`).
    let eff_tol = effective_pivot_tol(
        base_pivot_tol,
        ld,
        n_f,
        num_child_delayed,
        opts.ir_max_iters > 0,
        max_front_bytes,
    );
    let dense_threads = dispatch.map_or(1, |d| d.dense_threads_for(m_f));
    let mut tiny_pivots = 0usize;
    fws.piv_buf.clear(); // reused for delayed_cols scratch (unused output; front_cols already permuted)

    let k_elim = if let Some(d) = dispatch.filter(|_| dense_threads > 1) {
        factor_front_panel_threshold_par_with(
            &mut fws.front.as_mut_slice()[front_offset..],
            front_ld,
            m_f,
            n_f,
            k_f,
            eff_tol,
            scaled_small_pivot_tol,
            &mut front_rows,
            &mut front_cols,
            &mut fws.piv_buf,
            &mut tiny_pivots,
            dense_threads,
            |count, f| d.parallel_for(count, f),
        )
    } else {
        factor_front_panel_threshold_par_with(
            &mut fws.front.as_mut_slice()[front_offset..],
            front_ld,
            m_f,
            n_f,
            k_f,
            eff_tol,
            scaled_small_pivot_tol,
            &mut front_rows,
            &mut front_cols,
            &mut fws.piv_buf,
            &mut tiny_pivots,
            1,
            |count, f| {
                for i in 0..count {
                    f(i);
                }
            },
        )
    };

    debug_assert!(k_elim <= k_f);
    debug_assert!(!is_root || k_elim == k_f);

    if opts.small_pivot_tol == 0.0 && tiny_pivots > 0 {
        return Err(LuError::Singular(format!(
            "numerically singular pivot at supernode {s} ({tiny_pivots} zero/tiny pivots <= {scaled_small_pivot_tol:e} with small_pivot_tol == 0.0)"
        )));
    }

    let mut min_pivot = f64::INFINITY;
    // Check finite diagonal pivots on eliminated columns (fast O(k_elim) guard) and reject
    // machine-noise zero pivots under strict singular mode (`small_pivot_tol == 0.0`).
    {
        let front = &fws.front.as_slice()[front_offset..];
        for j in 0..k_elim {
            let d = front[j * front_ld + j];
            min_pivot = min_pivot.min(d.abs());
            if !d.is_finite() {
                return Err(LuError::NumericalBreakdown(format!(
                    "non-finite pivot {d} at supernode {s} col {j}"
                )));
            }
            let piv_floor = if opts.small_pivot_tol == 0.0 {
                if let Some((rm, cm)) = strict_rc_norms {
                    let local_ref = rm[front_rows[j]].min(cm[front_cols[j]]);
                    (2.8e-15 * local_ref).max(f64::MIN_POSITIVE * 1e6)
                } else {
                    scaled_small_pivot_tol
                }
            } else {
                0.0
            };
            if d == 0.0
                || !(1.0 / d).is_finite()
                || (opts.small_pivot_tol == 0.0 && d.abs() <= piv_floor)
            {
                return Err(LuError::Singular(format!(
                    "singular pivot {d:e} (<= {piv_floor:e}) at supernode {s} col {j}",
                )));
            }
        }
    }

    // 7. Extract compact `lu_panel` (`m_f x k_elim`) and `u12` (`k_elim x (n_f - k_elim)`),
    //    reusing prior `FrontLuData` Vec capacities across `refactor_values()`.
    let mut lu_panel = std::mem::take(&mut front_slot.lu_panel);
    let mut u12 = std::mem::take(&mut front_slot.u12);
    let panel_peak = extract_lu_panels_into_par(
        &fws.front.as_slice()[front_offset..],
        front_ld,
        m_f,
        n_f,
        k_elim,
        dispatch,
        &mut lu_panel,
        &mut u12,
    )?;

    // Only descendants can contribute to a pivot. Propagate a bound
    // with the update instead of letting growth in unrelated subtrees
    // trigger a full scan of all saved panels.
    subtree_peak = subtree_peak.max(panel_peak);
    if input_columns.is_some()
        || !subtree_peak.is_finite()
        || min_pivot
            <= (subtree_peak / scale_ref).max(1.)
                * super::rank::growth_cutoff(base_pivot_tol, sym.n)
                * scale_ref
    {
        peak.include(subtree_peak);
    }

    // 8. Pass trailing `(m_f - k_elim) x (n_f - k_elim)` contribution block to parent.
    let num_delayed = k_f - k_elim;
    if !is_root && m_f > k_elim {
        let m_cb = m_f - k_elim;
        let n_cb = n_f - k_elim;
        let packed_bytes = m_cb * n_cb * size_of::<f64>();
        // Limit live memory at wide joins. Only a sole child can pass a
        // wider slab without also retaining the other branches' buffers.
        let sole_child = sym.snode_children_of(parent).len() == 1;
        let direct = m_cb >= DIRECT_REUSE_THRESHOLD
            && (fws.front.capacity_bytes() <= packed_bytes + packed_bytes / 2
                || (sole_child && num_delayed == 0 && m_cb >= 384));
        let data = if direct {
            ContributionData::Direct {
                buf: std::mem::replace(&mut fws.front, AlignedFrontBuffer::new()),
                ld: front_ld,
                offset: front_offset + k_elim * (front_ld + 1),
            }
        } else {
            let mut cb_data = fws.acquire_cb_buf(m_cb * n_cb, cb_pool)?;
            pack_cb_rect_into_par(
                &fws.front.as_slice()[front_offset..],
                front_ld,
                k_elim,
                m_cb,
                n_cb,
                &mut cb_data,
                dispatch,
            );
            ContributionData::Packed(cb_data)
        };
        let cb = ChildHandoff {
            // At most k products per trailing entry. The bound also
            // includes every input and sibling contribution, even ones
            // outside this column. Allow for rounding in the sum.
            update_bound: (update_bound + k_elim as f64 * panel_peak)
                * (1. + 8. * f64::EPSILON * (children.len() + k_elim + 1) as f64),
            subtree_peak,
            delayed_rows: front_rows[k_elim..k_f].to_vec(),
            delayed_cols: front_cols[k_elim..k_f].to_vec(),
            dim: m_cb,
            data,
        };
        // SAFETY: this task is the sole writer until its parent is released.
        unsafe {
            contribs.write(s, Some(cb));
        }
    }

    // 9. Record exact factor stats and store front slot lock-free.
    let nnz_l = if k_elim > 0 {
        k_elim * m_f - k_elim * (k_elim - 1) / 2
    } else {
        0
    };
    let nnz_u = if k_elim > 0 {
        k_elim * n_f - k_elim * (k_elim - 1) / 2
    } else {
        0
    };
    let kf = k_elim as f64;
    let mf = m_f as f64;
    let nf = n_f as f64;
    let flops = (2.0 / 3.0) * kf * kf * kf
        + kf * kf * ((mf - kf) + (nf - kf))
        + 2.0 * kf * (mf - kf) * (nf - kf);

    unsafe {
        stats_slots.write(
            s,
            LocalFrontStats {
                factored: true,
                nnz_l,
                nnz_u,
                m_f,
                n_f,
                k_elim,
                delayed_pivots: num_delayed,
                tiny_pivots,
                flops,
            },
        );
    }

    front_slot.front_rows = front_rows;
    front_slot.front_cols = front_cols;
    front_slot.k_elim = k_elim;
    front_slot.m_f = m_f;
    front_slot.n_f = n_f;
    front_slot.lu_panel = lu_panel;
    front_slot.u12 = u12;

    Ok(())
}

// ============================================================================
// Parallel AVX-512 Adaptive-NT Rectangular Zeroing
// ============================================================================

fn zero_rect_par(
    front: &mut [f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    dispatch: Option<ParDispatch<'_>>,
) {
    if m_f == 0 || n_f == 0 {
        return;
    }
    if n_f <= 48 && m_f <= 64 {
        front[..ld * n_f].fill(0.0);
        return;
    }

    let bytes = ld * n_f * size_of::<f64>();
    let use_nt = bytes > DEFAULT_NT_THRESHOLD_BYTES;
    let simd = active_simd_level();

    let Some(d) = dispatch.filter(|d| d.should_parallelize(n_f, PAR_ZERO_THRESHOLD)) else {
        zero_rect_cols(front.as_mut_ptr(), ld, m_f, 0, n_f, use_nt, simd);
        return;
    };

    let n_chunks = (d.num_threads() * 4).clamp(1, n_f);
    let cols_per = n_f.div_ceil(n_chunks);
    let actual_chunks = n_f.div_ceil(cols_per);
    let base = SyncMutPtr(front.as_mut_ptr());

    d.parallel_for(actual_chunks, |t| {
        let j0 = t * cols_per;
        let j1 = (j0 + cols_per).min(n_f);
        zero_rect_cols(base.as_ptr(), ld, m_f, j0, j1, use_nt, simd);
    });
}

#[inline]
fn zero_rect_cols(
    base: *mut f64,
    ld: usize,
    m_f: usize,
    j0: usize,
    j1: usize,
    use_nt: bool,
    simd: SimdLevel,
) {
    if j0 >= j1 {
        return;
    }
    // If ld == m_f, zero the entire contiguous range in one flat vector sweep!
    if ld == m_f {
        let start = unsafe { base.add(j0 * ld) };
        let count = (j1 - j0) * ld;
        zero_contiguous(start, count, use_nt, simd);
        return;
    }
    for j in j0..j1 {
        let col = unsafe { base.add(j * ld) };
        zero_contiguous(col, m_f, use_nt, simd);
    }
}

#[inline]
fn zero_contiguous(ptr: *mut f64, len: usize, use_nt: bool, simd: SimdLevel) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if use_nt => unsafe { zero_contiguous_avx512_nt(ptr, len) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { zero_contiguous_avx512_temporal(ptr, len) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { zero_contiguous_avx2(ptr, len, use_nt) },
        _ => {
            let _ = use_nt;
            unsafe {
                std::ptr::write_bytes(ptr, 0, len);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn zero_contiguous_avx512_temporal(mut p: *mut f64, mut rem: usize) {
    use std::arch::x86_64::{_mm512_setzero_pd, _mm512_storeu_pd};

    let z = _mm512_setzero_pd();
    while rem >= 32 {
        unsafe {
            _mm512_storeu_pd(p, z);
            _mm512_storeu_pd(p.add(8), z);
            _mm512_storeu_pd(p.add(16), z);
            _mm512_storeu_pd(p.add(24), z);
            p = p.add(32);
        }
        rem -= 32;
    }
    while rem >= 8 {
        unsafe {
            _mm512_storeu_pd(p, z);
            p = p.add(8);
        }
        rem -= 8;
    }
    while rem > 0 {
        unsafe {
            *p = 0.0;
            p = p.add(1);
        }
        rem -= 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn zero_contiguous_avx512_nt(mut p: *mut f64, mut rem: usize) {
    use std::arch::x86_64::{_mm_sfence, _mm512_setzero_pd, _mm512_stream_pd};

    let z = _mm512_setzero_pd();
    let mis = (p as usize) & 63;
    if mis != 0 {
        let head = ((64 - mis) / 8).min(rem);
        for _ in 0..head {
            unsafe {
                *p = 0.0;
                p = p.add(1);
            }
        }
        rem -= head;
    }
    while rem >= 32 {
        unsafe {
            _mm512_stream_pd(p, z);
            _mm512_stream_pd(p.add(8), z);
            _mm512_stream_pd(p.add(16), z);
            _mm512_stream_pd(p.add(24), z);
            p = p.add(32);
        }
        rem -= 32;
    }
    while rem >= 8 {
        unsafe {
            _mm512_stream_pd(p, z);
            p = p.add(8);
        }
        rem -= 8;
    }
    while rem > 0 {
        unsafe {
            *p = 0.0;
            p = p.add(1);
        }
        rem -= 1;
    }
    _mm_sfence();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn zero_contiguous_avx2(mut p: *mut f64, mut rem: usize, nt: bool) {
    use std::arch::x86_64::{_mm_sfence, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_stream_pd};

    let z = _mm256_setzero_pd();
    if nt {
        let mis = (p as usize) & 31;
        if mis != 0 {
            let head = ((32 - mis) / 8).min(rem);
            for _ in 0..head {
                unsafe {
                    *p = 0.0;
                    p = p.add(1);
                }
            }
            rem -= head;
        }
        while rem >= 16 {
            unsafe {
                _mm256_stream_pd(p, z);
                _mm256_stream_pd(p.add(4), z);
                _mm256_stream_pd(p.add(8), z);
                _mm256_stream_pd(p.add(12), z);
                p = p.add(16);
            }
            rem -= 16;
        }
        while rem >= 4 {
            unsafe {
                _mm256_stream_pd(p, z);
                p = p.add(4);
            }
            rem -= 4;
        }
    } else {
        while rem >= 16 {
            unsafe {
                _mm256_storeu_pd(p, z);
                _mm256_storeu_pd(p.add(4), z);
                _mm256_storeu_pd(p.add(8), z);
                _mm256_storeu_pd(p.add(12), z);
                p = p.add(16);
            }
            rem -= 16;
        }
        while rem >= 4 {
            unsafe {
                _mm256_storeu_pd(p, z);
                p = p.add(4);
            }
            rem -= 4;
        }
    }
    while rem > 0 {
        unsafe {
            *p = 0.0;
            p = p.add(1);
        }
        rem -= 1;
    }
    if nt {
        _mm_sfence();
    }
}

// ============================================================================
// Parallel Hybrid RLE AVX-512 Rectangular Extend-Add & DirectDense Compaction
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub(crate) enum MapSeg {
    Contiguous {
        src_start: usize,
        dst_start: usize,
        len: usize,
    },
    Gapped {
        src_start: usize,
        len: usize,
    },
}

enum MapSegList {
    Inline { data: [MapSeg; 32], len: usize },
    Heap(Vec<MapSeg>),
}

impl MapSegList {
    const DUMMY: MapSeg = MapSeg::Gapped {
        src_start: 0,
        len: 0,
    };

    #[inline]
    fn new() -> Self {
        Self::Inline {
            data: [Self::DUMMY; 32],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[MapSeg] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut MapSeg> {
        match self {
            Self::Inline { data, len } => {
                if *len == 0 {
                    None
                } else {
                    Some(&mut data[*len - 1])
                }
            }
            Self::Heap(v) => v.last_mut(),
        }
    }

    #[inline]
    fn push(&mut self, seg: MapSeg) {
        match self {
            Self::Inline { data, len } => {
                if *len < 32 {
                    data[*len] = seg;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(64);
                    v.extend_from_slice(&data[..*len]);
                    v.push(seg);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(seg),
        }
    }
}

pub(crate) struct RelMapPlan {
    segments: MapSegList,
    pub(crate) all_contiguous: bool,
    dst0: usize,
}

impl RelMapPlan {
    pub(crate) fn segments(&self) -> &[MapSeg] {
        self.segments.as_slice()
    }
    pub(crate) fn build(rel_map: &[usize]) -> Self {
        let n = rel_map.len();
        if n == 0 {
            return Self {
                segments: MapSegList::new(),
                all_contiguous: true,
                dst0: 0,
            };
        }
        let dst0 = rel_map[0];
        let mut is_contig = true;
        for i in 1..n {
            if rel_map[i] != dst0 + i {
                is_contig = false;
                break;
            }
        }
        if is_contig {
            return Self {
                segments: MapSegList::new(),
                all_contiguous: true,
                dst0,
            };
        }

        let mut segments = MapSegList::new();
        let mut i = 0usize;
        while i < n {
            let run_start = i;
            let base = rel_map[i];
            let mut run_end = i + 1;
            while run_end < n && rel_map[run_end] == base + (run_end - run_start) {
                run_end += 1;
            }
            let run_len = run_end - run_start;
            if run_len >= CONTIG_RUN_MIN {
                segments.push(MapSeg::Contiguous {
                    src_start: run_start,
                    dst_start: base,
                    len: run_len,
                });
            } else if let Some(MapSeg::Gapped { len, .. }) = segments.last_mut() {
                *len += run_len;
            } else {
                segments.push(MapSeg::Gapped {
                    src_start: run_start,
                    len: run_len,
                });
            }
            i = run_end;
        }

        Self {
            segments,
            all_contiguous: false,
            dst0,
        }
    }
}

/// Race-free parallel rectangular extend-add from dense col-major `cb_data` (`m_cb x n_cb`,
/// stride `m_cb`) into parent `front` (stride `ld`) using index map `rel_map` (distinct entries).
///
/// Works identically for both fast-path `rel_map` AND delayed-pivot `map_buf` because each
/// child column `j` maps to a strictly disjoint parent column `rel_map[j]`.
fn extend_add_rect_par(
    front: &mut [f64],
    ld: usize,
    cb_data: &[f64],
    m_cb: usize,
    n_cb: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatch<'_>>,
) {
    if m_cb == 0 || n_cb == 0 {
        return;
    }
    assert_eq!(rel_map.len(), m_cb);
    assert!(
        cb_data.len() >= m_cb * n_cb,
        "extend_add_rect_par: cb_data len {} < {}",
        cb_data.len(),
        m_cb * n_cb
    );

    if m_cb < 32 {
        let base = front.as_mut_ptr();
        for j in 0..n_cb {
            let c_p = rel_map[j];
            let col_ptr = unsafe { base.add(c_p * ld) };
            let src = unsafe { cb_data.as_ptr().add(j * m_cb) };
            scatter_add_scalar_4x(col_ptr, src, rel_map.as_ptr(), m_cb);
        }
        return;
    }

    let simd = active_simd_level();
    let plan = RelMapPlan::build(rel_map);
    let src_base = SyncConstPtr(cb_data.as_ptr());

    dispatch_rect_cols(front, n_cb, dispatch, |dst_base, j0, j1| {
        extend_add_range_dispatch(
            dst_base,
            ld,
            src_base.as_ptr(),
            0,
            m_cb,
            m_cb,
            rel_map,
            &plan,
            j0,
            j1,
            simd,
        );
    });
}

/// Parallel unpacked extend-add directly from a child's trailing dense submatrix starting at
/// `child_offset` inside `child_front` (shape `m_cb x n_cb`, stride `child_ld`).
#[allow(clippy::too_many_arguments)]
fn extend_add_rect_unpacked_par(
    front: &mut [f64],
    ld: usize,
    child_front: &[f64],
    child_ld: usize,
    child_offset: usize,
    m_cb: usize,
    n_cb: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatch<'_>>,
) {
    if m_cb == 0 || n_cb == 0 {
        return;
    }
    assert!(
        child_offset + (n_cb - 1) * child_ld + m_cb <= child_front.len(),
        "extend_add_rect_unpacked_par: source extent out of bounds"
    );
    let simd = active_simd_level();
    let plan = RelMapPlan::build(rel_map);
    let src_base = SyncConstPtr(child_front.as_ptr());

    dispatch_rect_cols(front, n_cb, dispatch, |dst_base, j0, j1| {
        extend_add_range_dispatch(
            dst_base,
            ld,
            src_base.as_ptr(),
            child_offset,
            child_ld,
            m_cb,
            rel_map,
            &plan,
            j0,
            j1,
            simd,
        );
    });
}

/// Single-pass parallel compaction directly from child's trailing submatrix starting at
/// `child_offset` into parent's front when child update indices match parent front indices 1-to-1.
#[allow(clippy::too_many_arguments)]
fn direct_compact_rect_par(
    child_front: &[f64],
    child_ld: usize,
    child_offset: usize,
    dst_front: &mut [f64],
    dst_ld: usize,
    m_cb: usize,
    n_cb: usize,
    dispatch: Option<ParDispatch<'_>>,
) {
    let src_base = SyncConstPtr(child_front.as_ptr());
    dispatch_rect_cols(dst_front, n_cb, dispatch, |dst_base, j0, j1| {
        for j in j0..j1 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_base.as_ptr().add(child_offset + j * child_ld),
                    dst_base.add(j * dst_ld),
                    m_cb,
                );
            }
        }
    });
}

/// Pack trailing rectangular Schur complement `F[k_elim..k_elim+m_cb, k_elim..k_elim+n_cb]`
/// into contiguous column-major `cb_data` (`m_cb * n_cb`).
fn pack_cb_rect_into_par(
    front: &[f64],
    ld: usize,
    k_elim: usize,
    m_cb: usize,
    n_cb: usize,
    cb_data: &mut Vec<f64>,
    dispatch: Option<ParDispatch<'_>>,
) {
    let total = m_cb * n_cb;
    cb_data.clear();
    if cb_data.capacity() < total {
        cb_data.reserve_exact(total);
    }
    if total == 0 {
        return;
    }

    let dst_raw = cb_data.spare_capacity_mut()[..total].as_mut_ptr() as *mut f64;
    let src_base = SyncConstPtr(front.as_ptr());
    let dst_base = SyncMutPtr(dst_raw);

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(n_cb, PAR_CB_THRESHOLD)) {
        let n_chunks = (d.num_threads() * 4).clamp(1, n_cb);
        let cols_per = n_cb.div_ceil(n_chunks);
        let actual = n_cb.div_ceil(cols_per);
        d.parallel_for(actual, |t| {
            let j0 = t * cols_per;
            let j1 = (j0 + cols_per).min(n_cb);
            for j in j0..j1 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_base.as_ptr().add((k_elim + j) * ld + k_elim),
                        dst_base.as_ptr().add(j * m_cb),
                        m_cb,
                    );
                }
            }
        });
    } else {
        for j in 0..n_cb {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_base.as_ptr().add((k_elim + j) * ld + k_elim),
                    dst_raw.add(j * m_cb),
                    m_cb,
                );
            }
        }
    }

    // SAFETY: Every element `0..total` was written across `j in 0..n_cb`, `0..m_cb`.
    unsafe {
        cb_data.set_len(total);
    }
}

// Read and validate a column while copying it into its final panel.
// The unsigned reduction also preserves NaN and infinity witnesses.
fn copy_factor_columns(
    src: &[f64],
    ld: usize,
    rows: usize,
    cols: usize,
    dispatch: Option<ParDispatch<'_>>,
    dst: &mut Vec<f64>,
) -> Result<u64, LuError> {
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| LuError::AllocationFailed("panel extent overflow".into()))?;
    assert!(
        dst.is_empty() && ld >= rows && src.len() >= rows && (src.len() - rows) / ld >= cols - 1
    );
    let spare = &mut dst.spare_capacity_mut()[..len];
    let save = |offset: usize, part: &mut [std::mem::MaybeUninit<f64>]| {
        let mut bits = 0u64;
        for (p, col) in part.chunks_exact_mut(rows).enumerate() {
            let j = offset / rows + p;
            let mut hi = 0;
            for (z, &v) in col.iter_mut().zip(&src[j * ld..j * ld + rows]) {
                z.write(v);
                hi = hi.max(v.abs().to_bits());
            }
            bits = bits.max(hi);
        }
        bits
    };
    let peak = if let Some(d) = dispatch.filter(|d| d.should_parallelize(cols, PAR_CB_THRESHOLD)) {
        let width = cols.div_ceil(d.num_threads() * 4);
        let exposure = super::rank::Peak::default();
        crate::parallel::for_chunks_mut(d.pool(), spare, width * rows, |off, part| {
            exposure.include(f64::from_bits(save(off, part)));
        });
        exposure.value().to_bits()
    } else {
        save(0, spare)
    };
    // SAFETY: all chunks are whole columns, the validated source covers
    // every element, and for_chunks_mut has joined every writer.
    unsafe {
        dst.set_len(len);
    }
    Ok(peak)
}

/// Extract compact `lu_panel` (`m_f x k_elim`) and `u12` (`k_elim x (n_f - k_elim)`) reusing
/// recycled `Vec<f64>` capacities across `refactor_values()`.
#[allow(clippy::too_many_arguments)]
fn extract_lu_panels_into_par(
    front: &[f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_elim: usize,
    dispatch: Option<ParDispatch<'_>>,
    lu_panel: &mut Vec<f64>,
    u12: &mut Vec<f64>,
) -> Result<f64, LuError> {
    let lu_len = m_f * k_elim;
    let n_rem = n_f - k_elim;
    let u12_len = k_elim * n_rem;

    lu_panel.clear();
    if lu_panel.capacity() > lu_len.saturating_mul(4).max(4096) {
        *lu_panel = Vec::new();
    }
    if lu_panel.capacity() < lu_len {
        lu_panel.try_reserve_exact(lu_len).map_err(|_| {
            LuError::AllocationFailed(format!("OOM allocating lu_panel ({lu_len} elems)"))
        })?;
    }

    u12.clear();
    if u12.capacity() > u12_len.saturating_mul(4).max(4096) {
        *u12 = Vec::new();
    }
    if u12.capacity() < u12_len {
        u12.try_reserve_exact(u12_len).map_err(|_| {
            LuError::AllocationFailed(format!("OOM allocating u12 ({u12_len} elems)"))
        })?;
    }

    let mut bits = copy_factor_columns(front, ld, m_f, k_elim, dispatch, lu_panel)?;
    if k_elim > 0 && n_rem > 0 {
        bits = bits.max(copy_factor_columns(
            &front[k_elim * ld..],
            ld,
            k_elim,
            n_rem,
            dispatch,
            u12,
        )?);
    }
    let top = f64::from_bits(bits);
    if !top.is_finite() {
        return Err(LuError::NumericalBreakdown("nonfinite factor panel".into()));
    }
    let ceiling = top.max(1.);
    // Only the strictly lower triangle contains multipliers. On panels
    // with large upper entries, a second look at this narrow slice avoids
    // a much larger scan of the trailing matrix and unrelated panels.
    let multiplier = if ceiling > 256. {
        let mut bits = 1f64.to_bits();
        for (j, col) in lu_panel.chunks_exact(m_f).enumerate() {
            for &x in &col[j + 1..] {
                bits = bits.max(x.abs().to_bits());
            }
        }
        f64::from_bits(bits)
    } else {
        ceiling
    };
    Ok(ceiling * multiplier)
}

#[inline]
fn dispatch_rect_cols<F>(
    front: &mut [f64],
    n_cb: usize,
    dispatch: Option<ParDispatch<'_>>,
    slab_fn: F,
) where
    F: Fn(*mut f64, usize, usize) + Sync,
{
    let Some(d) = dispatch.filter(|d| d.should_parallelize(n_cb, PAR_CB_THRESHOLD)) else {
        slab_fn(front.as_mut_ptr(), 0, n_cb);
        return;
    };
    let n_chunks = (d.num_threads() * 4).clamp(1, n_cb);
    let cols_per = n_cb.div_ceil(n_chunks);
    let actual = n_cb.div_ceil(cols_per);
    let base = SyncMutPtr(front.as_mut_ptr());
    d.parallel_for(actual, |t| {
        let j0 = t * cols_per;
        let j1 = (j0 + cols_per).min(n_cb);
        slab_fn(base.as_ptr(), j0, j1);
    });
}

#[inline(always)]
fn scatter_add_scalar_4x(col_ptr: *mut f64, src: *const f64, dst_rows: *const usize, len: usize) {
    let mut k = 0usize;
    while k + 4 <= len {
        unsafe {
            let r0 = *dst_rows.add(k);
            let r1 = *dst_rows.add(k + 1);
            let r2 = *dst_rows.add(k + 2);
            let r3 = *dst_rows.add(k + 3);
            let v0 = *src.add(k);
            let v1 = *src.add(k + 1);
            let v2 = *src.add(k + 2);
            let v3 = *src.add(k + 3);
            *col_ptr.add(r0) += v0;
            *col_ptr.add(r1) += v1;
            *col_ptr.add(r2) += v2;
            *col_ptr.add(r3) += v3;
        }
        k += 4;
    }
    while k < len {
        unsafe {
            let r = *dst_rows.add(k);
            *col_ptr.add(r) += *src.add(k);
        }
        k += 1;
    }
}

/// Hoist ISA dispatch once outside the per-column and per-segment loops so inner SIMD
/// accumulation kernels inline directly without repeated target-feature call boundaries.
#[allow(clippy::too_many_arguments)]
#[inline]
fn extend_add_range_dispatch(
    dst_base: *mut f64,
    ld: usize,
    src_base: *const f64,
    src_offset: usize,
    src_ld: usize,
    m_cb: usize,
    rel_map: &[usize],
    plan: &RelMapPlan,
    j0: usize,
    j1: usize,
    simd: SimdLevel,
) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            extend_add_range_avx512(
                dst_base, ld, src_base, src_offset, src_ld, m_cb, rel_map, plan, j0, j1,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            extend_add_range_avx2(
                dst_base, ld, src_base, src_offset, src_ld, m_cb, rel_map, plan, j0, j1,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            extend_add_range_neon(
                dst_base, ld, src_base, src_offset, src_ld, m_cb, rel_map, plan, j0, j1,
            );
        },
        _ => unsafe {
            extend_add_range_scalar(
                dst_base, ld, src_base, src_offset, src_ld, m_cb, rel_map, plan, j0, j1,
            );
        },
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn extend_add_range_scalar(
    dst_base: *mut f64,
    ld: usize,
    src_base: *const f64,
    src_offset: usize,
    src_ld: usize,
    m_cb: usize,
    rel_map: &[usize],
    plan: &RelMapPlan,
    j0: usize,
    j1: usize,
) {
    if plan.all_contiguous {
        let dst0 = plan.dst0;
        for j in j0..j1 {
            let c_p = rel_map[j];
            unsafe {
                add_contiguous_scalar(
                    dst_base.add(c_p * ld + dst0),
                    src_base.add(src_offset + j * src_ld),
                    m_cb,
                );
            }
        }
    } else {
        let segs = plan.segments.as_slice();
        for j in j0..j1 {
            let c_p = rel_map[j];
            let col_ptr = unsafe { dst_base.add(c_p * ld) };
            let col_src = unsafe { src_base.add(src_offset + j * src_ld) };
            for &seg in segs {
                match seg {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => unsafe {
                        add_contiguous_scalar(col_ptr.add(dst_start), col_src.add(src_start), len);
                    },
                    MapSeg::Gapped { src_start, len } => unsafe {
                        scatter_add_scalar_4x(
                            col_ptr,
                            col_src.add(src_start),
                            rel_map.as_ptr().add(src_start),
                            len,
                        );
                    },
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn extend_add_range_neon(
    dst_base: *mut f64,
    ld: usize,
    src_base: *const f64,
    src_offset: usize,
    src_ld: usize,
    m_cb: usize,
    rel_map: &[usize],
    plan: &RelMapPlan,
    j0: usize,
    j1: usize,
) {
    if plan.all_contiguous {
        let dst0 = plan.dst0;
        for j in j0..j1 {
            let c_p = rel_map[j];
            unsafe {
                add_contiguous_neon(
                    dst_base.add(c_p * ld + dst0),
                    src_base.add(src_offset + j * src_ld),
                    m_cb,
                );
            }
        }
    } else {
        let segs = plan.segments.as_slice();
        for j in j0..j1 {
            let c_p = rel_map[j];
            let col_ptr = unsafe { dst_base.add(c_p * ld) };
            let col_src = unsafe { src_base.add(src_offset + j * src_ld) };
            for &seg in segs {
                match seg {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => unsafe {
                        add_contiguous_neon(col_ptr.add(dst_start), col_src.add(src_start), len);
                    },
                    MapSeg::Gapped { src_start, len } => unsafe {
                        scatter_add_scalar_4x(
                            col_ptr,
                            col_src.add(src_start),
                            rel_map.as_ptr().add(src_start),
                            len,
                        );
                    },
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_contiguous_neon(mut dst: *mut f64, mut src: *const f64, mut len: usize) {
    use std::arch::aarch64::{vaddq_f64, vld1q_f64, vst1q_f64};

    while len >= 8 {
        unsafe {
            let d0 = vld1q_f64(dst);
            let d1 = vld1q_f64(dst.add(2));
            let d2 = vld1q_f64(dst.add(4));
            let d3 = vld1q_f64(dst.add(6));
            let s0 = vld1q_f64(src);
            let s1 = vld1q_f64(src.add(2));
            let s2 = vld1q_f64(src.add(4));
            let s3 = vld1q_f64(src.add(6));
            vst1q_f64(dst, vaddq_f64(d0, s0));
            vst1q_f64(dst.add(2), vaddq_f64(d1, s1));
            vst1q_f64(dst.add(4), vaddq_f64(d2, s2));
            vst1q_f64(dst.add(6), vaddq_f64(d3, s3));
            dst = dst.add(8);
            src = src.add(8);
        }
        len -= 8;
    }
    while len >= 2 {
        unsafe {
            let d0 = vld1q_f64(dst);
            let s0 = vld1q_f64(src);
            vst1q_f64(dst, vaddq_f64(d0, s0));
            dst = dst.add(2);
            src = src.add(2);
        }
        len -= 2;
    }
    if len > 0 {
        unsafe {
            *dst += *src;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn extend_add_range_avx512(
    dst_base: *mut f64,
    ld: usize,
    src_base: *const f64,
    src_offset: usize,
    src_ld: usize,
    m_cb: usize,
    rel_map: &[usize],
    plan: &RelMapPlan,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

    if plan.all_contiguous {
        let dst0 = plan.dst0;
        for j in j0..j1 {
            let c_p = rel_map[j];
            if j + 1 < j1 {
                let next_c_p = rel_map[j + 1];
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(dst_base.add(next_c_p * ld + dst0) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(
                        src_base.add(src_offset + (j + 1) * src_ld) as *const i8
                    );
                }
            }
            unsafe {
                add_contiguous_avx512(
                    dst_base.add(c_p * ld + dst0),
                    src_base.add(src_offset + j * src_ld),
                    m_cb,
                );
            }
        }
    } else {
        let segs = plan.segments.as_slice();
        for j in j0..j1 {
            let c_p = rel_map[j];
            let col_ptr = unsafe { dst_base.add(c_p * ld) };
            let col_src = unsafe { src_base.add(src_offset + j * src_ld) };
            if j + 1 < j1 {
                let next_c_p = rel_map[j + 1];
                let first_dst = match segs[0] {
                    MapSeg::Contiguous { dst_start, .. } => dst_start,
                    MapSeg::Gapped { src_start, .. } => rel_map[src_start],
                };
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(
                        dst_base.add(next_c_p * ld + first_dst) as *const i8
                    );
                    _mm_prefetch::<_MM_HINT_T0>(
                        src_base.add(src_offset + (j + 1) * src_ld) as *const i8
                    );
                }
            }
            for &seg in segs {
                match seg {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => unsafe {
                        add_contiguous_avx512(col_ptr.add(dst_start), col_src.add(src_start), len);
                    },
                    MapSeg::Gapped { src_start, len } => unsafe {
                        scatter_add_scalar_4x(
                            col_ptr,
                            col_src.add(src_start),
                            rel_map.as_ptr().add(src_start),
                            len,
                        );
                    },
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn extend_add_range_avx2(
    dst_base: *mut f64,
    ld: usize,
    src_base: *const f64,
    src_offset: usize,
    src_ld: usize,
    m_cb: usize,
    rel_map: &[usize],
    plan: &RelMapPlan,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

    if plan.all_contiguous {
        let dst0 = plan.dst0;
        for j in j0..j1 {
            let c_p = rel_map[j];
            if j + 1 < j1 {
                let next_c_p = rel_map[j + 1];
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(dst_base.add(next_c_p * ld + dst0) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(
                        src_base.add(src_offset + (j + 1) * src_ld) as *const i8
                    );
                }
            }
            unsafe {
                add_contiguous_avx2(
                    dst_base.add(c_p * ld + dst0),
                    src_base.add(src_offset + j * src_ld),
                    m_cb,
                );
            }
        }
    } else {
        let segs = plan.segments.as_slice();
        for j in j0..j1 {
            let c_p = rel_map[j];
            let col_ptr = unsafe { dst_base.add(c_p * ld) };
            let col_src = unsafe { src_base.add(src_offset + j * src_ld) };
            if j + 1 < j1 {
                let next_c_p = rel_map[j + 1];
                let first_dst = match segs[0] {
                    MapSeg::Contiguous { dst_start, .. } => dst_start,
                    MapSeg::Gapped { src_start, .. } => rel_map[src_start],
                };
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(
                        dst_base.add(next_c_p * ld + first_dst) as *const i8
                    );
                    _mm_prefetch::<_MM_HINT_T0>(
                        src_base.add(src_offset + (j + 1) * src_ld) as *const i8
                    );
                }
            }
            for &seg in segs {
                match seg {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => unsafe {
                        add_contiguous_avx2(col_ptr.add(dst_start), col_src.add(src_start), len);
                    },
                    MapSeg::Gapped { src_start, len } => unsafe {
                        scatter_add_scalar_4x(
                            col_ptr,
                            col_src.add(src_start),
                            rel_map.as_ptr().add(src_start),
                            len,
                        );
                    },
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn add_contiguous_scalar(dst: *mut f64, src: *const f64, len: usize) {
    for k in 0..len {
        unsafe {
            *dst.add(k) += *src.add(k);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn add_contiguous_avx512(mut dst: *mut f64, mut src: *const f64, mut len: usize) {
    use std::arch::x86_64::{
        _mm512_add_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd,
        _mm512_storeu_pd,
    };

    // 8-vector unrolled loop (64 f64 = 512 B per iter; uses 16 of 32 ZMM regs, zero spills).
    while len >= 64 {
        unsafe {
            let d0 = _mm512_loadu_pd(dst);
            let d1 = _mm512_loadu_pd(dst.add(8));
            let d2 = _mm512_loadu_pd(dst.add(16));
            let d3 = _mm512_loadu_pd(dst.add(24));
            let d4 = _mm512_loadu_pd(dst.add(32));
            let d5 = _mm512_loadu_pd(dst.add(40));
            let d6 = _mm512_loadu_pd(dst.add(48));
            let d7 = _mm512_loadu_pd(dst.add(56));
            let s0 = _mm512_loadu_pd(src);
            let s1 = _mm512_loadu_pd(src.add(8));
            let s2 = _mm512_loadu_pd(src.add(16));
            let s3 = _mm512_loadu_pd(src.add(24));
            let s4 = _mm512_loadu_pd(src.add(32));
            let s5 = _mm512_loadu_pd(src.add(40));
            let s6 = _mm512_loadu_pd(src.add(48));
            let s7 = _mm512_loadu_pd(src.add(56));
            _mm512_storeu_pd(dst, _mm512_add_pd(d0, s0));
            _mm512_storeu_pd(dst.add(8), _mm512_add_pd(d1, s1));
            _mm512_storeu_pd(dst.add(16), _mm512_add_pd(d2, s2));
            _mm512_storeu_pd(dst.add(24), _mm512_add_pd(d3, s3));
            _mm512_storeu_pd(dst.add(32), _mm512_add_pd(d4, s4));
            _mm512_storeu_pd(dst.add(40), _mm512_add_pd(d5, s5));
            _mm512_storeu_pd(dst.add(48), _mm512_add_pd(d6, s6));
            _mm512_storeu_pd(dst.add(56), _mm512_add_pd(d7, s7));
            dst = dst.add(64);
            src = src.add(64);
        }
        len -= 64;
    }
    if len >= 32 {
        unsafe {
            let d0 = _mm512_loadu_pd(dst);
            let d1 = _mm512_loadu_pd(dst.add(8));
            let d2 = _mm512_loadu_pd(dst.add(16));
            let d3 = _mm512_loadu_pd(dst.add(24));
            let s0 = _mm512_loadu_pd(src);
            let s1 = _mm512_loadu_pd(src.add(8));
            let s2 = _mm512_loadu_pd(src.add(16));
            let s3 = _mm512_loadu_pd(src.add(24));
            _mm512_storeu_pd(dst, _mm512_add_pd(d0, s0));
            _mm512_storeu_pd(dst.add(8), _mm512_add_pd(d1, s1));
            _mm512_storeu_pd(dst.add(16), _mm512_add_pd(d2, s2));
            _mm512_storeu_pd(dst.add(24), _mm512_add_pd(d3, s3));
            dst = dst.add(32);
            src = src.add(32);
        }
        len -= 32;
    }
    while len >= 8 {
        unsafe {
            let d0 = _mm512_loadu_pd(dst);
            let s0 = _mm512_loadu_pd(src);
            _mm512_storeu_pd(dst, _mm512_add_pd(d0, s0));
            dst = dst.add(8);
            src = src.add(8);
        }
        len -= 8;
    }
    if len > 0 {
        let mask: u8 = (1u8 << len) - 1;
        unsafe {
            let d0 = _mm512_maskz_loadu_pd(mask, dst);
            let s0 = _mm512_maskz_loadu_pd(mask, src);
            _mm512_mask_storeu_pd(dst, mask, _mm512_add_pd(d0, s0));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn add_contiguous_avx2(mut dst: *mut f64, mut src: *const f64, mut len: usize) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_storeu_pd};

    while len >= 16 {
        unsafe {
            let d0 = _mm256_loadu_pd(dst);
            let d1 = _mm256_loadu_pd(dst.add(4));
            let d2 = _mm256_loadu_pd(dst.add(8));
            let d3 = _mm256_loadu_pd(dst.add(12));
            let s0 = _mm256_loadu_pd(src);
            let s1 = _mm256_loadu_pd(src.add(4));
            let s2 = _mm256_loadu_pd(src.add(8));
            let s3 = _mm256_loadu_pd(src.add(12));
            _mm256_storeu_pd(dst, _mm256_add_pd(d0, s0));
            _mm256_storeu_pd(dst.add(4), _mm256_add_pd(d1, s1));
            _mm256_storeu_pd(dst.add(8), _mm256_add_pd(d2, s2));
            _mm256_storeu_pd(dst.add(12), _mm256_add_pd(d3, s3));
            dst = dst.add(16);
            src = src.add(16);
        }
        len -= 16;
    }
    while len >= 4 {
        unsafe {
            let d0 = _mm256_loadu_pd(dst);
            let s0 = _mm256_loadu_pd(src);
            _mm256_storeu_pd(dst, _mm256_add_pd(d0, s0));
            dst = dst.add(4);
            src = src.add(4);
        }
        len -= 4;
    }
    while len > 0 {
        unsafe {
            *dst += *src;
            dst = dst.add(1);
            src = src.add(1);
        }
        len -= 1;
    }
}

// ============================================================================
// BTF Large-Block Multifrontal Integration (`LargeBlockFactor` impl)
// ============================================================================

/// Fast O(1) structural fingerprint identifying a BTF diagonal block's sparsity pattern.
#[inline]
fn block_pattern_fingerprint(mat: &CscMatrix) -> u64 {
    let n = mat.n_cols;
    let nnz = mat.nnz();
    let mut h: u64 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (nnz as u64);
    let sample_cols = [0usize, n / 4, n / 2, (3 * n) / 4, n.saturating_sub(1)];
    for &c in &sample_cols {
        if c < n {
            h = h.rotate_left(13) ^ (mat.col_ptr[c + 1] as u64);
        }
    }
    let sample_idx = [0usize, nnz / 3, (2 * nnz) / 3, nnz.saturating_sub(1)];
    for &k in &sample_idx {
        if k < nnz {
            h = h.rotate_left(7) ^ (mat.row_idx[k] as u64);
        }
    }
    h
}

/// Fast O(1) numerical value fingerprint distinguishing repeated BTF blocks that share an
/// identical sparsity pattern but have different numerical entries (e.g., trays in `lhr34`/`lhr71`).
#[inline]
fn block_values_fingerprint(values: &[f64]) -> u64 {
    let len = values.len();
    let mut h: u64 = (len as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    if len == 0 {
        return h;
    }
    let samples = 16usize.min(len);
    for s in 0..samples {
        let idx = (s * (len - 1)) / samples.saturating_sub(1).max(1);
        let bits = values[idx].to_bits();
        h = (h ^ bits)
            .rotate_left(11)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h
}

/// Pre-analyzed symbolic + scatter plan for a large dense BTF diagonal block, computed once
/// inside [`hybrid_analyze`] with local block equilibration so off-diagonal BTF entries never
/// distort block conditioning, and so `hybrid_factor` performs zero ordering or symbolic work.
#[derive(Clone, Debug)]
pub struct PreAnalyzedMfBlock {
    /// Exact heap address of `plan.extracted.blocks[id].matrix.col_ptr` for O(1) collision-free
    /// matching during `hybrid_factor` when blocks are shared via `Arc`.
    pub col_ptr_addr: usize,
    pub dim: usize,
    pub nnz: usize,
    pub fingerprint: u64,
    pub val_fingerprint: u64,
    pub ordering_used: OrderingStrategy,
    pub symbolic: Arc<SymbolicLu>,
    pub perm_r: Vec<usize>,
    pub perm_c: Vec<usize>,
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub perm_map: Arc<UnsymPermMap>,
    pub mc64_scaled: bool,
}

/// Analyze a single large irreducible BTF block for AVX-512 multifrontal dispatch using
/// local per-block scaling (`preprocess_matrix_with_workspace` on the isolated block).
/// Returns `Ok(None)` when the block should stay on Gilbert-Peierls sparse LU.
/// Pass `pool = None` when calling from inside an outer parallel loop over multiple BTF blocks.
fn preanalyze_mf_block(
    (block_mat, equation_groups): (&CscMatrix, Option<&[usize]>),
    opts: &LuOptions,
    mc64_ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
) -> Result<Option<PreAnalyzedMfBlock>, LuError> {
    let dim = block_mat.n_cols;
    let nnz = block_mat.nnz();
    let avg_deg = nnz as f64 / dim.max(1) as f64;
    // Let `preprocess_matrix_with_workspace` dispatch `opts.scaling` directly (under
    // `ScalingMode::Auto`, this runs fast 10-sweep post-Ruiz diagonal dominance verification and
    // falls back to full MC64 only when needed, avoiding redundant double MC64 on BTF blocks).
    let local_matching =
        preprocess_matrix_with_workspace_and_pool(block_mat, opts.scaling, mc64_ws, pool)?;
    if !local_matching.is_full_rank() {
        return Err(LuError::StructurallySingular {
            rank: local_matching.structural_rank,
            n: dim,
        });
    }
    let mc64_scaled = !matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz);
    let inner_threads = pool.map_or(1, |p| p.num_threads());
    let mut envelope = None;
    let ord = compute_ordering_for_analysis(
        block_mat,
        Some(&local_matching.row_to_col),
        opts.ordering,
        inner_threads,
        equation_groups,
        pool,
        &mut envelope,
    );
    let sym = match envelope {
        Some(plan) => plan.assemble(block_mat, opts)?,
        None => analyze_symbolic(block_mat, Some(&local_matching), &ord.perm_c, opts)?,
    };
    if sym.use_unsym_gp_fallback
        && (avg_deg < 8.0
            || sym.max_front_dim > 6144
            || sym.est_nnz_l.saturating_add(sym.est_nnz_u) > 200_000_000)
    {
        return Ok(None);
    }
    let (perm_r, perm_c) = compose_postorder_perms(Some(&local_matching), &sym.postorder_perm);
    let perm_map = match pool {
        Some(p) => UnsymPermMap::build_par(
            block_mat,
            &perm_r,
            &perm_c,
            &sym.snode_col_ptr,
            &sym.snode_row_ptr,
            &sym.snode_row_idx,
            p,
        )?,
        None => UnsymPermMap::build(
            block_mat,
            &perm_r,
            &perm_c,
            &sym.snode_col_ptr,
            &sym.snode_row_ptr,
            &sym.snode_row_idx,
        )?,
    };
    Ok(Some(PreAnalyzedMfBlock {
        col_ptr_addr: block_mat.col_ptr.as_ptr() as usize,
        dim,
        nnz,
        fingerprint: block_pattern_fingerprint(block_mat),
        val_fingerprint: block_values_fingerprint(&block_mat.values),
        ordering_used: ord.strategy_used,
        symbolic: Arc::new(sym),
        perm_r,
        perm_c,
        row_scale: local_matching.row_scale,
        col_scale: local_matching.col_scale,
        perm_map: Arc::new(perm_map),
        mc64_scaled,
    }))
}

/// Multifrontal factor of one large diagonal block in [`KluBlockFactors`].
/// Repeated numerical factorizations reuse its symbolic analysis.
#[derive(Debug)]
pub struct MultifrontalBlockFactor {
    pub symbolic: Arc<SymbolicLu>,
    pub perm_map: Arc<UnsymPermMap>,
    pub mc64_scaled: bool,
    pub workspace: FactorWorkspace,
    pub factors: LuFactors,
}

impl LargeBlockFactor for MultifrontalBlockFactor {
    #[inline]
    fn dim(&self) -> usize {
        self.factors.n
    }
    #[inline]
    fn nnz_l(&self) -> usize {
        self.factors.stats.nnz_l
    }
    #[inline]
    fn nnz_u(&self) -> usize {
        self.factors.stats.nnz_u
    }
    #[inline]
    fn flops(&self) -> f64 {
        self.factors.stats.flops_factor
    }
    #[inline]
    fn tiny_pivots(&self) -> usize {
        self.factors.stats.tiny_pivots
    }
    #[inline]
    fn delayed_pivots(&self) -> usize {
        self.factors.stats.delayed_pivots
    }
    #[inline]
    fn num_supernodes(&self) -> usize {
        self.factors.stats.num_supernodes
    }
    #[inline]
    fn symbolic_est_flops(&self) -> Option<f64> {
        Some(self.symbolic.est_flops)
    }

    fn solve_into(&self, rhs: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<(), LuError> {
        self.factors.solve_into(rhs, x, work)
    }

    fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), LuError> {
        self.factors.solve_transpose_into(rhs, x, work)
    }

    fn solve_multi_rhs_into(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
        work: &mut [f64],
    ) -> Result<(), LuError> {
        self.factors.solve_multi_rhs_into(rhs, sol, nrhs, work)
    }

    fn refactor_values(
        &mut self,
        values: &[f64],
        opts: &LuOptions,
        pool: &DagPool,
    ) -> Result<(), LuError> {
        // Keep `perm_r/perm_c/row_scale/col_scale` intact on `self.factors` even if
        // factorization fails (e.g., transient singular mutation followed by recovery).
        opts.validate()?;
        if values.len() != self.perm_map.nnz_a {
            return Err(LuError::DimensionMismatch(
                "block values do not match the scatter map".into(),
            ));
        }
        self.workspace
            .block_plan
            .check(&self.symbolic, &self.perm_map)?;
        super::validate::layout(
            &self.symbolic,
            &self.factors.perm_r,
            &self.factors.perm_c,
            &self.factors.row_scale,
            &self.factors.col_scale,
            &mut self.workspace.perm_row_scale,
        )?;
        let perm_r = self.factors.perm_r.clone();
        let perm_c = self.factors.perm_c.clone();
        let row_scale = self.factors.row_scale.clone();
        let col_scale = self.factors.col_scale.clone();
        self.workspace.fronts = std::mem::take(&mut self.factors.fronts);

        let next = factor_multifrontal_core(
            values,
            &self.symbolic,
            &self.perm_map,
            perm_r,
            perm_c,
            row_scale,
            col_scale,
            opts,
            self.mc64_scaled,
            pool,
            &mut self.workspace,
            false,
        )?;
        self.factors = next;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Callback for [`KluFactorHooks::large_block`](crate::numeric::klu_block::KluFactorHooks::large_block).
/// Returns `Ok(None)` when the sparse block should use Gilbert-Peierls LU.
pub fn klu_multifrontal_hook(
    block_mat: &CscMatrix,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<Option<Box<dyn LargeBlockFactor>>, LuError> {
    opts.validate()?;
    block_mat.validate()?;
    let mut local_ws = Mc64Workspace::new();
    let Some(pre) = preanalyze_mf_block((block_mat, None), opts, &mut local_ws, Some(pool))? else {
        return Ok(None);
    };
    factor_preanalyzed_mf_block(&pre, &block_mat.values, opts, pool)
}

fn factor_preanalyzed_mf_block(
    pre: &PreAnalyzedMfBlock,
    raw_values: &[f64],
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<Option<Box<dyn LargeBlockFactor>>, LuError> {
    let mut workspace = FactorWorkspace::new();
    let factors = factor_multifrontal_core(
        raw_values,
        &pre.symbolic,
        &pre.perm_map,
        pre.perm_r.clone(),
        pre.perm_c.clone(),
        pre.row_scale.clone(),
        pre.col_scale.clone(),
        opts,
        pre.mc64_scaled,
        pool,
        &mut workspace,
        false,
    )?;
    workspace.block_plan.remember(&pre.symbolic, &pre.perm_map);
    Ok(Some(Box::new(MultifrontalBlockFactor {
        symbolic: Arc::clone(&pre.symbolic),
        perm_map: Arc::clone(&pre.perm_map),
        mc64_scaled: pre.mc64_scaled,
        workspace,
        factors,
    })))
}

// ============================================================================
// Hybrid Dispatcher (MC64 + BTF + Ordering + Symbolic + KLU / Multifrontal / GP)
// ============================================================================

/// Selected execution engine determined during [`hybrid_analyze`].
#[derive(Debug)]
pub enum HybridPlan {
    /// Block-triangular decomposition routed through `klu_block` (singletons + dense + GP + MF).
    BtfKlu {
        btf: BtfDecomposition,
        plan: KluBlockPlan,
    },
    /// Single irreducible block routed to the flagship AVX-512 parallel multifrontal engine.
    Multifrontal {
        symbolic: SymbolicLu,
        ordering_used: OrderingStrategy,
    },
    /// Single highly asymmetric irreducible block routed to Gilbert-Peierls left-looking LU.
    SparseGp {
        col_perm: Vec<usize>,
        ordering_used: OrderingStrategy,
        symbolic: SymbolicLu,
    },
}

/// Complete analysis state produced by [`hybrid_analyze`] and reused across `factor()` and
/// `refactor_values()`.
#[derive(Debug)]
pub struct HybridAnalysis {
    pub n: usize,
    pub nnz_a: usize,
    pub matching: MatchingResult,
    pub plan: HybridPlan,
    pub analyze_ms: f64,
    pub ordering_used: OrderingStrategy,
    /// Pre-built `UnsymPermMap` + composed `(perm_r, perm_c)` for `HybridPlan::Multifrontal`.
    pub(crate) mf_perm_cache: Option<(Vec<usize>, Vec<usize>, UnsymPermMap)>,
    /// Pre-analyzed multifrontal plans for large dense BTF blocks (zero ordering/symbolic in factor).
    pub(crate) btf_pre_mf: Vec<PreAnalyzedMfBlock>,
    /// True when MC64 matching/dual scaling was applied during analysis.
    pub(crate) mc64_scaled: bool,
}

/// Active numerical factorization produced by [`hybrid_factor`].
#[derive(Debug)]
pub enum HybridFactors {
    BtfKlu {
        factors: KluBlockFactors,
        workspace: KluWorkspace,
        solve_ws: KluSolveWorkspace,
    },
    Multifrontal {
        factors: LuFactors,
        workspace: FactorWorkspace,
    },
    SparseGp {
        factors: GpFactors,
        /// Scaled matrix buffer reused for `refactor_values()`.
        scaled_mat: CscMatrix,
        /// `row_scale` and `col_scale` in original coordinates (`len == n`).
        row_scale: Vec<f64>,
        col_scale: Vec<f64>,
        workspace: GpWorkspace,
        stats: LuStats,
    },
}

impl HybridFactors {
    /// Reference to aggregated [`LuStats`] across all three engines.
    pub fn stats(&self) -> &LuStats {
        match self {
            HybridFactors::BtfKlu { factors, .. } => &factors.stats,
            HybridFactors::Multifrontal { factors, .. } => &factors.stats,
            HybridFactors::SparseGp { stats, .. } => stats,
        }
    }

    /// Direct one-shot solve `A x = rhs` without iterative refinement.
    pub fn solve_once_into(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu {
                factors, solve_ws, ..
            } => factors.solve_into(rhs, x, solve_ws),
            HybridFactors::Multifrontal { factors, .. } => {
                let mut work = Vec::new();
                factors.solve_into(rhs, x, &mut work)
            }
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                workspace,
                ..
            } => {
                let n = factors.n;
                if rhs.len() != n || x.len() != n {
                    return Err(LuError::DimensionMismatch(format!(
                        "SparseGp::solve_once_into: rhs={}, x={}, expected n={n}",
                        rhs.len(),
                        x.len()
                    )));
                }
                let mut scaled_rhs = vec![0.0; n];
                for i in 0..n {
                    scaled_rhs[i] = row_scale[i] * rhs[i];
                }
                workspace.ensure_size(n);
                factors.solve_into(&scaled_rhs, x, &mut workspace.solve_work)?;
                for j in 0..n {
                    x[j] *= col_scale[j];
                }
                Ok(())
            }
        }
    }

    /// Direct one-shot transpose solve `A^T x = rhs`.
    pub fn solve_transpose_once_into(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu {
                factors, solve_ws, ..
            } => factors.solve_transpose_into(rhs, x, solve_ws),
            HybridFactors::Multifrontal { factors, .. } => {
                let mut work = Vec::new();
                factors.solve_transpose_into(rhs, x, &mut work)
            }
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                workspace,
                ..
            } => {
                let n = factors.n;
                if rhs.len() != n || x.len() != n {
                    return Err(LuError::DimensionMismatch(format!(
                        "SparseGp::solve_transpose_once_into: rhs={}, x={}, expected n={n}",
                        rhs.len(),
                        x.len()
                    )));
                }
                let mut scaled_rhs = vec![0.0; n];
                for j in 0..n {
                    scaled_rhs[j] = col_scale[j] * rhs[j];
                }
                workspace.ensure_size(n);
                factors.solve_transpose_into(&scaled_rhs, x, &mut workspace.solve_work)?;
                for i in 0..n {
                    x[i] *= row_scale[i];
                }
                Ok(())
            }
        }
    }

    /// Direct multi-RHS solve `A X = B` (`nrhs` column-major RHS vectors).
    pub fn solve_multi_rhs_once_into(
        &mut self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
    ) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu {
                factors, solve_ws, ..
            } => factors.solve_multi_rhs_into(rhs, sol, nrhs, solve_ws),
            HybridFactors::Multifrontal { factors, .. } => {
                let mut work = Vec::new();
                factors.solve_multi_rhs_into(rhs, sol, nrhs, &mut work)
            }
            HybridFactors::SparseGp { .. } => {
                let n = self.stats().n;
                for c in 0..nrhs {
                    self.solve_once_into(&rhs[c * n..(c + 1) * n], &mut sol[c * n..(c + 1) * n])?;
                }
                Ok(())
            }
        }
    }

    /// Materialize `(L, U)` as CSC matrices when supported (`Multifrontal` or `SparseGp`).
    pub fn extract_lu_csc(&self) -> Option<(CscMatrix, CscMatrix)> {
        match self {
            HybridFactors::Multifrontal { factors, .. } => factors.extract_lu_csc().ok(),
            HybridFactors::SparseGp { factors, .. } => factors.extract_lu_csc().ok(),
            HybridFactors::BtfKlu { .. } => None,
        }
    }
}

thread_local! {
    /// Reusable per-thread `Mc64Workspace` eliminating cold OS page faults on repeated `analyze()`.
    static TLS_MC64_WS: RefCell<Mc64Workspace> = RefCell::new(Mc64Workspace::new());
}

/// Run the full hybrid analysis pipeline: MC64/Ruiz preprocessing -> BTF decomposition ->
/// ordering (COLAMD / AMD / parallel ND) -> symbolic analysis & engine dispatch decision.
pub fn hybrid_analyze(
    mat: &CscMatrix,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<HybridAnalysis, LuError> {
    mat.validate()?;
    hybrid_analyze_canonical(mat, opts, pool, None)
}

// The C parser and the Rust matrix validators have checked the entire
// CSC. Filtering entries preserves the strictly ordered row sets.
pub(crate) fn hybrid_analyze_canonical(
    mat: &CscMatrix,
    opts: &LuOptions,
    pool: &DagPool,
    equation_groups: Option<&[usize]>,
) -> Result<HybridAnalysis, LuError> {
    TLS_MC64_WS.with(|cell| {
        let mut mc64_ws = cell.borrow_mut();
        analyze_impl(mat, opts, pool, &mut mc64_ws, equation_groups)
    })
}

/// Conservative O(min(n, 2048)) pre-screen for `BtfMode::Auto` skipping Tarjan SCC on large
/// symmetric-pattern PDE/CFD/FEM meshes (`avg_deg >= 15`, zero-free diagonal, zero single-entry
/// columns, >= 99% sampled pattern symmetry) directly from `mat` without prior MC64.
fn btf_auto_fast_skip_symmetric_mesh_raw(mat: &CscMatrix) -> bool {
    let n = mat.n_cols;
    let nnz = mat.nnz();
    if n < 2048 || nnz < n.saturating_mul(15) {
        return false;
    }
    for j in 0..n {
        if mat.col_ptr[j + 1] - mat.col_ptr[j] < 2 {
            return false;
        }
    }
    let stride = (n / 256).max(1);
    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut j = 0usize;
    while j < n && checked < 2048 {
        let start = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        let rows = &mat.row_idx[start..end];
        let Ok(rel) = rows.binary_search(&j) else {
            return false;
        };
        if mat.values[start + rel] == 0.0 {
            return false;
        }
        let step_k = (rows.len() / 8).max(1);
        let mut k = 0usize;
        while k < rows.len() && checked < 2048 {
            let i = rows[k];
            if i != j {
                checked += 1;
                let col_i = &mat.row_idx[mat.col_ptr[i]..mat.col_ptr[i + 1]];
                if col_i.binary_search(&j).is_ok() {
                    matched += 1;
                }
            }
            k += step_k;
        }
        j += stride;
    }
    if !(checked >= 256 && matched * 100 >= checked * 99) {
        return false;
    }
    // Confirm every column has a nonzero diagonal entry (zero-free diagonal guarantees
    // identity is a valid maximum transversal without running Hopcroft-Karp).
    for j in 0..n {
        let start = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        let Ok(rel) = mat.row_idx[start..end].binary_search(&j) else {
            return false;
        };
        if mat.values[start + rel] == 0.0 {
            return false;
        }
    }
    true
}

/// Helper finishing a BTF-KLU analysis plan once `btf` has been accepted.
fn finalize_btf_klu_analysis(
    mat: &CscMatrix,
    equation_groups: Option<&[usize]>,
    opts: &LuOptions,
    pool: &DagPool,
    mc64_ws: &mut Mc64Workspace,
    matching: MatchingResult,
    btf: BtfDecomposition,
    mc64_scaled: bool,
    t0: Instant,
) -> Result<HybridAnalysis, LuError> {
    let n = mat.n_cols;
    let nnz_a = mat.nnz();
    let extracted = extract_btf_blocks_with_limit(mat, &btf, opts.btf_small_block_limit)?;
    let t_pre0 = Instant::now();
    // A group can cross BTF boundaries. Remap its original column IDs
    // inside the dominant block, never join two different components.
    let grouped = equation_groups.map(|labels| {
        extracted
            .perm_c
            .iter()
            .map(|&j| labels[j])
            .collect::<Vec<_>>()
    });
    let mut mf_candidates = Vec::new();
    let mut mf_weights: Vec<f64> = Vec::new();
    for blk in &extracted.blocks {
        if let BtfBlock::Block { matrix, .. } = blk
            && should_dispatch_multifrontal(matrix)
        {
            let local = grouped.as_ref().and_then(|labels| {
                let i = blk.btf_offset();
                (2 * matrix.n_cols >= n).then(|| &labels[i..i + matrix.n_cols])
            });
            mf_candidates.push((matrix, local));
            mf_weights.push(matrix.nnz() as f64 + matrix.n_cols as f64);
        }
    }
    let mut pre_mf_blocks = Vec::with_capacity(mf_candidates.len());
    let mut used_ord = opts.ordering;
    if mf_candidates.len() == 1 || pool.num_threads() <= 1 {
        for &matrix in &mf_candidates {
            if let Some(pre) = preanalyze_mf_block(matrix, opts, mc64_ws, Some(pool))? {
                used_ord = pre.ordering_used;
                pre_mf_blocks.push(pre);
            }
        }
    } else if !mf_candidates.is_empty() {
        let n_threads_f = pool.num_threads() as f64;
        let total_mf_weight: f64 = mf_weights.iter().sum();
        let mut dominant: Vec<usize> = Vec::new();
        let mut remainder: Vec<usize> = Vec::new();
        for idx in 0..mf_candidates.len() {
            if mf_weights[idx] * n_threads_f >= total_mf_weight {
                dominant.push(idx);
            } else {
                remainder.push(idx);
            }
        }
        dominant.sort_unstable_by(|&a, &b| mf_weights[b].total_cmp(&mf_weights[a]));

        let mut slots_vec: Vec<Option<Result<Option<PreAnalyzedMfBlock>, LuError>>> =
            (0..mf_candidates.len()).map(|_| None).collect();

        // Run dominant candidates on the calling thread at depth 0 with `Some(pool)`.
        let mut dom_aborted = false;
        for idx in dominant {
            let res = preanalyze_mf_block(mf_candidates[idx], opts, mc64_ws, Some(pool));
            let is_err = res.is_err();
            slots_vec[idx] = Some(res);
            if is_err {
                dom_aborted = true;
                break;
            }
        }

        // Run residual candidates with `None` (inline if single, parallel if multiple).
        if !dom_aborted && !remainder.is_empty() {
            if remainder.len() == 1 {
                let idx = remainder[0];
                slots_vec[idx] = Some(preanalyze_mf_block(mf_candidates[idx], opts, mc64_ws, None));
            } else {
                let slots = DisjointVec::from_vec(slots_vec);
                let rem_weights: Vec<f64> = remainder.iter().map(|&idx| mf_weights[idx]).collect();
                pool.parallel_for_weighted(&rem_weights, |rem_i| {
                    let idx = remainder[rem_i];
                    let matrix = mf_candidates[idx];
                    let res = TLS_MC64_WS.with(|cell| match cell.try_borrow_mut() {
                        Ok(mut ws) => preanalyze_mf_block(matrix, opts, &mut ws, None),
                        Err(_) => {
                            let mut local_ws = Mc64Workspace::new();
                            preanalyze_mf_block(matrix, opts, &mut local_ws, None)
                        }
                    });
                    // SAFETY: each `idx` is unique and processed by at most one task.
                    unsafe {
                        slots.write(idx, Some(res));
                    }
                });
                slots_vec = slots.into_vec();
            }
        }

        for slot in slots_vec {
            if let Some(res) = slot {
                if let Some(pre) = res? {
                    used_ord = pre.ordering_used;
                    pre_mf_blocks.push(pre);
                }
            }
        }
    }
    let pre_ms = t_pre0.elapsed().as_secs_f64() * 1e3;
    let gp_only_order = |block_mat: &CscMatrix, o: &LuOptions| -> Option<Vec<usize>> {
        let addr = block_mat.col_ptr.as_ptr() as usize;
        if pre_mf_blocks.iter().any(|b| b.col_ptr_addr == addr) {
            return None;
        }
        default_sparse_block_ordering(block_mat, o)
    };
    let t_plan0 = Instant::now();
    let mut plan = klu_plan_blocks(extracted, opts, pool, Some(&gp_only_order));
    plan.bind_source_values(&mat.values);
    plan.bind_mf_est_flops(|block_mat| {
        let addr = block_mat.col_ptr.as_ptr() as usize;
        pre_mf_blocks
            .iter()
            .find(|b| b.col_ptr_addr == addr)
            .map(|b| b.symbolic.est_flops)
    });
    crate::symbolic::profile_log(
        "hybrid_btf",
        &[
            ("mf_preanalyze", pre_ms),
            ("klu_plan", t_plan0.elapsed().as_secs_f64() * 1e3),
            ("total", t0.elapsed().as_secs_f64() * 1e3),
        ],
    );
    let analyze_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(HybridAnalysis {
        n,
        nnz_a,
        matching,
        plan: HybridPlan::BtfKlu { btf, plan },
        analyze_ms,
        ordering_used: used_ord,
        mf_perm_cache: None,
        btf_pre_mf: pre_mf_blocks,
        mc64_scaled,
    })
}

/// Variant of [`hybrid_analyze`] accepting an explicit reusable [`Mc64Workspace`].
pub fn hybrid_analyze_with_mc64_ws(
    mat: &CscMatrix,
    opts: &LuOptions,
    pool: &DagPool,
    mc64_ws: &mut Mc64Workspace,
) -> Result<HybridAnalysis, LuError> {
    mat.validate()?;
    analyze_impl(mat, opts, pool, mc64_ws, None)
}

fn profile_btf(stage: &str, ms: f64, blocks: usize) {
    if crate::symbolic::profile_enabled() {
        eprintln!("[native-lu profile] {stage}: decompose={ms:.2}ms blocks={blocks}");
    }
}

fn analyze_impl(
    mat: &CscMatrix,
    opts: &LuOptions,
    pool: &DagPool,
    mc64_ws: &mut Mc64Workspace,
    equation_groups: Option<&[usize]>,
) -> Result<HybridAnalysis, LuError> {
    let t0 = Instant::now();
    opts.validate()?;
    debug_assert!(mat.validate().is_ok());
    if !mat.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "hybrid_analyze requires square matrix, got {}x{}",
            mat.n_rows, mat.n_cols
        )));
    }
    let n = mat.n_cols;
    let nnz_a = mat.nnz();

    // 1. Structural BTF-first fast path (Dulmage-Mendelsohn invariance):
    // For `ScalingMode::Auto | None | Ruiz` with BTF enabled, check unweighted maximum transversal
    // + Tarjan SCC FIRST. Reducible circuit/chemical matrices peel off singletons and small blocks
    // in ~1-3 ms without ever paying global MC64 (and large MF blocks run local preprocessing ONCE).
    let skip_btf_mesh = opts.btf == BtfMode::Auto && btf_auto_fast_skip_symmetric_mesh_raw(mat);
    let mut btf_already_checked_irreducible = false;
    let mut struct_rank_verified = false;
    let mut early_diagonal = None;

    if opts.btf != BtfMode::Off
        && n > 1
        && !skip_btf_mesh
        && matches!(
            opts.scaling,
            ScalingMode::Auto | ScalingMode::None | ScalingMode::Ruiz
        )
    {
        let t_btf0 = Instant::now();
        let find_blocks = || crate::ordering::btf::structural_split(mat, opts.btf);
        // BTF and the diagonal numerical certificate inspect the same
        // immutable input. On a sparse circuit they often cost about the
        // same. A reducible matrix keeps the structural plan and discards
        // the probe. No general numerical matching runs speculatively.
        let overlap = opts.btf == BtfMode::Auto
            && opts.scaling == ScalingMode::Auto
            && pool.num_threads() > 1
            && n >= 65536
            && (n.saturating_mul(3)..=n.saturating_mul(9).min(4_000_000)).contains(&nnz_a);
        let split = if overlap {
            let structural = OnceLock::new();
            let numerical = OnceLock::new();
            let workspace = std::sync::Mutex::new(&mut *mc64_ws);
            pool.parallel_for(2, |i| {
                if i == 0 {
                    let _ = structural.set(find_blocks());
                } else {
                    let probe = diagonal_probe(mat, &mut workspace.lock().unwrap(), 1);
                    let _ = numerical.set(probe);
                }
            });
            early_diagonal = numerical.into_inner();
            structural.into_inner().unwrap()?
        } else {
            find_blocks()?
        };
        struct_rank_verified = true;
        let btf_ms = t_btf0.elapsed().as_secs_f64() * 1e3;
        profile_btf(
            "btf_first",
            btf_ms,
            split.as_ref().map_or(0, |(_, b)| b.num_blocks),
        );
        if let Some((struct_matching, btf)) = split {
            drop(early_diagonal);
            let mc64_scaled = !matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz);
            return finalize_btf_klu_analysis(
                mat,
                equation_groups,
                opts,
                pool,
                mc64_ws,
                struct_matching,
                btf,
                mc64_scaled,
                t0,
            );
        }
        btf_already_checked_irreducible = true;
    }

    // 2. Preprocessing: MC64 maximum-product matching + dual scaling / Ruiz equilibration.
    let t_pre_start = Instant::now();
    let matching = if let Some(probe) = early_diagonal {
        finish_auto(mat, mc64_ws, Some(pool), pool.num_threads(), probe)?
    } else {
        preprocess_matrix_with_workspace_and_pool(mat, opts.scaling, mc64_ws, Some(pool))?
    };
    let t_mc64 = t_pre_start.elapsed().as_secs_f64() * 1e3;
    crate::symbolic::profile_log("mc64", &[("match_scale", t_mc64)]);
    if !matching.is_full_rank() {
        return Err(LuError::StructurallySingular {
            rank: matching.structural_rank,
            n,
        });
    }
    if n > 0
        && !struct_rank_verified
        && matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz)
    {
        let rank_chk = crate::ordering::btf::max_cardinality_matching(mat)?;
        if !rank_chk.is_full_rank() {
            return Err(LuError::StructurallySingular {
                rank: rank_chk.structural_rank,
                n,
            });
        }
    }

    let mc64_scaled = !matches!(opts.scaling, ScalingMode::None | ScalingMode::Ruiz);

    // 3. BTF decomposition for explicit `ScalingMode::Mc64 | Mc64ThenRuiz` when not yet checked.
    let skip_btf =
        opts.btf == BtfMode::Off || n <= 1 || btf_already_checked_irreducible || skip_btf_mesh;
    if !skip_btf {
        let t_btf0 = Instant::now();
        let split = matched_split(mat, &matching, opts.btf)?;
        let btf_ms = t_btf0.elapsed().as_secs_f64() * 1e3;
        profile_btf("btf", btf_ms, split.as_ref().map_or(0, |b| b.num_blocks));
        if let Some(btf) = split {
            return finalize_btf_klu_analysis(
                mat,
                equation_groups,
                opts,
                pool,
                mc64_ws,
                matching,
                btf,
                mc64_scaled,
                t0,
            );
        }
    }

    // 3. Single irreducible block: fill-reducing ordering on matched graph + symbolic analysis.
    let avg_deg = nnz_a as f64 / n.max(1) as f64;
    let t_ord0 = Instant::now();
    let mut envelope = None;
    let ord = compute_ordering_for_analysis(
        mat,
        Some(&matching.row_to_col),
        opts.ordering,
        pool.num_threads(),
        equation_groups,
        Some(pool),
        &mut envelope,
    );
    let ord_ms = t_ord0.elapsed().as_secs_f64() * 1e3;
    let t_sym0 = Instant::now();
    let sym = match envelope {
        Some(plan) => plan.assemble(mat, opts)?,
        None => analyze_symbolic(mat, Some(&matching), &ord.perm_c, opts)?,
    };
    let sym_ms = t_sym0.elapsed().as_secs_f64() * 1e3;

    let ordering_used = ord.strategy_used;
    let use_gp = sym.use_unsym_gp_fallback
        && (avg_deg < 8.0
            || sym.max_front_dim > 6144
            || sym.est_nnz_l.saturating_add(sym.est_nnz_u) > 200_000_000);
    let (plan, mf_perm_cache) = if use_gp {
        (
            HybridPlan::SparseGp {
                col_perm: ord.perm_c,
                ordering_used,
                symbolic: sym,
            },
            None,
        )
    } else {
        let (perm_r, perm_c) = compose_postorder_perms(Some(&matching), &sym.postorder_perm);
        let perm_map = UnsymPermMap::build_par(
            mat,
            &perm_r,
            &perm_c,
            &sym.snode_col_ptr,
            &sym.snode_row_ptr,
            &sym.snode_row_idx,
            pool,
        )?;
        (
            HybridPlan::Multifrontal {
                symbolic: sym,
                ordering_used,
            },
            Some((perm_r, perm_c, perm_map)),
        )
    };
    let analyze_ms = t0.elapsed().as_secs_f64() * 1e3;
    crate::symbolic::profile_log(
        "hybrid_mf",
        &[
            ("mc64", t_mc64),
            ("ordering", ord_ms),
            ("symbolic", sym_ms),
            ("perm_map_etc", analyze_ms - t_mc64 - ord_ms - sym_ms),
            ("total", analyze_ms),
        ],
    );

    Ok(HybridAnalysis {
        n,
        nnz_a,
        matching,
        plan,
        analyze_ms,
        ordering_used,
        mf_perm_cache,
        btf_pre_mf: Vec::new(),
        mc64_scaled,
    })
}

/// Factor `mat` according to the [`HybridAnalysis`] plan, dispatching seamlessly across
/// `klu_block` (with pre-analyzed multifrontal blocks), flagship AVX-512 `multifrontal`, and `gp_lu`.
pub fn hybrid_factor(
    mat: &CscMatrix,
    analysis: &HybridAnalysis,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<HybridFactors, LuError> {
    opts.validate()?;
    mat.validate()?;
    check_analysis(analysis, Some(mat))?;
    hybrid_factor_with_mixed_block(mat, analysis, opts, pool, false)
}

// HybridAnalysis exposes a replaceable plan and matching. Verify they
// still describe the cached scatter before entering the private fast path.
fn check_analysis(analysis: &HybridAnalysis, original: Option<&CscMatrix>) -> Result<(), LuError> {
    if original.is_some_and(|a| {
        a.n_cols != analysis.n || a.n_rows != analysis.n || a.nnz() != analysis.nnz_a
    }) {
        return Err(LuError::InvalidMatrix(
            "matrix does not match the hybrid analysis".into(),
        ));
    }
    if let (HybridPlan::BtfKlu { btf, plan }, Some(a)) = (&analysis.plan, original) {
        super::validate::btf(a, btf, plan)?;
    }
    if let HybridPlan::Multifrontal { symbolic: sym, .. } = &analysis.plan {
        super::validate::symbolic(sym)?;
        let matching = &analysis.matching;
        super::validate::matching(sym.n, matching)?;
        if let Some((pr, pc, map)) = &analysis.mf_perm_cache {
            if sym.n != analysis.n
                || map.nnz_a != analysis.nnz_a
                || pc != &sym.postorder_perm
                || pc
                    .iter()
                    .zip(pr)
                    .any(|(&c, &r)| matching.col_to_row[c] != r)
            {
                return Err(LuError::InvalidMatrix(
                    "matching differs from cached plan".into(),
                ));
            }
            super::validate::scatter(
                sym,
                map,
                original.map(|a| (a, pr.as_slice(), pc.as_slice())),
            )?;
        }
    }
    Ok(())
}

// Only the stateful solver can certify a mixed diagonal block against
// the full matrix and repeat the entire factorization in FP64 on failure.
pub(crate) fn hybrid_factor_with_mixed_block(
    mat: &CscMatrix,
    analysis: &HybridAnalysis,
    opts: &LuOptions,
    pool: &DagPool,
    mixed_block: bool,
) -> Result<HybridFactors, LuError> {
    let t0 = Instant::now();
    match &analysis.plan {
        HybridPlan::BtfKlu { btf, plan } => {
            let mut klu_ws = KluWorkspace::with_threads(pool.num_threads());
            klu_ws.preallocate_for_plan(plan, pool.num_threads());
            let pre_mf_blocks = &analysis.btf_pre_mf;
            let used_mixed = std::sync::atomic::AtomicBool::new(false);
            let block_factor =
                |pre: &PreAnalyzedMfBlock, block: &CscMatrix, o: &LuOptions, p: &DagPool| {
                    if mixed_block && pre.dim > analysis.n / 2 {
                        let result = super::fp32::factor_dominant_block(block, pre, o, p)?;
                        used_mixed.store(true, std::sync::atomic::Ordering::Relaxed);
                        Ok(Some(result))
                    } else {
                        factor_preanalyzed_mf_block(pre, &block.values, o, p)
                    }
                };
            let pre_hook = |block_mat: &CscMatrix, o: &LuOptions, p: &DagPool| {
                let addr = block_mat.col_ptr.as_ptr() as usize;
                if let Some(pre) = pre_mf_blocks.iter().find(|b| b.col_ptr_addr == addr) {
                    return block_factor(pre, block_mat, o, p);
                }
                let fp = block_pattern_fingerprint(block_mat);
                let vfp = block_values_fingerprint(&block_mat.values);
                if let Some(pre) = pre_mf_blocks.iter().find(|b| {
                    b.dim == block_mat.n_cols
                        && b.nnz == block_mat.nnz()
                        && b.fingerprint == fp
                        && b.val_fingerprint == vfp
                }) {
                    return block_factor(pre, block_mat, o, p);
                }
                // Different values passed on the same pattern (fresh cloned blocks): re-equilibrate cleanly.
                if pre_mf_blocks.iter().any(|b| {
                    b.dim == block_mat.n_cols && b.nnz == block_mat.nnz() && b.fingerprint == fp
                }) {
                    return klu_multifrontal_hook(block_mat, o, p);
                }
                Ok(None)
            };
            let mut factors = klu_factor_with_plan(
                plan,
                Some(&mat.values),
                Vec::new(),
                Vec::new(),
                opts,
                pool,
                Some(&pre_hook),
                &mut klu_ws,
            )?;
            if used_mixed.into_inner() {
                factors.stats.precision_used = crate::ActualPrecision::Fp32;
            }
            factors.stats.analyze_ms = analysis.analyze_ms;
            factors.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
            factors.stats.ordering_used = analysis.ordering_used;
            let mut solve_ws = KluSolveWorkspace::new();
            solve_ws.ensure_size(analysis.n, btf.max_block_size);
            Ok(HybridFactors::BtfKlu {
                factors,
                workspace: klu_ws,
                solve_ws,
            })
        }
        HybridPlan::Multifrontal {
            symbolic,
            ordering_used,
        } => {
            let mut workspace = FactorWorkspace::new();
            let mut factors = if let Some((perm_r, perm_c, perm_map)) = &analysis.mf_perm_cache {
                factor_multifrontal_core(
                    &mat.values,
                    symbolic,
                    perm_map,
                    perm_r.clone(),
                    perm_c.clone(),
                    analysis.matching.row_scale.clone(),
                    analysis.matching.col_scale.clone(),
                    opts,
                    analysis.mc64_scaled,
                    pool,
                    &mut workspace,
                    true,
                )?
            } else {
                factor_multifrontal_with_workspace(
                    mat,
                    symbolic,
                    Some(&analysis.matching),
                    opts,
                    pool,
                    &mut workspace,
                )?
            };
            factors.stats.analyze_ms = analysis.analyze_ms;
            factors.stats.ordering_used = *ordering_used;
            Ok(HybridFactors::Multifrontal { factors, workspace })
        }
        HybridPlan::SparseGp {
            col_perm,
            ordering_used,
            ..
        } => {
            let mut scaled_mat = mat.clone();
            apply_scaling_values(
                mat,
                &analysis.matching.row_scale,
                &analysis.matching.col_scale,
                &mut scaled_mat.values,
            )?;
            let mut gp_ws = GpWorkspace::with_capacity(analysis.n);
            let policy = GpPivotPolicy::configured(opts);
            let mut factors = GpFactors::default();
            gp_factor_into(
                &scaled_mat,
                Some(col_perm),
                opts,
                policy,
                &mut gp_ws,
                &mut factors,
            )?;
            let stats = LuStats {
                n: analysis.n,
                nnz_a: analysis.nnz_a,
                nnz_l: factors.nnz_l,
                nnz_u: factors.nnz_u,
                num_btf_blocks: 1,
                max_btf_block: analysis.n,
                num_singletons: usize::from(analysis.n == 1),
                num_supernodes: 0,
                delayed_pivots: 0,
                tiny_pivots: factors.tiny_pivots,
                analyze_ms: analysis.analyze_ms,
                factor_ms: t0.elapsed().as_secs_f64() * 1e3,
                solve_ms: 0.0,
                flops_factor: factors.flops,
                backward_err: 0.0,
                ir_iters: 0,
                ordering_used: *ordering_used,
                ..LuStats::default()
            };
            Ok(HybridFactors::SparseGp {
                factors,
                scaled_mat,
                row_scale: analysis.matching.row_scale.clone(),
                col_scale: analysis.matching.col_scale.clone(),
                workspace: gp_ws,
                stats,
            })
        }
    }
}

/// Fast zero-allocation numerical refactorization across ALL three hybrid engines.
pub fn hybrid_refactor_values(
    raw_values: &[f64],
    analysis: &HybridAnalysis,
    factors: &mut HybridFactors,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<(), LuError> {
    opts.validate()?;
    check_analysis(analysis, None)?;
    validate_finite_values(raw_values)?;
    hybrid_refactor_held_values(raw_values, analysis, factors, opts, pool, false)
}

// LuSolver keeps its analysis private and unchanged across values-only calls.
pub(crate) fn hybrid_refactor_held_values(
    raw_values: &[f64],
    analysis: &HybridAnalysis,
    factors: &mut HybridFactors,
    opts: &LuOptions,
    pool: &DagPool,
    private_plan: bool,
) -> Result<(), LuError> {
    let t0 = Instant::now();
    if raw_values.len() != analysis.nnz_a {
        return Err(LuError::DimensionMismatch(format!(
            "hybrid_refactor_values: values.len() = {} != analyzed nnz = {}",
            raw_values.len(),
            analysis.nnz_a
        )));
    }
    match (factors, &analysis.plan) {
        (
            HybridFactors::BtfKlu {
                factors: klu_fac,
                workspace: klu_ws,
                ..
            },
            HybridPlan::BtfKlu { plan, .. },
        ) => {
            // As on initial factorization, an unchanged private plan can
            // share the block values. Always rebuild the numeric factors.
            if private_plan
                && std::sync::Arc::ptr_eq(&klu_fac.extracted, &plan.extracted)
                && !plan.source_values.is_empty()
                && plan.source_values == raw_values
            {
                klu_fac.refactor_extracted(opts, pool, klu_ws)?;
            } else {
                klu_fac.refactor_values(raw_values, opts, pool, klu_ws)?;
            }
            klu_fac.stats.analyze_ms = analysis.analyze_ms;
            klu_fac.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
            Ok(())
        }
        (
            HybridFactors::Multifrontal {
                factors: mf_fac,
                workspace: mf_ws,
            },
            HybridPlan::Multifrontal {
                symbolic,
                ordering_used,
            },
        ) => {
            // Preserve `mf_fac` permutations and scales across errors so a failed refactor
            // (e.g., transient singular mutation) never leaves empty metadata behind.
            let (perm_r, perm_c) = if let Some((pr, pc, _)) = &analysis.mf_perm_cache {
                (pr.clone(), pc.clone())
            } else {
                (mf_fac.perm_r.clone(), mf_fac.perm_c.clone())
            };
            let row_scale = analysis.matching.row_scale.clone();
            let col_scale = analysis.matching.col_scale.clone();
            mf_ws.fronts = std::mem::take(&mut mf_fac.fronts);

            let mut next = if let Some((_, _, perm_map)) = &analysis.mf_perm_cache {
                factor_multifrontal_core(
                    raw_values,
                    symbolic,
                    perm_map,
                    perm_r,
                    perm_c,
                    row_scale,
                    col_scale,
                    opts,
                    analysis.mc64_scaled,
                    pool,
                    mf_ws,
                    true,
                )?
            } else {
                refactor_multifrontal_values(
                    raw_values, symbolic, perm_r, perm_c, row_scale, col_scale, opts, pool, mf_ws,
                )?
            };
            next.stats.analyze_ms = analysis.analyze_ms;
            next.stats.ordering_used = *ordering_used;
            *mf_fac = next;
            Ok(())
        }
        (
            HybridFactors::SparseGp {
                factors: gp_fac,
                scaled_mat,
                row_scale,
                col_scale,
                workspace: gp_ws,
                stats,
            },
            HybridPlan::SparseGp { .. },
        ) => {
            if scaled_mat.values.len() != raw_values.len() {
                return Err(LuError::DimensionMismatch(
                    "GP values do not match the stored pattern".into(),
                ));
            }
            scaled_mat.values.copy_from_slice(raw_values);
            apply_scaling_in_place(scaled_mat, row_scale, col_scale)?;
            let policy = GpPivotPolicy::configured(opts);
            refactor_with_policy(
                scaled_mat,
                gp_fac,
                opts,
                default_refactor_tol(opts),
                policy,
                gp_ws,
            )?;
            stats.nnz_l = gp_fac.nnz_l;
            stats.nnz_u = gp_fac.nnz_u;
            stats.tiny_pivots = gp_fac.tiny_pivots;
            stats.flops_factor = gp_fac.flops;
            stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
            Ok(())
        }
        _ => Err(LuError::InvalidOption(
            "HybridFactors variant does not match HybridAnalysis plan".into(),
        )),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_panel_peak_excludes_padding_and_rejects_nonfinite_values() {
        let pool = DagPool::new(2);
        let (cols, rows, ld) = (259, 13, 16);
        let mut a = vec![f64::NAN; ld * (cols - 1) + rows];
        for j in 0..cols {
            a[j * ld..j * ld + rows].fill(j as f64);
        }
        a[130 * ld + 7] = -512.;
        let mut b = Vec::with_capacity(rows * cols);
        for dispatch in [None, Some(ParDispatch::TopLevel(&pool))] {
            b.clear();
            let peak = copy_factor_columns(&a, ld, rows, cols, dispatch, &mut b).unwrap();
            assert_eq!(f64::from_bits(peak), 512.);
            for j in 0..cols {
                assert_eq!(&b[j * rows..(j + 1) * rows], &a[j * ld..j * ld + rows]);
            }
        }
        for bad in [f64::INFINITY, f64::NAN] {
            a[130 * ld + 7] = bad;
            b.clear();
            let peak = copy_factor_columns(
                &a,
                ld,
                rows,
                cols,
                Some(ParDispatch::TopLevel(&pool)),
                &mut b,
            )
            .unwrap();
            assert!(!f64::from_bits(peak).is_finite());
        }
    }

    /// Build a 2D unsymmetric convection-diffusion matrix (`nx x ny`, high Peclet `beta`).
    fn build_convection_diffusion_2d(nx: usize, ny: usize, beta: f64) -> CscMatrix {
        let n = nx * ny;
        let mut trip = TripletMatrix::with_capacity(n, n, 5 * n);
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                trip.push(idx, idx, 4.0 + 2.0 * beta);
                if ix > 0 {
                    trip.push(idx, idx - 1, -1.0 - 2.0 * beta);
                }
                if ix + 1 < nx {
                    trip.push(idx, idx + 1, -1.0 + 0.1 * beta);
                }
                if iy > 0 {
                    trip.push(idx, idx - nx, -1.0 - 1.5 * beta);
                }
                if iy + 1 < ny {
                    trip.push(idx, idx + nx, -1.0 + 0.2 * beta);
                }
            }
        }
        trip.to_csc().unwrap()
    }

    /// Build an adversarial delayed-pivot unsymmetric matrix where leaf supernodes have tiny
    /// diagonal blocks (`1e-10`) and huge (`100.0`) coupling to the root separator, forcing
    /// genuine delayed pivots up the elimination tree!
    fn build_delayed_pivot_stress(n: usize) -> CscMatrix {
        let mut trip = TripletMatrix::with_capacity(n, n, 6 * n);
        let root = n - 1;
        for i in 0..n {
            let diag = if i < root && i % 2 == 0 { 1e-10 } else { 5.0 };
            trip.push(i, i, diag);
            if i + 1 < root && i % 2 == 1 {
                trip.push(i, i + 1, 0.3);
                trip.push(i + 1, i, -0.4);
            }
            if i < root {
                let c = if i % 2 == 0 { 100.0 } else { 0.5 };
                trip.push(i, root, c);
                trip.push(root, i, -c * 1.1);
            }
            if i + 2 < root {
                trip.push(i, i + 2, -0.2);
                trip.push(i + 2, i, 0.25);
            }
        }
        trip.to_csc().unwrap()
    }

    fn deterministic_rhs(a: &CscMatrix) -> (Vec<f64>, Vec<f64>) {
        let n = a.n_cols;
        let x_true: Vec<f64> = (0..n)
            .map(|i| (0.7 * i as f64 + 1.0).sin() + 0.5 * (0.3 * i as f64).cos())
            .collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);
        (x_true, b)
    }

    #[test]
    fn multifrontal_convection_diffusion_1t_and_8t() {
        let a = build_convection_diffusion_2d(24, 24, 10.0);
        let (_, b) = deterministic_rhs(&a);
        let opts = LuOptions {
            btf: BtfMode::Off,
            ..LuOptions::default()
        };

        let pool1 = DagPool::new(1);
        let pool8 = DagPool::new(8);

        let an1 = hybrid_analyze(&a, &opts, &pool1).unwrap();
        let mut fac1 = hybrid_factor(&a, &an1, &opts, &pool1).unwrap();
        let mut x1 = vec![0.0; a.n_cols];
        fac1.solve_once_into(&b, &mut x1).unwrap();
        let berr1 = a.backward_error(&x1, &b);
        assert!(berr1 < 1e-13, "1T berr too large: {berr1:e}");

        let an8 = hybrid_analyze(&a, &opts, &pool8).unwrap();
        let mut fac8 = hybrid_factor(&a, &an8, &opts, &pool8).unwrap();
        let mut x8 = vec![0.0; a.n_cols];
        fac8.solve_once_into(&b, &mut x8).unwrap();
        let berr8 = a.backward_error(&x8, &b);
        assert!(berr8 < 1e-13, "8T berr too large: {berr8:e}");

        // Transpose solve check
        let at = a.transpose();
        let mut bt = vec![0.0; a.n_cols];
        let x_true: Vec<f64> = (0..a.n_cols).map(|i| (0.4 * i as f64).cos()).collect();
        at.spmv(&x_true, &mut bt);
        let mut xt = vec![0.0; a.n_cols];
        fac8.solve_transpose_once_into(&bt, &mut xt).unwrap();
        let berr_t = at.backward_error(&xt, &bt);
        assert!(berr_t < 1e-13, "transpose berr too large: {berr_t:e}");

        // Multi-RHS BLAS-3 solve check (nrhs = 5)
        let nrhs = 5;
        let n = a.n_cols;
        let mut b_multi = vec![0.0; n * nrhs];
        for r in 0..nrhs {
            let xr: Vec<f64> = (0..n)
                .map(|i| ((r + 1) as f64 * 0.23 * i as f64 + 0.5).sin())
                .collect();
            a.spmv(&xr, &mut b_multi[r * n..(r + 1) * n]);
        }
        let mut x_multi = vec![0.0; n * nrhs];
        fac8.solve_multi_rhs_once_into(&b_multi, &mut x_multi, nrhs)
            .unwrap();
        for r in 0..nrhs {
            let err = a.backward_error(&x_multi[r * n..(r + 1) * n], &b_multi[r * n..(r + 1) * n]);
            assert!(err < 1e-13, "multi-rhs col {r} berr={err:e}");
        }
    }

    #[test]
    fn multifrontal_delayed_pivots_and_refactor() {
        let a = build_delayed_pivot_stress(120);
        let (_, b) = deterministic_rhs(&a);
        // Disable scaling so tiny diagonals remain tiny and force genuine delayed pivots!
        let opts = LuOptions {
            scaling: crate::types::ScalingMode::None,
            btf: BtfMode::Off,
            pivot_tol: 0.25,
            supernode_relax: 1,
            ..LuOptions::default()
        };
        let pool = DagPool::new(4);
        let ord = compute_ordering_with_matching(&a, None, OrderingStrategy::Natural, 1);
        let sym = analyze_symbolic(&a, None, &ord.perm_c, &opts).unwrap();
        let mut ws = FactorWorkspace::new();
        let fac =
            factor_multifrontal_with_workspace(&a, &sym, None, &opts, &pool, &mut ws).unwrap();
        assert!(
            fac.stats.delayed_pivots > 0,
            "expected delayed pivots > 0 on adversarial stress matrix"
        );

        let mut x = vec![0.0; a.n_cols];
        let mut work = Vec::new();
        fac.solve_into(&b, &mut x, &mut work).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-12, "delayed-pivot solve berr={berr:e}");

        // Transpose check with delayed pivots (where front_rows != front_cols!)
        let at = a.transpose();
        let mut bt = vec![0.0; a.n_cols];
        let x_true: Vec<f64> = (0..a.n_cols)
            .map(|i| (0.9 * i as f64 + 0.3).sin())
            .collect();
        at.spmv(&x_true, &mut bt);
        let mut xt = vec![0.0; a.n_cols];
        fac.solve_transpose_into(&bt, &mut xt, &mut work).unwrap();
        let berr_t = at.backward_error(&xt, &bt);
        assert!(berr_t < 1e-12, "delayed-pivot transpose berr={berr_t:e}");

        // Zero-alloc refactor_values with mutated entries
        let mut a2 = a.clone();
        for (k, v) in a2.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.15 * ((k as f64) * 0.37).sin();
        }
        let (_, b2) = deterministic_rhs(&a2);
        let perm_r = fac.perm_r.clone();
        let perm_c = fac.perm_c.clone();
        let row_scale = fac.row_scale.clone();
        let col_scale = fac.col_scale.clone();
        ws.stash_factors(fac);
        let fac2 = refactor_multifrontal_values(
            &a2.values, &sym, perm_r, perm_c, row_scale, col_scale, &opts, &pool, &mut ws,
        )
        .unwrap();
        fac2.solve_into(&b2, &mut x, &mut work).unwrap();
        let berr2 = a2.backward_error(&x, &b2);
        assert!(berr2 < 1e-12, "refactor_values berr={berr2:e}");
    }

    #[test]
    fn multifrontal_zero_diagonal_with_mc64() {
        let n = 80;
        let mut trip = TripletMatrix::with_capacity(n, n, 4 * n);
        // Shifted tridiagonal with 100% zero diagonal!
        for i in 0..n {
            let shift = (i + 1) % n;
            trip.push(i, shift, 4.0 + 0.1 * (i as f64 % 5.0));
            trip.push(i, (i + 2) % n, -1.2);
            trip.push(i, (i + n - 1) % n, 0.7);
        }
        let a = trip.to_csc().unwrap();
        let (_, b) = deterministic_rhs(&a);
        let opts = LuOptions {
            btf: BtfMode::Off,
            ..LuOptions::default()
        };
        let pool = DagPool::new(4);
        let an = hybrid_analyze(&a, &opts, &pool).unwrap();
        let mut fac = hybrid_factor(&a, &an, &opts, &pool).unwrap();
        let mut x = vec![0.0; n];
        fac.solve_once_into(&b, &mut x).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "zero-diag MC64 multifrontal berr={berr:e}");
    }

    #[test]
    fn hybrid_btf_with_large_multifrontal_block() {
        // One 306x306 multifrontal block, 24 singletons and upper coupling.
        let b0 = build_convection_diffusion_2d(18, 17, 6.0); // 306x306 irreducible
        let n0 = b0.n_cols;
        let n_sing = 24;
        let n = n0 + n_sing;
        let mut trip = TripletMatrix::with_capacity(n, n, b0.nnz() + 4 * n_sing);
        for j in 0..n0 {
            for k in b0.col_ptr[j]..b0.col_ptr[j + 1] {
                trip.push(b0.row_idx[k], j, b0.values[k]);
            }
            // Five-point stencils of this size would route to sparse GP.
            trip.push((j + 2) % n0, j, -0.02);
            trip.push((j + n0 - 2) % n0, j, -0.02);
        }
        for s in 0..n_sing {
            let idx = n0 + s;
            trip.push(idx, idx, 3.0 + 0.1 * s as f64);
            // Upper-triangular coupling into block 0
            trip.push(s % n0, idx, -0.4);
            if s > 0 {
                trip.push(n0 + s - 1, idx, 0.25);
            }
        }
        let a = trip.to_csc().unwrap();
        let (_, b) = deterministic_rhs(&a);
        let opts = LuOptions {
            btf: BtfMode::Force,
            ..LuOptions::default()
        };
        let pool = DagPool::new(4);
        let an = hybrid_analyze(&a, &opts, &pool).unwrap();
        let mut fac = hybrid_factor(&a, &an, &opts, &pool).unwrap();
        assert!(matches!(fac, HybridFactors::BtfKlu { .. }));
        let mut x = vec![0.0; n];
        fac.solve_once_into(&b, &mut x).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "hybrid BTF+MF berr={berr:e}");

        // Refactor values across BTF + Multifrontal block
        let mut a2 = a.clone();
        for (k, v) in a2.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.08 * ((k as f64) * 0.19).cos();
        }
        let (_, b2) = deterministic_rhs(&a2);
        hybrid_refactor_values(&a2.values, &an, &mut fac, &opts, &pool).unwrap();
        fac.solve_once_into(&b2, &mut x).unwrap();
        let berr2 = a2.backward_error(&x, &b2);
        assert!(berr2 < 1e-13, "hybrid BTF+MF refactor berr={berr2:e}");
        let HybridFactors::BtfKlu { factors, .. } = &fac else {
            unreachable!()
        };
        assert!(
            factors
                .blocks
                .iter()
                .any(|b| matches!(b, crate::numeric::klu_block::BlockFactor::Multifrontal(_)))
        );

        let mut bad = a2.values.clone();
        bad[..a2.col_ptr[n0]].fill(0.);
        assert!(hybrid_refactor_values(&bad, &an, &mut fac, &opts, &pool).is_err());
        assert!(matches!(
            fac.solve_once_into(&b, &mut x),
            Err(LuError::NumericalBreakdown(_))
        ));
        assert!(matches!(
            fac.solve_transpose_once_into(&b, &mut x),
            Err(LuError::NumericalBreakdown(_))
        ));
        assert!(matches!(
            fac.solve_multi_rhs_once_into(&b.repeat(2), &mut vec![0.; 2 * n], 2),
            Err(LuError::NumericalBreakdown(_))
        ));
        hybrid_refactor_values(&a.values, &an, &mut fac, &opts, &pool).unwrap();
        fac.solve_once_into(&b, &mut x).unwrap();
        assert!(a.backward_error(&x, &b) < 1e-13);
    }

    #[test]
    fn multifrontal_first_factor_vs_refactor_profile() {
        let dir = std::path::Path::new("benches/matrices");
        if !dir.exists() {
            return;
        }
        let pool = DagPool::new(8);
        let opts = LuOptions::default();
        for name in ["circuit_4.mtx", "hvdc1.mtx", "wang4.mtx", "bayer04.mtx"] {
            let p = dir.join(name);
            if !p.exists() {
                continue;
            }
            let a = CscMatrix::from_mtx_file(&p).unwrap();
            let an = hybrid_analyze(&a, &opts, &pool).unwrap();
            let mut facs = Vec::new();
            for _ in 0..4 {
                let t = Instant::now();
                let f = hybrid_factor(&a, &an, &opts, &pool).unwrap();
                facs.push((t.elapsed().as_secs_f64() * 1e3, f));
            }
            let mut fac = facs.pop().unwrap().1;
            let times: Vec<String> = facs.iter().map(|(t, _)| format!("{t:.2}")).collect();
            let mut refs = Vec::new();
            for _ in 0..4 {
                let t = Instant::now();
                hybrid_refactor_values(&a.values, &an, &mut fac, &opts, &pool).unwrap();
                refs.push(format!("{:.2}", t.elapsed().as_secs_f64() * 1e3));
            }
            eprintln!(
                "[FIRST-FACTOR] {name:14} factor_ms(fresh x3)={times:?} refactor_ms(x4)={refs:?}"
            );
        }
    }

    #[test]
    fn multifrontal_real_suitesparse_smoke() {
        let dir = std::path::Path::new("benches/matrices");
        if !dir.exists() {
            return;
        }
        let cases = [
            "orsirr_1.mtx",
            "garon2.mtx",
            "FEM_3D_thermal1.mtx",
            "sinc12.mtx",
            "bayer04.mtx",
        ];
        let pool = DagPool::new(8);
        let opts = LuOptions::default();
        for name in cases {
            let p = dir.join(name);
            if !p.exists() {
                continue;
            }
            let a = CscMatrix::from_mtx_file(&p).unwrap();
            let (_, b) = deterministic_rhs(&a);
            let an = hybrid_analyze(&a, &opts, &pool).unwrap();
            let mut fac = hybrid_factor(&a, &an, &opts, &pool).unwrap();
            let fac_ms = fac.stats().factor_ms;
            let mut x = vec![0.0; a.n_cols];
            let ts = Instant::now();
            fac.solve_once_into(&b, &mut x).unwrap();
            let solve_ms = ts.elapsed().as_secs_f64() * 1e3;
            let berr = a.backward_error(&x, &b);

            let tr = Instant::now();
            hybrid_refactor_values(&a.values, &an, &mut fac, &opts, &pool).unwrap();
            let ref_ms = tr.elapsed().as_secs_f64() * 1e3;
            let mut x2 = vec![0.0; a.n_cols];
            fac.solve_once_into(&b, &mut x2).unwrap();
            let berr2 = a.backward_error(&x2, &b);

            let st = fac.stats();
            let engine = match &fac {
                HybridFactors::BtfKlu { .. } => "BTF-KLU",
                HybridFactors::Multifrontal { .. } => "MF-AVX512",
                HybridFactors::SparseGp { .. } => "GP-LU",
            };
            eprintln!(
                "[SMOKE] {name:20} engine={engine:9} n={:6} an={:6.2}ms fac={:6.2}ms ref={:6.2}ms slv={:5.2}ms del={:4} tiny={:3} berr={berr:.2e} ref_berr={berr2:.2e}",
                st.n, an.analyze_ms, fac_ms, ref_ms, solve_ms, st.delayed_pivots, st.tiny_pivots
            );
            assert!(
                berr < 1e-10 && berr2 < 1e-10,
                "{name} failed berr={berr:e} ref_berr={berr2:e}"
            );
        }
    }

    #[test]
    fn extend_add_reference() {
        // Bitwise scalar equivalence for add_contiguous_* across lengths 0..=129, 255..=257,
        // 511..=513, 4095..=4097, all 8 double-alignment offsets, and NaN sentinel padding.
        let sentinel = f64::from_bits(0x7FF8_0000_0000_DEAD);
        let mut lengths: Vec<usize> = (0..=129).collect();
        lengths.extend_from_slice(&[255, 256, 257, 511, 512, 513, 4095, 4096, 4097]);

        #[allow(unused_mut)]
        let mut levels = vec![SimdLevel::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                levels.push(SimdLevel::Avx2);
            }
            if is_x86_feature_detected!("avx512f") {
                levels.push(SimdLevel::Avx512);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            levels.push(SimdLevel::Neon);
        }

        let max_len = *lengths.iter().max().unwrap();
        let pad = 16usize;
        let mut src_buf = vec![0.0_f64; max_len + 2 * pad];
        let mut dst_init = vec![0.0_f64; max_len + 2 * pad];
        for i in 0..src_buf.len() {
            src_buf[i] = ((i as f64) * 0.371_23 - 13.5).sin() * 17.25;
            dst_init[i] = ((i as f64) * 0.619_11 + 4.25).cos() * 9.5;
        }

        for &len in &lengths {
            let offsets: &[usize] = if len <= 129 || len == 257 || len == 513 || len == 4097 {
                &[0, 1, 2, 3, 4, 5, 6, 7]
            } else {
                &[0, 3]
            };
            for &off in offsets {
                let mut dst_ref = vec![sentinel; len + 2 * pad];
                dst_ref[pad..pad + len].copy_from_slice(&dst_init[off..off + len]);
                unsafe {
                    add_contiguous_scalar(
                        dst_ref.as_mut_ptr().add(pad),
                        src_buf.as_ptr().add(off),
                        len,
                    );
                }

                for &lvl in &levels {
                    let mut dst_got = vec![sentinel; len + 2 * pad];
                    dst_got[pad..pad + len].copy_from_slice(&dst_init[off..off + len]);
                    match lvl {
                        #[cfg(target_arch = "x86_64")]
                        SimdLevel::Avx512 => unsafe {
                            add_contiguous_avx512(
                                dst_got.as_mut_ptr().add(pad),
                                src_buf.as_ptr().add(off),
                                len,
                            );
                        },
                        #[cfg(target_arch = "x86_64")]
                        SimdLevel::Avx2 => unsafe {
                            add_contiguous_avx2(
                                dst_got.as_mut_ptr().add(pad),
                                src_buf.as_ptr().add(off),
                                len,
                            );
                        },
                        #[cfg(target_arch = "aarch64")]
                        SimdLevel::Neon => unsafe {
                            add_contiguous_neon(
                                dst_got.as_mut_ptr().add(pad),
                                src_buf.as_ptr().add(off),
                                len,
                            );
                        },
                        _ => unsafe {
                            add_contiguous_scalar(
                                dst_got.as_mut_ptr().add(pad),
                                src_buf.as_ptr().add(off),
                                len,
                            );
                        },
                    }
                    // Verify sentinel padding untouched + exact bitwise equality on payload.
                    for i in 0..dst_got.len() {
                        assert_eq!(
                            dst_got[i].to_bits(),
                            dst_ref[i].to_bits(),
                            "mismatch at lvl={lvl:?} len={len} off={off} idx={i}"
                        );
                    }
                }
            }
        }

        // Exercise packed + unpacked + contiguous + gapped maps in both serial and 4T parallel.
        let pool = DagPool::new(4);
        let ld = 200usize;
        let n_p = 200usize;
        let m_cb = 135usize;
        let n_cb = 135usize;
        // Mixed map: 64 contiguous + 7 gapped + 64 contiguous
        let mut rel_map = Vec::with_capacity(m_cb);
        for k in 0..64 {
            rel_map.push(5 + k);
        }
        for k in 0..7 {
            rel_map.push(80 + k * 2);
        }
        for k in 0..64 {
            rel_map.push(110 + k);
        }
        assert_eq!(rel_map.len(), m_cb);

        let cb_packed: Vec<f64> = (0..m_cb * n_cb)
            .map(|k| ((k as f64) * 0.13 + 0.7).sin())
            .collect();
        let mut front_ref = vec![0.25_f64; ld * n_p];
        for j in 0..n_cb {
            let c_p = rel_map[j];
            for i in 0..m_cb {
                let r_p = rel_map[i];
                front_ref[c_p * ld + r_p] += cb_packed[j * m_cb + i];
            }
        }

        let mut front_par = vec![0.25_f64; ld * n_p];
        extend_add_rect_par(
            &mut front_par,
            ld,
            &cb_packed,
            m_cb,
            n_cb,
            &rel_map,
            Some(ParDispatch::TopLevel(&pool)),
        );
        for (a, b) in front_par.iter().zip(&front_ref) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Unpacked path with non-zero child_offset and child_ld > m_cb.
        let child_ld = m_cb + 19;
        let k_elim = 11usize;
        let child_offset = k_elim * child_ld + k_elim;
        let mut child_front = vec![sentinel; child_ld * (k_elim + n_cb + 3)];
        for j in 0..n_cb {
            for i in 0..m_cb {
                child_front[child_offset + j * child_ld + i] = cb_packed[j * m_cb + i];
            }
        }
        let mut front_unpacked = vec![0.25_f64; ld * n_p];
        extend_add_rect_unpacked_par(
            &mut front_unpacked,
            ld,
            &child_front,
            child_ld,
            child_offset,
            m_cb,
            n_cb,
            &rel_map,
            Some(ParDispatch::TopLevel(&pool)),
        );
        for (a, b) in front_unpacked.iter().zip(&front_ref) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
