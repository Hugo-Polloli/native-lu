//! Vectorized triangular solves, multi-RHS BLAS-3 solves, transpose solves (`A^T x = b`),
//! zero-allocation `SolveWorkspace`, classical FP64 iterative refinement, and Carson-Higham
//! right-preconditioned equilibrated DD-GMRES(m)-IR for general unsymmetric sparse LU (`PAQ = LU`).
//!
//! Supports all four `native-lu` factor engines through the [`LinearFactor`] trait and direct
//! typed entry points:
//! 1. Multifrontal supernodal FP64 factors (`LuFactors`: AVX-512 `TRSV`/`GEMV` for single RHS,
//!    blocked BLAS-3 `TRSM`/`GEMM` for multi-RHS `nrhs > 1`, and zero-refactor `U^T`/`L^T`
//!    transpose solves).
//! 2. Gilbert-Peierls sparse CSC factors (`GpFactors`: zero-indirection CSC forward/backward
//!    and transpose solves, plus contiguous row-major SIMD multi-RHS solves).
//! 3. KLU-style BTF block-upper-triangular factors (`KluBlockFactors`: reverse block loop for
//!    `A x = b`, forward block loop for `A^T x = b`, and blocked multi-RHS across singletons,
//!    dense blocks, sparse GP blocks, and multifrontal blocks).
//! 4. Opt-in mixed-precision FP32 multifrontal factors (`Fp32LuFactors` in `fp32.rs`).

use std::time::Instant;

use crate::kernel::dense_lu::{
    dgemv_n_sub, dgemv_n_sub_par, dgemv_t_sub, dtrsm_left_lower_unit, dtrsm_left_lower_unit_t,
    dtrsm_left_upper, dtrsm_left_upper_t, dtrsv_lower_unit, dtrsv_lower_unit_par,
    dtrsv_lower_unit_t, dtrsv_upper, dtrsv_upper_par, dtrsv_upper_t,
};
use crate::kernel::gemm_avx512::{dgemm_sub, dgemm_sub_tn};
use crate::matrix::CscMatrix;
use crate::numeric::gp_lu::GpFactors;
use crate::numeric::klu_block::{
    BlockFactor, DenseBlockRef, KluBlockFactors, LargeBlockFactor, solve_dense_col_major,
};
use crate::numeric::multifrontal::{HybridFactors, LuFactors, MultifrontalBlockFactor};
use crate::numeric::parallel_solve::{Buffers, Scratch, Values};
use crate::parallel::{DagPool, current_worker_id};
use crate::types::{LuError, LuOptions};

/// Default backward-error threshold above which stalled classical IR triggers GMRES-IR.
const DEFAULT_GMRES_TRIGGER_TOL: f64 = 1e-12;

// ============================================================================
// Reusable Zero-Allocation `SolveWorkspace`
// ============================================================================

/// Lazy Krylov workspace for right-preconditioned GMRES(`m`), allocated ONLY if GMRES-IR runs.
#[derive(Clone, Debug, Default)]
struct GmresWorkspace {
    m: usize,
    n: usize,
    /// Orthonormal Arnoldi basis `V = [v_0, ..., v_m]`, flat `(m + 1) * n`.
    v: Vec<f64>,
    /// Preconditioned basis `Z = [z_0, ..., z_{m-1}]`, flat `m * n`.
    z: Vec<f64>,
    /// Temporary matvec buffer `w = D * op(A) * z_j`.
    w: Vec<f64>,
    /// Upper Hessenberg matrix `H` of size `(m + 1) x m`, column-major.
    h: Vec<f64>,
    /// Row-tile dot products for parallel block orthogonalization.
    projections: Vec<f64>,
    /// Givens rotation cosines and sines.
    cs: Vec<f64>,
    sn: Vec<f64>,
    /// Rotated Arnoldi right-hand side `g` of length `m + 1`.
    g: Vec<f64>,
    /// Least-squares solution coefficients `y_ls` of length `m`.
    y_ls: Vec<f64>,
}

impl GmresWorkspace {
    fn ensure(&mut self, n: usize, m: usize) {
        let m = m.max(1);
        self.m = m;
        self.n = n;
        let v_need = (m + 1).saturating_mul(n);
        let z_need = m.saturating_mul(n);
        let h_need = (m + 1).saturating_mul(m);
        // Reserve the restart capacity without writing unused Krylov
        // columns. Most systems converge well before a full cycle.
        self.v.reserve_exact(v_need.saturating_sub(self.v.len()));
        self.z.reserve_exact(z_need.saturating_sub(self.z.len()));
        if self.v.len() < n {
            self.v.resize(n, 0.);
        }
        if self.w.len() < n {
            self.w.resize(n, 0.0);
        }
        if self.h.len() < h_need {
            self.h.resize(h_need, 0.0);
        }
        if self.cs.len() < m {
            self.cs.resize(m, 0.0);
        }
        if self.sn.len() < m {
            self.sn.resize(m, 0.0);
        }
        if self.g.len() < m + 1 {
            self.g.resize(m + 1, 0.0);
        }
        if self.y_ls.len() < m {
            self.y_ls.resize(m, 0.0);
        }
    }

    fn capacity_f64(&self) -> usize {
        self.v.capacity()
            + self.z.capacity()
            + self.w.capacity()
            + self.h.capacity()
            + self.projections.capacity()
            + self.cs.capacity()
            + self.sn.capacity()
            + self.g.capacity()
            + self.y_ls.capacity()
    }
}

/// Caller-owned reusable scratch workspace for **zero-allocation** repeated triangular solves,
/// multi-RHS batch solves, transpose solves, classical IR, DD-GMRES-IR, and FP32 solves.
#[derive(Clone, Debug, Default)]
pub struct SolveWorkspace {
    /// Row-indexed permuted solve vector (`len >= n`).
    pub y: Vec<f64>,
    /// Column-indexed permuted solve vector (`len >= n`, kept separate from `y` for unsymmetric pivoting).
    pub z: Vec<f64>,
    /// Frontal scratch buffer A (`len >= max_front`).
    pub front_a: Vec<f64>,
    /// Frontal scratch buffer B (`len >= max_front`).
    pub front_b: Vec<f64>,
    /// Matrix-vector product buffer `A * x` (`len >= n`).
    pub ax_buf: Vec<f64>,
    /// Residual / trial iterate buffer (`len >= n`).
    pub r_buf: Vec<f64>,
    /// Refinement step buffer `dx` (`len >= n`).
    pub dx_buf: Vec<f64>,
    /// Allocation-free `||A||_inf` row-sum accumulator (`len >= n`).
    pub row_sums: Vec<f64>,

    // BTF scratch buffers (kept disjoint from inner multifrontal/GP buffers)
    btf_rhs: Vec<f64>,
    btf_sol: Vec<f64>,
    btf_block_work: Vec<f64>,

    // Multi-RHS FP64 buffers
    batch_y: Vec<f64>,
    batch_z: Vec<f64>,
    batch_front_a: Vec<f64>,
    batch_front_b: Vec<f64>,
    batch_btf_rhs: Vec<f64>,
    batch_btf_sol: Vec<f64>,
    batch_block_a: Vec<f64>,
    batch_block_b: Vec<f64>,

    // FP32 solve scratch buffers (used by `crate::numeric::fp32`)
    pub(crate) y_f32: Vec<f32>,
    pub(crate) z_f32: Vec<f32>,
    pub(crate) front_f32_a: Vec<f32>,
    pub(crate) front_f32_b: Vec<f32>,
    pub(crate) batch_y_f32: Vec<f32>,
    pub(crate) batch_z_f32: Vec<f32>,
    pub(crate) batch_front_f32_a: Vec<f32>,
    pub(crate) batch_front_f32_b: Vec<f32>,
    pub(crate) rhs_scales: Vec<f64>,

    // Lazy DD-GMRES-IR fallback buffers
    r_lo: Vec<f64>,
    r_trial_hi: Vec<f64>,
    r_trial_lo: Vec<f64>,
    x_best: Vec<f64>,
    gmres: Option<GmresWorkspace>,

    // Two-level parallel solve per-worker scratch buffers
    par64: Scratch<f64>,
    pub(super) par32: Scratch<f32>,
}

impl SolveWorkspace {
    /// Create an empty workspace that grows lazily on first use.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size workspace for single-RHS solves of order `n` and max front size `max_front`.
    pub fn with_capacity(n: usize, max_front: usize) -> Self {
        let mut ws = Self::new();
        ws.ensure_single(n, max_front);
        ws
    }

    /// Pre-size workspace for iterative refinement of order `n` and max front size `max_front`.
    pub fn for_ir(n: usize, max_front: usize) -> Self {
        let mut ws = Self::new();
        ws.ensure_ir(n, max_front);
        ws
    }

    #[inline]
    pub fn ensure_single(&mut self, n: usize, max_front: usize) {
        if self.y.len() < n {
            self.y.resize(n, 0.0);
        }
        if self.z.len() < n {
            self.z.resize(n, 0.0);
        }
        if self.front_a.len() < max_front {
            self.front_a.resize(max_front, 0.0);
        }
        if self.front_b.len() < max_front {
            self.front_b.resize(max_front, 0.0);
        }
    }

    #[inline]
    pub fn ensure_ir(&mut self, n: usize, max_front: usize) {
        self.ensure_single(n, max_front);
        if self.ax_buf.len() < n {
            self.ax_buf.resize(n, 0.0);
        }
        if self.r_buf.len() < n {
            self.r_buf.resize(n, 0.0);
        }
        if self.dx_buf.len() < n {
            self.dx_buf.resize(n, 0.0);
        }
        if self.row_sums.len() < n {
            self.row_sums.resize(n, 0.0);
        }
    }

    #[inline]
    pub fn ensure_batch(&mut self, n: usize, max_front: usize, nrhs: usize) {
        let nn = n.saturating_mul(nrhs);
        let fn_need = max_front.saturating_mul(nrhs);
        if self.batch_y.len() < nn {
            self.batch_y.resize(nn, 0.0);
        }
        if self.batch_z.len() < nn {
            self.batch_z.resize(nn, 0.0);
        }
        if self.batch_front_a.len() < fn_need {
            self.batch_front_a.resize(fn_need, 0.0);
        }
        if self.batch_front_b.len() < fn_need {
            self.batch_front_b.resize(fn_need, 0.0);
        }
    }

    #[inline]
    fn ensure_btf_single(&mut self, n: usize, max_block: usize) {
        if self.btf_rhs.len() < n {
            self.btf_rhs.resize(n, 0.0);
        }
        if self.btf_sol.len() < n {
            self.btf_sol.resize(n, 0.0);
        }
        // `LuFactors::solve_into` needs `2*dim + max_front_m + max_front_n <= 4*max_block`;
        // pre-sizing to `4 * max_block` guarantees zero per-block allocations during GMRES-IR.
        let need_work = max_block.saturating_mul(4);
        if self.btf_block_work.len() < need_work {
            self.btf_block_work.resize(need_work, 0.0);
        }
    }

    #[inline]
    fn ensure_btf_batch(&mut self, n: usize, max_block: usize, nrhs: usize) {
        let nn = n.saturating_mul(nrhs);
        let bn = max_block.saturating_mul(nrhs);
        if self.batch_btf_rhs.len() < nn {
            self.batch_btf_rhs.resize(nn, 0.0);
        }
        if self.batch_btf_sol.len() < nn {
            self.batch_btf_sol.resize(nn, 0.0);
        }
        if self.batch_block_a.len() < bn {
            self.batch_block_a.resize(bn, 0.0);
        }
        if self.batch_block_b.len() < bn {
            self.batch_block_b.resize(bn, 0.0);
        }
        if self.btf_block_work.len() < max_block {
            self.btf_block_work.resize(max_block, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_fp32_single(&mut self, n: usize, max_front: usize) {
        if self.y.len() < n {
            self.y.resize(n, 0.0);
        }
        if self.y_f32.len() < n {
            self.y_f32.resize(n, 0.0);
        }
        if self.z_f32.len() < n {
            self.z_f32.resize(n, 0.0);
        }
        if self.front_f32_a.len() < max_front {
            self.front_f32_a.resize(max_front, 0.0);
        }
        if self.front_f32_b.len() < max_front {
            self.front_f32_b.resize(max_front, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_fp32_batch(&mut self, n: usize, max_front: usize, nrhs: usize) {
        if self.y.len() < n {
            self.y.resize(n, 0.0);
        }
        if self.rhs_scales.len() < nrhs {
            self.rhs_scales.resize(nrhs, 0.0);
        }
        let nn = n.saturating_mul(nrhs);
        let fn_need = max_front.saturating_mul(nrhs);
        if self.batch_y_f32.len() < nn {
            self.batch_y_f32.resize(nn, 0.0);
        }
        if self.batch_z_f32.len() < nn {
            self.batch_z_f32.resize(nn, 0.0);
        }
        if self.batch_front_f32_a.len() < fn_need {
            self.batch_front_f32_a.resize(fn_need, 0.0);
        }
        if self.batch_front_f32_b.len() < fn_need {
            self.batch_front_f32_b.resize(fn_need, 0.0);
        }
    }

    #[inline]
    fn ensure_gmres(&mut self, n: usize, restart: usize, use_dd: bool) {
        if self.r_trial_hi.len() < n {
            self.r_trial_hi.resize(n, 0.0);
        }
        if self.x_best.len() < n {
            self.x_best.resize(n, 0.0);
        }
        if use_dd {
            if self.r_lo.len() < n {
                self.r_lo.resize(n, 0.0);
            }
            if self.r_trial_lo.len() < n {
                self.r_trial_lo.resize(n, 0.0);
            }
        }
        let gws = self.gmres.get_or_insert_with(GmresWorkspace::default);
        gws.ensure(n, restart);
    }

    /// Total heap memory currently retained by this workspace in bytes.
    pub fn memory_bytes(&self) -> usize {
        let f64_cap = self.y.capacity()
            + self.z.capacity()
            + self.front_a.capacity()
            + self.front_b.capacity()
            + self.ax_buf.capacity()
            + self.r_buf.capacity()
            + self.dx_buf.capacity()
            + self.row_sums.capacity()
            + self.btf_rhs.capacity()
            + self.btf_sol.capacity()
            + self.btf_block_work.capacity()
            + self.batch_y.capacity()
            + self.batch_z.capacity()
            + self.batch_front_a.capacity()
            + self.batch_front_b.capacity()
            + self.batch_btf_rhs.capacity()
            + self.batch_btf_sol.capacity()
            + self.batch_block_a.capacity()
            + self.batch_block_b.capacity()
            + self.rhs_scales.capacity()
            + self.r_lo.capacity()
            + self.r_trial_hi.capacity()
            + self.r_trial_lo.capacity()
            + self.x_best.capacity()
            + self.par64.capacity()
            + self.gmres.as_ref().map_or(0, GmresWorkspace::capacity_f64);
        let f32_cap = self.y_f32.capacity()
            + self.z_f32.capacity()
            + self.front_f32_a.capacity()
            + self.front_f32_b.capacity()
            + self.batch_y_f32.capacity()
            + self.batch_z_f32.capacity()
            + self.batch_front_f32_a.capacity()
            + self.batch_front_f32_b.capacity()
            + self.par32.capacity();
        f64_cap * std::mem::size_of::<f64>() + f32_cap * std::mem::size_of::<f32>()
    }
}

// ============================================================================
// Unified `LinearFactor` Trait
// ============================================================================

/// Common interface implemented by all `native-lu` factor engines (`LuFactors`, `GpFactors`,
/// `KluBlockFactors`, `Fp32LuFactors`, and `ScaledGpFactors`) for generic solves and IR/GMRES-IR.
pub trait LinearFactor {
    /// Square matrix dimension `n`.
    fn dim(&self) -> usize;
    /// Row equilibration scaling `D_r` in original coordinates (empty = identity).
    fn row_scale(&self) -> &[f64];
    /// Column equilibration scaling `D_c` in original coordinates (empty = identity).
    fn col_scale(&self) -> &[f64];
    /// Single-RHS direct triangular solve `M x = b` (or `M x = D_r^{-1} b` when `!apply_row_scale`).
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError>;
    /// Single-RHS direct transpose solve `M^T x = b` (or `M^T x = D_c^{-1} b` when `!apply_col_scale`).
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError>;
    /// Single-RHS direct solve `M x = b` optionally using `pool` for parallel execution.
    fn solve_once_par_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        _pool: Option<&DagPool>,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        self.solve_once_ws(b, x, apply_row_scale, ws)
    }
    /// Single-RHS direct transpose solve `M^T x = b` optionally using `pool` for parallel execution.
    fn solve_transpose_once_par_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        _pool: Option<&DagPool>,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        self.solve_transpose_once_ws(b, x, apply_col_scale, ws)
    }
    /// Multi-RHS direct solve `M X = B` (`nrhs` column-major columns of length `n`).
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError>;
}

/// Thin wrapper pairing a standalone [`GpFactors`] with external `(D_r, D_c)` scaling vectors
/// (for direct Gilbert-Peierls solves on MC64/Ruiz-equilibrated matrices without BTF).
#[derive(Clone, Copy, Debug)]
pub struct ScaledGpFactors<'a> {
    pub factors: &'a GpFactors,
    pub row_scale: &'a [f64],
    pub col_scale: &'a [f64],
}

/// Validate that every entry in a right-hand-side slice is finite (rejecting `NaN`, `+Inf`, `-Inf`).
#[inline]
pub(crate) fn check_rhs_finite(b: &[f64]) -> Result<(), LuError> {
    for (idx, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(LuError::InvalidMatrix(format!(
                "non-finite RHS entry {v} at index {idx}"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// 1. Multifrontal Supernodal FP64 Triangular Solves (`LuFactors`)
// ============================================================================

#[inline]
fn multifrontal_max_front(factors: &LuFactors) -> usize {
    let cached = factors.max_front_m.max(factors.max_front_n);
    if cached > 0 {
        cached
    } else {
        factors
            .fronts
            .iter()
            .map(|f| f.m_f.max(f.n_f))
            .max()
            .unwrap_or(0)
    }
}

/// Single-RHS multifrontal solve `M x = b` (applying `D_r`, `P`, `L^{-1}`, `U^{-1}`, `Q`, `D_c`).
///
/// When `apply_row_scale == false`, skips the initial `D_r` multiplication so equilibrated
/// GMRES-IR computes `M^{-1} (D_r^{-1} v)` without dividing by potentially tiny `D_r[i]`.
pub fn solve_multifrontal_once_ws(
    factors: &LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multifrontal_once_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = multifrontal_max_front(factors);
    ws.ensure_single(n, max_f);

    // 1. Apply row scaling D_r and row permutation perm_r: y[i] = d_r[perm_r[i]] * b[perm_r[i]]
    let use_rs = apply_row_scale && factors.row_scale.len() == n;
    if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            ws.y[i] = factors.row_scale[orig] * b[orig];
        }
    } else {
        for i in 0..n {
            ws.y[i] = b[factors.perm_r[i]];
        }
    }

    // 2. Forward substitution L * y = y (bottom-up postorder, row-indexed `ws.y`)
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        if k == 1 {
            // Zero-overhead 1x1 fast path (L11 = [1.0])
            let y0 = ws.y[f.front_rows[0]];
            if m2 > 0 && y0 != 0.0 {
                let l21 = &f.lu_panel[1..m_f];
                for i in 0..m2 {
                    ws.y[f.front_rows[1 + i]] -= l21[i] * y0;
                }
            }
            continue;
        }
        if k == 2 {
            // Unrolled 2x2 fast path
            let y0 = ws.y[f.front_rows[0]];
            let y1 = ws.y[f.front_rows[1]] - f.lu_panel[1] * y0;
            ws.y[f.front_rows[1]] = y1;
            if m2 > 0 {
                let c0 = &f.lu_panel[2..m_f];
                let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                for i in 0..m2 {
                    ws.y[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                }
            }
            continue;
        }

        let y1 = &mut ws.front_a[..k];
        for r in 0..k {
            y1[r] = ws.y[f.front_rows[r]];
        }
        // A sparse right-hand side (including an inverse-column
        // probe) often reaches very few fronts on the upward pass.
        if y1.iter().all(|&v| v == 0.) {
            continue;
        }
        dtrsv_lower_unit(k, &f.lu_panel, m_f, y1);
        for r in 0..k {
            ws.y[f.front_rows[r]] = y1[r];
        }

        if m2 > 0 {
            let upd = &mut ws.front_b[..m2];
            upd.fill(0.0);
            dgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
            for i in 0..m2 {
                ws.y[f.front_rows[k + i]] += upd[i];
            }
        }
    }

    // 3. Backward substitution U * z = y (top-down reverse postorder, col-indexed `ws.z`)
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        if k == 1 {
            let mut w0 = ws.y[f.front_rows[0]];
            for j in 0..n2 {
                w0 -= f.u12[j] * ws.z[f.front_cols[1 + j]];
            }
            ws.z[f.front_cols[0]] = w0 / f.lu_panel[0];
            continue;
        }
        if k == 2 {
            let mut w0 = ws.y[f.front_rows[0]];
            let mut w1 = ws.y[f.front_rows[1]];
            for j in 0..n2 {
                let zj = ws.z[f.front_cols[2 + j]];
                w0 -= f.u12[2 * j] * zj;
                w1 -= f.u12[2 * j + 1] * zj;
            }
            let z1 = w1 / f.lu_panel[m_f + 1];
            let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
            ws.z[f.front_cols[0]] = z0;
            ws.z[f.front_cols[1]] = z1;
            continue;
        }

        let w1 = &mut ws.front_a[..k];
        for r in 0..k {
            w1[r] = ws.y[f.front_rows[r]];
        }

        if n2 > 0 {
            let z2 = &mut ws.front_b[..n2];
            for j in 0..n2 {
                z2[j] = ws.z[f.front_cols[k + j]];
            }
            dgemv_n_sub(k, n2, &f.u12, k, z2, w1);
        }

        dtrsv_upper(k, &f.lu_panel, m_f, w1);
        for r in 0..k {
            ws.z[f.front_cols[r]] = w1[r];
        }
    }

    // 4. Unpermute via perm_c and apply column scaling D_c: x[perm_c[j]] = d_c[perm_c[j]] * z[j]
    let use_cs = factors.col_scale.len() == n;
    if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            x[orig] = factors.col_scale[orig] * ws.z[j];
        }
    } else {
        for j in 0..n {
            x[factors.perm_c[j]] = ws.z[j];
        }
    }

    Ok(())
}

/// Two-level parallel single-RHS multifrontal solve `M x = b` using `DagPool`:
/// - Phase F1: independent leaf subtrees run in parallel writing disjoint rows of `ws.y`
///   directly and accumulating ancestor top-tree updates into thread-private scratch.
/// - Phase F2: top-tree fronts run bottom-up with intra-front parallel TRSV + GEMV.
/// - Phase B1: top-tree fronts run top-down with intra-front parallel GEMV + TRSV.
/// - Phase B2: independent leaf subtrees run top-down in parallel writing disjoint `ws.z`.
pub fn solve_multifrontal_once_par_ws(
    factors: &LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    pool: &DagPool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    if pool.num_threads() <= 1 {
        return solve_multifrontal_once_ws(factors, b, x, apply_row_scale, ws);
    }
    let Some(sched) = factors.solve_sched.as_ref() else {
        return solve_multifrontal_once_ws(factors, b, x, apply_row_scale, ws);
    };

    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multifrontal_once_par_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = multifrontal_max_front(factors);
    let n_threads = pool.num_threads();
    sched.check_shape(n, factors.fronts.len())?;
    let num_p = sched.p_orig_row.len();
    ws.ensure_single(n, max_f);

    // 1. Apply row scaling D_r and row permutation perm_r into `ws.y`
    let use_rs = apply_row_scale && factors.row_scale.len() == n;
    if n >= 262_144 {
        let perm = &factors.perm_r;
        let scale = &factors.row_scale;
        crate::parallel::for_chunks_mut(
            pool,
            &mut ws.y[..n],
            n.div_ceil(n_threads).max(4096),
            |i0, dst| {
                for (v, &orig) in dst.iter_mut().zip(&perm[i0..]) {
                    *v = if use_rs {
                        scale[orig] * b[orig]
                    } else {
                        b[orig]
                    };
                }
            },
        );
    } else if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            ws.y[i] = factors.row_scale[orig] * b[orig];
        }
    } else {
        for i in 0..n {
            ws.y[i] = b[factors.perm_r[i]];
        }
    }

    // 2. Phase F1: Parallel independent leaf subtrees (forward L solve)
    if !sched.leaf_ranges.is_empty() {
        ws.par64.prepare(n_threads, num_p, max_f);
        ws.par64.clear(n_threads, num_p);

        let yp = Values::double(&mut ws.y[..n]);
        let scratch = &ws.par64;
        let fronts = &factors.fronts;
        let leaf_ranges = &sched.leaf_ranges;
        let p_row_id = &sched.p_row_id;

        pool.parallel_for_weighted(&sched.leaf_weights, |leaf_idx| {
            let tid = current_worker_id().min(n_threads - 1);
            let (lo, hi) = leaf_ranges[leaf_idx];
            let mut slot = scratch.worker(tid);
            let Buffers {
                a: my_fa,
                b: my_fb,
                acc: my_p_acc,
            } = &mut *slot;

            for f in &fronts[lo..hi] {
                let k = f.k_elim;
                if k == 0 {
                    continue;
                }
                let m_f = f.m_f;
                let m2 = m_f - k;

                if k == 1 {
                    let y0 = yp.read(f.front_rows[0]);
                    if m2 > 0 && y0 != 0.0 {
                        let l21 = &f.lu_panel[1..m_f];
                        for i in 0..m2 {
                            let r = f.front_rows[1 + i];
                            let delta = -(l21[i] * y0);
                            let pid = p_row_id[r];
                            if pid == u32::MAX {
                                yp.add(r, delta);
                            } else {
                                my_p_acc[pid as usize] += delta;
                            }
                        }
                    }
                    continue;
                }
                if k == 2 {
                    let y0 = yp.read(f.front_rows[0]);
                    let y1 = yp.read(f.front_rows[1]) - f.lu_panel[1] * y0;
                    yp.write(f.front_rows[1], y1);
                    if m2 > 0 {
                        let c0 = &f.lu_panel[2..m_f];
                        let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                        for i in 0..m2 {
                            let r = f.front_rows[2 + i];
                            let delta = -(c0[i] * y0 + c1[i] * y1);
                            let pid = p_row_id[r];
                            if pid == u32::MAX {
                                yp.add(r, delta);
                            } else {
                                my_p_acc[pid as usize] += delta;
                            }
                        }
                    }
                    continue;
                }

                let y1 = &mut my_fa[..k];
                for r in 0..k {
                    y1[r] = yp.read(f.front_rows[r]);
                }
                dtrsv_lower_unit(k, &f.lu_panel, m_f, y1);
                for r in 0..k {
                    yp.write(f.front_rows[r], y1[r]);
                }

                if m2 > 0 {
                    let upd = &mut my_fb[..m2];
                    upd.fill(0.0);
                    dgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
                    for i in 0..m2 {
                        let r = f.front_rows[k + i];
                        let pid = p_row_id[r];
                        if pid == u32::MAX {
                            yp.add(r, upd[i]);
                        } else {
                            my_p_acc[pid as usize] += upd[i];
                        }
                    }
                }
            }
        });

        // Reduce thread-private top-tree updates into `ws.y`
        for t in 0..n_threads {
            let acc = &ws.par64.local(t).acc[..num_p];
            for pid in 0..num_p {
                let v = acc[pid];
                if v != 0.0 {
                    ws.y[sched.p_orig_row[pid]] += v;
                }
            }
        }
    }

    // 3. Phase F2: Top-tree forward substitution with depth-level parallel waves + intra-front BLAS-2
    if !sched.top_levels.is_empty() {
        ws.par64.prepare(n_threads, num_p, max_f);
        let p_row_id = &sched.p_row_id;
        for d in (0..sched.top_levels.len()).rev() {
            let level = &sched.top_levels[d];
            if level.is_empty() {
                continue;
            }
            let weights = &sched.top_level_weights[d];
            let level_work: f64 = weights.iter().sum();
            let prefix_d = sched.p_row_prefix[d];

            if level.len() >= 2 && level_work >= 131_072.0 {
                if prefix_d > 0 {
                    ws.par64.clear(n_threads, prefix_d);
                }
                let yp = Values::double(&mut ws.y[..n]);
                let scratch = &ws.par64;
                let fronts = &factors.fronts;

                pool.parallel_for_weighted(weights, |li| {
                    let s = level[li];
                    let f = &fronts[s];
                    let k = f.k_elim;
                    if k == 0 {
                        return;
                    }
                    let m_f = f.m_f;
                    let m2 = m_f - k;
                    let tid = current_worker_id().min(n_threads - 1);
                    let mut slot = scratch.worker(tid);
                    let Buffers {
                        a: my_fa,
                        b: my_fb,
                        acc: my_p_acc,
                    } = &mut *slot;

                    let y1 = &mut my_fa[..k];
                    for r in 0..k {
                        y1[r] = yp.read(f.front_rows[r]);
                    }
                    dtrsv_lower_unit(k, &f.lu_panel, m_f, y1);
                    for r in 0..k {
                        yp.write(f.front_rows[r], y1[r]);
                    }
                    if m2 > 0 {
                        let upd = &mut my_fb[..m2];
                        upd.fill(0.0);
                        dgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
                        for i in 0..m2 {
                            let pid = p_row_id[f.front_rows[k + i]] as usize;
                            my_p_acc[pid] += upd[i];
                        }
                    }
                });

                if prefix_d > 0 {
                    for t in 0..n_threads {
                        let acc = &ws.par64.local(t).acc[..prefix_d];
                        for pid in 0..prefix_d {
                            let v = acc[pid];
                            if v != 0.0 {
                                ws.y[sched.p_orig_row[pid]] += v;
                            }
                        }
                    }
                }
            } else {
                for &s in level {
                    let f = &factors.fronts[s];
                    let k = f.k_elim;
                    if k == 0 {
                        continue;
                    }
                    let m_f = f.m_f;
                    let m2 = m_f - k;
                    if k == 1 {
                        let y0 = ws.y[f.front_rows[0]];
                        if m2 > 0 && y0 != 0.0 {
                            let l21 = &f.lu_panel[1..m_f];
                            for i in 0..m2 {
                                ws.y[f.front_rows[1 + i]] -= l21[i] * y0;
                            }
                        }
                        continue;
                    }
                    if k == 2 {
                        let y0 = ws.y[f.front_rows[0]];
                        let y1 = ws.y[f.front_rows[1]] - f.lu_panel[1] * y0;
                        ws.y[f.front_rows[1]] = y1;
                        if m2 > 0 {
                            let c0 = &f.lu_panel[2..m_f];
                            let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                            for i in 0..m2 {
                                ws.y[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                            }
                        }
                        continue;
                    }
                    let y1 = &mut ws.front_a[..k];
                    for r in 0..k {
                        y1[r] = ws.y[f.front_rows[r]];
                    }
                    dtrsv_lower_unit_par(k, &f.lu_panel, m_f, y1, pool);
                    for r in 0..k {
                        ws.y[f.front_rows[r]] = y1[r];
                    }
                    if m2 > 0 {
                        let upd = &mut ws.front_b[..m2];
                        upd.fill(0.0);
                        dgemv_n_sub_par(m2, k, &f.lu_panel[k..], m_f, y1, upd, pool);
                        for i in 0..m2 {
                            ws.y[f.front_rows[k + i]] += upd[i];
                        }
                    }
                }
            }
        }
    } else {
        for &s in &sched.top_nodes {
            let f = &factors.fronts[s];
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m_f = f.m_f;
            let m2 = m_f - k;

            if k == 1 {
                let y0 = ws.y[f.front_rows[0]];
                if m2 > 0 && y0 != 0.0 {
                    let l21 = &f.lu_panel[1..m_f];
                    for i in 0..m2 {
                        ws.y[f.front_rows[1 + i]] -= l21[i] * y0;
                    }
                }
                continue;
            }
            if k == 2 {
                let y0 = ws.y[f.front_rows[0]];
                let y1 = ws.y[f.front_rows[1]] - f.lu_panel[1] * y0;
                ws.y[f.front_rows[1]] = y1;
                if m2 > 0 {
                    let c0 = &f.lu_panel[2..m_f];
                    let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                    for i in 0..m2 {
                        ws.y[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                    }
                }
                continue;
            }

            let y1 = &mut ws.front_a[..k];
            for r in 0..k {
                y1[r] = ws.y[f.front_rows[r]];
            }
            dtrsv_lower_unit_par(k, &f.lu_panel, m_f, y1, pool);
            for r in 0..k {
                ws.y[f.front_rows[r]] = y1[r];
            }

            if m2 > 0 {
                let upd = &mut ws.front_b[..m2];
                upd.fill(0.0);
                dgemv_n_sub_par(m2, k, &f.lu_panel[k..], m_f, y1, upd, pool);
                for i in 0..m2 {
                    ws.y[f.front_rows[k + i]] += upd[i];
                }
            }
        }
    }

    // 4. Phase B1: Top-tree backward substitution with depth-level parallel waves (zero reduction!)
    if !sched.top_levels.is_empty() {
        for d in 0..sched.top_levels.len() {
            let level = &sched.top_levels[d];
            if level.is_empty() {
                continue;
            }
            let weights = &sched.top_level_weights[d];
            let level_work: f64 = weights.iter().sum();

            if level.len() >= 2 && level_work >= 131_072.0 {
                let y = &ws.y[..n];
                let zp = Values::double(&mut ws.z[..n]);
                let scratch = &ws.par64;
                let fronts = &factors.fronts;

                pool.parallel_for_weighted(weights, |li| {
                    let s = level[li];
                    let f = &fronts[s];
                    let k = f.k_elim;
                    if k == 0 {
                        return;
                    }
                    let m_f = f.m_f;
                    let n2 = f.n_f - k;
                    let tid = current_worker_id().min(n_threads - 1);
                    let mut slot = scratch.worker(tid);
                    let Buffers {
                        a: my_fa, b: my_fb, ..
                    } = &mut *slot;

                    let w1 = &mut my_fa[..k];
                    for r in 0..k {
                        w1[r] = y[f.front_rows[r]];
                    }
                    if n2 > 0 {
                        let z2 = &mut my_fb[..n2];
                        for j in 0..n2 {
                            z2[j] = zp.read(f.front_cols[k + j]);
                        }
                        dgemv_n_sub(k, n2, &f.u12, k, z2, w1);
                    }
                    dtrsv_upper(k, &f.lu_panel, m_f, w1);
                    for r in 0..k {
                        zp.write(f.front_cols[r], w1[r]);
                    }
                });
            } else {
                for &s in level {
                    let f = &factors.fronts[s];
                    let k = f.k_elim;
                    if k == 0 {
                        continue;
                    }
                    let m_f = f.m_f;
                    let n2 = f.n_f - k;
                    if k == 1 {
                        let mut w0 = ws.y[f.front_rows[0]];
                        for j in 0..n2 {
                            w0 -= f.u12[j] * ws.z[f.front_cols[1 + j]];
                        }
                        ws.z[f.front_cols[0]] = w0 / f.lu_panel[0];
                        continue;
                    }
                    if k == 2 {
                        let mut w0 = ws.y[f.front_rows[0]];
                        let mut w1 = ws.y[f.front_rows[1]];
                        for j in 0..n2 {
                            let zj = ws.z[f.front_cols[2 + j]];
                            w0 -= f.u12[2 * j] * zj;
                            w1 -= f.u12[2 * j + 1] * zj;
                        }
                        let z1 = w1 / f.lu_panel[m_f + 1];
                        let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
                        ws.z[f.front_cols[0]] = z0;
                        ws.z[f.front_cols[1]] = z1;
                        continue;
                    }
                    let w1 = &mut ws.front_a[..k];
                    for r in 0..k {
                        w1[r] = ws.y[f.front_rows[r]];
                    }
                    if n2 > 0 {
                        let z2 = &mut ws.front_b[..n2];
                        for j in 0..n2 {
                            z2[j] = ws.z[f.front_cols[k + j]];
                        }
                        dgemv_n_sub_par(k, n2, &f.u12, k, z2, w1, pool);
                    }
                    dtrsv_upper_par(k, &f.lu_panel, m_f, w1, pool);
                    for r in 0..k {
                        ws.z[f.front_cols[r]] = w1[r];
                    }
                }
            }
        }
    } else {
        for &s in sched.top_nodes.iter().rev() {
            let f = &factors.fronts[s];
            let k = f.k_elim;
            if k == 0 {
                continue;
            }
            let m_f = f.m_f;
            let n2 = f.n_f - k;

            if k == 1 {
                let mut w0 = ws.y[f.front_rows[0]];
                for j in 0..n2 {
                    w0 -= f.u12[j] * ws.z[f.front_cols[1 + j]];
                }
                ws.z[f.front_cols[0]] = w0 / f.lu_panel[0];
                continue;
            }
            if k == 2 {
                let mut w0 = ws.y[f.front_rows[0]];
                let mut w1 = ws.y[f.front_rows[1]];
                for j in 0..n2 {
                    let zj = ws.z[f.front_cols[2 + j]];
                    w0 -= f.u12[2 * j] * zj;
                    w1 -= f.u12[2 * j + 1] * zj;
                }
                let z1 = w1 / f.lu_panel[m_f + 1];
                let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
                ws.z[f.front_cols[0]] = z0;
                ws.z[f.front_cols[1]] = z1;
                continue;
            }

            let w1 = &mut ws.front_a[..k];
            for r in 0..k {
                w1[r] = ws.y[f.front_rows[r]];
            }

            if n2 > 0 {
                let z2 = &mut ws.front_b[..n2];
                for j in 0..n2 {
                    z2[j] = ws.z[f.front_cols[k + j]];
                }
                dgemv_n_sub_par(k, n2, &f.u12, k, z2, w1, pool);
            }

            dtrsv_upper_par(k, &f.lu_panel, m_f, w1, pool);
            for r in 0..k {
                ws.z[f.front_cols[r]] = w1[r];
            }
        }
    }

    // 5. Phase B2: Parallel independent leaf subtrees (backward U solve, zero reduction needed!)
    if !sched.leaf_ranges.is_empty() {
        let y = &ws.y[..n];
        let zp = Values::double(&mut ws.z[..n]);
        let scratch = &ws.par64;
        let fronts = &factors.fronts;
        let leaf_ranges = &sched.leaf_ranges;

        pool.parallel_for_weighted(&sched.leaf_weights, |leaf_idx| {
            let tid = current_worker_id().min(n_threads - 1);
            let (lo, hi) = leaf_ranges[leaf_idx];
            let mut slot = scratch.worker(tid);
            let Buffers {
                a: my_fa, b: my_fb, ..
            } = &mut *slot;

            for f in fronts[lo..hi].iter().rev() {
                let k = f.k_elim;
                if k == 0 {
                    continue;
                }
                let m_f = f.m_f;
                let n2 = f.n_f - k;

                if k == 1 {
                    let mut w0 = y[f.front_rows[0]];
                    for j in 0..n2 {
                        w0 -= f.u12[j] * zp.read(f.front_cols[1 + j]);
                    }
                    zp.write(f.front_cols[0], w0 / f.lu_panel[0]);
                    continue;
                }
                if k == 2 {
                    let mut w0 = y[f.front_rows[0]];
                    let mut w1 = y[f.front_rows[1]];
                    for j in 0..n2 {
                        let zj = zp.read(f.front_cols[2 + j]);
                        w0 -= f.u12[2 * j] * zj;
                        w1 -= f.u12[2 * j + 1] * zj;
                    }
                    let z1 = w1 / f.lu_panel[m_f + 1];
                    let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
                    zp.write(f.front_cols[0], z0);
                    zp.write(f.front_cols[1], z1);
                    continue;
                }

                let w1 = &mut my_fa[..k];
                for r in 0..k {
                    w1[r] = y[f.front_rows[r]];
                }

                if n2 > 0 {
                    let z2 = &mut my_fb[..n2];
                    for j in 0..n2 {
                        z2[j] = zp.read(f.front_cols[k + j]);
                    }
                    dgemv_n_sub(k, n2, &f.u12, k, z2, w1);
                }

                dtrsv_upper(k, &f.lu_panel, m_f, w1);
                for r in 0..k {
                    zp.write(f.front_cols[r], w1[r]);
                }
            }
        });
    }

    // 6. Unpermute via perm_c and apply column scaling D_c into `x`
    let use_cs = factors.col_scale.len() == n;
    if n >= 262_144 {
        let dst = Values::double(x);
        let z = &ws.z[..n];
        let perm = &factors.perm_c;
        let scale = &factors.col_scale;
        pool.parallel_for_chunks(n, n.div_ceil(n_threads).max(4096), |j0, j1| {
            for j in j0..j1 {
                let orig = perm[j];
                let val = z[j];
                dst.write(orig, if use_cs { scale[orig] * val } else { val });
            }
        });
    } else if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            x[orig] = factors.col_scale[orig] * ws.z[j];
        }
    } else {
        for j in 0..n {
            x[factors.perm_c[j]] = ws.z[j];
        }
    }

    Ok(())
}

/// Single-RHS multifrontal transpose solve `M^T x = b` using `U^T` then `L^T` without re-factoring.
///
/// Since `(D_r A D_c)^T = D_c A^T D_r`, scales RHS by `D_c` (when `apply_col_scale == true`),
/// solves `U^T w = rhs_c` forward in postorder, solves `L^T v = w` backward in reverse postorder,
/// and unpermutes via `perm_r` + `D_r`.
pub fn solve_multifrontal_transpose_ws(
    factors: &LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_col_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multifrontal_transpose_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = multifrontal_max_front(factors);
    ws.ensure_single(n, max_f);

    // 1. Apply column scaling D_c and col permutation perm_c into col-indexed `ws.z`
    let use_cs = apply_col_scale && factors.col_scale.len() == n;
    if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            ws.z[j] = factors.col_scale[orig] * b[orig];
        }
    } else {
        for j in 0..n {
            ws.z[j] = b[factors.perm_c[j]];
        }
    }

    // 2. Forward U^T solve (bottom-up postorder): col-indexed `ws.z` -> row-indexed `ws.y`
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        if k == 1 {
            let t0 = ws.z[f.front_cols[0]] / f.lu_panel[0];
            ws.y[f.front_rows[0]] = t0;
            if n2 > 0 && t0 != 0.0 {
                for j in 0..n2 {
                    ws.z[f.front_cols[1 + j]] -= f.u12[j] * t0;
                }
            }
            continue;
        }
        if k == 2 {
            let t0 = ws.z[f.front_cols[0]] / f.lu_panel[0];
            let t1 = (ws.z[f.front_cols[1]] - f.lu_panel[m_f] * t0) / f.lu_panel[m_f + 1];
            ws.y[f.front_rows[0]] = t0;
            ws.y[f.front_rows[1]] = t1;
            for j in 0..n2 {
                ws.z[f.front_cols[2 + j]] -= f.u12[2 * j] * t0 + f.u12[2 * j + 1] * t1;
            }
            continue;
        }

        let t1 = &mut ws.front_a[..k];
        for r in 0..k {
            t1[r] = ws.z[f.front_cols[r]];
        }
        if t1.iter().all(|&v| v == 0.) {
            // ws.y is reused and can still contain the last solution.
            for &r in &f.front_rows[..k] {
                ws.y[r] = 0.;
            }
            continue;
        }
        dtrsv_upper_t(k, &f.lu_panel, m_f, t1);
        for r in 0..k {
            ws.y[f.front_rows[r]] = t1[r];
        }

        if n2 > 0 {
            let upd = &mut ws.front_b[..n2];
            upd.fill(0.0);
            dgemv_t_sub(k, n2, &f.u12, k, t1, upd);
            for j in 0..n2 {
                ws.z[f.front_cols[k + j]] += upd[j];
            }
        }
    }

    // 3. Backward L^T solve (top-down reverse postorder, in-place in row-indexed `ws.y`)
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        if k == 1 {
            let mut v0 = ws.y[f.front_rows[0]];
            let l21 = &f.lu_panel[1..m_f];
            for i in 0..m2 {
                v0 -= l21[i] * ws.y[f.front_rows[1 + i]];
            }
            ws.y[f.front_rows[0]] = v0;
            continue;
        }
        if k == 2 {
            let mut v0 = ws.y[f.front_rows[0]];
            let mut v1 = ws.y[f.front_rows[1]];
            let c0 = &f.lu_panel[2..m_f];
            let c1 = &f.lu_panel[m_f + 2..2 * m_f];
            for i in 0..m2 {
                let yv = ws.y[f.front_rows[2 + i]];
                v0 -= c0[i] * yv;
                v1 -= c1[i] * yv;
            }
            v0 -= f.lu_panel[1] * v1;
            ws.y[f.front_rows[0]] = v0;
            ws.y[f.front_rows[1]] = v1;
            continue;
        }

        let v1 = &mut ws.front_a[..k];
        for r in 0..k {
            v1[r] = ws.y[f.front_rows[r]];
        }

        if m2 > 0 {
            let v2 = &mut ws.front_b[..m2];
            for i in 0..m2 {
                v2[i] = ws.y[f.front_rows[k + i]];
            }
            dgemv_t_sub(m2, k, &f.lu_panel[k..], m_f, v2, v1);
        }

        dtrsv_lower_unit_t(k, &f.lu_panel, m_f, v1);
        for r in 0..k {
            ws.y[f.front_rows[r]] = v1[r];
        }
    }

    // 4. Unpermute via perm_r and apply row scaling D_r: x[perm_r[i]] = d_r[perm_r[i]] * y[i]
    let use_rs = factors.row_scale.len() == n;
    if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            x[orig] = factors.row_scale[orig] * ws.y[i];
        }
    } else {
        for i in 0..n {
            x[factors.perm_r[i]] = ws.y[i];
        }
    }

    Ok(())
}

/// Multi-RHS BLAS-3 multifrontal solve `M X = B` (`nrhs` column-major columns of length `n`).
///
/// Uses blocked AVX-512 `dtrsm_left_lower_unit`, `dgemm_sub`, and `dtrsm_left_upper` across
/// all `nrhs` columns per supernode for high L2/L3 factor reuse.
pub fn solve_multifrontal_multi_rhs_ws(
    factors: &LuFactors,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multifrontal_multi_rhs_ws mismatch: n={n}, nrhs={nrhs}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_multifrontal_once_ws(factors, b, x, true, ws);
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = multifrontal_max_front(factors);
    ws.ensure_batch(n, max_f, nrhs);

    // 1. Permute + row-scale all `nrhs` columns into col-major `batch_y[n x nrhs]`
    let use_rs = factors.row_scale.len() == n;
    for c in 0..nrhs {
        let src = &b[c * n..(c + 1) * n];
        let dst = &mut ws.batch_y[c * n..(c + 1) * n];
        if use_rs {
            for i in 0..n {
                let orig = factors.perm_r[i];
                dst[i] = factors.row_scale[orig] * src[orig];
            }
        } else {
            for i in 0..n {
                dst[i] = src[factors.perm_r[i]];
            }
        }
    }

    // 2. Forward substitution L * Y = Y (BLAS-3 TRSM + GEMM)
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        let y1 = &mut ws.batch_front_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y[c * n..(c + 1) * n];
            let dst = &mut y1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }
        dtrsm_left_lower_unit(k, nrhs, &f.lu_panel, m_f, y1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y[c * n..(c + 1) * n];
            let src = &y1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }

        if m2 > 0 {
            let upd = &mut ws.batch_front_b[..m2 * nrhs];
            upd.fill(0.0);
            dgemm_sub(m2, nrhs, k, &f.lu_panel[k..], m_f, y1, k, upd, m2);
            for c in 0..nrhs {
                let dst = &mut ws.batch_y[c * n..(c + 1) * n];
                let u_col = &upd[c * m2..(c + 1) * m2];
                for i in 0..m2 {
                    dst[f.front_rows[k + i]] += u_col[i];
                }
            }
        }
    }

    // 3. Backward substitution U * Z = Y (BLAS-3 GEMM + TRSM)
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        let w1 = &mut ws.batch_front_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y[c * n..(c + 1) * n];
            let dst = &mut w1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }

        if n2 > 0 {
            let z2 = &mut ws.batch_front_b[..n2 * nrhs];
            for c in 0..nrhs {
                let src = &ws.batch_z[c * n..(c + 1) * n];
                let dst = &mut z2[c * n2..(c + 1) * n2];
                for j in 0..n2 {
                    dst[j] = src[f.front_cols[k + j]];
                }
            }
            dgemm_sub(k, nrhs, n2, &f.u12, k, z2, n2, w1, k);
        }

        dtrsm_left_upper(k, nrhs, &f.lu_panel, m_f, w1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_z[c * n..(c + 1) * n];
            let src = &w1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_cols[r]] = src[r];
            }
        }
    }

    // 4. Unpermute via perm_c + apply column scaling D_c
    let use_cs = factors.col_scale.len() == n;
    for c in 0..nrhs {
        let z_col = &ws.batch_z[c * n..(c + 1) * n];
        let x_col = &mut x[c * n..(c + 1) * n];
        if use_cs {
            for j in 0..n {
                let orig = factors.perm_c[j];
                x_col[orig] = factors.col_scale[orig] * z_col[j];
            }
        } else {
            for j in 0..n {
                x_col[factors.perm_c[j]] = z_col[j];
            }
        }
    }

    Ok(())
}

/// Multi-RHS BLAS-3 multifrontal transpose solve `M^T X = B` (`nrhs` column-major columns).
pub fn solve_multifrontal_transpose_multi_rhs_ws(
    factors: &LuFactors,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multifrontal_transpose_multi_rhs_ws mismatch: n={n}, nrhs={nrhs}"
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_multifrontal_transpose_ws(factors, b, x, true, ws);
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = multifrontal_max_front(factors);
    ws.ensure_batch(n, max_f, nrhs);

    let use_cs = factors.col_scale.len() == n;
    for c in 0..nrhs {
        let src = &b[c * n..(c + 1) * n];
        let dst = &mut ws.batch_z[c * n..(c + 1) * n];
        if use_cs {
            for j in 0..n {
                let orig = factors.perm_c[j];
                dst[j] = factors.col_scale[orig] * src[orig];
            }
        } else {
            for j in 0..n {
                dst[j] = src[factors.perm_c[j]];
            }
        }
    }

    // Forward U^T: col-indexed `batch_z` -> row-indexed `batch_y`
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        let t1 = &mut ws.batch_front_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_z[c * n..(c + 1) * n];
            let dst = &mut t1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_cols[r]];
            }
        }
        dtrsm_left_upper_t(k, nrhs, &f.lu_panel, m_f, t1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y[c * n..(c + 1) * n];
            let src = &t1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }

        if n2 > 0 {
            let upd = &mut ws.batch_front_b[..n2 * nrhs];
            upd.fill(0.0);
            dgemm_sub_tn(n2, nrhs, k, &f.u12, k, t1, k, upd, n2);
            for c in 0..nrhs {
                let dst = &mut ws.batch_z[c * n..(c + 1) * n];
                let u_col = &upd[c * n2..(c + 1) * n2];
                for j in 0..n2 {
                    dst[f.front_cols[k + j]] += u_col[j];
                }
            }
        }
    }

    // Backward L^T: in-place in row-indexed `batch_y`
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        let v1 = &mut ws.batch_front_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y[c * n..(c + 1) * n];
            let dst = &mut v1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }

        if m2 > 0 {
            let v2 = &mut ws.batch_front_b[..m2 * nrhs];
            for c in 0..nrhs {
                let src = &ws.batch_y[c * n..(c + 1) * n];
                let dst = &mut v2[c * m2..(c + 1) * m2];
                for i in 0..m2 {
                    dst[i] = src[f.front_rows[k + i]];
                }
            }
            dgemm_sub_tn(k, nrhs, m2, &f.lu_panel[k..], m_f, v2, m2, v1, k);
        }

        dtrsm_left_lower_unit_t(k, nrhs, &f.lu_panel, m_f, v1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y[c * n..(c + 1) * n];
            let src = &v1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }
    }

    let use_rs = factors.row_scale.len() == n;
    for c in 0..nrhs {
        let y_col = &ws.batch_y[c * n..(c + 1) * n];
        let x_col = &mut x[c * n..(c + 1) * n];
        if use_rs {
            for i in 0..n {
                let orig = factors.perm_r[i];
                x_col[orig] = factors.row_scale[orig] * y_col[i];
            }
        } else {
            for i in 0..n {
                x_col[factors.perm_r[i]] = y_col[i];
            }
        }
    }

    Ok(())
}

impl LinearFactor for LuFactors {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    #[inline]
    fn col_scale(&self) -> &[f64] {
        &self.col_scale
    }

    #[inline]
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_multifrontal_once_ws(self, b, x, apply_row_scale, ws)
    }

    #[inline]
    fn solve_once_par_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        pool: Option<&DagPool>,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        match pool {
            Some(p) if p.num_threads() > 1 => {
                solve_multifrontal_once_par_ws(self, b, x, apply_row_scale, p, ws)
            }
            _ => solve_multifrontal_once_ws(self, b, x, apply_row_scale, ws),
        }
    }

    #[inline]
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_multifrontal_transpose_ws(self, b, x, apply_col_scale, ws)
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_multifrontal_multi_rhs_ws(self, b, x, nrhs, ws)
    }
}

// ============================================================================
// 2. Gilbert-Peierls CSC Solves (`GpFactors` & `ScaledGpFactors`)
// ============================================================================

/// Single-RHS Gilbert-Peierls CSC solve `A x = b` with optional external `(row_scale, col_scale)`.
pub fn solve_gp_once_ws(
    factors: &GpFactors,
    row_scale: &[f64],
    col_scale: &[f64],
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.require_complete()?;
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_gp_once_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    ws.ensure_single(n, 0);

    let y = &mut ws.y[..n];
    let use_rs = apply_row_scale && row_scale.len() == n;
    if use_rs {
        for k in 0..n {
            let orig = factors.p[k];
            y[k] = row_scale[orig] * b[orig];
        }
    } else {
        for k in 0..n {
            y[k] = b[factors.p[k]];
        }
    }

    factors.solve_in_place_permuted(y);

    let use_cs = col_scale.len() == n;
    if factors.col_perm.is_empty() {
        if use_cs {
            for k in 0..n {
                x[k] = col_scale[k] * y[k];
            }
        } else {
            x.copy_from_slice(y);
        }
    } else if use_cs {
        for k in 0..n {
            let orig = factors.col_perm[k];
            x[orig] = col_scale[orig] * y[k];
        }
    } else {
        for k in 0..n {
            x[factors.col_perm[k]] = y[k];
        }
    }
    Ok(())
}

/// Single-RHS Gilbert-Peierls CSC transpose solve `A^T x = b` with optional `(row_scale, col_scale)`.
pub fn solve_gp_transpose_ws(
    factors: &GpFactors,
    row_scale: &[f64],
    col_scale: &[f64],
    b: &[f64],
    x: &mut [f64],
    apply_col_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.require_complete()?;
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_gp_transpose_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    ws.ensure_single(n, 0);

    let y = &mut ws.y[..n];
    let use_cs = apply_col_scale && col_scale.len() == n;
    if factors.col_perm.is_empty() {
        if use_cs {
            for k in 0..n {
                y[k] = col_scale[k] * b[k];
            }
        } else {
            y.copy_from_slice(b);
        }
    } else if use_cs {
        for k in 0..n {
            let orig = factors.col_perm[k];
            y[k] = col_scale[orig] * b[orig];
        }
    } else {
        for k in 0..n {
            y[k] = b[factors.col_perm[k]];
        }
    }

    factors.solve_transpose_in_place_permuted(y);

    let use_rs = row_scale.len() == n;
    if use_rs {
        for k in 0..n {
            let orig = factors.p[k];
            x[orig] = row_scale[orig] * y[k];
        }
    } else {
        for k in 0..n {
            x[factors.p[k]] = y[k];
        }
    }
    Ok(())
}

/// Multi-RHS Gilbert-Peierls CSC solve `A X = B` (`nrhs` column-major columns).
///
/// Internally transposes into contiguous **row-major** `Y_rm[n x nrhs]` so each sparse CSC
/// column update `Y_rm[row, 0..nrhs] -= val * Y_rm[j, 0..nrhs]` executes as a contiguous
/// SIMD-vectorized axpy across all `nrhs` right-hand sides with single-pass `L`/`U` streaming.
pub fn solve_gp_multi_rhs_ws(
    factors: &GpFactors,
    row_scale: &[f64],
    col_scale: &[f64],
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.require_complete()?;
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_gp_multi_rhs_ws mismatch: n={n}, nrhs={nrhs}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_gp_once_ws(factors, row_scale, col_scale, b, x, true, ws);
    }
    check_rhs_finite(b)?;

    ws.ensure_batch(n, 0, nrhs);
    let y_rm = &mut ws.batch_y[..total];
    let use_rs = row_scale.len() == n;

    // 1. Gather col-major B into row-major `y_rm[n x nrhs]` with row permutation P and D_r
    for r in 0..n {
        let orig = factors.p[r];
        let row_dst = &mut y_rm[r * nrhs..(r + 1) * nrhs];
        if use_rs {
            let rs = row_scale[orig];
            for c in 0..nrhs {
                row_dst[c] = rs * b[c * n + orig];
            }
        } else {
            for c in 0..nrhs {
                row_dst[c] = b[c * n + orig];
            }
        }
    }

    // 2. Forward solve L * Y_rm = Y_rm (contiguous SIMD axpy across `0..nrhs` per L entry)
    let l_ptr = &factors.l_col_ptr;
    let l_row = &factors.l_row_idx;
    let l_val = &factors.l_val;
    for j in 0..n {
        let start = l_ptr[j];
        let end = l_ptr[j + 1];
        if start == end {
            continue;
        }
        // Row `j` is strictly `< l_row[idx]` for all `idx in start..end`, so split_at_mut
        // gives LLVM provably disjoint slices for auto-vectorization!
        let split = (j + 1) * nrhs;
        let (top, bot) = y_rm.split_at_mut(split);
        let yj = &top[j * nrhs..(j + 1) * nrhs];
        for idx in start..end {
            let r = l_row[idx];
            let lv = l_val[idx];
            let yr = &mut bot[(r - (j + 1)) * nrhs..(r - j) * nrhs];
            for c in 0..nrhs {
                yr[c] -= lv * yj[c];
            }
        }
    }

    // 3. Backward solve U * Y_rm = Y_rm
    let u_ptr = &factors.u_col_ptr;
    let u_row = &factors.u_row_idx;
    let u_val = &factors.u_val;
    let u_diag = &factors.u_diag;
    for j in (0..n).rev() {
        let inv_d = 1.0 / u_diag[j];
        let (top, bot) = y_rm.split_at_mut(j * nrhs);
        let yj = &mut bot[..nrhs];
        for v in yj.iter_mut() {
            *v *= inv_d;
        }
        let start = u_ptr[j];
        let end = u_ptr[j + 1];
        for idx in start..end {
            let r = u_row[idx];
            let uv = u_val[idx];
            let yr = &mut top[r * nrhs..(r + 1) * nrhs];
            for c in 0..nrhs {
                yr[c] -= uv * yj[c];
            }
        }
    }

    // 4. Scatter row-major `y_rm` back to col-major `x` with column permutation Q and D_c
    let use_cs = col_scale.len() == n;
    for k in 0..n {
        let orig = if factors.col_perm.is_empty() {
            k
        } else {
            factors.col_perm[k]
        };
        let yk = &y_rm[k * nrhs..(k + 1) * nrhs];
        if use_cs {
            let cs = col_scale[orig];
            for c in 0..nrhs {
                x[c * n + orig] = cs * yk[c];
            }
        } else {
            for c in 0..nrhs {
                x[c * n + orig] = yk[c];
            }
        }
    }

    Ok(())
}

impl LinearFactor for GpFactors {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn row_scale(&self) -> &[f64] {
        &[]
    }

    #[inline]
    fn col_scale(&self) -> &[f64] {
        &[]
    }

    #[inline]
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        _apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_once_ws(self, &[], &[], b, x, false, ws)
    }

    #[inline]
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        _apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_transpose_ws(self, &[], &[], b, x, false, ws)
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_multi_rhs_ws(self, &[], &[], b, x, nrhs, ws)
    }
}

impl LinearFactor for ScaledGpFactors<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.factors.n
    }

    #[inline]
    fn row_scale(&self) -> &[f64] {
        self.row_scale
    }

    #[inline]
    fn col_scale(&self) -> &[f64] {
        self.col_scale
    }

    #[inline]
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_once_ws(
            self.factors,
            self.row_scale,
            self.col_scale,
            b,
            x,
            apply_row_scale,
            ws,
        )
    }

    #[inline]
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_transpose_ws(
            self.factors,
            self.row_scale,
            self.col_scale,
            b,
            x,
            apply_col_scale,
            ws,
        )
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_gp_multi_rhs_ws(
            self.factors,
            self.row_scale,
            self.col_scale,
            b,
            x,
            nrhs,
            ws,
        )
    }
}

// ============================================================================
// 3. KLU-Style BTF Block-Upper-Triangular Solves (`KluBlockFactors`)
// ============================================================================

/// Helper: solve dense small block `B * X = B_rhs` for `nrhs` column-major columns using
/// LAPACK `ipiv` swaps + AVX-512 `dtrsm_left_lower_unit` + `dtrsm_left_upper`.
#[inline]
fn solve_dense_block_multi_rhs(
    lu: &[f64],
    ipiv: &[u16],
    dim: usize,
    nrhs: usize,
    x_cm: &mut [f64],
) {
    if dim == 0 || nrhs == 0 {
        return;
    }
    if nrhs == 1 {
        solve_dense_col_major(lu, ipiv, dim, &mut x_cm[..dim]);
        return;
    }
    // 1. Apply row swaps `P` to every RHS column
    for c in 0..nrhs {
        let col = &mut x_cm[c * dim..(c + 1) * dim];
        for (k, &p) in ipiv.iter().enumerate() {
            let p = p as usize;
            if p != k {
                col.swap(k, p);
            }
        }
    }
    // 2. Forward `L * X = X` and backward `U * X = X` via BLAS-3 TRSM
    dtrsm_left_lower_unit(dim, nrhs, lu, dim, x_cm, dim);
    dtrsm_left_upper(dim, nrhs, lu, dim, x_cm, dim);
}

#[inline]
fn dense_slices<'a>(factors: &'a KluBlockFactors, dref: DenseBlockRef) -> (&'a [f64], &'a [u16]) {
    let lu = &factors.dense_lu_arena[dref.lu_offset..dref.lu_offset + dref.dim * dref.dim];
    let ipiv = &factors.dense_ipiv_arena[dref.ipiv_offset..dref.ipiv_offset + dref.dim];
    (lu, ipiv)
}

// The low-level KLU API has three public scratch vectors. Lend them to
// the same kernels as the high-level solver and return them even on error.
impl super::klu_block::KluSolveWorkspace {
    pub(super) fn with_solve_workspace(
        &mut self,
        batch: bool,
        solve: impl FnOnce(&mut SolveWorkspace) -> Result<(), LuError>,
    ) -> Result<(), LuError> {
        let mut ws = SolveWorkspace::new();
        let mut swap = |ws: &mut SolveWorkspace| {
            if batch {
                std::mem::swap(&mut self.rhs_btf, &mut ws.batch_btf_rhs);
                std::mem::swap(&mut self.sol_btf, &mut ws.batch_btf_sol);
            } else {
                std::mem::swap(&mut self.rhs_btf, &mut ws.btf_rhs);
                std::mem::swap(&mut self.sol_btf, &mut ws.btf_sol);
            }
            std::mem::swap(&mut self.block_work, &mut ws.btf_block_work);
        };
        swap(&mut ws);
        let result = solve(&mut ws);
        swap(&mut ws);
        result
    }
}

// The original RHS passed the public finite check. A non-finite entry
// introduced by scaling or substitution is a numerical failure, so mixed
// solves can retry in FP64. Preserve unrelated errors from custom hooks.
#[cold]
pub(super) fn block_error(error: LuError, rhs: &[f64]) -> LuError {
    match error {
        LuError::InvalidMatrix(message) if rhs.iter().any(|x| !x.is_finite()) => {
            LuError::NumericalBreakdown(format!("intermediate BTF solve: {message}"))
        }
        other => other,
    }
}

// The standard BTF adapters can use the enclosing solve workspace in
// every orientation. Third-party LargeBlockFactor implementations retain
// their own solve hooks and the contiguous block scratch contract.
fn linear_block(block: &dyn LargeBlockFactor) -> Option<&dyn LinearFactor> {
    let inner = block.as_any();
    if let Some(b) = inner.downcast_ref::<MultifrontalBlockFactor>() {
        Some(&b.factors)
    } else if let Some(b) = inner.downcast_ref::<super::fp32::SharedFp32Block>() {
        Some(&b.factors)
    } else if let Some(b) = inner.downcast_ref::<super::fp32::Fp32BlockFactor>() {
        Some(&b.factors)
    } else {
        inner
            .downcast_ref::<LuFactors>()
            .map(|f| f as &dyn LinearFactor)
    }
}

fn solve_large_block(
    block: &dyn LargeBlockFactor,
    range: std::ops::Range<usize>,
    transpose: bool,
    pool: Option<&DagPool>,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    if let Some(lu) = linear_block(block) {
        // Detach only the outer vectors. The inner factor owns no BTF
        // state and can reuse the remaining scalar and tree scratch.
        let rhs = std::mem::take(&mut ws.btf_rhs);
        let mut sol = std::mem::take(&mut ws.btf_sol);
        let b = &rhs[range.clone()];
        let x = &mut sol[range];
        let result = if transpose {
            lu.solve_transpose_once_ws(b, x, true, ws)
        } else {
            lu.solve_once_par_ws(b, x, true, pool, ws)
        };
        ws.btf_rhs = rhs;
        ws.btf_sol = sol;
        result
    } else {
        let b = &ws.btf_rhs[range.clone()];
        let x = &mut ws.btf_sol[range];
        if transpose {
            block.solve_transpose_into(b, x, &mut ws.btf_block_work)
        } else {
            block.solve_into(b, x, &mut ws.btf_block_work)
        }
    }
}

/// Single-RHS BTF block-upper-triangular solve `A x = b` (reverse block loop + upper subtraction).
pub fn solve_btf_once_ws(
    factors: &KluBlockFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    solve_btf_once_par_ws(factors, b, x, apply_row_scale, None, ws)
}

/// Parallel-aware single-RHS BTF solve `A x = b` forwarding `pool` to large multifrontal blocks.
pub fn solve_btf_once_par_ws(
    factors: &KluBlockFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    pool: Option<&DagPool>,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_btf_once_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    ws.ensure_btf_single(n, factors.btf.max_block_size);

    // 1. Permute + row-scale RHS into BTF coordinates
    let use_rs = apply_row_scale && factors.row_scale.len() == n;
    if use_rs {
        for r in 0..n {
            let orig = factors.btf.perm_r[r];
            ws.btf_rhs[r] = factors.row_scale[orig] * b[orig];
        }
    } else {
        for r in 0..n {
            ws.btf_rhs[r] = b[factors.btf.perm_r[r]];
        }
    }

    // 2. Reverse block loop: solve B_k * x_k = rhs_k, then subtract upper off-diagonal
    let num_blocks = factors.blocks.len();
    for blk in (0..num_blocks).rev() {
        let start = factors.btf.block_offsets[blk];
        let end = factors.btf.block_offsets[blk + 1];
        match &factors.blocks[blk] {
            BlockFactor::Singleton { inv, .. } => {
                ws.btf_sol[start] = ws.btf_rhs[start] * (*inv);
            }
            BlockFactor::Dense(dref) => {
                let x_blk = &mut ws.btf_sol[start..end];
                x_blk.copy_from_slice(&ws.btf_rhs[start..end]);
                factors.solve_dense_block_in_place(*dref, x_blk);
            }
            BlockFactor::SparseGp(gp) => {
                gp.solve_into(
                    &ws.btf_rhs[start..end],
                    &mut ws.btf_sol[start..end],
                    &mut ws.btf_block_work,
                )
                .map_err(|e| block_error(e, &ws.btf_rhs[start..end]))?;
            }
            BlockFactor::Multifrontal(mf) => {
                solve_large_block(mf.as_ref(), start..end, false, pool, ws)
                    .map_err(|e| block_error(e, &ws.btf_rhs[start..end]))?;
            }
        }
        if start > 0 {
            factors
                .extracted
                .back_sub_upper(blk, &ws.btf_sol[start..end], &mut ws.btf_rhs[..n]);
        }
    }

    // 3. Unpermute via perm_c and apply column scaling D_c
    let use_cs = factors.col_scale.len() == n;
    if use_cs {
        for c in 0..n {
            let orig = factors.btf.perm_c[c];
            x[orig] = factors.col_scale[orig] * ws.btf_sol[c];
        }
    } else {
        for c in 0..n {
            x[factors.btf.perm_c[c]] = ws.btf_sol[c];
        }
    }

    Ok(())
}

/// Single-RHS BTF block-lower-triangular transpose solve `A^T x = b` (forward block loop).
pub fn solve_btf_transpose_ws(
    factors: &KluBlockFactors,
    b: &[f64],
    x: &mut [f64],
    apply_col_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_btf_transpose_ws mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    ws.ensure_btf_single(n, factors.btf.max_block_size);

    // 1. Permute + col-scale RHS into BTF coordinates
    let use_cs = apply_col_scale && factors.col_scale.len() == n;
    if use_cs {
        for c in 0..n {
            let orig = factors.btf.perm_c[c];
            ws.btf_rhs[c] = factors.col_scale[orig] * b[orig];
        }
    } else {
        for c in 0..n {
            ws.btf_rhs[c] = b[factors.btf.perm_c[c]];
        }
    }

    // 2. Forward block loop: subtract upper^T * sol[0..start], then solve B_k^T * x_k = rhs_k
    let num_blocks = factors.blocks.len();
    for blk in 0..num_blocks {
        let start = factors.btf.block_offsets[blk];
        let end = factors.btf.block_offsets[blk + 1];
        if start > 0 {
            factors.extracted.forward_sub_upper_t(
                blk,
                &ws.btf_sol[..n],
                &mut ws.btf_rhs[start..end],
            );
        }
        match &factors.blocks[blk] {
            BlockFactor::Singleton { inv, .. } => {
                ws.btf_sol[start] = ws.btf_rhs[start] * (*inv);
            }
            BlockFactor::Dense(dref) => {
                let x_blk = &mut ws.btf_sol[start..end];
                x_blk.copy_from_slice(&ws.btf_rhs[start..end]);
                factors.solve_dense_block_transpose_in_place(*dref, x_blk);
            }
            BlockFactor::SparseGp(gp) => {
                gp.solve_transpose_into(
                    &ws.btf_rhs[start..end],
                    &mut ws.btf_sol[start..end],
                    &mut ws.btf_block_work,
                )
                .map_err(|e| block_error(e, &ws.btf_rhs[start..end]))?;
            }
            BlockFactor::Multifrontal(mf) => {
                solve_large_block(mf.as_ref(), start..end, true, None, ws)
                    .map_err(|e| block_error(e, &ws.btf_rhs[start..end]))?;
            }
        }
    }

    // 3. Unpermute via perm_r and apply row scaling D_r
    let use_rs = factors.row_scale.len() == n;
    if use_rs {
        for r in 0..n {
            let orig = factors.btf.perm_r[r];
            x[orig] = factors.row_scale[orig] * ws.btf_sol[r];
        }
    } else {
        for r in 0..n {
            x[factors.btf.perm_r[r]] = ws.btf_sol[r];
        }
    }

    Ok(())
}

/// Multi-RHS blocked BTF solve `A X = B` (`nrhs` column-major columns).
///
/// Uses BLAS-3 TRSM on dense BTF blocks, contiguous row-major SIMD solves on sparse GP blocks,
/// and BLAS-3 multifrontal solves on large irreducible blocks, with vectorized upper off-diagonal
/// block back-substitution across all `nrhs` columns simultaneously.
pub fn solve_btf_multi_rhs_ws(
    factors: &KluBlockFactors,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_btf_multi_rhs_ws mismatch: n={n}, nrhs={nrhs}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_btf_once_ws(factors, b, x, true, ws);
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    ws.ensure_btf_batch(n, factors.btf.max_block_size, nrhs);

    // 1. Store BTF RHS/SOL in row-major `[n x nrhs]` so singleton scaling and upper off-diagonal
    //    `rhs_btf[row, 0..nrhs] -= val * sol_btf[col, 0..nrhs]` are contiguous SIMD axpys!
    let use_rs = factors.row_scale.len() == n;
    for r in 0..n {
        let orig = factors.btf.perm_r[r];
        let dst = &mut ws.batch_btf_rhs[r * nrhs..(r + 1) * nrhs];
        if use_rs {
            let rs = factors.row_scale[orig];
            for c in 0..nrhs {
                dst[c] = rs * b[c * n + orig];
            }
        } else {
            for c in 0..nrhs {
                dst[c] = b[c * n + orig];
            }
        }
    }

    let num_blocks = factors.blocks.len();
    let u_ptr = &factors.extracted.upper_col_ptr;
    let u_row = &factors.extracted.upper_row_idx;
    let u_val = &factors.extracted.upper_val;

    for blk in (0..num_blocks).rev() {
        let start = factors.btf.block_offsets[blk];
        let end = factors.btf.block_offsets[blk + 1];
        let dim = end - start;

        match &factors.blocks[blk] {
            BlockFactor::Singleton { inv, .. } => {
                let src = &ws.batch_btf_rhs[start * nrhs..(start + 1) * nrhs];
                let dst = &mut ws.batch_btf_sol[start * nrhs..(start + 1) * nrhs];
                let inv = *inv;
                for c in 0..nrhs {
                    dst[c] = src[c] * inv;
                }
            }
            BlockFactor::Dense(dref) => {
                // Pack block RHS to col-major `[dim x nrhs]` applying local dense row scaling,
                // solve via BLAS-3 TRSM, and unpack.
                let buf = &mut ws.batch_block_a[..dim * nrhs];
                let rs = factors.dense_block_row_scale(*dref);
                for i in 0..dim {
                    let s = rs[i];
                    let row = &ws.batch_btf_rhs[(start + i) * nrhs..(start + i + 1) * nrhs];
                    for c in 0..nrhs {
                        buf[c * dim + i] = s * row[c];
                    }
                }
                let (lu, ipiv) = dense_slices(factors, *dref);
                solve_dense_block_multi_rhs(lu, ipiv, dim, nrhs, buf);
                for i in 0..dim {
                    let dst = &mut ws.batch_btf_sol[(start + i) * nrhs..(start + i + 1) * nrhs];
                    for c in 0..nrhs {
                        dst[c] = buf[c * dim + i];
                    }
                }
            }
            block @ (BlockFactor::SparseGp(_) | BlockFactor::Multifrontal(_)) => {
                let mut rhs_cm = std::mem::take(&mut ws.batch_block_a);
                let mut sol_cm = std::mem::take(&mut ws.batch_block_b);
                let len = dim * nrhs;
                if rhs_cm.len() < len {
                    rhs_cm.resize(len, 0.0);
                }
                if sol_cm.len() < len {
                    sol_cm.resize(len, 0.0);
                }
                for i in 0..dim {
                    let row = &ws.batch_btf_rhs[(start + i) * nrhs..(start + i + 1) * nrhs];
                    for c in 0..nrhs {
                        rhs_cm[c * dim + i] = row[c];
                    }
                }
                let rhs = &rhs_cm[..len];
                let sol = &mut sol_cm[..len];
                let res = match block {
                    BlockFactor::SparseGp(gp) => {
                        solve_gp_multi_rhs_ws(gp, &[], &[], rhs, sol, nrhs, ws)
                    }
                    BlockFactor::Multifrontal(mf) => {
                        if let Some(lu) = linear_block(mf.as_ref()) {
                            lu.solve_multi_rhs_once_ws(rhs, sol, nrhs, ws)
                        } else {
                            // Standalone KLU hooks have historically received
                            // enough scratch for every column of this block.
                            if ws.btf_block_work.len() < len {
                                ws.btf_block_work.resize(len, 0.);
                            }
                            mf.solve_multi_rhs_into(rhs, sol, nrhs, &mut ws.btf_block_work)
                        }
                    }
                    _ => unreachable!(),
                }
                .map_err(|e| block_error(e, rhs));
                if res.is_ok() {
                    for i in 0..dim {
                        let dst = &mut ws.batch_btf_sol[(start + i) * nrhs..(start + i + 1) * nrhs];
                        for c in 0..nrhs {
                            dst[c] = sol_cm[c * dim + i];
                        }
                    }
                }
                ws.batch_block_a = rhs_cm;
                ws.batch_block_b = sol_cm;
                res?;
            }
        }

        // Vectorized upper off-diagonal back-substitution across all `nrhs` columns
        if start > 0 {
            for col in start..end {
                let p_start = u_ptr[col];
                let p_end = u_ptr[col + 1];
                if p_start == p_end {
                    continue;
                }
                let x_col = &ws.batch_btf_sol[col * nrhs..(col + 1) * nrhs];
                for idx in p_start..p_end {
                    let r = u_row[idx];
                    let a_val = u_val[idx];
                    let dst = &mut ws.batch_btf_rhs[r * nrhs..(r + 1) * nrhs];
                    for c in 0..nrhs {
                        dst[c] -= a_val * x_col[c];
                    }
                }
            }
        }
    }

    // 3. Unpermute via perm_c and apply column scaling D_c into col-major `x`
    let use_cs = factors.col_scale.len() == n;
    for col in 0..n {
        let orig = factors.btf.perm_c[col];
        let src = &ws.batch_btf_sol[col * nrhs..(col + 1) * nrhs];
        if use_cs {
            let cs = factors.col_scale[orig];
            for c in 0..nrhs {
                x[c * n + orig] = cs * src[c];
            }
        } else {
            for c in 0..nrhs {
                x[c * n + orig] = src[c];
            }
        }
    }

    Ok(())
}

impl LinearFactor for KluBlockFactors {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    #[inline]
    fn col_scale(&self) -> &[f64] {
        &self.col_scale
    }

    #[inline]
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_btf_once_ws(self, b, x, apply_row_scale, ws)
    }

    #[inline]
    fn solve_once_par_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        pool: Option<&DagPool>,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_btf_once_par_ws(self, b, x, apply_row_scale, pool, ws)
    }

    #[inline]
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_btf_transpose_ws(self, b, x, apply_col_scale, ws)
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_btf_multi_rhs_ws(self, b, x, nrhs, ws)
    }
}

impl LinearFactor for HybridFactors {
    #[inline]
    fn dim(&self) -> usize {
        match self {
            HybridFactors::BtfKlu { factors, .. } => factors.n,
            HybridFactors::Multifrontal { factors, .. } => factors.n,
            HybridFactors::SparseGp { factors, .. } => factors.n,
        }
    }

    #[inline]
    fn row_scale(&self) -> &[f64] {
        match self {
            HybridFactors::BtfKlu { factors, .. } => &factors.row_scale,
            HybridFactors::Multifrontal { factors, .. } => &factors.row_scale,
            HybridFactors::SparseGp { row_scale, .. } => row_scale,
        }
    }

    #[inline]
    fn col_scale(&self) -> &[f64] {
        match self {
            HybridFactors::BtfKlu { factors, .. } => &factors.col_scale,
            HybridFactors::Multifrontal { factors, .. } => &factors.col_scale,
            HybridFactors::SparseGp { col_scale, .. } => col_scale,
        }
    }

    #[inline]
    fn solve_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu { factors, .. } => {
                solve_btf_once_ws(factors, b, x, apply_row_scale, ws)
            }
            HybridFactors::Multifrontal { factors, .. } => {
                solve_multifrontal_once_ws(factors, b, x, apply_row_scale, ws)
            }
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                ..
            } => solve_gp_once_ws(factors, row_scale, col_scale, b, x, apply_row_scale, ws),
        }
    }

    #[inline]
    fn solve_once_par_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_row_scale: bool,
        pool: Option<&DagPool>,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu { factors, .. } => {
                solve_btf_once_par_ws(factors, b, x, apply_row_scale, pool, ws)
            }
            HybridFactors::Multifrontal { factors, .. } => match pool {
                Some(p) if p.num_threads() > 1 => {
                    solve_multifrontal_once_par_ws(factors, b, x, apply_row_scale, p, ws)
                }
                _ => solve_multifrontal_once_ws(factors, b, x, apply_row_scale, ws),
            },
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                ..
            } => solve_gp_once_ws(factors, row_scale, col_scale, b, x, apply_row_scale, ws),
        }
    }

    #[inline]
    fn solve_transpose_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        apply_col_scale: bool,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu { factors, .. } => {
                solve_btf_transpose_ws(factors, b, x, apply_col_scale, ws)
            }
            HybridFactors::Multifrontal { factors, .. } => {
                solve_multifrontal_transpose_ws(factors, b, x, apply_col_scale, ws)
            }
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                ..
            } => solve_gp_transpose_ws(factors, row_scale, col_scale, b, x, apply_col_scale, ws),
        }
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        match self {
            HybridFactors::BtfKlu { factors, .. } => {
                solve_btf_multi_rhs_ws(factors, b, x, nrhs, ws)
            }
            HybridFactors::Multifrontal { factors, .. } => {
                solve_multifrontal_multi_rhs_ws(factors, b, x, nrhs, ws)
            }
            HybridFactors::SparseGp {
                factors,
                row_scale,
                col_scale,
                ..
            } => solve_gp_multi_rhs_ws(factors, row_scale, col_scale, b, x, nrhs, ws),
        }
    }
}

// ============================================================================
// 4. High-Level Generic Direct Solve Helpers
// ============================================================================

/// Direct single-RHS solve `M x = b` (applying `D_r`, `P`, `L^{-1}`, `U^{-1}`, `Q`, `D_c`).
pub fn solve_once<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
) -> Result<(), LuError> {
    let mut ws = SolveWorkspace::new();
    factors.solve_once_ws(b, x, true, &mut ws)
}

/// Direct single-RHS solve reusing `ws`.
#[inline]
pub fn solve_once_ws<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.solve_once_ws(b, x, true, ws)
}

/// Direct single-RHS transpose solve `M^T x = b` without re-factoring.
pub fn solve_transpose<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
) -> Result<(), LuError> {
    let mut ws = SolveWorkspace::new();
    factors.solve_transpose_once_ws(b, x, true, &mut ws)
}

/// Direct single-RHS transpose solve reusing `ws`.
#[inline]
pub fn solve_transpose_ws<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.solve_transpose_once_ws(b, x, true, ws)
}

/// Direct multi-RHS solve `M X = B` (`nrhs` column-major columns).
pub fn solve_multi_rhs<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
) -> Result<(), LuError> {
    let mut ws = SolveWorkspace::new();
    factors.solve_multi_rhs_once_ws(b, x, nrhs, &mut ws)
}

/// Direct multi-RHS solve reusing `ws`.
#[inline]
pub fn solve_multi_rhs_ws<F: LinearFactor + ?Sized>(
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    factors.solve_multi_rhs_once_ws(b, x, nrhs, ws)
}

// ============================================================================
// 5. Norms, Dot Products, Givens Rotations & Compensated Double-Double Residuals
// ============================================================================

#[inline]
fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ca, cb) in ac.by_ref().zip(bc.by_ref()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&va, &vb) in ac.remainder().iter().zip(bc.remainder().iter()) {
        sum += va * vb;
    }
    sum
}

#[inline]
fn vec_inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Overflow- and underflow-safe Euclidean 2-norm `||v||_2`.
#[inline]
fn l2_norm_safe(v: &[f64]) -> f64 {
    let max_abs = vec_inf_norm(v);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut chunks = v.chunks_exact(4);
    for c in chunks.by_ref() {
        let a0 = c[0] * inv;
        let a1 = c[1] * inv;
        let a2 = c[2] * inv;
        let a3 = c[3] * inv;
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &x in chunks.remainder() {
        let a = x * inv;
        sum += a * a;
    }
    max_abs * sum.sqrt()
}

/// Stable Givens rotation `(c, s, r)` such that `c*a + s*b = r` and `-s*a + c*b = 0`.
#[inline]
fn givens_rotation(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (1.0, 0.0, a)
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else if b.abs() > a.abs() {
        let t = a / b;
        let u = b.signum() * (1.0 + t * t).sqrt();
        let s = 1.0 / u;
        let c = s * t;
        (c, s, b * u)
    } else {
        let t = b / a;
        let u = a.signum() * (1.0 + t * t).sqrt();
        let c = 1.0 / u;
        let s = c * t;
        (c, s, a * u)
    }
}

/// Allocation-free `||A||_inf` (when `!transpose`) or `||A^T||_inf = ||A||_1` (when `transpose`).
#[inline]
fn csc_op_inf_norm_with_buf(a: &CscMatrix, transpose: bool, row_sums: &mut [f64]) -> f64 {
    let n = a.n_cols;
    if n == 0 {
        return 0.0;
    }
    if transpose {
        // ||A^T||_inf == ||A||_1 = max_j sum_i |A_ij|
        let mut max_col = 0.0_f64;
        for j in 0..n {
            let mut sum = 0.0_f64;
            for &v in &a.values[a.col_ptr[j]..a.col_ptr[j + 1]] {
                sum += v.abs();
            }
            if sum > max_col {
                max_col = sum;
            }
        }
        max_col
    } else {
        debug_assert!(row_sums.len() >= n);
        let rs = &mut row_sums[..n];
        rs.fill(0.0);
        for j in 0..n {
            for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
                rs[a.row_idx[idx]] += a.values[idx].abs();
            }
        }
        rs.iter().copied().fold(0.0_f64, f64::max)
    }
}

/// Knuth's exact `TwoSum`: returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Exact `TwoProd` via IEEE-754 fused multiply-add: `a * b == p + e` exactly.
#[inline(always)]
pub(super) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Hida-Li-Bailey `ieee_add`: accurate double-double addition `(a_hi + a_lo) + (b_hi + b_lo)`.
#[inline(always)]
pub(super) fn dd_add_pair(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (s1, s2) = two_sum(a_hi, b_hi);
    let (t1, t2) = two_sum(a_lo, b_lo);
    let c = s2 + t1;
    let (vh, vl) = two_sum(s1, c);
    let w = t2 + vl;
    two_sum(vh, w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn compute_residual_dd_fma(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    transpose: bool,
) {
    let n = a.n_cols;
    r_hi.copy_from_slice(b);
    r_lo.fill(0.0);

    if !transpose {
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[idx];
                let v = -a.values[idx];
                let p = v * xj;
                let pe = v.mul_add(xj, -p);
                let (hi, lo) = dd_add_pair(r_hi[i], r_lo[i], p, pe);
                r_hi[i] = hi;
                r_lo[i] = lo;
            }
        }
    } else {
        for j in 0..n {
            let mut acc_hi = r_hi[j];
            let mut acc_lo = r_lo[j];
            for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
                let v = -a.values[idx];
                let xi = x[a.row_idx[idx]];
                let p = v * xi;
                let pe = v.mul_add(xi, -p);
                (acc_hi, acc_lo) = dd_add_pair(acc_hi, acc_lo, p, pe);
            }
            r_hi[j] = acc_hi;
            r_lo[j] = acc_lo;
        }
    }
}

/// Computes the exact compensated double-double (~106-bit) residual `r = b - op(A) x`
/// for a general unsymmetric `CscMatrix` (`op(A) = A` when `!transpose`, `A^T` when `transpose`).
pub fn compute_residual_dd(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    transpose: bool,
) {
    let n = a.n_cols;
    debug_assert_eq!(a.n_rows, n);
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(r_hi.len(), n);
    debug_assert_eq!(r_lo.len(), n);

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified hardware FMA support.
        unsafe {
            compute_residual_dd_fma(a, x, b, r_hi, r_lo, transpose);
        }
        return;
    }

    r_hi.copy_from_slice(b);
    r_lo.fill(0.0);

    if !transpose {
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[idx];
                let (p_hi, p_lo) = two_prod(-a.values[idx], xj);
                let (hi, lo) = dd_add_pair(r_hi[i], r_lo[i], p_hi, p_lo);
                r_hi[i] = hi;
                r_lo[i] = lo;
            }
        }
    } else {
        for j in 0..n {
            let mut acc_hi = r_hi[j];
            let mut acc_lo = r_lo[j];
            for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
                let (p_hi, p_lo) = two_prod(-a.values[idx], x[a.row_idx[idx]]);
                (acc_hi, acc_lo) = dd_add_pair(acc_hi, acc_lo, p_hi, p_lo);
            }
            r_hi[j] = acc_hi;
            r_lo[j] = acc_lo;
        }
    }
}

/// Fused single-pass `ax_buf = op(A) * x` + `||op(A)||_inf` + normwise backward error,
/// cutting sparse matrix memory bandwidth in HALF on the initial residual check!
///
/// Returns `(a_inf, b_inf, backward_error)`.
fn compute_backward_error_and_inf_norm(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    row_sums: &mut [f64],
    transpose: bool,
) -> (f64, f64, f64) {
    let n = a.n_cols;
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let x_inf = vec_inf_norm(x);
    let b_inf = vec_inf_norm(b);
    if !x_inf.is_finite() || !b_inf.is_finite() {
        let a_inf = csc_op_inf_norm_with_buf(a, transpose, row_sums);
        return (a_inf, b_inf, f64::INFINITY);
    }

    let col_ptr = &a.col_ptr;
    let row_idx = &a.row_idx;
    let values = &a.values;

    let a_inf = if !transpose {
        ax_buf.fill(0.0);
        row_sums.fill(0.0);
        for j in 0..n {
            let xj = x[j];
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            if xj != 0.0 {
                for idx in start..end {
                    let i = row_idx[idx];
                    let v = values[idx];
                    ax_buf[i] += v * xj;
                    row_sums[i] += v.abs();
                }
            } else {
                for idx in start..end {
                    row_sums[row_idx[idx]] += values[idx].abs();
                }
            }
        }
        let mut max_rs = 0.0_f64;
        for &s in row_sums.iter() {
            if s > max_rs {
                max_rs = s;
            }
        }
        max_rs
    } else {
        let mut max_col = 0.0_f64;
        for j in 0..n {
            let mut sum = 0.0_f64;
            let mut col_abs = 0.0_f64;
            for idx in col_ptr[j]..col_ptr[j + 1] {
                let v = values[idx];
                sum += v * x[row_idx[idx]];
                col_abs += v.abs();
            }
            ax_buf[j] = sum;
            if col_abs > max_col {
                max_col = col_abs;
            }
        }
        max_col
    };

    let mut res_inf = 0.0_f64;
    for i in 0..n {
        let r = (ax_buf[i] - b[i]).abs();
        if !r.is_finite() {
            return (a_inf, b_inf, f64::INFINITY);
        }
        if r > res_inf {
            res_inf = r;
        }
    }

    let berr = crate::matrix::backward_error_ratio(res_inf, a_inf, x_inf, b_inf);
    (a_inf, b_inf, berr)
}

/// Computes `ax_buf = op(A) * x` and returns the normwise scaled backward error
/// using precomputed `a_inf` and `b_inf`.
#[inline]
fn compute_backward_error_with_norms(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    a_inf: f64,
    b_inf: f64,
    transpose: bool,
) -> f64 {
    let n = a.n_cols;
    if n == 0 {
        return 0.0;
    }
    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() || !b_inf.is_finite() {
        return f64::INFINITY;
    }

    if transpose {
        a.spmv_t(x, ax_buf);
    } else {
        a.spmv(x, ax_buf);
    }

    let mut res_inf = 0.0_f64;
    for i in 0..n {
        let r = (ax_buf[i] - b[i]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        if r > res_inf {
            res_inf = r;
        }
    }

    crate::matrix::backward_error_ratio(res_inf, a_inf, x_inf, b_inf)
}

/// Computes `ax_buf = op(A) * x` and returns the normwise scaled backward error
/// `||op(A) x - b||_inf / (||op(A)||_inf * ||x||_inf + ||b||_inf)`.
pub fn compute_backward_error(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    a_inf: f64,
    transpose: bool,
) -> f64 {
    let b_inf = vec_inf_norm(b);
    compute_backward_error_with_norms(a, x, b, ax_buf, a_inf, b_inf, transpose)
}

fn compute_backward_error_dd_res(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    a_inf: f64,
    b_inf: f64,
    transpose: bool,
) -> f64 {
    let n = a.n_cols;
    if n == 0 {
        return 0.0;
    }
    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() {
        return f64::INFINITY;
    }

    compute_residual_dd(a, x, b, r_hi, r_lo, transpose);

    let mut res_inf = 0.0_f64;
    for i in 0..n {
        let r = (r_hi[i] + r_lo[i]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        if r > res_inf {
            res_inf = r;
        }
    }

    crate::matrix::backward_error_ratio(res_inf, a_inf, x_inf, b_inf)
}

fn compute_backward_error_f64_res(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    r_buf: &mut [f64],
    a_inf: f64,
    b_inf: f64,
    transpose: bool,
) -> f64 {
    let n = a.n_cols;
    if n == 0 {
        return 0.0;
    }
    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() {
        return f64::INFINITY;
    }

    if transpose {
        a.spmv_t(x, r_buf);
    } else {
        a.spmv(x, r_buf);
    }

    let mut res_inf = 0.0_f64;
    for i in 0..n {
        let ri = b[i] - r_buf[i];
        r_buf[i] = ri;
        let ar = ri.abs();
        if !ar.is_finite() {
            return f64::INFINITY;
        }
        if ar > res_inf {
            res_inf = ar;
        }
    }

    crate::matrix::backward_error_ratio(res_inf, a_inf, x_inf, b_inf)
}

// ============================================================================
// 6. Iterative Refinement & Carson-Higham Preconditioned DD-GMRES(m)-IR
// ============================================================================

/// Configuration for hybrid Classical FP64 IR + Right-Preconditioned DD-GMRES(`m`)-IR.
#[derive(Clone, Debug)]
pub struct GmresIrOptions {
    /// Maximum stationary classical IR steps before checking stall condition (default: `5`).
    pub max_classical_ir_steps: usize,
    /// Stall ratio: if `trial_berr >= stall_ratio * prev_berr` while above `gmres_trigger_tol`,
    /// hand off immediately to GMRES-IR (default: `0.5`).
    pub classical_stall_ratio: f64,
    /// Fast-path stopping tolerance: zero GMRES overhead once `berr <= ir_tol` (default: `1e-12`).
    pub ir_tol: f64,
    /// Backward-error threshold above which stalled classical IR engages GMRES-IR (default: `1e-10`).
    pub gmres_trigger_tol: f64,
    /// Target backward error once GMRES-IR is engaged (default: `1e-14`).
    pub target_berr: f64,
    /// Krylov subspace dimension for restarted GMRES, clamped to 1..=n (default 15).
    pub gmres_restart: usize,
    /// Maximum outer Carson-Higham GMRES-IR iterations (default: `8`).
    pub max_gmres_outer_steps: usize,
    /// Compute outer residuals in compensated double-double (`f64-f64`) arithmetic (default: `true`).
    pub use_dd_residual: bool,
    /// Equilibrate GMRES operator via `D_r A M^{-1} D_r^{-1}` (or `D_c A^T M^{-T} D_c^{-1}`) (default: `true`).
    pub use_equilibrated_gmres: bool,
    /// Enable automatic GMRES-IR fallback when classical IR stalls (default: `true`).
    pub use_gmres_fallback: bool,
    /// Optional stagnation exit factor for full `gmres_restart`-iteration cycles (`0.0` = disabled).
    /// When `> 1.0` (used by FP32-IR), if a full `gmres_restart` cycle still leaves `berr > ir_tol`
    /// with less than this factor of improvement (e.g. `10.0`), bail immediately so the caller can
    /// upgrade to FP64 instead of burning remaining outer cycles.
    pub min_full_cycle_improvement: f64,
}

impl Default for GmresIrOptions {
    fn default() -> Self {
        Self {
            max_classical_ir_steps: 5,
            classical_stall_ratio: 0.5,
            ir_tol: 1e-12,
            gmres_trigger_tol: DEFAULT_GMRES_TRIGGER_TOL,
            target_berr: 1e-14,
            gmres_restart: 15,
            max_gmres_outer_steps: 8,
            use_dd_residual: true,
            use_equilibrated_gmres: true,
            use_gmres_fallback: true,
            min_full_cycle_improvement: 0.0,
        }
    }
}

impl GmresIrOptions {
    /// Derive [`GmresIrOptions`] from [`LuOptions`].
    pub fn from_lu_options(opts: &LuOptions) -> Self {
        let target = if opts.ir_tol > 0.0 {
            (opts.ir_tol * 0.25).min(opts.ir_tol)
        } else {
            1e-14
        };
        Self {
            max_classical_ir_steps: opts.ir_max_iters,
            ir_tol: opts.ir_tol,
            gmres_trigger_tol: opts.ir_tol,
            target_berr: target,
            use_gmres_fallback: opts.use_gmres_ir,
            ..Self::default()
        }
    }
}

/// Telemetry returned by [`solve_with_gmres_ir`] and [`solve_with_gmres_ir_ws`].
#[derive(Clone, Debug, Default)]
pub struct GmresIrReport {
    pub initial_berr: f64,
    pub post_classical_berr: f64,
    pub final_berr: f64,
    pub final_berr_dd: f64,
    pub classical_ir_steps: usize,
    pub gmres_invoked: bool,
    pub gmres_outer_steps: usize,
    pub gmres_total_inner_iters: usize,
    pub gmres_reorth_count: usize,
    pub direct_solve_ms: f64,
    pub classical_ir_ms: f64,
    pub gmres_ir_ms: f64,
}

/// Classical Gram-Schmidt twice (CGS2). For long bases the two projections
/// require four parallel sweeps, independent of the number of columns.
/// Fixed row tiles keep each segment of w hot and the reduction order
/// independent of worker assignment.
fn project_twice(
    basis: &[f64],
    w: &mut [f64],
    h: &mut [f64],
    scratch: &mut Vec<f64>,
    pool: &DagPool,
) -> f64 {
    const TILE: usize = 8192;
    let n = w.len();
    let cols = h.len();
    let parts = n.div_ceil(TILE);
    let len = parts * cols;
    scratch.resize(len + cols, 0.);
    let (partial, coeff) = scratch.split_at_mut(len);
    h.fill(0.);
    for _ in 0..2 {
        crate::parallel::for_chunks_mut(pool, partial, cols, |offset, dots| {
            let first = offset / cols * TILE;
            let block = &w[first..(first + TILE).min(n)];
            for (j, dot) in dots.iter_mut().enumerate() {
                let p = j * n + first;
                *dot = dot_product(&basis[p..p + block.len()], block);
            }
        });
        coeff.fill(0.);
        for tile in partial.chunks_exact(cols) {
            for (d, v) in coeff.iter_mut().zip(tile) {
                *d += *v;
            }
        }
        for (sum, &v) in h.iter_mut().zip(coeff.iter()) {
            *sum += v;
        }
        crate::parallel::for_chunks_mut(pool, w, TILE, |offset, dst| {
            for (j, &alpha) in coeff.iter().enumerate() {
                if alpha == 0. {
                    continue;
                }
                let p = j * n + offset;
                let src = &basis[p..p + dst.len()];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d -= alpha * s;
                }
            }
        });
    }
    l2_norm_safe(w)
}

/// Execute one cycle of right-preconditioned GMRES(`m`) solving `op(A) dx = r`,
/// optionally left-equilibrated by `D` (`D = D_r` for `A`, `D = D_c` for `A^T`):
/// `(D op(A) M^{-1} D^{-1}) u = D r`, `dx = M^{-1} D^{-1} u`.
///
/// Uses modified Gram-Schmidt with DGKS reorthogonalization, or CGS2 for
/// large parallel projections. The small QR factor uses Givens rotations.
#[allow(clippy::too_many_arguments)]
fn gmres_cycle<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    r: &[f64],
    dx_out: &mut [f64],
    inner_rel_tol: f64,
    equilibrate: bool,
    transpose: bool,
    pool: Option<&DagPool>,
    gws: &mut GmresWorkspace,
    solve_ws: &mut SolveWorkspace,
) -> Result<(usize, usize, f64), LuError> {
    let n = gws.n;
    let m = gws.m;
    let ld_h = m + 1;
    let left_scale = if transpose {
        factors.col_scale()
    } else {
        factors.row_scale()
    };
    let use_scale = equilibrate && left_scale.len() == n;

    // 1. Initialize v_0 = D * r / ||D * r||_2
    {
        let v0 = &mut gws.v[0..n];
        if use_scale {
            for i in 0..n {
                v0[i] = left_scale[i] * r[i];
            }
        } else {
            v0.copy_from_slice(r);
        }
    }

    let beta = l2_norm_safe(&gws.v[0..n]);
    if beta == 0.0 || !beta.is_finite() {
        dx_out.fill(0.0);
        return Ok((0, 0, if beta == 0.0 { 0.0 } else { f64::INFINITY }));
    }

    let inv_beta = 1.0 / beta;
    for val in &mut gws.v[0..n] {
        *val *= inv_beta;
    }

    gws.h[..(m + 1) * m].fill(0.0);
    gws.g[..m + 1].fill(0.0);
    gws.g[0] = beta;

    let mut k_done = 0usize;
    let mut reorth_count = 0usize;

    for j in 0..m {
        // 2. Right preconditioner apply: z_j = M^{-1} (D^{-1} v_j) [or M^{-1} v_j when !use_scale].
        //    Passing `apply_left_scale = !use_scale` cancels `D * D^{-1}` analytically with zero
        //    division and zero overflow/underflow!
        {
            let vj = &gws.v[j * n..(j + 1) * n];
            if gws.z.len() < (j + 1) * n {
                gws.z.resize((j + 1) * n, 0.);
            }
            let zj = &mut gws.z[j * n..(j + 1) * n];
            if transpose {
                factors.solve_transpose_once_par_ws(vj, zj, !use_scale, pool, solve_ws)?;
            } else {
                factors.solve_once_par_ws(vj, zj, !use_scale, pool, solve_ws)?;
            }
        }

        if !gws.z[j * n..(j + 1) * n].iter().all(|v| v.is_finite()) {
            break;
        }

        // 3. Sparse matvec: w = D * (op(A) * z_j)
        if transpose {
            a.spmv_t(&gws.z[j * n..(j + 1) * n], &mut gws.w[..n]);
        } else {
            a.spmv(&gws.z[j * n..(j + 1) * n], &mut gws.w[..n]);
        }
        if use_scale {
            for i in 0..n {
                gws.w[i] *= left_scale[i];
            }
        }

        let w_norm_before = l2_norm_safe(&gws.w[..n]);
        if !w_norm_before.is_finite() {
            break;
        }

        // 4. Modified Gram-Schmidt with DGKS reorthogonalization
        let h_col = &mut gws.h[j * ld_h..(j + 1) * ld_h];
        let h_next = if let Some(pool) = pool.filter(|p| p.num_threads() > 1 && n >= 65536 && j > 0)
        {
            reorth_count += 1;
            project_twice(
                &gws.v[..(j + 1) * n],
                &mut gws.w[..n],
                &mut h_col[..=j],
                &mut gws.projections,
                pool,
            )
        } else {
            for i in 0..=j {
                let vi = &gws.v[i * n..(i + 1) * n];
                let hij = dot_product(vi, &gws.w[..n]);
                h_col[i] = hij;
                if hij != 0.0 {
                    for (wi, &vii) in gws.w[..n].iter_mut().zip(vi.iter()) {
                        *wi -= hij * vii;
                    }
                }
            }

            let mut h_next = l2_norm_safe(&gws.w[..n]);
            if h_next < 0.707_106_781_186_547_6 * w_norm_before {
                reorth_count += 1;
                for i in 0..=j {
                    let vi = &gws.v[i * n..(i + 1) * n];
                    let corr = dot_product(vi, &gws.w[..n]);
                    h_col[i] += corr;
                    if corr != 0.0 {
                        for (wi, &vii) in gws.w[..n].iter_mut().zip(vi.iter()) {
                            *wi -= corr * vii;
                        }
                    }
                }
                h_next = l2_norm_safe(&gws.w[..n]);
            }

            h_next
        };
        if !h_next.is_finite() {
            break;
        }
        h_col[j + 1] = h_next;

        // 5. Normalize v_{j+1} unless happy breakdown
        let happy_breakdown = h_next <= 1e-16 * w_norm_before || h_next == 0.0;
        if !happy_breakdown {
            let inv_h = 1.0 / h_next;
            if gws.v.len() < (j + 2) * n {
                gws.v.resize((j + 2) * n, 0.);
            }
            let v_next = &mut gws.v[(j + 1) * n..(j + 2) * n];
            for (dst, &src) in v_next.iter_mut().zip(gws.w[..n].iter()) {
                *dst = src * inv_h;
            }
        }

        // 6. Apply prior Givens rotations to column j of H
        for i in 0..j {
            let temp = gws.cs[i] * h_col[i] + gws.sn[i] * h_col[i + 1];
            h_col[i + 1] = -gws.sn[i] * h_col[i] + gws.cs[i] * h_col[i + 1];
            h_col[i] = temp;
        }

        // 7. Compute and apply new Givens rotation
        let (c, s, r_diag) = givens_rotation(h_col[j], h_col[j + 1]);
        gws.cs[j] = c;
        gws.sn[j] = s;
        h_col[j] = r_diag;
        h_col[j + 1] = 0.0;

        let g_j = gws.g[j];
        gws.g[j] = c * g_j;
        gws.g[j + 1] = -s * g_j;

        k_done = j + 1;

        let rel_res = gws.g[j + 1].abs() / beta;
        if happy_breakdown || rel_res <= inner_rel_tol {
            break;
        }
    }

    if k_done == 0 {
        dx_out.fill(0.0);
        return Ok((0, reorth_count, 1.0));
    }

    // Drop trailing near-zero diagonal entries of R
    let mut k_eff = k_done;
    while k_eff > 0 {
        let diag = gws.h[(k_eff - 1) * ld_h + (k_eff - 1)];
        if diag.abs() > 1e-300 && diag.is_finite() {
            break;
        }
        k_eff -= 1;
    }
    if k_eff == 0 {
        dx_out.fill(0.0);
        return Ok((k_done, reorth_count, 1.0));
    }

    // Back-substitution on upper triangular R
    for i in 0..k_eff {
        gws.y_ls[i] = gws.g[i];
    }
    for j in (0..k_eff).rev() {
        let diag = gws.h[j * ld_h + j];
        let yj = gws.y_ls[j] / diag;
        gws.y_ls[j] = yj;
        for i in 0..j {
            gws.y_ls[i] -= gws.h[j * ld_h + i] * yj;
        }
    }

    // Form correction dx = sum_{j=0..k_eff} y_j * z_j
    dx_out.fill(0.0);
    for j in 0..k_eff {
        let yj = gws.y_ls[j];
        if yj != 0.0 && yj.is_finite() {
            let zj = &gws.z[j * n..(j + 1) * n];
            for (dst, &zv) in dx_out.iter_mut().zip(zj.iter()) {
                *dst += yj * zv;
            }
        }
    }

    let final_rel_res = gws.g[k_eff].abs() / beta;
    Ok((k_done, reorth_count, final_rel_res))
}

// A batched solve already has a direct solution in x. Keep it as the
// starting iterate instead of solving the same column a second time.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InitialSolve {
    Direct,
    WithReport,
    Mixed,
    FromBatch { mixed: bool },
}

#[derive(Clone, Copy)]
enum Correction {
    Classical,
    Compensated,
    UnresolvedRows(f64),
}

// Leave the candidate in r_buf for the caller's residual check. The
// previous solution is untouched if either the solve or the check fails.
// Return whether restricting the correction changed any nonzero entries.
#[allow(clippy::too_many_arguments)]
fn classical_trial<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &[f64],
    transpose: bool,
    correction: Correction,
    pool: Option<&DagPool>,
    ws: &mut SolveWorkspace,
) -> Result<bool, LuError> {
    let n = b.len();
    let mut filtered = false;
    let mut r = std::mem::take(&mut ws.r_buf);
    let mut dx = std::mem::take(&mut ws.dx_buf);
    if r.len() < n {
        r.resize(n, 0.);
    }
    if dx.len() < n {
        dx.resize(n, 0.);
    }
    if !matches!(correction, Correction::Classical) {
        compute_residual_dd(a, x, b, &mut r[..n], &mut dx[..n], transpose);
        for (hi, &lo) in r[..n].iter_mut().zip(&dx) {
            *hi += lo;
        }
        if let Correction::UnresolvedRows(cutoff) = correction {
            // Large absolute residuals can come from cancellation in rows
            // that already meet the target. Exclude these from this correction
            // only. Re-evaluate the trial against every original equation.
            crate::refinement::row_scales(
                &a.col_ptr,
                &a.row_idx,
                &a.values,
                x,
                b,
                transpose,
                cutoff,
                |i| r[i].abs(),
                f64::abs,
                &mut ws.row_sums[..n],
            );
            for (ri, &den) in r[..n].iter_mut().zip(&ws.row_sums) {
                if *ri != 0. && den >= 0. && ri.abs() <= cutoff * den.min(f64::MAX) {
                    *ri = 0.;
                    filtered = true;
                }
            }
        }
    } else {
        for i in 0..n {
            r[i] = b[i] - ws.ax_buf[i];
        }
    }
    let solved = if transpose {
        factors.solve_transpose_once_par_ws(&r[..n], &mut dx[..n], true, pool, ws)
    } else {
        factors.solve_once_par_ws(&r[..n], &mut dx[..n], true, pool, ws)
    };
    ws.r_buf = r;
    ws.dx_buf = dx;
    solved?;
    for (i, &xi) in x.iter().enumerate() {
        ws.r_buf[i] = xi + ws.dx_buf[i];
    }
    Ok(filtered)
}

fn checked_rows(
    a: &CscMatrix,
    x: &[f64],
    b: &[f64],
    ax: &[f64],
    transpose: bool,
    tol: f64,
    scale: &mut [f64],
) -> crate::refinement::RowError {
    // |b_i| alone is a lower bound for the full denominator. A check
    // against max |b_i| would miss small, completely unsatisfied equations.
    if b.iter()
        .zip(ax)
        .all(|(&bi, &ai)| (bi - ai).abs() <= tol * bi.abs())
    {
        return crate::refinement::RowError::default();
    }
    crate::refinement::row_error(
        &a.col_ptr,
        &a.row_idx,
        &a.values,
        x,
        b,
        transpose,
        tol,
        |i| (b[i] - ax[i]).abs(),
        f64::abs,
        scale,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_with_gmres_ir_core<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    transpose: bool,
    start: InitialSolve,
    pool: Option<&DagPool>,
    cached_a_inf: &mut Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    let (mut report, a_inf, b_inf) = solve_normwise(
        a,
        factors,
        b,
        x,
        opts,
        transpose,
        start,
        pool,
        *cached_a_inf,
        ws,
    )?;
    // The first residual and the matrix norm share one sparse pass.
    // A direct solve without refinement deliberately computes neither.
    if start != InitialSolve::Direct || opts.max_classical_ir_steps > 0 {
        *cached_a_inf = Some(a_inf);
    }
    let n = b.len();
    let mut eta = report.final_berr;
    let mut steps = report.classical_ir_steps + report.gmres_outer_steps;
    let mixed = matches!(
        start,
        InitialSolve::Mixed | InitialSolve::FromBatch { mixed: true }
    );
    if n == 0
        || !mixed && report.classical_ir_steps >= opts.max_classical_ir_steps
        || !eta.is_finite()
        || !(eta <= opts.ir_tol)
    {
        return Ok((steps, eta, report));
    }
    // A normwise pass always leaves ax_buf at the returned iterate, including
    // after GMRES restores its best candidate. Use only the remaining budget.
    let tol = crate::refinement::row_target(opts.ir_tol);
    let mut row = checked_rows(
        a,
        x,
        b,
        &ws.ax_buf[..n],
        transpose,
        tol,
        &mut ws.row_sums[..n],
    );
    if row.relative <= tol {
        return Ok((steps, eta, report));
    }
    let started = Instant::now();
    // A compensated residual can reveal rounding noise that was hidden by
    // the initial sparse product. Keep already accurate equations out of
    // the correction and retry with the full residual only on stagnation.
    let restricted = Correction::UnresolvedRows(crate::refinement::correction_cutoff(tol));
    let mut correction = restricted;
    while report.classical_ir_steps < opts.max_classical_ir_steps {
        let Ok(filtered) = classical_trial(a, factors, b, x, transpose, correction, pool, ws)
        else {
            break;
        };
        report.classical_ir_steps += 1;
        steps += 1;
        let trial = &ws.r_buf[..n];
        let new_eta = compute_backward_error_with_norms(
            a,
            trial,
            b,
            &mut ws.ax_buf[..n],
            a_inf,
            b_inf,
            transpose,
        );
        let next = if new_eta.is_finite() && new_eta <= opts.ir_tol {
            checked_rows(
                a,
                trial,
                b,
                &ws.ax_buf[..n],
                transpose,
                tol,
                &mut ws.row_sums[..n],
            )
        } else {
            crate::refinement::RowError::INVALID
        };
        if !next.improves(row) {
            if filtered {
                // Both paths rebuild the residual at the last accepted x.
                correction = Correction::Compensated;
                continue;
            }
            break;
        }
        correction = restricted;
        x.copy_from_slice(trial);
        eta = new_eta;
        row = next;
        report.final_berr = eta;
        if report.gmres_invoked {
            report.final_berr_dd = compute_backward_error_dd_res(
                a,
                x,
                b,
                &mut ws.r_buf[..n],
                &mut ws.row_sums[..n],
                a_inf,
                b_inf,
                transpose,
            );
        } else {
            report.post_classical_berr = eta;
            report.final_berr_dd = eta;
        }
        if row.relative <= tol {
            break;
        }
    }
    report.classical_ir_ms += started.elapsed().as_secs_f64() * 1000.;
    if mixed && row.relative > tol {
        return Err(LuError::NumericalBreakdown(format!(
            "FP32-IR stopped at row error {:e} above {tol:e}",
            row.relative
        )));
    }
    Ok((steps, eta, report))
}

/// Core hybrid Classical IR + Carson-Higham DD-GMRES(`m`)-IR solver reusing `ws`.
#[allow(clippy::too_many_arguments)]
fn solve_normwise<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    transpose: bool,
    start: InitialSolve,
    pool: Option<&DagPool>,
    cached_a_inf: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(GmresIrReport, f64, f64), LuError> {
    let n = a.n_cols;
    if !a.is_square() || factors.dim() != n || b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_with_ir dimension mismatch: A={}x{}, factor={}, b={}, x={}",
            a.n_rows,
            a.n_cols,
            factors.dim(),
            b.len(),
            x.len()
        )));
    }

    let mut report = GmresIrReport::default();
    if n == 0 {
        return Ok((report, 0., 0.));
    }
    check_rhs_finite(b)?;

    // ------------------------------------------------------------------------
    // Stage 1: Initial direct solve (zero-overhead fast path when ir_max_iters == 0)
    // ------------------------------------------------------------------------
    let zero_steps_fast = start == InitialSolve::Direct && opts.max_classical_ir_steps == 0;
    let t_direct = if zero_steps_fast {
        None
    } else {
        Some(Instant::now())
    };

    if !matches!(start, InitialSolve::FromBatch { .. }) {
        if transpose {
            factors.solve_transpose_once_par_ws(b, x, true, pool, ws)?;
        } else {
            factors.solve_once_par_ws(b, x, true, pool, ws)?;
        }
    }

    if zero_steps_fast {
        return Ok((report, 0., 0.));
    }

    ws.ensure_ir(n, 0);
    let (a_inf, b_inf, mut best_berr) = if let Some(cached) = cached_a_inf {
        let b_inf = vec_inf_norm(b);
        let berr = compute_backward_error_with_norms(
            a,
            x,
            b,
            &mut ws.ax_buf[..n],
            cached,
            b_inf,
            transpose,
        );
        (cached, b_inf, berr)
    } else {
        compute_backward_error_and_inf_norm(
            a,
            x,
            b,
            &mut ws.ax_buf[..n],
            &mut ws.row_sums[..n],
            transpose,
        )
    };

    if let Some(t0) = t_direct {
        report.direct_solve_ms = t0.elapsed().as_secs_f64() * 1e3;
    }
    report.initial_berr = best_berr;
    report.post_classical_berr = best_berr;
    report.final_berr = best_berr;
    report.final_berr_dd = best_berr;

    // Fast exit: zero IR/GMRES overhead when direct solve already meets `ir_tol`!
    if best_berr <= opts.ir_tol {
        return Ok((report, a_inf, b_inf));
    }

    // ------------------------------------------------------------------------
    // Stage 2: Classical Stationary FP64 Iterative Refinement (strictly monotone)
    // ------------------------------------------------------------------------
    let t_classical = Instant::now();
    let mut classical_steps = 0usize;

    if best_berr.is_finite() && opts.max_classical_ir_steps > 0 {
        for _ in 0..opts.max_classical_ir_steps {
            let prev_berr = best_berr;

            if classical_trial(a, factors, b, x, transpose, Correction::Classical, pool, ws)
                .is_err()
            {
                break;
            }
            let trial_berr = compute_backward_error_with_norms(
                a,
                &ws.r_buf[..n],
                b,
                &mut ws.ax_buf[..n],
                a_inf,
                b_inf,
                transpose,
            );
            classical_steps += 1;

            if trial_berr < best_berr {
                x.copy_from_slice(&ws.r_buf[..n]);
                best_berr = trial_berr;

                if best_berr <= opts.ir_tol {
                    break;
                }
                // Rate-based stall handoff to GMRES-IR when convergence slows down.
                if opts.use_gmres_fallback
                    && trial_berr >= opts.classical_stall_ratio * prev_berr
                    && trial_berr > opts.gmres_trigger_tol
                {
                    break;
                }
            } else {
                // Reject steps that do not improve the residual.
                break;
            }
        }
    }

    report.classical_ir_ms = t_classical.elapsed().as_secs_f64() * 1e3;
    report.classical_ir_steps = classical_steps;
    report.post_classical_berr = best_berr;
    report.final_berr = best_berr;
    report.final_berr_dd = best_berr;

    if !b_inf.is_finite() {
        return Err(LuError::InvalidMatrix(
            "non-finite RHS norm in iterative refinement".into(),
        ));
    }
    if !opts.use_gmres_fallback
        || best_berr <= opts.gmres_trigger_tol
        || opts.max_gmres_outer_steps == 0
    {
        return Ok((report, a_inf, b_inf));
    }

    // ------------------------------------------------------------------------
    // Stage 3: Carson & Higham (2018) Right-Preconditioned Equilibrated DD-GMRES(m)-IR
    // ------------------------------------------------------------------------
    let t_gmres = Instant::now();
    report.gmres_invoked = true;

    let left_scale = if transpose {
        factors.col_scale()
    } else {
        factors.row_scale()
    };
    let mut equil_active = opts.use_equilibrated_gmres && left_scale.len() == n;
    let mut tried_unequilibrated = !equil_active;

    // Safeguard: if direct solve blew up (`> 1.0` or non-finite), restart GMRES-IR cleanly from 0.
    if !best_berr.is_finite() || best_berr > 1.0 {
        x.fill(0.0);
    }

    let gmres_m = opts.gmres_restart.clamp(1, n);
    ws.ensure_gmres(n, gmres_m, opts.use_dd_residual);

    let weighted_l2_norm = |r: &[f64], eq: bool| -> f64 {
        if eq {
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                let av = (left_scale[i] * r[i]).abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 || !max_abs.is_finite() {
                return max_abs;
            }
            let inv = 1.0 / max_abs;
            let mut sum = 0.0_f64;
            for i in 0..n {
                let s = (left_scale[i] * r[i]) * inv;
                sum += s * s;
            }
            max_abs * sum.sqrt()
        } else {
            l2_norm_safe(r)
        }
    };

    // Temporarily move GMRES-IR buffers out of `ws` so `ws` can be passed mutably into
    // `factors.solve_once_ws(...)` inside `gmres_cycle` with zero reallocations!
    let mut gws = ws.gmres.take().expect("gmres workspace initialized");
    let mut r_hi = std::mem::take(&mut ws.r_buf);
    let mut dx = std::mem::take(&mut ws.dx_buf);
    let mut x_trial = std::mem::take(&mut ws.row_sums);
    let mut x_best = std::mem::take(&mut ws.x_best);
    let mut r_trial_hi = std::mem::take(&mut ws.r_trial_hi);
    let mut r_lo = std::mem::take(&mut ws.r_lo);
    let mut r_trial_lo = std::mem::take(&mut ws.r_trial_lo);

    // Use fast f64 residual while `best_berr > 1e-13` (10x faster than double-double SpMV on
    // large matrices like `pre2`), escalating to exact 106-bit DD residual only when needed.
    let mut use_dd_now = opts.use_dd_residual && (!best_berr.is_finite() || best_berr <= 1e-13 || opts.target_berr < 1e-13);

    let mut cur_berr = if use_dd_now {
        compute_backward_error_dd_res(
            a,
            x,
            b,
            &mut r_hi[..n],
            &mut r_lo[..n],
            a_inf,
            b_inf,
            transpose,
        )
    } else {
        compute_backward_error_f64_res(a, x, b, &mut r_hi[..n], a_inf, b_inf, transpose)
    };

    if !cur_berr.is_finite() {
        x.fill(0.0);
        r_hi[..n].copy_from_slice(b);
        if opts.use_dd_residual {
            r_lo[..n].fill(0.0);
        }
        cur_berr = if b_inf == 0.0 { 0.0 } else { 1.0 };
    }

    x_best[..n].copy_from_slice(x);
    let mut best_berr_work = cur_berr;
    let mut cur_eq_norm = weighted_l2_norm(&r_hi[..n], equil_active);

    let mut outer_steps = 0usize;
    let mut total_inner_iters = 0usize;
    let mut total_reorth = 0usize;
    let mut stale_cycles = 0usize;

    for _ in 0..opts.max_gmres_outer_steps {
        let prev_cycle_berr = best_berr_work;
        let inner_rel_tol = if best_berr_work > opts.target_berr {
            (opts.target_berr / cur_berr.max(1e-300) * 0.2).clamp(1e-12, 0.05)
        } else {
            1e-4
        };

        let cycle_res = gmres_cycle(
            a,
            factors,
            &r_hi[..n],
            &mut dx[..n],
            inner_rel_tol,
            equil_active,
            transpose,
            pool,
            &mut gws,
            ws,
        );
        let (inner_iters, reorth, _inner_res) = match cycle_res {
            Ok(v) => v,
            Err(_) => break,
        };
        total_inner_iters += inner_iters;
        total_reorth += reorth;

        if inner_iters == 0 {
            if equil_active && !tried_unequilibrated && best_berr_work > opts.ir_tol {
                equil_active = false;
                tried_unequilibrated = true;
                use_dd_now = opts.use_dd_residual;
                x.copy_from_slice(&x_best[..n]);
                cur_berr = if use_dd_now {
                    compute_backward_error_dd_res(
                        a,
                        x,
                        b,
                        &mut r_hi[..n],
                        &mut r_lo[..n],
                        a_inf,
                        b_inf,
                        transpose,
                    )
                } else {
                    compute_backward_error_f64_res(a, x, b, &mut r_hi[..n], a_inf, b_inf, transpose)
                };
                cur_eq_norm = weighted_l2_norm(&r_hi[..n], false);
                stale_cycles = 0;
                continue;
            }
            break;
        }

        for i in 0..n {
            x_trial[i] = x[i] + dx[i];
        }

        let trial_berr = if use_dd_now {
            compute_backward_error_dd_res(
                a,
                &x_trial[..n],
                b,
                &mut r_trial_hi[..n],
                &mut r_trial_lo[..n],
                a_inf,
                b_inf,
                transpose,
            )
        } else {
            compute_backward_error_f64_res(
                a,
                &x_trial[..n],
                b,
                &mut r_trial_hi[..n],
                a_inf,
                b_inf,
                transpose,
            )
        };
        let trial_eq_norm = weighted_l2_norm(&r_trial_hi[..n], equil_active);
        outer_steps += 1;

        let berr_improved_best = trial_berr < best_berr_work;
        let eq_improved = trial_eq_norm < 0.99 * cur_eq_norm && trial_berr.is_finite();

        if berr_improved_best {
            x_best[..n].copy_from_slice(&x_trial[..n]);
            best_berr_work = trial_berr;
        }

        if opts.min_full_cycle_improvement > 1.0
            && inner_iters >= gmres_m
            && best_berr_work > opts.ir_tol
            && !(best_berr_work * opts.min_full_cycle_improvement <= prev_cycle_berr)
        {
            break;
        }

        if berr_improved_best || eq_improved {
            x.copy_from_slice(&x_trial[..n]);
            r_hi[..n].copy_from_slice(&r_trial_hi[..n]);
            if use_dd_now {
                r_lo[..n].copy_from_slice(&r_trial_lo[..n]);
            }
            cur_berr = trial_berr;
            cur_eq_norm = trial_eq_norm;
            stale_cycles = 0;

            if best_berr_work <= opts.target_berr {
                break;
            }
        } else {
            stale_cycles += 1;
            if !use_dd_now && opts.use_dd_residual && best_berr_work > opts.ir_tol {
                use_dd_now = true;
                x.copy_from_slice(&x_best[..n]);
                cur_berr = compute_backward_error_dd_res(
                    a,
                    x,
                    b,
                    &mut r_hi[..n],
                    &mut r_lo[..n],
                    a_inf,
                    b_inf,
                    transpose,
                );
                cur_eq_norm = weighted_l2_norm(&r_hi[..n], equil_active);
                stale_cycles = 0;
                continue;
            }
            // On matrices with 20-decade D_r scaling (e.g. lhr71), equilibrated GMRES
            // minimizes ||D_r r||_2 and can stall before unweighted ||r||_inf reaches ir_tol.
            // Switch to unweighted right-preconditioned GMRES from x_best to polish remaining rows!
            if equil_active && !tried_unequilibrated && best_berr_work > opts.ir_tol {
                equil_active = false;
                tried_unequilibrated = true;
                use_dd_now = opts.use_dd_residual;
                x.copy_from_slice(&x_best[..n]);
                cur_berr = if use_dd_now {
                    compute_backward_error_dd_res(
                        a,
                        x,
                        b,
                        &mut r_hi[..n],
                        &mut r_lo[..n],
                        a_inf,
                        b_inf,
                        transpose,
                    )
                } else {
                    compute_backward_error_f64_res(a, x, b, &mut r_hi[..n], a_inf, b_inf, transpose)
                };
                cur_eq_norm = weighted_l2_norm(&r_hi[..n], false);
                stale_cycles = 0;
                continue;
            }
            if stale_cycles >= 1 {
                break;
            }
        }
    }

    // Restore best iterate (monotone guarantee) and put all workspace buffers back.
    x.copy_from_slice(&x_best[..n]);
    ws.gmres = Some(gws);
    ws.r_buf = r_hi;
    ws.dx_buf = dx;
    ws.row_sums = x_trial;
    ws.x_best = x_best;
    ws.r_trial_hi = r_trial_hi;
    ws.r_lo = r_lo;
    ws.r_trial_lo = r_trial_lo;

    // Report standard `f64` normwise backward error for apples-to-apples reporting.
    let final_berr_f64 = compute_backward_error(a, x, b, &mut ws.ax_buf[..n], a_inf, transpose);

    report.gmres_ir_ms = t_gmres.elapsed().as_secs_f64() * 1e3;
    report.gmres_outer_steps = outer_steps;
    report.gmres_total_inner_iters = total_inner_iters;
    report.gmres_reorth_count = total_reorth;
    report.final_berr = final_berr_f64;
    report.final_berr_dd = best_berr_work;

    Ok((report, a_inf, b_inf))
}

// ============================================================================
// 7. Public Iterative Refinement & GMRES-IR Entry Points
// ============================================================================

/// Solve `A x = b` (or `A^T x = b` when `transpose == true`) with full hybrid Classical IR +
/// Carson-Higham DD-GMRES(`m`)-IR telemetry, reusing caller-owned [`SolveWorkspace`].
pub fn solve_with_gmres_ir_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    transpose: bool,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_with_gmres_ir_core(
        a,
        factors,
        b,
        x,
        opts,
        transpose,
        InitialSolve::WithReport,
        None,
        &mut None,
        ws,
    )
}

/// Parallel-aware [`solve_with_gmres_ir_ws`] accepting an optional [`DagPool`] and cached
/// `||op(A)||_inf` norm so both direct triangular solves and GMRES preconditioner calls run
/// in parallel.
#[allow(clippy::too_many_arguments)]
pub fn solve_with_gmres_ir_par_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    transpose: bool,
    pool: Option<&DagPool>,
    mut cached_a_inf: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_with_gmres_ir_core(
        a,
        factors,
        b,
        x,
        opts,
        transpose,
        InitialSolve::WithReport,
        pool,
        &mut cached_a_inf,
        ws,
    )
}

/// Solve `A x = b` with full hybrid Classical IR + DD-GMRES-IR telemetry.
pub fn solve_with_gmres_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    let mut ws = SolveWorkspace::new();
    solve_with_gmres_ir_ws(a, factors, b, x, opts, false, &mut ws)
}

/// Guard against silently returning a catastrophically inaccurate solution when IR is enabled.
#[inline]
fn check_ir_converged(berr: f64, opts: &LuOptions) -> Result<(), LuError> {
    if opts.ir_max_iters == 0 {
        return Ok(());
    }
    let fail_tol = opts.ir_tol.max(1e-4);
    if !berr.is_finite() || berr > fail_tol {
        return Err(LuError::NumericalBreakdown(format!(
            "iterative refinement failed to converge: backward error {berr:.3e} exceeds {fail_tol:.1e}"
        )));
    }
    Ok(())
}

/// Parallel-aware IR + GMRES-IR solver with optional cached `||op(A)||_inf` norm.
#[allow(clippy::too_many_arguments)]
pub fn solve_with_ir_par_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    pool: Option<&DagPool>,
    mut cached_a_inf: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64), LuError> {
    let (steps, berr, _) =
        solve_direct_ir(a, factors, b, x, opts, false, pool, &mut cached_a_inf, ws)?;
    Ok((steps, berr))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_direct_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    transpose: bool,
    pool: Option<&DagPool>,
    cached_norm: &mut Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    let gmres_opts = GmresIrOptions::from_lu_options(opts);
    let (steps, berr, report) = solve_with_gmres_ir_core(
        a,
        factors,
        b,
        x,
        &gmres_opts,
        transpose,
        InitialSolve::Direct,
        pool,
        cached_norm,
        ws,
    )?;
    check_ir_converged(berr, opts)?;
    Ok((steps, berr, report))
}

/// Parallel-aware transpose IR + GMRES-IR solver with optional cached `||A^T||_inf`.
#[allow(clippy::too_many_arguments)]
pub fn solve_transpose_with_ir_par_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    pool: Option<&DagPool>,
    mut cached_a_one: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64), LuError> {
    let (steps, berr, _) =
        solve_direct_ir(a, factors, b, x, opts, true, pool, &mut cached_a_one, ws)?;
    Ok((steps, berr))
}

/// Solve `A x = b` with iterative refinement (and automatic GMRES-IR fallback when
/// `opts.use_gmres_ir` is enabled), reusing `ws`.
///
/// When `opts.ir_max_iters == 0`, bypasses `inf_norm` and `spmv` completely and returns `(0, 0.0)`.
pub fn solve_with_ir_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64), LuError> {
    solve_with_ir_par_ws(a, factors, b, x, opts, None, None, ws)
}

/// Solve `A x = b` with iterative refinement (allocates a temporary workspace).
pub fn solve_with_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
) -> Result<(usize, f64), LuError> {
    let mut ws = SolveWorkspace::new();
    solve_with_ir_ws(a, factors, b, x, opts, &mut ws)
}

/// Solve `A^T x = b` with iterative refinement (and automatic GMRES-IR fallback), reusing `ws`.
pub fn solve_transpose_with_ir_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64), LuError> {
    solve_transpose_with_ir_par_ws(a, factors, b, x, opts, None, None, ws)
}

/// Solve `A^T x = b` with iterative refinement.
pub fn solve_transpose_with_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
) -> Result<(usize, f64), LuError> {
    let mut ws = SolveWorkspace::new();
    solve_transpose_with_ir_ws(a, factors, b, x, opts, &mut ws)
}

/// Solve `A X = B` for `nrhs` column-major right-hand sides using BLAS-3 multi-RHS solve
/// followed by independent normwise and row checks for each column.
///
/// Returns `(max_ir_iters, worst_berr)` across all `nrhs` columns.
pub fn solve_multi_rhs_with_ir_ws<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64), LuError> {
    solve_batch_with_ir(a, factors, b, x, nrhs, opts, ws, false, &mut None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_batch_with_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
    mixed: bool,
    cached_norm: &mut Option<f64>,
) -> Result<(usize, f64), LuError> {
    let n = a.n_cols;
    let total = n.saturating_mul(nrhs);
    if !a.is_square() || factors.dim() != n || b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_multi_rhs_with_ir_ws mismatch: A={}x{}, factor={}, nrhs={nrhs}, b={}, x={}",
            a.n_rows,
            a.n_cols,
            factors.dim(),
            b.len(),
            x.len()
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok((0, 0.0));
    }
    check_rhs_finite(b)?;
    if nrhs == 1 && !mixed {
        let (steps, berr, _) =
            solve_direct_ir(a, factors, b, x, opts, false, None, cached_norm, ws)?;
        return Ok((steps, berr));
    }

    // 1. Fast BLAS-3 multi-RHS direct solve across all `nrhs` columns simultaneously.
    factors.solve_multi_rhs_once_ws(b, x, nrhs, ws)?;
    if opts.ir_max_iters == 0 {
        return Ok((0, 0.0));
    }

    let gmres_opts = GmresIrOptions::from_lu_options(opts);

    let mut max_steps = 0usize;
    let mut worst_berr = 0.0_f64;

    // 2. Check each column and use its existing solution for any corrections.
    for c in 0..nrhs {
        let b_col = &b[c * n..(c + 1) * n];
        let x_col = &mut x[c * n..(c + 1) * n];
        let (steps, berr, _) = solve_with_gmres_ir_core(
            a,
            factors,
            b_col,
            x_col,
            &gmres_opts,
            false,
            InitialSolve::FromBatch { mixed },
            None,
            cached_norm,
            ws,
        )?;
        if steps > max_steps {
            max_steps = steps;
        }
        check_ir_converged(berr, opts)?;
        if berr > worst_berr {
            worst_berr = berr;
        }
    }

    check_ir_converged(worst_berr, opts)?;
    Ok((max_steps, worst_berr))
}

/// Solve `A X = B` for `nrhs` column-major right-hand sides with iterative refinement.
pub fn solve_multi_rhs_with_ir<F: LinearFactor + ?Sized>(
    a: &CscMatrix,
    factors: &F,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    opts: &LuOptions,
) -> Result<(usize, f64), LuError> {
    let mut ws = SolveWorkspace::new();
    solve_multi_rhs_with_ir_ws(a, factors, b, x, nrhs, opts, &mut ws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;
    use crate::numeric::gp_lu::{GpPivotPolicy, GpWorkspace, gp_factor_into};
    use crate::numeric::klu_block::{KluFactorHooks, KluWorkspace, klu_factor_blocks};
    use crate::numeric::multifrontal::FrontLuData;
    use crate::ordering::btf::{btf_decompose, extract_btf_blocks_scaled};
    use crate::parallel::DagPool;
    use crate::preproc::preprocess_matrix;
    use crate::types::{LuStats, ScalingMode};

    /// Build a single-front synthetic unsymmetric `LuFactors` with non-trivial `perm_r`, `perm_c`,
    /// `row_scale`, `col_scale`, and an exact dense `CscMatrix` `A` satisfying
    /// `D_r A D_c = P_r^T L U P_c`.
    fn make_synthetic_unsym_front(n: usize) -> (CscMatrix, LuFactors) {
        let mut lu = vec![0.0_f64; n * n];
        for j in 0..n {
            for i in 0..n {
                if i == j {
                    lu[j * n + i] = if j % 2 == 0 {
                        3.5 + 0.1 * j as f64
                    } else {
                        -(2.5 + 0.07 * j as f64)
                    };
                } else if i > j {
                    lu[j * n + i] = (((i * 11 + j * 7) % 17) as f64 - 8.0) * 0.04;
                } else {
                    lu[j * n + i] = (((i * 5 + j * 13) % 19) as f64 - 9.0) * 0.05;
                }
            }
        }

        // Permutations with non-trivial cyclic shifts and swaps (front_rows != front_cols!)
        let perm_r: Vec<usize> = (0..n).map(|i| (i * 3 + 1) % n).collect();
        let perm_c: Vec<usize> = (0..n).map(|j| (j * 5 + 2) % n).collect();
        let front_rows: Vec<usize> = (0..n).rev().collect();
        let front_cols: Vec<usize> = (0..n).map(|j| (j + 3) % n).collect();
        let row_scale: Vec<f64> = (0..n).map(|i| 0.3 + 0.2 * (i % 7) as f64).collect();
        let col_scale: Vec<f64> = (0..n).map(|j| 0.4 + 0.15 * (j % 5) as f64).collect();

        // Reconstruct B[front_rows[p], front_cols[q]] = (L * U)[p, q], then unscale/unpermute to A.
        let mut trip = TripletMatrix::with_capacity(n, n, n * n);
        for q in 0..n {
            for p in 0..n {
                let mut sum = 0.0;
                let lim = p.min(q);
                for k in 0..=lim {
                    let l_pk = if p == k { 1.0 } else { lu[k * n + p] };
                    let u_kq = lu[q * n + k];
                    sum += l_pk * u_kq;
                }
                let orig_r = perm_r[front_rows[p]];
                let orig_c = perm_c[front_cols[q]];
                let a_val = sum / (row_scale[orig_r] * col_scale[orig_c]);
                if a_val != 0.0 {
                    trip.push(orig_r, orig_c, a_val);
                }
            }
        }
        let a = trip.to_csc().unwrap();

        let front = FrontLuData {
            front_rows,
            front_cols,
            k_elim: n,
            m_f: n,
            n_f: n,
            lu_panel: lu,
            u12: Vec::new(),
        };
        let factors = LuFactors {
            n,
            fronts: vec![front],
            perm_r,
            perm_c,
            row_scale,
            col_scale,
            max_front_m: n,
            max_front_n: n,
            stats: LuStats {
                n,
                ..LuStats::default()
            },
            solve_sched: None,
        };
        (a, factors)
    }

    #[test]
    fn empty_numeric_panels_never_solve_with_old_workspace_contents() {
        let n = 7;
        let (_, mut lu) = make_synthetic_unsym_front(n);
        let b = vec![1.; 2 * n];
        let mut x = vec![0.; 2 * n];
        let mut ws = SolveWorkspace::new();
        solve_multifrontal_once_ws(&lu, &b[..n], &mut x[..n], true, &mut ws).unwrap();
        lu.fronts.clear();
        let mut work = vec![0.; 4 * n];
        let failures = [
            lu.solve_into(&b[..n], &mut x[..n], &mut work),
            lu.solve_transpose_into(&b[..n], &mut x[..n], &mut work),
            lu.solve_multi_rhs_into(&b, &mut x, 2, &mut work),
            solve_multifrontal_once_ws(&lu, &b[..n], &mut x[..n], true, &mut ws),
            solve_multifrontal_transpose_ws(&lu, &b[..n], &mut x[..n], true, &mut ws),
            solve_multifrontal_multi_rhs_ws(&lu, &b, &mut x, 2, &mut ws),
            solve_multifrontal_transpose_multi_rhs_ws(&lu, &b, &mut x, 2, &mut ws),
        ];
        for result in failures {
            assert!(matches!(result, Err(LuError::NumericalBreakdown(_))));
        }
    }

    #[test]
    fn parallel_solve_checks_edited_schedules_and_reuses_scratch() {
        use crate::numeric::multifrontal::SolveSchedule;
        use std::sync::Arc;
        let pool = DagPool::new(2);
        let mut ws = SolveWorkspace::new();
        let leaf = |j, l| FrontLuData {
            k_elim: 1,
            m_f: 2,
            n_f: 2,
            front_rows: vec![j, 2],
            front_cols: vec![j, 2],
            lu_panel: vec![2. + j as f64, l],
            u12: vec![0.5],
        };
        let mut f = LuFactors {
            n: 3,
            fronts: vec![
                leaf(0, 0.25),
                leaf(1, -0.25),
                FrontLuData {
                    k_elim: 1,
                    m_f: 1,
                    n_f: 1,
                    front_rows: vec![2],
                    front_cols: vec![2],
                    lu_panel: vec![4.],
                    u12: vec![],
                },
            ],
            perm_r: vec![0, 1, 2],
            perm_c: vec![0, 1, 2],
            row_scale: vec![1.; 3],
            col_scale: vec![1.; 3],
            max_front_m: 2,
            max_front_n: 2,
            stats: LuStats::default(),
            solve_sched: None,
        };
        let rhs = [3., 7., 3.];
        let mut serial = [0.; 3];
        solve_multifrontal_once_ws(&f, &rhs, &mut serial, true, &mut ws).unwrap();
        let mut plan = SolveSchedule {
            leaf_ranges: vec![(0, 1), (1, 2)],
            leaf_weights: vec![2.; 2],
            top_nodes: vec![2],
            top_levels: vec![vec![2]],
            top_level_weights: vec![vec![1.]],
            p_row_prefix: vec![0],
            p_row_id: vec![u32::MAX, u32::MAX, 0],
            p_col_id: vec![u32::MAX, u32::MAX, 0],
            p_orig_row: vec![2],
            p_orig_col: vec![2],
        };
        let mut attempt = |p: &SolveSchedule| {
            f.solve_sched = Some(Arc::new(p.clone()));
            let mut out = [f64::NAN; 3];
            solve_multifrontal_once_par_ws(&f, &rhs, &mut out, true, &pool, &mut ws).map(|_| out)
        };
        for _ in 0..3 {
            assert_eq!(attempt(&plan).unwrap(), serial);
        }
        plan.p_orig_row[0] = 3;
        assert!(matches!(attempt(&plan), Err(LuError::InvalidMatrix(_))));
        plan.p_orig_row[0] = 2;
        let mut flat = plan.clone();
        flat.top_levels.clear();
        flat.top_level_weights.clear();
        flat.p_row_prefix.clear();
        flat.top_nodes[0] = 3;
        assert!(matches!(attempt(&flat), Err(LuError::InvalidMatrix(_))));
        plan.leaf_ranges[1].0 = 0;
        assert!(matches!(attempt(&plan), Err(LuError::InvalidMatrix(_))));
        // The same leaves can also be independent siblings in a top
        // level. Exercise both parallel phases with a shared parent.
        plan.leaf_ranges.clear();
        plan.leaf_weights.clear();
        plan.top_nodes = vec![0, 1, 2];
        plan.top_levels.push(vec![0, 1]);
        plan.top_level_weights.push(vec![131_072.; 2]);
        plan.p_row_prefix.push(1);
        plan.p_row_id = vec![1, 2, 0];
        plan.p_orig_row = vec![2, 0, 1];
        plan.p_col_id = plan.p_row_id.clone();
        plan.p_orig_col = plan.p_orig_row.clone();
        for _ in 0..3 {
            assert_eq!(attempt(&plan).unwrap(), serial);
        }
        plan.p_row_prefix[1] = usize::MAX;
        assert!(matches!(attempt(&plan), Err(LuError::InvalidMatrix(_))));
    }

    #[test]
    fn test_multifrontal_solve_transpose_and_multi_rhs() {
        // Use n coprime with 3 and 5 so (3i+1)%n and (5j+2)%n are valid bijections.
        for n in [1usize, 2, 7, 17, 43] {
            let (a, factors) = make_synthetic_unsym_front(n);
            let x_true: Vec<f64> = (0..n).map(|i| (0.41 * i as f64 + 0.3).sin()).collect();
            let mut b = vec![0.0; n];
            a.spmv(&x_true, &mut b);

            let mut ws = SolveWorkspace::new();
            let mut x = vec![0.0; n];
            solve_once_ws(&factors, &b, &mut x, &mut ws).unwrap();
            let berr = a.backward_error(&x, &b);
            assert!(berr < 1e-13, "n={n}: direct berr={berr:.3e}");

            // Transpose solve A^T x_t = b_t
            let mut b_t = vec![0.0; n];
            a.spmv_t(&x_true, &mut b_t);
            let mut x_t = vec![0.0; n];
            solve_transpose_ws(&factors, &b_t, &mut x_t, &mut ws).unwrap();
            let mut atx = vec![0.0; n];
            a.spmv_t(&x_t, &mut atx);
            let res_t = atx
                .iter()
                .zip(b_t.iter())
                .map(|(u, v)| (u - v).abs())
                .fold(0.0_f64, f64::max);
            let denom_t = a.one_norm() * vec_inf_norm(&x_t) + vec_inf_norm(&b_t);
            assert!(
                res_t / denom_t < 1e-13,
                "n={n}: transpose berr={:.3e}",
                res_t / denom_t
            );

            // The forward sweep can skip a zero front. Reuse scratch
            // that still holds a nonzero transpose solution.
            let zero = vec![0.; n];
            solve_transpose_ws(&factors, &zero, &mut x_t, &mut ws).unwrap();
            assert_eq!(x_t, zero);
            solve_once_ws(&factors, &zero, &mut x, &mut ws).unwrap();
            assert_eq!(x, zero);
            let mut work = vec![17.; 4 * n];
            factors.solve_into(&zero, &mut x, &mut work).unwrap();
            assert_eq!(x, zero);
            work.fill(17.);
            factors
                .solve_transpose_into(&zero, &mut x_t, &mut work)
                .unwrap();
            assert_eq!(x_t, zero);

            // Multi-RHS solve (nrhs = 1, 4, 16)
            for nrhs in [1usize, 4, 16] {
                let mut rhs_m = vec![0.0; n * nrhs];
                let mut sol_m = vec![0.0; n * nrhs];
                for c in 0..nrhs {
                    let xt: Vec<f64> = (0..n)
                        .map(|i| ((i + 1) as f64 * 0.13 * (c + 1) as f64).cos())
                        .collect();
                    a.spmv(&xt, &mut rhs_m[c * n..(c + 1) * n]);
                }
                solve_multi_rhs_ws(&factors, &rhs_m, &mut sol_m, nrhs, &mut ws).unwrap();
                for c in 0..nrhs {
                    let be = a.backward_error(
                        &sol_m[c * n..(c + 1) * n],
                        &rhs_m[c * n..(c + 1) * n],
                    );
                    assert!(be < 1e-13, "n={n}, nrhs={nrhs}, c={c}: berr={be:.3e}");
                }
            }
        }
    }

    #[test]
    fn test_gp_and_btf_solves_transpose_and_multi_rhs() {
        // Build a 4-block upper-triangular circuit-like unsymmetric matrix (singletons + dense + GP).
        let n = 88usize;
        let mut trip = TripletMatrix::with_capacity(n, n, 6 * n);
        // Block 0: 1x1 singleton at 0
        trip.push(0, 0, 5.0);
        // Block 1: 7x7 dense unsymmetric block at 1..8
        for i in 1..8 {
            trip.push(i, i, 4.0 + 0.1 * i as f64);
            for j in 1..8 {
                if i != j {
                    trip.push(i, j, (((i * 7 + j * 3) % 11) as f64 - 5.0) * 0.15);
                }
            }
        }
        // Block 2: 80x80 sparse unsymmetric tridiagonal+wrap block at 8..88 (> default dense limit 64)
        for k in 0..80 {
            let i = 8 + k;
            trip.push(i, i, 6.0 + 0.05 * k as f64);
            trip.push(i, 8 + (k + 1) % 80, -1.8);
            trip.push(i, 8 + (k + 79) % 80, 0.9);
            if k + 5 < 80 {
                trip.push(i, 8 + k + 5, -0.4);
            }
        }
        // Upper off-diagonal couplings between blocks
        trip.push(0, 2, 1.3);
        trip.push(0, 20, -0.7);
        trip.push(3, 15, 2.1);
        trip.push(6, 50, -1.5);
        let a = trip.to_csc().unwrap();

        let opts = LuOptions::default();
        let mut gp_ws = GpWorkspace::with_capacity(n);
        let mut gp_fac = GpFactors::default();
        gp_factor_into(&a, None, &opts, GpPivotPolicy::Strict, &mut gp_ws, &mut gp_fac).unwrap();

        let mut ws = SolveWorkspace::new();
        let nrhs = 9usize;
        let mut rhs_m = vec![0.0; n * nrhs];
        for c in 0..nrhs {
            let xt: Vec<f64> = (0..n)
                .map(|i| ((i + 1) as f64 * 0.17 + 0.3 * c as f64).sin())
                .collect();
            a.spmv(&xt, &mut rhs_m[c * n..(c + 1) * n]);
        }

        // GP multi-RHS + transpose
        let mut sol_gp = vec![0.0; n * nrhs];
        solve_multi_rhs_ws(&gp_fac, &rhs_m, &mut sol_gp, nrhs, &mut ws).unwrap();
        for c in 0..nrhs {
            assert!(
                a.backward_error(&sol_gp[c * n..(c + 1) * n], &rhs_m[c * n..(c + 1) * n]) < 1e-13
            );
        }

        // BTF KLU multi-RHS + transpose + IR
        let matching = preprocess_matrix(&a, ScalingMode::Mc64).unwrap();
        let btf = btf_decompose(&a, Some(&matching)).unwrap();
        assert!(btf.num_blocks >= 3);
        let extracted = extract_btf_blocks_scaled(
            &a,
            &btf,
            &matching.row_scale,
            &matching.col_scale,
            opts.btf_small_block_limit,
        )
        .unwrap();
        let pool = DagPool::new(2);
        let mut klu_ws = KluWorkspace::with_threads(2);
        let klu_fac = klu_factor_blocks(
            extracted,
            matching.row_scale.clone(),
            matching.col_scale.clone(),
            &opts,
            &pool,
            &KluFactorHooks::default(),
            &mut klu_ws,
        )
        .unwrap();

        let mut sol_btf = vec![0.0; n * nrhs];
        let (_it, worst) =
            solve_multi_rhs_with_ir_ws(&a, &klu_fac, &rhs_m, &mut sol_btf, nrhs, &opts, &mut ws)
                .unwrap();
        assert!(worst < 1e-13, "BTF multi-RHS worst berr={worst:.3e}");

        // BTF transpose + IR
        let xt_ref: Vec<f64> = (0..n).map(|i| (0.29 * i as f64).cos()).collect();
        let mut b_t = vec![0.0; n];
        a.spmv_t(&xt_ref, &mut b_t);
        let mut x_t = vec![0.0; n];
        let (_it_t, berr_t) =
            solve_transpose_with_ir_ws(&a, &klu_fac, &b_t, &mut x_t, &opts, &mut ws).unwrap();
        assert!(berr_t < 1e-13, "BTF transpose berr={berr_t:.3e}");
    }

    #[test]
    fn parallel_gmres_solves_three_eigenspaces_after_a_short_restart() {
        // An identity right preconditioner leaves three eigenvalues. Check the
        // actual correction and both orientations across a workspace resize.
        let n = 65536 + 3;
        let mut a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: (0..=n).collect(),
            row_idx: (0..n).collect(),
            values: vec![1.; n],
        };
        let mut factors = GpFactors::default();
        gp_factor_into(
            &a,
            None,
            &LuOptions::default(),
            GpPivotPolicy::Strict,
            &mut GpWorkspace::with_capacity(n),
            &mut factors,
        )
        .unwrap();
        for (i, d) in a.values.iter_mut().enumerate() {
            *d = [1., 2., 4.][i % 3];
        }
        let rhs: Vec<_> = (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect();
        let mut x = vec![0.; n];
        let pool = DagPool::new(2);
        let mut g = GmresWorkspace::default();
        let mut ws = SolveWorkspace::new();
        for (m, t) in [(1, false), (5, true), (3, false)] {
            g.ensure(n, m);
            let (its, reorth, rel) = gmres_cycle(
                &a,
                &factors,
                &rhs,
                &mut x,
                1e-12,
                false,
                t,
                Some(&pool),
                &mut g,
                &mut ws,
            )
            .unwrap();
            assert_eq!(its, m.min(3));
            if m == 1 {
                assert!(rel > 0.1);
                continue;
            }
            assert!(reorth >= 2);
            assert!(rel <= 1e-12, "{rel}");
            assert!(a.backward_error(&x, &rhs) < 1e-12);
        }
    }

    #[test]
    fn block_projection_preserves_a_small_orthogonal_residual() {
        let n = 65536 + 3;
        let dim = 5;
        let mut basis = vec![0.; n * dim];
        let mut w = vec![0.; n];
        // Mutually orthogonal Walsh columns with a common, nonzero
        // projection and a small sixth component. Exercise the final
        // short tile with a nonzero residual outside the column span.
        for i in 0..65536usize {
            for j in 0..dim {
                let v = if (i & j).count_ones() % 2 == 0 {
                    1. / 256.
                } else {
                    -1. / 256.
                };
                basis[j * n + i] = v;
                w[i] += (j + 1) as f64 * v;
            }
            w[i] += if i & 8 == 0 { 1e-10 } else { -1e-10 };
        }
        w[n - 1] = 1e-8;
        let mut h = vec![0.; dim];
        let mut scratch = Vec::new();
        let mut serial = w.clone();
        let mut serial_h = h.clone();
        let single = project_twice(
            &basis,
            &mut serial,
            &mut serial_h,
            &mut scratch,
            &DagPool::new(1),
        );
        let norm = project_twice(&basis, &mut w, &mut h, &mut scratch, &DagPool::new(2));
        assert_eq!(norm, single);
        assert_eq!(h, serial_h);
        assert_eq!(w, serial);
        for j in 0..dim {
            assert!((h[j] - (j + 1) as f64).abs() < 1e-12);
            assert!(dot_product(&basis[j * n..(j + 1) * n], &w).abs() < 1e-19);
        }
        assert!((norm - (65536e-20_f64 + 1e-16).sqrt()).abs() < 1e-14);
        assert_eq!(w[n - 1], 1e-8);
    }

    #[test]
    fn test_dd_gmres_ir_rescues_stalled_unsymmetric_factor() {
        // Construct a severely ill-conditioned unsymmetric matrix (cond ~ 1e12, scale spanning 1e8)
        // with an f32-quantized + perturbed factor where classical stationary IR diverges/stalls,
        // and verify Carson-Higham equilibrated DD-GMRES-IR rescues BOTH A x = b and A^T x = b
        // to berr <= 1e-13!
        let n = 23usize; // coprime with 3 and 5
        let (a, mut noisy) = make_synthetic_unsym_front(n);

        // Make diagonal pivots ill-conditioned (~1e7 pivot spread * 1e4 scaling -> cond ~ 1e11)
        // in a fresh matrix + f32-quantized perturbed factor where classical stationary IR diverges,
        // forcing Carson-Higham equilibrated DD-GMRES-IR to rescue both A x = b and A^T x = b!
        let mut lu_exact = vec![0.0_f64; n * n];
        for j in 0..n {
            for i in 0..n {
                if i == j {
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    let exp = if j == 0 { -5.0 } else { -((j % 3) as f64) };
                    lu_exact[j * n + i] = sign * 10.0_f64.powf(exp);
                } else if i > j {
                    lu_exact[j * n + i] = ((i + 2 * j) as f64 * 0.23).sin() * 0.2;
                } else {
                    lu_exact[j * n + i] = ((3 * i + j) as f64 * 0.19).cos() * 0.2;
                }
            }
        }
        let perm_r = noisy.perm_r.clone();
        let perm_c = noisy.perm_c.clone();
        let front_rows = noisy.fronts[0].front_rows.clone();
        let front_cols = noisy.fronts[0].front_cols.clone();
        let row_scale: Vec<f64> = (0..n)
            .map(|i| 10.0_f64.powf((i % 5) as f64 - 2.0))
            .collect();
        let col_scale: Vec<f64> = (0..n)
            .map(|j| 10.0_f64.powf(((j + 2) % 5) as f64 - 2.0))
            .collect();

        let mut trip = TripletMatrix::with_capacity(n, n, n * n);
        for q in 0..n {
            for p in 0..n {
                let mut sum = 0.0;
                for k in 0..=p.min(q) {
                    let l_pk = if p == k { 1.0 } else { lu_exact[k * n + p] };
                    sum += l_pk * lu_exact[q * n + k];
                }
                let orig_r = perm_r[front_rows[p]];
                let orig_c = perm_c[front_cols[q]];
                trip.push(orig_r, orig_c, sum / (row_scale[orig_r] * col_scale[orig_c]));
            }
        }
        let a_ill = trip.to_csc().unwrap();
        let _ = a;

        // Quantize factor to f32 and perturb 3 O(1) pivots so stationary IR diverges
        // (spectral radius of I - M^{-1}A > 1), forcing GMRES-IR rescue.
        let mut lu_noisy: Vec<f64> = lu_exact.iter().map(|&v| (v as f32) as f64).collect();
        lu_noisy[3 * n + 3] *= 0.25;
        lu_noisy[6 * n + 6] *= 3.5;
        lu_noisy[9 * n + 9] *= -0.35;

        noisy.fronts[0].lu_panel = lu_noisy;
        noisy.row_scale = row_scale;
        noisy.col_scale = col_scale;

        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let mut b = vec![0.0; n];
        a_ill.spmv(&x_true, &mut b);

        let mut ws = SolveWorkspace::new();
        let mut x = vec![0.0; n];
        let gopts = GmresIrOptions::default();
        let (_steps, berr, rep) =
            solve_with_gmres_ir_ws(&a_ill, &noisy, &b, &mut x, &gopts, false, &mut ws).unwrap();
        assert!(
            rep.gmres_invoked,
            "expected GMRES-IR fallback to activate: rep={rep:?}"
        );
        assert!(
            berr <= 1e-13,
            "expected DD-GMRES-IR to rescue berr <= 1e-13, got {berr:.3e}"
        );

        // Also test transpose DD-GMRES-IR rescue!
        let mut b_t = vec![0.0; n];
        a_ill.spmv_t(&x_true, &mut b_t);
        let mut x_t = vec![0.0; n];
        let (_steps_t, berr_t, rep_t) =
            solve_with_gmres_ir_ws(&a_ill, &noisy, &b_t, &mut x_t, &gopts, true, &mut ws).unwrap();
        assert!(rep_t.gmres_invoked, "expected transpose GMRES-IR to activate");
        assert!(
            berr_t <= 1e-13,
            "expected transpose DD-GMRES-IR to rescue berr <= 1e-13, got {berr_t:.3e}"
        );
    }

    #[test]
    fn test_dd_residual_exact_cancellation() {
        let a = CscMatrix::from_triplets(1, 1, &[0], &[0], &[1.0]).unwrap();
        let big = (1u64 << 52) as f64;
        let mut r_hi = [0.0];
        let mut r_lo = [0.0];
        compute_residual_dd(&a, &[big], &[big + 1.0], &mut r_hi, &mut r_lo, false);
        assert_eq!(r_hi[0] + r_lo[0], 1.0);
        compute_residual_dd(&a, &[big], &[big + 1.0], &mut r_hi, &mut r_lo, true);
        assert_eq!(r_hi[0] + r_lo[0], 1.0);
    }

    #[test]
    fn test_non_finite_rhs_rejected_cleanly() {
        let n = 7usize;
        let (a, factors) = make_synthetic_unsym_front(n);
        let mut ws = SolveWorkspace::new();
        let mut x = vec![0.0; n];
        let opts_ir0 = LuOptions {
            ir_max_iters: 0,
            ..LuOptions::default()
        };
        let opts_ir5 = LuOptions::default();

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut b = vec![1.0; n];
            b[2] = bad;
            assert!(matches!(
                solve_once_ws(&factors, &b, &mut x, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                solve_transpose_ws(&factors, &b, &mut x, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                solve_with_ir_ws(&a, &factors, &b, &mut x, &opts_ir0, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                solve_with_ir_ws(&a, &factors, &b, &mut x, &opts_ir5, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
            let mut bm = vec![1.0; n * 3];
            bm[n + 4] = bad;
            let mut xm = vec![0.0; n * 3];
            assert!(matches!(
                solve_multi_rhs_with_ir_ws(&a, &factors, &bm, &mut xm, 3, &opts_ir5, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
        }
    }
}
