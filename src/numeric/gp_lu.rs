//! Gilbert-Peierls left-looking sparse LU factorization (`P * A * Q = L * U`) with
//! partial threshold pivoting, non-recursive `O(|flops|)` DFS topological reach,
//! zero-allocation reusable workspace, and fast no-DFS numeric refactorization.

use crate::matrix::CscMatrix;
use crate::types::{LuError, LuOptions};

const UNASSIGNED: usize = usize::MAX;

/// Base machine-noise relative floor for strict singular detection (`small_pivot_tol == 0.0`).
pub const STRICT_SINGULAR_REL_TOL: f64 = 1e-15;

/// Dimension-aware machine-noise relative threshold for strict singular pivot detection when
/// `opts.small_pivot_tol == 0.0` (`GpPivotPolicy::Strict`).
///
/// Accounts for `O(sqrt(dim) * eps)` Wilkinson elimination cancellation on exact rank-deficient
/// matrices (e.g. scaled duplicate rows/columns) with a cap of `1.5e-14`.
/// This local test does not estimate the condition number or certify rank.
#[inline]
pub fn strict_singular_rel_tol(dim: usize) -> f64 {
    ((dim as f64).sqrt() * 8.0 * f64::EPSILON).clamp(STRICT_SINGULAR_REL_TOL, 1.5e-14)
}

/// Pivot handling policy when encountering zero or near-zero pivots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpPivotPolicy {
    /// Return `Err(LuError::Singular)` on exact zero or non-invertible pivots, while counting
    /// tiny pivots (`|piv| < small_pivot_tol * ||A||_max`) without perturbing legitimate
    /// ill-conditioned pivots.
    #[default]
    Strict,
    /// Perturb tiny or zero pivots to `copysign(small_pivot_tol * max_a_abs.max(1.0), piv)`
    /// and increment `tiny_pivots`.
    Perturb,
}

impl GpPivotPolicy {
    pub(crate) fn configured(opts: &LuOptions) -> Self {
        if opts.small_pivot_tol > 0. {
            Self::Perturb
        } else {
            Self::Strict
        }
    }
}

/// Outcome of [`refactor_same_pivots`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefactorOutcome {
    /// Numerical refactorization succeeded reusing existing pivots and sparsity pattern (no DFS).
    ReusedPivots,
    /// Pivot growth or breakdown was detected; fell back to full Gilbert-Peierls pivoting.
    Repivoted,
}

/// Reusable scratch workspace for [`gp_factor`], [`gp_factor_into`], and [`refactor_same_pivots`].
///
/// Reusing one `GpWorkspace` across repeated factorizations (or across BTF blocks on a thread)
/// performs zero heap allocations once warmed up to the maximum matrix dimension.
#[derive(Clone, Debug, Default)]
pub struct GpWorkspace {
    /// Dense scatter accumulator of length `>= n`; invariant: identically `0.0` between columns.
    x_work: Vec<f64>,
    /// Unified integer timestamp array indexed by old row `r in 0..n` (`O(1)` clear per column).
    /// Covers both pivoted rows (`j = pinv[r]`, DFS visited) and unpivoted rows (`touched_unpiv`),
    /// so already-visited edges exit in a single 4-byte load without touching `pinv[r]`.
    mark: Vec<u32>,
    mark_tag: u32,
    /// Topological reach stack (populated right-to-left in `xi[top..n]`).
    xi: Vec<usize>,
    /// Iterative DFS explicit stacks (stack-safe for `n > 10^6`).
    dfs_nodes: Vec<usize>,
    dfs_pos: Vec<usize>,
    /// DFS-only column ends after symmetric pruning. No numerical entries are removed.
    reach_end: Vec<usize>,
    closed: Vec<bool>,
    /// List of unpivoted rows touched in the active column (strictly `O(|col|)`).
    touched_unpiv: Vec<usize>,
    /// Lazily allocated per-row maximum contributing term magnitude used ONLY on the
    /// cold catastrophic-cancellation check (invariant: identically `0.0` between columns).
    row_term_max: Vec<f64>,
    /// Reusable solve work vector of length `>= n`.
    pub solve_work: Vec<f64>,
}

impl GpWorkspace {
    /// Create an empty workspace (allocates lazily on first use).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a workspace pre-sized for matrices of dimension up to `n`.
    pub fn with_capacity(n: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_size(n);
        ws
    }

    /// Ensure internal buffers have length at least `n` without shrinking existing allocations.
    #[inline]
    pub fn ensure_size(&mut self, n: usize) {
        if self.x_work.len() < n {
            self.x_work.resize(n, 0.0);
        }
        if self.mark.len() < n {
            self.mark.resize(n, 0);
        }
        if self.xi.len() < n {
            self.xi.resize(n, 0);
        }
        if self.dfs_nodes.len() < n {
            self.dfs_nodes.resize(n, 0);
        }
        if self.dfs_pos.len() < n {
            self.dfs_pos.resize(n, 0);
        }
        if self.reach_end.len() < n {
            self.reach_end.resize(n, 0);
            self.closed.resize(n, false);
        }
        if self.solve_work.len() < n {
            self.solve_work.resize(n, 0.0);
        }
    }

    #[inline]
    fn next_mark_tag(&mut self) -> u32 {
        if self.mark_tag == u32::MAX {
            // A smaller BTF block can wrap the counter between two large blocks.
            self.mark.fill(0);
            self.mark_tag = 1;
        } else {
            self.mark_tag += 1;
        }
        self.mark_tag
    }
}

/// Compact CSC Gilbert-Peierls LU factors representing `P * A * Q = L * U`.
///
/// Permutation conventions (matching `crate::types`):
/// - `p[new_row] = old_row`, `pinv[old_row] = new_row` (`pinv[p[k]] == k`).
/// - `col_perm[new_col] = old_col` (empty slice denotes identity `Q = I`).
/// - `l_row_idx` stores **permuted pivot row indices** (`r > j`) with implicit unit diagonal.
/// - `u_row_idx` stores **permuted pivot row indices** (`r < j`) in topological DFS order,
///   enabling zero-DFS `O(flops)` numeric refactorization in [`refactor_same_pivots`].
/// - `u_diag[k]` stores the diagonal pivot `U[k, k]`.
#[derive(Clone, Debug, Default)]
pub struct GpFactors {
    pub n: usize,
    pub l_col_ptr: Vec<usize>,
    pub l_row_idx: Vec<usize>,
    pub l_val: Vec<f64>,
    pub u_col_ptr: Vec<usize>,
    pub u_row_idx: Vec<usize>,
    pub u_val: Vec<f64>,
    pub u_diag: Vec<f64>,
    pub p: Vec<usize>,
    pub pinv: Vec<usize>,
    pub col_perm: Vec<usize>,
    pub nnz_l: usize,
    pub nnz_u: usize,
    pub flops: f64,
    pub tiny_pivots: usize,
    /// Input nnz, or `usize::MAX` while an in-place update is incomplete.
    pub source_nnz: usize,
}

impl GpFactors {
    #[inline]
    pub(crate) fn require_complete(&self) -> Result<(), LuError> {
        if self.source_nnz == usize::MAX {
            return Err(LuError::InvalidOption(
                "incomplete GP factors after an unsuccessful update".into(),
            ));
        }
        Ok(())
    }

    /// Solve `A * x = rhs` using `P * A * Q = L * U`, where `work.len() >= self.n`.
    pub fn solve_into(&self, rhs: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<(), LuError> {
        self.require_complete()?;
        let n = self.n;
        if rhs.len() != n || x.len() != n || work.len() < n {
            return Err(LuError::DimensionMismatch(format!(
                "GpFactors::solve_into dimension mismatch: n={n}, rhs={}, x={}, work={}",
                rhs.len(),
                x.len(),
                work.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let y = &mut work[..n];
        // 1. y = P * rhs
        for k in 0..n {
            y[k] = rhs[self.p[k]];
        }
        // 2. Forward & backward triangular solves
        self.solve_in_place_permuted(y);
        // 3. x = Q * y
        if self.col_perm.is_empty() {
            x.copy_from_slice(y);
        } else {
            for k in 0..n {
                x[self.col_perm[k]] = y[k];
            }
        }
        Ok(())
    }

    /// Solve `A^T * x = rhs` using `Q^T * A^T * P^T = U^T * L^T`, where `work.len() >= self.n`.
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), LuError> {
        self.require_complete()?;
        let n = self.n;
        if rhs.len() != n || x.len() != n || work.len() < n {
            return Err(LuError::DimensionMismatch(format!(
                "GpFactors::solve_transpose_into dimension mismatch: n={n}, rhs={}, x={}, work={}",
                rhs.len(),
                x.len(),
                work.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let y = &mut work[..n];
        // 1. y = Q^T * rhs
        if self.col_perm.is_empty() {
            y.copy_from_slice(rhs);
        } else {
            for k in 0..n {
                y[k] = rhs[self.col_perm[k]];
            }
        }
        // 2. U^T then L^T
        self.solve_transpose_in_place_permuted(y);
        // 3. x = P^T * y
        for k in 0..n {
            x[self.p[k]] = y[k];
        }
        Ok(())
    }

    /// Solve `L * U * y_out = y_in` in place in permuted coordinates (`y.len() == self.n`).
    ///
    /// # Panics
    /// The factor must be complete and the vector must have length `self.n`.
    #[inline]
    pub fn solve_in_place_permuted(&self, y: &mut [f64]) {
        let n = self.n;
        assert!(self.source_nnz != usize::MAX, "incomplete GP factors");
        assert_eq!(y.len(), n);
        // Forward solve L * z = y (unit lower CSC)
        let l_ptr = &self.l_col_ptr;
        let l_row = &self.l_row_idx;
        let l_val = &self.l_val;
        for j in 0..n {
            let yj = y[j];
            if yj != 0.0 {
                let start = l_ptr[j];
                let end = l_ptr[j + 1];
                for idx in start..end {
                    y[l_row[idx]] -= l_val[idx] * yj;
                }
            }
        }
        // Backward solve U * x = z (upper CSC + explicit u_diag)
        let u_ptr = &self.u_col_ptr;
        let u_row = &self.u_row_idx;
        let u_val = &self.u_val;
        let u_diag = &self.u_diag;
        for j in (0..n).rev() {
            let xj = y[j] / u_diag[j];
            y[j] = xj;
            if xj != 0.0 {
                let start = u_ptr[j];
                let end = u_ptr[j + 1];
                for idx in start..end {
                    y[u_row[idx]] -= u_val[idx] * xj;
                }
            }
        }
    }

    /// Solve `U^T * L^T * y_out = y_in` in place in permuted coordinates (`y.len() == self.n`).
    ///
    /// # Panics
    /// The factor must be complete and the vector must have length `self.n`.
    #[inline]
    pub fn solve_transpose_in_place_permuted(&self, y: &mut [f64]) {
        let n = self.n;
        assert!(self.source_nnz != usize::MAX, "incomplete GP factors");
        assert_eq!(y.len(), n);
        // Forward solve U^T * z = y
        let u_ptr = &self.u_col_ptr;
        let u_row = &self.u_row_idx;
        let u_val = &self.u_val;
        let u_diag = &self.u_diag;
        for j in 0..n {
            let mut sum = y[j];
            let start = u_ptr[j];
            let end = u_ptr[j + 1];
            for idx in start..end {
                sum -= u_val[idx] * y[u_row[idx]];
            }
            y[j] = sum / u_diag[j];
        }
        // Backward solve L^T * x = z
        let l_ptr = &self.l_col_ptr;
        let l_row = &self.l_row_idx;
        let l_val = &self.l_val;
        for j in (0..n).rev() {
            let mut sum = y[j];
            let start = l_ptr[j];
            let end = l_ptr[j + 1];
            for idx in start..end {
                sum -= l_val[idx] * y[l_row[idx]];
            }
            y[j] = sum;
        }
    }

    /// Materialize explicit sorted CSC matrices `(L, U)` (including unit diagonal in `L` and
    /// `u_diag` in `U`) for diagnostics or SciPy drop-in inspection.
    pub fn extract_lu_csc(&self) -> Result<(CscMatrix, CscMatrix), LuError> {
        self.require_complete()?;
        let n = self.n;
        let mut l_ptr = Vec::with_capacity(n + 1);
        let mut l_rows = Vec::with_capacity(self.l_val.len() + n);
        let mut l_vals = Vec::with_capacity(self.l_val.len() + n);
        let mut col_buf: Vec<(usize, f64)> = Vec::new();
        l_ptr.push(0);
        for j in 0..n {
            col_buf.clear();
            col_buf.push((j, 1.0));
            for idx in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                col_buf.push((self.l_row_idx[idx], self.l_val[idx]));
            }
            col_buf.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in &col_buf {
                l_rows.push(r);
                l_vals.push(v);
            }
            l_ptr.push(l_rows.len());
        }

        let mut u_ptr = Vec::with_capacity(n + 1);
        let mut u_rows = Vec::with_capacity(self.u_val.len() + n);
        let mut u_vals = Vec::with_capacity(self.u_val.len() + n);
        u_ptr.push(0);
        for j in 0..n {
            col_buf.clear();
            for idx in self.u_col_ptr[j]..self.u_col_ptr[j + 1] {
                col_buf.push((self.u_row_idx[idx], self.u_val[idx]));
            }
            col_buf.push((j, self.u_diag[j]));
            col_buf.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in &col_buf {
                u_rows.push(r);
                u_vals.push(v);
            }
            u_ptr.push(u_rows.len());
        }

        let l_mat = CscMatrix::new(n, n, l_ptr, l_rows, l_vals)?;
        let u_mat = CscMatrix::new(n, n, u_ptr, u_rows, u_vals)?;
        Ok((l_mat, u_mat))
    }
}

/// Default pivot stability tolerance for [`refactor_same_pivots`].
#[inline]
pub fn default_refactor_tol(opts: &LuOptions) -> f64 {
    (opts.pivot_tol * 0.01).clamp(1e-6, 1e-2)
}

/// Factor a square `CscMatrix` using Gilbert-Peierls left-looking sparse LU with partial
/// threshold pivoting.
///
/// - `col_perm`: optional column ordering `col_perm[k] = old_col`. Pass `None` for identity.
/// - `ws`: reusable workspace (zero heap allocations across repeated calls once sized).
pub fn gp_factor(
    a: &CscMatrix,
    col_perm: Option<&[usize]>,
    opts: &LuOptions,
    ws: &mut GpWorkspace,
) -> Result<GpFactors, LuError> {
    let mut out = GpFactors::default();
    gp_factor_into(a, col_perm, opts, GpPivotPolicy::Strict, ws, &mut out)?;
    Ok(out)
}

/// Restrict future symbolic searches to the pivoted part of L(:,j).
/// If j occurs in U(:,k) and the new pivot occurs in L(:,j), then every
/// still unpivoted row of j occurs structurally in L(:,k). Keeping j -> k
/// therefore preserves reach, including later pivot dependencies. Only
/// the DFS bound changes. Numeric updates still visit all multipliers.
#[inline]
fn prune_reach(k: usize, top: usize, out: &mut GpFactors, ws: &mut GpWorkspace) {
    let stop = out.l_col_ptr[k + 1];
    let span = stop - out.l_col_ptr[k];
    ws.reach_end[k] = stop;
    // Tiny lists rarely repay an additional scan for a pivot.
    ws.closed[k] = span < 6;
    if k + 1 == out.n {
        return;
    }
    let pivot = out.p[k];
    for &j in &ws.xi[top..out.n] {
        if ws.closed[j] {
            continue;
        }
        let mut lo = out.l_col_ptr[j];
        let mut hi = out.l_col_ptr[j + 1];
        // An empty new column certifies that these predecessors have
        // no remaining unpivoted neighbors.
        if span == 0 {
            ws.closed[j] = true;
            continue;
        }
        if !out.l_row_idx[lo..hi].contains(&pivot) {
            continue;
        }
        // Keep values paired with their original rows. This column will
        // never be repartitioned, even when a row in its suffix pivots.
        while lo < hi {
            if out.pinv[out.l_row_idx[lo]] != UNASSIGNED {
                lo += 1;
            } else {
                hi -= 1;
                out.l_row_idx.swap(lo, hi);
                out.l_val.swap(lo, hi);
            }
        }
        ws.reach_end[j] = lo;
        ws.closed[j] = true;
    }
}

/// Factor a square `CscMatrix` into an existing [`GpFactors`] struct, reusing its allocations.
pub fn gp_factor_into(
    a: &CscMatrix,
    col_perm: Option<&[usize]>,
    opts: &LuOptions,
    policy: GpPivotPolicy,
    ws: &mut GpWorkspace,
    out: &mut GpFactors,
) -> Result<(), LuError> {
    factor_core::<true>(a, col_perm, opts, policy, ws, out)
}

fn factor_core<const PRUNE: bool>(
    a: &CscMatrix,
    col_perm: Option<&[usize]>,
    opts: &LuOptions,
    policy: GpPivotPolicy,
    ws: &mut GpWorkspace,
    out: &mut GpFactors,
) -> Result<(), LuError> {
    opts.validate()?;
    if !a.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "gp_factor requires square matrix, got {}x{}",
            a.n_rows, a.n_cols
        )));
    }
    let n = a.n_cols;
    if let Some(q) = col_perm
        && q.len() != n
    {
        return Err(LuError::DimensionMismatch(format!(
            "gp_factor col_perm len {} != n ({n})",
            q.len()
        )));
    }

    ws.ensure_size(n);
    if let Some(q) = col_perm {
        let tag = ws.next_mark_tag();
        for &c in q {
            if c >= n || ws.mark[c] == tag {
                return Err(LuError::InvalidMatrix(
                    "invalid GP column permutation".into(),
                ));
            }
            ws.mark[c] = tag;
        }
    }

    out.n = n;
    // A partial factor cannot be used for a subsequent pivot replay.
    out.source_nnz = usize::MAX;
    out.l_col_ptr.clear();
    out.l_col_ptr.resize(n + 1, 0);
    out.l_row_idx.clear();
    out.l_val.clear();
    out.u_col_ptr.clear();
    out.u_col_ptr.resize(n + 1, 0);
    out.u_row_idx.clear();
    out.u_val.clear();
    out.u_diag.clear();
    out.u_diag.resize(n, 0.0);
    out.p.clear();
    out.p.resize(n, 0);
    out.pinv.clear();
    out.pinv.resize(n, UNASSIGNED);
    out.col_perm.clear();
    if let Some(q) = col_perm {
        out.col_perm.extend_from_slice(q);
    }
    out.nnz_l = 0;
    out.nnz_u = 0;
    out.flops = 0.0;
    out.tiny_pivots = 0;

    if n == 0 {
        out.source_nnz = 0;
        return Ok(());
    }

    let est_nnz = a.nnz().saturating_mul(3).max(n);
    if out.l_row_idx.capacity() < est_nnz {
        out.l_row_idx.reserve(est_nnz - out.l_row_idx.len());
        out.l_val.reserve(est_nnz - out.l_val.len());
    }
    if out.u_row_idx.capacity() < est_nnz {
        out.u_row_idx.reserve(est_nnz - out.u_row_idx.len());
        out.u_val.reserve(est_nnz - out.u_val.len());
    }

    // Compute max |a_ij| once for relative tiny-pivot detection.
    let mut max_a_abs = 0.0f64;
    for &v in &a.values {
        if !v.is_finite() {
            return Err(LuError::InvalidMatrix("nonfinite GP input".into()));
        }
        let av = v.abs();
        if av > max_a_abs {
            max_a_abs = av;
        }
    }
    let tiny_thresh = opts.small_pivot_tol * max_a_abs;
    let strict_mode = matches!(policy, GpPivotPolicy::Strict) && opts.small_pivot_tol == 0.0;
    let strict_rel_tol = if strict_mode {
        strict_singular_rel_tol(n)
    } else {
        0.0
    };
    let perturb_mag = (opts.small_pivot_tol * max_a_abs.max(1.0)).max(f64::EPSILON);
    if policy == GpPivotPolicy::Perturb && !perturb_mag.is_finite() {
        return Err(LuError::NumericalBreakdown(
            "GP perturbation magnitude overflow".into(),
        ));
    }
    let pivot_tol = opts.pivot_tol;

    let mut flops = 0.0f64;
    let mut tiny_pivots = 0usize;
    let mut max_multiplier = 1.0_f64;
    let mut first_unpiv_scan = 0usize; // only touched if Perturb hits an empty active column

    for k in 0..n {
        let c = if out.col_perm.is_empty() {
            k
        } else {
            out.col_perm[k]
        };
        let tag = ws.next_mark_tag();
        ws.touched_unpiv.clear();
        let mut top = n;

        let a_start = a.col_ptr[c];
        let a_end = a.col_ptr[c + 1];
        let mut col_a_max = 0.0f64;
        let mut max_upper = 0.0_f64;

        // 1. Scatter A[:, c] into x_work, compute topological reach(L, pat(A[:, c])) via
        // iterative DFS with one unified O(1)-cleared mark array indexed by old row `r`.
        // Already-visited rows exit in a single 4-byte load without touching `pinv[r]`.
        {
            let x_work = &mut ws.x_work[..n];
            let mark = &mut ws.mark[..n];
            let xi = &mut ws.xi[..n];
            let dfs_nodes = &mut ws.dfs_nodes[..n];
            let dfs_pos = &mut ws.dfs_pos[..n];
            let touched_unpiv = &mut ws.touched_unpiv;
            let l_ptr = &out.l_col_ptr;
            let l_row = &out.l_row_idx;
            let pinv = &out.pinv;

            for idx in a_start..a_end {
                let r = a.row_idx[idx];
                let v = a.values[idx];
                let av = v.abs();
                if av > col_a_max {
                    col_a_max = av;
                }
                x_work[r] += v;
                if mark[r] == tag {
                    continue;
                }
                mark[r] = tag;
                let j = pinv[r];
                if j != UNASSIGNED {
                    let mut sp = 0usize;
                    dfs_nodes[0] = j;
                    dfs_pos[0] = l_ptr[j];

                    loop {
                        let u = dfs_nodes[sp];
                        let p_end = if PRUNE { ws.reach_end[u] } else { l_ptr[u + 1] };
                        let mut p_cur = dfs_pos[sp];
                        let mut descended = false;
                        while p_cur < p_end {
                            let r_nb = l_row[p_cur];
                            p_cur += 1;
                            if mark[r_nb] == tag {
                                continue;
                            }
                            mark[r_nb] = tag;
                            let j_nb = pinv[r_nb];
                            if j_nb != UNASSIGNED {
                                dfs_pos[sp] = p_cur;
                                sp += 1;
                                dfs_nodes[sp] = j_nb;
                                dfs_pos[sp] = l_ptr[j_nb];
                                descended = true;
                                break;
                            } else {
                                touched_unpiv.push(r_nb);
                            }
                        }
                        if !descended {
                            top -= 1;
                            xi[top] = u;
                            if sp == 0 {
                                break;
                            }
                            sp -= 1;
                        }
                    }
                } else {
                    touched_unpiv.push(r);
                }
            }
        }

        // 2. Sparse triangular solve L * x = A[:, c] over topological reach xi[top..n],
        // writing U[:, k] in topological order and clearing x[p[j]] immediately.
        // Every reachable unpivoted row is already in `touched_unpiv`, so the inner scatter
        // loop has zero branches and zero pinv/mark lookups.
        let u_start = out.u_row_idx.len();
        {
            let x_work = &mut ws.x_work[..n];
            let l_ptr = &out.l_col_ptr;
            let l_row = &out.l_row_idx;
            let l_val = &out.l_val;
            let p_arr = &out.p;
            for &j in &ws.xi[top..n] {
                let pj = p_arr[j];
                let xj = x_work[pj];
                if !xj.is_finite() {
                    x_work.fill(0.);
                    return Err(LuError::NumericalBreakdown(format!(
                        "nonfinite GP upper entry in column {k}"
                    )));
                }
                x_work[pj] = 0.0;
                out.u_row_idx.push(j);
                out.u_val.push(xj);
                max_upper = max_upper.max(xj.abs());

                let l_start_j = l_ptr[j];
                let l_end_j = l_ptr[j + 1];
                flops += 2.0 * (l_end_j - l_start_j) as f64;

                if xj != 0.0 {
                    let rows = &l_row[l_start_j..l_end_j];
                    let vals = &l_val[l_start_j..l_end_j];
                    for (&r, &lv) in rows.iter().zip(vals.iter()) {
                        x_work[r] -= lv * xj;
                    }
                }
            }
        }
        out.u_col_ptr[k + 1] = out.u_row_idx.len();

        // 3. Partial threshold pivoting across touched unpivoted rows.
        // Prefer diagonal row `c` whenever |x[c]| >= pivot_tol * max_col to preserve ordering.
        let mut max_col = 0.0f64;
        let mut best_row = UNASSIGNED;
        let mut has_non_finite = false;

        for &r in &ws.touched_unpiv {
            let v = ws.x_work[r];
            if !v.is_finite() {
                has_non_finite = true;
                break;
            }
            let av = v.abs();
            if av > max_col || (av == max_col && av > 0.0 && (r == c || r < best_row)) {
                max_col = av;
                best_row = r;
            }
        }

        if has_non_finite {
            for &r in &ws.touched_unpiv {
                ws.x_work[r] = 0.0;
            }
            out.source_nnz = usize::MAX;
            return Err(LuError::NumericalBreakdown(format!(
                "non-finite entry encountered during GP LU at column {k}"
            )));
        }

        // Use the largest U entry and a bound on previous multipliers
        // to include update growth in the trigger. Only the cold path
        // decides which rows actually suffered cancellation. The bound
        // alone cannot disqualify an independently scaled small row.
        let all_rows_max = max_col;
        let strict_sing_thresh = if strict_mode {
            strict_rel_tol * col_a_max.max(max_multiplier * max_upper)
        } else {
            0.0
        };
        let mut cold_checked = false;
        let mut cold_diag_uncancelled = true;
        if strict_sing_thresh > 0.
            && max_col > 0.
            && (max_col <= strict_sing_thresh
                || (out.pinv[c] == UNASSIGNED
                    && ws.mark[c] == tag
                    && ws.x_work[c].abs() >= pivot_tol * max_col
                    && ws.x_work[c].abs() <= strict_sing_thresh))
        {
            cold_checked = true;
            if ws.row_term_max.len() < n {
                ws.row_term_max.resize(n, 0.0);
            }
            let rmax = &mut ws.row_term_max[..n];
            for idx in a_start..a_end {
                let r = a.row_idx[idx];
                if out.pinv[r] == UNASSIGNED {
                    let av = a.values[idx].abs();
                    if av > rmax[r] {
                        rmax[r] = av;
                    }
                }
            }
            for p_u in u_start..out.u_row_idx.len() {
                let j = out.u_row_idx[p_u];
                let axj = out.u_val[p_u].abs();
                if axj == 0.0 {
                    continue;
                }
                for idx in out.l_col_ptr[j]..out.l_col_ptr[j + 1] {
                    let r = out.l_row_idx[idx];
                    if out.pinv[r] == UNASSIGNED {
                        let term = out.l_val[idx].abs() * axj;
                        if term > rmax[r] {
                            rmax[r] = term;
                        }
                    }
                }
            }
            // Re-select pivot strictly among uncancelled rows (`|x[r]| > strict_rel_tol * rmax[r]`).
            max_col = 0.0;
            best_row = UNASSIGNED;
            cold_diag_uncancelled = false;
            for &r in &ws.touched_unpiv {
                let av = ws.x_work[r].abs();
                let r_thresh = strict_rel_tol * rmax[r];
                rmax[r] = 0.0;
                if av > 0.0 && av > r_thresh {
                    if r == c {
                        cold_diag_uncancelled = true;
                    }
                    if av > max_col || (av == max_col && (r == c || r < best_row)) {
                        max_col = av;
                        best_row = r;
                    }
                }
            }
        }

        let (piv_row, piv_val) = if best_row == UNASSIGNED || max_col == 0.0 {
            match policy {
                GpPivotPolicy::Strict => {
                    for &r in &ws.touched_unpiv {
                        ws.x_work[r] = 0.0;
                    }
                    out.source_nnz = usize::MAX;
                    return Err(LuError::Singular(format!(
                        "zero or cancelled pivot ({max_col:e}) in GP LU at column {k} (orig col {c})"
                    )));
                }
                GpPivotPolicy::Perturb => {
                    // Pick diagonal `c` if unpivoted, else first unpivoted row.
                    let chosen = if out.pinv[c] == UNASSIGNED {
                        c
                    } else {
                        while first_unpiv_scan < n && out.pinv[first_unpiv_scan] != UNASSIGNED {
                            first_unpiv_scan += 1;
                        }
                        first_unpiv_scan
                    };
                    tiny_pivots += 1;
                    (chosen, perturb_mag)
                }
            }
        } else {
            let diag_ok = out.pinv[c] == UNASSIGNED
                && ws.mark[c] == tag
                && (!cold_checked || cold_diag_uncancelled)
                && ws.x_work[c].abs() >= pivot_tol * max_col
                && ws.x_work[c] != 0.0;
            let pr = if diag_ok { c } else { best_row };
            let mut pv = ws.x_work[pr];
            if pv.abs() < tiny_thresh {
                tiny_pivots += 1;
                if matches!(policy, GpPivotPolicy::Perturb) {
                    pv = if pv >= 0.0 { perturb_mag } else { -perturb_mag };
                }
            }
            if pv == 0.0 || !(1.0 / pv).is_finite() {
                match policy {
                    GpPivotPolicy::Strict => {
                        for &r in &ws.touched_unpiv {
                            ws.x_work[r] = 0.0;
                        }
                        out.source_nnz = usize::MAX;
                        return Err(LuError::Singular(format!(
                            "underflow/singular pivot {pv:e} in GP LU at column {k}"
                        )));
                    }
                    GpPivotPolicy::Perturb => {
                        tiny_pivots += 1;
                        pv = if pv >= 0.0 { perturb_mag } else { -perturb_mag };
                    }
                }
            }
            (pr, pv)
        };

        ws.x_work[piv_row] = 0.0;
        out.p[k] = piv_row;
        out.pinv[piv_row] = k;
        out.u_diag[k] = piv_val;

        // 4. Scale L[:, k] /= piv_val, store in compact CSC (old row indices during factor),
        // and clear every touched x_work[r] back to 0.0.
        let inv_piv = 1.0 / piv_val;
        max_multiplier = max_multiplier.max(all_rows_max * inv_piv.abs());
        for &r in &ws.touched_unpiv {
            if r == piv_row {
                continue;
            }
            let val = ws.x_work[r];
            ws.x_work[r] = 0.0;
            let multiplier = val * inv_piv;
            if !multiplier.is_finite() {
                ws.x_work[..n].fill(0.);
                return Err(LuError::NumericalBreakdown(format!(
                    "nonfinite GP multiplier in column {k}"
                )));
            }
            out.l_row_idx.push(r);
            out.l_val.push(multiplier);
        }
        flops += ws.touched_unpiv.len().saturating_sub(1) as f64;
        out.l_col_ptr[k + 1] = out.l_row_idx.len();
        if PRUNE {
            prune_reach(k, top, out, ws);
        }
    }

    // 5. Remap L row indices from old row space to permuted pivot row space `pinv[r] > j`
    // in one O(nnz(L)) pass so solves and refactor_same_pivots avoid pinv indirection.
    for r in &mut out.l_row_idx {
        *r = out.pinv[*r];
    }

    out.source_nnz = a.nnz();
    out.nnz_l = out.l_val.len() + n;
    out.nnz_u = out.u_val.len() + n;
    out.flops = flops;
    out.tiny_pivots = tiny_pivots;
    Ok(())
}

/// Attempt fast zero-DFS, zero-allocation numeric refactorization reusing `factors.pinv`
/// and the existing `(L, U)` sparsity pattern.
///
/// Returns `Ok(true)` if all pivots satisfied `|piv| >= refactor_tol * max_col` and remained
/// finite/invertible; returns `Ok(false)` on pivot growth/breakdown or pattern mismatch
/// (leaving `ws.x_work` cleanly zeroed so the caller can fall back to full pivoting).
/// A changed input is supported if its nonzeros fit the previous factor pattern.
/// A failed numerical update can overwrite part of the factors. Run
/// [`refactor_same_pivots`] or rebuild them before solving again.
pub fn try_refactor_same_pivots(
    a: &CscMatrix,
    factors: &mut GpFactors,
    opts: &LuOptions,
    refactor_tol: f64,
    ws: &mut GpWorkspace,
) -> Result<bool, LuError> {
    try_replay(a, factors, opts, refactor_tol, GpPivotPolicy::Strict, ws)
}

fn try_replay(
    a: &CscMatrix,
    factors: &mut GpFactors,
    opts: &LuOptions,
    refactor_tol: f64,
    policy: GpPivotPolicy,
    ws: &mut GpWorkspace,
) -> Result<bool, LuError> {
    opts.validate()?;
    let n = factors.n;
    if !a.is_square() || a.n_cols != n {
        return Err(LuError::DimensionMismatch(format!(
            "try_refactor_same_pivots matrix {}x{} != factor dim {n}",
            a.n_rows, a.n_cols
        )));
    }
    if !refactor_tol.is_finite() || refactor_tol < 0. {
        return Err(LuError::InvalidOption(
            "GP refactor tolerance must be finite and nonnegative".into(),
        ));
    }
    let previous = std::mem::replace(&mut factors.source_nnz, usize::MAX);
    if a.nnz() != previous {
        return Ok(false);
    }
    if n == 0 {
        factors.source_nnz = 0;
        return Ok(true);
    }

    ws.ensure_size(n);
    let x = &mut ws.x_work[..n];

    let mut max_a_abs = 0.0f64;
    for &v in &a.values {
        if !v.is_finite() {
            return Err(LuError::InvalidMatrix(format!(
                "non-finite value {v} in refactor_same_pivots"
            )));
        }
        let av = v.abs();
        if av > max_a_abs {
            max_a_abs = av;
        }
    }
    let tiny_thresh = opts.small_pivot_tol * max_a_abs;
    let mut tiny_pivots = 0usize;
    let mut max_multiplier = 1.0_f64;

    let l_ptr = &factors.l_col_ptr;
    let l_row = &factors.l_row_idx;
    let u_ptr = &factors.u_col_ptr;
    let u_row = &factors.u_row_idx;
    let pinv = &factors.pinv;
    let col_perm = &factors.col_perm;

    for k in 0..n {
        let c = if col_perm.is_empty() { k } else { col_perm[k] };
        let a_start = a.col_ptr[c];
        let a_end = a.col_ptr[c + 1];
        let mut col_a_max = 0.0f64;
        let mut max_upper = 0.0_f64;

        // 1. Scatter A[:, c] into permuted row coordinates x[pinv[r]].
        for idx in a_start..a_end {
            let pr = pinv[a.row_idx[idx]];
            let v = a.values[idx];
            let av = v.abs();
            if av > col_a_max {
                col_a_max = av;
            }
            x[pr] += v;
        }

        // 2. Sparse triangular solve over stored topological U[:, k] indices (no DFS!).
        let u_start = u_ptr[k];
        let u_end = u_ptr[k + 1];
        for p_u in u_start..u_end {
            let j = u_row[p_u];
            let xj = x[j];
            if !xj.is_finite() {
                x.fill(0.);
                return Ok(false);
            }
            x[j] = 0.0;
            factors.u_val[p_u] = xj;
            max_upper = max_upper.max(xj.abs());
            if xj != 0.0 {
                let l_start_j = l_ptr[j];
                let l_end_j = l_ptr[j + 1];
                for p_l in l_start_j..l_end_j {
                    x[l_row[p_l]] -= factors.l_val[p_l] * xj;
                }
            }
        }

        // 3. Check pivot stability |x[k]| >= refactor_tol * max_col over {k} U L[:, k].
        let piv = x[k];
        let mut max_col = piv.abs();
        let l_start_k = l_ptr[k];
        let l_end_k = l_ptr[k + 1];
        for p_l in l_start_k..l_end_k {
            let av = x[l_row[p_l]].abs();
            if !av.is_finite() {
                x.fill(0.);
                return Ok(false);
            }
            if av > max_col {
                max_col = av;
            }
        }

        let col_strict_thresh = if opts.small_pivot_tol == 0.0 {
            strict_singular_rel_tol(n) * col_a_max.max(max_multiplier * max_upper)
        } else {
            0.0
        };
        let mut piv_cancelled = false;
        if col_strict_thresh > 0.0 && piv.abs() > 0.0 && piv.abs() <= col_strict_thresh {
            let mut piv_term_max = 0.0f64;
            for idx in a_start..a_end {
                if pinv[a.row_idx[idx]] == k {
                    let av = a.values[idx].abs();
                    if av > piv_term_max {
                        piv_term_max = av;
                    }
                }
            }
            for p_u in u_start..u_end {
                let j = u_row[p_u];
                let axj = factors.u_val[p_u].abs();
                if axj == 0.0 {
                    continue;
                }
                for p_l in l_ptr[j]..l_ptr[j + 1] {
                    if l_row[p_l] == k {
                        let term = factors.l_val[p_l].abs() * axj;
                        if term > piv_term_max {
                            piv_term_max = term;
                        }
                    }
                }
            }
            piv_cancelled = piv.abs() <= strict_singular_rel_tol(n) * piv_term_max;
        }
        let inv_piv = 1.0 / piv;
        let piv_ok = piv.is_finite()
            && max_col.is_finite()
            && inv_piv.is_finite()
            && piv != 0.0
            && max_col > 0.0
            && !piv_cancelled
            && piv.abs() >= refactor_tol * max_col;

        if !piv_ok {
            // Leave x_work cleanly zeroed before signaling fallback.
            x[k] = 0.0;
            for p_l in l_start_k..l_end_k {
                x[l_row[p_l]] = 0.0;
            }
            for idx in a_start..a_end {
                x[pinv[a.row_idx[idx]]] = 0.0;
            }
            return Ok(false);
        }

        max_multiplier = max_multiplier.max(max_col * inv_piv.abs());
        if piv.abs() < tiny_thresh {
            if policy == GpPivotPolicy::Perturb {
                // A perturbation changes downstream pivots. Rebuild before
                // overwriting the remaining columns with an obsolete replay.
                x.fill(0.);
                return Ok(false);
            }
            tiny_pivots += 1;
        }
        factors.u_diag[k] = piv;
        x[k] = 0.0;

        for p_l in l_start_k..l_end_k {
            let r = l_row[p_l];
            let multiplier = x[r] * inv_piv;
            if !multiplier.is_finite() {
                x.fill(0.);
                return Ok(false);
            }
            factors.l_val[p_l] = multiplier;
            x[r] = 0.0;
        }

        // Equal nnz does not guarantee the same pattern. The prior
        // symbolic reach is closed under all the L updates just applied.
        // After clearing its U, pivot and L rows, any remaining nonzero
        // on the input support lies outside that reach. Rebuild instead
        // of silently dropping it and leaking it into the next column.
        if a.row_idx[a_start..a_end].iter().any(|&r| x[pinv[r]] != 0.) {
            x.fill(0.);
            return Ok(false);
        }
    }

    factors.tiny_pivots = tiny_pivots;
    factors.source_nnz = a.nnz();
    Ok(true)
}

/// Fast numeric refactorization reusing existing pivots when numerically safe, automatically
/// falling back to full Gilbert-Peierls pivoting on pivot growth or breakdown.
pub fn refactor_same_pivots(
    a: &CscMatrix,
    factors: &mut GpFactors,
    opts: &LuOptions,
    ws: &mut GpWorkspace,
) -> Result<RefactorOutcome, LuError> {
    refactor_same_pivots_with_tol(a, factors, opts, default_refactor_tol(opts), ws)
}

/// Same as [`refactor_same_pivots`] with an explicit pivot stability tolerance `refactor_tol`.
pub fn refactor_same_pivots_with_tol(
    a: &CscMatrix,
    factors: &mut GpFactors,
    opts: &LuOptions,
    refactor_tol: f64,
    ws: &mut GpWorkspace,
) -> Result<RefactorOutcome, LuError> {
    refactor_with_policy(a, factors, opts, refactor_tol, GpPivotPolicy::Strict, ws)
}

pub(crate) fn refactor_with_policy(
    a: &CscMatrix,
    factors: &mut GpFactors,
    opts: &LuOptions,
    refactor_tol: f64,
    policy: GpPivotPolicy,
    ws: &mut GpWorkspace,
) -> Result<RefactorOutcome, LuError> {
    if try_replay(a, factors, opts, refactor_tol, policy, ws)? {
        return Ok(RefactorOutcome::ReusedPivots);
    }
    // Preserve column permutation across fallback re-factor without allocating when empty.
    let saved_col_perm = if factors.col_perm.is_empty() {
        None
    } else {
        Some(std::mem::take(&mut factors.col_perm))
    };
    gp_factor_into(a, saved_col_perm.as_deref(), opts, policy, ws, factors)?;
    Ok(RefactorOutcome::Repivoted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    fn make_unsym_convdiff(nx: usize, ny: usize, peclet: f64) -> CscMatrix {
        let n = nx * ny;
        let mut tri = TripletMatrix::with_capacity(n, n, 5 * n);
        for iy in 0..ny {
            for ix in 0..nx {
                let id = iy * nx + ix;
                tri.push(id, id, 4.0 + 0.5 * peclet);
                if ix > 0 {
                    tri.push(id, id - 1, -1.0 - peclet);
                }
                if ix + 1 < nx {
                    tri.push(id, id + 1, -1.0 + 0.1 * peclet);
                }
                if iy > 0 {
                    tri.push(id, id - nx, -1.0 - 0.7 * peclet);
                }
                if iy + 1 < ny {
                    tri.push(id, id + nx, -1.0 + 0.05 * peclet);
                }
            }
        }
        tri.to_csc().unwrap()
    }

    #[test]
    fn test_gp_lu_convdiff_and_transpose() {
        let a = make_unsym_convdiff(20, 20, 15.0);
        let n = a.n_cols;
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::with_capacity(n);
        let factors = gp_factor(&a, None, &opts, &mut ws).unwrap();

        let x_true: Vec<f64> = (0..n)
            .map(|i| (0.7 * i as f64 + 1.0).sin() + 0.5 * (0.3 * i as f64).cos())
            .collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        let mut x = vec![0.0; n];
        factors.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "GP forward berr too high: {berr:e}");

        // Transpose solve A^T x_t = b_t
        let mut b_t = vec![0.0; n];
        a.spmv_t(&x_true, &mut b_t);
        let mut x_t = vec![0.0; n];
        factors
            .solve_transpose_into(&b_t, &mut x_t, &mut ws.solve_work)
            .unwrap();
        let at = a.transpose();
        let berr_t = at.backward_error(&x_t, &b_t);
        assert!(berr_t < 1e-13, "GP transpose berr too high: {berr_t:e}");

        // Workspace x_work must remain strictly zeroed.
        assert!(ws.x_work[..n].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_gp_lu_zero_diagonal_and_col_perm() {
        // Shifted permutation + unsymmetric fill (zeros on the entire diagonal)
        let n = 64;
        let mut tri = TripletMatrix::new(n, n);
        for i in 0..n {
            tri.push(i, (i + 1) % n, 3.5);
            tri.push(i, (i + 7) % n, -0.8);
            tri.push(i, (i + 19) % n, 0.25);
        }
        let a = tri.to_csc().unwrap();
        let col_perm: Vec<usize> = (0..n).rev().collect();
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        let factors = gp_factor(&a, Some(&col_perm), &opts, &mut ws).unwrap();

        let x_true: Vec<f64> = (0..n).map(|i| ((i * 13) as f64).sin()).collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);
        let mut x = vec![0.0; n];
        factors.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr < 1e-13, "zero-diag + col_perm berr={berr:e}");
    }

    #[test]
    fn test_gp_lu_refactor_fast_and_fallback() {
        let mut a = make_unsym_convdiff(12, 12, 5.0);
        let n = a.n_cols;
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::with_capacity(n);
        let mut factors = gp_factor(&a, None, &opts, &mut ws).unwrap();

        // Small smooth perturbation -> must reuse pivots with zero DFS.
        for (i, v) in a.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.03 * ((i as f64).sin());
        }
        let outcome = refactor_same_pivots(&a, &mut factors, &opts, &mut ws).unwrap();
        assert_eq!(outcome, RefactorOutcome::ReusedPivots);

        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);
        let mut x = vec![0.0; n];
        factors.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
        assert!(a.backward_error(&x, &b) < 1e-13);

        // Now zero out a diagonal pivot on a 4x4 matrix to force pivot-growth fallback!
        let mut t = TripletMatrix::new(4, 4);
        // Initially diagonally dominant
        t.push(0, 0, 10.0);
        t.push(0, 1, 2.0);
        t.push(1, 0, 1.0);
        t.push(1, 1, 10.0);
        t.push(1, 2, 1.0);
        t.push(2, 1, 2.0);
        t.push(2, 2, 10.0);
        t.push(2, 3, 1.0);
        t.push(3, 2, 3.0);
        t.push(3, 3, 10.0);
        let mut m = t.to_csc().unwrap();
        let mut f4 = gp_factor(&m, None, &opts, &mut ws).unwrap();
        // Mutate (0, 0) to 0.0 -> forces fallback repivot onto row 1!
        for idx in m.col_ptr[0]..m.col_ptr[1] {
            if m.row_idx[idx] == 0 {
                m.values[idx] = 0.0;
            }
        }
        let outcome2 = refactor_same_pivots(&m, &mut f4, &opts, &mut ws).unwrap();
        assert_eq!(outcome2, RefactorOutcome::Repivoted);
        let xt4 = [1.0, -2.0, 3.0, -4.0];
        let mut b4 = [0.0; 4];
        m.spmv(&xt4, &mut b4);
        let mut x4 = [0.0; 4];
        f4.solve_into(&b4, &mut x4, &mut ws.solve_work).unwrap();
        assert!(m.backward_error(&x4, &b4) < 1e-14);
    }

    #[test]
    fn test_gp_lu_singular_and_extract_csc() {
        let mut tri = TripletMatrix::new(3, 3);
        tri.push(0, 0, 1.0);
        tri.push(0, 1, 2.0);
        tri.push(1, 0, 2.0);
        tri.push(1, 1, 4.0);
        tri.push(2, 2, 5.0);
        let a = tri.to_csc().unwrap();
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        assert!(matches!(
            gp_factor(&a, None, &opts, &mut ws),
            Err(LuError::Singular(_))
        ));

        // Non-singular extract_lu_csc check
        let a_ok = make_unsym_convdiff(5, 5, 3.0);
        let f = gp_factor(&a_ok, None, &opts, &mut ws).unwrap();
        let (l_csc, u_csc) = f.extract_lu_csc().unwrap();
        assert_eq!(l_csc.nnz(), f.nnz_l);
        assert_eq!(u_csc.nnz(), f.nnz_u);
    }

    #[test]
    fn test_gp_lu_strict_singular_rounding_noise_and_recovery() {
        // Scaled duplicate row (row 1 = 2.5 * row 0) with non-dyadic values so elimination
        // produces ~1e-16 cancellation noise rather than exact 0.0.
        let n = 8;
        let mut tri = TripletMatrix::new(n, n);
        for j in 0..n {
            let v0 = ((j as f64) * 1.37 + 0.71).sin() + 2.3;
            tri.push(0, j, v0);
            tri.push(1, j, 2.5 * v0);
        }
        for i in 2..n {
            for j in 0..n {
                let v = if i == j {
                    5.0 + 0.1 * (i as f64)
                } else {
                    ((i * 7 + j * 13) as f64).cos() * 0.3
                };
                tri.push(i, j, v);
            }
        }
        let a_sing = tri.to_csc().unwrap();
        let strict_opts = LuOptions {
            small_pivot_tol: 0.0,
            ..LuOptions::default()
        };
        let mut ws = GpWorkspace::new();
        assert!(matches!(
            gp_factor(&a_sing, None, &strict_opts, &mut ws),
            Err(LuError::Singular(_))
        ));

        // Non-singular ill-conditioned matrix (cond ~ 1e14) must still succeed under strict mode.
        let mut t_ill = TripletMatrix::new(4, 4);
        t_ill.push(0, 0, 1.0);
        t_ill.push(0, 1, 0.3);
        t_ill.push(1, 0, 0.2);
        t_ill.push(1, 1, 1.0);
        t_ill.push(2, 2, 1.0);
        t_ill.push(2, 3, 1.0);
        t_ill.push(3, 2, 1.0);
        t_ill.push(3, 3, 1.0 + 1e-13);
        let a_ill = t_ill.to_csc().unwrap();
        let mut f_ill = gp_factor(&a_ill, None, &strict_opts, &mut ws).unwrap();
        let x_true = [1.0, -2.0, 0.5, -0.5];
        let mut b = [0.0; 4];
        a_ill.spmv(&x_true, &mut b);
        let mut x = [0.0; 4];
        f_ill.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
        assert!(a_ill.backward_error(&x, &b) < 1e-12);

        // Failed refactor (rank drop) followed by recovery refactor with good values must not panic.
        let mut a_drop = a_ill.clone();
        for idx in a_drop.col_ptr[3]..a_drop.col_ptr[4] {
            if a_drop.row_idx[idx] == 3 {
                a_drop.values[idx] = 1.0; // makes rows 2 and 3 identical
            }
        }
        assert!(matches!(
            refactor_same_pivots(&a_drop, &mut f_ill, &strict_opts, &mut ws),
            Err(LuError::Singular(_))
        ));
        // Now recover cleanly with original non-singular values:
        refactor_same_pivots(&a_ill, &mut f_ill, &strict_opts, &mut ws).unwrap();
        f_ill.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
        assert!(a_ill.backward_error(&x, &b) < 1e-12);
    }

    #[test]
    fn test_gp_lu_extreme_1e12_row_col_scaling_120_random() {
        // Regression test: 120 random well-conditioned nonsingular sparse matrices scaled by
        // 1e+-12 on both rows and columns must NEVER be falsely rejected as singular under
        // strict mode (`small_pivot_tol == 0.0`), in both `gp_factor` and `refactor_same_pivots`.
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 ^= self.0 >> 12;
                self.0 ^= self.0 << 25;
                self.0 ^= self.0 >> 27;
                self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
            }
            fn next_f64(&mut self) -> f64 {
                ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            }
        }
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);

        let strict_opts = LuOptions {
            small_pivot_tol: 0.0,
            ..LuOptions::default()
        };
        let mut ws = GpWorkspace::new();

        for trial in 0..120usize {
            let n = if trial % 3 == 0 { 100 } else { 80 };
            let dr: Vec<f64> = (0..n)
                .map(|_| 10.0_f64.powf(-12.0 + 24.0 * rng.next_f64()))
                .collect();
            let dc: Vec<f64> = (0..n)
                .map(|_| 10.0_f64.powf(-12.0 + 24.0 * rng.next_f64()))
                .collect();

            let mut tri = TripletMatrix::with_capacity(n, n, 6 * n);
            if trial % 3 == 0 {
                // Zero-diagonal shifted cycle + sparse off-diagonals
                for i in 0..n {
                    let s1 = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    let c1 = (i + 1) % n;
                    tri.push(i, c1, dr[i] * (s1 * (2.5 + 1.5 * rng.next_f64())) * dc[c1]);
                    let c2 = (i + 7) % n;
                    tri.push(i, c2, dr[i] * (-0.5 + rng.next_f64()) * dc[c2]);
                    let c3 = (rng.next_u64() as usize) % n;
                    if c3 != c1 && c3 != c2 {
                        tri.push(i, c3, dr[i] * (-0.3 + 0.6 * rng.next_f64()) * dc[c3]);
                    }
                }
            } else {
                // Diagonally-boosted random sparse matrix
                for i in 0..n {
                    let diag = 2.0 + 2.0 * rng.next_f64();
                    tri.push(i, i, dr[i] * diag * dc[i]);
                    for _ in 0..3 {
                        let j = (rng.next_u64() as usize) % n;
                        if j != i {
                            let val = -0.6 + 1.2 * rng.next_f64();
                            tri.push(i, j, dr[i] * val * dc[j]);
                        }
                    }
                }
            }

            let mut a = tri.to_csc().unwrap();
            let mut factors = gp_factor(&a, None, &strict_opts, &mut ws).unwrap_or_else(|e| {
                panic!("trial {trial} (n={n}): false singularity on 1e+-12 scaled matrix: {e}")
            });

            // Verify forward solve normwise backward error (raw GP-LU without IR)
            let x_true: Vec<f64> = (0..n)
                .map(|i| ((0.7 * i as f64 + trial as f64).sin() + 0.5) / dc[i])
                .collect();
            let mut b = vec![0.0; n];
            a.spmv(&x_true, &mut b);
            let mut x = vec![0.0; n];
            factors.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
            let berr = a.backward_error(&x, &b);
            assert!(
                berr <= 1e-12,
                "trial {trial}: poor forward backward error berr={berr:e}"
            );

            // Also verify refactor_same_pivots does not falsely reject
            for (k, v) in a.values.iter_mut().enumerate() {
                *v *= 1.0 + 0.02 * ((k as f64 + trial as f64).sin());
            }
            refactor_same_pivots(&a, &mut factors, &strict_opts, &mut ws).unwrap_or_else(|e| {
                panic!("trial {trial}: false singularity on refactor_same_pivots: {e}")
            });
        }
    }

    #[test]
    fn failed_replay_cannot_solve_a_partially_updated_factor() {
        use crate::numeric::solve::{LinearFactor, SolveWorkspace};
        let mut a = CscMatrix::new(
            3,
            3,
            vec![0, 1, 2, 4],
            vec![0, 1, 1, 2],
            vec![2., 3., 1., 4.],
        )
        .unwrap();
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        let mut factors = gp_factor(&a, None, &opts, &mut ws).unwrap();
        a.values[0] = 8.;
        a.row_idx[2] = 0;
        assert!(!try_refactor_same_pivots(&a, &mut factors, &opts, 0.1, &mut ws).unwrap());
        assert!(ws.x_work.iter().all(|&x| x == 0.));
        let mut x = [0.; 3];
        let mut work = [0.; 3];
        let b = [11., 6., 12.];
        assert!(factors.solve_into(&b, &mut x, &mut work).is_err());
        assert!(factors.solve_transpose_into(&b, &mut x, &mut work).is_err());
        assert!(factors.extract_lu_csc().is_err());
        let mut sol_ws = SolveWorkspace::default();
        assert!(
            factors
                .solve_multi_rhs_once_ws(&[1.; 6], &mut [0.; 6], 2, &mut sol_ws)
                .is_err()
        );
        assert_eq!(
            refactor_same_pivots(&a, &mut factors, &opts, &mut ws).unwrap(),
            RefactorOutcome::Repivoted
        );
        factors.solve_into(&b, &mut x, &mut work).unwrap();
        assert_eq!(x, [1., 2., 3.]);
        // A stored zero outside the previous reach needs no new slot.
        a.row_idx[2] = 1;
        a.values[2] = -0.;
        assert!(try_refactor_same_pivots(&a, &mut factors, &opts, 0.1, &mut ws).unwrap());
        assert!(ws.x_work.iter().all(|&x| x == 0.));
        factors
            .solve_into(&[8., 6., 12.], &mut x, &mut work)
            .unwrap();
        assert_eq!(x, [1., 2., 3.]);
        a.values[2] = 1.;
        assert!(!try_refactor_same_pivots(&a, &mut factors, &opts, 0.1, &mut ws).unwrap());
    }

    #[test]
    fn failed_factor_rejects_stale_solve_then_recovers() {
        let mut a = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![1., 1.]).unwrap();
        let mut ws = GpWorkspace::new();
        let opts = LuOptions::default();
        let mut factors = gp_factor(&a, Some(&[1, 0]), &opts, &mut ws).unwrap();
        for bad in [0., f64::NAN, f64::INFINITY] {
            a.values[0] = bad;
            assert!(refactor_same_pivots(&a, &mut factors, &opts, &mut ws).is_err());
            assert!(
                factors
                    .solve_into(&[2., 3.], &mut [0.; 2], &mut [0.; 2])
                    .is_err()
            );
            a.values[0] = 1.;
            refactor_same_pivots(&a, &mut factors, &opts, &mut ws).unwrap();
            let mut x = [0.; 2];
            factors.solve_into(&[2., 3.], &mut x, &mut [0.; 2]).unwrap();
            assert_eq!(x, [2., 3.]);
            assert_eq!(factors.col_perm, [1, 0]);
        }
        for tol in [-1., f64::NAN, f64::INFINITY] {
            assert!(matches!(
                try_refactor_same_pivots(&a, &mut factors, &opts, tol, &mut ws),
                Err(LuError::InvalidOption(_))
            ));
        }
    }

    #[test]
    fn timestamp_rollover_clears_the_entire_reused_workspace() {
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::with_capacity(9);
        let a = make_unsym_convdiff(3, 3, 1.);
        let small = make_unsym_convdiff(2, 2, 1.);
        // All valid tags initially belong to an earlier big block.
        ws.mark.fill(6);
        ws.mark_tag = u32::MAX;
        gp_factor(&small, None, &opts, &mut ws).unwrap();
        let f = gp_factor(&a, None, &opts, &mut ws).unwrap();
        let mut x = [0.; 9];
        f.solve_into(&[1.; 9], &mut x, &mut [0.; 9]).unwrap();
        assert!(a.backward_error(&x, &[1.; 9]) < 1e-14);
    }

    #[test]
    fn perturbation_checks_magnitude_and_counts_unrepresentable_inverses() {
        let mut a = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![1e305, 0.]).unwrap();
        let mut ws = GpWorkspace::new();
        let mut opts = LuOptions {
            small_pivot_tol: 1e5,
            ..Default::default()
        };
        let mut f = GpFactors::default();
        assert!(matches!(
            gp_factor_into(&a, None, &opts, GpPivotPolicy::Perturb, &mut ws, &mut f),
            Err(LuError::NumericalBreakdown(_))
        ));
        for x in [-1., f64::INFINITY, f64::NAN] {
            opts.small_pivot_tol = x;
            assert!(matches!(
                gp_factor_into(&a, None, &opts, GpPivotPolicy::Perturb, &mut ws, &mut f),
                Err(LuError::InvalidOption(_))
            ));
        }
        a.values.copy_from_slice(&[1e-305, 1e-310]);
        opts.small_pivot_tol = 1e-8;
        gp_factor_into(&a, None, &opts, GpPivotPolicy::Perturb, &mut ws, &mut f).unwrap();
        assert!(
            f.u_diag
                .iter()
                .all(|&x| x.is_finite() && (1. / x).is_finite())
        );
        assert_eq!(f.tiny_pivots, 1);
        opts.small_pivot_tol = f64::NAN;
        assert!(matches!(
            try_refactor_same_pivots(&a, &mut f, &opts, 0.1, &mut ws),
            Err(LuError::InvalidOption(_))
        ));
    }

    #[test]
    fn growing_multipliers_trigger_the_column_cancellation_check() {
        // 1/3+1/6-1/2 is exactly zero in the input system. The computed
        // Schur terms reach 5000 although the largest input value is 100.
        let mut a = CscMatrix::new(
            4,
            4,
            vec![0, 2, 4, 6, 10],
            vec![0, 3, 1, 3, 2, 3, 0, 1, 2, 3],
            vec![3., 100., 6., 100., -2., 100., 100., 100., 100., 1.],
        )
        .unwrap();
        let mut ws = GpWorkspace::new();
        let opts = LuOptions {
            pivot_tol: 0.001,
            ..LuOptions::default()
        };
        let mut f = gp_factor(&a, None, &opts, &mut ws).unwrap();
        a.values[9] = 0.;
        assert!(!try_refactor_same_pivots(&a, &mut f, &opts, 0.001, &mut ws).unwrap());
        assert!(matches!(
            gp_factor(&a, None, &opts, &mut ws),
            Err(LuError::Singular(_))
        ));
        a.values[9] = 1.;
        gp_factor(&a, None, &opts, &mut ws).unwrap();
    }

    #[test]
    fn perturbation_policy_survives_both_refactor_paths() {
        let mut a = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![2., 1.]).unwrap();
        let mut ws = GpWorkspace::new();
        let opts = LuOptions {
            small_pivot_tol: 1e-8,
            ..LuOptions::default()
        };
        let mut f = GpFactors::default();
        gp_factor_into(&a, None, &opts, GpPivotPolicy::Perturb, &mut ws, &mut f).unwrap();
        for v in [1e-12, 0., -1e-12, 0.5] {
            a.values[1] = v;
            let mut reference = GpFactors::default();
            gp_factor_into(
                &a,
                None,
                &opts,
                GpPivotPolicy::Perturb,
                &mut ws,
                &mut reference,
            )
            .unwrap();
            refactor_with_policy(&a, &mut f, &opts, 0.1, GpPivotPolicy::Perturb, &mut ws).unwrap();
            assert_eq!(f.u_diag, reference.u_diag);
            assert_eq!(f.tiny_pivots, reference.tiny_pivots);
        }
    }

    #[test]
    fn pruning_preserves_topological_reach_pivoting_and_refactor() {
        let mut ws = GpWorkspace::new();
        let mut reference = GpWorkspace::new();
        let opts = LuOptions {
            pivot_tol: 0.9,
            ..LuOptions::default()
        };
        let mut shortened = 0;
        let mut seed = 41_u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for trial in 0..96 {
            let n = 17 + trial % 32;
            let mut q: Vec<_> = (0..n).collect();
            for c in 1..n {
                q.swap(c, rand() as usize % (c + 1));
            }
            // Independent directed edges, explicit zeros and a shifted
            // dominant transversal force nontrivial partial pivoting.
            let shift = trial % n;
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                for i in 0..n {
                    let r = (i + shift) % n;
                    if i == j {
                        t.push(r, j, 2. * n as f64);
                    } else if rand() % 9 < 1 + (trial % 4) as u64 {
                        let v = (rand() % 17) as f64 / 8. - 1.;
                        t.push(r, j, if v == 0. { 0.125 } else { v });
                    }
                }
            }
            let mut a = t.to_csc().unwrap();
            for i in (0..a.nnz()).step_by(13) {
                if a.values[i].abs() < 2. {
                    a.values[i] = 0.;
                }
            }
            let mut f = gp_factor(&a, Some(&q), &opts, &mut ws).unwrap();
            let mut g = GpFactors::default();
            factor_core::<false>(
                &a,
                Some(&q),
                &opts,
                GpPivotPolicy::Strict,
                &mut reference,
                &mut g,
            )
            .unwrap();
            assert_eq!(f.p, g.p);
            assert_eq!((f.nnz_l, f.nnz_u), (g.nnz_l, g.nnz_u));
            for k in 0..n {
                shortened += usize::from(ws.reach_end[k] < f.l_col_ptr[k + 1]);
                let u = &f.u_row_idx[f.u_col_ptr[k]..f.u_col_ptr[k + 1]];
                let mut pos = vec![n; n];
                for (p, &j) in u.iter().enumerate() {
                    pos[j] = p;
                }
                let mut ur = g.u_row_idx[g.u_col_ptr[k]..g.u_col_ptr[k + 1]].to_vec();
                let mut got = u.to_vec();
                got.sort_unstable();
                ur.sort_unstable();
                assert_eq!(got, ur);
                let mut lr = g.l_row_idx[g.l_col_ptr[k]..g.l_col_ptr[k + 1]].to_vec();
                let mut got = f.l_row_idx[f.l_col_ptr[k]..f.l_col_ptr[k + 1]].to_vec();
                got.sort_unstable();
                lr.sort_unstable();
                assert_eq!(got, lr);
                for &j in u {
                    for &r in &f.l_row_idx[f.l_col_ptr[j]..f.l_col_ptr[j + 1]] {
                        if r < k {
                            assert!(pos[j] < pos[r] && pos[r] < n);
                        }
                    }
                }
            }
            let rhs: Vec<_> = (0..n).map(|k| (k as f64 * 0.33).sin()).collect();
            let mut x = vec![0.; n];
            for pass in 0..2 {
                if pass != 0 {
                    for (i, v) in a.values.iter_mut().enumerate() {
                        *v = if *v == 0. {
                            0.125
                        } else {
                            *v * (1. + 0.01 * (i % 3) as f64)
                        };
                    }
                    assert_eq!(
                        refactor_same_pivots(&a, &mut f, &opts, &mut ws).unwrap(),
                        RefactorOutcome::ReusedPivots
                    );
                }
                f.solve_into(&rhs, &mut x, &mut ws.solve_work).unwrap();
                assert!(a.backward_error(&x, &rhs) < 1e-14);
                f.solve_transpose_into(&rhs, &mut x, &mut ws.solve_work)
                    .unwrap();
                assert!(a.transpose().backward_error(&x, &rhs) < 1e-14);
                let (l, u) = f.extract_lu_csc().unwrap();
                let mut temp = vec![0.; n];
                let mut direct = vec![0.; n];
                for (j, &c) in q.iter().enumerate() {
                    temp[c] = rhs[j];
                }
                a.spmv(&temp, &mut direct);
                u.spmv(&rhs, &mut temp);
                l.spmv(&temp, &mut x);
                for k in 0..n {
                    assert!((x[k] - direct[f.p[k]]).abs() < 5e-13);
                }
            }
            assert!(ws.x_work.iter().all(|&x| x == 0.));
        }
        assert!(shortened > 100);
    }

    #[test]
    fn replay_rejects_an_entry_outside_the_factor_pattern() {
        let a = CscMatrix::new(
            3,
            3,
            vec![0, 2, 3, 4],
            vec![0, 1, 1, 2],
            vec![4., 1., 5., 6.],
        )
        .unwrap();
        let mut b = a.clone();
        b.row_idx[1] = 2;
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        let mut factors = gp_factor(&a, None, &opts, &mut ws).unwrap();
        assert_eq!(
            refactor_same_pivots(&b, &mut factors, &opts, &mut ws).unwrap(),
            RefactorOutcome::Repivoted,
        );
        assert!(ws.x_work.iter().all(|&x| x == 0.));
        let mut x = [0.; 3];
        let mut work = [0.; 3];
        factors
            .solve_into(&[4., 10., 19.], &mut x, &mut work)
            .unwrap();
        assert_eq!(x, [1., 2., 3.]);
    }

    #[test]
    fn nonfinite_upper_entries_do_not_escape_or_poison_the_next_factor() {
        // U(1,2) overflows. Column 1 has no trailing rows to carry this
        // error into the next pivot, which is exactly one.
        let mut a = CscMatrix::new(
            3,
            3,
            vec![0, 2, 3, 6],
            vec![0, 1, 1, 0, 1, 2],
            vec![1., 1., 1., 1., -1., 1.],
        )
        .unwrap();
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        let mut factors = gp_factor(&a, None, &opts, &mut ws).unwrap();
        a.values[3] = 1e308;
        a.values[4] = -1e308;
        assert!(matches!(
            refactor_same_pivots(&a, &mut factors, &opts, &mut ws),
            Err(LuError::NumericalBreakdown(_))
        ));
        assert!(ws.x_work.iter().all(|&x| x == 0.));
        assert!(matches!(
            gp_factor(&a, None, &opts, &mut ws),
            Err(LuError::NumericalBreakdown(_))
        ));
        a.values[3] = 2.;
        a.values[4] = 3.;
        let good = gp_factor(&a, None, &opts, &mut ws).unwrap();
        assert!(good.l_val.iter().chain(&good.u_val).all(|x| x.is_finite()));
    }

    #[test]
    fn reject_invalid_gp_column_permutations_before_scattering() {
        let a = make_unsym_convdiff(3, 2, 1.);
        let opts = LuOptions::default();
        let mut ws = GpWorkspace::new();
        for perm in [[0, 1, 2, 3, 4, 4], [6, 1, 2, 3, 4, 5]] {
            assert!(matches!(
                gp_factor(&a, Some(&perm), &opts, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
        }
        gp_factor(&a, Some(&[5, 0, 3, 2, 1, 4]), &opts, &mut ws).unwrap();
    }
}
