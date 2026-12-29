//! Duff-Koster (2001) MC64 Job 5 maximum-product bipartite matching and exact dual scaling.
//!
//! Given a square sparse matrix `A` (`n x n`) in CSC format, finds a maximum-cardinality matching
//! maximizing `prod_j |A[row_match[j], j]|`, together with dual scaling vectors `row_scale` (`D_r`)
//! and `col_scale` (`D_c`) such that:
//!
//! - `|row_scale[i] * A[i, j] * col_scale[j]| <= 1.0` for all active nonzeros `(i, j)`, and
//! - `|row_scale[i] * A[i, j] * col_scale[j]| == 1.0` on all matched entries `(col_to_row[j], j)`.
//!
//! Algorithm stages:
//! 1. O(nnz) fast path when every column already achieves its maximum magnitude on the diagonal.
//! 2. Arrow-aware sparse-first column ordering, dual initialization (`u`, `v`), and greedy tight-edge
//!    matching (matching ~85-98% of columns in one pass).
//! 3. Hopcroft-Karp maximum matching on the zero-slack tight-edge subgraph (`O(|E_tight| sqrt(n))`,
//!    zero dual edits).
//! 4. Shortest Augmenting Path (Dijkstra) on non-negative reduced costs
//!    `c_ij = col_max_log[j] - ln(|a_ij|) >= 0` using an exact zero-slack queue `q0` paired with a
//!    compact `u32` indexed binary min-heap and exact Hall-component `dead_row` pruning + O(nnz)
//!    reverse-component dual repair for structurally rank-deficient matrices.

use crate::matrix::CscMatrix;
use crate::parallel::DagPool;
use crate::types::{LuError, MatchingResult};

const UNMATCHED: u32 = u32::MAX;
const TIGHT_EPS: f64 = 1e-13;
const DEFAULT_MAX_LOG_SCALE: f64 = 650.0;
/// Unwarmed Dijkstra edge-scan budget is `SCAN_BUDGET_FACTOR * nnz + SCAN_BUDGET_FLOOR`.
const SCAN_BUDGET_FACTOR: u64 = 40;
const SCAN_BUDGET_FLOOR: u64 = 200_000;
/// Minimum nonzeros before engaging deterministic parallel column passes in MC64.
const MC64_PAR_NNZ_THRESHOLD: usize = 500_000;
/// Aggregate cap (64 MiB) on per-chunk private row-max / row-active scratch in parallel MC64.
const MC64_PAR_ROW_SCRATCH_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Pre-computed Ruiz scaling factors passed from a forward warm MC64 run into its reverse probe
/// on `A^T` (swapped: `row = pre_col_scale`, `col = pre_row_scale`).
#[derive(Clone, Copy)]
struct RuizSeed<'a> {
    row: &'a [f64],
    col: &'a [f64],
}

struct SyncMutPtr<T>(*mut T);
// SAFETY: Used exclusively for strictly disjoint per-chunk slices inside `DagPool::parallel_for`.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Partition `0..n_cols` into `n_chunks` deterministic, contiguous, nnz-balanced column ranges.
fn partition_cols_by_nnz(
    col_ptr: &[usize],
    n_cols: usize,
    n_chunks: usize,
) -> Vec<(usize, usize)> {
    let nnz = col_ptr[n_cols];
    let mut ranges = Vec::with_capacity(n_chunks);
    let mut prev = 0usize;
    for t in 1..n_chunks {
        let target = (nnz * t) / n_chunks;
        let next = col_ptr[prev..=n_cols]
            .partition_point(|&p| p < target)
            .saturating_add(prev)
            .min(n_cols);
        if next > prev {
            ranges.push((prev, next));
            prev = next;
        }
    }
    if prev < n_cols {
        ranges.push((prev, n_cols));
    }
    ranges
}

/// Configuration options for Duff-Koster MC64 matching and dual scaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mc64Options {
    /// Entries with `|a_ij| <= zero_tol` are treated as structural zeros (default: `0.0`).
    /// Subnormal entries (`< f64::MIN_POSITIVE`) are also ignored to preserve `ln` accuracy.
    pub zero_tol: f64,
    /// Clamp log-scales to `[-max_log_scale, max_log_scale]` before `exp()` (default: `650.0`).
    pub max_log_scale: f64,
    /// Round final `row_scale` and `col_scale` to nearest powers of two (default: `false`).
    pub power_of_two_scaling: bool,
    /// Enable O(nnz) short-circuit when every column's maximum entry is already on the diagonal
    /// (default: `true`).
    pub fast_diagonal_check: bool,
}

impl Default for Mc64Options {
    fn default() -> Self {
        Self {
            zero_tol: 0.0,
            max_log_scale: DEFAULT_MAX_LOG_SCALE,
            power_of_two_scaling: false,
            fast_diagonal_check: true,
        }
    }
}

/// Compact `u32` indexed binary min-heap for O(log |Q|) decrease-key in MC64 Dijkstra.
#[derive(Clone, Debug, Default)]
struct IndexedMinHeap {
    rows: Vec<u32>,
    pos: Vec<u32>,
}

impl IndexedMinHeap {
    fn resize_for(&mut self, n: usize) {
        self.clear_reset();
        if self.pos.len() < n {
            self.pos.resize(n, UNMATCHED);
        }
    }

    #[inline]
    fn clear_reset(&mut self) {
        for &r in &self.rows {
            self.pos[r as usize] = UNMATCHED;
        }
        self.rows.clear();
    }

    #[inline]
    fn push_or_decrease(&mut self, row: u32, dist: &[f64]) {
        let p = self.pos[row as usize];
        if p == UNMATCHED {
            let idx = self.rows.len();
            self.rows.push(row);
            self.pos[row as usize] = idx as u32;
            self.sift_up(idx, dist);
        } else {
            self.sift_up(p as usize, dist);
        }
    }

    #[inline]
    fn pop(&mut self, dist: &[f64]) -> Option<u32> {
        if self.rows.is_empty() {
            return None;
        }
        let top = self.rows[0];
        self.pos[top as usize] = UNMATCHED;
        let last = self.rows.pop().unwrap();
        if !self.rows.is_empty() {
            self.rows[0] = last;
            self.pos[last as usize] = 0;
            self.sift_down(0, dist);
        }
        Some(top)
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize, dist: &[f64]) {
        let r = self.rows[idx];
        let dr = dist[r as usize];
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let pr = self.rows[parent];
            if dr < dist[pr as usize] {
                self.rows[idx] = pr;
                self.pos[pr as usize] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.rows[idx] = r;
        self.pos[r as usize] = idx as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize, dist: &[f64]) {
        let len = self.rows.len();
        let r = self.rows[idx];
        let dr = dist[r as usize];
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut best = left;
            let mut best_d = dist[self.rows[left] as usize];
            if right < len {
                let rd = dist[self.rows[right] as usize];
                if rd < best_d {
                    best = right;
                    best_d = rd;
                }
            }
            if best_d < dr {
                let br = self.rows[best];
                self.rows[idx] = br;
                self.pos[br as usize] = idx as u32;
                idx = best;
            } else {
                break;
            }
        }
        self.rows[idx] = r;
        self.pos[r as usize] = idx as u32;
    }
}

/// Reusable workspace for [`mc64_match_and_scale_with_workspace`] eliminating heap allocations
/// across repeated matching calls.
#[derive(Clone, Debug, Default)]
pub struct Mc64Workspace {
    col_max: Vec<f64>,
    row_max: Vec<f64>,
    pre_row_scale: Vec<f64>,
    pre_col_scale: Vec<f64>,
    col_max_log: Vec<f64>,
    col_active_deg: Vec<u32>,
    row_active: Vec<bool>,
    edge_cost: Vec<f64>,
    col_wmax: Vec<f64>,
    row_ratio: Vec<f64>,
    col_cost_ready: Vec<bool>,
    u: Vec<f64>,
    v: Vec<f64>,
    row_match: Vec<u32>,
    col_match: Vec<u32>,
    col_order: Vec<u32>,
    // Hopcroft-Karp buffers
    t_ptr: Vec<u32>,
    t_row: Vec<u32>,
    hk_dist: Vec<u32>,
    hk_cur: Vec<u32>,
    hk_q: Vec<u32>,
    path_col: Vec<u32>,
    path_row: Vec<u32>,
    // Dijkstra buffers
    dist: Vec<f64>,
    pred_col: Vec<u32>,
    visited: Vec<bool>,
    dead_row: Vec<bool>,
    touched: Vec<u32>,
    settled: Vec<u32>,
    q0: Vec<u32>,
    heap: IndexedMinHeap,
}

impl Mc64Workspace {
    /// Create an empty reusable workspace.
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare_basic(&mut self, n: usize) {
        self.col_max.clear();
        self.col_max.resize(n, 0.0);
        self.col_active_deg.clear();
        self.col_active_deg.resize(n, 0);
    }

    fn prepare_full(&mut self, n: usize, nnz: usize) {
        self.pre_row_scale.clear();
        self.pre_row_scale.resize(n, 1.0);
        self.pre_col_scale.clear();
        self.pre_col_scale.resize(n, 1.0);
        self.col_max_log.clear();
        self.col_max_log.resize(n, 0.0);
        self.row_active.clear();
        self.row_active.resize(n, false);
        self.edge_cost.clear();
        self.edge_cost.resize(nnz, 0.0);
        self.col_wmax.clear();
        self.col_wmax.resize(n, 0.0);
        self.row_ratio.clear();
        self.row_ratio.resize(n, 0.0);
        self.col_cost_ready.clear();
        self.col_cost_ready.resize(n, false);
        self.u.clear();
        self.u.resize(n, 0.0);
        self.v.clear();
        self.v.resize(n, 0.0);
        self.row_match.clear();
        self.row_match.resize(n, UNMATCHED);
        self.col_match.clear();
        self.col_match.resize(n, UNMATCHED);
        self.col_order.clear();
    }

    fn prepare_hk(&mut self, n: usize) {
        self.t_ptr.clear();
        self.t_ptr.resize(n + 1, 0);
        self.t_row.clear();
        self.hk_dist.clear();
        self.hk_dist.resize(n, UNMATCHED);
        self.hk_cur.clear();
        self.hk_cur.resize(n, 0);
        self.hk_q.clear();
        self.path_col.clear();
        self.path_row.clear();
    }

    fn prepare_dijkstra(&mut self, n: usize) {
        self.dist.clear();
        self.dist.resize(n, f64::INFINITY);
        self.pred_col.clear();
        self.pred_col.resize(n, UNMATCHED);
        self.visited.clear();
        self.visited.resize(n, false);
        self.dead_row.clear();
        self.dead_row.resize(n, false);
        self.touched.clear();
        self.settled.clear();
        self.q0.clear();
        self.heap.resize_for(n);
    }
}

/// Round a strictly positive finite float to its nearest power of two (`2^k`).
#[inline]
pub(crate) fn round_to_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let bits = x.to_bits();
    let rounded = (bits.saturating_add(1u64 << 51)) & 0xFFF0_0000_0000_0000;
    let res = f64::from_bits(rounded);
    if res.is_finite() && res > 0.0 { res } else { x }
}

/// Run Duff-Koster MC64 Job 5 matching and dual scaling with default options.
pub fn mc64_match_and_scale(csc: &CscMatrix) -> Result<MatchingResult, LuError> {
    let mut ws = Mc64Workspace::new();
    mc64_match_and_scale_with_workspace(csc, Mc64Options::default(), &mut ws)
}

/// Run Duff-Koster MC64 Job 5 matching and dual scaling with explicit options.
pub fn mc64_match_and_scale_with_options(
    csc: &CscMatrix,
    options: Mc64Options,
) -> Result<MatchingResult, LuError> {
    let mut ws = Mc64Workspace::new();
    mc64_match_and_scale_with_workspace(csc, options, &mut ws)
}

/// Run Duff-Koster MC64 Job 5 matching and dual scaling reusing `ws`.
pub fn mc64_match_and_scale_with_workspace(
    csc: &CscMatrix,
    options: Mc64Options,
    ws: &mut Mc64Workspace,
) -> Result<MatchingResult, LuError> {
    mc64_match_and_scale_with_workspace_and_pool(csc, options, ws, None)
}

/// Internal pool-aware MC64 entry point enabling deterministic parallel O(nnz) preprocessing
/// passes when `nnz >= 500_000` and `pool` has `>= 2` threads.
pub(crate) fn mc64_match_and_scale_with_workspace_and_pool(
    csc: &CscMatrix,
    options: Mc64Options,
    ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
) -> Result<MatchingResult, LuError> {
    match_direction(csc, options, ws, false, None, pool)
}

/// Reuse Auto's completed Ruiz sweeps when the scaled diagonal was still
/// weak. A positive row/column scaling changes the log cost of every full
/// assignment by the same constant. MC64 still solves for the assignment
/// and computes the dual scales of the original unsymmetric matrix.
pub(super) fn match_after_ruiz(
    csc: &CscMatrix,
    ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
    row: &[f64],
    col: &[f64],
) -> Result<MatchingResult, LuError> {
    match_direction(
        csc,
        Mc64Options::default(),
        ws,
        false,
        Some(RuizSeed { row, col }),
        pool,
    )
}

// The fast certificates use positive scales in [1e-100,1e100].
// Balance the centers of the two log intervals like the full matching
// path. Opposite binary shifts preserve every normal scaled product.
pub(super) fn center_scales(row: &mut [f64], col: &mut [f64]) {
    if row.is_empty() || col.is_empty() {
        return;
    }
    let extent = |x: &[f64]| {
        let mut lo = u64::MAX;
        let mut hi = 0;
        for &v in x {
            lo = lo.min(v.to_bits());
            hi = hi.max(v.to_bits());
        }
        f64::from_bits(lo).log2() + f64::from_bits(hi).log2()
    };
    let shift = ((extent(col) - extent(row)) * 0.25).round() as i32;
    if shift != 0 {
        let f = 2f64.powi(shift);
        let inv = f.recip();
        for r in row {
            *r *= f;
        }
        for c in col {
            *c *= inv;
        }
    }
}

// Column maxima followed by row maxima give a feasible scaled system.
// On circuits the matching of tight entries is often almost complete.
// Repair the remainder with MC64's shortest-path kernel, computing log
// costs only for visited columns. Check both primal and dual feasibility.
pub(super) fn match_near_diagonal(
    a: &CscMatrix,
    col_max: &[f64],
    ws: &mut Mc64Workspace,
) -> Option<MatchingResult> {
    let n = a.n_cols;
    if n >= UNMATCHED as usize {
        return None;
    }
    let mut col = Vec::with_capacity(n);
    let mut row = vec![0f64; n];
    for (j, &peak) in col_max.iter().enumerate() {
        if !(1e-100..=1e100).contains(&peak) {
            return None;
        }
        let cj = peak.recip();
        col.push(cj);
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[k];
            let av = a.values[k].abs() * cj;
            if av > row[i] {
                row[i] = av;
            }
        }
    }
    for m in &mut row {
        if !(1e-100..=1e100).contains(&*m) {
            return None;
        }
        *m = m.recip();
    }
    ws.row_match.clear();
    ws.row_match.resize(n, UNMATCHED);
    ws.col_match.clear();
    ws.col_match.resize(n, UNMATCHED);
    let mut unmatched = Vec::new();
    for j in 0..n {
        let mut target = UNMATCHED;
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[k];
            let av = a.values[k].abs();
            if ws.row_match[i] == UNMATCHED
                && av >= f64::MIN_POSITIVE
                && av * col[j] * row[i] >= 1. - TIGHT_EPS
            {
                if i == j {
                    target = i as u32;
                    break;
                }
                if target == UNMATCHED {
                    target = i as u32;
                }
            }
        }
        if target != UNMATCHED {
            ws.col_match[j] = target;
            ws.row_match[target as usize] = j as u32;
        } else {
            unmatched.push(j as u32);
            if unmatched.len() > (n / 8).max(16) {
                return None;
            }
        }
    }

    if !unmatched.is_empty() {
        ws.edge_cost.clear();
        ws.edge_cost.resize(a.nnz(), 0.);
        ws.col_cost_ready.clear();
        ws.col_cost_ready.resize(n, false);
        ws.u.clear();
        ws.v.clear();
        ws.u.resize(n, 0.);
        ws.v.resize(n, 0.);
        ws.prepare_dijkstra(n);
        let mut dead = Vec::new();
        let mut scans = 0u64;
        let ensure = |ws: &mut Mc64Workspace, j: usize| {
            fill_col_costs(
                j,
                &a.col_ptr,
                &a.row_idx,
                &a.values,
                &mut ws.edge_cost,
                &mut ws.col_cost_ready,
                0.,
                1.,
                &row,
                col[j],
                true,
                f64::MIN_POSITIVE,
                0.,
            )
        };
        for j in unmatched {
            let (found, count) = augment(a, ws, j, &mut dead, &ensure);
            scans += count;
            if !found || scans > (a.nnz() as u64).max(1024) {
                return None;
            }
        }
        for i in 0..n {
            if ws.u[i] != 0. {
                row[i] *= ws.u[i].exp();
            }
            if ws.v[i] != 0. {
                col[i] *= ws.v[i].exp();
            }
            if !(1e-100..=1e100).contains(&row[i]) || !(1e-100..=1e100).contains(&col[i]) {
                return None;
            }
        }
    }
    center_scales(&mut row, &mut col);
    for j in 0..n {
        let matched = ws.col_match[j] as usize;
        if matched >= n || ws.row_match[matched] as usize != j {
            return None;
        }
        let mut chosen = 0.;
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[k];
            let scaled = (a.values[k].abs() * row[i]) * col[j];
            if !(scaled <= 1. + 1e-9) {
                return None;
            }
            if matched == i {
                chosen = scaled;
            }
        }
        if chosen < 1. - 1e-9 {
            return None;
        }
    }
    Some(MatchingResult {
        col_to_row: ws.col_match.iter().map(|&i| i as usize).collect(),
        row_to_col: ws.row_match.iter().map(|&i| i as usize).collect(),
        structural_rank: n,
        row_scale: row,
        col_scale: col,
    })
}

// One shortest alternating path updates the matching and its log duals.
// Callers choose how to materialize the reduced costs of a visited column.
fn augment(
    csc: &CscMatrix,
    ws: &mut Mc64Workspace,
    j0_u32: u32,
    dead_components: &mut Vec<Vec<u32>>,
    ensure: &impl Fn(&mut Mc64Workspace, usize),
) -> (bool, u64) {
    let j0 = j0_u32 as usize;
    let col_ptr = &csc.col_ptr;
    let row_idx = &csc.row_idx;
    let mut edge_scans = 0;
    let mut lsp = f64::INFINITY;
    let mut best_row = UNMATCHED;
    let mut q0_head = 0usize;

    ensure(ws, j0);
    let vj0 = ws.v[j0];
    let s0 = col_ptr[j0];
    let e0 = col_ptr[j0 + 1];
    edge_scans += (e0 - s0) as u64;
    for k in s0..e0 {
        let cost = ws.edge_cost[k];
        if !cost.is_finite() {
            continue;
        }
        let i = row_idx[k];
        if ws.dead_row[i] {
            continue;
        }
        let rc = (cost - ws.u[i] - vj0).max(0.0);
        if rc >= lsp {
            continue;
        }
        let i_u32 = i as u32;
        if ws.row_match[i] == UNMATCHED {
            lsp = rc;
            best_row = i_u32;
            ws.pred_col[i] = j0_u32;
            if lsp <= TIGHT_EPS {
                break;
            }
        } else if rc < ws.dist[i] {
            if ws.dist[i].is_infinite() {
                ws.touched.push(i_u32);
            }
            ws.dist[i] = rc;
            ws.pred_col[i] = j0_u32;
            if rc <= TIGHT_EPS && ws.heap.pos[i] == UNMATCHED {
                ws.q0.push(i_u32);
            } else {
                ws.heap.push_or_decrease(i_u32, &ws.dist);
            }
        }
    }

    if lsp > TIGHT_EPS {
        'dijk: loop {
            let next_i = loop {
                if q0_head < ws.q0.len() {
                    let i_u32 = ws.q0[q0_head];
                    q0_head += 1;
                    if !ws.visited[i_u32 as usize] {
                        break Some(i_u32);
                    }
                } else if let Some(i_u32) = ws.heap.pop(&ws.dist) {
                    if !ws.visited[i_u32 as usize] {
                        break Some(i_u32);
                    }
                } else {
                    break None;
                }
            };
            let Some(i_u32) = next_i else { break };
            let i = i_u32 as usize;
            let di = ws.dist[i];
            if di >= lsp {
                break;
            }
            ws.visited[i] = true;
            ws.settled.push(i_u32);

            let j_u32 = ws.row_match[i];
            let j = j_u32 as usize;
            ensure(ws, j);
            let vj = ws.v[j];
            let di_minus_vj = di - vj;
            let sp = col_ptr[j];
            let ep = col_ptr[j + 1];
            edge_scans += (ep - sp) as u64;
            for k in sp..ep {
                let cost = ws.edge_cost[k];
                let i2 = row_idx[k];
                let nd = (cost - ws.u[i2] + di_minus_vj).max(di);
                if !(nd < lsp) {
                    continue;
                }
                if ws.visited[i2] || ws.dead_row[i2] {
                    continue;
                }
                let i2_u32 = i2 as u32;
                let rc = nd - di;
                if ws.row_match[i2] == UNMATCHED {
                    lsp = nd;
                    best_row = i2_u32;
                    ws.pred_col[i2] = j_u32;
                    if rc <= TIGHT_EPS {
                        break 'dijk;
                    }
                } else if nd < ws.dist[i2] {
                    if ws.dist[i2].is_infinite() {
                        ws.touched.push(i2_u32);
                    }
                    ws.dist[i2] = nd;
                    ws.pred_col[i2] = j_u32;
                    if rc <= TIGHT_EPS && ws.heap.pos[i2] == UNMATCHED {
                        ws.q0.push(i2_u32);
                    } else {
                        ws.heap.push_or_decrease(i2_u32, &ws.dist);
                    }
                }
            }
        }
    }

    if best_row != UNMATCHED {
        // Dual update preserving `u[i] + v[j] <= c_ij` everywhere and equality on matched edges.
        for &i_u32 in &ws.settled {
            let i = i_u32 as usize;
            let delta = lsp - ws.dist[i];
            if delta > 0.0 {
                ws.u[i] -= delta;
                let jc = ws.row_match[i] as usize;
                ws.v[jc] += delta;
            }
        }
        ws.v[j0] += lsp;

        // Augment matching along shortest path from `best_row` back to `j0`.
        let mut cur_row = best_row;
        loop {
            let jc = ws.pred_col[cur_row as usize];
            let prev_row = ws.col_match[jc as usize];
            ws.row_match[cur_row as usize] = jc;
            ws.col_match[jc as usize] = cur_row;
            if jc == j0_u32 {
                break;
            }
            cur_row = prev_row;
        }
    } else if !ws.settled.is_empty() {
        // Exact Hall-set pruning: no future unmatched column can reach an unmatched row
        // through `settled`. Save the component for O(nnz) dual repair after Phase 2.
        for &i_u32 in &ws.settled {
            ws.dead_row[i_u32 as usize] = true;
        }
        dead_components.push(ws.settled.clone());
    }

    // O(|touched|) buffer reset: zero O(n) clearing inside the loop.
    ws.q0.clear();
    ws.heap.clear_reset();
    for &i_u32 in &ws.touched {
        let i = i_u32 as usize;
        ws.dist[i] = f64::INFINITY;
        ws.visited[i] = false;
    }
    ws.touched.clear();
    ws.settled.clear();
    (best_row != UNMATCHED, edge_scans)
}

// A and A^T have the same maximum-product assignment objective. Their
// shortest augmenting paths can have very different search costs.
fn match_direction(
    csc: &CscMatrix,
    options: Mc64Options,
    ws: &mut Mc64Workspace,
    reverse_probe: bool,
    ruiz_seed: Option<RuizSeed<'_>>,
    pool: Option<&DagPool>,
) -> Result<MatchingResult, LuError> {
    if !csc.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "mc64 requires a square matrix, got {}x{}",
            csc.n_rows, csc.n_cols
        )));
    }
    let n = csc.n_cols;
    if n == 0 {
        return Ok(MatchingResult::identity(0));
    }
    if n >= UNMATCHED as usize {
        return Err(LuError::AllocationFailed(format!(
            "matrix dimension {n} exceeds u32::MAX - 1"
        )));
    }
    if !options.zero_tol.is_finite() || options.zero_tol < 0.0 {
        return Err(LuError::InvalidOption(format!(
            "zero_tol must be finite and >= 0.0, got {}",
            options.zero_tol
        )));
    }
    if !options.max_log_scale.is_finite() || options.max_log_scale <= 0.0 {
        return Err(LuError::InvalidOption(format!(
            "max_log_scale must be finite and > 0.0, got {}",
            options.max_log_scale
        )));
    }

    let valid_seed = ruiz_seed.filter(|s| {
        s.row.len() == n
            && s.col.len() == n
            && s.row.iter().all(|&x| x.is_finite() && x > 0.0)
            && s.col.iter().all(|&x| x.is_finite() && x > 0.0)
    });

    let eff_zero_tol = options.zero_tol.max(f64::MIN_POSITIVE);
    let col_ptr = &csc.col_ptr;
    let row_idx = &csc.row_idx;
    let values = &csc.values;
    let nnz = values.len();

    let has_parallel_pool = pool.is_some_and(|p| p.num_threads() >= 2);
    let par_ctx: Option<(&DagPool, Vec<(usize, usize)>)> = if nnz >= MC64_PAR_NNZ_THRESHOLD {
        pool.and_then(|p| {
            let nt = p.num_threads();
            if nt < 2 {
                return None;
            }
            let bytes_per_chunk = n.saturating_mul(std::mem::size_of::<f64>() + 1).max(1);
            let max_by_mem = (MC64_PAR_ROW_SCRATCH_MAX_BYTES / bytes_per_chunk).max(1);
            let eff = nt.min(max_by_mem);
            if eff < 2 {
                return None;
            }
            let ranges = partition_cols_by_nnz(col_ptr, n, eff);
            (ranges.len() >= 2).then_some((p, ranges))
        })
    } else {
        None
    };

    let mut lap = Lap::new();
    ws.prepare_basic(n);

    // Pass 1: column maxima, active degrees, and O(nnz) optimal-diagonal short-circuit check.
    let mut all_diag_optimal = options.fast_diagonal_check;
    let mut n_active_cols = 0usize;
    let mut total_active_nnz = 0usize;
    let mut max_col_deg = 0usize;

    if let Some((p, ref ranges)) = par_ctx {
        let n_chunks = ranges.len();
        let mut chunk_stats: Vec<(bool, usize, usize, usize, Option<LuError>)> =
            (0..n_chunks).map(|_| (true, 0, 0, 0, None)).collect();
        let cm_ptr = SyncMutPtr(ws.col_max.as_mut_ptr());
        let deg_ptr = SyncMutPtr(ws.col_active_deg.as_mut_ptr());
        let st_ptr = SyncMutPtr(chunk_stats.as_mut_ptr());
        let check_diag = options.fast_diagonal_check;

        p.parallel_for(n_chunks, |tid| {
            let (c_start, c_end) = ranges[tid];
            let mut local_diag_opt = check_diag;
            let mut local_active = 0usize;
            let mut local_nnz = 0usize;
            let mut local_max_deg = 0usize;
            let mut local_err: Option<LuError> = None;

            // SAFETY: `[c_start..c_end)` is strictly disjoint per chunk `tid`.
            let cm_slice =
                unsafe { std::slice::from_raw_parts_mut(cm_ptr.as_ptr().add(c_start), c_end - c_start) };
            let deg_slice =
                unsafe { std::slice::from_raw_parts_mut(deg_ptr.as_ptr().add(c_start), c_end - c_start) };

            for (off, j) in (c_start..c_end).enumerate() {
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                let mut cmax = 0.0_f64;
                let mut diag_abs = 0.0_f64;
                let mut deg = 0u32;

                for k in start..end {
                    let v = values[k];
                    if !v.is_finite() {
                        local_err = Some(LuError::InvalidMatrix(format!(
                            "non-finite value {v} at ({}, {j})",
                            row_idx[k]
                        )));
                        break;
                    }
                    let a = v.abs();
                    if a >= eff_zero_tol && a > options.zero_tol {
                        deg += 1;
                        if a > cmax {
                            cmax = a;
                        }
                        if row_idx[k] == j {
                            diag_abs = a;
                        }
                    }
                }
                if local_err.is_some() {
                    break;
                }

                cm_slice[off] = cmax;
                deg_slice[off] = deg;
                if deg > 0 {
                    local_active += 1;
                    local_nnz += deg as usize;
                    if deg as usize > local_max_deg {
                        local_max_deg = deg as usize;
                    }
                    if local_diag_opt && diag_abs < cmax {
                        local_diag_opt = false;
                    }
                } else {
                    local_diag_opt = false;
                }
            }
            // SAFETY: `tid` is unique per task in `0..n_chunks`.
            unsafe {
                *st_ptr.as_ptr().add(tid) = (
                    local_diag_opt,
                    local_active,
                    local_nnz,
                    local_max_deg,
                    local_err,
                );
            }
        });

        for (d_opt, act, act_nnz, mdeg, err) in chunk_stats {
            if let Some(e) = err {
                return Err(e);
            }
            all_diag_optimal &= d_opt;
            n_active_cols += act;
            total_active_nnz += act_nnz;
            if mdeg > max_col_deg {
                max_col_deg = mdeg;
            }
        }
    } else {
        for j in 0..n {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut cmax = 0.0_f64;
            let mut diag_abs = 0.0_f64;
            let mut deg = 0u32;

            for k in start..end {
                let v = values[k];
                if !v.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite value {v} at ({}, {j})",
                        row_idx[k]
                    )));
                }
                let a = v.abs();
                if a >= eff_zero_tol && a > options.zero_tol {
                    deg += 1;
                    if a > cmax {
                        cmax = a;
                    }
                    if row_idx[k] == j {
                        diag_abs = a;
                    }
                }
            }

            ws.col_max[j] = cmax;
            ws.col_active_deg[j] = deg;
            if deg > 0 {
                n_active_cols += 1;
                total_active_nnz += deg as usize;
                if deg as usize > max_col_deg {
                    max_col_deg = deg as usize;
                }
                if all_diag_optimal && diag_abs < cmax {
                    all_diag_optimal = false;
                }
            } else {
                all_diag_optimal = false;
            }
        }
    }

    // Fast path: empty matrix.
    if total_active_nnz == 0 {
        let id: Vec<usize> = (0..n).collect();
        return Ok(MatchingResult {
            col_to_row: id.clone(),
            row_to_col: id,
            structural_rank: 0,
            row_scale: vec![1.0; n],
            col_scale: vec![1.0; n],
        });
    }

    // Fast path: identity matching is already a provably exact MC64 global optimum
    // (every column achieves its maximum magnitude on the diagonal, so c_{j,j} == 0).
    if all_diag_optimal {
        let id: Vec<usize> = (0..n).collect();
        let max_scale = options.max_log_scale.min(DEFAULT_MAX_LOG_SCALE).exp();
        let min_scale = (-options.max_log_scale.min(DEFAULT_MAX_LOG_SCALE)).exp();
        let mut col_scale = Vec::with_capacity(n);
        for j in 0..n {
            let mut s = (1.0 / ws.col_max[j]).clamp(min_scale, max_scale);
            if options.power_of_two_scaling {
                s = round_to_pow2(s);
            }
            col_scale.push(s);
        }
        return Ok(MatchingResult {
            col_to_row: id.clone(),
            row_to_col: id,
            structural_rank: n,
            row_scale: vec![1.0; n],
            col_scale,
        });
    }

    lap.mark("pass1");

    // Reusable per-chunk private row scratch (allocated once if parallel passes are active).
    let mut par_row_buf: Vec<f64> = if let Some((_, ref ranges)) = par_ctx {
        vec![0.0_f64; ranges.len() * n]
    } else {
        Vec::new()
    };

    // Compute row maxima (deferred past the fast-diagonal path to keep Pass 1 purely sequential
    // when small) and check row/column norm spread. Skipped when seeded from a warm forward run.
    let (spread_big, spread_extreme) = if valid_seed.is_some() {
        (true, true)
    } else {
        ws.row_max.clear();
        ws.row_max.resize(n, 0.0);
        if let Some((p, ref ranges)) = par_ctx {
            let n_chunks = ranges.len();
            let par_rm_ptr = SyncMutPtr(par_row_buf.as_mut_ptr());
            let deg_ref: &[u32] = &ws.col_active_deg;
            p.parallel_for(n_chunks, |tid| {
                let (c_start, c_end) = ranges[tid];
                // SAFETY: chunk `tid` owns `[tid * n..(tid + 1) * n)`.
                let rm_local =
                    unsafe { std::slice::from_raw_parts_mut(par_rm_ptr.as_ptr().add(tid * n), n) };
                rm_local.fill(0.0);
                for j in c_start..c_end {
                    if deg_ref[j] == 0 {
                        continue;
                    }
                    for k in col_ptr[j]..col_ptr[j + 1] {
                        let a = values[k].abs();
                        if a >= eff_zero_tol && a > options.zero_tol {
                            let i = row_idx[k];
                            if a > rm_local[i] {
                                rm_local[i] = a;
                            }
                        }
                    }
                }
            });
            let rm_out_ptr = SyncMutPtr(ws.row_max.as_mut_ptr());
            let par_rm_ro: &[f64] = &par_row_buf;
            p.parallel_for(n_chunks, |tid| {
                let r_start = (n * tid) / n_chunks;
                let r_end = (n * (tid + 1)) / n_chunks;
                // SAFETY: `[r_start..r_end)` is strictly disjoint per chunk `tid`.
                let rm_out = unsafe {
                    std::slice::from_raw_parts_mut(rm_out_ptr.as_ptr().add(r_start), r_end - r_start)
                };
                for (off, i) in (r_start..r_end).enumerate() {
                    let mut mx = par_rm_ro[i];
                    for c in 1..n_chunks {
                        let v = par_rm_ro[c * n + i];
                        if v > mx {
                            mx = v;
                        }
                    }
                    rm_out[off] = mx;
                }
            });
        } else {
            for j in 0..n {
                if ws.col_active_deg[j] == 0 {
                    continue;
                }
                for k in col_ptr[j]..col_ptr[j + 1] {
                    let a = values[k].abs();
                    if a >= eff_zero_tol && a > options.zero_tol {
                        let i = row_idx[k];
                        if a > ws.row_max[i] {
                            ws.row_max[i] = a;
                        }
                    }
                }
            }
        }
        let mut min_norm = f64::INFINITY;
        let mut max_norm = 0.0_f64;
        for i in 0..n {
            let rm = ws.row_max[i];
            if rm > 0.0 {
                min_norm = min_norm.min(rm);
                max_norm = max_norm.max(rm);
            }
            let cm = ws.col_max[i];
            if cm > 0.0 {
                min_norm = min_norm.min(cm);
                max_norm = max_norm.max(cm);
            }
        }
        let spread = if min_norm.is_finite() && min_norm > 0.0 {
            max_norm / min_norm
        } else {
            1.0
        };
        if lap.on {
            lap.parts.push(("log10_spread", spread.log10()));
        }
        let immediate_warm_thresh = if has_parallel_pool { 1e18 } else { 1e12 };
        (spread > 1e4, spread > immediate_warm_thresh)
    };
    let scan_budget_unwarmed = (SCAN_BUDGET_FACTOR * nnz as u64).saturating_add(SCAN_BUDGET_FLOOR);

    let mut tried_reverse = false;
    let mut force_warm_retry = false;
    let mut attempt = if valid_seed.is_some() || spread_extreme {
        1u32
    } else {
        0u32
    };
    let (matched, dead_components, use_ruiz_warm) = loop {
        let use_ruiz_warm =
            valid_seed.is_some() || ((spread_big || force_warm_retry) && attempt == 1);
        let scan_budget = if valid_seed.is_none() && spread_big && attempt == 0 {
            scan_budget_unwarmed
        } else {
            u64::MAX
        };
        ws.prepare_full(n, nnz);
        // Lazily convert one column from ratio weights to `ln` reduced costs (only the columns
        // the Dijkstra phase actually touches pay for `ln`).
        let ensure = |ws: &mut Mc64Workspace, j: usize| {
            fill_col_costs(
                j,
                col_ptr,
                row_idx,
                values,
                &mut ws.edge_cost,
                &mut ws.col_cost_ready,
                ws.col_max_log[j],
                ws.col_max[j],
                &ws.pre_row_scale,
                ws.pre_col_scale[j],
                use_ruiz_warm,
                eff_zero_tol,
                options.zero_tol,
            )
        };
        if use_ruiz_warm {
            if let Some(seed) = valid_seed {
                // Copy validated Ruiz scales from the forward run AFTER `prepare_full()`,
                // skipping initial Ruiz + 4 sweeps on the transpose.
                ws.pre_row_scale.copy_from_slice(seed.row);
                ws.pre_col_scale.copy_from_slice(seed.col);
            } else {
                // Sweep 0 reuses Pass 1 row_max/col_max directly (zero extra scan).
                for i in 0..n {
                    let rm = ws.row_max[i];
                    if rm >= eff_zero_tol && rm.is_finite() {
                        ws.pre_row_scale[i] = (1.0 / rm.sqrt()).clamp(1e-250, 1e250);
                    }
                    let cm = ws.col_max[i];
                    if cm >= eff_zero_tol && cm.is_finite() {
                        ws.pre_col_scale[i] = (1.0 / cm.sqrt()).clamp(1e-250, 1e250);
                    }
                }
                for _sweep in 0..4 {
                    let max_dev = if let Some((p, ref ranges)) = par_ctx {
                        let n_chunks = ranges.len();
                        let mut chunk_cdev = vec![0.0_f64; n_chunks];
                        let mut chunk_rdev = vec![0.0_f64; n_chunks];
                        let par_rm_ptr = SyncMutPtr(par_row_buf.as_mut_ptr());
                        let cm_ptr = SyncMutPtr(ws.col_max.as_mut_ptr());
                        let cdev_ptr = SyncMutPtr(chunk_cdev.as_mut_ptr());
                        let prs_ro: &[f64] = &ws.pre_row_scale;
                        let pcs_ro: &[f64] = &ws.pre_col_scale;

                        p.parallel_for(n_chunks, |tid| {
                            let (c_start, c_end) = ranges[tid];
                            let rm_local = unsafe {
                                std::slice::from_raw_parts_mut(par_rm_ptr.as_ptr().add(tid * n), n)
                            };
                            let cm_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    cm_ptr.as_ptr().add(c_start),
                                    c_end - c_start,
                                )
                            };
                            rm_local.fill(0.0);
                            let mut local_dev = 0.0_f64;
                            for (off, j) in (c_start..c_end).enumerate() {
                                let cj = pcs_ro[j];
                                let mut cmax = 0.0_f64;
                                for k in col_ptr[j]..col_ptr[j + 1] {
                                    let a0 = values[k].abs();
                                    if a0 >= eff_zero_tol && a0 > options.zero_tol {
                                        let i = row_idx[k];
                                        let a = (prs_ro[i] * a0) * cj;
                                        if a.is_finite() {
                                            if a > cmax {
                                                cmax = a;
                                            }
                                            if a > rm_local[i] {
                                                rm_local[i] = a;
                                            }
                                        }
                                    }
                                }
                                cm_slice[off] = cmax;
                                if cmax >= eff_zero_tol {
                                    let dev = (1.0 - cmax).abs();
                                    if dev > local_dev {
                                        local_dev = dev;
                                    }
                                }
                            }
                            unsafe {
                                *cdev_ptr.as_ptr().add(tid) = local_dev;
                            }
                        });

                        let rm_out_ptr = SyncMutPtr(ws.row_max.as_mut_ptr());
                        let rdev_ptr = SyncMutPtr(chunk_rdev.as_mut_ptr());
                        let par_rm_ro: &[f64] = &par_row_buf;
                        p.parallel_for(n_chunks, |tid| {
                            let r_start = (n * tid) / n_chunks;
                            let r_end = (n * (tid + 1)) / n_chunks;
                            let rm_out = unsafe {
                                std::slice::from_raw_parts_mut(
                                    rm_out_ptr.as_ptr().add(r_start),
                                    r_end - r_start,
                                )
                            };
                            let mut local_dev = 0.0_f64;
                            for (off, i) in (r_start..r_end).enumerate() {
                                let mut mx = par_rm_ro[i];
                                for c in 1..n_chunks {
                                    let v = par_rm_ro[c * n + i];
                                    if v > mx {
                                        mx = v;
                                    }
                                }
                                rm_out[off] = mx;
                                if mx >= eff_zero_tol {
                                    let dev = (1.0 - mx).abs();
                                    if dev > local_dev {
                                        local_dev = dev;
                                    }
                                }
                            }
                            unsafe {
                                *rdev_ptr.as_ptr().add(tid) = local_dev;
                            }
                        });

                        let mut md = 0.0_f64;
                        for &d in chunk_cdev.iter().chain(chunk_rdev.iter()) {
                            if d > md {
                                md = d;
                            }
                        }
                        md
                    } else {
                        ws.row_max.fill(0.0);
                        let mut md = 0.0_f64;
                        for j in 0..n {
                            let cj = ws.pre_col_scale[j];
                            let mut cmax = 0.0_f64;
                            for k in col_ptr[j]..col_ptr[j + 1] {
                                let a0 = values[k].abs();
                                if a0 >= eff_zero_tol && a0 > options.zero_tol {
                                    let i = row_idx[k];
                                    let a = (ws.pre_row_scale[i] * a0) * cj;
                                    if a.is_finite() {
                                        if a > cmax {
                                            cmax = a;
                                        }
                                        if a > ws.row_max[i] {
                                            ws.row_max[i] = a;
                                        }
                                    }
                                }
                            }
                            ws.col_max[j] = cmax;
                            if cmax >= eff_zero_tol {
                                let dev = (1.0 - cmax).abs();
                                if dev > md {
                                    md = dev;
                                }
                            }
                        }
                        for &rm in &ws.row_max {
                            if rm >= eff_zero_tol {
                                let dev = (1.0 - rm).abs();
                                if dev > md {
                                    md = dev;
                                }
                            }
                        }
                        md
                    };
                    if max_dev <= 1e-2 {
                        break;
                    }
                    for i in 0..n {
                        let rm = ws.row_max[i];
                        if rm >= eff_zero_tol && rm.is_finite() {
                            ws.pre_row_scale[i] =
                                (ws.pre_row_scale[i] / rm.sqrt()).clamp(1e-250, 1e250);
                        }
                        let cm = ws.col_max[i];
                        if cm >= eff_zero_tol && cm.is_finite() {
                            ws.pre_col_scale[i] =
                                (ws.pre_col_scale[i] / cm.sqrt()).clamp(1e-250, 1e250);
                        }
                    }
                }
            }
            // Recompute exact scaled column maxima for `B = D_r0 * A * D_c0`.
            if let Some((p, ref ranges)) = par_ctx {
                let n_chunks = ranges.len();
                let cm_ptr = SyncMutPtr(ws.col_max.as_mut_ptr());
                let deg_ro: &[u32] = &ws.col_active_deg;
                let prs_ro: &[f64] = &ws.pre_row_scale;
                let pcs_ro: &[f64] = &ws.pre_col_scale;
                p.parallel_for(n_chunks, |tid| {
                    let (c_start, c_end) = ranges[tid];
                    let cm_slice = unsafe {
                        std::slice::from_raw_parts_mut(cm_ptr.as_ptr().add(c_start), c_end - c_start)
                    };
                    for (off, j) in (c_start..c_end).enumerate() {
                        if deg_ro[j] == 0 {
                            continue;
                        }
                        let cj = pcs_ro[j];
                        let mut cmax = 0.0_f64;
                        for k in col_ptr[j]..col_ptr[j + 1] {
                            let a0 = values[k].abs();
                            if a0 >= eff_zero_tol && a0 > options.zero_tol {
                                let mag = scaled_mag(prs_ro[row_idx[k]], a0, cj);
                                if mag > cmax {
                                    cmax = mag;
                                }
                            }
                        }
                        cm_slice[off] = cmax;
                    }
                });
            } else {
                for j in 0..n {
                    if ws.col_active_deg[j] == 0 {
                        continue;
                    }
                    let cj = ws.pre_col_scale[j];
                    let mut cmax = 0.0_f64;
                    for k in col_ptr[j]..col_ptr[j + 1] {
                        let a0 = values[k].abs();
                        if a0 >= eff_zero_tol && a0 > options.zero_tol {
                            let mag = scaled_mag(ws.pre_row_scale[row_idx[k]], a0, cj);
                            if mag > cmax {
                                cmax = mag;
                            }
                        }
                    }
                    ws.col_max[j] = cmax;
                }
            }
        }

        lap.mark("warm");
        // Pass A (ratio domain, no `ln` per entry): row maxima of the column-normalized magnitudes
        // `r_i = max_j |b_ij| / cmax_j` give the initial row duals `u_i = -ln r_i` (the minimum of
        // `c_ij = ln(cmax_j / |b_ij|)` over the row), with one `ln` per row instead of per entry.
        if let Some((p, ref ranges)) = par_ctx {
            let n_chunks = ranges.len();
            let mut par_row_active = vec![0u8; n_chunks * n];
            let par_rr_ptr = SyncMutPtr(par_row_buf.as_mut_ptr());
            let par_ra_ptr = SyncMutPtr(par_row_active.as_mut_ptr());
            let cml_ptr = SyncMutPtr(ws.col_max_log.as_mut_ptr());
            let deg_ro: &[u32] = &ws.col_active_deg;
            let cm_ro: &[f64] = &ws.col_max;
            let prs_ro: &[f64] = &ws.pre_row_scale;
            let pcs_ro: &[f64] = &ws.pre_col_scale;

            p.parallel_for(n_chunks, |tid| {
                let (c_start, c_end) = ranges[tid];
                let rr_local = unsafe {
                    std::slice::from_raw_parts_mut(par_rr_ptr.as_ptr().add(tid * n), n)
                };
                let ra_local = unsafe {
                    std::slice::from_raw_parts_mut(par_ra_ptr.as_ptr().add(tid * n), n)
                };
                let cml_slice = unsafe {
                    std::slice::from_raw_parts_mut(cml_ptr.as_ptr().add(c_start), c_end - c_start)
                };
                rr_local.fill(0.0);
                for (off, j) in (c_start..c_end).enumerate() {
                    if deg_ro[j] == 0 {
                        continue;
                    }
                    let cmax = cm_ro[j];
                    cml_slice[off] = cmax.ln();
                    let inv_c = 1.0 / cmax;
                    let cj = pcs_ro[j];
                    for k in col_ptr[j]..col_ptr[j + 1] {
                        let a0 = values[k].abs();
                        if a0 >= eff_zero_tol && a0 > options.zero_tol {
                            let i = row_idx[k];
                            ra_local[i] = 1;
                            let b = if use_ruiz_warm {
                                scaled_mag(prs_ro[i], a0, cj)
                            } else {
                                a0
                            };
                            let t = b * inv_c;
                            if t > rr_local[i] {
                                rr_local[i] = t;
                            }
                        }
                    }
                }
            });

            let rr_out_ptr = SyncMutPtr(ws.row_ratio.as_mut_ptr());
            let ra_out_ptr = SyncMutPtr(ws.row_active.as_mut_ptr());
            let par_rr_ro: &[f64] = &par_row_buf;
            let par_ra_ro: &[u8] = &par_row_active;
            p.parallel_for(n_chunks, |tid| {
                let r_start = (n * tid) / n_chunks;
                let r_end = (n * (tid + 1)) / n_chunks;
                let rr_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        rr_out_ptr.as_ptr().add(r_start),
                        r_end - r_start,
                    )
                };
                let ra_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        ra_out_ptr.as_ptr().add(r_start),
                        r_end - r_start,
                    )
                };
                for (off, i) in (r_start..r_end).enumerate() {
                    let mut mx = par_rr_ro[i];
                    let mut act = par_ra_ro[i];
                    for c in 1..n_chunks {
                        let v = par_rr_ro[c * n + i];
                        if v > mx {
                            mx = v;
                        }
                        act |= par_ra_ro[c * n + i];
                    }
                    rr_out[off] = mx;
                    ra_out[off] = act != 0;
                }
            });
        } else {
            for j in 0..n {
                if ws.col_active_deg[j] == 0 {
                    continue;
                }
                let cmax = ws.col_max[j];
                ws.col_max_log[j] = cmax.ln();
                let inv_c = 1.0 / cmax;
                let cj = ws.pre_col_scale[j];
                for k in col_ptr[j]..col_ptr[j + 1] {
                    let a0 = values[k].abs();
                    if a0 >= eff_zero_tol && a0 > options.zero_tol {
                        let i = row_idx[k];
                        ws.row_active[i] = true;
                        let b = if use_ruiz_warm {
                            scaled_mag(ws.pre_row_scale[i], a0, cj)
                        } else {
                            a0
                        };
                        let t = b * inv_c;
                        if t > ws.row_ratio[i] {
                            ws.row_ratio[i] = t;
                        }
                    }
                }
            }
        }
        let mut active_row_underflow = false;
        for i in 0..n {
            if ws.row_active[i] {
                let r = ws.row_ratio[i];
                let inv_r = 1.0 / r;
                if !(r > 0.0 && r.is_finite() && inv_r.is_finite()) {
                    active_row_underflow = true;
                    break;
                }
                ws.u[i] = (-r.ln()).max(0.0);
                ws.row_ratio[i] = inv_r;
            }
        }
        if active_row_underflow && !use_ruiz_warm {
            force_warm_retry = true;
            attempt = 1;
            lap.mark("underflow_retry");
            continue;
        }

        lap.mark("costs");
        // Arrow-aware sparse-first column ordering preserving spatial locality:
        // - On arrow matrices (hub columns), bucket into 4 ascending degree bands in natural
        //   column order so sparse columns match first without random DRAM thrashing.
        // - Otherwise place degree-1 (Karp-Sipser) columns first in natural order.
        let avg_deg = total_active_nnz / n_active_cols.max(1);
        let is_arrow = max_col_deg > 64 && max_col_deg > 16 * avg_deg.max(1);
        if is_arrow {
            for j in 0..n {
                if ws.col_active_deg[j] <= 1 {
                    ws.col_order.push(j as u32);
                }
            }
            for j in 0..n {
                let d = ws.col_active_deg[j];
                if (2..=4).contains(&d) {
                    ws.col_order.push(j as u32);
                }
            }
            for j in 0..n {
                let d = ws.col_active_deg[j];
                if (5..=16).contains(&d) {
                    ws.col_order.push(j as u32);
                }
            }
            for j in 0..n {
                if ws.col_active_deg[j] > 16 {
                    ws.col_order.push(j as u32);
                }
            }
        } else {
            for j in 0..n {
                if ws.col_active_deg[j] == 1 {
                    ws.col_order.push(j as u32);
                }
            }
            for j in 0..n {
                if ws.col_active_deg[j] != 1 {
                    ws.col_order.push(j as u32);
                }
            }
        }

        lap.mark("order");
        // Phase 1A (fused, ratio domain): per column compute the weights
        // `w_ij = (|b_ij| / cmax_j) / r_i` in (0, 1] (stored in `edge_cost`), the column dual
        // `v_j = -ln(max_i w_ij)`, and greedily match a free tight edge (`w_ij >= wmax_j (1 - eps)`),
        // preferring the diagonal.
        let mut matched = 0usize;
        for order_idx in 0..n {
            let j_u32 = ws.col_order[order_idx];
            let j = j_u32 as usize;
            if ws.col_active_deg[j] == 0 {
                continue;
            }
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let inv_c = 1.0 / ws.col_max[j];
            let cj = ws.pre_col_scale[j];
            let mut wmax = 0.0_f64;
            for k in start..end {
                let a0 = values[k].abs();
                if a0 >= eff_zero_tol && a0 > options.zero_tol {
                    let i = row_idx[k];
                    let b = if use_ruiz_warm {
                        scaled_mag(ws.pre_row_scale[i], a0, cj)
                    } else {
                        a0
                    };
                    let w = (b * inv_c) * ws.row_ratio[i];
                    ws.edge_cost[k] = w;
                    if w > wmax {
                        wmax = w;
                    }
                } else {
                    ws.edge_cost[k] = 0.0;
                }
            }
            ws.col_wmax[j] = wmax;
            if !(wmax > 0.0) {
                continue;
            }
            ws.v[j] = (-wmax.ln()).max(0.0);
            let thr = wmax * (1.0 - TIGHT_EPS);
            let mut best_free_row = UNMATCHED;
            for k in start..end {
                if ws.edge_cost[k] >= thr {
                    let i = row_idx[k];
                    if ws.row_match[i] == UNMATCHED && (best_free_row == UNMATCHED || i == j) {
                        best_free_row = i as u32;
                    }
                }
            }
            if best_free_row != UNMATCHED {
                ws.row_match[best_free_row as usize] = j_u32;
                ws.col_match[j] = best_free_row;
                matched += 1;
            }
        }
        lap.mark("greedy");
        // Phase 1B: Hopcroft-Karp maximum matching on the zero-slack tight-edge subgraph
        // (`c_ij - u[i] - v[j] <= TIGHT_EPS`), matching all zero-cost augmentable columns with
        // zero dual modifications.
        if matched < n_active_cols {
            ws.prepare_hk(n);
            for j in 0..n {
                ws.t_ptr[j] = ws.t_row.len() as u32;
                if ws.col_active_deg[j] == 0 {
                    continue;
                }
                let thr = ws.col_wmax[j] * (1.0 - TIGHT_EPS);
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                for k in start..end {
                    let w = ws.edge_cost[k];
                    if w > 0.0 && w >= thr {
                        ws.t_row.push(row_idx[k] as u32);
                    }
                }
            }
            ws.t_ptr[n] = ws.t_row.len() as u32;

            loop {
                ws.hk_q.clear();
                for &j_u32 in &ws.col_order {
                    let j = j_u32 as usize;
                    if ws.col_match[j] == UNMATCHED && ws.t_ptr[j] < ws.t_ptr[j + 1] {
                        ws.hk_dist[j] = 0;
                        ws.hk_q.push(j_u32);
                    }
                }
                if ws.hk_q.is_empty() {
                    break;
                }

                let mut found_dist = UNMATCHED;
                let mut q_head = 0usize;
                while q_head < ws.hk_q.len() {
                    let j = ws.hk_q[q_head] as usize;
                    q_head += 1;
                    let dj = ws.hk_dist[j];
                    if dj >= found_dist {
                        break;
                    }
                    let start = ws.t_ptr[j] as usize;
                    let end = ws.t_ptr[j + 1] as usize;
                    for idx in start..end {
                        let i = ws.t_row[idx] as usize;
                        let j2 = ws.row_match[i];
                        if j2 == UNMATCHED {
                            found_dist = dj + 1;
                        } else if ws.hk_dist[j2 as usize] == UNMATCHED {
                            ws.hk_dist[j2 as usize] = dj + 1;
                            ws.hk_q.push(j2);
                        }
                    }
                }

                if found_dist == UNMATCHED {
                    for &j_u32 in &ws.hk_q {
                        ws.hk_dist[j_u32 as usize] = UNMATCHED;
                    }
                    break;
                }

                for &j_u32 in &ws.hk_q {
                    let j = j_u32 as usize;
                    ws.hk_cur[j] = ws.t_ptr[j];
                }

                let mut phase_aug = 0usize;
                for order_idx in 0..n {
                    let j0_u32 = ws.col_order[order_idx];
                    let j0 = j0_u32 as usize;
                    if ws.col_match[j0] != UNMATCHED || ws.hk_dist[j0] != 0 {
                        continue;
                    }
                    ws.path_col.clear();
                    ws.path_row.clear();
                    ws.path_col.push(j0_u32);

                    while let Some(&j_u32) = ws.path_col.last() {
                        let j = j_u32 as usize;
                        let dj = ws.hk_dist[j];
                        let end = ws.t_ptr[j + 1];
                        let mut cur = ws.hk_cur[j];
                        let mut advanced = false;

                        while cur < end {
                            let i_u32 = ws.t_row[cur as usize];
                            cur += 1;
                            let j2 = ws.row_match[i_u32 as usize];
                            if j2 == UNMATCHED {
                                ws.hk_cur[j] = cur;
                                ws.path_row.push(i_u32);
                                for idx in 0..ws.path_col.len() {
                                    let c = ws.path_col[idx];
                                    let r = ws.path_row[idx];
                                    ws.col_match[c as usize] = r;
                                    ws.row_match[r as usize] = c;
                                    ws.hk_dist[c as usize] = UNMATCHED;
                                }
                                matched += 1;
                                phase_aug += 1;
                                ws.path_col.clear();
                                ws.path_row.clear();
                                advanced = true;
                                break;
                            } else if ws.hk_dist[j2 as usize] == dj + 1 {
                                ws.hk_cur[j] = cur;
                                ws.path_row.push(i_u32);
                                ws.path_col.push(j2);
                                advanced = true;
                                break;
                            }
                        }

                        if !advanced {
                            ws.hk_cur[j] = cur;
                            ws.hk_dist[j] = UNMATCHED;
                            ws.path_col.pop();
                            ws.path_row.pop();
                        }
                    }
                }

                for &j_u32 in &ws.hk_q {
                    ws.hk_dist[j_u32 as usize] = UNMATCHED;
                }
                if phase_aug == 0 {
                    break;
                }
            }
        }

        lap.mark("hk");
        if lap.on {
            lap.parts
                .push(("unmatched", (n_active_cols - matched) as f64));
        }
        // Phase 2: Duff-Koster shortest augmenting paths via Dijkstra with exact zero-slack queue `q0`
        // and indexed binary min-heap. Reuses all buffers inside `ws`.
        let mut dead_components: Vec<Vec<u32>> = Vec::new();
        let mut edge_scans = 0u64;
        let mut over_budget = false;
        let mut searches = 0usize;
        let unmatched_total = n_active_cols - matched;
        if matched < n_active_cols {
            ws.prepare_dijkstra(n);

            for order_idx in 0..n {
                let j0_u32 = ws.col_order[order_idx];
                let j0 = j0_u32 as usize;
                if ws.col_match[j0] != UNMATCHED || ws.col_active_deg[j0] == 0 {
                    continue;
                }
                // A failed diagonal shortcut already supplies warm duals.
                // Probe earlier if the first quarter of its augmentations
                // consumes a disproportionate number of edge scans. Retain
                // the forward state until a full reverse assignment exists.
                let scan_unit = (nnz as u64).max(SCAN_BUDGET_FLOOR);
                if reverse_probe && edge_scans > 4 * scan_unit {
                    return Err(LuError::NumericalBreakdown(
                        "reverse matching probe exhausted scan budget".into(),
                    ));
                }
                if !reverse_probe
                    && !tried_reverse
                    && use_ruiz_warm
                    && searches * 2 < unmatched_total
                    && (edge_scans > 2 * scan_unit || (valid_seed.is_some()
                        && searches * 4 < unmatched_total && edge_scans > scan_unit / 3))
                    && dead_components.is_empty()
                    // Approximate temporary storage guard for transpose + scratch.
                    && nnz.saturating_mul(32).saturating_add(n.saturating_mul(320)) <= 256 << 20
                {
                    tried_reverse = true;
                    lap.mark("forward_probe");
                    let seed = RuizSeed {
                        row: &ws.pre_col_scale,
                        col: &ws.pre_row_scale,
                    };
                    if let Ok(mut m) = match_direction(
                        &csc.transpose(),
                        options,
                        &mut Mc64Workspace::new(),
                        true,
                        Some(seed),
                        pool,
                    ) && m.structural_rank == n
                    {
                        std::mem::swap(&mut m.row_to_col, &mut m.col_to_row);
                        std::mem::swap(&mut m.row_scale, &mut m.col_scale);
                        lap.mark("reverse_used");
                        lap.flush();
                        return Ok(m);
                    }
                    lap.mark("reverse_rejected");
                }
                // Early abort of the unwarmed attempt: hard cap, or linear projection of the total
                // scan count from the average cost of the searches so far (needs >= 16 samples).
                if scan_budget != u64::MAX {
                    let projected = if searches >= 16 {
                        edge_scans as f64 * (unmatched_total as f64 / searches as f64)
                    } else {
                        edge_scans as f64
                    };
                    if edge_scans > scan_budget || projected > scan_budget as f64 {
                        over_budget = true;
                        break;
                    }
                }
                searches += 1;

                let (found, scans) = augment(csc, ws, j0_u32, &mut dead_components, &ensure);
                edge_scans += scans;
                matched += usize::from(found);
            }
        }

        lap.mark("dijkstra");
        if lap.on {
            lap.parts.push(("scans_k", edge_scans as f64 / 1e3));
        }
        if over_budget {
            attempt = 1;
            lap.mark("aborted");
            continue;
        }
        if !dead_components.is_empty() || matched < n {
            for j in 0..n {
                if ws.col_active_deg[j] > 0 {
                    ensure(ws, j);
                }
            }
        }
        break (matched, dead_components, use_ruiz_warm);
    };
    // If the matrix was structurally singular and Hall-pruned components existed, repair duals
    // in O(nnz) reverse-component order so `u[i] + v[j] <= c_ij` holds strictly across ALL edges.
    if !dead_components.is_empty() {
        let num_comps = dead_components.len();
        let mut row_comp = vec![UNMATCHED; n];
        let mut col_comp = vec![UNMATCHED; n];
        for (cid, comp) in dead_components.iter().enumerate() {
            let cid_u32 = cid as u32;
            for &r_u32 in comp {
                let r = r_u32 as usize;
                row_comp[r] = cid_u32;
                let jc = ws.row_match[r];
                if jc != UNMATCHED {
                    col_comp[jc as usize] = cid_u32;
                }
            }
        }
        let mut incoming: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); num_comps];
        for j in 0..n {
            if ws.col_active_deg[j] == 0 {
                continue;
            }
            let cj = col_comp[j];
            for k in col_ptr[j]..col_ptr[j + 1] {
                let cost = ws.edge_cost[k];
                if !cost.is_finite() {
                    continue;
                }
                let r = row_idx[k];
                let cr = row_comp[r];
                if cr != UNMATCHED && cr != cj {
                    incoming[cr as usize].push((r as u32, j as u32, cost));
                }
            }
        }
        for cid in (0..num_comps).rev() {
            let mut shift = 0.0_f64;
            for &(r, j, cost) in &incoming[cid] {
                let excess = ws.u[r as usize] + ws.v[j as usize] - cost;
                if excess > shift {
                    shift = excess;
                }
            }
            if shift > 0.0 {
                for &r_u32 in &dead_components[cid] {
                    let r = r_u32 as usize;
                    ws.u[r] -= shift;
                    let jc = ws.row_match[r];
                    if jc != UNMATCHED {
                        ws.v[jc as usize] += shift;
                    }
                }
            }
        }
    }

    // For structurally singular matrices, tighten duals of unmatched active columns and rows so
    // their scaled infinity norms reach 1.0 without violating any dual inequality or matched edge.
    if matched < n {
        for j in 0..n {
            if ws.col_match[j] == UNMATCHED && ws.col_active_deg[j] > 0 {
                let mut best_v = f64::INFINITY;
                for k in col_ptr[j]..col_ptr[j + 1] {
                    let cost = ws.edge_cost[k];
                    if !cost.is_finite() {
                        continue;
                    }
                    let i = row_idx[k];
                    let cand = cost - ws.u[i];
                    if cand < best_v {
                        best_v = cand;
                    }
                }
                if best_v.is_finite() {
                    ws.v[j] = best_v;
                }
            }
        }

        // Tighten unmatched active rows in one O(nnz) scan.
        let mut has_unmatched_active_row = false;
        let mut row_tight = vec![f64::INFINITY; n];
        for i in 0..n {
            if ws.row_match[i] == UNMATCHED && ws.row_active[i] {
                has_unmatched_active_row = true;
            }
        }
        if has_unmatched_active_row {
            for j in 0..n {
                if ws.col_active_deg[j] == 0 {
                    continue;
                }
                let vj = ws.v[j];
                for k in col_ptr[j]..col_ptr[j + 1] {
                    let cost = ws.edge_cost[k];
                    if !cost.is_finite() {
                        continue;
                    }
                    let i = row_idx[k];
                    if ws.row_match[i] == UNMATCHED {
                        let cand = cost - vj;
                        if cand < row_tight[i] {
                            row_tight[i] = cand;
                        }
                    }
                }
            }
            for i in 0..n {
                if ws.row_match[i] == UNMATCHED && row_tight[i].is_finite() {
                    ws.u[i] = row_tight[i];
                }
            }
        }
    }

    // Fold Ruiz warm-start logs back into `u` and `vc` before centering, so `row_scale` and
    // `col_scale` are exact dual scaling vectors for the ORIGINAL unscaled matrix `A`.
    // Balance the global log-scale offset (u' = u + shift, vc' = vc - shift) so `row_scale` and
    // `col_scale` stay centered near 1.0 and away from overflow/underflow clamping.
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut vc_min = f64::INFINITY;
    let mut vc_max = f64::NEG_INFINITY;

    for i in 0..n {
        if ws.row_active[i] && ws.u[i].is_finite() {
            let ui = if use_ruiz_warm {
                ws.u[i] + ws.pre_row_scale[i].ln()
            } else {
                ws.u[i]
            };
            ws.u[i] = ui;
            u_min = u_min.min(ui);
            u_max = u_max.max(ui);
        }
        if ws.col_active_deg[i] > 0 {
            let vc = if use_ruiz_warm {
                ws.v[i] - ws.col_max_log[i] + ws.pre_col_scale[i].ln()
            } else {
                ws.v[i] - ws.col_max_log[i]
            };
            ws.v[i] = vc;
            if vc.is_finite() {
                vc_min = vc_min.min(vc);
                vc_max = vc_max.max(vc);
            }
        }
    }

    let shift = if u_min.is_finite() && vc_min.is_finite() {
        0.25 * ((vc_min + vc_max) - (u_min + u_max))
    } else {
        0.0
    };

    let clamp_lim = options.max_log_scale.min(DEFAULT_MAX_LOG_SCALE);
    let mut row_scale = vec![1.0_f64; n];
    let mut col_scale = vec![1.0_f64; n];

    for i in 0..n {
        if ws.row_active[i] && ws.u[i].is_finite() {
            let mut s = (ws.u[i] + shift).clamp(-clamp_lim, clamp_lim).exp();
            if options.power_of_two_scaling {
                s = round_to_pow2(s);
            }
            row_scale[i] = s;
        }
        if ws.col_active_deg[i] > 0 {
            let vc = ws.v[i] - shift;
            if vc.is_finite() {
                let mut s = vc.clamp(-clamp_lim, clamp_lim).exp();
                if options.power_of_two_scaling {
                    s = round_to_pow2(s);
                }
                col_scale[i] = s;
            }
        }
    }

    lap.mark("scales");
    // Build complete valid bijections `col_to_row` and `row_to_col` even when `matched < n`.
    let mut col_to_row = vec![usize::MAX; n];
    let mut row_to_col = vec![usize::MAX; n];

    for j in 0..n {
        let r = ws.col_match[j];
        if r != UNMATCHED {
            col_to_row[j] = r as usize;
            row_to_col[r as usize] = j;
        }
    }

    if matched < n {
        let mut next_free_row = 0usize;
        for j in 0..n {
            if col_to_row[j] == usize::MAX {
                while row_to_col[next_free_row] != usize::MAX {
                    next_free_row += 1;
                }
                col_to_row[j] = next_free_row;
                row_to_col[next_free_row] = j;
                next_free_row += 1;
            }
        }
    }

    lap.mark("bijection");
    lap.flush();
    Ok(MatchingResult {
        col_to_row,
        row_to_col,
        structural_rank: matched,
        row_scale,
        col_scale,
    })
}

/// Magnitude of `pr * a0 * cj` with a log-domain fallback when the plain product over/underflows.
#[inline]
fn scaled_mag(pr: f64, a0: f64, cj: f64) -> f64 {
    let a = (pr * a0) * cj;
    if a.is_finite() && a > 0.0 {
        a
    } else {
        (pr.ln() + a0.ln() + cj.ln()).clamp(-700.0, 700.0).exp()
    }
}

/// Convert column `j` of `edge` from ratio weights to non-negative `ln` reduced costs
/// `c_ij = ln(cmax_j / |b_ij|)` (`+inf` on inactive entries). Idempotent per column via `ready`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_col_costs(
    j: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    edge: &mut [f64],
    ready: &mut [bool],
    lcm: f64,
    cmax: f64,
    pre_row: &[f64],
    cj: f64,
    warm: bool,
    eff_zero_tol: f64,
    zero_tol: f64,
) {
    if ready[j] {
        return;
    }
    ready[j] = true;
    for k in col_ptr[j]..col_ptr[j + 1] {
        let a0 = values[k].abs();
        edge[k] = if a0 >= eff_zero_tol && a0 > zero_tol {
            if !warm {
                if a0 == cmax {
                    0.0
                } else {
                    (lcm - a0.ln()).max(0.0)
                }
            } else {
                let b = scaled_mag(pre_row[row_idx[k]], a0, cj);
                (lcm - b.ln()).max(0.0)
            }
        } else {
            f64::INFINITY
        };
    }
}

/// Per-phase lap timer, active only when `NATIVE_LU_PROFILE` is set (zero cost otherwise).
struct Lap {
    on: bool,
    t: std::time::Instant,
    parts: Vec<(&'static str, f64)>,
}

impl Lap {
    #[inline]
    fn new() -> Self {
        Self {
            on: crate::symbolic::profile_enabled(),
            t: std::time::Instant::now(),
            parts: Vec::new(),
        }
    }
    #[inline]
    fn mark(&mut self, name: &'static str) {
        if self.on {
            let now = std::time::Instant::now();
            self.parts.push((name, (now - self.t).as_secs_f64() * 1e3));
            self.t = now;
        }
    }
    fn flush(&self) {
        if self.on {
            crate::symbolic::profile_log("mc64_phases", &self.parts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    fn assert_valid_bijection(res: &MatchingResult, n: usize) {
        assert_eq!(res.col_to_row.len(), n);
        assert_eq!(res.row_to_col.len(), n);
        assert_eq!(res.row_scale.len(), n);
        assert_eq!(res.col_scale.len(), n);
        let mut seen_r = vec![false; n];
        let mut seen_c = vec![false; n];
        for j in 0..n {
            let i = res.col_to_row[j];
            assert!(i < n, "col_to_row[{j}] = {i} out of bounds");
            assert!(!seen_r[i], "duplicate row {i} in col_to_row");
            seen_r[i] = true;
            assert_eq!(res.row_to_col[i], j, "row_to_col not inverse of col_to_row");
            let c = res.row_to_col[j];
            assert!(c < n);
            assert!(!seen_c[c]);
            seen_c[c] = true;
            assert!(res.row_scale[j].is_finite() && res.row_scale[j] > 0.0);
            assert!(res.col_scale[j].is_finite() && res.col_scale[j] > 0.0);
        }
    }

    fn assert_mc64_duals(csc: &CscMatrix, res: &MatchingResult, tol: f64) {
        let n = csc.n_cols;
        assert_valid_bijection(res, n);
        let mut matched_found = 0usize;
        for j in 0..n {
            let mr = res.col_to_row[j];
            for k in csc.col_ptr[j]..csc.col_ptr[j + 1] {
                let i = csc.row_idx[k];
                let v = csc.values[k].abs();
                if v == 0.0 {
                    continue;
                }
                let scaled = (res.row_scale[i] * v) * res.col_scale[j];
                assert!(
                    scaled <= 1.0 + tol,
                    "dual feasibility violated at ({i}, {j}): scaled={scaled} > 1 + {tol}"
                );
                if i == mr {
                    matched_found += 1;
                    assert!(
                        (scaled - 1.0).abs() <= tol,
                        "complementary slackness violated on matched ({i}, {j}): scaled={scaled}"
                    );
                }
            }
        }
        assert_eq!(matched_found, res.structural_rank);
    }

    #[test]
    fn mc64_empty_and_singleton() {
        let m0 = CscMatrix::new(0, 0, vec![0], vec![], vec![]).unwrap();
        let r0 = mc64_match_and_scale(&m0).unwrap();
        assert_eq!(r0.structural_rank, 0);
        assert!(r0.is_full_rank());

        let m1 = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![-42.5]).unwrap();
        let r1 = mc64_match_and_scale(&m1).unwrap();
        assert_eq!(r1.structural_rank, 1);
        assert_mc64_duals(&m1, &r1, 1e-12);
    }

    #[test]
    fn mc64_fast_diagonal_dominant_path() {
        let n = 64;
        let mut t = TripletMatrix::new(n, n);
        for i in 0..n {
            let scale = 10.0_f64.powf((i as f64 - 32.0) * 0.5);
            t.push(i, i, 10.0 * scale);
            if i + 1 < n {
                t.push(i + 1, i, -1.5 * scale);
                t.push(i, i + 1, 0.7 * 10.0_f64.powf(((i + 1) as f64 - 32.0) * 0.5));
            }
        }
        let m = t.to_csc().unwrap();
        let r = mc64_match_and_scale(&m).unwrap();
        assert_eq!(r.structural_rank, n);
        assert_eq!(r.col_to_row, (0..n).collect::<Vec<_>>());
        assert_mc64_duals(&m, &r, 1e-12);
    }

    #[test]
    fn mc64_zero_diagonal_permutation_and_cycle() {
        let n = 200;
        let mut t = TripletMatrix::new(n, n);
        for j in 0..n {
            let r1 = (j + 1) % n;
            let r2 = (j + 37) % n;
            t.push(r1, j, 1e-12 * ((j + 1) as f64));
            t.push(r2, j, 1e12 / ((j + 1) as f64));
        }
        let m = t.to_csc().unwrap();
        let r = mc64_match_and_scale(&m).unwrap();
        assert_eq!(r.structural_rank, n);
        // Should pick the heavy r2 cycle for maximum product.
        for j in 0..n {
            assert_eq!(r.col_to_row[j], (j + 37) % n);
        }
        assert_mc64_duals(&m, &r, 1e-12);
    }

    #[test]
    fn mc64_saddle_point_and_extreme_scaling() {
        // KKT-like unsymmetric block matrix with large zero diagonal block and 1e-20..1e20 range.
        let n_p = 40;
        let n_d = 30;
        let n = n_p + n_d;
        let mut t = TripletMatrix::new(n, n);
        for i in 0..n_p {
            let s = 10.0_f64.powf(-18.0 + 36.0 * (i as f64) / (n_p as f64));
            t.push(i, i, 2.5 * s);
            if i + 1 < n_p {
                t.push(i + 1, i, -0.4 * s);
            }
        }
        for c in 0..n_d {
            let drow = n_p + c;
            let p1 = c;
            let p2 = (c + 1) % n_p;
            let s = 10.0_f64.powf(16.0 - 32.0 * (c as f64) / (n_d as f64));
            // Lower-left B and upper-right C (unsymmetric values), zero bottom-right block.
            t.push(drow, p1, 3.0 * s);
            t.push(drow, p2, -1.7 * s);
            t.push(p1, drow, 0.9 / s);
            t.push(p2, drow, 2.1 / s);
        }
        let m = t.to_csc().unwrap();
        let r = mc64_match_and_scale(&m).unwrap();
        assert_eq!(r.structural_rank, n);
        assert_mc64_duals(&m, &r, 1e-12);
    }

    #[test]
    fn mc64_structurally_singular_multiple_dead_components() {
        // Construct a 10x10 matrix with rank 7:
        // - Cols 0, 1, 2 only touch rows 0, 1 (Hall defect: 3 cols -> 2 rows, rank 2)
        // - Cols 3, 4, 5 only touch rows 2, 3 and row 0 (Hall defect touching prior dead row 0!)
        // - Col 6 is empty
        // - Cols 7, 8, 9 touch rows 7, 8, 9 (and row 0, testing incoming edge to dead component!)
        let n = 10;
        let mut t = TripletMatrix::new(n, n);
        t.push(0, 0, 10.0);
        t.push(1, 0, 2.0);
        t.push(0, 1, 5.0);
        t.push(1, 1, 8.0);
        t.push(0, 2, 1.0);
        t.push(1, 2, 1e6);

        t.push(2, 3, 4.0);
        t.push(3, 3, 1.0);
        t.push(0, 3, 1e8); // edge into first dead component
        t.push(2, 4, 3.0);
        t.push(3, 4, 9.0);
        t.push(2, 5, 1e-4);
        t.push(3, 5, 1e-2);

        // Col 6 empty
        t.push(7, 7, 1e-10);
        t.push(0, 7, 1e12); // external matched column pointing into dead row 0!
        t.push(8, 8, 1e5);
        t.push(9, 8, 1e9);
        t.push(8, 9, 1e-3);
        t.push(9, 9, 2.0);

        let m = t.to_csc().unwrap();
        let r = mc64_match_and_scale(&m).unwrap();
        assert_eq!(r.structural_rank, 7);
        assert!(!r.is_full_rank());
        assert_mc64_duals(&m, &r, 1e-12);
    }

    #[test]
    fn mc64_explicit_zeros_and_workspace_reuse() {
        let mut t = TripletMatrix::new(4, 4);
        // Put explicit zeros on diagonal and nonzeros on anti-diagonal.
        for i in 0..4 {
            t.push(i, i, 0.0);
            t.push(3 - i, i, (i + 1) as f64 * 1e5);
        }
        let m = t.to_csc().unwrap();
        let mut ws = Mc64Workspace::new();
        let r1 = mc64_match_and_scale_with_workspace(&m, Mc64Options::default(), &mut ws).unwrap();
        let r2 = mc64_match_and_scale_with_workspace(&m, Mc64Options::default(), &mut ws).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.structural_rank, 4);
        assert_eq!(r1.col_to_row, vec![3, 2, 1, 0]);
        assert_mc64_duals(&m, &r1, 1e-12);
    }

    #[test]
    fn mc64_arrow_matrix_and_pow2_option() {
        let n = 500;
        let mut t = TripletMatrix::new(n, n);
        // Dense column 0 and dense row 0 + shifted subdiagonal.
        for i in 0..n {
            t.push(i, 0, 1.0 + i as f64);
            t.push(0, i, 1e-4 / (1.0 + i as f64));
            if i > 0 {
                t.push(i, i, 1e3 * ((i % 17 + 1) as f64));
            }
        }
        let m = t.to_csc().unwrap();
        let r = mc64_match_and_scale(&m).unwrap();
        assert_eq!(r.structural_rank, n);
        assert_mc64_duals(&m, &r, 1e-12);

        let r_pow2 = mc64_match_and_scale_with_options(
            &m,
            Mc64Options {
                power_of_two_scaling: true,
                ..Mc64Options::default()
            },
        )
        .unwrap();
        assert_eq!(r_pow2.structural_rank, n);
        for &s in r_pow2.row_scale.iter().chain(r_pow2.col_scale.iter()) {
            // Exact power of two has zero mantissa bits.
            assert_eq!(s.to_bits() & 0x000F_FFFF_FFFF_FFFF, 0);
        }
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn next_f64(state: &mut u64) -> f64 {
        (next_u64(state) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    #[test]
    fn fast_matching_balances_uniform_exponent_shifts() {
        for scale in [1e-80, 1e80] {
            let n = 8192;
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                t.push(if j < 2 { 1 - j } else { j }, j, scale);
            }
            let a = t.to_csc().unwrap();
            let m = match_near_diagonal(&a, &vec![scale; n], &mut Mc64Workspace::new()).unwrap();
            for (j, &i) in m.col_to_row.iter().enumerate() {
                let r = m.row_scale[i];
                let c = m.col_scale[j];
                assert!((r * c * scale - 1.).abs() < 1e-14);
                assert!((0.49..=2.01).contains(&(r / c)));
            }
        }
    }

    #[test]
    fn mc64_exact_global_optimum_vs_bruteforce() {
        // Verify on 30 random 6x6 matrices with extreme weights and sparse zero patterns
        // that MC64 achieves the exact global maximum product matching (over all 6! = 720 perms).
        let n = 6usize;
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut fast_ws = Mc64Workspace::new();
        let mut certified = 0;
        for trial in 0..30 {
            let mut dense = [[0.0_f64; 6]; 6];
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                for i in 0..n {
                    if next_f64(&mut rng) < 0.55 {
                        let exp = -15.0 + 30.0 * next_f64(&mut rng);
                        let sign = if next_u64(&mut rng) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let v = sign * 10.0_f64.powf(exp);
                        dense[i][j] = v;
                        t.push(i, j, v);
                    }
                }
            }
            let m = t.to_csc().unwrap();
            let res = mc64_match_and_scale(&m).unwrap();
            assert_mc64_duals(&m, &res, 1e-11);

            // Exhaustive search over all permutations for max cardinality, then max sum ln(|a|).
            let mut best_rank = 0usize;
            let mut best_log_prod = f64::NEG_INFINITY;
            let mut perm = [0usize, 1, 2, 3, 4, 5];
            fn heap_perms(
                k: usize,
                perm: &mut [usize; 6],
                dense: &[[f64; 6]; 6],
                best_rank: &mut usize,
                best_log_prod: &mut f64,
            ) {
                if k == 1 {
                    let mut rank = 0usize;
                    let mut lp = 0.0_f64;
                    for j in 0..6 {
                        let v = dense[perm[j]][j].abs();
                        if v > 0.0 {
                            rank += 1;
                            lp += v.ln();
                        }
                    }
                    if rank > *best_rank || (rank == *best_rank && lp > *best_log_prod) {
                        *best_rank = rank;
                        *best_log_prod = lp;
                    }
                    return;
                }
                for i in 0..k {
                    heap_perms(k - 1, perm, dense, best_rank, best_log_prod);
                    if k % 2 == 0 {
                        perm.swap(i, k - 1);
                    } else {
                        perm.swap(0, k - 1);
                    }
                }
            }
            heap_perms(n, &mut perm, &dense, &mut best_rank, &mut best_log_prod);
            let peaks: [f64; 6] =
                std::array::from_fn(|j| dense.iter().map(|r| r[j].abs()).fold(0., f64::max));
            if let Some(fast) = match_near_diagonal(&m, &peaks, &mut fast_ws) {
                certified += 1;
                assert_eq!(best_rank, n);
                assert_mc64_duals(&m, &fast, 1e-10);
                let actual: f64 = (0..n)
                    .map(|j| dense[fast.col_to_row[j]][j].abs().ln())
                    .sum();
                assert!((actual - best_log_prod).abs() <= 1e-10 * (1. + best_log_prod.abs()));
            }

            assert_eq!(
                res.structural_rank, best_rank,
                "trial {trial}: structural rank mismatch"
            );
            // When full rank (`best_rank == n`), sum_j col_max_log[j] is constant across all
            // perfect matchings, so LP duality guarantees exact global maximum product.
            if best_rank == n {
                let mut mc64_log_prod = 0.0_f64;
                for j in 0..n {
                    let v = dense[res.col_to_row[j]][j].abs();
                    assert!(v > 0.0);
                    mc64_log_prod += v.ln();
                }
                assert!(
                    (mc64_log_prod - best_log_prod).abs() <= 1e-10 * (1.0 + best_log_prod.abs()),
                    "trial {trial}: full-rank mc64 log_prod {mc64_log_prod} != optimal {best_log_prod}"
                );
            }
        }

        assert!(certified >= 10, "certified {certified} random matchings");
        // Also test 50 guaranteed full-rank random 6x6 matrices with extreme weights.
        for trial in 0..50 {
            let mut dense = [[0.0_f64; 6]; 6];
            let mut t = TripletMatrix::new(n, n);
            let mut perm = [0usize, 1, 2, 3, 4, 5];
            for i in (1..n).rev() {
                let j = (next_u64(&mut rng) as usize) % (i + 1);
                perm.swap(i, j);
            }
            for j in 0..n {
                let exp = -18.0 + 36.0 * next_f64(&mut rng);
                let v = 10.0_f64.powf(exp);
                dense[perm[j]][j] = v;
                t.push(perm[j], j, v);
                for i in 0..n {
                    if i != perm[j] && next_f64(&mut rng) < 0.5 {
                        let exp2 = -18.0 + 36.0 * next_f64(&mut rng);
                        let v2 = -10.0_f64.powf(exp2);
                        dense[i][j] = v2;
                        t.push(i, j, v2);
                    }
                }
            }
            let m = t.to_csc().unwrap();
            let res = mc64_match_and_scale(&m).unwrap();
            assert_eq!(res.structural_rank, n);
            assert_mc64_duals(&m, &res, 1e-11);

            let mut best_log_prod = f64::NEG_INFINITY;
            let mut p = [0usize, 1, 2, 3, 4, 5];
            fn max_full_perm(k: usize, p: &mut [usize; 6], dense: &[[f64; 6]; 6], best: &mut f64) {
                if k == 1 {
                    let mut lp = 0.0_f64;
                    for j in 0..6 {
                        let v = dense[p[j]][j].abs();
                        if v == 0.0 {
                            return;
                        }
                        lp += v.ln();
                    }
                    if lp > *best {
                        *best = lp;
                    }
                    return;
                }
                for i in 0..k {
                    max_full_perm(k - 1, p, dense, best);
                    if k % 2 == 0 {
                        p.swap(i, k - 1);
                    } else {
                        p.swap(0, k - 1);
                    }
                }
            }
            max_full_perm(n, &mut p, &dense, &mut best_log_prod);

            let mut mc64_log_prod = 0.0_f64;
            for j in 0..n {
                mc64_log_prod += dense[res.col_to_row[j]][j].abs().ln();
            }
            assert!(
                (mc64_log_prod - best_log_prod).abs() <= 1e-10 * (1.0 + best_log_prod.abs()),
                "full-rank trial {trial}: mc64 {mc64_log_prod} != optimal {best_log_prod}"
            );
        }
    }

    #[test]
    fn mc64_random_stress_and_synthetic_timings() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut ws = Mc64Workspace::new();

        // 25 random ill-scaled zero-diagonal matrices of size n = 150.
        for _ in 0..25 {
            let n = 150usize;
            let mut t = TripletMatrix::with_capacity(n, n, n * 6);
            // Guarantee a hidden random permutation with random extreme weights.
            let mut hidden: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (next_u64(&mut rng) as usize) % (i + 1);
                hidden.swap(i, j);
            }
            for j in 0..n {
                let r = hidden[j];
                let w = 10.0_f64.powf(-18.0 + 36.0 * next_f64(&mut rng));
                t.push(r, j, w);
                for _ in 0..4 {
                    let r2 = (next_u64(&mut rng) as usize) % n;
                    if r2 != j {
                        let w2 = 10.0_f64.powf(-18.0 + 36.0 * next_f64(&mut rng));
                        t.push(r2, j, w2);
                    }
                }
            }
            let m = t.to_csc().unwrap();
            let res =
                mc64_match_and_scale_with_workspace(&m, Mc64Options::default(), &mut ws).unwrap();
            assert_eq!(res.structural_rank, n);
            assert_mc64_duals(&m, &res, 1e-11);
        }

        // Synthetic timing benchmark on a larger ill-scaled zero-diagonal matrix.
        let n = if cfg!(debug_assertions) {
            2_000
        } else {
            20_000
        };
        let mut t = TripletMatrix::with_capacity(n, n, n * 6);
        for j in 0..n {
            // Zero diagonal, 5 off-diagonals with 40-decade scaling spread.
            let base = 10.0_f64.powf(-20.0 + 40.0 * (j as f64) / (n as f64));
            for (idx, off) in [1usize, 3, 17, 101, 509].iter().enumerate() {
                let i = (j + *off) % n;
                let w =
                    base * 10.0_f64.powf((idx as f64 - 2.0) * 3.0) * (1.0 + 0.1 * ((j % 7) as f64));
                t.push(i, j, if (i + j) % 2 == 0 { w } else { -w });
            }
        }
        let m = t.to_csc().unwrap();
        let t0 = std::time::Instant::now();
        let res = mc64_match_and_scale(&m).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(res.structural_rank, n);
        assert_mc64_duals(&m, &res, 1e-11);
        eprintln!(
            "[mc64-bench] synthetic zero-diag ill-scaled n={n} nnz={} rank={} time={elapsed_ms:.2} ms",
            m.nnz(),
            res.structural_rank
        );
    }

    #[test]
    fn test_mc64_reverse_orientation_duals_and_permutations() {
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f64 = |s: &mut u64| -> f64 { (next_u64(s) >> 11) as f64 / ((1u64 << 53) as f64) };

        let n = 64usize;
        for trial in 0..8 {
            // Build a full-rank unsymmetric matrix with extreme scaling spread and random row/col perms.
            let mut row_perm: Vec<usize> = (0..n).collect();
            let mut col_perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let r = (next_u64(&mut rng) as usize) % (i + 1);
                row_perm.swap(i, r);
                let c = (next_u64(&mut rng) as usize) % (i + 1);
                col_perm.swap(i, c);
            }

            let mut t = TripletMatrix::with_capacity(n, n, n * 6);
            for k in 0..n {
                let base = 10.0_f64.powf(-18.0 + 36.0 * (k as f64) / (n as f64));
                let sgn = if (k + trial) % 2 == 0 { 1.0 } else { -1.0 };
                t.push(row_perm[k], col_perm[k], sgn * base);
                for off in [1usize, 3, 7, 19] {
                    let r2 = row_perm[(k + off) % n];
                    let w2 = base * 10.0_f64.powf(-4.0 + 8.0 * next_f64(&mut rng));
                    let s2 = if next_u64(&mut rng) & 1 == 0 { 1.0 } else { -1.0 };
                    t.push(r2, col_perm[k], s2 * w2);
                }
            }
            let m = t.to_csc().unwrap();

            // Forward solution
            let fwd = mc64_match_and_scale(&m).unwrap();
            assert_eq!(fwd.structural_rank, n);
            assert_mc64_duals(&m, &fwd, 1e-11);

            // Reverse-orientation solution on A^T swapped back to A
            let mut rev = match_direction(
                &m.transpose(),
                Mc64Options::default(),
                &mut Mc64Workspace::new(),
                true,
                None,
                None,
            )
            .unwrap();
            assert_eq!(rev.structural_rank, n);
            std::mem::swap(&mut rev.row_to_col, &mut rev.col_to_row);
            std::mem::swap(&mut rev.row_scale, &mut rev.col_scale);

            // Verify permutation bijectivity and inverse consistency
            for i in 0..n {
                assert_eq!(rev.col_to_row[rev.row_to_col[i]], i);
                assert_eq!(rev.row_to_col[rev.col_to_row[i]], i);
            }
            // Verify dual feasibility and complementary slackness on A
            assert_mc64_duals(&m, &rev, 1e-11);

            // Verify equal maximum-product assignment objective
            let log_prod = |res: &MatchingResult| -> f64 {
                let mut sum = 0.0;
                for j in 0..n {
                    let r = res.col_to_row[j];
                    let s = m.col_ptr[j];
                    let e = m.col_ptr[j + 1];
                    let idx = m.row_idx[s..e].binary_search(&r).unwrap();
                    sum += m.values[s + idx].abs().ln();
                }
                sum
            };
            let lp_fwd = log_prod(&fwd);
            let lp_rev = log_prod(&rev);
            assert!(
                (lp_fwd - lp_rev).abs() <= 1e-9 * (1.0 + lp_fwd.abs()),
                "trial {trial}: forward log_prod {lp_fwd} != reverse log_prod {lp_rev}"
            );

            // Seeded reverse-orientation solution on A^T using forward Ruiz scales
            let (dr_ruiz, dc_ruiz) = crate::preproc::ruiz_equilibrate(&m);
            let seed = RuizSeed {
                row: &dc_ruiz,
                col: &dr_ruiz,
            };
            let mut seeded_rev = match_direction(
                &m.transpose(),
                Mc64Options::default(),
                &mut Mc64Workspace::new(),
                true,
                Some(seed),
                None,
            )
            .unwrap();
            assert_eq!(seeded_rev.structural_rank, n);
            std::mem::swap(&mut seeded_rev.row_to_col, &mut seeded_rev.col_to_row);
            std::mem::swap(&mut seeded_rev.row_scale, &mut seeded_rev.col_scale);
            assert_mc64_duals(&m, &seeded_rev, 1e-11);
            let lp_seeded = log_prod(&seeded_rev);
            assert!(
                (lp_fwd - lp_seeded).abs() <= 1e-9 * (1.0 + lp_fwd.abs()),
                "trial {trial}: forward log_prod {lp_fwd} != seeded reverse log_prod {lp_seeded}"
            );
        }
    }

    #[test]
    fn mc64_1t_and_parallel_2t_4t_8t_bit_exact_repeatability() {
        // Construct a zero-diagonal ill-scaled matrix with nnz >= 500_000 (50_000 * 11 = 550_000)
        // so parallel MC64 passes (pass1, raw row maxima, Ruiz sweeps, scaled maxima, costs) run.
        let n = 50_000usize;
        let offsets = [1usize, 3, 7, 19, 53, 131, 311, 701, 1601, 3511, 7919];
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(n * offsets.len());
        let mut values = Vec::with_capacity(n * offsets.len());
        col_ptr.push(0);
        let mut rows_tmp = [0usize; 11];
        for j in 0..n {
            // Spread > 1e20 so both 1T (>1e12) and parallel (>1e18) take the warm Ruiz path.
            let base = 10.0_f64.powf(-11.0 + 22.0 * (j as f64) / (n as f64));
            for (idx, &off) in offsets.iter().enumerate() {
                rows_tmp[idx] = (j + off) % n;
            }
            rows_tmp.sort_unstable();
            for (idx, &r) in rows_tmp.iter().enumerate() {
                row_idx.push(r);
                let w = base * (1.0 + 0.17 * idx as f64) * if idx == 0 { 1e3 } else { 1.0 };
                values.push(if (r + j) % 2 == 0 { w } else { -w });
            }
            col_ptr.push(row_idx.len());
        }
        let m = CscMatrix::new(n, n, col_ptr, row_idx, values).unwrap();
        assert!(m.nnz() >= MC64_PAR_NNZ_THRESHOLD);

        let mut ws = Mc64Workspace::new();
        let r_none = mc64_match_and_scale_with_workspace_and_pool(
            &m,
            Mc64Options::default(),
            &mut ws,
            None,
        )
        .unwrap();
        let pool1 = DagPool::new(1);
        let r_1t = mc64_match_and_scale_with_workspace_and_pool(
            &m,
            Mc64Options::default(),
            &mut ws,
            Some(&pool1),
        )
        .unwrap();
        assert_eq!(r_none, r_1t, "1T pool must match pool-less bit-for-bit");
        assert_eq!(r_1t.structural_rank, n);

        let pool2 = DagPool::new(2);
        let r_2t = mc64_match_and_scale_with_workspace_and_pool(
            &m,
            Mc64Options::default(),
            &mut ws,
            Some(&pool2),
        )
        .unwrap();
        let pool4 = DagPool::new(4);
        let r_4t = mc64_match_and_scale_with_workspace_and_pool(
            &m,
            Mc64Options::default(),
            &mut ws,
            Some(&pool4),
        )
        .unwrap();
        let pool8 = DagPool::new(8);
        let r_8t = mc64_match_and_scale_with_workspace_and_pool(
            &m,
            Mc64Options::default(),
            &mut ws,
            Some(&pool8),
        )
        .unwrap();

        assert_eq!(r_2t, r_1t, "2T parallel MC64 must match 1T bit-for-bit");
        assert_eq!(r_4t, r_2t, "4T parallel MC64 must match 2T bit-for-bit");
        assert_eq!(r_8t, r_2t, "8T parallel MC64 must match 2T bit-for-bit");
        assert_mc64_duals(&m, &r_2t, 1e-11);
    }

    #[test]
    fn mc64_spread_boundaries_and_forced_underflow_retry() {
        let pool2 = DagPool::new(2);
        let mut ws = Mc64Workspace::new();

        // Test exact spread boundaries: 1e4, 1e12, 1e18 (below and above each threshold).
        for &exp in &[3.5_f64, 4.5, 11.5, 12.5, 17.5, 18.5] {
            let n = 40usize;
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                let s = 10.0_f64.powf(exp * (j as f64) / ((n - 1) as f64));
                t.push((j + 1) % n, j, s);
                t.push((j + 7) % n, j, -0.3 * s);
            }
            let m = t.to_csc().unwrap();
            let r_ser = mc64_match_and_scale_with_workspace_and_pool(
                &m,
                Mc64Options::default(),
                &mut ws,
                None,
            )
            .unwrap();
            let r_par = mc64_match_and_scale_with_workspace_and_pool(
                &m,
                Mc64Options::default(),
                &mut ws,
                Some(&pool2),
            )
            .unwrap();
            assert_eq!(r_ser.structural_rank, n);
            assert_eq!(r_par.structural_rank, n);
            assert_mc64_duals(&m, &r_ser, 1e-11);
            assert_mc64_duals(&m, &r_par, 1e-11);
        }

        // Forced unwarmed retry when an active row max underflows (`b * inv_c == 0.0`):
        // Row 0 only has entry 1e-200 in column 0, while column 0's max is 1e200 (ratio 1e-400 -> 0.0).
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 1e-200);
        t.push(1, 0, 1e200);
        t.push(1, 1, 1e200);
        t.push(2, 1, 1.0);
        t.push(2, 2, 1.0);
        t.push(1, 2, 0.5);
        let m_underflow = t.to_csc().unwrap();
        let r_u = mc64_match_and_scale_with_workspace_and_pool(
            &m_underflow,
            Mc64Options::default(),
            &mut ws,
            Some(&pool2),
        )
        .unwrap();
        assert_eq!(r_u.structural_rank, 3);
        assert_eq!(r_u.col_to_row, vec![0, 1, 2]);
        assert!(r_u.row_scale.iter().all(|s| s.is_finite() && *s > 0.0));
        assert!(r_u.col_scale.iter().all(|s| s.is_finite() && *s > 0.0));
    }
}
