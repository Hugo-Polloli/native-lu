//! Iterative Ruiz `L_inf` row/column equilibration, scaling application helpers,
//! diagonal-strength fast-path detection, and unified `ScalingMode` dispatch.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Barrier, Mutex};

use crate::matrix::CscMatrix;
use crate::parallel::DagPool;
use crate::preproc::mc64::{
    Mc64Options, Mc64Workspace, mc64_match_and_scale_with_workspace_and_pool, round_to_pow2,
};
use crate::types::{LuError, MatchingResult, ScalingMode};

const MIN_SCALE: f64 = 1e-280;
const MAX_SCALE: f64 = 1e280;
const DEFAULT_DIAG_REL_TOL: f64 = 0.05;
const PAR_NNZ_THRESHOLD: usize = 2_000_000;
const AUTO_RUIZ_MAX_ITERS: usize = 4;
const AUTO_RUIZ_TOL: f64 = 0.05;
const FAST_SAFE_MIN: f64 = 1e-100;
const FAST_SAFE_MAX: f64 = 1e100;

#[inline(always)]
fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Wrapper for disjoint barrier-synchronized raw slice pointers across scoped worker threads.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);
impl SyncMutPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f64 {
        self.0
    }
}
// SAFETY: Used exclusively inside `std::thread::scope` where each phase strictly separates
// read-only shared access from thread-disjoint writes via `std::sync::Barrier`.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

/// Resolve thread count for parallel equilibration passes (honors `NATIVE_LU_THREADS`, capped at 8).
fn equil_num_threads(n_rows: usize, nnz: usize, limit: usize) -> usize {
    let limit = crate::parallel::scoped_thread_limit(limit);
    if nnz < PAR_NNZ_THRESHOLD || n_rows == 0 || limit <= 1 {
        return 1;
    }
    let desired = std::env::var("NATIVE_LU_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, |p| p.get())
                .min(8)
        })
        .min(8);
    // Keep per-thread row_max scratch bounded (~32 MB max total).
    let mem_cap = (4_000_000 / n_rows.max(1)).clamp(1, 8);
    desired.min(mem_cap).min(limit)
}

/// Partition `0..n_cols` into `n_threads` non-overlapping, nnz-balanced column ranges.
fn partition_cols_by_nnz(
    col_ptr: &[usize],
    n_cols: usize,
    n_threads: usize,
) -> Vec<(usize, usize)> {
    let nnz = col_ptr[n_cols];
    let mut ranges = Vec::with_capacity(n_threads);
    let mut prev = 0usize;
    for t in 1..n_threads {
        let target = (nnz * t) / n_threads;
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

/// Configuration options for iterative Ruiz `L_inf` equilibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuizOptions {
    /// Maximum number of Ruiz `L_inf` sweeps (default: `10`).
    pub max_iters: usize,
    /// Stop early when `max(|1 - row_max|, |1 - col_max|) <= tol` (default: `1e-2`).
    pub tol: f64,
    /// Minimum row/column infinity norm below which scaling is skipped (default: `1e-300`).
    pub zero_tol: f64,
    /// Round final scaling factors to nearest powers of two (default: `false`).
    pub power_of_two: bool,
}

impl Default for RuizOptions {
    fn default() -> Self {
        Self {
            max_iters: 10,
            tol: 1e-2,
            zero_tol: 1e-300,
            power_of_two: false,
        }
    }
}

/// Summary of diagonal presence, relative strength, and row/column norm spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagonalCheck {
    /// `true` iff every column `0..n` has a nonzero diagonal entry with
    /// `|a_{j,j}| >= diag_rel_tol * col_max[j]` and `|a_{j,j}| >= diag_rel_tol * row_max[j]`.
    pub strong_zero_free_diagonal: bool,
    /// Number of missing or zero diagonal entries.
    pub zero_diag_count: usize,
    /// Minimum of `|a_{j,j}| / max(row_max[j], col_max[j])` across all `j` (`0.0` if any empty/zero).
    pub min_diag_dominance: f64,
    /// Ratio `max_norm / min_norm` across active rows and columns (`1.0` for empty matrix).
    pub norm_spread: f64,
    /// `true` iff every active row and column norm is already within `[0.1, 10.0]` and `norm_spread <= 10.0`.
    pub already_well_scaled: bool,
}

/// Overflow-safe computation of `row_scale * val * col_scale`.
#[inline]
fn scale_entry(row_scale: f64, val: f64, col_scale: f64) -> f64 {
    if val == 0.0 {
        return 0.0;
    }
    let prod = (row_scale * val) * col_scale;
    if prod.is_finite() {
        return prod;
    }
    let alt = row_scale * (val * col_scale);
    if alt.is_finite() {
        return alt;
    }
    let log_mag = row_scale.ln() + val.abs().ln() + col_scale.ln();
    log_mag.clamp(-700.0, 700.0).exp().copysign(val)
}

/// Compute iterative Ruiz `L_inf` row and column scaling vectors `(row_scale, col_scale)` for `csc`
/// using default options (10 sweeps, tol `1e-2`).
pub fn ruiz_equilibrate(csc: &CscMatrix) -> (Vec<f64>, Vec<f64>) {
    ruiz_equilibrate_with_options(csc, RuizOptions::default())
}

/// Compute iterative Ruiz `L_inf` row and column scaling vectors `(row_scale, col_scale)` for `csc`
/// with explicit options.
pub fn ruiz_equilibrate_with_options(csc: &CscMatrix, opts: RuizOptions) -> (Vec<f64>, Vec<f64>) {
    let mut row_scale = vec![1.0_f64; csc.n_rows];
    let mut col_scale = vec![1.0_f64; csc.n_cols];
    ruiz_equilibrate_from(csc, &mut row_scale, &mut col_scale, opts);
    (row_scale, col_scale)
}

/// Refine existing `(row_scale, col_scale)` in place with iterative Ruiz `L_inf` sweeps without
/// materializing an intermediate scaled copy of `csc`.
///
/// Uses a branchless `vmaxsd` inner loop whenever scaling factors and matrix entries are in the
/// overflow/underflow-safe range `[1e-100, 1e100]`, and parallelizes column/row norm passes via
/// `std::thread::scope` when `nnz >= 2_000_000`.
///
/// Used directly by `ScalingMode::Mc64ThenRuiz` to refine MC64 dual scaling in O(k * nnz) time.
///
/// # Panics
/// Panics before updating the scales if the input is invalid or if the
/// scale slices do not match the row and column dimensions respectively.
pub fn ruiz_equilibrate_from(
    csc: &CscMatrix,
    row_scale: &mut [f64],
    col_scale: &mut [f64],
    opts: RuizOptions,
) {
    // A worker panicking on a bad row index would strand its peers at
    // the next barrier. Validate public input before creating the team.
    csc.validate().expect("invalid Ruiz input");
    ruiz_equilibrate_from_with_initial_norms(csc, row_scale, col_scale, None, opts, usize::MAX);
}

/// Internal Ruiz driver that optionally consumes precomputed Pass-0 `(row_max, col_max)` for
/// sweep 0 (saving a full O(nnz) scan in `ScalingMode::Auto`).
pub(crate) fn ruiz_equilibrate_from_with_initial_norms(
    csc: &CscMatrix,
    row_scale: &mut [f64],
    col_scale: &mut [f64],
    initial_norms: Option<(Vec<f64>, Vec<f64>)>,
    opts: RuizOptions,
    thread_limit: usize,
) {
    let m = csc.n_rows;
    let n = csc.n_cols;
    // Parallel workers form disjoint slices from these base pointers.
    assert_eq!(row_scale.len(), m, "Ruiz row scale length");
    assert_eq!(col_scale.len(), n, "Ruiz column scale length");
    if m == 0 || n == 0 || csc.values.is_empty() || opts.max_iters == 0 {
        return;
    }

    let eff_zero = opts.zero_tol.max(f64::MIN_POSITIVE);
    let col_ptr = &csc.col_ptr;
    let row_idx = &csc.row_idx;
    let values = &csc.values;
    let nnz = values.len();

    let (mut row_max, mut col_max, mut start_iter) = match initial_norms {
        Some((rm, cm)) => {
            assert_eq!(rm.len(), m);
            assert_eq!(cm.len(), n);
            // Apply Sweep 0 directly from precomputed norms without rescanning the matrix.
            let mut max_dev = 0.0_f64;
            for &v in &rm {
                if v >= eff_zero && v.is_finite() {
                    max_dev = fmax_fast(max_dev, (1.0 - v).abs());
                }
            }
            for &v in &cm {
                if v >= eff_zero && v.is_finite() {
                    max_dev = fmax_fast(max_dev, (1.0 - v).abs());
                }
            }
            if max_dev <= opts.tol {
                if opts.power_of_two {
                    for s in row_scale.iter_mut() {
                        *s = round_to_pow2(*s);
                    }
                    for s in col_scale.iter_mut() {
                        *s = round_to_pow2(*s);
                    }
                }
                return;
            }
            for i in 0..m {
                let v = rm[i];
                if v >= eff_zero && v.is_finite() {
                    row_scale[i] = (row_scale[i] / v.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                }
            }
            for j in 0..n {
                let v = cm[j];
                if v >= eff_zero && v.is_finite() {
                    col_scale[j] = (col_scale[j] / v.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                }
            }
            (rm, cm, 1usize)
        }
        None => (vec![0.0_f64; m], vec![0.0_f64; n], 0usize),
    };

    if start_iter >= opts.max_iters {
        if opts.power_of_two {
            for s in row_scale.iter_mut() {
                *s = round_to_pow2(*s);
            }
            for s in col_scale.iter_mut() {
                *s = round_to_pow2(*s);
            }
        }
        return;
    }

    // Track whether the unscaled matrix entries themselves stay in [FAST_SAFE_MIN, FAST_SAFE_MAX].
    // When true and scales stay in [FAST_SAFE_MIN, FAST_SAFE_MAX], `(rs[i] * |v|) * cj` cannot
    // overflow or underflow to zero, enabling the zero-branch `fmax_fast` inner loop.
    let mut a_safe = true;
    if start_iter == 1 {
        for &v in &row_max {
            if v > 0.0 && (v > FAST_SAFE_MAX || v < FAST_SAFE_MIN) {
                a_safe = false;
                break;
            }
        }
        if a_safe {
            for &v in &col_max {
                if v > 0.0 && (v > FAST_SAFE_MAX || v < FAST_SAFE_MIN) {
                    a_safe = false;
                    break;
                }
            }
        }
    } else {
        // Conservative check on first sweep: let sweep 0 validate entry magnitudes via `a_safe`.
        a_safe = false;
    }

    let n_threads = equil_num_threads(m, nnz, thread_limit);
    let col_ranges = if n_threads > 1 {
        partition_cols_by_nnz(col_ptr, n, n_threads)
    } else {
        Vec::new()
    };
    let use_par = col_ranges.len() > 1;

    if use_par {
        let n_chunks = col_ranges.len();
        let mut par_row_buf = vec![0.0_f64; n_chunks * m];
        let mut thread_max_dev = vec![0.0_f64; n_chunks];
        let barrier = Barrier::new(n_chunks);
        let par_a_safe = AtomicBool::new(if start_iter == 0 { true } else { a_safe });
        let par_scales_safe = AtomicBool::new(false);
        let par_check_a = AtomicBool::new(start_iter == 0 && !a_safe);

        let rs_ptr = SyncMutPtr(row_scale.as_mut_ptr());
        let cs_ptr = SyncMutPtr(col_scale.as_mut_ptr());
        let rm_ptr = SyncMutPtr(row_max.as_mut_ptr());
        let cm_ptr = SyncMutPtr(col_max.as_mut_ptr());
        let par_rm_ptr = SyncMutPtr(par_row_buf.as_mut_ptr());
        let dev_ptr = SyncMutPtr(thread_max_dev.as_mut_ptr());

        // A failed spawn unwinds the caller. Workers must not reach
        // the first barrier unless the whole team was created.
        let ready = Mutex::new(false);
        std::thread::scope(|scope| {
            let mut launch = ready.lock().unwrap();
            let ready = &ready;
            for (tid, &(c_start, c_end)) in col_ranges.iter().enumerate() {
                let r_start = (m * tid) / n_chunks;
                let r_end = (m * (tid + 1)) / n_chunks;
                let b = &barrier;
                let a_safe_flag = &par_a_safe;
                let scales_safe_flag = &par_scales_safe;
                let check_a_flag = &par_check_a;

                scope.spawn(move || {
                    if !ready.lock().is_ok_and(|started| *started) {
                        return;
                    }
                    let rs_p = rs_ptr.ptr();
                    let cs_p = cs_ptr.ptr();
                    let rm_p = rm_ptr.ptr();
                    let cm_p = cm_ptr.ptr();
                    let par_rm_p = par_rm_ptr.ptr();
                    let dev_p = dev_ptr.ptr();
                    for _iter in start_iter..opts.max_iters {
                        // Phase 0: Check whether scales + entries are in the overflow/underflow-safe range.
                        if tid == 0 {
                            let mut safe = !check_a_flag.load(Ordering::Relaxed)
                                && a_safe_flag.load(Ordering::Relaxed);
                            if safe {
                                // SAFETY: Barrier guarantees no concurrent writers to rs/cs.
                                let rs_ro = unsafe { std::slice::from_raw_parts(rs_p, m) };
                                let cs_ro = unsafe { std::slice::from_raw_parts(cs_p, n) };
                                for &s in rs_ro.iter().chain(cs_ro.iter()) {
                                    if s < FAST_SAFE_MIN || s > FAST_SAFE_MAX || !s.is_finite() {
                                        safe = false;
                                        break;
                                    }
                                }
                            }
                            scales_safe_flag.store(safe, Ordering::Relaxed);
                        }
                        b.wait();

                        let scales_safe = scales_safe_flag.load(Ordering::Relaxed);
                        let check_a = check_a_flag.load(Ordering::Relaxed);

                        // Phase 1: Disjoint column sweep into thread-local row_max and disjoint col_max.
                        // SAFETY: `rs_ro`/`cs_ro` are read-only in Phase 1; `cm_slice` and `rm_local`
                        // are disjoint per thread `tid`.
                        let (rs_ro, cs_ro, cm_slice, rm_local) = unsafe {
                            (
                                std::slice::from_raw_parts(rs_p, m),
                                std::slice::from_raw_parts(cs_p, n),
                                std::slice::from_raw_parts_mut(cm_p.add(c_start), c_end - c_start),
                                std::slice::from_raw_parts_mut(par_rm_p.add(tid * m), m),
                            )
                        };
                        rm_local.fill(0.0);
                        if scales_safe {
                            for (local_j, j) in (c_start..c_end).enumerate() {
                                let cj = cs_ro[j];
                                let mut cmax = 0.0_f64;
                                for k in col_ptr[j]..col_ptr[j + 1] {
                                    let i = row_idx[k];
                                    let a = (rs_ro[i] * values[k].abs()) * cj;
                                    cmax = fmax_fast(cmax, a);
                                    rm_local[i] = fmax_fast(rm_local[i], a);
                                }
                                cm_slice[local_j] = cmax;
                            }
                        } else {
                            let mut chunk_safe = true;
                            for (local_j, j) in (c_start..c_end).enumerate() {
                                let cj = cs_ro[j];
                                let mut cmax = 0.0_f64;
                                for k in col_ptr[j]..col_ptr[j + 1] {
                                    let i = row_idx[k];
                                    let av = values[k].abs();
                                    if check_a
                                        && av > 0.0
                                        && (av > FAST_SAFE_MAX || av < FAST_SAFE_MIN)
                                    {
                                        chunk_safe = false;
                                    }
                                    let a = scale_entry(rs_ro[i], av, cj);
                                    cmax = fmax_fast(cmax, a);
                                    rm_local[i] = fmax_fast(rm_local[i], a);
                                }
                                cm_slice[local_j] = cmax;
                            }
                            if check_a && !chunk_safe {
                                a_safe_flag.store(false, Ordering::Relaxed);
                            }
                        }
                        b.wait();

                        // Phase 2: Parallel row_max reduction + local convergence deviation.
                        // SAFETY: `par_rm_ro` and `cm_ro` are read-only in Phase 2; `rm_out` is
                        // disjoint `[r_start..r_end)` and `dev_p.add(tid)` is exclusive to `tid`.
                        let mut local_dev = 0.0_f64;
                        unsafe {
                            let par_rm_ro = std::slice::from_raw_parts(par_rm_p, n_chunks * m);
                            let rm_out =
                                std::slice::from_raw_parts_mut(rm_p.add(r_start), r_end - r_start);
                            for (off, i) in (r_start..r_end).enumerate() {
                                let mut mx = par_rm_ro[i];
                                for t in 1..n_chunks {
                                    mx = fmax_fast(mx, par_rm_ro[t * m + i]);
                                }
                                rm_out[off] = mx;
                                if mx >= eff_zero && mx.is_finite() {
                                    local_dev = fmax_fast(local_dev, (1.0 - mx).abs());
                                }
                            }
                            let cm_ro =
                                std::slice::from_raw_parts(cm_p.add(c_start), c_end - c_start);
                            for &cm in cm_ro {
                                if cm >= eff_zero && cm.is_finite() {
                                    local_dev = fmax_fast(local_dev, (1.0 - cm).abs());
                                }
                            }
                            *dev_p.add(tid) = local_dev;
                        }
                        if tid == 0 && check_a {
                            // If no thread cleared `a_safe_flag`, entries are verified safe.
                            check_a_flag.store(false, Ordering::Relaxed);
                        }
                        b.wait();

                        // Check global convergence across all threads.
                        let mut max_dev = 0.0_f64;
                        // SAFETY: All threads finished writing `thread_max_dev` before barrier.
                        let devs = unsafe { std::slice::from_raw_parts(dev_p, n_chunks) };
                        for &d in devs {
                            max_dev = fmax_fast(max_dev, d);
                        }
                        if max_dev <= opts.tol {
                            break;
                        }

                        // Phase 3: Parallel scale updates on disjoint `[r_start..r_end)` and `[c_start..c_end)`.
                        // SAFETY: Each thread writes exclusively to its own disjoint row/col slice.
                        unsafe {
                            let rs_mut =
                                std::slice::from_raw_parts_mut(rs_p.add(r_start), r_end - r_start);
                            let rm_ro =
                                std::slice::from_raw_parts(rm_p.add(r_start), r_end - r_start);
                            for off in 0..rs_mut.len() {
                                let rm = rm_ro[off];
                                if rm >= eff_zero && rm.is_finite() {
                                    rs_mut[off] =
                                        (rs_mut[off] / rm.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                                }
                            }
                            let cs_mut =
                                std::slice::from_raw_parts_mut(cs_p.add(c_start), c_end - c_start);
                            let cm_ro =
                                std::slice::from_raw_parts(cm_p.add(c_start), c_end - c_start);
                            for off in 0..cs_mut.len() {
                                let cm = cm_ro[off];
                                if cm >= eff_zero && cm.is_finite() {
                                    cs_mut[off] =
                                        (cs_mut[off] / cm.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                                }
                            }
                        }
                        b.wait();
                    }
                });
            }
            *launch = true;
        });
    } else {
        for _iter in start_iter..opts.max_iters {
            let mut scales_safe = a_safe;
            if scales_safe {
                for &s in row_scale.iter().chain(col_scale.iter()) {
                    if s < FAST_SAFE_MIN || s > FAST_SAFE_MAX || !s.is_finite() {
                        scales_safe = false;
                        break;
                    }
                }
            }

            row_max.fill(0.0);
            if scales_safe {
                for j in 0..n {
                    let cj = col_scale[j];
                    let mut cmax = 0.0_f64;
                    for k in col_ptr[j]..col_ptr[j + 1] {
                        let i = row_idx[k];
                        let a = (row_scale[i] * values[k].abs()) * cj;
                        cmax = fmax_fast(cmax, a);
                        row_max[i] = fmax_fast(row_max[i], a);
                    }
                    col_max[j] = cmax;
                }
            } else {
                let mut local_a_safe = true;
                for j in 0..n {
                    let cj = col_scale[j];
                    let mut cmax = 0.0_f64;
                    for k in col_ptr[j]..col_ptr[j + 1] {
                        let i = row_idx[k];
                        let av = values[k].abs();
                        if av > 0.0 && (av > FAST_SAFE_MAX || av < FAST_SAFE_MIN) {
                            local_a_safe = false;
                        }
                        let a = scale_entry(row_scale[i], av, cj);
                        cmax = fmax_fast(cmax, a);
                        row_max[i] = fmax_fast(row_max[i], a);
                    }
                    col_max[j] = cmax;
                }
                if start_iter == 0 {
                    a_safe = local_a_safe;
                    start_iter = 1;
                }
            }

            let mut max_dev = 0.0_f64;
            for &rm in &row_max {
                if rm >= eff_zero && rm.is_finite() {
                    max_dev = fmax_fast(max_dev, (1.0 - rm).abs());
                }
            }
            for &cm in &col_max {
                if cm >= eff_zero && cm.is_finite() {
                    max_dev = fmax_fast(max_dev, (1.0 - cm).abs());
                }
            }

            if max_dev <= opts.tol {
                break;
            }

            for i in 0..m {
                let rm = row_max[i];
                if rm >= eff_zero && rm.is_finite() {
                    row_scale[i] = (row_scale[i] / rm.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                }
            }
            for j in 0..n {
                let cm = col_max[j];
                if cm >= eff_zero && cm.is_finite() {
                    col_scale[j] = (col_scale[j] / cm.sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                }
            }
        }
    }

    if opts.power_of_two {
        for s in row_scale.iter_mut() {
            *s = round_to_pow2(*s);
        }
        for s in col_scale.iter_mut() {
            *s = round_to_pow2(*s);
        }
    }
}

/// Apply diagonal row and column scaling `B = D_r * A * D_c`, returning a new `CscMatrix`.
pub fn apply_scaling(
    csc: &CscMatrix,
    row_scale: &[f64],
    col_scale: &[f64],
) -> Result<CscMatrix, LuError> {
    let mut out_vals = vec![0.0_f64; csc.values.len()];
    apply_scaling_values(csc, row_scale, col_scale, &mut out_vals)?;
    Ok(CscMatrix {
        n_rows: csc.n_rows,
        n_cols: csc.n_cols,
        col_ptr: csc.col_ptr.clone(),
        row_idx: csc.row_idx.clone(),
        values: out_vals,
    })
}

/// Write scaled values `(D_r * A * D_c).values` into preallocated `out_values` (zero-alloc helper
/// for numeric `refactor_values()`).
pub fn apply_scaling_values(
    csc: &CscMatrix,
    row_scale: &[f64],
    col_scale: &[f64],
    out_values: &mut [f64],
) -> Result<(), LuError> {
    if row_scale.len() != csc.n_rows {
        return Err(LuError::DimensionMismatch(format!(
            "row_scale.len() = {} != n_rows = {}",
            row_scale.len(),
            csc.n_rows
        )));
    }
    if col_scale.len() != csc.n_cols {
        return Err(LuError::DimensionMismatch(format!(
            "col_scale.len() = {} != n_cols = {}",
            col_scale.len(),
            csc.n_cols
        )));
    }
    if out_values.len() != csc.values.len() {
        return Err(LuError::DimensionMismatch(format!(
            "out_values.len() = {} != nnz = {}",
            out_values.len(),
            csc.values.len()
        )));
    }

    let col_ptr = &csc.col_ptr;
    let row_idx = &csc.row_idx;
    let values = &csc.values;

    for j in 0..csc.n_cols {
        let cj = col_scale[j];
        for k in col_ptr[j]..col_ptr[j + 1] {
            let i = row_idx[k];
            out_values[k] = scale_entry(row_scale[i], values[k], cj);
        }
    }
    Ok(())
}

/// Scale `csc.values` in place by `D_r * A * D_c`.
pub fn apply_scaling_in_place(
    csc: &mut CscMatrix,
    row_scale: &[f64],
    col_scale: &[f64],
) -> Result<(), LuError> {
    if row_scale.len() != csc.n_rows {
        return Err(LuError::DimensionMismatch(format!(
            "row_scale.len() = {} != n_rows = {}",
            row_scale.len(),
            csc.n_rows
        )));
    }
    if col_scale.len() != csc.n_cols {
        return Err(LuError::DimensionMismatch(format!(
            "col_scale.len() = {} != n_cols = {}",
            col_scale.len(),
            csc.n_cols
        )));
    }

    for j in 0..csc.n_cols {
        let cj = col_scale[j];
        for k in csc.col_ptr[j]..csc.col_ptr[j + 1] {
            let i = csc.row_idx[k];
            csc.values[k] = scale_entry(row_scale[i], csc.values[k], cj);
        }
    }
    Ok(())
}

/// Fast single-pass O(nnz) analysis of diagonal strength and row/column norm balance.
///
/// Returns `strong_zero_free_diagonal = true` ONLY when every diagonal entry `(j, j)` is strictly
/// nonzero and satisfies `|a_{j,j}| >= diag_rel_tol * max(row_max[j], col_max[j])`.
pub fn analyze_diagonal_strength(csc: &CscMatrix, diag_rel_tol: f64) -> DiagonalCheck {
    analyze_diagonal_strength_with_norms(csc, diag_rel_tol, usize::MAX).0
}

/// Internal diagonal-strength pass returning `(check, row_max, col_max)` so `ScalingMode::Auto`
/// reuses the already-computed norms directly as Sweep 0 of Ruiz equilibration.
fn analyze_diagonal_strength_with_norms(
    csc: &CscMatrix,
    diag_rel_tol: f64,
    thread_limit: usize,
) -> (DiagonalCheck, Vec<f64>, Vec<f64>) {
    if !csc.is_square() || csc.n_cols == 0 {
        return (
            DiagonalCheck {
                strong_zero_free_diagonal: csc.is_square() && csc.n_cols == 0,
                zero_diag_count: 0,
                min_diag_dominance: 1.0,
                norm_spread: 1.0,
                already_well_scaled: true,
            },
            Vec::new(),
            Vec::new(),
        );
    }

    let n = csc.n_cols;
    let col_ptr = &csc.col_ptr;
    let row_idx = &csc.row_idx;
    let values = &csc.values;
    let nnz = values.len();

    let mut diag_abs = vec![0.0_f64; n];
    let mut row_max = vec![0.0_f64; n];
    let mut col_max = vec![0.0_f64; n];

    let n_threads = if nnz >= 4_000_000 {
        equil_num_threads(n, nnz, thread_limit)
    } else {
        1
    };
    if n_threads > 1 {
        let col_ranges = partition_cols_by_nnz(col_ptr, n, n_threads);
        if col_ranges.len() > 1 {
            let mut par_rm = vec![0.0_f64; col_ranges.len() * n];
            std::thread::scope(|scope| {
                let mut rem_cm = col_max.as_mut_slice();
                let mut rem_da = diag_abs.as_mut_slice();
                let mut rem_rm = par_rm.as_mut_slice();
                for &(c_start, c_end) in &col_ranges {
                    let len = c_end - c_start;
                    let (cm_chunk, rest_cm) = rem_cm.split_at_mut(len);
                    rem_cm = rest_cm;
                    let (da_chunk, rest_da) = rem_da.split_at_mut(len);
                    rem_da = rest_da;
                    let (rm_chunk, rest_rm) = rem_rm.split_at_mut(n);
                    rem_rm = rest_rm;
                    scope.spawn(move || {
                        for (local_j, j) in (c_start..c_end).enumerate() {
                            let mut cmax = 0.0_f64;
                            let mut d = 0.0_f64;
                            for k in col_ptr[j]..col_ptr[j + 1] {
                                let i = row_idx[k];
                                let a = values[k].abs();
                                cmax = fmax_fast(cmax, a);
                                rm_chunk[i] = fmax_fast(rm_chunk[i], a);
                                if i == j {
                                    d = a;
                                }
                            }
                            cm_chunk[local_j] = cmax;
                            da_chunk[local_j] = d;
                        }
                    });
                }
            });
            row_max.copy_from_slice(&par_rm[..n]);
            for t in 1..col_ranges.len() {
                let src = &par_rm[t * n..(t + 1) * n];
                for i in 0..n {
                    row_max[i] = fmax_fast(row_max[i], src[i]);
                }
            }
        } else {
            for j in 0..n {
                let mut cmax = 0.0_f64;
                for k in col_ptr[j]..col_ptr[j + 1] {
                    let i = row_idx[k];
                    let a = values[k].abs();
                    cmax = fmax_fast(cmax, a);
                    row_max[i] = fmax_fast(row_max[i], a);
                    if i == j {
                        diag_abs[j] = a;
                    }
                }
                col_max[j] = cmax;
            }
        }
    } else {
        for j in 0..n {
            let mut cmax = 0.0_f64;
            for k in col_ptr[j]..col_ptr[j + 1] {
                let i = row_idx[k];
                let a = values[k].abs();
                cmax = fmax_fast(cmax, a);
                row_max[i] = fmax_fast(row_max[i], a);
                if i == j {
                    diag_abs[j] = a;
                }
            }
            col_max[j] = cmax;
        }
    }

    let mut zero_diag_count = 0usize;
    let mut min_diag_dom = f64::INFINITY;
    let mut min_norm = f64::INFINITY;
    let mut max_norm = 0.0_f64;

    for j in 0..n {
        let rm = row_max[j];
        let cm = col_max[j];
        let d = diag_abs[j];
        if d < f64::MIN_POSITIVE || !d.is_finite() {
            zero_diag_count += 1;
            min_diag_dom = 0.0;
        } else {
            let denom = fmax_fast(rm, cm);
            if denom > 0.0 && denom.is_finite() {
                let dom = d / denom;
                if dom < min_diag_dom {
                    min_diag_dom = dom;
                }
            }
        }

        if rm >= f64::MIN_POSITIVE && rm.is_finite() {
            min_norm = min_norm.min(rm);
            max_norm = fmax_fast(max_norm, rm);
        }
        if cm >= f64::MIN_POSITIVE && cm.is_finite() {
            min_norm = min_norm.min(cm);
            max_norm = fmax_fast(max_norm, cm);
        }
    }

    let norm_spread = if min_norm.is_finite() && min_norm > 0.0 {
        max_norm / min_norm
    } else {
        f64::INFINITY
    };

    let strong_zero_free_diagonal = zero_diag_count == 0
        && min_diag_dom.is_finite()
        && min_diag_dom >= diag_rel_tol
        && max_norm > 0.0;

    let already_well_scaled =
        strong_zero_free_diagonal && norm_spread <= 10.0 && min_norm >= 0.1 && max_norm <= 10.0;

    let check = DiagonalCheck {
        strong_zero_free_diagonal,
        zero_diag_count,
        min_diag_dominance: if min_diag_dom.is_finite() {
            min_diag_dom
        } else {
            0.0
        },
        norm_spread,
        already_well_scaled,
    };
    (check, row_max, col_max)
}

/// Fast check returning `true` when `csc` already has a strong zero-free diagonal (`|a_{j,j}| >=
/// diag_rel_tol * max(row_max[j], col_max[j])` for all `j`), allowing `ScalingMode::Auto` to skip
/// MC64 matching without sacrificing numerical robustness.
pub fn has_strong_zero_free_diagonal(csc: &CscMatrix, diag_rel_tol: f64) -> bool {
    analyze_diagonal_strength(csc, diag_rel_tol).strong_zero_free_diagonal
}

/// Normalize every row by its largest entry, then every column by its
/// largest row-scaled entry. Each row already has a unit entry, so the
/// second pass preserves the row maxima. This gives a cheap certificate
/// for the identity matching when every scaled diagonal passes the same
/// relative test as the unscaled diagonal. Reject extreme reciprocal
/// scales and let the usual exponent-safe paths handle them.
fn equilibrated_diagonal(csc: &CscMatrix, row_max: &[f64]) -> Option<MatchingResult> {
    let n = csc.n_cols;
    let mut row_scale = Vec::with_capacity(n);
    for &m in row_max {
        if !(FAST_SAFE_MIN..=FAST_SAFE_MAX).contains(&m) {
            return None;
        }
        row_scale.push(m.recip());
    }
    let mut col_scale = Vec::with_capacity(n);
    for j in 0..n {
        let mut d = 0.;
        let mut m = 0.;
        for p in csc.col_ptr[j]..csc.col_ptr[j + 1] {
            let i = csc.row_idx[p];
            let f = csc.values[p].abs() * row_scale[i];
            m = fmax_fast(m, f);
            if i == j {
                d = f;
            }
        }
        if !(FAST_SAFE_MIN..=FAST_SAFE_MAX).contains(&m) || d < DEFAULT_DIAG_REL_TOL * m {
            return None;
        }
        col_scale.push(m.recip());
    }
    super::mc64::center_scales(&mut row_scale, &mut col_scale);
    let id: Vec<usize> = (0..n).collect();
    Some(MatchingResult {
        structural_rank: n,
        col_to_row: id.clone(),
        row_to_col: id,
        row_scale,
        col_scale,
    })
}

/// Unified preprocessing entry point for `LuSolver::analyze`, dispatching on [`ScalingMode`].
pub fn preprocess_matrix(csc: &CscMatrix, mode: ScalingMode) -> Result<MatchingResult, LuError> {
    let mut ws = Mc64Workspace::new();
    preprocess_matrix_with_workspace(csc, mode, &mut ws)
}

/// Unified preprocessing entry point reusing an [`Mc64Workspace`].
pub fn preprocess_matrix_with_workspace(
    csc: &CscMatrix,
    mode: ScalingMode,
    ws: &mut Mc64Workspace,
) -> Result<MatchingResult, LuError> {
    csc.validate()?;
    preprocess_limited(csc, mode, ws, None, usize::MAX)
}

/// Internal pool-aware preprocessing entry point threading `pool` into MC64 (including
/// `ScalingMode::Auto` fallbacks).
pub(crate) fn preprocess_matrix_with_workspace_and_pool(
    csc: &CscMatrix,
    mode: ScalingMode,
    ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
) -> Result<MatchingResult, LuError> {
    // A block being analyzed inside an outer DAG task has no inner pool.
    // It must not start a separate team for equilibration.
    preprocess_limited(csc, mode, ws, pool, pool.map_or(1, DagPool::num_threads))
}

fn preprocess_limited(
    csc: &CscMatrix,
    mode: ScalingMode,
    ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
    thread_limit: usize,
) -> Result<MatchingResult, LuError> {
    if !csc.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "preprocessing requires a square matrix, got {}x{}",
            csc.n_rows, csc.n_cols
        )));
    }
    let n = csc.n_cols;
    if n == 0 {
        return Ok(MatchingResult::identity(0));
    }

    match mode {
        ScalingMode::None => Ok(MatchingResult::identity(n)),
        ScalingMode::Ruiz => {
            let mut row_scale = vec![1.; n];
            let mut col_scale = vec![1.; n];
            ruiz_equilibrate_from_with_initial_norms(
                csc,
                &mut row_scale,
                &mut col_scale,
                None,
                RuizOptions::default(),
                thread_limit,
            );
            let id: Vec<usize> = (0..n).collect();
            Ok(MatchingResult {
                col_to_row: id.clone(),
                row_to_col: id,
                structural_rank: n,
                row_scale,
                col_scale,
            })
        }
        ScalingMode::Mc64 => {
            mc64_match_and_scale_with_workspace_and_pool(csc, Mc64Options::default(), ws, pool)
        }
        ScalingMode::Mc64ThenRuiz => {
            let mut res = mc64_match_and_scale_with_workspace_and_pool(
                csc,
                Mc64Options::default(),
                ws,
                pool,
            )?;
            ruiz_equilibrate_from_with_initial_norms(
                csc,
                &mut res.row_scale,
                &mut res.col_scale,
                None,
                RuizOptions::default(),
                thread_limit,
            );
            Ok(res)
        }
        ScalingMode::Auto => {
            let probe = diagonal_probe(csc, ws, thread_limit);
            finish_auto(csc, ws, pool, thread_limit, probe)
        }
    }
}

// This part is independent of the structural matching and SCC search.
// It never starts full MC64 or Ruiz sweeps, even on a failed certificate.
pub(crate) enum DiagonalProbe {
    Matched(MatchingResult),
    Norms(DiagonalCheck, Vec<f64>, Vec<f64>),
}

pub(crate) fn diagonal_probe(
    csc: &CscMatrix,
    ws: &mut Mc64Workspace,
    thread_limit: usize,
) -> DiagonalProbe {
    let n = csc.n_cols;
    let (check, row_max, col_max) =
        analyze_diagonal_strength_with_norms(csc, DEFAULT_DIAG_REL_TOL, thread_limit);
    if n >= 8192
        && (1..=n / 8).contains(&check.zero_diag_count)
        && csc.nnz() <= n.saturating_mul(12)
        && let Some(result) = super::mc64::match_near_diagonal(csc, &col_max, ws)
    {
        return DiagonalProbe::Matched(result);
    }
    if check.already_well_scaled {
        return DiagonalProbe::Matched(MatchingResult::identity(n));
    }
    if !check.strong_zero_free_diagonal && check.zero_diag_count == 0 && check.norm_spread > 1e2 {
        // Preserve the opportunity for congruence scaling on symmetric
        // inputs. A one-sided row sweep can break D_r ~= D_c.
        let paired = row_max
            .iter()
            .zip(&col_max)
            .all(|(&x, &y)| (x - y).abs() <= 1e-8 * x.min(y));
        if !paired && let Some(result) = equilibrated_diagonal(csc, &row_max) {
            return DiagonalProbe::Matched(result);
        }
    }
    DiagonalProbe::Norms(check, row_max, col_max)
}

pub(crate) fn finish_auto(
    csc: &CscMatrix,
    ws: &mut Mc64Workspace,
    pool: Option<&DagPool>,
    thread_limit: usize,
    probe: DiagonalProbe,
) -> Result<MatchingResult, LuError> {
    let n = csc.n_cols;
    let (check, row_max, col_max) = match probe {
        DiagonalProbe::Matched(m) => return Ok(m),
        DiagonalProbe::Norms(check, row_max, col_max) => (check, row_max, col_max),
    };
    if check.strong_zero_free_diagonal {
        let mut row_scale = vec![1.0_f64; n];
        let mut col_scale = vec![1.0_f64; n];
        let max_iters = if check.norm_spread > 1e6 {
            10
        } else {
            AUTO_RUIZ_MAX_ITERS
        };
        ruiz_equilibrate_from_with_initial_norms(
            csc,
            &mut row_scale,
            &mut col_scale,
            Some((row_max, col_max)),
            RuizOptions {
                max_iters,
                tol: if check.norm_spread > 1e6 {
                    1e-2
                } else {
                    AUTO_RUIZ_TOL
                },
                ..RuizOptions::default()
            },
            thread_limit,
        );
        let id: Vec<usize> = (0..n).collect();
        Ok(MatchingResult {
            col_to_row: id.clone(),
            row_to_col: id,
            structural_rank: n,
            row_scale,
            col_scale,
        })
    } else if check.zero_diag_count == 0 && check.norm_spread > 1e2 {
        // Badly scaled zero-free-diagonal matrices (e.g. TCAD & circuit Jacobians like
        // dc1, trans4, 2D_27628_bjtcai, 3D_28984_Tetra, 2D_54019_highK) often become
        // strongly diagonally dominant after fast O(nnz) Ruiz equilibration, avoiding
        // expensive MC64 while matrices with genuinely weak post-Ruiz diagonals
        // (e.g. mosfet2, e40r0100) still route to full MC64.
        let mut row_scale = vec![1.0_f64; n];
        let mut col_scale = vec![1.0_f64; n];
        let max_iters = 6;
        ruiz_equilibrate_from_with_initial_norms(
            csc,
            &mut row_scale,
            &mut col_scale,
            Some((row_max, col_max)),
            RuizOptions {
                max_iters,
                tol: 1e-2,
                ..RuizOptions::default()
            },
            thread_limit,
        );
        let mut s_rmax = vec![0.0_f64; n];
        let mut s_cmax = vec![0.0_f64; n];
        let mut s_diag = vec![0.0_f64; n];
        for j in 0..n {
            let cj = col_scale[j];
            let mut cmax = 0.0_f64;
            let mut d = 0.0_f64;
            for k in csc.col_ptr[j]..csc.col_ptr[j + 1] {
                let i = csc.row_idx[k];
                let a = scale_entry(row_scale[i], csc.values[k], cj).abs();
                cmax = fmax_fast(cmax, a);
                s_rmax[i] = fmax_fast(s_rmax[i], a);
                if i == j {
                    d = a;
                }
            }
            s_cmax[j] = cmax;
            s_diag[j] = d;
        }
        let mut min_dom = f64::INFINITY;
        let mut strong_cnt = 0usize;
        for j in 0..n {
            let denom = fmax_fast(s_rmax[j], s_cmax[j]);
            if s_diag[j] < f64::MIN_POSITIVE
                || !s_diag[j].is_finite()
                || denom <= 0.0
                || !denom.is_finite()
            {
                min_dom = 0.0;
                break;
            }
            let dom = s_diag[j] / denom;
            if dom < min_dom {
                min_dom = dom;
            }
            if dom >= DEFAULT_DIAG_REL_TOL {
                strong_cnt += 1;
            }
        }
        if min_dom.is_finite()
            && min_dom >= 1e-8
            && strong_cnt.saturating_mul(100) >= n.saturating_mul(85)
        {
            let id: Vec<usize> = (0..n).collect();
            Ok(MatchingResult {
                col_to_row: id.clone(),
                row_to_col: id,
                structural_rank: n,
                row_scale,
                col_scale,
            })
        } else if check.norm_spread > 1e18 {
            // MC64 would immediately warm-start on this spread.
            // Preserve its ordinary cold start on moderate systems.
            super::mc64::match_after_ruiz(csc, ws, pool, &row_scale, &col_scale)
        } else {
            mc64_match_and_scale_with_workspace_and_pool(csc, Mc64Options::default(), ws, pool)
        }
    } else {
        mc64_match_and_scale_with_workspace_and_pool(csc, Mc64Options::default(), ws, pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    fn row_col_max_norms(csc: &CscMatrix) -> (Vec<f64>, Vec<f64>) {
        let mut rmax = vec![0.0_f64; csc.n_rows];
        let mut cmax = vec![0.0_f64; csc.n_cols];
        for j in 0..csc.n_cols {
            for k in csc.col_ptr[j]..csc.col_ptr[j + 1] {
                let a = csc.values[k].abs();
                let i = csc.row_idx[k];
                if a > rmax[i] {
                    rmax[i] = a;
                }
                if a > cmax[j] {
                    cmax[j] = a;
                }
            }
        }
        (rmax, cmax)
    }

    #[test]
    fn auto_keeps_congruence_scaling_when_an_unscaled_diagonal_is_weak() {
        for edge in [1., 1. + 8. * f64::EPSILON] {
            let a = CscMatrix {
                n_rows: 2,
                n_cols: 2,
                col_ptr: vec![0, 2, 4],
                row_idx: vec![0, 1, 0, 1],
                values: vec![0.01, edge, 1., 1e4],
            };
            let pre = preprocess_matrix(&a, ScalingMode::Auto).unwrap();
            assert!(
                pre.row_scale
                    .iter()
                    .zip(&pre.col_scale)
                    .all(|(&x, &y)| (x - y).abs() <= 1e-12 * x.min(y))
            );
            let scaled = apply_scaling(&a, &pre.row_scale, &pre.col_scale).unwrap();
            assert!(has_strong_zero_free_diagonal(&scaled, DEFAULT_DIAG_REL_TOL));
        }
    }

    #[test]
    fn row_then_column_certificate_requires_every_scaled_diagonal() {
        let mut a = CscMatrix {
            n_rows: 3,
            n_cols: 3,
            col_ptr: vec![0, 2, 4, 6],
            row_idx: vec![0, 1, 1, 2, 0, 2],
            values: vec![1e-12, 1., 1e12, 0.5, 1e-10, 1.],
        };
        let (r, _) = row_col_max_norms(&a);
        let matching = equilibrated_diagonal(&a, &r).unwrap();
        let scaled = apply_scaling(&a, &matching.row_scale, &matching.col_scale).unwrap();
        let (r, c) = row_col_max_norms(&scaled);
        assert!(r.iter().chain(&c).all(|m| (m - 1.).abs() < 1e-14));
        assert!(has_strong_zero_free_diagonal(&scaled, DEFAULT_DIAG_REL_TOL));
        a.values[0] = 1e-25;
        let (r, _) = row_col_max_norms(&a);
        assert!(equilibrated_diagonal(&a, &r).is_none());
        a.values[0] = 0.;
        assert!(equilibrated_diagonal(&a, &r).is_none());
        a.values[0] = 1e250;
        let (r, _) = row_col_max_norms(&a);
        assert!(equilibrated_diagonal(&a, &r).is_none());
    }

    #[test]
    fn ruiz_equilibrates_extreme_ill_scaled_matrix() {
        let n = 128;
        let mut t = TripletMatrix::new(n, n);
        for j in 0..n {
            let cs = 10.0_f64.powf(-15.0 + 30.0 * (j as f64) / (n as f64));
            for d in [0usize, 1, 7] {
                let i = (j + d) % n;
                let rs = 10.0_f64.powf(12.0 - 24.0 * (i as f64) / (n as f64));
                t.push(i, j, rs * cs * (1.0 + 0.3 * d as f64));
            }
        }
        let m = t.to_csc().unwrap();
        let (dr, dc) = ruiz_equilibrate_with_options(
            &m,
            RuizOptions {
                max_iters: 15,
                tol: 1e-4,
                ..RuizOptions::default()
            },
        );
        let scaled = apply_scaling(&m, &dr, &dc).unwrap();
        let (rmax, cmax) = row_col_max_norms(&scaled);
        for i in 0..n {
            assert!(
                (rmax[i] - 1.0).abs() < 1e-3,
                "row {i} max norm not converged: {}",
                rmax[i]
            );
            assert!(
                (cmax[i] - 1.0).abs() < 1e-3,
                "col {i} max norm not converged: {}",
                cmax[i]
            );
        }
    }

    #[test]
    fn auto_skips_mc64_on_strong_diagonal_never_on_zero_or_weak() {
        // 1. Well-scaled 1D Laplacian: strong zero-free diagonal + already well scaled.
        let n = 50;
        let mut t = TripletMatrix::new(n, n);
        for i in 0..n {
            t.push(i, i, 2.0);
            if i + 1 < n {
                t.push(i + 1, i, -1.0);
                t.push(i, i + 1, -1.0);
            }
        }
        let lap = t.to_csc().unwrap();
        let chk = analyze_diagonal_strength(&lap, DEFAULT_DIAG_REL_TOL);
        assert!(chk.strong_zero_free_diagonal);
        assert!(chk.already_well_scaled);
        let res = preprocess_matrix(&lap, ScalingMode::Auto).unwrap();
        assert_eq!(res.col_to_row, (0..n).collect::<Vec<_>>());
        assert!(res.row_scale.iter().all(|&s| s == 1.0));
        assert!(res.col_scale.iter().all(|&s| s == 1.0));

        // 2. Single zero on diagonal: MUST NOT skip MC64!
        let mut t_zero = TripletMatrix::new(n, n);
        for i in 0..n {
            if i != 17 {
                t_zero.push(i, i, 2.0);
            }
            if i + 1 < n {
                t_zero.push(i + 1, i, -1.0);
                t_zero.push(i, i + 1, -1.0);
            }
        }
        let m_zero = t_zero.to_csc().unwrap();
        assert!(!has_strong_zero_free_diagonal(
            &m_zero,
            DEFAULT_DIAG_REL_TOL
        ));
        let res_z = preprocess_matrix(&m_zero, ScalingMode::Auto).unwrap();
        assert_eq!(res_z.structural_rank, n);
        // Row 17 cannot be matched to col 17 because (17, 17) is zero!
        assert_ne!(res_z.col_to_row[17], 17);

        // 3. Weak diagonal (high-Peclet convection): MUST NOT skip MC64!
        let mut t_weak = TripletMatrix::new(n, n);
        for i in 0..n {
            t_weak.push(i, i, 1e-3);
            t_weak.push((i + 1) % n, i, 100.0);
        }
        let m_weak = t_weak.to_csc().unwrap();
        assert!(!has_strong_zero_free_diagonal(
            &m_weak,
            DEFAULT_DIAG_REL_TOL
        ));
        let res_w = preprocess_matrix(&m_weak, ScalingMode::Auto).unwrap();
        assert_eq!(res_w.structural_rank, n);
        assert_eq!(res_w.col_to_row[0], 1);
    }

    #[test]
    fn mc64_then_ruiz_and_apply_scaling_helpers() {
        let n = 40;
        let mut t = TripletMatrix::new(n, n);
        for j in 0..n {
            let r = (j + 5) % n;
            let s = 10.0_f64.powf(-10.0 + 0.5 * j as f64);
            t.push(r, j, 3.0 * s);
            t.push((j + 11) % n, j, -0.5 * s);
        }
        let m = t.to_csc().unwrap();
        let res = preprocess_matrix(&m, ScalingMode::Mc64ThenRuiz).unwrap();
        assert_eq!(res.structural_rank, n);

        let scaled = apply_scaling(&m, &res.row_scale, &res.col_scale).unwrap();
        let mut vals = vec![0.0; m.nnz()];
        apply_scaling_values(&m, &res.row_scale, &res.col_scale, &mut vals).unwrap();
        assert_eq!(scaled.values, vals);

        let mut in_place = m.clone();
        apply_scaling_in_place(&mut in_place, &res.row_scale, &res.col_scale).unwrap();
        assert_eq!(in_place.values, scaled.values);

        let (rmax, cmax) = row_col_max_norms(&scaled);
        for i in 0..n {
            assert!((rmax[i] - 1.0).abs() < 1e-2);
            assert!((cmax[i] - 1.0).abs() < 1e-2);
        }
    }

    #[test]
    fn public_ruiz_checks_shape_and_structure_before_writing() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let m = CscMatrix::new(2, 3, vec![0, 1, 1, 2], vec![0, 1], vec![4., 9.]).unwrap();
        let check = |m: &CscMatrix, nr: usize, nc: usize| {
            let mut rows = vec![1.; nr];
            let mut cols = vec![1.; nc];
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    ruiz_equilibrate_from(m, &mut rows, &mut cols, RuizOptions::default());
                }))
                .is_err()
            );
            assert_eq!(rows, vec![1.; nr]);
            assert_eq!(cols, vec![1.; nc]);
        };
        check(&m, 1, 3);
        check(&m, 2, 2);
        let mut bad = m.clone();
        bad.row_idx[1] = bad.n_rows;
        check(&bad, 2, 3);
        bad.n_cols = 2;
        bad.col_ptr = vec![0, 1, 2];
        assert!(preprocess_matrix(&bad, ScalingMode::Ruiz).is_err());
        let (r, c) = ruiz_equilibrate(&m);
        assert_eq!(r, vec![0.5, 1. / 3.]);
        assert_eq!(c, vec![0.5, 1., 1. / 3.]);
    }

    #[test]
    fn ruiz_parallel_matches_serial_bit_identically() {
        // Exercise the parallel path above its actual threshold.
        let n = PAR_NNZ_THRESHOLD.div_ceil(26);
        let deg = 26usize;
        let nnz = n * deg;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        col_ptr.push(0);
        for j in 0..n {
            let cs = 10.0_f64.powf(-8.0 + 16.0 * (j as f64) / (n as f64));
            let mut rows = [0usize; 26];
            for d in 0..deg {
                rows[d] = (j + d * 37) % n;
            }
            rows.sort_unstable();
            for (idx, &r) in rows.iter().enumerate() {
                let rs = 10.0_f64.powf(6.0 - 12.0 * (r as f64) / (n as f64));
                row_idx.push(r);
                let v = rs
                    * cs
                    * (if r == j {
                        4.0
                    } else {
                        0.25 + 0.05 * idx as f64
                    });
                values.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        let m = CscMatrix::new(n, n, col_ptr, row_idx, values).unwrap();
        let opts = RuizOptions {
            max_iters: 6,
            tol: 1e-3,
            ..RuizOptions::default()
        };

        // Compare a two-worker call with a one-worker call and an
        // independent serial sweep. The surrounding host may cap threads.
        let run = |limit| {
            let mut dr = vec![1.; n];
            let mut dc = vec![1.; n];
            ruiz_equilibrate_from_with_initial_norms(&m, &mut dr, &mut dc, None, opts, limit);
            (dr, dc)
        };
        let (dr_par, dc_par) = run(2);
        let (dr_one, dc_one) = run(1);
        assert_eq!(dr_par, dr_one);
        assert_eq!(dc_par, dc_one);

        let mut dr_ser = vec![1.0_f64; n];
        let mut dc_ser = vec![1.0_f64; n];
        let mut rmax = vec![0.0_f64; n];
        let mut cmax = vec![0.0_f64; n];
        for _ in 0..opts.max_iters {
            rmax.fill(0.0);
            for j in 0..n {
                let cj = dc_ser[j];
                let mut cm = 0.0_f64;
                for k in m.col_ptr[j]..m.col_ptr[j + 1] {
                    let i = m.row_idx[k];
                    let a = scale_entry(dr_ser[i], m.values[k].abs(), cj);
                    cm = fmax_fast(cm, a);
                    rmax[i] = fmax_fast(rmax[i], a);
                }
                cmax[j] = cm;
            }
            let max_dev = rmax
                .iter()
                .chain(cmax.iter())
                .map(|&v| (1.0 - v).abs())
                .fold(0.0_f64, fmax_fast);
            if max_dev <= opts.tol {
                break;
            }
            for i in 0..n {
                dr_ser[i] = (dr_ser[i] / rmax[i].sqrt()).clamp(MIN_SCALE, MAX_SCALE);
                dc_ser[i] = (dc_ser[i] / cmax[i].sqrt()).clamp(MIN_SCALE, MAX_SCALE);
            }
        }

        assert_eq!(dr_par, dr_ser, "parallel row_scale differs from serial");
        assert_eq!(dc_par, dc_ser, "parallel col_scale differs from serial");
    }
}
