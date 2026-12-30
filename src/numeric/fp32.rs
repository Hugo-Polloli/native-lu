//! Opt-in Mixed-Precision FP32 AVX-512 Multifrontal LU Factorizer (`PrecisionMode::Fp32Ir`)
//! with FP64 Iterative Refinement and Carson-Higham Preconditioned DD-GMRES-IR.
//!
//! Strictly opt-in via `PrecisionMode::Fp32Ir` (never the default FP64 engine):
//! - Equilibrates `D_r * A * D_c` in `f64` (reusing MC64/Ruiz scaling or applying Ruiz
//!   equilibration automatically when unscaled/poorly scaled) so entries fit cleanly in `f32`.
//! - Factors frontal matrices in `f32` via AVX-512 `48x8` SGEMM (`factor_front_panel_threshold_f32_par`)
//!   with Gen-2 roofline parity:
//!   - Deferred giant root fronts (`m_f >= 192`) executed at top-level for full 8-core parallelism.
//!   - Recycled `FrontLuDataF32` slabs, zero-init-free extraction (`spare_capacity_mut`),
//!     and reusable `CbBufferPoolF32` / `LargeFrontPoolF32` pools eliminating Windows page faults
//!     and TLB shootdowns on both `factor` and `refactor_values`.
//!   - RLE contiguous-slice AVX-512 `vaddps` extend-add and parallel CB packing (`m2 >= 192`).
//!   - The analyzed assembly map for hybrid solves and a compact map for standalone calls.
//! - Solves triangular factors in `f32` (`k == 1, 2` unrolled fast paths + `strsv_*`/`sgemv_*` +
//!   BLAS-3 `strsm_*`/`sgemm_sub`) with dynamic `f64` RHS normalization (`||rhs||_inf`) so tiny
//!   IR residuals (`1e-12..1e-35`) never underflow to `f32` subnormals.
//! - Refines every solution in `f64` against the original `f64` `CscMatrix` `A` and `b` using
//!   rate-based classical IR followed by right-preconditioned equilibrated GMRES(20)-IR with
//!   compensated double-double residuals, returning exact `f64` backward error or a clean
//!   `LuError::NumericalBreakdown` if `f32` overflows or fails to converge.

use std::any::Any;
use std::cell::UnsafeCell;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::kernel::dense_lu::{
    factor_front_panel_threshold_f32_par_with, sgemv_n_sub, sgemv_n_sub_par, sgemv_t_sub,
    strsm_left_lower_unit, strsm_left_lower_unit_t, strsm_left_upper, strsm_left_upper_t,
    strsv_lower_unit, strsv_lower_unit_par, strsv_lower_unit_t, strsv_upper, strsv_upper_par,
    strsv_upper_t,
};
use crate::kernel::gemm_avx512::{sgemm_sub, sgemm_sub_tn};
use crate::matrix::CscMatrix;
use crate::numeric::assembly;
use crate::numeric::klu_block::LargeBlockFactor;
use crate::numeric::multifrontal::{FrontMeta, SolveSchedule, build_solve_schedule};
use crate::numeric::parallel_solve::{Buffers, Values};
use crate::numeric::solve::{
    GmresIrOptions, GmresIrReport, InitialSolve, LinearFactor, SolveWorkspace, check_rhs_finite,
    solve_with_gmres_ir_core,
};
use crate::numeric::workspace::UnsymPermMap;
use crate::parallel::{DagPool, current_worker_id};
use crate::preproc::{RuizOptions, equilibrate::ruiz_equilibrate_from_with_initial_norms};
use crate::symbolic::etree::NO_PARENT;
use crate::symbolic::supernode::SymbolicLu;
use crate::types::{ActualPrecision, LuError, LuOptions, LuStats, MatchingResult, PrecisionMode};

/// Default backward-error target required for accepting an FP32 mixed-precision solve.
pub const FP32_IR_TARGET_TOL: f64 = 1e-12;

/// Maximum single FP32 frontal slab size before rejecting with `AllocationFailed` (2 GiB).
const DEFAULT_MAX_FRONT_BYTES_F32: usize = 2 * 1024 * 1024 * 1024;

/// Maximum `f32` entry magnitude allowed after `f64 -> f32` scaling before triggering breakdown.
const F32_SAFE_ENTRY_LIMIT: f32 = 1.0e18;

/// Minimum root front dimension to defer out of `execute_tree_dag` for top-level 8T parallelism.
const DEFER_ROOT_DIM_F32: usize = 192;

/// Minimum non-root front dimension to engage idle-aware nested parallelism.
const NESTED_PAR_DIM_F32: usize = 256;

/// Minimum contribution-block dimension to parallelize extend-add and CB packing.
const PAR_CB_DIM_F32: usize = 192;

/// Minimum front dimension to parallelize column zeroing.
const PAR_ZERO_DIM_F32: usize = 192;

/// Minimum contiguous run length for RLE slice-add in extend-add.
const RLE_RUN_MIN: usize = 4;

/// Bounded global caches eliminating OS page faults / TLB shootdowns across `factor()` calls.
static GLOBAL_CB_POOL_F32: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());
static GLOBAL_LARGE_FRONT_POOL_F32: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

const CB_POOL_MIN_ELEMS: usize = 4096;
const CB_POOL_MAX_ELEMS: usize = 32 * 1024 * 1024; // 128 MiB
const CB_POOL_LOCAL_CAP: usize = 24;
const CB_POOL_GLOBAL_CAP: usize = 8;

const LARGE_FRONT_MIN_ELEMS: usize = 262_144; // 1 MiB
const LARGE_FRONT_MAX_ELEMS: usize = 64 * 1024 * 1024; // 256 MiB
const LARGE_FRONT_GLOBAL_CAP: usize = 4;

/// Returns `true` when `mode` explicitly opts into `PrecisionMode::Fp32Ir`.
#[inline]
pub const fn is_fp32_ir_mode(mode: PrecisionMode) -> bool {
    matches!(mode, PrecisionMode::Fp32Ir)
}

/// Returns `true` when a mixed-precision refinement backward error satisfies the target tolerance.
#[inline]
pub fn fp32_ir_converged(berr: f64, ir_tol: f64) -> bool {
    berr.is_finite() && berr <= ir_tol.min(FP32_IR_TARGET_TOL)
}

/// Padded column-major leading dimension for `f32` fronts (multiple of 16 for AVX-512 ZMM,
/// avoiding 4 KiB cache-set aliasing).
#[inline]
fn padded_ld_f32(m: usize) -> usize {
    let aligned = (m + 15) & !15;
    if aligned > 0 && (aligned & 1023) == 0 {
        aligned + 16
    } else {
        aligned
    }
}

/// Overflow-safe `row_scale * val * col_scale` in `f64`.
#[inline]
fn scale_entry_f64(rs: f64, val: f64, cs: f64) -> f64 {
    if val == 0.0 {
        return 0.0;
    }
    let prod = (rs * val) * cs;
    if prod.is_finite() {
        return prod;
    }
    let alt = rs * (val * cs);
    if alt.is_finite() {
        return alt;
    }
    let log_mag = rs.abs().ln() + val.abs().ln() + cs.abs().ln();
    log_mag.clamp(-700.0, 700.0).exp().copysign(val * rs * cs)
}

/// Allocate a zero-initialized `Vec<f32>` of length `len`, returning `AllocationFailed` on OOM.
/// Every element (including stride padding) is initialized so typed `&[f32]` / `&mut [f32]`
/// slices over the full buffer never observe uninitialized floats.
#[inline]
fn alloc_zeroed_f32(len: usize) -> Result<Vec<f32>, LuError> {
    let mut v: Vec<f32> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        LuError::AllocationFailed(format!(
            "OOM allocating FP32 buffer ({:.2} MiB)",
            (len * size_of::<f32>()) as f64 / (1024.0 * 1024.0)
        ))
    })?;
    v.resize(len, 0.0);
    Ok(v)
}

/// Reserve capacity for at least `len` elements in `dst` (clearing length to `0`), returning
/// `AllocationFailed` on OOM. Callers populate `dst.spare_capacity_mut()[..len]` and call
/// `dst.set_len(len)` strictly AFTER every element in `0..len` has been written.
#[inline]
fn reserve_exact_cleared_f32(dst: &mut Vec<f32>, len: usize) -> Result<(), LuError> {
    dst.clear();
    if dst.capacity() < len {
        dst.try_reserve_exact(len).map_err(|_| {
            LuError::AllocationFailed(format!(
                "OOM resizing FP32 factor buffer ({:.2} MiB)",
                (len * size_of::<f32>()) as f64 / (1024.0 * 1024.0)
            ))
        })?;
    }
    Ok(())
}

// ============================================================================
// Disjoint Parallel Slot Helper & Reusable FP32 Buffer Pools
// ============================================================================

struct DisjointSlots<T>(Vec<UnsafeCell<T>>);

unsafe impl<T: Send> Send for DisjointSlots<T> {}
unsafe impl<T: Send> Sync for DisjointSlots<T> {}

impl<T> DisjointSlots<T> {
    fn from_vec(v: Vec<T>) -> Self {
        Self(v.into_iter().map(UnsafeCell::new).collect())
    }

    #[inline]
    unsafe fn get_mut(&self, idx: usize) -> &mut T {
        unsafe { &mut *self.0[idx].get() }
    }

    fn into_vec(self) -> Vec<T> {
        self.0.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtrF32(*mut f32);
impl SyncMutPtrF32 {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}
unsafe impl Send for SyncMutPtrF32 {}
unsafe impl Sync for SyncMutPtrF32 {}

#[derive(Clone, Copy)]
struct SyncConstPtrF32(*const f32);
impl SyncConstPtrF32 {
    #[inline(always)]
    fn ptr(self) -> *const f32 {
        self.0
    }
}
unsafe impl Send for SyncConstPtrF32 {}
unsafe impl Sync for SyncConstPtrF32 {}

#[derive(Debug, Default)]
struct CbPoolF32 {
    bufs: Mutex<Vec<Vec<f32>>>,
}

impl CbPoolF32 {
    /// Acquire a cleared `Vec<f32>` (`len == 0`) with `capacity >= len`. Caller must write all
    /// `0..len` elements through `spare_capacity_mut()` before calling `set_len(len)`.
    fn acquire_with_capacity(&self, len: usize) -> Result<Vec<f32>, LuError> {
        if len >= CB_POOL_MIN_ELEMS {
            if let Ok(mut pool) = self.bufs.lock() {
                let mut best: Option<(usize, usize)> = None;
                for (idx, v) in pool.iter().enumerate() {
                    let cap = v.capacity();
                    if cap >= len
                        && cap <= len.saturating_mul(4)
                        && best.is_none_or(|(_, bc)| cap < bc)
                    {
                        best = Some((idx, cap));
                    }
                }
                if let Some((idx, _)) = best {
                    let mut v = pool.swap_remove(idx);
                    v.clear();
                    return Ok(v);
                }
            }
            if let Ok(mut g) = GLOBAL_CB_POOL_F32.lock() {
                let mut best: Option<(usize, usize)> = None;
                for (idx, v) in g.iter().enumerate() {
                    let cap = v.capacity();
                    if cap >= len
                        && cap <= len.saturating_mul(4)
                        && best.is_none_or(|(_, bc)| cap < bc)
                    {
                        best = Some((idx, cap));
                    }
                }
                if let Some((idx, _)) = best {
                    let mut v = g.swap_remove(idx);
                    v.clear();
                    return Ok(v);
                }
            }
        }
        let mut v: Vec<f32> = Vec::new();
        v.try_reserve_exact(len).map_err(|_| {
            LuError::AllocationFailed(format!(
                "OOM allocating FP32 CB buffer ({:.2} MiB)",
                (len * size_of::<f32>()) as f64 / (1024.0 * 1024.0)
            ))
        })?;
        Ok(v)
    }

    fn release(&self, mut v: Vec<f32>) {
        let cap = v.capacity();
        if (CB_POOL_MIN_ELEMS..=CB_POOL_MAX_ELEMS).contains(&cap)
            && let Ok(mut pool) = self.bufs.lock()
            && pool.len() < CB_POOL_LOCAL_CAP
        {
            v.clear();
            pool.push(v);
        }
    }
}

impl Drop for CbPoolF32 {
    fn drop(&mut self) {
        if let Ok(mut local) = self.bufs.lock()
            && let Ok(mut g) = GLOBAL_CB_POOL_F32.lock()
        {
            for v in local.drain(..) {
                if g.len() >= CB_POOL_GLOBAL_CAP {
                    break;
                }
                g.push(v);
            }
        }
    }
}

#[derive(Debug, Default)]
struct LargeFrontPoolF32 {
    bufs: Mutex<Vec<Vec<f32>>>,
}

impl LargeFrontPoolF32 {
    /// Acquire a `Vec<f32>` whose `[0..elems]` (including any stride padding) is fully
    /// initialized. Pooled buffers retain their initialized `len` across release/acquire so
    /// warm reuse avoids re-zeroing padding while never exposing uninitialized floats.
    fn acquire(&self, elems: usize, max_bytes: usize) -> Result<(Vec<f32>, bool), LuError> {
        let req_bytes = elems.saturating_mul(size_of::<f32>());
        if req_bytes > max_bytes {
            return Err(LuError::AllocationFailed(format!(
                "FP32 front ({:.1} MiB) exceeds budget",
                req_bytes as f64 / (1024.0 * 1024.0)
            )));
        }
        if elems >= LARGE_FRONT_MIN_ELEMS {
            if let Ok(mut pool) = self.bufs.lock() {
                let mut best: Option<(usize, usize)> = None;
                for (idx, v) in pool.iter().enumerate() {
                    let cap = v.capacity();
                    if cap >= elems && best.is_none_or(|(_, bc)| cap < bc) {
                        best = Some((idx, cap));
                    }
                }
                if let Some((idx, _)) = best {
                    let mut v = pool.swap_remove(idx);
                    if v.len() < elems {
                        v.resize(elems, 0.0);
                    }
                    return Ok((v, false));
                }
            }
            if let Ok(mut g) = GLOBAL_LARGE_FRONT_POOL_F32.lock() {
                let mut best: Option<(usize, usize)> = None;
                for (idx, v) in g.iter().enumerate() {
                    let cap = v.capacity();
                    if cap >= elems && best.is_none_or(|(_, bc)| cap < bc) {
                        best = Some((idx, cap));
                    }
                }
                if let Some((idx, _)) = best {
                    let mut v = g.swap_remove(idx);
                    if v.len() < elems {
                        v.resize(elems, 0.0);
                    }
                    return Ok((v, false));
                }
            }
        }
        alloc_zeroed_f32(elems).map(|v| (v, true))
    }

    fn release(&self, v: Vec<f32>) {
        let cap = v.capacity();
        if (LARGE_FRONT_MIN_ELEMS..=LARGE_FRONT_MAX_ELEMS).contains(&cap)
            && let Ok(mut pool) = self.bufs.lock()
            && pool.len() < 8
        {
            pool.push(v);
        }
    }
}

impl Drop for LargeFrontPoolF32 {
    fn drop(&mut self) {
        if let Ok(mut local) = self.bufs.lock()
            && let Ok(mut g) = GLOBAL_LARGE_FRONT_POOL_F32.lock()
        {
            for v in local.drain(..) {
                if g.len() >= LARGE_FRONT_GLOBAL_CAP {
                    break;
                }
                g.push(v);
            }
        }
    }
}

// ============================================================================
// Factor Data Structures
// ============================================================================

/// Compact FP32 numeric LU factor data for a single supernode front `s`.
#[derive(Clone, Debug, Default)]
pub struct FrontLuDataF32 {
    pub front_rows: Vec<usize>,
    pub front_cols: Vec<usize>,
    pub k_elim: usize,
    pub m_f: usize,
    pub n_f: usize,
    /// Column-major `m_f x k_elim` (stride `m_f`): LAPACK unit-lower `L11` + upper `U11` + `L21`.
    pub lu_panel: Vec<f32>,
    /// Column-major `k_elim x (n_f - k_elim)` (stride `k_elim`): upper-right factor `U12`.
    pub u12: Vec<f32>,
}

impl FrontMeta for FrontLuDataF32 {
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

/// Precomputed original-matrix-to-supernode scatter map for fast `factor` and `refactor_values`.
#[derive(Clone, Debug, Default)]
pub struct Fp32ScatterMap {
    /// CSR offsets into `entries` per supernode (`len == num_supernodes + 1`).
    pub snode_ptr: Vec<usize>,
    /// Compact flat scatter entries: `(base_r, base_c, val_idx)`.
    pub entries: Vec<(u32, u32, u32)>,
    /// Precomputed combined `f64` scaling factor `row_scale[orig_r] * col_scale[orig_c]`
    /// per scatter entry (`0.0` or `NaN` falls back to overflow-safe `scale_entry_f64`).
    pub combined_scale: Vec<f64>,
    /// Original `(orig_r, orig_c)` stored only if overflow fallback is ever needed.
    pub orig_rc: Vec<(u32, u32)>,
}

impl Fp32ScatterMap {
    /// Build the compact scatter map mapping every entry of `a` into its owning supernode `s`.
    pub fn build(
        a: &CscMatrix,
        sym: &SymbolicLu,
        perm_r: &[usize],
        perm_c: &[usize],
        row_scale: &[f64],
        col_scale: &[f64],
    ) -> Result<Self, LuError> {
        a.validate()?;
        super::validate::symbolic(sym)?;
        Self::build_validated(a, sym, perm_r, perm_c, row_scale, col_scale)
    }

    fn build_validated(
        a: &CscMatrix,
        sym: &SymbolicLu,
        perm_r: &[usize],
        perm_c: &[usize],
        row_scale: &[f64],
        col_scale: &[f64],
    ) -> Result<Self, LuError> {
        let n = sym.n;
        let num_sn = sym.num_supernodes;
        if a.n_rows != n || a.n_cols != n {
            return Err(LuError::DimensionMismatch(format!(
                "Fp32ScatterMap::build dimension mismatch: matrix {}x{}, sym.n={n}",
                a.n_rows, a.n_cols
            )));
        }
        if perm_r.len() != n || perm_c.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "Fp32ScatterMap::build perm mismatch: perm_r={}, perm_c={}, n={n}",
                perm_r.len(),
                perm_c.len()
            )));
        }

        if a.nnz() > u32::MAX as usize || row_scale.len() != n || col_scale.len() != n {
            return Err(LuError::InvalidMatrix(
                "invalid FP32 scatter dimensions".into(),
            ));
        }
        let mut inv_r = vec![usize::MAX; n];
        let mut inv_c = vec![usize::MAX; n];
        for i in 0..n {
            if perm_r[i] >= n
                || perm_c[i] >= n
                || inv_r[perm_r[i]] != usize::MAX
                || inv_c[perm_c[i]] != usize::MAX
            {
                return Err(LuError::InvalidOption(
                    "FP32 scatter requires bijective permutations".into(),
                ));
            }
            inv_r[perm_r[i]] = i;
            inv_c[perm_c[i]] = i;
        }

        let mut counts = vec![0usize; num_sn];
        for old_j in 0..n {
            let new_j = inv_c[old_j];
            for &old_i in &a.row_idx[a.col_ptr[old_j]..a.col_ptr[old_j + 1]] {
                let new_i = inv_r[old_i];
                let s = sym.col_to_snode[new_i.min(new_j)];
                counts[s] += 1;
            }
        }

        let mut snode_ptr = vec![0usize; num_sn + 1];
        for s in 0..num_sn {
            snode_ptr[s + 1] = snode_ptr[s] + counts[s];
        }

        let total = snode_ptr[num_sn];
        let mut entries = vec![(0u32, 0u32, 0u32); total];
        let mut combined_scale = vec![1.0_f64; total];
        let mut orig_rc = Vec::new();
        let mut needs_fallback_rc = false;
        let mut cursor = snode_ptr[..num_sn].to_vec();

        for old_j in 0..n {
            let new_j = inv_c[old_j];
            let cs = col_scale[old_j];
            for val_idx in a.col_ptr[old_j]..a.col_ptr[old_j + 1] {
                let old_i = a.row_idx[val_idx];
                let new_i = inv_r[old_i];
                let s = sym.col_to_snode[new_i.min(new_j)];
                let own_start = sym.snode_col_ptr[s];
                let own_end = sym.snode_col_ptr[s + 1];
                let own_k = own_end - own_start;
                let upd = sym.snode_update_rows(s);

                let base_r = if new_i < own_end {
                    new_i - own_start
                } else {
                    let pos = upd.binary_search(&new_i).map_err(|_| {
                        LuError::InvalidMatrix(format!(
                            "FP32 scatter row {new_i} missing from supernode {s} update rows"
                        ))
                    })?;
                    own_k + pos
                };

                let base_c = if new_j < own_end {
                    new_j - own_start
                } else {
                    let pos = upd.binary_search(&new_j).map_err(|_| {
                        LuError::InvalidMatrix(format!(
                            "FP32 scatter col {new_j} missing from supernode {s} update rows"
                        ))
                    })?;
                    own_k + pos
                };

                let dst = cursor[s];
                cursor[s] = dst + 1;
                entries[dst] = (base_r as u32, base_c as u32, val_idx as u32);
                let prod = row_scale[old_i] * cs;
                if prod.is_normal() {
                    combined_scale[dst] = prod;
                } else {
                    combined_scale[dst] = f64::NAN;
                    needs_fallback_rc = true;
                }
            }
        }

        if needs_fallback_rc {
            orig_rc = vec![(0u32, 0u32); total];
            let mut cur2 = snode_ptr[..num_sn].to_vec();
            for old_j in 0..n {
                let new_j = inv_c[old_j];
                for &old_i in &a.row_idx[a.col_ptr[old_j]..a.col_ptr[old_j + 1]] {
                    let new_i = inv_r[old_i];
                    let s = sym.col_to_snode[new_i.min(new_j)];
                    let dst = cur2[s];
                    cur2[s] = dst + 1;
                    orig_rc[dst] = (old_i as u32, old_j as u32);
                }
            }
        }

        Ok(Self {
            snode_ptr,
            entries,
            combined_scale,
            orig_rc,
        })
    }
}

/// Complete opt-in FP32 multifrontal LU factorization with FP64 row/column equilibration scaling.
#[derive(Clone, Debug)]
pub struct Fp32LuFactors {
    // Standalone scatter offsets refer to this exact public plan. The
    // high-level solver holds its plan privately and needs no copy.
    standalone_layout: Option<[Vec<usize>; 3]>,
    pub(crate) n: usize,
    pub(crate) fronts: Vec<FrontLuDataF32>,
    pub(crate) perm_r: Vec<usize>,
    pub(crate) perm_c: Vec<usize>,
    pub(crate) row_scale: Vec<f64>,
    pub(crate) col_scale: Vec<f64>,
    pub(crate) max_front_m: usize,
    pub(crate) max_front_n: usize,
    pub(crate) scatter_map: Fp32ScatterMap,
    pub stats: LuStats,
    pub min_abs_pivot: f64,
    pub max_abs_pivot: f64,
    /// Optional precomputed two-level parallel solve schedule (built when `nnz_lu >= 300_000`).
    pub(crate) solve_sched: Option<Arc<SolveSchedule>>,
}

impl Fp32LuFactors {
    fn check_factored(&self) -> Result<(), LuError> {
        if self.fronts.is_empty() {
            return Err(LuError::NumericalBreakdown(
                "incomplete FP32 update requires a successful refactor".into(),
            ));
        }
        Ok(())
    }

    /// Estimated diagonal pivot ratio `max|u_kk| / min|u_kk|`.
    #[inline]
    pub fn pivot_ratio(&self) -> f64 {
        if self.min_abs_pivot > 0.0 && self.min_abs_pivot.is_finite() {
            self.max_abs_pivot / self.min_abs_pivot
        } else {
            f64::INFINITY
        }
    }
}

/// Reusable per-worker scratch workspace and buffer pools for FP32 multifrontal factorization
/// and zero-allocation `refactor_multifrontal_fp32`.
#[derive(Debug, Default)]
pub struct Fp32FactorWorkspace {
    worker_slabs: Vec<Mutex<WorkerScratchF32>>,
    cb_pool: CbPoolF32,
    large_front_pool: LargeFrontPoolF32,
    max_front_bytes: usize,
}

#[derive(Debug, Default)]
struct WorkerScratchF32 {
    front_buf: Vec<f32>,
    rel_map: Vec<usize>,
    runs: Vec<(usize, usize, usize)>, // (src_start, dst_start, run_len)
    delayed_tmp: Vec<usize>,
}

impl Fp32FactorWorkspace {
    pub fn new() -> Self {
        Self {
            worker_slabs: Vec::new(),
            cb_pool: CbPoolF32::default(),
            large_front_pool: LargeFrontPoolF32::default(),
            max_front_bytes: DEFAULT_MAX_FRONT_BYTES_F32,
        }
    }

    pub fn with_threads(num_threads: usize) -> Self {
        let mut ws = Self::new();
        ws.ensure_threads(num_threads);
        ws
    }

    fn ensure_threads(&mut self, num_threads: usize) {
        let count = num_threads.max(1);
        while self.worker_slabs.len() < count {
            self.worker_slabs
                .push(Mutex::new(WorkerScratchF32::default()));
        }
    }
}

struct ContribBlockF32 {
    dim: usize,
    n_delayed: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Vec<f32>,
    // None denotes a packed square. Otherwise the child owns the complete
    // frontal slab, starting its update at the indicated offset and stride.
    direct: Option<(usize, usize)>,
}

impl ContribBlockF32 {
    fn recycle(self, small: &CbPoolF32, large: &LargeFrontPoolF32) {
        if self.direct.is_some() {
            large.release(self.data);
        } else {
            small.release(self.data);
        }
    }
}

// ============================================================================
// FP64 Scaling Preparation & RLE Extend-Add Helpers
// ============================================================================

fn prepare_fp32_scaling(
    a: &CscMatrix,
    row: &[f64],
    col: &[f64],
    threads: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = a.n_cols;
    let mut row_scale = if row.len() == n {
        row.to_vec()
    } else {
        vec![1.0_f64; n]
    };
    let mut col_scale = if col.len() == n {
        col.to_vec()
    } else {
        vec![1.0_f64; n]
    };

    let mut max_abs = 0.0_f64;
    let mut min_nz = f64::INFINITY;
    for j in 0..n {
        let cj = col_scale[j];
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            let v = a.values[idx];
            if v != 0.0 {
                let s = scale_entry_f64(row_scale[a.row_idx[idx]], v, cj).abs();
                if s > max_abs {
                    max_abs = s;
                }
                if s > 0.0 && s < min_nz {
                    min_nz = s;
                }
            }
        }
    }

    let needs_ruiz = max_abs > 1e6
        || (max_abs > 0.0 && max_abs < 1e-6)
        || (min_nz.is_finite() && max_abs > 0.0 && max_abs / min_nz > 1e8);
    if needs_ruiz {
        ruiz_equilibrate_from_with_initial_norms(
            a,
            &mut row_scale,
            &mut col_scale,
            None,
            RuizOptions {
                max_iters: 10,
                tol: 1e-2,
                ..RuizOptions::default()
            },
            threads,
        );
    }

    (row_scale, col_scale)
}

fn build_perms_from_symbolic(
    sym: &SymbolicLu,
    matching: &MatchingResult,
) -> (Vec<usize>, Vec<usize>) {
    let n = sym.n;
    let perm_c = sym.postorder_perm.clone();
    let perm_r = if matching.col_to_row.len() == n {
        sym.postorder_perm
            .iter()
            .map(|&old_col| matching.col_to_row[old_col])
            .collect()
    } else {
        perm_c.clone()
    };
    (perm_r, perm_c)
}

/// Compress `map[0..len]` into contiguous runs `(src_start, dst_start, run_len)` so extend-add
/// runs tight AVX-512 auto-vectorized slice additions instead of indexed scatter.
#[inline]
fn build_rle_runs(map: &[usize], runs: &mut Vec<(usize, usize, usize)>) {
    runs.clear();
    let len = map.len();
    let mut i = 0usize;
    while i < len {
        let dst0 = map[i];
        let mut r = 1usize;
        while i + r < len && map[i + r] == dst0 + r {
            r += 1;
        }
        runs.push((i, dst0, r));
        i += r;
    }
}

#[inline]
unsafe fn extend_add_col_rle(
    dst_col: *mut f32,
    src_col: *const f32,
    map: &[usize],
    runs: &[(usize, usize, usize)],
    use_rle: bool,
) {
    if use_rle {
        for &(s0, d0, rlen) in runs {
            if rlen >= RLE_RUN_MIN {
                let d_sl = unsafe { std::slice::from_raw_parts_mut(dst_col.add(d0), rlen) };
                let s_sl = unsafe { std::slice::from_raw_parts(src_col.add(s0), rlen) };
                for k in 0..rlen {
                    d_sl[k] += s_sl[k];
                }
            } else {
                for k in 0..rlen {
                    unsafe {
                        *dst_col.add(d0 + k) += *src_col.add(s0 + k);
                    }
                }
            }
        }
    } else {
        for (ci, &mr) in map.iter().enumerate() {
            unsafe {
                *dst_col.add(mr) += *src_col.add(ci);
            }
        }
    }
}

// ============================================================================
// Core Multifrontal FP32 Factorization Engine (Gen-2 Roofline Parity)
// ============================================================================

/// Factor a square matrix `a` using the opt-in FP32 AVX-512 multifrontal engine.
pub fn factor_multifrontal_fp32(
    a: &CscMatrix,
    sym: &SymbolicLu,
    matching: &MatchingResult,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<Fp32LuFactors, LuError> {
    let mut ws = Fp32FactorWorkspace::with_threads(pool.num_threads());
    factor_multifrontal_fp32_with_ws(a, sym, matching, opts, pool, &mut ws)
}

/// Factor `a` in FP32 reusing `ws` across repeated calls.
pub fn factor_multifrontal_fp32_with_ws(
    a: &CscMatrix,
    sym: &SymbolicLu,
    matching: &MatchingResult,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
) -> Result<Fp32LuFactors, LuError> {
    opts.validate()?;
    if !a.is_square() || a.n_cols != sym.n {
        return Err(LuError::DimensionMismatch(
            "FP32 matrix does not match the symbolic dimension".into(),
        ));
    }
    a.validate()?;
    super::validate::symbolic(sym)?;
    super::validate::matching(sym.n, matching)?;
    factor_fp32_using_plan(a, sym, matching, opts, pool, ws, None)
}

pub(crate) fn factor_fp32_using_plan(
    a: &CscMatrix,
    sym: &SymbolicLu,
    matching: &MatchingResult,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
    cached: Option<&UnsymPermMap>,
) -> Result<Fp32LuFactors, LuError> {
    factor_with_layout(a, sym, Layout::Matched(matching), opts, pool, ws, cached)
}

// A reduced diagonal block uses the original symbolic plan and scatter map.
// Its permutations already contain the local matching and etree postorder.
enum Layout<'a> {
    Matched(&'a MatchingResult),
    Block(&'a crate::numeric::multifrontal::PreAnalyzedMfBlock),
}

fn factor_with_layout(
    a: &CscMatrix,
    sym: &SymbolicLu,
    layout: Layout<'_>,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
    cached: Option<&UnsymPermMap>,
) -> Result<Fp32LuFactors, LuError> {
    let t0 = Instant::now();
    let n = sym.n;
    if !a.is_square() || a.n_cols != n {
        return Err(LuError::DimensionMismatch(format!(
            "factor_multifrontal_fp32 dimension mismatch: matrix {}x{}, sym.n={n}",
            a.n_rows, a.n_cols
        )));
    }

    let ((perm_r, perm_c), row, col) = match layout {
        Layout::Matched(m) => (
            build_perms_from_symbolic(sym, m),
            &m.row_scale,
            &m.col_scale,
        ),
        Layout::Block(pre) => (
            (pre.perm_r.clone(), pre.perm_c.clone()),
            &pre.row_scale,
            &pre.col_scale,
        ),
    };
    let (row_scale, col_scale) = prepare_fp32_scaling(a, row, col, pool.num_threads());

    let standalone_layout = cached.is_none().then(|| {
        [
            sym.snode_col_ptr.clone(),
            sym.snode_row_ptr.clone(),
            sym.snode_row_idx.clone(),
        ]
    });
    if n == 0 {
        return Ok(Fp32LuFactors {
            standalone_layout,
            n: 0,
            fronts: Vec::new(),
            perm_r,
            perm_c,
            row_scale,
            col_scale,
            max_front_m: 0,
            max_front_n: 0,
            scatter_map: Fp32ScatterMap::default(),
            stats: LuStats {
                precision_used: ActualPrecision::Fp32,
                ..LuStats::default()
            },
            min_abs_pivot: 1.0,
            max_abs_pivot: 1.0,
            solve_sched: None,
        });
    }

    let scatter_map = if cached.is_some() {
        Fp32ScatterMap::default()
    } else {
        Fp32ScatterMap::build_validated(a, sym, &perm_r, &perm_c, &row_scale, &col_scale)?
    };
    let mut factors = Fp32LuFactors {
        standalone_layout,
        n,
        fronts: Vec::new(),
        perm_r,
        perm_c,
        row_scale,
        col_scale,
        max_front_m: 0,
        max_front_n: 0,
        scatter_map,
        stats: LuStats {
            n,
            nnz_a: a.nnz(),
            num_supernodes: sym.num_supernodes,
            precision_used: ActualPrecision::Fp32,
            ..LuStats::default()
        },
        min_abs_pivot: f64::INFINITY,
        max_abs_pivot: 0.0,
        solve_sched: None,
    };

    run_fp32_multifrontal_dag(
        &a.values,
        Some(a),
        sym,
        &mut factors,
        opts,
        pool,
        ws,
        cached,
    )?;
    factors.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(factors)
}

/// Fast zero-allocation numerical refactorization of updated `a_values` reusing the existing
/// `Fp32ScatterMap`, `FrontLuDataF32` slabs, `CbPoolF32`, and `LargeFrontPoolF32`.
pub fn refactor_multifrontal_fp32(
    a_values: &[f64],
    sym: &SymbolicLu,
    factors: &mut Fp32LuFactors,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
) -> Result<(), LuError> {
    refactor_fp32_using_plan(a_values, sym, factors, opts, pool, ws, None)
}

pub(crate) fn refactor_fp32_using_plan(
    a_values: &[f64],
    sym: &SymbolicLu,
    factors: &mut Fp32LuFactors,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
    cached: Option<&UnsymPermMap>,
) -> Result<(), LuError> {
    let t0 = Instant::now();
    let nnz = cached.map_or(factors.scatter_map.entries.len(), |map| map.nnz_a);
    if cached.is_none() {
        opts.validate()?;
        super::validate::symbolic(sym)?;
        let same = factors
            .standalone_layout
            .as_ref()
            .is_some_and(|[cols, ptr, idx]| {
                cols == &sym.snode_col_ptr && ptr == &sym.snode_row_ptr && idx == &sym.snode_row_idx
            });
        if sym.n != factors.n || factors.perm_c != sym.postorder_perm || !same {
            return Err(LuError::InvalidMatrix(
                "FP32 refactor changed the symbolic layout".into(),
            ));
        }
    }
    if a_values.len() != nnz {
        return Err(LuError::DimensionMismatch(format!(
            "refactor_multifrontal_fp32 values.len()={} != expected nnz={}",
            a_values.len(),
            nnz
        )));
    }
    if factors.n == 0 {
        return Ok(());
    }
    if let Err(error) =
        run_fp32_multifrontal_dag(a_values, None, sym, factors, opts, pool, ws, cached)
    {
        // A subset of the recycled panels may still hold the previous values.
        factors.fronts.clear();
        factors.solve_sched = None;
        return Err(error);
    }
    factors.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(())
}

/// Dynamic delayed-pivot anti-bloat & memory-pressure pivot threshold for FP32 fronts,
/// porting FP64's adaptive relaxation: keeps stable `1e-2`..`1e-3` when delays are absent
/// (preventing `f32` element-growth overflow on ill-conditioned fronts) and relaxes down to `1e-5`
/// once child delays accumulate (`>= 64`) or front memory pressure rises.
#[inline]
fn effective_pivot_tol_f32(
    base_tol: f64,
    ld: usize,
    n_f: usize,
    num_child_delayed: usize,
    ir_enabled: bool,
    max_front_bytes: usize,
) -> f32 {
    let mut tol = base_tol;
    if ir_enabled && base_tol <= 0.15 && num_child_delayed >= 64 {
        tol = tol.min(1.0e-5);
    }
    let front_bytes = ld.saturating_mul(n_f).saturating_mul(size_of::<f32>());
    let half = max_front_bytes / 2;
    if front_bytes >= half {
        let three_quarters = (max_front_bytes / 4).saturating_mul(3);
        let min_tol = 1.0e-5_f64;
        if front_bytes >= three_quarters {
            tol = (tol * 0.01).max(min_tol).min(tol);
        } else {
            tol = (tol * 0.1).max(min_tol).min(tol);
        }
    }
    tol as f32
}

// Sample only the active envelope, including the updated Schur complement.
// Widespread subnormal fill on a large front signals loss of FP32 dynamic
// range and can make every subsequent SGEMM take the processor's slow path.
// Retry in FP64 instead of changing MXCSR or dropping small values. Low-level
// callers that requested an FP32 factor alone retain their original contract.
fn underflowing_front(front: &[f32], ld: usize, n: usize) -> bool {
    if n < 512 {
        return false;
    }
    const SAMPLES: usize = 1024;
    let stride = (n * n / SAMPLES) | 1;
    let mut tiny = 0;
    for offset in (0..n * n).step_by(stride).take(SAMPLES) {
        if front[(offset / n) * ld + offset % n].is_subnormal() {
            tiny += 1;
            if tiny >= SAMPLES / 64 {
                return true;
            }
        }
    }
    false
}

fn run_fp32_multifrontal_dag(
    a_values: &[f64],
    a_mat: Option<&CscMatrix>,
    sym: &SymbolicLu,
    factors: &mut Fp32LuFactors,
    opts: &LuOptions,
    pool: &DagPool,
    ws: &mut Fp32FactorWorkspace,
    cached: Option<&UnsymPermMap>,
) -> Result<(), LuError> {
    let num_sn = sym.num_supernodes;
    if num_sn == 0 {
        return Ok(());
    }

    ws.ensure_threads(pool.num_threads());
    let max_front_bytes = ws.max_front_bytes;
    // Port FP64's relaxed pivot tolerance on large equilibrated fronts when GMRES-IR is active
    // instead of forcing `>= 0.1`, while keeping `1e-2`..`1e-3` baseline stability for `f32`
    // dynamic range (anti-bloat relaxes further to `1e-5` if child delays exceed 64).
    let base_pivot_tol_f32 =
        if opts.ir_max_iters > 0 && opts.pivot_tol <= 0.15 && sym.max_front_dim >= 512 {
            opts.pivot_tol.min(1.0e-2)
        } else {
            opts.pivot_tol
        };
    let small_tol_f32 = (opts.small_pivot_tol as f32).max(1.0e-15_f32);
    let max_bloat_dim = sym.max_front_dim.saturating_mul(2).max(2048);
    let nthreads = pool.num_threads();

    // Recycle existing `FrontLuDataF32` allocations on refactor!
    let mut prev_fronts = std::mem::take(&mut factors.fronts);
    if prev_fronts.len() != num_sn {
        prev_fronts = (0..num_sn).map(|_| FrontLuDataF32::default()).collect();
    }
    let front_slots: DisjointSlots<FrontLuDataF32> = DisjointSlots::from_vec(prev_fronts);
    let cb_slots: DisjointSlots<Option<ContribBlockF32>> =
        DisjointSlots::from_vec((0..num_sn).map(|_| None).collect());
    let per_node_stats: DisjointSlots<(usize, usize, f64, f64, f64)> =
        DisjointSlots::from_vec(vec![(0, 0, 0.0, f64::INFINITY, 0.0); num_sn]);

    // Identify giant root fronts to defer out of `execute_tree_dag` for full top-level 8T SGEMM.
    let use_dag_par = nthreads > 1 && sym.est_flops >= 200_000.0 && num_sn > 1;
    let mut is_deferred_root = vec![false; num_sn];
    let mut deferred_roots: Vec<usize> = Vec::new();
    if use_dag_par {
        for s in 0..num_sn {
            if sym.snode_parent[s] == NO_PARENT && sym.snode_front_dim(s) >= DEFER_ROOT_DIM_F32 {
                is_deferred_root[s] = true;
                deferred_roots.push(s);
            }
        }
    }

    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<LuError>> = Mutex::new(None);

    let scatter_map = &factors.scatter_map;
    let row_scale = &factors.row_scale;
    let col_scale = &factors.col_scale;
    let worker_slabs = &ws.worker_slabs;
    let cb_pool = &ws.cb_pool;
    let large_front_pool = &ws.large_front_pool;

    let set_err = |err: LuError| {
        aborted.store(true, Ordering::Release);
        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(err);
        }
    };

    let growth = assembly::Growth::new(if opts.small_pivot_tol == 0. { sym.n } else { 0 });
    let factor_snode = |s: usize, top_level: bool| {
        if aborted.load(Ordering::Acquire) {
            return;
        }

        let own_cols = sym.snode_own_cols(s);
        let own_k = own_cols.len();
        let upd_rows = sym.snode_update_rows(s);
        let u_s = upd_rows.len();
        let children = sym.snode_children_of(s);
        let is_root = sym.snode_parent[s] == NO_PARENT;

        // 1. Collect child contribution blocks (guaranteed complete by DAG order).
        let mut child_cbs: Vec<(usize, ContribBlockF32)> = Vec::with_capacity(children.len());
        let mut total_del = 0usize;
        for &c in children {
            if let Some(cb) = unsafe { cb_slots.get_mut(c).take() } {
                total_del += cb.n_delayed;
                child_cbs.push((c, cb));
            }
        }

        let k_f = own_k + total_del;
        let m_f = k_f + u_s;
        let n_f = m_f;
        // A front twice its predicted size already needs four times the
        // storage. Stop before a large delay cascade consumes the savings
        // from FP32. The high-level solver retries with FP64 pivoting.
        let local_bloat = total_del >= 512 && total_del >= own_k + u_s;
        if total_del > 0 && (m_f > max_bloat_dim || local_bloat) {
            set_err(LuError::NumericalBreakdown(format!(
                "FP32 delayed-pivot front bloat at supernode {s}: dim={m_f}, cap={max_bloat_dim}, delayed={total_del}"
            )));
            return;
        }
        let ld = padded_ld_f32(m_f);

        let front_elems = match ld.checked_mul(n_f) {
            Some(e) => e,
            None => {
                set_err(LuError::AllocationFailed(format!(
                    "FP32 front size overflow at supernode {s}: {m_f}x{n_f}"
                )));
                return;
            }
        };

        // 2. Reuse recycled `FrontLuDataF32` slot vectors directly (zero alloc on refactor!).
        let fdata = unsafe { front_slots.get_mut(s) };
        fdata.front_rows.clear();
        fdata.front_cols.clear();
        fdata.front_rows.reserve(m_f);
        fdata.front_cols.reserve(n_f);
        fdata.front_rows.extend(own_cols.clone());
        fdata.front_cols.extend(own_cols);
        for &(_, ref cb) in &child_cbs {
            fdata.front_rows.extend_from_slice(&cb.rows[..cb.n_delayed]);
            fdata.front_cols.extend_from_slice(&cb.cols[..cb.n_delayed]);
        }
        fdata.front_rows.extend_from_slice(upd_rows);
        fdata.front_cols.extend_from_slice(upd_rows);

        // Decide whether intra-front parallelism is active for this front.
        let allow_par = nthreads > 1
            && (top_level
                || (m_f >= NESTED_PAR_DIM_F32 && (m_f >= 512 || pool.has_idle_workers())));

        // 3. Acquire front buffer: use `LargeFrontPoolF32` for large fronts (>= 1 MiB) so
        //    per-worker TLS slabs stay compact, and per-worker TLS slab for small/medium fronts.
        let use_large_pool = front_elems >= LARGE_FRONT_MIN_ELEMS;
        let mut fresh = false;
        let mut large_buf: Option<Vec<f32>> = if use_large_pool {
            match large_front_pool.acquire(front_elems, max_front_bytes) {
                Ok((v, zeroed)) => {
                    fresh = zeroed;
                    Some(v)
                }
                Err(e) => {
                    set_err(e);
                    return;
                }
            }
        } else {
            None
        };

        let tid = pool.current_worker_id() % worker_slabs.len();
        let mut scratch = worker_slabs[tid].lock().unwrap_or_else(|e| e.into_inner());
        if !use_large_pool {
            let cur_len = scratch.front_buf.len();
            if cur_len < front_elems {
                if scratch
                    .front_buf
                    .try_reserve(front_elems - cur_len)
                    .is_err()
                {
                    set_err(LuError::AllocationFailed(format!(
                        "OOM allocating FP32 front {s} ({m_f}x{n_f})"
                    )));
                    return;
                }
                scratch.front_buf.resize(front_elems, 0.0);
                fresh = cur_len == 0;
            }
        }

        let front_slice: &mut [f32] = if let Some(ref mut lb) = large_buf {
            &mut lb[..front_elems]
        } else {
            &mut scratch.front_buf[..front_elems]
        };

        // 4. Zero active `[0..m_f, 0..n_f]` (parallel for large fronts).
        if fresh {
            // alloc_zeroed or resize from an empty initialized slab.
        } else if allow_par && n_f >= PAR_ZERO_DIM_F32 {
            let base = SyncMutPtrF32(front_slice.as_mut_ptr());
            let chunks = (nthreads * 2).min(n_f).max(2);
            let cols_per = n_f.div_ceil(chunks);
            let run_zero = |ci: usize| {
                let c0 = ci * cols_per;
                let c1 = (c0 + cols_per).min(n_f);
                let ptr = base.ptr();
                for c in c0..c1 {
                    unsafe {
                        std::ptr::write_bytes(ptr.add(c * ld), 0, m_f);
                    }
                }
            };
            if top_level {
                pool.parallel_for(chunks, run_zero);
            } else {
                pool.parallel_for_nested(chunks, run_zero);
            }
        } else {
            front_slice.fill(0.);
        }

        // 5. The hybrid solver already located each input in the FP64
        // assembly plan. Read it directly, avoiding a second nnz-sized
        // scatter map and a binary search for every off-panel entry.
        // Standalone low-level callers still own a compact Fp32ScatterMap.
        let shift = |i: u32| {
            let i = i as usize;
            if i < own_k { i } else { i + total_del }
        };
        let mut scatter = |lr: usize, lc: usize, value: f64| {
            let x = value as f32;
            if !x.is_finite() || x.abs() > F32_SAFE_ENTRY_LIMIT {
                set_err(LuError::NumericalBreakdown(format!(
                    "FP32 entry overflow at supernode {s}: f64={value:e} -> f32={x:e}"
                )));
                return false;
            }
            front_slice[lc * ld + lr] += x;
            true
        };
        if let Some(map) = cached {
            let scaled = |i: usize, j: usize, index: usize| {
                let r = row_scale[factors.perm_r[i]];
                let c = col_scale[factors.perm_c[j]];
                let factor = r * c;
                let v = a_values[index];
                if factor.is_normal() {
                    v * factor
                } else {
                    scale_entry_f64(r, v, c)
                }
            };
            for (local, j) in sym.snode_own_cols(s).enumerate() {
                for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
                    let v = scaled(map.lower_new_row[p] as usize, j, map.lower_val_map[p]);
                    if !scatter(shift(map.lower_local_row[p]), local, v) {
                        return;
                    }
                }
                for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
                    let v = scaled(j, map.upper_new_col[p] as usize, map.upper_val_map[p]);
                    if !scatter(local, shift(map.upper_local_col[p]), v) {
                        return;
                    }
                }
            }
        } else {
            for sc_idx in scatter_map.snode_ptr[s]..scatter_map.snode_ptr[s + 1] {
                let (br, bc, vidx) = scatter_map.entries[sc_idx];
                let cscale = scatter_map.combined_scale[sc_idx];
                let raw_v = a_values[vidx as usize];
                let value = if cscale.is_finite() {
                    raw_v * cscale
                } else {
                    let (oi, oj) = scatter_map.orig_rc[sc_idx];
                    scale_entry_f64(row_scale[oi as usize], raw_v, col_scale[oj as usize])
                };
                if !scatter(shift(br), shift(bc), value) {
                    return;
                }
            }
        }
        if child_cbs.len() >= 2 {
            let mut first = own_k;
            let blocks = child_cbs.iter().map(|(c, cb)| {
                let (offset, stride) = cb.direct.unwrap_or((0, cb.dim));
                let block = assembly::Block::new(
                    sym.rel_map_of(*c),
                    &cb.data[offset..],
                    stride,
                    own_k,
                    total_del,
                    first,
                    cb.n_delayed,
                );
                first += cb.n_delayed;
                block
            });
            assembly::merge(
                front_slice,
                ld,
                n_f,
                blocks,
                allow_par.then_some(pool),
                false,
                |v| v,
                f64::from,
                |v| v as f32,
            );
            for (_, cb) in child_cbs.drain(..) {
                cb.recycle(cb_pool, large_front_pool);
            }
        }
        let f_ptr = front_slice.as_mut_ptr();

        // 6. Extend-add child contribution blocks using RLE contiguous AVX-512 slice adds + CB recycling.
        let mut del_off = own_k;
        for (c, cb) in child_cbs {
            let rel = sym.rel_map_of(c);
            let u_c = rel.len();
            let cb_dim = cb.dim;
            assert_eq!(cb_dim, cb.n_delayed + u_c);
            let (offset, stride) = cb.direct.unwrap_or((0, cb_dim));
            let src = &cb.data[offset..];
            assert!(cb_dim > 0 && stride >= cb_dim && (cb_dim - 1) * stride + cb_dim <= src.len());

            if scratch.rel_map.len() < cb_dim {
                scratch.rel_map.resize(cb_dim, 0);
            }
            for t in 0..cb.n_delayed {
                scratch.rel_map[t] = del_off + t;
            }
            for t in 0..u_c {
                let rm = rel[t];
                scratch.rel_map[cb.n_delayed + t] = if rm < own_k { rm } else { rm + total_del };
            }

            let WorkerScratchF32 { rel_map, runs, .. } = &mut *scratch;
            let map = &rel_map[..cb_dim];
            build_rle_runs(map, runs);
            let use_rle = runs.len() * 2 <= cb_dim;

            if allow_par && cb_dim >= PAR_CB_DIM_F32 {
                let f_dst = SyncMutPtrF32(f_ptr);
                let cb_src = SyncConstPtrF32(src.as_ptr());
                let runs_sl = runs.as_slice();
                let chunks = (nthreads * 2).min(cb_dim).max(2);
                let cols_per = cb_dim.div_ceil(chunks);
                let run_ea = |ci: usize| {
                    let c0 = ci * cols_per;
                    let c1 = (c0 + cols_per).min(cb_dim);
                    for cj in c0..c1 {
                        let dst_col = unsafe { f_dst.ptr().add(map[cj] * ld) };
                        let src_col = unsafe { cb_src.ptr().add(cj * stride) };
                        unsafe {
                            extend_add_col_rle(dst_col, src_col, map, runs_sl, use_rle);
                        }
                    }
                };
                if top_level {
                    pool.parallel_for(chunks, run_ea);
                } else {
                    pool.parallel_for_nested(chunks, run_ea);
                }
            } else {
                let runs_sl = runs.as_slice();
                for cj in 0..cb_dim {
                    let dst_col = unsafe { f_ptr.add(map[cj] * ld) };
                    let src_col = unsafe { src.as_ptr().add(cj * stride) };
                    unsafe {
                        extend_add_col_rle(dst_col, src_col, map, runs_sl, use_rle);
                    }
                }
            }

            del_off += cb.n_delayed;
            // Recycle `cb.data` immediately so subsequent supernodes reuse warm pages!
            cb.recycle(cb_pool, large_front_pool);
        }

        // 7. Partial blocked AVX-512 FP32 LU factorization with threshold pivoting + parallel SGEMM.
        let eff_tol_f32 = effective_pivot_tol_f32(
            base_pivot_tol_f32,
            ld,
            n_f,
            total_del,
            opts.ir_max_iters > 0,
            max_front_bytes,
        );
        let mut tiny_pivots = 0usize;
        let k_elim = {
            let WorkerScratchF32 {
                front_buf,
                delayed_tmp,
                ..
            } = &mut *scratch;
            let front_mut: &mut [f32] = if let Some(ref mut lb) = large_buf {
                &mut lb[..front_elems]
            } else {
                &mut front_buf[..front_elems]
            };
            let eff_threads = if allow_par { nthreads } else { 1 };
            if eff_threads <= 1 {
                factor_front_panel_threshold_f32_par_with(
                    front_mut,
                    ld,
                    m_f,
                    n_f,
                    k_f,
                    eff_tol_f32,
                    small_tol_f32,
                    &mut fdata.front_rows,
                    &mut fdata.front_cols,
                    delayed_tmp,
                    &mut tiny_pivots,
                    1,
                    |count, f| {
                        for i in 0..count {
                            f(i);
                        }
                    },
                )
            } else if top_level {
                factor_front_panel_threshold_f32_par_with(
                    front_mut,
                    ld,
                    m_f,
                    n_f,
                    k_f,
                    eff_tol_f32,
                    small_tol_f32,
                    &mut fdata.front_rows,
                    &mut fdata.front_cols,
                    delayed_tmp,
                    &mut tiny_pivots,
                    eff_threads,
                    |count, f| pool.parallel_for(count, f),
                )
            } else {
                factor_front_panel_threshold_f32_par_with(
                    front_mut,
                    ld,
                    m_f,
                    n_f,
                    k_f,
                    eff_tol_f32,
                    small_tol_f32,
                    &mut fdata.front_rows,
                    &mut fdata.front_cols,
                    delayed_tmp,
                    &mut tiny_pivots,
                    eff_threads,
                    |count, f| pool.parallel_for_nested(count, f),
                )
            }
        };

        let n_delayed = k_f - k_elim;
        if is_root && n_delayed > 0 {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(LuError::NumericalBreakdown(format!(
                "FP32 root supernode {s} left {n_delayed} uneliminated pivots"
            )));
            return;
        }
        if tiny_pivots > 0 {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(LuError::Singular(format!(
                "FP32 supernode {s} encountered {tiny_pivots} zero/singular pivot(s) <= {small_tol_f32:e}"
            )));
            return;
        }

        let front_ref: &[f32] = if let Some(ref lb) = large_buf {
            &lb[..front_elems]
        } else {
            &scratch.front_buf[..front_elems]
        };

        // 8. Validate pivots & extract compact `lu_panel` (m_f x k_elim) and `u12` (k_elim x n2)
        //    directly into recycled `fdata` buffers with ZERO zero-fill overhead!
        let mut min_piv = f64::INFINITY;
        let mut max_piv = 0.0_f64;
        for j in 0..k_elim {
            let piv = front_ref[j * ld + j];
            if !piv.is_finite() || piv == 0.0 {
                if let Some(lb) = large_buf {
                    large_front_pool.release(lb);
                }
                set_err(LuError::NumericalBreakdown(format!(
                    "FP32 non-finite or zero pivot at supernode {s} col {j}: {piv:e}"
                )));
                return;
            }
            let ap = (piv as f64).abs();
            if ap < min_piv {
                min_piv = ap;
            }
            if ap > max_piv {
                max_piv = ap;
            }
        }

        if growth.weak(
            front_ref,
            ld,
            &fdata.front_cols,
            k_elim,
            false,
            1.,
            f32::abs,
        ) {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(LuError::NumericalBreakdown(format!(
                "weak FP32 pivot after assembly at supernode {s}"
            )));
            return;
        }
        // A cancellation-sized pivot in a normalized front cannot certify
        // rank in single precision. A stateful factorization can confirm it
        // immediately in FP64, before the error reaches ancestor fronts.
        if cached.is_some()
            && opts.small_pivot_tol == 0.
            && opts.scaling == crate::ScalingMode::Auto
            && min_piv <= 16. * f32::EPSILON as f64 * max_piv.max(1.)
        {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(LuError::NumericalBreakdown(format!(
                "weak FP32 pivot at supernode {s} (min={min_piv:e}, max={max_piv:e})"
            )));
            return;
        }

        if cached.is_some() && underflowing_front(front_ref, ld, m_f) {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(LuError::NumericalBreakdown(format!(
                "widespread FP32 underflow in supernode {s} (dim={m_f})"
            )));
            return;
        }

        let lu_len = m_f * k_elim;
        if let Err(e) = reserve_exact_cleared_f32(&mut fdata.lu_panel, lu_len) {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(e);
            return;
        }
        if lu_len > 0 {
            let dst_p = fdata.lu_panel.spare_capacity_mut()[..lu_len].as_mut_ptr() as *mut f32;
            let src_p = front_ref.as_ptr();
            for j in 0..k_elim {
                unsafe {
                    std::ptr::copy_nonoverlapping(src_p.add(j * ld), dst_p.add(j * m_f), m_f);
                }
            }
            // SAFETY: Every element `0..lu_len` (`k_elim` columns x `m_f` rows) has been written.
            unsafe {
                fdata.lu_panel.set_len(lu_len);
            }
        }

        let n2 = n_f - k_elim;
        let u12_len = k_elim * n2;
        if let Err(e) = reserve_exact_cleared_f32(&mut fdata.u12, u12_len) {
            if let Some(lb) = large_buf {
                large_front_pool.release(lb);
            }
            set_err(e);
            return;
        }
        if u12_len > 0 {
            let dst_p = fdata.u12.spare_capacity_mut()[..u12_len].as_mut_ptr() as *mut f32;
            let src_p = front_ref.as_ptr();
            for j in 0..n2 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_p.add((k_elim + j) * ld),
                        dst_p.add(j * k_elim),
                        k_elim,
                    );
                }
            }
            // SAFETY: Every element `0..u12_len` (`n2` columns x `k_elim` rows) has been written.
            unsafe {
                fdata.u12.set_len(u12_len);
            }
        }

        fdata.k_elim = k_elim;
        fdata.m_f = m_f;
        fdata.n_f = n_f;

        // 9. Extract contribution block `CB_s` into recycled `CbPoolF32` (parallel for large CBs).
        let m2 = m_f - k_elim;
        debug_assert_eq!(m2, n2);
        if !is_root && m2 > 0 {
            let cb_len = m2 * m2;
            let (cb_data, direct) = if large_buf
                .as_ref()
                .is_some_and(|v| v.capacity() <= cb_len + cb_len / 2)
            {
                (large_buf.take().unwrap(), Some((k_elim * (ld + 1), ld)))
            } else {
                let mut cb_data = match cb_pool.acquire_with_capacity(cb_len) {
                    Ok(v) => v,
                    Err(e) => {
                        if let Some(lb) = large_buf {
                            large_front_pool.release(lb);
                        }
                        set_err(e);
                        return;
                    }
                };
                let cb_raw = cb_data.spare_capacity_mut()[..cb_len].as_mut_ptr() as *mut f32;
                if allow_par && m2 >= PAR_CB_DIM_F32 {
                    let dst_p = SyncMutPtrF32(cb_raw);
                    let src_p = SyncConstPtrF32(front_ref.as_ptr());
                    let chunks = (nthreads * 2).min(m2).max(2);
                    let cols_per = m2.div_ceil(chunks);
                    let run_pack = |ci: usize| {
                        let c0 = ci * cols_per;
                        let c1 = (c0 + cols_per).min(m2);
                        for j in c0..c1 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_p.ptr().add((k_elim + j) * ld + k_elim),
                                    dst_p.ptr().add(j * m2),
                                    m2,
                                );
                            }
                        }
                    };
                    if top_level {
                        pool.parallel_for(chunks, run_pack);
                    } else {
                        pool.parallel_for_nested(chunks, run_pack);
                    }
                } else {
                    let dst_p = cb_raw;
                    let src_p = front_ref.as_ptr();
                    for j in 0..m2 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_p.add((k_elim + j) * ld + k_elim),
                                dst_p.add(j * m2),
                                m2,
                            );
                        }
                    }
                }
                // SAFETY: Every element `0..cb_len` (`m2` columns x `m2` rows) has been written.
                unsafe {
                    cb_data.set_len(cb_len);
                }
                (cb_data, None)
            };
            let cb = ContribBlockF32 {
                dim: m2,
                n_delayed,
                rows: fdata.front_rows[k_elim..k_f].to_vec(),
                cols: fdata.front_cols[k_elim..k_f].to_vec(),
                data: cb_data,
                direct,
            };
            unsafe {
                *cb_slots.get_mut(s) = Some(cb);
            }
        }

        if let Some(lb) = large_buf {
            large_front_pool.release(lb);
        }

        let kf = k_elim as f64;
        let mf = m_f as f64;
        let flops = (2.0 * kf * mf * mf - 2.0 * kf * kf * mf + (2.0 / 3.0) * kf * kf * kf).max(0.0);

        unsafe {
            *per_node_stats.get_mut(s) = (n_delayed, tiny_pivots, flops, min_piv, max_piv);
        }
    };

    // Leave the floating-point environment untouched. Rust requires the
    // default handling of denormals even across a scoped save and restore.
    // Execute the assembly forest bottom-up, deferring giant roots.
    if !use_dag_par {
        for s in 0..num_sn {
            factor_snode(s, true);
            if aborted.load(Ordering::Acquire) {
                break;
            }
        }
    } else {
        pool.execute_tree_dag(
            num_sn,
            &sym.snode_parent,
            &sym.snode_children_ptr,
            &sym.snode_children,
            &sym.cp_weight,
            |s| {
                if !is_deferred_root[s] {
                    factor_snode(s, false);
                }
            },
        );
        for &r in &deferred_roots {
            if aborted.load(Ordering::Acquire) {
                break;
            }
            factor_snode(r, true);
        }
    }

    // Drain any leftover CBs on abort back into the pool cleanly.
    let cbs_left = cb_slots.into_vec();
    for cb_opt in cbs_left {
        if let Some(cb) = cb_opt {
            cb.recycle(cb_pool, large_front_pool);
        }
    }

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let fronts = front_slots.into_vec();

    let mut nnz_l = 0usize;
    let mut nnz_u = 0usize;
    let mut max_front_m = 0usize;
    let mut max_front_n = 0usize;
    for f in &fronts {
        let k = f.k_elim;
        let m2 = f.m_f - k;
        let n2 = f.n_f - k;
        nnz_l += k * (k + 1) / 2 + m2 * k;
        nnz_u += k * (k + 1) / 2 + k * n2;
        max_front_m = max_front_m.max(f.m_f);
        max_front_n = max_front_n.max(f.n_f);
    }

    let mut delayed_pivots = 0usize;
    let mut tiny_pivots = 0usize;
    let mut flops_factor = 0.0_f64;
    let mut min_abs_pivot = f64::INFINITY;
    let mut max_abs_pivot = 0.0_f64;
    for (del, tiny, fl, mn, mx) in per_node_stats.into_vec() {
        delayed_pivots += del;
        tiny_pivots += tiny;
        flops_factor += fl;
        if mn < min_abs_pivot {
            min_abs_pivot = mn;
        }
        if mx > max_abs_pivot {
            max_abs_pivot = mx;
        }
    }

    let solve_sched = if pool.num_threads() > 1 && (nnz_l + nnz_u) >= 300_000 {
        build_solve_schedule(factors.n, &fronts, &sym.snode_parent)
    } else {
        None
    };

    factors.fronts = fronts;
    factors.max_front_m = max_front_m;
    factors.max_front_n = max_front_n;
    factors.min_abs_pivot = min_abs_pivot;
    factors.max_abs_pivot = max_abs_pivot;
    factors.solve_sched = solve_sched;
    factors.stats.nnz_l = nnz_l;
    factors.stats.nnz_u = nnz_u;
    factors.stats.num_supernodes = num_sn;
    factors.stats.delayed_pivots = delayed_pivots;
    factors.stats.tiny_pivots = tiny_pivots;
    factors.stats.flops_factor = flops_factor;
    factors.stats.precision_used = ActualPrecision::Fp32;

    if crate::symbolic::profile_enabled() {
        eprintln!(
            "[FP32-PROFILE] n={} sn={} max_f={}x{} del={} min_piv={:e} max_piv={:e} ratio={:e}",
            factors.n,
            num_sn,
            max_front_m,
            max_front_n,
            delayed_pivots,
            min_abs_pivot,
            max_abs_pivot,
            if min_abs_pivot > 0.0 {
                max_abs_pivot / min_abs_pivot
            } else {
                f64::INFINITY
            }
        );
    }

    // Probe the scaled factors directly. A large solution in original
    // coordinates can be entirely due to the choice of physical units.
    if super::rank::probe_small_system(opts, factors.n) {
        let n = factors.n;
        let mut probe = SolveWorkspace::new();
        let b = super::rank::probe_rhs(n, 1.);
        let mut x = vec![0.; n];
        solve_fp32_once_ws(factors, &b, &mut x, false, &mut probe)?;
        if probe.z_f32[..n].iter().any(|&v| {
            !v.is_finite() || (v.abs() as f64) * max_abs_pivot * 32. * (f32::EPSILON as f64) >= 1.
        }) {
            return Err(LuError::NumericalBreakdown(
                "large FP32 inverse response".into(),
            ));
        }
    }

    // Under strict singularity detection (`small_pivot_tol == 0.0`), FP32 cancellation noise
    // (`O(f32::EPSILON)`) on exact rank-deficient matrices can leave a tiny nonzero `f32` pivot.
    // For `n <= 4096`, immediately escalate to strict FP64 confirmation. For `n > 4096`, run a
    // single cheap FP32 probe solve: reject back to strict FP64 whenever the probe residual does
    // not drop cleanly or the solution norm ratio `||A|| * ||x|| / ||b||` is implausible, while
    // keeping well-conditioned large FP32 factorizations intact.
    let f32_sing_floor =
        ((factors.n as f64).sqrt() * 8.0 * (f32::EPSILON as f64)).clamp(1.0e-5, 1.0e-4);
    if opts.small_pivot_tol == 0.0
        && max_abs_pivot > 0.0
        && min_abs_pivot <= f32_sing_floor * max_abs_pivot.max(1.0)
    {
        if factors.n <= 4096 {
            return Err(LuError::NumericalBreakdown(format!(
                "FP32 pivot at f32 cancellation noise floor (min={min_abs_pivot:e}, max={max_abs_pivot:e}, floor={f32_sing_floor:e}); exact FP64 check required"
            )));
        }

        let n = factors.n;
        let b_probe = super::rank::probe_rhs(n, 1.);
        let mut x_probe = vec![0.0_f64; n];
        let mut probe_ws = SolveWorkspace::new();
        if let Some(a) = a_mat {
            solve_fp32_once_par_ws(factors, &b_probe, &mut x_probe, true, pool, &mut probe_ws)
                .map_err(|_| {
                    LuError::NumericalBreakdown(format!(
                        "FP32 singularity probe solve failed (min={min_abs_pivot:e}, max={max_abs_pivot:e}); exact FP64 check required"
                    ))
                })?;
            let mut x_inf = 0.0_f64;
            for &v in &x_probe {
                if !v.is_finite() {
                    return Err(LuError::NumericalBreakdown(format!(
                        "FP32 singularity probe produced non-finite solution (min={min_abs_pivot:e}, max={max_abs_pivot:e}); exact FP64 check required"
                    )));
                }
                let av = v.abs();
                if av > x_inf {
                    x_inf = av;
                }
            }
            let mut ax = vec![0.0_f64; n];
            a.spmv(&x_probe, &mut ax);
            let mut res_inf = 0.0_f64;
            let mut b_inf = 0.0_f64;
            for i in 0..n {
                let r = (ax[i] - b_probe[i]).abs();
                if !r.is_finite() {
                    res_inf = f64::INFINITY;
                    break;
                }
                if r > res_inf {
                    res_inf = r;
                }
                let bv = b_probe[i].abs();
                if bv > b_inf {
                    b_inf = bv;
                }
            }
            let a_inf = a.inf_norm();
            let rel_res = if b_inf > 0.0 {
                res_inf / b_inf
            } else {
                res_inf
            };
            let sol_ratio = if b_inf > 0.0 {
                (a_inf * x_inf) / b_inf
            } else {
                f64::INFINITY
            };
            if !rel_res.is_finite()
                || !sol_ratio.is_finite()
                || rel_res > 1.0e-2
                || sol_ratio > 1.0e13
            {
                return Err(LuError::NumericalBreakdown(format!(
                    "FP32 singularity probe failed (min={min_abs_pivot:e}, max={max_abs_pivot:e}, rel_res={rel_res:e}, sol_ratio={sol_ratio:e}); exact FP64 check required"
                )));
            }
        } else {
            solve_fp32_once_par_ws(factors, &b_probe, &mut x_probe, false, pool, &mut probe_ws)
                .map_err(|_| {
                    LuError::NumericalBreakdown(format!(
                        "FP32 refactor singularity probe failed (min={min_abs_pivot:e}, max={max_abs_pivot:e}); exact FP64 check required"
                    ))
                })?;
            let mut z_inf = 0.0_f64;
            for &v in &probe_ws.z_f32[..n] {
                let fv = v as f64;
                if !fv.is_finite() {
                    z_inf = f64::INFINITY;
                    break;
                }
                let av = fv.abs();
                if av > z_inf {
                    z_inf = av;
                }
            }
            if !z_inf.is_finite() || z_inf > 1.0e6 {
                return Err(LuError::NumericalBreakdown(format!(
                    "FP32 refactor singularity probe blew up (min={min_abs_pivot:e}, max={max_abs_pivot:e}, z_inf={z_inf:e}); exact FP64 check required"
                )));
            }
        }
    }

    Ok(())
}

// ============================================================================
// FP32 Triangular Solves (Single-RHS with k=1,2 Fast Paths, Transpose, Multi-RHS BLAS-3)
// with Dynamic FP64 RHS Normalization (Zero FP32 Subnormal Underflow)
// ============================================================================

// A nonzero subnormal peak can have an infinite reciprocal. Direct
// division still produces a bounded ratio in that case, including at zero.
fn normalize_rhs(values: &[f64], peak: f64, dst: &mut [f32]) -> Result<(), LuError> {
    debug_assert_eq!(values.len(), dst.len());
    if !peak.is_finite() {
        return Err(LuError::NumericalBreakdown(
            "non-finite scaled RHS in FP32 solve".into(),
        ));
    }
    if peak == 0. {
        dst.fill(0.);
    } else {
        let inv = 1. / peak;
        if inv.is_finite() {
            for (out, x) in dst.iter_mut().zip(values) {
                *out = (*x * inv) as f32;
            }
        } else {
            for (out, x) in dst.iter_mut().zip(values) {
                *out = (*x / peak) as f32;
            }
        }
    }
    Ok(())
}

/// Single-RHS FP32 triangular solve `M x = b` (or `M x = D_r^{-1} b` when `!apply_row_scale`).
pub fn solve_fp32_once_ws(
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_fp32_once_ws dimension mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = factors.max_front_m.max(factors.max_front_n);
    ws.ensure_fp32_single(n, max_f);

    // 1. Apply row scaling + perm_r in f64, computing rhs_scale = ||y||_inf for f32 normalization.
    let use_rs = apply_row_scale && factors.row_scale.len() == n;
    let mut rhs_scale = 0.0_f64;
    if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            let v = factors.row_scale[orig] * b[orig];
            ws.y[i] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    } else {
        for i in 0..n {
            let v = b[factors.perm_r[i]];
            ws.y[i] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    }
    if rhs_scale == 0.0 {
        x.fill(0.0);
        return Ok(());
    }
    normalize_rhs(&ws.y[..n], rhs_scale, &mut ws.y_f32[..n])?;

    // 2. Forward substitution L * y = y (bottom-up postorder, with k=1,2 unrolled fast paths).
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        if k == 1 {
            let y0 = ws.y_f32[f.front_rows[0]];
            if m2 > 0 && y0 != 0.0 {
                let l21 = &f.lu_panel[1..m_f];
                for i in 0..m2 {
                    ws.y_f32[f.front_rows[1 + i]] -= l21[i] * y0;
                }
            }
            continue;
        }
        if k == 2 {
            let y0 = ws.y_f32[f.front_rows[0]];
            let y1 = ws.y_f32[f.front_rows[1]] - f.lu_panel[1] * y0;
            ws.y_f32[f.front_rows[1]] = y1;
            if m2 > 0 {
                let c0 = &f.lu_panel[2..m_f];
                let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                for i in 0..m2 {
                    ws.y_f32[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                }
            }
            continue;
        }

        let y1 = &mut ws.front_f32_a[..k];
        for r in 0..k {
            y1[r] = ws.y_f32[f.front_rows[r]];
        }
        strsv_lower_unit(k, &f.lu_panel, m_f, y1);
        for r in 0..k {
            ws.y_f32[f.front_rows[r]] = y1[r];
        }

        if m2 > 0 {
            let upd = &mut ws.front_f32_b[..m2];
            upd.fill(0.0);
            sgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
            for i in 0..m2 {
                ws.y_f32[f.front_rows[k + i]] += upd[i];
            }
        }
    }

    // 3. Backward substitution U * z = y (top-down reverse postorder, with k=1,2 fast paths).
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        if k == 1 {
            let mut w0 = ws.y_f32[f.front_rows[0]];
            for j in 0..n2 {
                w0 -= f.u12[j] * ws.z_f32[f.front_cols[1 + j]];
            }
            ws.z_f32[f.front_cols[0]] = w0 / f.lu_panel[0];
            continue;
        }
        if k == 2 {
            let mut w0 = ws.y_f32[f.front_rows[0]];
            let mut w1 = ws.y_f32[f.front_rows[1]];
            for j in 0..n2 {
                let zj = ws.z_f32[f.front_cols[2 + j]];
                w0 -= f.u12[2 * j] * zj;
                w1 -= f.u12[2 * j + 1] * zj;
            }
            let z1 = w1 / f.lu_panel[m_f + 1];
            let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
            ws.z_f32[f.front_cols[0]] = z0;
            ws.z_f32[f.front_cols[1]] = z1;
            continue;
        }

        let w1 = &mut ws.front_f32_a[..k];
        for r in 0..k {
            w1[r] = ws.y_f32[f.front_rows[r]];
        }

        if n2 > 0 {
            let z2 = &mut ws.front_f32_b[..n2];
            for j in 0..n2 {
                z2[j] = ws.z_f32[f.front_cols[k + j]];
            }
            sgemv_n_sub(k, n2, &f.u12, k, z2, w1);
        }

        strsv_upper(k, &f.lu_panel, m_f, w1);
        for r in 0..k {
            ws.z_f32[f.front_cols[r]] = w1[r];
        }
    }

    // 4. Unpermute via perm_c, undo rhs_scale, and apply column scaling D_c in f64.
    let use_cs = factors.col_scale.len() == n;
    if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            x[orig] = factors.col_scale[orig] * ((ws.z_f32[j] as f64) * rhs_scale);
        }
    } else {
        for j in 0..n {
            x[factors.perm_c[j]] = (ws.z_f32[j] as f64) * rhs_scale;
        }
    }

    Ok(())
}

/// Two-level parallel single-RHS FP32 triangular solve `M x = b` using `SolveSchedule` and
/// `DagPool` (mirroring FP64's `solve_multifrontal_once_par_ws`), with dynamic `f64` RHS
/// normalization to avoid `f32` subnormal underflow during IR/GMRES-IR.
pub fn solve_fp32_once_par_ws(
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_row_scale: bool,
    pool: &DagPool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    if pool.num_threads() <= 1 {
        return solve_fp32_once_ws(factors, b, x, apply_row_scale, ws);
    }
    let Some(sched) = factors.solve_sched.as_ref() else {
        return solve_fp32_once_ws(factors, b, x, apply_row_scale, ws);
    };

    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_fp32_once_par_ws dimension mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = factors.max_front_m.max(factors.max_front_n);
    let n_threads = pool.num_threads();
    sched.check_shape(n, factors.fronts.len())?;
    let num_p = sched.p_orig_row.len();
    ws.ensure_fp32_single(n, max_f);

    // 1. Apply row scaling + perm_r in f64 and normalize into `ws.y_f32`.
    let use_rs = apply_row_scale && factors.row_scale.len() == n;
    let mut rhs_scale = 0.0_f64;
    if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            let v = factors.row_scale[orig] * b[orig];
            ws.y[i] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    } else {
        for i in 0..n {
            let v = b[factors.perm_r[i]];
            ws.y[i] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    }
    if rhs_scale == 0.0 {
        x.fill(0.0);
        return Ok(());
    }
    if !rhs_scale.is_finite() {
        return Err(LuError::NumericalBreakdown(
            "non-finite scaled RHS in parallel FP32 solve".into(),
        ));
    }

    let inv_scale = 1.0 / rhs_scale;
    if n >= 262_144 && inv_scale.is_finite() {
        let src = &ws.y[..n];
        crate::parallel::for_chunks_mut(
            pool,
            &mut ws.y_f32[..n],
            n.div_ceil(n_threads).max(4096),
            |i0, dst| {
                for (v, &y) in dst.iter_mut().zip(&src[i0..]) {
                    *v = (y * inv_scale) as f32;
                }
            },
        );
    } else {
        normalize_rhs(&ws.y[..n], rhs_scale, &mut ws.y_f32[..n])?;
    }

    // 2. Phase F1: Parallel independent leaf subtrees (forward L solve).
    if !sched.leaf_ranges.is_empty() {
        ws.par32.prepare(n_threads, num_p, max_f);
        ws.par32.clear(n_threads, num_p);

        let yp = Values::single(&mut ws.y_f32[..n]);
        let scratch = &ws.par32;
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
                strsv_lower_unit(k, &f.lu_panel, m_f, y1);
                for r in 0..k {
                    yp.write(f.front_rows[r], y1[r]);
                }

                if m2 > 0 {
                    let upd = &mut my_fb[..m2];
                    upd.fill(0.0);
                    sgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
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

        for t in 0..n_threads {
            let acc = &ws.par32.local(t).acc[..num_p];
            for pid in 0..num_p {
                let v = acc[pid];
                if v != 0.0 {
                    ws.y_f32[sched.p_orig_row[pid]] += v;
                }
            }
        }
    }

    // 3. Phase F2: Top-tree forward substitution with depth-level parallel waves + parallel BLAS-2.
    if !sched.top_levels.is_empty() {
        ws.par32.prepare(n_threads, num_p, max_f);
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
                    ws.par32.clear(n_threads, prefix_d);
                }
                let yp = Values::single(&mut ws.y_f32[..n]);
                let scratch = &ws.par32;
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
                    strsv_lower_unit(k, &f.lu_panel, m_f, y1);
                    for r in 0..k {
                        yp.write(f.front_rows[r], y1[r]);
                    }
                    if m2 > 0 {
                        let upd = &mut my_fb[..m2];
                        upd.fill(0.0);
                        sgemv_n_sub(m2, k, &f.lu_panel[k..], m_f, y1, upd);
                        for i in 0..m2 {
                            let pid = p_row_id[f.front_rows[k + i]] as usize;
                            my_p_acc[pid] += upd[i];
                        }
                    }
                });

                if prefix_d > 0 {
                    for t in 0..n_threads {
                        let acc = &ws.par32.local(t).acc[..prefix_d];
                        for pid in 0..prefix_d {
                            let v = acc[pid];
                            if v != 0.0 {
                                ws.y_f32[sched.p_orig_row[pid]] += v;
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
                        let y0 = ws.y_f32[f.front_rows[0]];
                        if m2 > 0 && y0 != 0.0 {
                            let l21 = &f.lu_panel[1..m_f];
                            for i in 0..m2 {
                                ws.y_f32[f.front_rows[1 + i]] -= l21[i] * y0;
                            }
                        }
                        continue;
                    }
                    if k == 2 {
                        let y0 = ws.y_f32[f.front_rows[0]];
                        let y1 = ws.y_f32[f.front_rows[1]] - f.lu_panel[1] * y0;
                        ws.y_f32[f.front_rows[1]] = y1;
                        if m2 > 0 {
                            let c0 = &f.lu_panel[2..m_f];
                            let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                            for i in 0..m2 {
                                ws.y_f32[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                            }
                        }
                        continue;
                    }
                    let y1 = &mut ws.front_f32_a[..k];
                    for r in 0..k {
                        y1[r] = ws.y_f32[f.front_rows[r]];
                    }
                    strsv_lower_unit_par(k, &f.lu_panel, m_f, y1, pool);
                    for r in 0..k {
                        ws.y_f32[f.front_rows[r]] = y1[r];
                    }
                    if m2 > 0 {
                        let upd = &mut ws.front_f32_b[..m2];
                        upd.fill(0.0);
                        sgemv_n_sub_par(m2, k, &f.lu_panel[k..], m_f, y1, upd, pool);
                        for i in 0..m2 {
                            ws.y_f32[f.front_rows[k + i]] += upd[i];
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
                let y0 = ws.y_f32[f.front_rows[0]];
                if m2 > 0 && y0 != 0.0 {
                    let l21 = &f.lu_panel[1..m_f];
                    for i in 0..m2 {
                        ws.y_f32[f.front_rows[1 + i]] -= l21[i] * y0;
                    }
                }
                continue;
            }
            if k == 2 {
                let y0 = ws.y_f32[f.front_rows[0]];
                let y1 = ws.y_f32[f.front_rows[1]] - f.lu_panel[1] * y0;
                ws.y_f32[f.front_rows[1]] = y1;
                if m2 > 0 {
                    let c0 = &f.lu_panel[2..m_f];
                    let c1 = &f.lu_panel[m_f + 2..2 * m_f];
                    for i in 0..m2 {
                        ws.y_f32[f.front_rows[2 + i]] -= c0[i] * y0 + c1[i] * y1;
                    }
                }
                continue;
            }
            let y1 = &mut ws.front_f32_a[..k];
            for r in 0..k {
                y1[r] = ws.y_f32[f.front_rows[r]];
            }
            strsv_lower_unit_par(k, &f.lu_panel, m_f, y1, pool);
            for r in 0..k {
                ws.y_f32[f.front_rows[r]] = y1[r];
            }
            if m2 > 0 {
                let upd = &mut ws.front_f32_b[..m2];
                upd.fill(0.0);
                sgemv_n_sub_par(m2, k, &f.lu_panel[k..], m_f, y1, upd, pool);
                for i in 0..m2 {
                    ws.y_f32[f.front_rows[k + i]] += upd[i];
                }
            }
        }
    }

    // 4. Phase B1: Top-tree backward substitution with depth-level parallel waves.
    if !sched.top_levels.is_empty() {
        for d in 0..sched.top_levels.len() {
            let level = &sched.top_levels[d];
            if level.is_empty() {
                continue;
            }
            let weights = &sched.top_level_weights[d];
            let level_work: f64 = weights.iter().sum();

            if level.len() >= 2 && level_work >= 131_072.0 {
                let y = &ws.y_f32[..n];
                let zp = Values::single(&mut ws.z_f32[..n]);
                let scratch = &ws.par32;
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
                        sgemv_n_sub(k, n2, &f.u12, k, z2, w1);
                    }
                    strsv_upper(k, &f.lu_panel, m_f, w1);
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
                        let mut w0 = ws.y_f32[f.front_rows[0]];
                        for j in 0..n2 {
                            w0 -= f.u12[j] * ws.z_f32[f.front_cols[1 + j]];
                        }
                        ws.z_f32[f.front_cols[0]] = w0 / f.lu_panel[0];
                        continue;
                    }
                    if k == 2 {
                        let mut w0 = ws.y_f32[f.front_rows[0]];
                        let mut w1 = ws.y_f32[f.front_rows[1]];
                        for j in 0..n2 {
                            let zj = ws.z_f32[f.front_cols[2 + j]];
                            w0 -= f.u12[2 * j] * zj;
                            w1 -= f.u12[2 * j + 1] * zj;
                        }
                        let z1 = w1 / f.lu_panel[m_f + 1];
                        let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
                        ws.z_f32[f.front_cols[0]] = z0;
                        ws.z_f32[f.front_cols[1]] = z1;
                        continue;
                    }
                    let w1 = &mut ws.front_f32_a[..k];
                    for r in 0..k {
                        w1[r] = ws.y_f32[f.front_rows[r]];
                    }
                    if n2 > 0 {
                        let z2 = &mut ws.front_f32_b[..n2];
                        for j in 0..n2 {
                            z2[j] = ws.z_f32[f.front_cols[k + j]];
                        }
                        sgemv_n_sub_par(k, n2, &f.u12, k, z2, w1, pool);
                    }
                    strsv_upper_par(k, &f.lu_panel, m_f, w1, pool);
                    for r in 0..k {
                        ws.z_f32[f.front_cols[r]] = w1[r];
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
                let mut w0 = ws.y_f32[f.front_rows[0]];
                for j in 0..n2 {
                    w0 -= f.u12[j] * ws.z_f32[f.front_cols[1 + j]];
                }
                ws.z_f32[f.front_cols[0]] = w0 / f.lu_panel[0];
                continue;
            }
            if k == 2 {
                let mut w0 = ws.y_f32[f.front_rows[0]];
                let mut w1 = ws.y_f32[f.front_rows[1]];
                for j in 0..n2 {
                    let zj = ws.z_f32[f.front_cols[2 + j]];
                    w0 -= f.u12[2 * j] * zj;
                    w1 -= f.u12[2 * j + 1] * zj;
                }
                let z1 = w1 / f.lu_panel[m_f + 1];
                let z0 = (w0 - f.lu_panel[m_f] * z1) / f.lu_panel[0];
                ws.z_f32[f.front_cols[0]] = z0;
                ws.z_f32[f.front_cols[1]] = z1;
                continue;
            }
            let w1 = &mut ws.front_f32_a[..k];
            for r in 0..k {
                w1[r] = ws.y_f32[f.front_rows[r]];
            }
            if n2 > 0 {
                let z2 = &mut ws.front_f32_b[..n2];
                for j in 0..n2 {
                    z2[j] = ws.z_f32[f.front_cols[k + j]];
                }
                sgemv_n_sub_par(k, n2, &f.u12, k, z2, w1, pool);
            }
            strsv_upper_par(k, &f.lu_panel, m_f, w1, pool);
            for r in 0..k {
                ws.z_f32[f.front_cols[r]] = w1[r];
            }
        }
    }

    // 5. Phase B2: Parallel independent leaf subtrees (backward U solve).
    if !sched.leaf_ranges.is_empty() {
        let y = &ws.y_f32[..n];
        let zp = Values::single(&mut ws.z_f32[..n]);
        let scratch = &ws.par32;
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
                    sgemv_n_sub(k, n2, &f.u12, k, z2, w1);
                }
                strsv_upper(k, &f.lu_panel, m_f, w1);
                for r in 0..k {
                    zp.write(f.front_cols[r], w1[r]);
                }
            }
        });
    }

    // 6. Unpermute via perm_c, undo rhs_scale, and apply column scaling D_c in f64.
    let use_cs = factors.col_scale.len() == n;
    if n >= 262_144 {
        let dst = Values::double(x);
        let z = &ws.z_f32[..n];
        let perm = &factors.perm_c;
        let scale = &factors.col_scale;
        pool.parallel_for_chunks(n, n.div_ceil(n_threads).max(4096), |j0, j1| {
            for j in j0..j1 {
                let orig = perm[j];
                let val = f64::from(z[j]) * rhs_scale;
                dst.write(orig, if use_cs { scale[orig] * val } else { val });
            }
        });
    } else if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            x[orig] = factors.col_scale[orig] * ((ws.z_f32[j] as f64) * rhs_scale);
        }
    } else {
        for j in 0..n {
            x[factors.perm_c[j]] = (ws.z_f32[j] as f64) * rhs_scale;
        }
    }

    Ok(())
}

/// Single-RHS FP32 transpose solve `M^T x = b` (or `M^T x = D_c^{-1} b` when `!apply_col_scale`).
pub fn solve_fp32_transpose_once_ws(
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    apply_col_scale: bool,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    if b.len() != n || x.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "solve_fp32_transpose_once_ws dimension mismatch: n={n}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = factors.max_front_m.max(factors.max_front_n);
    ws.ensure_fp32_single(n, max_f);

    let use_cs = apply_col_scale && factors.col_scale.len() == n;
    let mut rhs_scale = 0.0_f64;
    if use_cs {
        for j in 0..n {
            let orig = factors.perm_c[j];
            let v = factors.col_scale[orig] * b[orig];
            ws.y[j] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    } else {
        for j in 0..n {
            let v = b[factors.perm_c[j]];
            ws.y[j] = v;
            let av = v.abs();
            if av > rhs_scale {
                rhs_scale = av;
            }
        }
    }
    if rhs_scale == 0.0 {
        x.fill(0.0);
        return Ok(());
    }
    normalize_rhs(&ws.y[..n], rhs_scale, &mut ws.z_f32[..n])?;

    // 2. Forward U^T solve (with k=1,2 unrolled fast paths)
    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        if k == 1 {
            let t0 = ws.z_f32[f.front_cols[0]] / f.lu_panel[0];
            ws.y_f32[f.front_rows[0]] = t0;
            if n2 > 0 && t0 != 0.0 {
                for j in 0..n2 {
                    ws.z_f32[f.front_cols[1 + j]] -= f.u12[j] * t0;
                }
            }
            continue;
        }
        if k == 2 {
            let t0 = ws.z_f32[f.front_cols[0]] / f.lu_panel[0];
            let t1 = (ws.z_f32[f.front_cols[1]] - f.lu_panel[m_f] * t0) / f.lu_panel[m_f + 1];
            ws.y_f32[f.front_rows[0]] = t0;
            ws.y_f32[f.front_rows[1]] = t1;
            for j in 0..n2 {
                ws.z_f32[f.front_cols[2 + j]] -= f.u12[2 * j] * t0 + f.u12[2 * j + 1] * t1;
            }
            continue;
        }

        let t1 = &mut ws.front_f32_a[..k];
        for r in 0..k {
            t1[r] = ws.z_f32[f.front_cols[r]];
        }
        strsv_upper_t(k, &f.lu_panel, m_f, t1);
        for r in 0..k {
            ws.y_f32[f.front_rows[r]] = t1[r];
        }

        if n2 > 0 {
            let upd = &mut ws.front_f32_b[..n2];
            upd.fill(0.0);
            sgemv_t_sub(k, n2, &f.u12, k, t1, upd);
            for j in 0..n2 {
                ws.z_f32[f.front_cols[k + j]] += upd[j];
            }
        }
    }

    // 3. Backward L^T solve (with k=1,2 unrolled fast paths)
    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        if k == 1 {
            let mut v0 = ws.y_f32[f.front_rows[0]];
            let l21 = &f.lu_panel[1..m_f];
            for i in 0..m2 {
                v0 -= l21[i] * ws.y_f32[f.front_rows[1 + i]];
            }
            ws.y_f32[f.front_rows[0]] = v0;
            continue;
        }
        if k == 2 {
            let mut v0 = ws.y_f32[f.front_rows[0]];
            let mut v1 = ws.y_f32[f.front_rows[1]];
            let c0 = &f.lu_panel[2..m_f];
            let c1 = &f.lu_panel[m_f + 2..2 * m_f];
            for i in 0..m2 {
                let yv = ws.y_f32[f.front_rows[2 + i]];
                v0 -= c0[i] * yv;
                v1 -= c1[i] * yv;
            }
            v0 -= f.lu_panel[1] * v1;
            ws.y_f32[f.front_rows[0]] = v0;
            ws.y_f32[f.front_rows[1]] = v1;
            continue;
        }

        let v1 = &mut ws.front_f32_a[..k];
        for r in 0..k {
            v1[r] = ws.y_f32[f.front_rows[r]];
        }

        if m2 > 0 {
            let v2 = &mut ws.front_f32_b[..m2];
            for i in 0..m2 {
                v2[i] = ws.y_f32[f.front_rows[k + i]];
            }
            sgemv_t_sub(m2, k, &f.lu_panel[k..], m_f, v2, v1);
        }

        strsv_lower_unit_t(k, &f.lu_panel, m_f, v1);
        for r in 0..k {
            ws.y_f32[f.front_rows[r]] = v1[r];
        }
    }

    let use_rs = factors.row_scale.len() == n;
    if use_rs {
        for i in 0..n {
            let orig = factors.perm_r[i];
            x[orig] = factors.row_scale[orig] * ((ws.y_f32[i] as f64) * rhs_scale);
        }
    } else {
        for i in 0..n {
            x[factors.perm_r[i]] = (ws.y_f32[i] as f64) * rhs_scale;
        }
    }

    Ok(())
}

/// Multi-RHS BLAS-3 FP32 solve `M X = B` (`nrhs` column-major RHS vectors of length `n`).
pub fn solve_fp32_multi_rhs_once_ws(
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_fp32_multi_rhs_once_ws mismatch: n={n}, nrhs={nrhs}, b={}, x={}",
            b.len(),
            x.len()
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_fp32_once_ws(factors, b, x, true, ws);
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = factors.max_front_m.max(factors.max_front_n);
    ws.ensure_fp32_batch(n, max_f, nrhs);

    let use_rs = factors.row_scale.len() == n;
    for c in 0..nrhs {
        let b_col = &b[c * n..(c + 1) * n];
        let mut col_scale = 0.0_f64;
        for i in 0..n {
            let orig = factors.perm_r[i];
            let v = if use_rs {
                factors.row_scale[orig] * b_col[orig]
            } else {
                b_col[orig]
            };
            ws.y[i] = v;
            let av = v.abs();
            if av > col_scale {
                col_scale = av;
            }
        }
        ws.rhs_scales[c] = col_scale;
        let dst = &mut ws.batch_y_f32[c * n..(c + 1) * n];
        normalize_rhs(&ws.y[..n], col_scale, dst)?;
    }

    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        let y1 = &mut ws.batch_front_f32_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y_f32[c * n..(c + 1) * n];
            let dst = &mut y1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }
        strsm_left_lower_unit(k, nrhs, &f.lu_panel, m_f, y1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y_f32[c * n..(c + 1) * n];
            let src = &y1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }

        if m2 > 0 {
            let upd = &mut ws.batch_front_f32_b[..m2 * nrhs];
            upd.fill(0.0);
            sgemm_sub(m2, nrhs, k, &f.lu_panel[k..], m_f, y1, k, upd, m2);
            for c in 0..nrhs {
                let dst = &mut ws.batch_y_f32[c * n..(c + 1) * n];
                let u_col = &upd[c * m2..(c + 1) * m2];
                for i in 0..m2 {
                    dst[f.front_rows[k + i]] += u_col[i];
                }
            }
        }
    }

    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        let w1 = &mut ws.batch_front_f32_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y_f32[c * n..(c + 1) * n];
            let dst = &mut w1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }

        if n2 > 0 {
            let z2 = &mut ws.batch_front_f32_b[..n2 * nrhs];
            for c in 0..nrhs {
                let src = &ws.batch_z_f32[c * n..(c + 1) * n];
                let dst = &mut z2[c * n2..(c + 1) * n2];
                for j in 0..n2 {
                    dst[j] = src[f.front_cols[k + j]];
                }
            }
            sgemm_sub(k, nrhs, n2, &f.u12, k, z2, n2, w1, k);
        }

        strsm_left_upper(k, nrhs, &f.lu_panel, m_f, w1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_z_f32[c * n..(c + 1) * n];
            let src = &w1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_cols[r]] = src[r];
            }
        }
    }

    let use_cs = factors.col_scale.len() == n;
    for c in 0..nrhs {
        let col_scale = ws.rhs_scales[c];
        let x_col = &mut x[c * n..(c + 1) * n];
        if col_scale == 0.0 {
            x_col.fill(0.0);
            continue;
        }
        let z_col = &ws.batch_z_f32[c * n..(c + 1) * n];
        for j in 0..n {
            let orig = factors.perm_c[j];
            let val = (z_col[j] as f64) * col_scale;
            x_col[orig] = if use_cs {
                factors.col_scale[orig] * val
            } else {
                val
            };
        }
    }

    Ok(())
}

/// Multi-RHS BLAS-3 FP32 transpose solve `M^T X = B` (`nrhs` column-major RHS vectors).
pub fn solve_fp32_transpose_multi_rhs_once_ws(
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) -> Result<(), LuError> {
    let n = factors.n;
    let total = n.saturating_mul(nrhs);
    if b.len() != total || x.len() != total {
        return Err(LuError::DimensionMismatch(format!(
            "solve_fp32_transpose_multi_rhs_once_ws mismatch: n={n}, nrhs={nrhs}"
        )));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if nrhs == 1 {
        return solve_fp32_transpose_once_ws(factors, b, x, true, ws);
    }
    check_rhs_finite(b)?;
    factors.check_factored()?;

    let max_f = factors.max_front_m.max(factors.max_front_n);
    ws.ensure_fp32_batch(n, max_f, nrhs);

    let use_cs = factors.col_scale.len() == n;
    for c in 0..nrhs {
        let b_col = &b[c * n..(c + 1) * n];
        let mut col_scale = 0.0_f64;
        for j in 0..n {
            let orig = factors.perm_c[j];
            let v = if use_cs {
                factors.col_scale[orig] * b_col[orig]
            } else {
                b_col[orig]
            };
            ws.y[j] = v;
            let av = v.abs();
            if av > col_scale {
                col_scale = av;
            }
        }
        ws.rhs_scales[c] = col_scale;
        let dst = &mut ws.batch_z_f32[c * n..(c + 1) * n];
        normalize_rhs(&ws.y[..n], col_scale, dst)?;
    }

    for f in &factors.fronts {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let n2 = f.n_f - k;

        let t1 = &mut ws.batch_front_f32_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_z_f32[c * n..(c + 1) * n];
            let dst = &mut t1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_cols[r]];
            }
        }
        strsm_left_upper_t(k, nrhs, &f.lu_panel, m_f, t1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y_f32[c * n..(c + 1) * n];
            let src = &t1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }

        if n2 > 0 {
            let upd = &mut ws.batch_front_f32_b[..n2 * nrhs];
            upd.fill(0.0);
            sgemm_sub_tn(n2, nrhs, k, &f.u12, k, t1, k, upd, n2);
            for c in 0..nrhs {
                let dst = &mut ws.batch_z_f32[c * n..(c + 1) * n];
                let u_col = &upd[c * n2..(c + 1) * n2];
                for j in 0..n2 {
                    dst[f.front_cols[k + j]] += u_col[j];
                }
            }
        }
    }

    for f in factors.fronts.iter().rev() {
        let k = f.k_elim;
        if k == 0 {
            continue;
        }
        let m_f = f.m_f;
        let m2 = m_f - k;

        let v1 = &mut ws.batch_front_f32_a[..k * nrhs];
        for c in 0..nrhs {
            let src = &ws.batch_y_f32[c * n..(c + 1) * n];
            let dst = &mut v1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[r] = src[f.front_rows[r]];
            }
        }

        if m2 > 0 {
            let v2 = &mut ws.batch_front_f32_b[..m2 * nrhs];
            for c in 0..nrhs {
                let src = &ws.batch_y_f32[c * n..(c + 1) * n];
                let dst = &mut v2[c * m2..(c + 1) * m2];
                for i in 0..m2 {
                    dst[i] = src[f.front_rows[k + i]];
                }
            }
            sgemm_sub_tn(k, nrhs, m2, &f.lu_panel[k..], m_f, v2, m2, v1, k);
        }

        strsm_left_lower_unit_t(k, nrhs, &f.lu_panel, m_f, v1, k);
        for c in 0..nrhs {
            let dst = &mut ws.batch_y_f32[c * n..(c + 1) * n];
            let src = &v1[c * k..(c + 1) * k];
            for r in 0..k {
                dst[f.front_rows[r]] = src[r];
            }
        }
    }

    let use_rs = factors.row_scale.len() == n;
    for c in 0..nrhs {
        let col_scale = ws.rhs_scales[c];
        let x_col = &mut x[c * n..(c + 1) * n];
        if col_scale == 0.0 {
            x_col.fill(0.0);
            continue;
        }
        let y_col = &ws.batch_y_f32[c * n..(c + 1) * n];
        for i in 0..n {
            let orig = factors.perm_r[i];
            let val = (y_col[i] as f64) * col_scale;
            x_col[orig] = if use_rs {
                factors.row_scale[orig] * val
            } else {
                val
            };
        }
    }

    Ok(())
}

impl LinearFactor for Fp32LuFactors {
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
        solve_fp32_once_ws(self, b, x, apply_row_scale, ws)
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
                solve_fp32_once_par_ws(self, b, x, apply_row_scale, p, ws)
            }
            _ => solve_fp32_once_ws(self, b, x, apply_row_scale, ws),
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
        solve_fp32_transpose_once_ws(self, b, x, apply_col_scale, ws)
    }

    #[inline]
    fn solve_multi_rhs_once_ws(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), LuError> {
        solve_fp32_multi_rhs_once_ws(self, b, x, nrhs, ws)
    }
}

/// Optional adapter allowing `KluBlockFactors` to plug `Fp32LuFactors` into giant BTF diagonal
/// blocks (such as `ecl32`'s 42k block) via `LargeBlockFactor`.
#[derive(Debug)]
pub struct Fp32BlockFactor<P = SymbolicLu> {
    pub symbolic: P,
    pub factors: Fp32LuFactors,
    pub workspace: Fp32FactorWorkspace,
}

// The existing standalone adapter owns its symbolic plan. A solver with
// BTF analysis shares the immutable plan and scatter map across refactors.
trait BlockPlan: std::fmt::Debug + Send + Sync + 'static {
    fn parts(&self) -> (&SymbolicLu, Option<&UnsymPermMap>);
}
impl BlockPlan for SymbolicLu {
    fn parts(&self) -> (&SymbolicLu, Option<&UnsymPermMap>) {
        (self, None)
    }
}
// A type alias for a tuple would let callers select the private
// fast path by supplying their own pair of independently edited Arcs.
#[derive(Debug)]
pub(crate) struct SharedPlan(Arc<SymbolicLu>, Arc<UnsymPermMap>);
impl BlockPlan for SharedPlan {
    fn parts(&self) -> (&SymbolicLu, Option<&UnsymPermMap>) {
        (&self.0, Some(&self.1))
    }
}
pub(crate) type SharedFp32Block = Fp32BlockFactor<SharedPlan>;

pub(crate) fn factor_dominant_block(
    a: &CscMatrix,
    pre: &crate::numeric::multifrontal::PreAnalyzedMfBlock,
    opts: &LuOptions,
    pool: &DagPool,
) -> Result<Box<dyn LargeBlockFactor>, LuError> {
    let mut workspace = Fp32FactorWorkspace::with_threads(pool.num_threads());
    let factors = factor_with_layout(
        a,
        &pre.symbolic,
        Layout::Block(pre),
        opts,
        pool,
        &mut workspace,
        Some(&pre.perm_map),
    )?;
    Ok(Box::new(Fp32BlockFactor {
        symbolic: SharedPlan(Arc::clone(&pre.symbolic), Arc::clone(&pre.perm_map)),
        factors,
        workspace,
    }))
}

impl<P: BlockPlan> LargeBlockFactor for Fp32BlockFactor<P> {
    fn symbolic_est_flops(&self) -> Option<f64> {
        Some(self.symbolic.parts().0.est_flops)
    }
    fn dim(&self) -> usize {
        self.factors.n
    }
    fn nnz_l(&self) -> usize {
        self.factors.stats.nnz_l
    }
    fn nnz_u(&self) -> usize {
        self.factors.stats.nnz_u
    }
    fn flops(&self) -> f64 {
        self.factors.stats.flops_factor
    }
    fn tiny_pivots(&self) -> usize {
        self.factors.stats.tiny_pivots
    }
    fn delayed_pivots(&self) -> usize {
        self.factors.stats.delayed_pivots
    }
    fn num_supernodes(&self) -> usize {
        self.factors.stats.num_supernodes
    }
    fn solve_into(&self, rhs: &[f64], x: &mut [f64], _work: &mut [f64]) -> Result<(), LuError> {
        let mut ws = SolveWorkspace::new();
        solve_fp32_once_ws(&self.factors, rhs, x, true, &mut ws)
    }
    fn solve_transpose_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        _work: &mut [f64],
    ) -> Result<(), LuError> {
        let mut ws = SolveWorkspace::new();
        solve_fp32_transpose_once_ws(&self.factors, rhs, x, true, &mut ws)
    }
    fn solve_multi_rhs_into(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
        _work: &mut [f64],
    ) -> Result<(), LuError> {
        let mut ws = SolveWorkspace::new();
        solve_fp32_multi_rhs_once_ws(&self.factors, rhs, sol, nrhs, &mut ws)
    }
    fn refactor_values(
        &mut self,
        values: &[f64],
        opts: &LuOptions,
        pool: &DagPool,
    ) -> Result<(), LuError> {
        let (symbolic, map) = self.symbolic.parts();
        refactor_fp32_using_plan(
            values,
            symbolic,
            &mut self.factors,
            opts,
            pool,
            &mut self.workspace,
            map,
        )
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ============================================================================
// FP32-Factor + Mandatory FP64 GMRES-IR Solve Entry Points
// ============================================================================

/// Solve `A x = b` using `Fp32LuFactors` with mandatory FP64 iterative refinement and
/// Carson-Higham right-preconditioned GMRES(20)-IR against the exact `f64` matrix `a`.
pub fn solve_fp32_with_gmres_ir(
    a: &CscMatrix,
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_fp32_with_gmres_ir_par(a, factors, b, x, opts, None, None, ws)
}

/// Parallel-aware [`solve_fp32_with_gmres_ir`] using `DagPool` across every triangular solve
/// and GMRES preconditioner application.
#[allow(clippy::too_many_arguments)]
pub fn solve_fp32_with_gmres_ir_par(
    a: &CscMatrix,
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    pool: Option<&DagPool>,
    mut cached_a_inf: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_mixed_ir(
        a,
        factors,
        b,
        x,
        opts,
        false,
        pool,
        &mut cached_a_inf,
        ws,
        false,
    )
}

/// Refine in the original coordinates, including off-diagonal entries
/// and FP64 blocks when the preconditioner is a mixed BTF factorization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_mixed_ir(
    a: &CscMatrix,
    factors: &dyn LinearFactor,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    transpose: bool,
    pool: Option<&DagPool>,
    cached_norm: &mut Option<f64>,
    ws: &mut SolveWorkspace,
    short_cycle: bool,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    let target = opts.ir_tol.min(FP32_IR_TARGET_TOL);
    let gmres_opts = GmresIrOptions {
        max_classical_ir_steps: opts.ir_max_iters.max(4),
        classical_stall_ratio: 0.25,
        ir_tol: target,
        gmres_trigger_tol: target,
        target_berr: 0.5 * target,
        gmres_restart: if short_cycle { 2 } else { 20 },
        max_gmres_outer_steps: if short_cycle { 1 } else { 8 },
        use_dd_residual: true,
        use_equilibrated_gmres: true,
        use_gmres_fallback: true,
        min_full_cycle_improvement: 10.0,
    };

    let (iters, berr, report) = solve_with_gmres_ir_core(
        a,
        factors,
        b,
        x,
        &gmres_opts,
        transpose,
        InitialSolve::Mixed,
        pool,
        cached_norm,
        ws,
    )?;
    if crate::symbolic::profile_enabled() {
        eprintln!("[FP32-IR] {report:?}");
    }
    if !fp32_ir_converged(berr, opts.ir_tol) {
        return Err(LuError::NumericalBreakdown(format!(
            "FP32-IR failed to reach tolerance {:e} (achieved berr={berr:e} after {iters} iters)",
            opts.ir_tol.min(FP32_IR_TARGET_TOL)
        )));
    }
    Ok((iters, berr, report))
}

/// Transpose solve `A^T x = b` using `Fp32LuFactors` with mandatory FP64 GMRES(20)-IR.
pub fn solve_fp32_transpose_with_gmres_ir(
    a: &CscMatrix,
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_fp32_transpose_with_gmres_ir_par(a, factors, b, x, opts, None, None, ws)
}

/// Parallel-aware [`solve_fp32_transpose_with_gmres_ir`].
#[allow(clippy::too_many_arguments)]
pub fn solve_fp32_transpose_with_gmres_ir_par(
    a: &CscMatrix,
    factors: &Fp32LuFactors,
    b: &[f64],
    x: &mut [f64],
    opts: &LuOptions,
    pool: Option<&DagPool>,
    mut cached_a_one: Option<f64>,
    ws: &mut SolveWorkspace,
) -> Result<(usize, f64, GmresIrReport), LuError> {
    solve_mixed_ir(
        a,
        factors,
        b,
        x,
        opts,
        true,
        pool,
        &mut cached_a_one,
        ws,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;
    use crate::ordering::compute_ordering_with_matching;
    use crate::preproc::preprocess_matrix;
    use crate::symbolic::analyze_symbolic;
    use crate::types::{OrderingStrategy, ScalingMode};

    fn build_conv_diff_2d(nx: usize, ny: usize, peclet: f64) -> CscMatrix {
        let n = nx * ny;
        let mut trip = TripletMatrix::with_capacity(n, n, 5 * n);
        let h = 1.0 / ((nx + 1) as f64);
        let beta = peclet * h;
        for y in 0..ny {
            for x in 0..nx {
                let id = y * nx + x;
                trip.push(id, id, 4.0 + 2.0 * beta);
                if x > 0 {
                    trip.push(id, id - 1, -1.0 - 2.0 * beta);
                }
                if x + 1 < nx {
                    trip.push(id, id + 1, -1.0);
                }
                if y > 0 {
                    trip.push(id, id - nx, -1.0 - beta);
                }
                if y + 1 < ny {
                    trip.push(id, id + nx, -1.0 + 0.25 * beta);
                }
            }
        }
        trip.to_csc().unwrap()
    }

    #[test]
    fn underflow_probe_ignores_padding_and_normal_values() {
        let n = 512;
        let ld = n + 63;
        let tiny = f32::from_bits(1);
        let mut front = vec![tiny; ld * n];
        for col in front.chunks_exact_mut(ld) {
            col[..n].fill(f32::MIN_POSITIVE);
        }
        front[0] = tiny;
        assert!(!underflowing_front(&front, ld, n));
        for col in front.chunks_exact_mut(ld) {
            col[..n / 2].fill(-tiny);
        }
        assert!(underflowing_front(&front[..(n - 1) * ld + n], ld, n));
    }

    #[test]
    fn fp32_rhs_normalization_handles_subnormal_peaks_and_scaled_overflow() {
        let n = 8;
        let mut trip = TripletMatrix::with_capacity(n, n, n);
        for i in 0..n {
            trip.push(i, i, 1.);
        }
        let a = trip.to_csc().unwrap();
        let matching = MatchingResult::identity(n);
        let opts = LuOptions {
            num_threads: 2,
            precision: PrecisionMode::Fp32Ir,
            ..Default::default()
        };
        let perm: Vec<_> = (0..n).collect();
        let sym = analyze_symbolic(&a, Some(&matching), &perm, &opts).unwrap();
        let pool = DagPool::new(2);
        let mut f = factor_multifrontal_fp32(&a, &sym, &matching, &opts, &pool).unwrap();
        let mut ws = SolveWorkspace::new();
        let mut b = vec![0.; 2 * n];
        b[0] = f64::from_bits(4);
        b[2] = -f64::from_bits(1);
        let mut x = vec![0.; 2 * n];
        solve_fp32_once_ws(&f, &b[..n], &mut x[..n], true, &mut ws).unwrap();
        assert_eq!(x, b);
        solve_fp32_once_par_ws(&f, &b[..n], &mut x[..n], true, &pool, &mut ws).unwrap();
        assert_eq!(x, b);
        solve_fp32_transpose_once_ws(&f, &b[..n], &mut x[..n], true, &mut ws).unwrap();
        assert_eq!(x, b);
        for solve in [
            solve_fp32_multi_rhs_once_ws,
            solve_fp32_transpose_multi_rhs_once_ws,
        ] {
            x.fill(f64::NAN);
            solve(&f, &b, &mut x, 2, &mut ws).unwrap();
            assert_eq!(x, b);
        }
        let mut work = Fp32FactorWorkspace::with_threads(2);
        let mut bad = a.values.clone();
        bad[1] = 0.;
        assert!(refactor_multifrontal_fp32(&bad, &sym, &mut f, &opts, &pool, &mut work).is_err());
        assert!(matches!(
            solve_fp32_once_ws(&f, &b[..n], &mut x[..n], true, &mut ws),
            Err(LuError::NumericalBreakdown(_))
        ));
        assert!(matches!(
            solve_fp32_transpose_multi_rhs_once_ws(&f, &b, &mut x, 2, &mut ws),
            Err(LuError::NumericalBreakdown(_))
        ));
        refactor_multifrontal_fp32(&a.values, &sym, &mut f, &opts, &pool, &mut work).unwrap();
        solve_fp32_multi_rhs_once_ws(&f, &b, &mut x, 2, &mut ws).unwrap();
        assert_eq!(x, b);
        f.row_scale[2] = 4.;
        f.col_scale[2] = 4.;
        b[n + 2] = f64::MAX / 2.;
        for solve in [
            solve_fp32_multi_rhs_once_ws,
            solve_fp32_transpose_multi_rhs_once_ws,
        ] {
            assert!(matches!(
                solve(&f, &b, &mut x, 2, &mut ws),
                Err(LuError::NumericalBreakdown(_))
            ));
        }
    }

    #[test]
    fn intermediate_btf_overflow_is_numerical_and_retries_in_double() {
        let side = 24usize;
        let large = side * side;
        let n = large + 2;
        let mut trip = TripletMatrix::with_capacity(n, n, 10 * n);
        for j in 0..large {
            let (x, y) = (j % side, j / side);
            for k in 0..large {
                if x.abs_diff(k % side) <= 1 && y.abs_diff(k / side) <= 1 {
                    trip.push(k + 1, j + 1, if j == k { 10. } else { -0.5 });
                }
            }
        }
        // A singleton on each side drives the intermediate RHS of the
        // large block out of range in N and T, respectively.
        trip.push(0, 0, 1.);
        trip.push(n - 1, n - 1, 1.);
        trip.push(0, 1, 4.);
        trip.push(1, n - 1, 4.);
        let a = trip.to_csc().unwrap();
        for op in 0..3 {
            let mut solver = crate::LuSolver::new(LuOptions {
                num_threads: 2,
                btf: crate::BtfMode::Force,
                scaling: crate::ScalingMode::None,
                precision: PrecisionMode::Fp32Ir,
                ..Default::default()
            });
            solver.factor(&a).unwrap();
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
            let mut b = vec![0.; 2 * n];
            b[0] = f64::INFINITY;
            assert!(matches!(
                solver.solve(&b[..n]),
                Err(LuError::InvalidMatrix(_))
            ));
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
            b[0] = 0.;
            b[[n - 1, 0, 2 * n - 1][op]] = f64::MAX / 2.;
            let Some(crate::SolverFactors::Hybrid(
                crate::numeric::multifrontal::HybridFactors::BtfKlu { factors, .. },
            )) = &solver.factors
            else {
                panic!("expected BTF factors")
            };
            let mut klu_ws = crate::numeric::klu_block::KluSolveWorkspace::new();
            let mut x = vec![0.; 2 * n];
            let failure = match op {
                0 => factors.solve_into(&b[..n], &mut x[..n], &mut klu_ws),
                1 => factors.solve_transpose_into(&b[..n], &mut x[..n], &mut klu_ws),
                _ => factors.solve_multi_rhs_into(&b, &mut x, 2, &mut klu_ws),
            };
            assert!(
                matches!(failure, Err(LuError::NumericalBreakdown(_))),
                "{failure:?}"
            );
            assert!(klu_ws.rhs_btf.len() >= n);
            factors
                .solve_into(&vec![1.; n], &mut x[..n], &mut klu_ws)
                .unwrap();
            assert!(x[..n].iter().all(|v| v.is_finite()));
            let error = match op {
                0 => solver.solve(&b[..n]),
                1 => solver.solve_transpose(&b[..n]),
                _ => solver.solve_multi_rhs(&b, 2),
            }
            .unwrap_err();
            assert!(matches!(error, LuError::NumericalBreakdown(_)), "{error:?}");
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp64Fallback);
            assert!(solver.solve(&vec![1.; n]).is_ok());
        }
    }

    #[test]
    fn mixed_diagonal_block_refines_the_full_btf_and_upgrades_on_rank_loss() {
        let side = 24usize;
        let large = side * side;
        let n = large + 64;
        let mut trip = TripletMatrix::with_capacity(n, n, 10 * n);
        for j in 0..large {
            let (x, y) = (j % side, j / side);
            for k in 0..large {
                if x.abs_diff(k % side) <= 1 && y.abs_diff(k / side) <= 1 {
                    trip.push(
                        k,
                        j,
                        if j == k {
                            10.
                        } else if j < k {
                            -0.875
                        } else {
                            -0.625
                        },
                    );
                }
            }
        }
        for j in large..n {
            trip.push(j, j, 1.2);
            trip.push(j - large, j, -0.25);
            if j > large {
                trip.push(j - 1, j, 0.2);
            }
        }
        let mut a = trip.to_csc().unwrap();
        let mut solver = crate::LuSolver::new(LuOptions {
            num_threads: 2,
            btf: crate::BtfMode::Force,
            precision: PrecisionMode::Fp32Ir,
            ..Default::default()
        });
        solver.factor(&a).unwrap();
        let b = (0..4 * n)
            .map(|i| (i as f64 * 0.7).sin())
            .collect::<Vec<_>>();
        for pass in 0..2 {
            if pass != 0 {
                for (p, value) in a.values.iter_mut().enumerate() {
                    *value *= 1. + 0.01 * (p as f64).cos();
                }
                solver.refactor_values(&a.values).unwrap();
            }
            assert_eq!(solver.stats().max_btf_block, large);
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
            let x = solver.solve(&b[..n]).unwrap();
            assert!(a.backward_error(&x, &b[..n]) <= FP32_IR_TARGET_TOL);
            let x = solver.solve_transpose(&b[..n]).unwrap();
            assert!(a.transpose().backward_error(&x, &b[..n]) <= FP32_IR_TARGET_TOL);
            let x = solver.solve_multi_rhs(&b, 4).unwrap();
            for (x, b) in x.chunks_exact(n).zip(b.chunks_exact(n)) {
                assert!(a.backward_error(x, b) <= FP32_IR_TARGET_TOL);
            }
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
        }

        // Two columns in the large block become identical in FP32 only.
        // Confirm with a fresh FP64 factorization of the entire BTF.
        let original = a.values.clone();
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                if i < 2 || j < 2 {
                    a.values[p] = if i < 2 && j < 2 {
                        if i == 1 && j == 1 { 1. + 1e-10 } else { 1. }
                    } else {
                        0.
                    };
                }
            }
        }
        solver.refactor_values(&a.values).unwrap();
        assert_eq!(solver.stats().precision_used, ActualPrecision::Fp64Fallback);
        let x = solver.solve(&b[..n]).unwrap();
        assert!(a.backward_error(&x, &b[..n]) <= 1e-12);
        solver.refactor_values(&original).unwrap();
        assert_eq!(solver.stats().precision_used, ActualPrecision::Fp64Fallback);
    }

    #[test]
    fn block_ir_keeps_a_usable_factor_under_a_loose_application_tolerance() {
        let a = build_conv_diff_2d(16, 16, 5.);
        let n = a.n_cols;
        let mut solver = crate::LuSolver::new(LuOptions {
            num_threads: 2,
            precision: PrecisionMode::Fp32Ir,
            ir_tol: 1e-4,
            ..Default::default()
        });
        solver.factor(&a).unwrap();
        assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
        let b = (0..n * 3)
            .map(|i| (i as f64 * 0.17).cos())
            .collect::<Vec<_>>();
        let x = solver.solve_multi_rhs(&b, 3).unwrap();
        assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
        for (x, b) in x.chunks_exact(n).zip(b.chunks_exact(n)) {
            assert!(a.backward_error(x, b) <= FP32_IR_TARGET_TOL);
        }
    }

    #[test]
    fn mixed_refinement_honors_tolerances_below_fifteen_digits() {
        let n = 256;
        let mut t = TripletMatrix::with_capacity(n, n, 3 * n);
        for j in 0..n {
            t.push(j, j, 3.8);
            t.push((j + 1) % n, j, -0.5);
            t.push((j + n - 1) % n, j, -0.1);
        }
        let a = t.to_csc().unwrap();
        let mut s = crate::LuSolver::analyze_and_factor(
            &a,
            LuOptions {
                num_threads: 2,
                precision: PrecisionMode::Fp32Ir,
                btf: crate::BtfMode::Off,
                ir_tol: 1e-16,
                ir_max_iters: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let b: Vec<_> = (0..n).map(|i| (i as f64 * 1.2).sin()).collect();
        for t in [false, true] {
            let x = if t {
                s.solve_transpose(&b)
            } else {
                s.solve(&b)
            }
            .unwrap();
            assert!(s.stats().backward_err <= 1e-16);
            assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
            assert!(
                (if t {
                    a.transpose().backward_error(&x, &b)
                } else {
                    a.backward_error(&x, &b)
                }) <= 3e-16
            );
        }
    }

    #[test]
    fn mixed_precision_accepts_only_the_requested_accuracy() {
        assert!(fp32_ir_converged(1e-13, 1e-12));
        assert!(!fp32_ir_converged(1e-13, 1e-14));
        assert!(!fp32_ir_converged(1e-9, 1e-6));
        assert!(!fp32_ir_converged(f64::NAN, 1e-12));
        assert!(fp32_ir_converged(0., 0.));
    }

    #[test]
    fn test_fp32_multifrontal_conv_diff_gmres_ir_and_refactor() {
        let a = build_conv_diff_2d(16, 16, 50.0);
        let n = a.n_cols;
        let matching = preprocess_matrix(&a, ScalingMode::Mc64).unwrap();
        let ord = compute_ordering_with_matching(
            &a,
            Some(&matching.row_to_col),
            OrderingStrategy::Auto,
            2,
        );
        let opts = LuOptions {
            precision: PrecisionMode::Fp32Ir,
            ir_tol: 1e-12,
            ..LuOptions::default()
        };
        let sym = analyze_symbolic(&a, Some(&matching), &ord.perm_c, &opts).unwrap();
        let pool = DagPool::new(4);

        let mut ws_fac = Fp32FactorWorkspace::with_threads(4);
        let mut factors =
            factor_multifrontal_fp32_with_ws(&a, &sym, &matching, &opts, &pool, &mut ws_fac)
                .unwrap();
        assert_eq!(factors.n, n);
        assert!(factors.stats.nnz_l > 0 && factors.stats.nnz_u > 0);

        let x_true: Vec<f64> = (0..n).map(|i| (0.7 * i as f64 + 1.0).sin()).collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        let mut ws_solve = SolveWorkspace::new();
        let mut x = vec![0.0; n];
        let (iters, berr, _rep) =
            solve_fp32_with_gmres_ir(&a, &factors, &b, &mut x, &opts, &mut ws_solve).unwrap();
        assert!(iters >= 1, "FP32 factor requires IR to reach f64 precision");
        assert!(
            berr <= opts.ir_tol,
            "expected berr <= 1e-12, got {berr:.3e}"
        );

        let mut b_t = vec![0.0; n];
        a.spmv_t(&x_true, &mut b_t);
        let mut x_t = vec![0.0; n];
        let (_it_t, berr_t, _) =
            solve_fp32_transpose_with_gmres_ir(&a, &factors, &b_t, &mut x_t, &opts, &mut ws_solve)
                .unwrap();
        assert!(
            berr_t <= opts.ir_tol,
            "expected transpose berr <= 1e-12, got {berr_t:.3e}"
        );

        let mut a2 = a.clone();
        for (idx, v) in a2.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.03 * ((idx % 7) as f64);
        }
        refactor_multifrontal_fp32(&a2.values, &sym, &mut factors, &opts, &pool, &mut ws_fac)
            .unwrap();
        let mut b2 = vec![0.0; n];
        a2.spmv(&x_true, &mut b2);
        let mut x2 = vec![0.0; n];
        let (_it2, berr2, _) =
            solve_fp32_with_gmres_ir(&a2, &factors, &b2, &mut x2, &opts, &mut ws_solve).unwrap();
        assert!(
            berr2 <= opts.ir_tol,
            "expected refactored berr <= 1e-12, got {berr2:.3e}"
        );
    }

    #[test]
    fn test_fp32_extreme_scaling_and_ill_conditioned_gmres_rescue() {
        let n = 64usize;
        let mut trip = TripletMatrix::with_capacity(n, n, 4 * n);
        for i in 0..n {
            let r_exp = ((i as f64 / n as f64) - 0.5) * 32.0;
            let c_exp = (((n - 1 - i) as f64 / n as f64) - 0.5) * 32.0;
            let rs = 10.0_f64.powf(r_exp);
            let cs = 10.0_f64.powf(c_exp);
            let diag = if i < 4 {
                1e-8 * (1.0 + i as f64)
            } else {
                2.5 + 0.1 * (i as f64)
            };
            trip.push(i, i, rs * diag * cs);
            if i + 1 < n {
                let cs_n = 10.0_f64.powf((((n - 2 - i) as f64 / n as f64) - 0.5) * 32.0);
                trip.push(i, i + 1, rs * (-0.7) * cs_n);
            }
            if i > 0 {
                let cs_p = 10.0_f64.powf((((n - i) as f64 / n as f64) - 0.5) * 32.0);
                trip.push(i, i - 1, rs * 0.45 * cs_p);
            }
        }
        let a = trip.to_csc().unwrap();
        let matching = MatchingResult::identity(n);
        let opts = LuOptions {
            precision: PrecisionMode::Fp32Ir,
            small_pivot_tol: 1e-13,
            ir_tol: 1e-12,
            ..LuOptions::default()
        };
        let perm_id: Vec<usize> = (0..n).collect();
        let sym = analyze_symbolic(&a, Some(&matching), &perm_id, &opts).unwrap();
        let pool = DagPool::new(2);
        let factors = factor_multifrontal_fp32(&a, &sym, &matching, &opts, &pool).unwrap();

        let x_true: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.19).cos()).collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        let mut ws = SolveWorkspace::new();
        let mut x = vec![0.0; n];
        let (_iters, berr, _rep) =
            solve_fp32_with_gmres_ir(&a, &factors, &b, &mut x, &opts, &mut ws).unwrap();
        assert!(
            berr <= 1e-12,
            "expected FP32 + GMRES-IR to rescue extreme-scaled ill-conditioned system, got berr={berr:.3e}"
        );
    }

    #[test]
    fn test_fp32_rejects_rank_deficient_and_non_finite_rhs() {
        let n = 16usize;
        let mut trip = TripletMatrix::with_capacity(n, n, 4 * n);
        for i in 0..n {
            if i == 1 {
                // Exact rank deficiency: row 1 = 3.7 * row 0 (non-power-of-two factor)
                trip.push(1, 0, 3.7 * 4.0);
                trip.push(1, 1, 3.7 * (-1.0));
            } else {
                trip.push(i, i, 4.0);
                if i + 1 < n {
                    trip.push(i, i + 1, -1.0);
                }
                if i > 0 {
                    trip.push(i, i - 1, -0.5);
                }
            }
        }
        let a_sing = trip.to_csc().unwrap();
        let matching = MatchingResult::identity(n);
        let opts_strict = LuOptions {
            precision: PrecisionMode::Fp32Ir,
            small_pivot_tol: 0.0,
            ..LuOptions::default()
        };
        let perm_id: Vec<usize> = (0..n).collect();
        let sym = analyze_symbolic(&a_sing, Some(&matching), &perm_id, &opts_strict).unwrap();
        let pool = DagPool::new(2);
        let res = factor_multifrontal_fp32(&a_sing, &sym, &matching, &opts_strict, &pool);
        assert!(
            matches!(
                res,
                Err(LuError::Singular(_)) | Err(LuError::NumericalBreakdown(_))
            ),
            "expected FP32 strict mode to reject rank-deficient matrix, got {res:?}"
        );

        // Non-finite RHS must return InvalidMatrix cleanly
        let a_ok = build_conv_diff_2d(4, 4, 5.0);
        let m_ok = MatchingResult::identity(n);
        let sym_ok = analyze_symbolic(&a_ok, Some(&m_ok), &perm_id, &opts_strict).unwrap();
        let fac_ok = factor_multifrontal_fp32(&a_ok, &sym_ok, &m_ok, &opts_strict, &pool).unwrap();
        let mut ws = SolveWorkspace::new();
        let mut x = vec![0.0; n];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut b = vec![1.0; n];
            b[3] = bad;
            assert!(matches!(
                solve_fp32_once_ws(&fac_ok, &b, &mut x, true, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                solve_fp32_transpose_once_ws(&fac_ok, &b, &mut x, true, &mut ws),
                Err(LuError::InvalidMatrix(_))
            ));
        }
    }

    #[test]
    fn test_fp32_singular_regression_4096_4097_and_grid() {
        use crate::LuSolver;

        // Proportional-row singular matrix at both n = 4096 and n = 4097 (crossing the 4096 boundary)
        for n in [4096usize, 4097usize] {
            let mut trip = TripletMatrix::with_capacity(n, n, 3 * n);
            for i in 0..n {
                if i == 1 {
                    // Exact rank deficiency: row 1 = 3.7 * row 0 (non-power-of-two factor)
                    trip.push(1, 0, 3.7 * 4.0);
                    trip.push(1, 1, 3.7 * (-1.0));
                } else {
                    trip.push(i, i, 4.0);
                    if i + 1 < n {
                        trip.push(i, i + 1, -1.0);
                    }
                    if i > 0 {
                        trip.push(i, i - 1, -1.0);
                    }
                }
            }
            let a = trip.to_csc().unwrap();
            let opts = LuOptions {
                precision: PrecisionMode::Fp32Ir,
                small_pivot_tol: 0.0,
                num_threads: 2,
                ..LuOptions::default()
            };
            let mut solver = LuSolver::new(opts);
            solver.analyze(&a).unwrap();
            let res = solver.factor(&a);
            assert!(
                matches!(res, Err(LuError::Singular(_))),
                "expected LuError::Singular for proportional-row singular matrix n={n}, got {res:?}"
            );
        }

        // 65x65 (n = 4225 > 4096) 2D grid with proportional row (rank-deficient) -> must return Singular
        let nx = 65usize;
        let ny = 65usize;
        let n = nx * ny;
        let mut trip = TripletMatrix::with_capacity(n, n, 5 * n);
        for y in 0..ny {
            for x in 0..nx {
                let id = y * nx + x;
                if id == 1 {
                    // Exact rank deficiency: row 1 = 3.7 * row 0
                    trip.push(1, 0, 3.7 * 4.0);
                    trip.push(1, 1, 3.7 * (-1.0));
                    trip.push(1, nx, 3.7 * (-1.0));
                } else {
                    trip.push(id, id, 4.0);
                    if x > 0 {
                        trip.push(id, id - 1, -1.0);
                    }
                    if x + 1 < nx {
                        trip.push(id, id + 1, -1.0);
                    }
                    if y > 0 {
                        trip.push(id, id - nx, -1.0);
                    }
                    if y + 1 < ny {
                        trip.push(id, id + nx, -1.0);
                    }
                }
            }
        }
        let a_grid = trip.to_csc().unwrap();
        let opts = LuOptions {
            precision: PrecisionMode::Fp32Ir,
            small_pivot_tol: 0.0,
            num_threads: 2,
            ..LuOptions::default()
        };
        let mut solver = LuSolver::new(opts);
        solver.analyze(&a_grid).unwrap();
        let res = solver.factor(&a_grid);
        assert!(
            matches!(res, Err(LuError::Singular(_))),
            "expected LuError::Singular for 65x65 rank-deficient grid n={n}, got {res:?}"
        );
    }
}
