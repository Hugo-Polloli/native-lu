//! C-ABI for `native-lu` (`PAQ = LU` general unsymmetric sparse direct solver).
//!
//! Every exported `extern "C"` entry point:
//! - validates null pointers, dimensions, index bounds, and finite values,
//! - catches Rust panics via `std::panic::catch_unwind` (never unwinds across C),
//! - stores thread-local diagnostic messages retrievable via `native_lu_last_error()`,
//! - uses per-handle synchronization with zero global mutable state, so independent
//!   `NativeLuHandle` instances can be analyzed, factored, solved, and freed concurrently
//!   from arbitrary threads with zero contention.

mod z;
pub use z::*;
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use crate::kernel::{SimdLevel, active_simd_level};
use crate::{
    BtfMode, CscMatrix, LuError, LuOptions, LuSolver, LuStats, OrderingStrategy, PrecisionMode,
    ScalingMode,
};

pub const NATIVE_LU_OK: i32 = 0;
pub const NATIVE_LU_ERR_INVALID_ARGS: i32 = -1;
pub const NATIVE_LU_ERR_SINGULAR: i32 = -2;
pub const NATIVE_LU_ERR_STRUCTURALLY_SINGULAR: i32 = -3;
pub const NATIVE_LU_ERR_NUMERIC: i32 = -4;
pub const NATIVE_LU_ERR_OOM: i32 = -5;
pub const NATIVE_LU_ERR_NOT_FACTORED: i32 = -6;
pub const NATIVE_LU_ERR_NOT_SUPPORTED: i32 = -7;
pub const NATIVE_LU_ERR_PANIC: i32 = -99;

pub const NATIVE_LU_ORDERING_AUTO: i32 = 0;
pub const NATIVE_LU_ORDERING_COLAMD: i32 = 1;
pub const NATIVE_LU_ORDERING_AMD_AAT: i32 = 2;
pub const NATIVE_LU_ORDERING_ND: i32 = 3;
pub const NATIVE_LU_ORDERING_NATURAL: i32 = 4;

pub const NATIVE_LU_SCALING_AUTO: i32 = 0;
pub const NATIVE_LU_SCALING_MC64: i32 = 1;
pub const NATIVE_LU_SCALING_RUIZ: i32 = 2;
pub const NATIVE_LU_SCALING_MC64_RUIZ: i32 = 3;
pub const NATIVE_LU_SCALING_NONE: i32 = 4;

pub const NATIVE_LU_BTF_AUTO: i32 = 0;
pub const NATIVE_LU_BTF_FORCE: i32 = 1;
pub const NATIVE_LU_BTF_OFF: i32 = 2;

pub const NATIVE_LU_PRECISION_FP64: i32 = 0;
pub const NATIVE_LU_PRECISION_FP32_IR: i32 = 1;
// Output-only codes. Neither is a valid NativeLuOptions::precision.
pub const NATIVE_LU_PRECISION_NOT_FACTORED: i32 = -1;
pub const NATIVE_LU_PRECISION_FP64_FALLBACK: i32 = 2;

pub const NATIVE_LU_SIMD_SCALAR: i32 = 0;
pub const NATIVE_LU_SIMD_AVX2: i32 = 1;
pub const NATIVE_LU_SIMD_AVX512: i32 = 2;
pub const NATIVE_LU_SIMD_NEON: i32 = 3;

/// Upper bound on `num_threads` accepted across FFI to prevent OS thread exhaustion.
pub const NATIVE_LU_MAX_THREADS: i32 = 1024;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

type FfiResult<T = ()> = Result<T, (i32, String)>;

fn set_last_error(msg: impl Into<String>) {
    let raw = msg.into();
    let sanitized = if raw.as_bytes().contains(&0) {
        raw.replace('\0', " ")
    } else {
        raw
    };
    let cstr = CString::new(sanitized).unwrap_or_default();
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = cstr;
        }
    });
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut()
            && !guard.as_bytes().is_empty()
        {
            *guard = CString::default();
        }
    });
}

#[inline]
fn err_args(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_LU_ERR_INVALID_ARGS, msg.into())
}

#[inline]
fn err_oom(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_LU_ERR_OOM, msg.into())
}

#[inline]
fn err_not_factored(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_LU_ERR_NOT_FACTORED, msg.into())
}

#[inline]
fn err_numeric(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_LU_ERR_NUMERIC, msg.into())
}

fn map_lu_error(err: &LuError) -> i32 {
    match err {
        LuError::InvalidMatrix(_) | LuError::DimensionMismatch(_) | LuError::InvalidOption(_) => {
            NATIVE_LU_ERR_INVALID_ARGS
        }
        LuError::Singular(_) => NATIVE_LU_ERR_SINGULAR,
        LuError::StructurallySingular { .. } => NATIVE_LU_ERR_STRUCTURALLY_SINGULAR,
        LuError::AllocationFailed(_) => NATIVE_LU_ERR_OOM,
        LuError::NumericalBreakdown(_) | LuError::IoError(_) => NATIVE_LU_ERR_NUMERIC,
    }
}

fn ffi_guard<F: FnOnce() -> FfiResult>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            NATIVE_LU_OK
        }
        Ok(Err((code, msg))) => {
            set_last_error(msg);
            code
        }
        Err(payload) => {
            let panic_msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown Rust panic".to_string()
            };
            set_last_error(format!("panic: {panic_msg}"));
            NATIVE_LU_ERR_PANIC
        }
    }
}

/// Detect runtime CPU SIMD level (`0 = Scalar`, `1 = AVX2`, `2 = AVX-512`, `3 = NEON`),
/// delegating directly to `crate::kernel::active_simd_level()` so reported SIMD
/// matches actual kernel dispatch.
pub fn detect_simd_level() -> i32 {
    match active_simd_level() {
        SimdLevel::Avx512 => NATIVE_LU_SIMD_AVX512,
        SimdLevel::Avx2 => NATIVE_LU_SIMD_AVX2,
        SimdLevel::Neon => NATIVE_LU_SIMD_NEON,
        SimdLevel::Scalar => NATIVE_LU_SIMD_SCALAR,
    }
}

/// C-compatible solver configuration (64 bytes, zero internal padding on 64-bit platforms).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeLuOptions {
    /// Ordering strategy: 0=Auto, 1=Colamd, 2=AmdAat, 3=ND, 4=Natural.
    pub ordering: i32,
    /// Scaling/matching mode: 0=Auto, 1=Mc64, 2=Ruiz, 3=Mc64ThenRuiz, 4=None.
    pub scaling: i32,
    /// Block Triangular Form mode: 0=Auto, 1=Force, 2=Off.
    pub btf: i32,
    /// Arithmetic precision: 0=Fp64, 1=Fp32Ir.
    pub precision: i32,
    /// Worker threads: 0=auto, 1..=1024.
    pub num_threads: i32,
    /// Maximum iterative refinement iterations (>= 0, default 5).
    pub ir_max_iters: i32,
    /// Supernode amalgamation relaxation threshold (>= 1, default 16).
    pub supernode_relax: i32,
    /// Small BTF block dense LU limit (>= 0, default 64).
    pub btf_small_block_limit: i32,
    /// Enable right-preconditioned GMRES-IR fallback: 0=off, non-zero=on (default 1).
    pub use_gmres_ir: i32,
    /// Reserved for ABI alignment (must be 0).
    pub reserved: i32,
    /// Threshold partial pivoting tolerance u in (0.0, 1.0] (default 0.1).
    pub pivot_tol: f64,
    /// Small-pivot perturbation tolerance >= 0.0 (default 0.0 = strict singular rejection).
    pub small_pivot_tol: f64,
    /// Target normwise backward error tolerance >= 0.0 (default 1e-12).
    pub ir_tol: f64,
}

impl Default for NativeLuOptions {
    fn default() -> Self {
        let d = LuOptions::default();
        Self {
            ordering: ordering_to_c(d.ordering),
            scaling: scaling_to_c(d.scaling),
            btf: btf_to_c(d.btf),
            precision: precision_to_c(d.precision),
            num_threads: d.num_threads as i32,
            ir_max_iters: d.ir_max_iters as i32,
            supernode_relax: d.supernode_relax as i32,
            btf_small_block_limit: d.btf_small_block_limit as i32,
            use_gmres_ir: if d.use_gmres_ir { 1 } else { 0 },
            reserved: 0,
            pivot_tol: d.pivot_tol,
            small_pivot_tol: d.small_pivot_tol,
            ir_tol: d.ir_tol,
        }
    }
}

/// C-compatible solver statistics (136 bytes, all 8-byte aligned, zero internal padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeLuStats {
    pub n: i64,
    pub nnz_a: i64,
    pub nnz_l: i64,
    pub nnz_u: i64,
    pub num_btf_blocks: i64,
    pub max_btf_block: i64,
    pub num_singletons: i64,
    pub num_supernodes: i64,
    pub delayed_pivots: i64,
    pub tiny_pivots: i64,
    pub ir_iters: i64,
    pub ordering_used: i64,
    pub analyze_ms: f64,
    pub factor_ms: f64,
    pub solve_ms: f64,
    pub flops_factor: f64,
    pub backward_err: f64,
}

#[inline]
fn usize_to_i64_sat(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn ordering_to_c(o: OrderingStrategy) -> i32 {
    match o {
        OrderingStrategy::Auto => NATIVE_LU_ORDERING_AUTO,
        OrderingStrategy::Colamd => NATIVE_LU_ORDERING_COLAMD,
        OrderingStrategy::AmdAat => NATIVE_LU_ORDERING_AMD_AAT,
        OrderingStrategy::NestedDissection => NATIVE_LU_ORDERING_ND,
        OrderingStrategy::Natural => NATIVE_LU_ORDERING_NATURAL,
    }
}

fn scaling_to_c(s: ScalingMode) -> i32 {
    match s {
        ScalingMode::Auto => NATIVE_LU_SCALING_AUTO,
        ScalingMode::Mc64 => NATIVE_LU_SCALING_MC64,
        ScalingMode::Ruiz => NATIVE_LU_SCALING_RUIZ,
        ScalingMode::Mc64ThenRuiz => NATIVE_LU_SCALING_MC64_RUIZ,
        ScalingMode::None => NATIVE_LU_SCALING_NONE,
    }
}

fn btf_to_c(b: BtfMode) -> i32 {
    match b {
        BtfMode::Auto => NATIVE_LU_BTF_AUTO,
        BtfMode::Force => NATIVE_LU_BTF_FORCE,
        BtfMode::Off => NATIVE_LU_BTF_OFF,
    }
}

fn precision_to_c(p: PrecisionMode) -> i32 {
    match p {
        PrecisionMode::Fp64 => NATIVE_LU_PRECISION_FP64,
        PrecisionMode::Fp32Ir => NATIVE_LU_PRECISION_FP32_IR,
    }
}

fn options_from_c(c: &NativeLuOptions) -> FfiResult<LuOptions> {
    let ordering = match c.ordering {
        NATIVE_LU_ORDERING_AUTO => OrderingStrategy::Auto,
        NATIVE_LU_ORDERING_COLAMD => OrderingStrategy::Colamd,
        NATIVE_LU_ORDERING_AMD_AAT => OrderingStrategy::AmdAat,
        NATIVE_LU_ORDERING_ND => OrderingStrategy::NestedDissection,
        NATIVE_LU_ORDERING_NATURAL => OrderingStrategy::Natural,
        other => return Err(err_args(format!("invalid ordering enum value: {other}"))),
    };
    let scaling = match c.scaling {
        NATIVE_LU_SCALING_AUTO => ScalingMode::Auto,
        NATIVE_LU_SCALING_MC64 => ScalingMode::Mc64,
        NATIVE_LU_SCALING_RUIZ => ScalingMode::Ruiz,
        NATIVE_LU_SCALING_MC64_RUIZ => ScalingMode::Mc64ThenRuiz,
        NATIVE_LU_SCALING_NONE => ScalingMode::None,
        other => return Err(err_args(format!("invalid scaling enum value: {other}"))),
    };
    let btf = match c.btf {
        NATIVE_LU_BTF_AUTO => BtfMode::Auto,
        NATIVE_LU_BTF_FORCE => BtfMode::Force,
        NATIVE_LU_BTF_OFF => BtfMode::Off,
        other => return Err(err_args(format!("invalid btf enum value: {other}"))),
    };
    let precision = match c.precision {
        NATIVE_LU_PRECISION_FP64 => PrecisionMode::Fp64,
        NATIVE_LU_PRECISION_FP32_IR => PrecisionMode::Fp32Ir,
        other => return Err(err_args(format!("invalid precision enum value: {other}"))),
    };
    if c.num_threads < 0 || c.num_threads > NATIVE_LU_MAX_THREADS {
        return Err(err_args(format!(
            "num_threads must be in 0..={NATIVE_LU_MAX_THREADS}, got {}",
            c.num_threads
        )));
    }
    if c.ir_max_iters < 0 {
        return Err(err_args(format!(
            "ir_max_iters must be >= 0, got {}",
            c.ir_max_iters
        )));
    }
    if c.supernode_relax < 1 {
        return Err(err_args(format!(
            "supernode_relax must be >= 1, got {}",
            c.supernode_relax
        )));
    }
    if c.btf_small_block_limit < 0 {
        return Err(err_args(format!(
            "btf_small_block_limit must be >= 0, got {}",
            c.btf_small_block_limit
        )));
    }

    let opts = LuOptions {
        pivot_tol: c.pivot_tol,
        small_pivot_tol: c.small_pivot_tol,
        ordering,
        scaling,
        btf,
        precision,
        num_threads: c.num_threads as usize,
        ir_max_iters: c.ir_max_iters as usize,
        ir_tol: c.ir_tol,
        supernode_relax: c.supernode_relax as usize,
        btf_small_block_limit: c.btf_small_block_limit as usize,
        use_gmres_ir: c.use_gmres_ir != 0,
    };
    opts.validate().map_err(|e| (map_lu_error(&e), e.to_string()))?;
    Ok(opts)
}

fn stats_to_c(
    s: &LuStats,
    fallback_n: usize,
    fallback_nnz_a: usize,
    fallback_analyze_ms: f64,
    fallback_factor_ms: f64,
    fallback_solve_ms: f64,
) -> NativeLuStats {
    let analyze_ms = if s.analyze_ms > 0.0 && s.analyze_ms.is_finite() {
        s.analyze_ms
    } else {
        fallback_analyze_ms
    };
    let factor_ms = if s.factor_ms > 0.0 && s.factor_ms.is_finite() {
        s.factor_ms
    } else {
        fallback_factor_ms
    };
    let solve_ms = if s.solve_ms > 0.0 && s.solve_ms.is_finite() {
        s.solve_ms
    } else {
        fallback_solve_ms
    };
    NativeLuStats {
        n: usize_to_i64_sat(if s.n > 0 { s.n } else { fallback_n }),
        nnz_a: usize_to_i64_sat(if s.nnz_a > 0 { s.nnz_a } else { fallback_nnz_a }),
        nnz_l: usize_to_i64_sat(s.nnz_l),
        nnz_u: usize_to_i64_sat(s.nnz_u),
        num_btf_blocks: usize_to_i64_sat(s.num_btf_blocks),
        max_btf_block: usize_to_i64_sat(s.max_btf_block),
        num_singletons: usize_to_i64_sat(s.num_singletons),
        num_supernodes: usize_to_i64_sat(s.num_supernodes),
        delayed_pivots: usize_to_i64_sat(s.delayed_pivots),
        tiny_pivots: usize_to_i64_sat(s.tiny_pivots),
        ir_iters: usize_to_i64_sat(s.ir_iters),
        ordering_used: ordering_to_c(s.ordering_used) as i64,
        analyze_ms,
        factor_ms,
        solve_ms,
        flops_factor: s.flops_factor,
        backward_err: s.backward_err,
    }
}

/// Optional mapping from raw caller `vals[0..raw_nnz]` into canonical sorted/deduplicated CSC values.
///
/// When the input CSC was already strictly sorted with no duplicate rows (the fast path for
/// SciPy/Julia/SPICE), this is `None` and `factor`/`refactor` pass the caller's slice straight
/// through with zero copies and zero allocations.
enum ValueMap {
    /// Input had unsorted rows with no duplicates: `canon_vals[k] = raw_vals[src_idx[k]]`.
    Permute(Vec<usize>),
    /// Input had duplicate rows summed per canonical entry:
    /// `canon_vals[k] = sum(raw_vals[src_idx[p]] for p in dst_ptr[k]..dst_ptr[k+1])`.
    Accumulate {
        dst_ptr: Vec<usize>,
        src_idx: Vec<usize>,
    },
}

struct HandleInner {
    solver: LuSolver,
    n: usize,
    raw_nnz: usize,
    canon_nnz: usize,
    value_map: Option<ValueMap>,
    /// Reusable buffer for mapping non-canonical raw values (zero-alloc across refactor calls).
    val_scratch: Vec<f64>,
    /// Reusable RHS/solution scratch buffers (zero-alloc across repeated single-RHS solves).
    rhs_scratch: Vec<f64>,
    sol_scratch: Vec<f64>,
    last_analyze_ms: f64,
    last_factor_ms: f64,
}

/// Opaque solver handle owned across the C FFI boundary.
///
/// Multiple independent handles may be analyzed, factored, refactored, solved, and freed
/// concurrently across arbitrary C/Python/Julia/Rust threads with zero shared global state.
pub struct NativeLuHandle {
    inner: Mutex<HandleInner>,
    last_stats: RwLock<NativeLuStats>,
}

impl NativeLuHandle {
    // A panic can leave partially replaced numeric factors. Only destruction
    // remains safe after a mutation has poisoned the handle.
    fn lock(&self) -> FfiResult<std::sync::MutexGuard<'_, HandleInner>> {
        self.inner
            .lock()
            .map_err(|_| err_numeric("poisoned handle"))
    }

    fn refresh_stats(&self, inner: &HandleInner, solve_ms: f64) {
        let factor_ms = if inner.solver.is_factored() {
            inner.last_factor_ms
        } else {
            0.
        };
        let current = stats_to_c(
            inner.solver.stats(),
            inner.n,
            inner.canon_nnz,
            inner.last_analyze_ms,
            factor_ms,
            solve_ms,
        );
        *self.last_stats.write().unwrap_or_else(|e| e.into_inner()) = current;
    }
}

// Validate the requirements that can be checked without reading through
// the pointer. The caller still owns the allocation and its lifetime.
#[inline]
fn checked<T>(ptr: *const T, n: usize) -> FfiResult {
    if ptr.is_null() || !ptr.is_aligned() || n > isize::MAX as usize / size_of::<T>() {
        return Err(err_args("null, misaligned or oversized buffer"));
    }
    Ok(())
}

/// Convert and validate each row index once, including sortedness for
/// the canonical fast path. Column offsets have already been checked.
fn build_csc_and_map<I: Copy + TryInto<usize>>(
    n: usize,
    col_ptr: Vec<usize>,
    raw_rows: &[I],
    raw_vals: Option<&[f64]>,
) -> FfiResult<(CscMatrix, Option<ValueMap>)> {
    let raw_nnz = raw_rows.len();
    let mut row_idx = Vec::new();
    row_idx
        .try_reserve_exact(raw_nnz)
        .map_err(|_| err_oom(format!("failed to allocate row_idx of len {raw_nnz}")))?;
    let mut already_sorted = true;
    for (j, range) in col_ptr.windows(2).enumerate() {
        let mut prev = None;
        for &raw in &raw_rows[range[0]..range[1]] {
            let r = raw.try_into().map_err(|_| {
                err_args(format!("negative or oversized row_idx[{}]", row_idx.len()))
            })?;
            if r >= n {
                return Err(err_args(format!(
                    "row index {r} out of bounds for n={n} in col {j}"
                )));
            }
            if prev.is_some_and(|p| r <= p) {
                already_sorted = false;
            }
            prev = Some(r);
            row_idx.push(r);
        }
    }

    if already_sorted {
        let mut values = Vec::new();
        values
            .try_reserve_exact(raw_nnz)
            .map_err(|_| err_oom(format!("failed to allocate values of len {raw_nnz}")))?;
        match raw_vals {
            Some(s) => values.extend_from_slice(s),
            None => values.resize(raw_nnz, 1.0f64),
        }
        return Ok((
            CscMatrix {
                n_rows: n,
                n_cols: n,
                col_ptr,
                row_idx,
                values,
            },
            None,
        ));
    }

    // Slow path: sort each column and merge duplicates while recording exact ValueMap.
    let mut out_ptr = Vec::new();
    out_ptr
        .try_reserve_exact(n + 1)
        .map_err(|_| err_oom("failed to allocate canonical col_ptr"))?;
    out_ptr.resize(n + 1, 0usize);

    let mut out_row = Vec::new();
    out_row
        .try_reserve_exact(raw_nnz)
        .map_err(|_| err_oom("failed to allocate canonical row_idx"))?;
    let mut out_val = Vec::new();
    out_val
        .try_reserve_exact(raw_nnz)
        .map_err(|_| err_oom("failed to allocate canonical values"))?;

    let mut dst_ptr = Vec::new();
    dst_ptr
        .try_reserve_exact(raw_nnz + 1)
        .map_err(|_| err_oom("failed to allocate value map ptr"))?;
    dst_ptr.push(0usize);
    let mut src_idx = Vec::new();
    src_idx
        .try_reserve_exact(raw_nnz)
        .map_err(|_| err_oom("failed to allocate value map idx"))?;

    let mut has_duplicates = false;
    let mut col_buf: Vec<(usize, usize)> = Vec::new();

    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        col_buf.clear();
        for k in start..end {
            col_buf.push((row_idx[k], k));
        }
        col_buf.sort_unstable_by_key(|&(r, k)| (r, k));

        let mut pos = 0;
        while pos < col_buf.len() {
            let r = col_buf[pos].0;
            let k0 = col_buf[pos].1;
            src_idx.push(k0);
            let mut sum = raw_vals.map_or(1.0, |s| s[k0]);
            pos += 1;
            let mut count = 1usize;
            while pos < col_buf.len() && col_buf[pos].0 == r {
                let ki = col_buf[pos].1;
                src_idx.push(ki);
                if let Some(s) = raw_vals {
                    sum += s[ki];
                }
                pos += 1;
                count += 1;
            }
            if count > 1 {
                has_duplicates = true;
            }
            if !sum.is_finite() {
                return Err(err_numeric(format!(
                    "summed duplicate matrix entry at ({r}, {j}) overflowed to {sum}"
                )));
            }
            out_row.push(r);
            out_val.push(sum);
            dst_ptr.push(src_idx.len());
        }
        out_ptr[j + 1] = out_row.len();
    }

    let value_map = if has_duplicates {
        Some(ValueMap::Accumulate { dst_ptr, src_idx })
    } else {
        Some(ValueMap::Permute(src_idx))
    };

    Ok((
        CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: out_ptr,
            row_idx: out_row,
            values: out_val,
        },
        value_map,
    ))
}

/// # Safety
/// Non-null input buffers must be readable for the supplied lengths.
unsafe fn parse_csc<I: Copy + TryInto<usize>>(
    n: I,
    nnz: I,
    col_ptr_raw: *const I,
    row_idx_raw: *const I,
    vals_raw: *const f64,
) -> FfiResult<(CscMatrix, Option<ValueMap>, usize)> {
    let n = n.try_into().map_err(|_| err_args("invalid n"))?;
    let raw_nnz = nnz.try_into().map_err(|_| err_args("invalid nnz"))?;
    if n == 0 {
        return Err(err_args("n must be positive"));
    }
    let len = n
        .checked_add(1)
        .ok_or_else(|| err_args("n + 1 overflows usize"))?;
    checked(col_ptr_raw, len)?;
    if raw_nnz != 0 {
        checked(row_idx_raw, raw_nnz)?;
        if !vals_raw.is_null() {
            checked(vals_raw, raw_nnz)?;
        }
    }
    // SAFETY: checked alignment and representable byte lengths above.
    // The unsafe caller guarantees readability for those lengths.
    let cp = unsafe { std::slice::from_raw_parts(col_ptr_raw, len) };
    let mut col_ptr = Vec::new();
    col_ptr
        .try_reserve_exact(len)
        .map_err(|_| err_oom(format!("failed to allocate col_ptr of len {len}")))?;
    let mut prev = 0;
    for (j, &raw) in cp.iter().enumerate() {
        let p = raw
            .try_into()
            .map_err(|_| err_args(format!("negative or oversized col_ptr[{j}]")))?;
        if (j == 0 && p != 0) || p < prev || p > raw_nnz {
            return Err(err_args(format!(
                "invalid col_ptr[{j}] = {p}, previous = {prev}, nnz = {raw_nnz}"
            )));
        }
        col_ptr.push(p);
        prev = p;
    }
    if prev != raw_nnz {
        return Err(err_args(format!(
            "col_ptr[n] = {prev} does not match nnz = {raw_nnz}"
        )));
    }
    let rows = if raw_nnz == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(row_idx_raw, raw_nnz) }
    };
    let values = if vals_raw.is_null() {
        None
    } else if raw_nnz == 0 {
        Some(&[][..])
    } else {
        let s = unsafe { std::slice::from_raw_parts(vals_raw, raw_nnz) };
        if let Some(idx) = crate::first_nonfinite(s) {
            return Err(err_args(format!(
                "non-finite matrix value {} at index {idx}",
                s[idx]
            )));
        }
        Some(s)
    };
    let (mat, map) = build_csc_and_map(n, col_ptr, rows, values)?;
    Ok((mat, map, raw_nnz))
}

fn create_analyzed_handle(
    mat: CscMatrix,
    value_map: Option<ValueMap>,
    raw_nnz: usize,
    opts_ptr: *const NativeLuOptions,
    out: *mut *mut NativeLuHandle,
) -> FfiResult {
    let rust_opts = if opts_ptr.is_null() {
        LuOptions::default()
    } else {
        checked(opts_ptr, 1)?;
        options_from_c(unsafe { &*opts_ptr })?
    };

    let n = mat.n_cols;
    let canon_nnz = mat.nnz();
    let mut solver = LuSolver::new(rust_opts);

    let t0 = Instant::now();
    solver
        .analyze_owned(mat)
        .map_err(|e| (map_lu_error(&e), e.to_string()))?;
    let analyze_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut rhs_scratch = Vec::new();
    rhs_scratch
        .try_reserve_exact(n)
        .map_err(|_| err_oom(format!("failed to allocate rhs scratch of len {n}")))?;
    rhs_scratch.resize(n, 0.0);

    let mut sol_scratch = Vec::new();
    sol_scratch
        .try_reserve_exact(n)
        .map_err(|_| err_oom(format!("failed to allocate sol scratch of len {n}")))?;
    sol_scratch.resize(n, 0.0);

    let val_scratch = if value_map.is_some() {
        let mut v = Vec::new();
        v.try_reserve_exact(canon_nnz)
            .map_err(|_| err_oom(format!("failed to allocate val scratch of len {canon_nnz}")))?;
        v.resize(canon_nnz, 0.0);
        v
    } else {
        Vec::new()
    };

    let c_stats = stats_to_c(solver.stats(), n, canon_nnz, analyze_ms, 0.0, 0.0);

    let handle = Box::new(NativeLuHandle {
        inner: Mutex::new(HandleInner {
            solver,
            n,
            raw_nnz,
            canon_nnz,
            value_map,
            val_scratch,
            rhs_scratch,
            sol_scratch,
            last_analyze_ms: analyze_ms,
            last_factor_ms: 0.0,
        }),
        last_stats: RwLock::new(c_stats),
    });

    unsafe {
        *out = Box::into_raw(handle);
    }
    Ok(())
}

fn factor_or_refactor_impl(
    h_ptr: *mut NativeLuHandle,
    vals_ptr: *const f64,
    is_refactor: bool,
) -> FfiResult {
    checked(h_ptr, 1)?;
    let h = unsafe { &*h_ptr };
    let mut guard = h.lock()?;
    let inner = &mut *guard;
    let raw_nnz = inner.raw_nnz;
    if raw_nnz > 0 {
        checked(vals_ptr, raw_nnz)?;
    }
    let raw_vals: &[f64] = if raw_nnz == 0 {
        &[]
    } else {
        let s = unsafe { std::slice::from_raw_parts(vals_ptr, raw_nnz) };
        if let Some(idx) = crate::first_nonfinite(s) {
            let v = s[idx];
            return Err(err_args(format!(
                "non-finite matrix value {v} at index {idx}"
            )));
        }
        s
    };

    let t0 = Instant::now();
    let res = match &inner.value_map {
        None => {
            if is_refactor {
                inner.solver.refactor_values(raw_vals)
            } else {
                inner.solver.factor_values(raw_vals)
            }
        }
        Some(ValueMap::Permute(src_idx)) => {
            let scratch = &mut inner.val_scratch;
            scratch.resize(src_idx.len(), 0.0);
            for (dst, &src) in src_idx.iter().enumerate() {
                scratch[dst] = raw_vals[src];
            }
            if is_refactor {
                inner.solver.refactor_values(scratch)
            } else {
                inner.solver.factor_values(scratch)
            }
        }
        Some(ValueMap::Accumulate { dst_ptr, src_idx }) => {
            let scratch = &mut inner.val_scratch;
            let canon_nnz = dst_ptr.len().saturating_sub(1);
            scratch.resize(canon_nnz, 0.0);
            for dst in 0..canon_nnz {
                let mut sum = 0.0;
                for &src in &src_idx[dst_ptr[dst]..dst_ptr[dst + 1]] {
                    sum += raw_vals[src];
                }
                if !sum.is_finite() {
                    return Err(err_numeric(format!(
                        "summed duplicate value overflowed at canonical index {dst}"
                    )));
                }
                scratch[dst] = sum;
            }
            if is_refactor {
                inner.solver.refactor_values(scratch)
            } else {
                inner.solver.factor_values(scratch)
            }
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    if res.is_ok() {
        inner.last_factor_ms = elapsed_ms;
    }
    if res.is_ok() || !inner.solver.is_factored() {
        h.refresh_stats(inner, 0.);
    }
    res.map_err(|e| (map_lu_error(&e), e.to_string()))
}

fn solve_single_impl(
    h_ptr: *mut NativeLuHandle,
    b_ptr: *const f64,
    x_ptr: *mut f64,
    transpose: bool,
) -> FfiResult {
    checked(h_ptr, 1)?;
    let h = unsafe { &*h_ptr };
    let mut guard = h.lock()?;
    if !guard.solver.is_factored() {
        return Err(err_not_factored("solve called before successful factor"));
    }
    let n = guard.n;

    checked(b_ptr, n)?;
    checked(x_ptr, n)?;
    // Both buffers have length n for the lifetime of the handle. Copy the
    // input first so the caller may reuse all or part of it for the output.
    let HandleInner {
        solver,
        rhs_scratch: rhs,
        sol_scratch: sol,
        ..
    } = &mut *guard;
    rhs.copy_from_slice(unsafe { std::slice::from_raw_parts(b_ptr, n) });

    if let Some((idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(err_args(format!("non-finite RHS value {v} at index {idx}")));
    }

    let t0 = Instant::now();
    let res = if transpose {
        solver.solve_transpose_into(rhs, sol)
    } else {
        solver.solve_into(rhs, sol)
    };
    let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

    if let Err(e) = res {
        // A mixed solve may have replaced its factors before the error.
        h.refresh_stats(&guard, 0.);
        return Err((map_lu_error(&e), e.to_string()));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        h.refresh_stats(&guard, 0.);
        return Err(err_numeric("solve produced non-finite solution"));
    }

    unsafe {
        std::ptr::copy_nonoverlapping(sol.as_ptr(), x_ptr, n);
    }
    h.refresh_stats(&guard, solve_ms);
    Ok(())
}

// =========================================================================
// Version, Diagnostics & SIMD Info
// =========================================================================

/// Return static, NUL-terminated UTF-8 SemVer string. Never returns NULL.
#[unsafe(no_mangle)]
pub extern "C" fn native_lu_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return thread-local, NUL-terminated UTF-8 diagnostic message for the last failed
/// `native_lu_*` call on the calling thread (`""` after `NATIVE_LU_OK`, never NULL).
#[unsafe(no_mangle)]
pub extern "C" fn native_lu_last_error() -> *const c_char {
    LAST_ERROR
        .try_with(|cell| {
            cell.try_borrow()
                .map(|guard| guard.as_ptr())
                .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
        })
        .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
}

/// Return runtime-detected CPU SIMD level: `0 = Scalar`, `1 = AVX2`, `2 = AVX-512`.
#[unsafe(no_mangle)]
pub extern "C" fn native_lu_simd_level() -> i32 {
    detect_simd_level()
}

// =========================================================================
// Options, Analysis, Factorization, Refactorization
// =========================================================================

/// Populate `*out` with default `native-lu` options.
///
/// # Safety
/// If `out` is non-null, it must be valid, properly aligned, and writable for `NativeLuOptions`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_default_options(out: *mut NativeLuOptions) -> i32 {
    ffi_guard(|| {
        checked(out, 1)?;
        unsafe {
            *out = NativeLuOptions::default();
        }
        Ok(())
    })
}

/// Create a solver handle and run symbolic analysis (plus optional MC64 matching/scaling if
/// `vals != NULL`) on a 0-based `int32_t` CSC square matrix (`n x n`, `nnz` nonzeros).
///
/// - `vals` may be `NULL` for pattern-only analysis (e.g. SPICE topology setup).
/// - `opts` may be `NULL` to use `native_lu_default_options`.
/// - On failure, sets `*out = NULL` (if `out != NULL`) and returns a negative error code.
///
/// # Safety
/// - `out`, if non-null, must be valid, aligned, and writable for `*mut NativeLuHandle`.
/// - `col_ptr`, if non-null and `n > 0`, must point to at least `n + 1` readable `i32` elements.
/// - `row_idx` (and `vals`, if non-null), when `nnz > 0`, must point to at least `nnz` readable elements.
/// - `opts`, if non-null, must point to a valid `NativeLuOptions`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_analyze(
    n: i32,
    nnz: i32,
    col_ptr: *const i32,
    row_idx: *const i32,
    vals: *const f64,
    opts: *const NativeLuOptions,
    out: *mut *mut NativeLuHandle,
) -> i32 {
    ffi_guard(|| {
        checked(out, 1)?;
        unsafe {
            *out = std::ptr::null_mut();
        }
        let (mat, value_map, raw_nnz) = unsafe { parse_csc(n, nnz, col_ptr, row_idx, vals)? };
        create_analyzed_handle(mat, value_map, raw_nnz, opts, out)
    })
}

/// 64-bit index variant of `native_lu_analyze` for matrices with `int64_t` CSC pointers/indices.
///
/// # Safety
/// Same pointer validity requirements as [`native_lu_analyze`], with `i64` index arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_analyze_i64(
    n: i64,
    nnz: i64,
    col_ptr: *const i64,
    row_idx: *const i64,
    vals: *const f64,
    opts: *const NativeLuOptions,
    out: *mut *mut NativeLuHandle,
) -> i32 {
    ffi_guard(|| {
        checked(out, 1)?;
        unsafe {
            *out = std::ptr::null_mut();
        }
        let (mat, value_map, raw_nnz) = unsafe { parse_csc(n, nnz, col_ptr, row_idx, vals)? };
        create_analyzed_handle(mat, value_map, raw_nnz, opts, out)
    })
}

/// Perform full numerical `PAQ = LU` factorization with pivoting using `vals` matching the
/// analyzed CSC sparsity pattern.
///
/// # Safety
/// - `h`, if non-null, must be a live handle returned by `native_lu_analyze` or `native_lu_analyze_i64`
///   and must not be freed concurrently.
/// - `vals`, when `nnz > 0`, must point to at least `nnz` readable `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_factor(h: *mut NativeLuHandle, vals: *const f64) -> i32 {
    ffi_guard(|| factor_or_refactor_impl(h, vals, false))
}

/// Fast numerical refactorization reusing the symbolic plan, numerical workspaces,
/// and pivot sequence (auto-falling back to full pivoting if a pivot becomes unstable).
/// Designed for repeated SPICE Newton-Raphson and IPM iterations.
///
/// # Safety
/// Same pointer validity requirements as [`native_lu_factor`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_refactor(h: *mut NativeLuHandle, vals: *const f64) -> i32 {
    ffi_guard(|| factor_or_refactor_impl(h, vals, true))
}

// =========================================================================
// Solves (Single, In-Place, Transpose, Multi-RHS)
// =========================================================================

/// Solve `A x = b`. `b` and `x` each have length `n` and may alias (`b == x` is safe).
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - `b` must point to `n` readable `f64` elements and `x` must point to `n` writable `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_solve(
    h: *mut NativeLuHandle,
    b: *const f64,
    x: *mut f64,
) -> i32 {
    ffi_guard(|| solve_single_impl(h, b, x, false))
}

/// Solve `A x = b` in place, overwriting `rhs_and_sol` (`len == n`) with `x`.
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - `rhs_and_sol` must point to `n` readable and writable `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_solve_in_place(
    h: *mut NativeLuHandle,
    rhs_and_sol: *mut f64,
) -> i32 {
    ffi_guard(|| solve_single_impl(h, rhs_and_sol as *const f64, rhs_and_sol, false))
}

/// Solve `A^T x = b`. `b` and `x` each have length `n` and may alias (`b == x` is safe).
///
/// # Safety
/// Same pointer validity requirements as [`native_lu_solve`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_solve_transpose(
    h: *mut NativeLuHandle,
    b: *const f64,
    x: *mut f64,
) -> i32 {
    ffi_guard(|| solve_single_impl(h, b, x, true))
}

/// Reverse-mode differentiation of `A x = b` reusing the cached LU factorization.
///
/// Solves `A^T w = grad_x`, writes `grad_b[i] = w[i]` (if non-NULL), and writes
/// `grad_a_vals[p] = -w[row(p)] * x[col(p)]` on the caller's raw CSC pattern (if non-NULL).
/// `grad_b` may alias `grad_x` or `x`.
///
/// # Safety
/// - `h` must be a live handle not freed concurrently.
/// - `grad_x` must point to `n` readable doubles; when `grad_a_vals` is non-NULL, `x` must
///   point to `n` readable doubles and `grad_a_vals` to `nnz` writable doubles.
/// - When `grad_b` is non-NULL, it must point to `n` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_backward(
    h: *mut NativeLuHandle,
    x: *const f64,
    grad_x: *const f64,
    grad_a_vals: *mut f64,
    grad_b: *mut f64,
) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        let handle = unsafe { &*h };
        let mut guard = handle.lock()?;
        if !guard.solver.is_factored() {
            return Err(err_not_factored(
                "native_lu_backward called before successful factor",
            ));
        }
        let n = guard.n;
        let raw_nnz = guard.raw_nnz;
        let canon_nnz = guard.canon_nnz;
        checked(grad_x, n)?;
        if !grad_b.is_null() {
            checked(grad_b, n)?;
        }
        let want_a = !grad_a_vals.is_null();
        if want_a {
            checked(x, n)?;
            if raw_nnz > 0 {
                checked(grad_a_vals, raw_nnz)?;
            }
        }

        let HandleInner {
            solver,
            value_map,
            val_scratch,
            rhs_scratch,
            sol_scratch,
            ..
        } = &mut *guard;

        // Copy inputs first so grad_b aliasing grad_x or x is always safe.
        rhs_scratch.copy_from_slice(unsafe { std::slice::from_raw_parts(grad_x, n) });
        if let Some((idx, &v)) = rhs_scratch.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(err_args(format!(
                "non-finite grad_x value {v} at index {idx}"
            )));
        }
        let x_copy = if want_a {
            let mut v = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| err_oom(format!("failed to allocate x buffer of len {n}")))?;
            v.extend_from_slice(unsafe { std::slice::from_raw_parts(x, n) });
            if let Some((idx, &val)) = v.iter().enumerate().find(|(_, val)| !val.is_finite()) {
                return Err(err_args(format!(
                    "non-finite x value {val} at index {idx}"
                )));
            }
            Some(v)
        } else {
            None
        };

        let ga_buf = if want_a {
            val_scratch
                .try_reserve_exact(canon_nnz.saturating_sub(val_scratch.len()))
                .map_err(|_| {
                    err_oom(format!(
                        "failed to allocate grad_a buffer of len {canon_nnz}"
                    ))
                })?;
            val_scratch.resize(canon_nnz, 0.0);
            Some(&mut val_scratch[..canon_nnz])
        } else {
            None
        };

        let t0 = Instant::now();
        let res = solver.backward_optional_into(x_copy.as_deref(), rhs_scratch, ga_buf, sol_scratch);
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

        if let Err(e) = res {
            handle.refresh_stats(&guard, 0.);
            return Err((map_lu_error(&e), e.to_string()));
        }
        if sol_scratch.iter().any(|v| !v.is_finite()) {
            handle.refresh_stats(&guard, 0.);
            return Err(err_numeric("native_lu_backward produced non-finite grad_b"));
        }

        if want_a && raw_nnz > 0 {
            match value_map {
                None => unsafe {
                    std::ptr::copy_nonoverlapping(val_scratch.as_ptr(), grad_a_vals, raw_nnz);
                },
                Some(ValueMap::Permute(src_idx)) => unsafe {
                    for (canon_k, &raw_k) in src_idx.iter().enumerate() {
                        grad_a_vals.add(raw_k).write(val_scratch[canon_k]);
                    }
                },
                Some(ValueMap::Accumulate { dst_ptr, src_idx }) => unsafe {
                    for (canon_k, w) in dst_ptr.windows(2).enumerate() {
                        let g = val_scratch[canon_k];
                        for &raw_k in &src_idx[w[0]..w[1]] {
                            grad_a_vals.add(raw_k).write(g);
                        }
                    }
                },
            }
        }
        if !grad_b.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(sol_scratch.as_ptr(), grad_b, n);
            }
        }
        handle.refresh_stats(&guard, solve_ms);
        Ok(())
    })
}

/// Solve `A X = B` for `nrhs` column-major `n x nrhs` right-hand sides
/// (`B[k * n + i]` is row `i` of right-hand side `k`). `B` and `X` may alias (`B == X` is safe).
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - When `nrhs > 0`, `b` must point to `n * nrhs` readable `f64` elements and `x` must point to
///   `n * nrhs` writable `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_solve_multi(
    h: *mut NativeLuHandle,
    nrhs: i32,
    b: *const f64,
    x: *mut f64,
) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        if nrhs < 0 {
            return Err(err_args("negative nrhs in native_lu_solve_multi"));
        }
        let nrhs_usize = nrhs as usize;
        let handle = unsafe { &*h };
        let mut guard = handle.lock()?;
        if !guard.solver.is_factored() {
            return Err(err_not_factored(
                "native_lu_solve_multi called before successful factor",
            ));
        }
        if nrhs_usize == 0 {
            return Ok(());
        }
        let n = guard.n;
        let total = n
            .checked_mul(nrhs_usize)
            .ok_or_else(|| err_args("n * nrhs overflows usize"))?;

        checked(b, total)?;
        checked(x, total)?;
        // Fast path for nrhs == 1 uses preallocated scratch buffers.
        if nrhs_usize == 1 {
            drop(guard);
            return solve_single_impl(h, b, x, false);
        }

        let mut rhs_buf = Vec::new();
        rhs_buf.try_reserve_exact(total).map_err(|_| {
            err_oom(format!(
                "failed to allocate multi-RHS buffer of len {total}"
            ))
        })?;
        rhs_buf.extend_from_slice(unsafe { std::slice::from_raw_parts(b, total) });
        if let Some((idx, &v)) = rhs_buf.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(err_args(format!(
                "non-finite multi-RHS value {v} at flat index {idx}"
            )));
        }

        let mut sol_buf = Vec::new();
        sol_buf.try_reserve_exact(total).map_err(|_| {
            err_oom(format!(
                "failed to allocate multi-sol buffer of len {total}"
            ))
        })?;
        sol_buf.resize(total, 0.0);

        let t0 = Instant::now();
        if let Err(e) = guard
            .solver
            .solve_multi_rhs_into(&rhs_buf, &mut sol_buf, nrhs_usize)
        {
            handle.refresh_stats(&guard, 0.);
            return Err((map_lu_error(&e), e.to_string()));
        }
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

        if sol_buf.iter().any(|v| !v.is_finite()) {
            handle.refresh_stats(&guard, 0.);
            return Err(err_numeric(
                "native_lu_solve_multi produced non-finite solution",
            ));
        }

        unsafe {
            std::ptr::copy_nonoverlapping(sol_buf.as_ptr(), x, total);
        }

        handle.refresh_stats(&guard, solve_ms);
        Ok(())
    })
}

// =========================================================================
// Optional Explicit CSC Factor Extraction (for SciPy SuperLU .L / .U)
// =========================================================================

/// Query dimensions of extracted `(L, U)` CSC factors.
/// Returns `NATIVE_LU_ERR_NOT_SUPPORTED` (`-7`) if the active engine does not materialize CSC factors.
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - `out_n`, `out_nnz_l`, and `out_nnz_u`, if non-null, must be valid, aligned, and writable for `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_extract_lu_dims(
    h: *const NativeLuHandle,
    out_n: *mut i64,
    out_nnz_l: *mut i64,
    out_nnz_u: *mut i64,
) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        checked(out_n, 1)?;
        checked(out_nnz_l, 1)?;
        checked(out_nnz_u, 1)?;
        let handle = unsafe { &*h };
        let guard = handle.lock()?;
        if !guard.solver.is_factored() {
            return Err(err_not_factored(
                "native_lu_extract_lu_dims called before successful factor",
            ));
        }
        let Some((l, u)) = guard.solver.extract_lu_csc() else {
            return Err((
                NATIVE_LU_ERR_NOT_SUPPORTED,
                "active LU backend does not expose explicit CSC L/U extraction".into(),
            ));
        };
        unsafe {
            *out_n = usize_to_i64_sat(guard.n);
            *out_nnz_l = usize_to_i64_sat(l.nnz());
            *out_nnz_u = usize_to_i64_sat(u.nnz());
        }
        Ok(())
    })
}

/// Copy extracted `(L, U)` CSC buffers into caller-allocated `int64_t`/`double` arrays whose
/// sizes were queried via `native_lu_extract_lu_dims`.
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - Output buffers must be valid, aligned, and writable for the capacities returned by
///   [`native_lu_extract_lu_dims`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_extract_lu_csc(
    h: *const NativeLuHandle,
    l_col_ptr: *mut i64,
    l_row_idx: *mut i64,
    l_vals: *mut f64,
    u_col_ptr: *mut i64,
    u_row_idx: *mut i64,
    u_vals: *mut f64,
) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        checked(l_col_ptr, 1)?;
        checked(u_col_ptr, 1)?;
        let handle = unsafe { &*h };
        let guard = handle.lock()?;
        if !guard.solver.is_factored() {
            return Err(err_not_factored(
                "native_lu_extract_lu_csc called before successful factor",
            ));
        }
        let Some((l, u)) = guard.solver.extract_lu_csc() else {
            return Err((
                NATIVE_LU_ERR_NOT_SUPPORTED,
                "active LU backend does not expose explicit CSC L/U extraction".into(),
            ));
        };
        let outputs = [
            (&l, l_col_ptr, l_row_idx, l_vals),
            (&u, u_col_ptr, u_row_idx, u_vals),
        ];
        for (m, cp, ri, v) in outputs {
            checked(cp, m.col_ptr.len())?;
            if m.nnz() > 0 {
                checked(ri, m.nnz())?;
                checked(v, m.nnz())?;
            }
        }
        // SAFETY: the C caller provides writable buffers of the lengths
        // returned by extract_lu_dims. They may be uninitialized, so do
        // not create references to their contents before writing them.
        for (m, cp, ri, v) in outputs {
            unsafe {
                for (i, &j) in m.col_ptr.iter().enumerate() {
                    cp.add(i).write(usize_to_i64_sat(j));
                }
                if m.nnz() > 0 {
                    for (i, &j) in m.row_idx.iter().enumerate() {
                        ri.add(i).write(usize_to_i64_sat(j));
                    }
                    std::ptr::copy_nonoverlapping(m.values.as_ptr(), v, m.nnz());
                }
            }
        }
        Ok(())
    })
}

// =========================================================================
// Statistics & Destruction
// =========================================================================

/// Copy the most recent solver statistics into `*out`.
///
/// # Safety
/// - `h`, if non-null, must be a live handle and must not be freed concurrently.
/// - `out`, if non-null, must be valid, aligned, and writable for `NativeLuStats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_stats(h: *const NativeLuHandle, out: *mut NativeLuStats) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        checked(out, 1)?;
        let handle = unsafe { &*h };
        if handle.inner.is_poisoned() {
            return Err(err_numeric("poisoned handle"));
        }
        let stats = *handle
            .last_stats
            .read()
            .map_err(|_| err_numeric("poisoned statistics"))?;
        unsafe {
            *out = stats;
        }
        Ok(())
    })
}

fn actual_precision(stats: &LuStats, factored: bool) -> i32 {
    if !factored {
        return NATIVE_LU_PRECISION_NOT_FACTORED;
    }
    match stats.precision_used {
        crate::ActualPrecision::Fp64 => NATIVE_LU_PRECISION_FP64,
        crate::ActualPrecision::Fp32 => NATIVE_LU_PRECISION_FP32_IR,
        crate::ActualPrecision::Fp64Fallback => NATIVE_LU_PRECISION_FP64_FALLBACK,
    }
}

/// Report the current precision separately to preserve the statistics ABI.
///
/// # Safety
/// A non-null handle must remain live during the call. A non-null output
/// must be valid and writable for one aligned i32 outside the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_factor_precision(
    h: *const NativeLuHandle,
    out: *mut i32,
) -> i32 {
    ffi_guard(|| {
        checked(h, 1)?;
        checked(out, 1)?;
        let guard = unsafe { &*h }.lock()?;
        unsafe { *out = actual_precision(guard.solver.stats(), guard.solver.is_factored()) };
        Ok(())
    })
}

/// Free a solver handle previously allocated by `native_lu_analyze` or `native_lu_analyze_i64`.
///
/// Passing `NULL` is a safe no-op. Never unwinds across C.
///
/// # Safety
/// If `h` is non-null, it must be a valid handle previously allocated by `native_lu_analyze` or
/// `native_lu_analyze_i64`, not already freed, and not concurrently accessed by any other thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_free(h: *mut NativeLuHandle) {
    if h.is_null() || !h.is_aligned() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(h));
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn poisoned_real_handle_rejects_further_calls() {
        let cp = [0, 1];
        let rows = [0];
        let a = 2.;
        let mut h = std::ptr::null_mut();
        let opts = NativeLuOptions {
            num_threads: 1,
            ..Default::default()
        };
        unsafe {
            assert_eq!(
                native_lu_analyze(1, 1, cp.as_ptr(), rows.as_ptr(), &a, &opts, &mut h),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, &a), NATIVE_LU_OK);
            assert_eq!(
                ffi_guard(|| {
                    let _mutation = (*h).inner.lock().unwrap();
                    panic!("interrupted numeric mutation")
                }),
                NATIVE_LU_ERR_PANIC
            );
            let mut x = 17.;
            let mut precision = -42;
            let mut stats = NativeLuStats::default();
            let solve = native_lu_solve(h, &a, &mut x);
            let refactor = native_lu_refactor(h, &a);
            let code = native_lu_factor_precision(h, &mut precision);
            let snapshot = native_lu_stats(h, &mut stats);
            native_lu_free(h);
            assert_eq!(
                [solve, refactor, code, snapshot],
                [NATIVE_LU_ERR_NUMERIC; 4]
            );
            assert_eq!(x, 17.);
            assert_eq!(precision, -42);
        }
    }

    #[test]
    fn complex_cleanup_preserves_the_failure_diagnostic() {
        let cp = [0, 1];
        let rows = [0];
        let mut h = std::ptr::null_mut();
        let opts = NativeLuOptions {
            num_threads: 1,
            ..Default::default()
        };
        unsafe {
            assert_eq!(
                native_lu_z_analyze(
                    1,
                    1,
                    cp.as_ptr(),
                    rows.as_ptr(),
                    std::ptr::null(),
                    &opts,
                    &mut h,
                ),
                NATIVE_LU_OK
            );
            assert_eq!(
                native_lu_z_solve_multi(
                    h,
                    0,
                    NATIVE_LU_TRANS_N,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                NATIVE_LU_ERR_NOT_FACTORED
            );
            let before = CStr::from_ptr(native_lu_last_error()).to_owned();
            native_lu_z_free(h);
            assert!(!before.to_bytes().is_empty());
            assert_eq!(CStr::from_ptr(native_lu_last_error()), before.as_c_str());
        }
    }

    #[test]
    fn checked_buffers_and_uninitialized_real_factor_outputs() {
        use std::mem::MaybeUninit;
        let mut h = std::ptr::null_mut();
        let cp = [0i64, 2, 4];
        let ri = [0i64, 1, 0, 1];
        let vals = [3., 1., 1., 4.];
        assert!(checked(cp.as_ptr(), usize::MAX).is_err());
        let misaligned = cp.as_ptr().cast::<u8>().wrapping_add(1).cast::<i64>();
        assert!(checked(misaligned, 1).is_err());
        let opts = NativeLuOptions {
            btf: NATIVE_LU_BTF_OFF,
            ordering: NATIVE_LU_ORDERING_NATURAL,
            scaling: NATIVE_LU_SCALING_NONE,
            num_threads: 1,
            ..Default::default()
        };
        // SAFETY: all arrays use the queried sizes. No element of any
        // destination is read until extraction has succeeded.
        unsafe {
            assert_eq!(
                native_lu_analyze_i64(2, 4, cp.as_ptr(), ri.as_ptr(), vals.as_ptr(), &opts, &mut h),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, vals.as_ptr()), NATIVE_LU_OK);
            let (mut n, mut nl, mut nu) = (0, 0, 0);
            assert_eq!(
                native_lu_extract_lu_dims(h, &mut n, &mut nl, &mut nu),
                NATIVE_LU_OK
            );
            assert_eq!((n, nl, nu), (2, 3, 3));
            let (mut lp, mut up) = (
                MaybeUninit::<[i64; 3]>::uninit(),
                MaybeUninit::<[i64; 3]>::uninit(),
            );
            let (mut lr, mut ur) = (
                MaybeUninit::<[i64; 3]>::uninit(),
                MaybeUninit::<[i64; 3]>::uninit(),
            );
            let (mut lv, mut uv) = (
                MaybeUninit::<[f64; 3]>::uninit(),
                MaybeUninit::<[f64; 3]>::uninit(),
            );
            assert_eq!(
                native_lu_extract_lu_csc(
                    h,
                    lp.as_mut_ptr().cast(),
                    lr.as_mut_ptr().cast(),
                    lv.as_mut_ptr().cast(),
                    up.as_mut_ptr().cast(),
                    ur.as_mut_ptr().cast(),
                    uv.as_mut_ptr().cast()
                ),
                NATIVE_LU_OK
            );
            assert_eq!(lp.assume_init(), [0, 2, 3]);
            assert_eq!(up.assume_init(), [0, 1, 3]);
            assert_eq!(lr.assume_init(), [0, 1, 1]);
            assert_eq!(ur.assume_init(), [0, 0, 1]);
            assert_eq!(lv.assume_init(), [1., 1. / 3., 1.]);
            assert_eq!(uv.assume_init(), [3., 1., 4. - 1. / 3.]);
            native_lu_free(h);
        }
    }

    #[test]
    fn test_abi_struct_sizes_and_defaults() {
        assert_eq!(std::mem::size_of::<NativeLuOptions>(), 64);
        assert_eq!(std::mem::size_of::<NativeLuStats>(), 136);

        let mut opts = NativeLuOptions {
            ordering: -1,
            scaling: -1,
            btf: -1,
            precision: -1,
            num_threads: -1,
            ir_max_iters: -1,
            supernode_relax: -1,
            btf_small_block_limit: -1,
            use_gmres_ir: -1,
            reserved: -1,
            pivot_tol: -1.0,
            small_pivot_tol: -1.0,
            ir_tol: -1.0,
        };
        assert_eq!(unsafe { native_lu_default_options(&mut opts) }, NATIVE_LU_OK);
        assert_eq!(opts.ordering, NATIVE_LU_ORDERING_AUTO);
        assert_eq!(opts.scaling, NATIVE_LU_SCALING_AUTO);
        assert_eq!(opts.btf, NATIVE_LU_BTF_AUTO);
        assert_eq!(opts.precision, NATIVE_LU_PRECISION_FP64);
        assert_eq!(opts.use_gmres_ir, 1);
        assert!((opts.pivot_tol - 0.1).abs() < 1e-15);
        assert_eq!(opts.small_pivot_tol, 0.0);

        let ver = unsafe { CStr::from_ptr(native_lu_version()) }.to_str().unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
        let expected_simd = match active_simd_level() {
            SimdLevel::Avx512 => NATIVE_LU_SIMD_AVX512,
            SimdLevel::Avx2 => NATIVE_LU_SIMD_AVX2,
            SimdLevel::Neon => NATIVE_LU_SIMD_NEON,
            SimdLevel::Scalar => NATIVE_LU_SIMD_SCALAR,
        };
        assert_eq!(native_lu_simd_level(), expected_simd);
    }

    #[test]
    fn test_null_pointer_guards() {
        unsafe {
            assert_eq!(
                native_lu_default_options(std::ptr::null_mut()),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            let msg = CStr::from_ptr(native_lu_last_error()).to_str().unwrap();
            assert!(!msg.is_empty());

            let mut handle: *mut NativeLuHandle = std::ptr::null_mut();
            assert_eq!(
                native_lu_analyze(
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut handle
                ),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert!(handle.is_null());

            assert_eq!(
                native_lu_factor(std::ptr::null_mut(), std::ptr::null()),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert_eq!(
                native_lu_refactor(std::ptr::null_mut(), std::ptr::null()),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert_eq!(
                native_lu_solve(std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut()),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert_eq!(
                native_lu_solve_transpose(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert_eq!(
                native_lu_solve_multi(
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert_eq!(
                native_lu_stats(std::ptr::null(), std::ptr::null_mut()),
                NATIVE_LU_ERR_INVALID_ARGS
            );
            // NULL free is a safe no-op.
            native_lu_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn test_analyze_and_free_concurrent_handles() {
        let col_ptr = [0i32, 2, 4];
        let row_idx = [0i32, 1, 0, 1];
        let vals = [4.0f64, 1.0, 2.0, 3.0];

        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || unsafe {
                    let mut h: *mut NativeLuHandle = std::ptr::null_mut();
                    let rc = native_lu_analyze(
                        2,
                        4,
                        col_ptr.as_ptr(),
                        row_idx.as_ptr(),
                        vals.as_ptr(),
                        std::ptr::null(),
                        &mut h,
                    );
                    assert_eq!(rc, NATIVE_LU_OK);
                    assert!(!h.is_null());
                    let mut st = NativeLuStats::default();
                    assert_eq!(native_lu_stats(h, &mut st), NATIVE_LU_OK);
                    assert_eq!(st.n, 2);
                    assert_eq!(st.nnz_a, 4);
                    native_lu_free(h);
                })
            })
            .collect();

        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn test_c_abi_singular_and_refactor_rejection() {
        unsafe {
            // 1. Structurally singular (empty row 1)
            let col_ptr_s = [0i32, 1, 2];
            let row_idx_s = [0i32, 0];
            let vals_s = [2.0f64, 3.0];
            let mut h_s: *mut NativeLuHandle = std::ptr::null_mut();
            let rc_s = native_lu_analyze(
                2,
                2,
                col_ptr_s.as_ptr(),
                row_idx_s.as_ptr(),
                vals_s.as_ptr(),
                std::ptr::null(),
                &mut h_s,
            );
            assert!(
                rc_s == NATIVE_LU_ERR_STRUCTURALLY_SINGULAR || rc_s == NATIVE_LU_ERR_SINGULAR,
                "expected singular rejection on empty row, got rc={rc_s}"
            );
            assert!(h_s.is_null());

            // 2. Numerically singular (identical rows: [[1, 2], [1, 2]])
            let col_ptr = [0i32, 2, 4];
            let row_idx = [0i32, 1, 0, 1];
            let vals_sing = [1.0f64, 1.0, 2.0, 2.0];
            let mut h: *mut NativeLuHandle = std::ptr::null_mut();
            let rc_a = native_lu_analyze(
                2,
                4,
                col_ptr.as_ptr(),
                row_idx.as_ptr(),
                vals_sing.as_ptr(),
                std::ptr::null(),
                &mut h,
            );
            assert_eq!(rc_a, NATIVE_LU_OK);
            let rc_f = native_lu_factor(h, vals_sing.as_ptr());
            assert_eq!(rc_f, NATIVE_LU_ERR_SINGULAR);
            let msg = CStr::from_ptr(native_lu_last_error()).to_str().unwrap();
            assert!(msg.to_ascii_lowercase().contains("singular"), "msg={msg}");
            native_lu_free(h);

            // 3. Valid factor followed by singular refactor
            let vals_ok = [4.0f64, 1.0, 2.0, 3.0];
            let mut h2: *mut NativeLuHandle = std::ptr::null_mut();
            assert_eq!(
                native_lu_analyze(
                    2,
                    4,
                    col_ptr.as_ptr(),
                    row_idx.as_ptr(),
                    vals_ok.as_ptr(),
                    std::ptr::null(),
                    &mut h2,
                ),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h2, vals_ok.as_ptr()), NATIVE_LU_OK);
            let rc_ref = native_lu_refactor(h2, vals_sing.as_ptr());
            assert_eq!(rc_ref, NATIVE_LU_ERR_SINGULAR);
            native_lu_free(h2);
        }
    }
}
