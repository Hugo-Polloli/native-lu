//! High-performance rectangular BLAS-3 GEMM microkernels (`C <- C - op(A) * op(B)`)
//! in both `f64` (`dgemm_sub*`) and `f32` (`sgemm_sub*`) for `native-lu`.
//!
//! All matrices are **column-major** (BLAS/LAPACK convention: `M[i, j] = ptr[j * ld + i]`):
//! - `dgemm_sub` / `sgemm_sub` (NN): `C[m x n] -= A[m x k] * B[k x n]`
//! - `dgemm_sub_nt` / `sgemm_sub_nt` (NT): `C[m x n] -= A[m x k] * B[n x k]^T`
//! - `dgemm_sub_tn` / `sgemm_sub_tn` (TN): `C[m x n] -= A[k x m]^T * B[k x n]`
//! - `dgemm_sub_tile` / `sgemm_sub_tile`: 2D sub-range `C[m0..m1, n0..n1] -= A[m0..m1, :] * B[:, n0..n1]`
//!
//! Runtime-dispatched across:
//! - AVX-512 (`avx512f,fma` only, compiles cleanly on `--target-cpu=x86-64` and `x86-64-v3`):
//!   - `f64`: `24x8` ZMM register-blocked microkernel (24 ZMM accumulators, 8x K-unroll,
//!     spread `C` prefetching, Zen 5 48 KiB L1D / 1 MiB L2 / 96 MiB L3 blocking,
//!     in-register 8x8 AVX-512 transpose packer for NN `B` and TN `A^T`).
//!   - `f32`: `48x8` ZMM register-blocked microkernel (24 ZMM accumulators x 16 f32s = 768 FLOPs/K-step,
//!     8x K-unroll, spread `C` prefetching, 8x8 AVX2 f32 transpose packer).
//! - AVX2 (`avx2,fma`): `8x6` f64 and `16x6` f32 YMM register-blocked microkernels.
//! - Portable scalar fallback: `4x4` register-blocked cache-tiled microkernels.

#![allow(clippy::too_many_arguments)]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::cell::RefCell;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::Mutex;

use super::{SimdLevel, active_simd_level};
use crate::parallel::DagPool;

#[cfg(target_arch = "x86_64")]
#[path = "z1m.rs"]
pub(super) mod z1m;

#[cfg(target_arch = "aarch64")]
#[path = "gemm_neon.rs"]
mod neon;

// ============================================================================
// Constants, Aligned Buffers & Reusable Packing Workspaces
// ============================================================================

#[cfg(target_arch = "x86_64")]
const MR_AVX512_F64: usize = 24;
#[cfg(target_arch = "x86_64")]
const NR_AVX512_F64: usize = 8;

#[cfg(target_arch = "x86_64")]
const MR_AVX512_F32: usize = 48;
#[cfg(target_arch = "x86_64")]
const NR_AVX512_F32: usize = 8;

#[cfg(target_arch = "x86_64")]
const MR_AVX2_F64: usize = 8;
#[cfg(target_arch = "x86_64")]
const NR_AVX2_F64: usize = 6;
#[cfg(target_arch = "x86_64")]
const MC_AVX2_F64: usize = 128;
#[cfg(target_arch = "x86_64")]
const NC_AVX2_F64: usize = 240;
#[cfg(target_arch = "x86_64")]
const KC_AVX2_F64: usize = 128;

#[cfg(target_arch = "x86_64")]
const MR_AVX2_F32: usize = 16;
#[cfg(target_arch = "x86_64")]
const NR_AVX2_F32: usize = 6;
#[cfg(target_arch = "x86_64")]
const MC_AVX2_F32: usize = 192;
#[cfg(target_arch = "x86_64")]
const NC_AVX2_F32: usize = 240;
#[cfg(target_arch = "x86_64")]
const KC_AVX2_F32: usize = 256;

const MC_SCALAR: usize = 128;
const NC_SCALAR: usize = 240;
const KC_SCALAR: usize = 128;
const MR_SCALAR: usize = 4;
const NR_SCALAR: usize = 4;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MAX_CACHED_WS_CHUNKS: usize = 1_048_576; // 64 MiB
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MAX_CACHED_WORKSPACES: usize = 16;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64F64([f64; 8]);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64F32([f32; 16]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct TileBuf8x6F64([f64; MR_AVX2_F64 * NR_AVX2_F64]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct TileBuf16x6F32([f32; MR_AVX2_F32 * NR_AVX2_F32]);

#[derive(Clone, Copy)]
struct SyncConstPtr<T>(*const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}
impl<T> SyncConstPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

/// Matrix transpose mode for `op(A) * op(B)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmLayout {
    /// `C[m x n] -= A[m x k] * B[k x n]`
    Nn,
    /// `C[m x n] -= A[m x k] * B[n x k]^T`
    Nt,
    /// `C[m x n] -= A[k x m]^T * B[k x n]`
    Tn,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct PackWorkspaceF64 {
    a: Vec<Align64F64>,
    b: Vec<Align64F64>,
    tiles: Vec<(usize, usize, usize, usize)>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl PackWorkspaceF64 {
    fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            tiles: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn ensure_a(&mut self, elems: usize) -> *mut f64 {
        let chunks = elems.div_ceil(8);
        if self.a.len() < chunks {
            self.a.resize(chunks, Align64F64([0.0; 8]));
        }
        self.a.as_mut_ptr() as *mut f64
    }

    #[inline]
    fn ensure_b(&mut self, elems: usize) -> *mut f64 {
        let chunks = elems.div_ceil(8);
        if self.b.len() < chunks {
            self.b.resize(chunks, Align64F64([0.0; 8]));
        }
        self.b.as_mut_ptr() as *mut f64
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct PackWorkspaceF32 {
    a: Vec<Align64F32>,
    b: Vec<Align64F32>,
    tiles: Vec<(usize, usize, usize, usize)>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl PackWorkspaceF32 {
    fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            tiles: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn ensure_a(&mut self, elems: usize) -> *mut f32 {
        let chunks = elems.div_ceil(16);
        if self.a.len() < chunks {
            self.a.resize(chunks, Align64F32([0.0; 16]));
        }
        self.a.as_mut_ptr() as *mut f32
    }

    #[inline]
    fn ensure_b(&mut self, elems: usize) -> *mut f32 {
        let chunks = elems.div_ceil(16);
        if self.b.len() < chunks {
            self.b.resize(chunks, Align64F32([0.0; 16]));
        }
        self.b.as_mut_ptr() as *mut f32
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    static TL_WS_F64: RefCell<PackWorkspaceF64> = RefCell::new(PackWorkspaceF64::new());
    static TL_WS_F32: RefCell<PackWorkspaceF32> = RefCell::new(PackWorkspaceF32::new());
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static SHARED_WS_F64: Mutex<Vec<PackWorkspaceF64>> = Mutex::new(Vec::new());
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static SHARED_WS_F32: Mutex<Vec<PackWorkspaceF32>> = Mutex::new(Vec::new());

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct SharedLeaseF64(Option<PackWorkspaceF64>);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl SharedLeaseF64 {
    fn acquire() -> Self {
        let ws = {
            let mut pool = SHARED_WS_F64.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(PackWorkspaceF64::new)
        };
        Self(Some(ws))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut PackWorkspaceF64 {
        self.0.as_mut().unwrap()
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Drop for SharedLeaseF64 {
    fn drop(&mut self) {
        if let Some(ws) = self.0.take() {
            if ws.a.len() + ws.b.len() <= MAX_CACHED_WS_CHUNKS {
                let mut pool = SHARED_WS_F64.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < MAX_CACHED_WORKSPACES {
                    pool.push(ws);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct SharedLeaseF32(Option<PackWorkspaceF32>);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl SharedLeaseF32 {
    fn acquire() -> Self {
        let ws = {
            let mut pool = SHARED_WS_F32.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(PackWorkspaceF32::new)
        };
        Self(Some(ws))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut PackWorkspaceF32 {
        self.0.as_mut().unwrap()
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Drop for SharedLeaseF32 {
    fn drop(&mut self) {
        if let Some(ws) = self.0.take() {
            if ws.a.len() + ws.b.len() <= MAX_CACHED_WS_CHUNKS {
                let mut pool = SHARED_WS_F32.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < MAX_CACHED_WORKSPACES {
                    pool.push(ws);
                }
            }
        }
    }
}

// ============================================================================
// Bounds Checking & SIMD Clamping
// ============================================================================

#[cfg(any(test, target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn checked_pack_elems(strips: usize, block: usize, kc: usize) -> usize {
    strips
        .checked_mul(block)
        .and_then(|v| v.checked_mul(kc))
        .expect("GEMM packed buffer size overflow")
}

#[inline]
pub(super) fn required_col_major_len(rows: usize, cols: usize, ld: usize) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    (cols - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(rows))
        .expect("matrix stride/dimension overflow")
}

#[inline]
fn check_gemm_bounds<T>(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    c: &[T],
    ldc: usize,
) {
    let (a_rows, a_cols) = match layout {
        GemmLayout::Nn | GemmLayout::Nt => (m, k),
        GemmLayout::Tn => (k, m),
    };
    let (b_rows, b_cols) = match layout {
        GemmLayout::Nn | GemmLayout::Tn => (k, n),
        GemmLayout::Nt => (n, k),
    };
    assert!(lda >= a_rows, "lda ({lda}) < a_rows ({a_rows})");
    assert!(ldb >= b_rows, "ldb ({ldb}) < b_rows ({b_rows})");
    assert!(ldc >= m, "ldc ({ldc}) < m ({m})");

    let req_a = required_col_major_len(a_rows, a_cols, lda);
    let req_b = required_col_major_len(b_rows, b_cols, ldb);
    let req_c = required_col_major_len(m, n, ldc);
    assert!(a.len() >= req_a, "a.len() ({}) < {req_a}", a.len());
    assert!(b.len() >= req_b, "b.len() ({}) < {req_b}", b.len());
    assert!(c.len() >= req_c, "c.len() ({}) < {req_c}", c.len());
}

#[inline]
pub(crate) fn clamp_simd_level(requested: SimdLevel) -> SimdLevel {
    use SimdLevel::*;
    match (requested, active_simd_level()) {
        (Scalar, _) => Scalar,
        (Neon, Neon) => Neon,
        (Avx512, Avx512) => Avx512,
        (Avx2, Avx512 | Avx2) | (Avx512, Avx2) => Avx2,
        _ => Scalar,
    }
}

// ============================================================================
// Public FP64 GEMM API
// ============================================================================

/// Computes `C <- C - A * B` (NN, all column-major).
/// - `A` is `m x k` with stride `lda >= m`
/// - `B` is `k x n` with stride `ldb >= k`
/// - `C` is `m x n` with stride `ldc >= m`
#[inline]
pub fn dgemm_sub(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Nn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Alias for [`dgemm_sub`] (`C <- C - A * B`, column-major NN).
#[inline]
pub fn dgemm_sub_nn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub(m, n, k, a, lda, b, ldb, c, ldc);
}

/// Computes `C <- C - A * B^T` (NT, all column-major).
/// - `A` is `m x k` with stride `lda >= m`
/// - `B` is `n x k` with stride `ldb >= n`
/// - `C` is `m x n` with stride `ldc >= m`
#[inline]
pub fn dgemm_sub_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Nt,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Computes `C <- C - A^T * B` (TN, all column-major).
/// - `A` is `k x m` with stride `lda >= k`
/// - `B` is `k x n` with stride `ldb >= k`
/// - `C` is `m x n` with stride `ldc >= m`
#[inline]
pub fn dgemm_sub_tn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Tn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Computes the 2D tile `C[m0..m1, n0..n1] -= A[m0..m1, 0..k] * B[0..k, n0..n1]` (NN col-major).
pub fn dgemm_sub_tile(
    m0: usize,
    m1: usize,
    n0: usize,
    n1: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub_tile_with_level(
        active_simd_level(),
        m0,
        m1,
        n0,
        n1,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Level-explicit [`dgemm_sub_tile`] for cross-ISA testing.
pub fn dgemm_sub_tile_with_level(
    level: SimdLevel,
    m0: usize,
    m1: usize,
    n0: usize,
    n1: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if m0 >= m1 || n0 >= n1 || k == 0 {
        return;
    }
    assert!(lda >= m1, "lda ({lda}) < m1 ({m1})");
    assert!(ldb >= k, "ldb ({ldb}) < k ({k})");
    assert!(ldc >= m1, "ldc ({ldc}) < m1 ({m1})");
    let req_a = required_col_major_len(m1, k, lda);
    let req_b = required_col_major_len(k, n1, ldb);
    let req_c = required_col_major_len(m1, n1, ldc);
    assert!(a.len() >= req_a, "a.len() ({}) < {req_a}", a.len());
    assert!(b.len() >= req_b, "b.len() ({}) < {req_b}", b.len());
    assert!(c.len() >= req_c, "c.len() ({}) < {req_c}", c.len());

    let mt = m1 - m0;
    let nt = n1 - n0;
    unsafe {
        dgemm_sub_raw(
            level,
            GemmLayout::Nn,
            mt,
            nt,
            k,
            a.as_ptr().add(m0),
            lda,
            b.as_ptr().add(n0 * ldb),
            ldb,
            c.as_mut_ptr().add(n0 * ldc + m0),
            ldc,
        );
    }
}

/// Level-explicit FP64 rectangular GEMM (`C <- C - op(A) * op(B)`) for cross-ISA testing.
pub fn dgemm_sub_layout_with_level(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_gemm_bounds(layout, m, n, k, a, lda, b, ldb, c, ldc);
    unsafe {
        dgemm_sub_raw(
            level,
            layout,
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
        );
    }
}

/// Level-explicit [`dgemm_sub`] (NN).
#[inline]
pub fn dgemm_sub_with_level(
    level: SimdLevel,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dgemm_sub_layout_with_level(level, GemmLayout::Nn, m, n, k, a, lda, b, ldb, c, ldc);
}

/// Multi-threaded FP64 `C <- C - A * B` (NN, col-major) via [`DagPool`] using shared once-only
/// parallel packing and dynamic 2D macro-tiles (deadlock-free both top-level and nested).
#[inline]
pub fn dgemm_sub_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagPool,
) {
    dgemm_sub_par_with(
        GemmLayout::Nn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Multi-threaded FP64 `C <- C - A * B^T` (NT, col-major) via [`DagPool`].
#[inline]
pub fn dgemm_sub_nt_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagPool,
) {
    dgemm_sub_par_with(
        GemmLayout::Nt,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Multi-threaded FP64 `C <- C - A^T * B` (TN, col-major) via [`DagPool`].
#[inline]
pub fn dgemm_sub_tn_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagPool,
) {
    dgemm_sub_par_with(
        GemmLayout::Tn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Generic parallel FP64 `C <- C - op(A) * op(B)` using shared once-only parallel packing
/// and dynamic 2D macro-tiles dispatched through caller-supplied `par_for(count, f)`.
pub(crate) fn dgemm_sub_par_with<P>(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    num_threads: usize,
    par_for: P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    dgemm_sub_par_with_level(
        active_simd_level(),
        layout,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        num_threads,
        par_for,
    );
}

/// Level-explicit [`dgemm_sub_par_with`].
pub(crate) fn dgemm_sub_par_with_level<P>(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    num_threads: usize,
    par_for: P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_gemm_bounds(layout, m, n, k, a, lda, b, ldb, c, ldc);
    unsafe {
        dgemm_sub_par_with_raw(
            level,
            layout,
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
            num_threads,
            par_for,
        );
    }
}

/// Raw-pointer parallel FP64 `C <- C - op(A) * op(B)` for strided submatrices within a shared
/// frontal buffer whose logical footprints (`A`, `B`, `C`) are disjoint even when their backing
/// column-major strides interleave.
///
/// # Safety
/// - `a`, `b`, and `c` must be valid for reads/writes over their logical matrix footprints
///   with leading dimensions `lda`, `ldb`, `ldc`.
/// - The logical element set written in `c` must be strictly disjoint from the logical element
///   sets read from `a` and `b`.
pub(crate) unsafe fn dgemm_sub_par_with_raw<P>(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a_ptr: *const f64,
    lda: usize,
    b_ptr: *const f64,
    ldb: usize,
    c_ptr: *mut f64,
    ldc: usize,
    num_threads: usize,
    par_for: P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let work = m.saturating_mul(n).saturating_mul(k);
    if num_threads <= 1
        || work < 262_144
        || (m <= 48 && n <= 64)
        || (k <= 2 && m.saturating_mul(n) < 65_536)
    {
        unsafe {
            dgemm_sub_raw(
                level, layout, m, n, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc,
            );
        }
        return;
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512_f64::gemm_sub_par_avx512(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                num_threads,
                &par_for,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2_f64::gemm_sub_par_avx2(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                num_threads,
                &par_for,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            neon::gemm_sub_par_neon_f64(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                num_threads,
                &par_for,
            );
        },
        _ => unsafe {
            scalar::gemm_sub_par_f64(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                &par_for,
            );
        },
    }
}

#[inline]
pub(crate) unsafe fn dgemm_sub_raw(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512_f64::gemm_sub_avx512(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2_f64::gemm_sub_avx2(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            neon::gemm_sub_neon_f64(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
        _ => unsafe {
            scalar::gemm_sub_f64(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
    }
}

// ============================================================================
// Public FP32 GEMM API
// ============================================================================

/// Computes `C <- C - A * B` in `f32` (NN, all column-major).
#[inline]
pub fn sgemm_sub(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    sgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Nn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Computes `C <- C - A * B^T` in `f32` (NT, all column-major).
#[inline]
pub fn sgemm_sub_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    sgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Nt,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Computes `C <- C - A^T * B` in `f32` (TN, all column-major).
#[inline]
pub fn sgemm_sub_tn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    sgemm_sub_layout_with_level(
        active_simd_level(),
        GemmLayout::Tn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Computes the 2D tile `C[m0..m1, n0..n1] -= A[m0..m1, 0..k] * B[0..k, n0..n1]` in `f32`.
pub fn sgemm_sub_tile(
    m0: usize,
    m1: usize,
    n0: usize,
    n1: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    let level = active_simd_level();
    if m0 >= m1 || n0 >= n1 || k == 0 {
        return;
    }
    assert!(lda >= m1, "lda ({lda}) < m1 ({m1})");
    assert!(ldb >= k, "ldb ({ldb}) < k ({k})");
    assert!(ldc >= m1, "ldc ({ldc}) < m1 ({m1})");
    let req_a = required_col_major_len(m1, k, lda);
    let req_b = required_col_major_len(k, n1, ldb);
    let req_c = required_col_major_len(m1, n1, ldc);
    assert!(a.len() >= req_a);
    assert!(b.len() >= req_b);
    assert!(c.len() >= req_c);

    unsafe {
        sgemm_sub_raw(
            level,
            GemmLayout::Nn,
            m1 - m0,
            n1 - n0,
            k,
            a.as_ptr().add(m0),
            lda,
            b.as_ptr().add(n0 * ldb),
            ldb,
            c.as_mut_ptr().add(n0 * ldc + m0),
            ldc,
        );
    }
}

/// Level-explicit FP32 rectangular GEMM (`C <- C - op(A) * op(B)`).
pub fn sgemm_sub_layout_with_level(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_gemm_bounds(layout, m, n, k, a, lda, b, ldb, c, ldc);
    unsafe {
        sgemm_sub_raw(
            level,
            layout,
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
        );
    }
}

/// Level-explicit [`sgemm_sub`] (NN).
#[inline]
pub fn sgemm_sub_with_level(
    level: SimdLevel,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    sgemm_sub_layout_with_level(level, GemmLayout::Nn, m, n, k, a, lda, b, ldb, c, ldc);
}

/// Multi-threaded FP32 `C <- C - A * B` (NN, col-major) via [`DagPool`] using shared once-only
/// parallel packing and dynamic 2D macro-tiles (deadlock-free both top-level and nested).
#[inline]
pub fn sgemm_sub_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    pool: &DagPool,
) {
    sgemm_sub_par_with(
        GemmLayout::Nn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Multi-threaded FP32 `C <- C - A * B^T` (NT, col-major) via [`DagPool`].
#[inline]
pub fn sgemm_sub_nt_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    pool: &DagPool,
) {
    sgemm_sub_par_with(
        GemmLayout::Nt,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Multi-threaded FP32 `C <- C - A^T * B` (TN, col-major) via [`DagPool`].
#[inline]
pub fn sgemm_sub_tn_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    pool: &DagPool,
) {
    sgemm_sub_par_with(
        GemmLayout::Tn,
        m,
        n,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    );
}

/// Generic parallel FP32 `C <- C - op(A) * op(B)` using shared once-only parallel packing.
pub(crate) fn sgemm_sub_par_with<P>(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    num_threads: usize,
    par_for: P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_gemm_bounds(layout, m, n, k, a, lda, b, ldb, c, ldc);
    unsafe {
        sgemm_sub_par_with_raw(
            active_simd_level(),
            layout,
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
            num_threads,
            par_for,
        );
    }
}

/// Raw-pointer parallel FP32 `C <- C - op(A) * op(B)` for strided submatrices within a shared
/// frontal buffer whose logical footprints (`A`, `B`, `C`) are disjoint even when their backing
/// column-major strides interleave.
///
/// # Safety
/// - `a_ptr`, `b_ptr`, and `c_ptr` must be valid for reads/writes over their logical matrix
///   footprints with leading dimensions `lda`, `ldb`, `ldc`.
/// - The logical element set written in `c_ptr` must be strictly disjoint from the logical element
///   sets read from `a_ptr` and `b_ptr`.
pub(crate) unsafe fn sgemm_sub_par_with_raw<P>(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
    num_threads: usize,
    par_for: P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let work = m.saturating_mul(n).saturating_mul(k);
    if num_threads <= 1
        || work < 524_288
        || (m <= 64 && n <= 64)
        || (k <= 2 && m.saturating_mul(n) < 65_536)
    {
        unsafe {
            sgemm_sub_raw(level, layout, m, n, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc);
        }
        return;
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512_f32::gemm_sub_par_avx512_f32::<false, _>(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                false,
                num_threads,
                &par_for,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2_f32::gemm_sub_par_avx2_f32(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                num_threads,
                &par_for,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            neon::gemm_sub_par_neon_f32(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                num_threads,
                &par_for,
            );
        },
        _ => unsafe {
            scalar::gemm_sub_par_f32(
                layout,
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                &par_for,
            );
        },
    }
}

#[inline]
pub(crate) unsafe fn sgemm_sub_raw(
    level: SimdLevel,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512_f32::gemm_sub_avx512_f32::<false>(
                layout, m, n, k, a, lda, b, ldb, c, ldc, false,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2_f32::gemm_sub_avx2_f32(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            neon::gemm_sub_neon_f32(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
        _ => unsafe {
            scalar::gemm_sub_f32(layout, m, n, k, a, lda, b, ldb, c, ldc);
        },
    }
}

// ============================================================================
// AVX-512 FP64 Backend (Zen 5 24x8 Microkernel, avx512f+fma ONLY)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512_f64 {
    use std::arch::x86_64::*;

    use super::{
        GemmLayout, MR_AVX512_F64, NR_AVX512_F64, SharedLeaseF64, SyncConstPtr, SyncMutPtr,
        TL_WS_F64,
    };

    #[inline(always)]
    fn lane_mask8(base: usize, lo: usize, hi: usize) -> __mmask8 {
        let start = lo.saturating_sub(base).min(8);
        let end = hi.saturating_sub(base).min(8);
        if start >= end {
            0
        } else {
            let len = end - start;
            let ones: u8 = if len == 8 { 0xFF } else { (1u8 << len) - 1 };
            ones << start
        }
    }

    /// In-register 8x8 f64 transpose using purely `avx512f` instructions.
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn transpose_8x8_pd(
        r0: __m512d,
        r1: __m512d,
        r2: __m512d,
        r3: __m512d,
        r4: __m512d,
        r5: __m512d,
        r6: __m512d,
        r7: __m512d,
    ) -> [__m512d; 8] {
        let t0 = _mm512_unpacklo_pd(r0, r1);
        let t1 = _mm512_unpackhi_pd(r0, r1);
        let t2 = _mm512_unpacklo_pd(r2, r3);
        let t3 = _mm512_unpackhi_pd(r2, r3);
        let t4 = _mm512_unpacklo_pd(r4, r5);
        let t5 = _mm512_unpackhi_pd(r4, r5);
        let t6 = _mm512_unpacklo_pd(r6, r7);
        let t7 = _mm512_unpackhi_pd(r6, r7);

        let s0 = _mm512_shuffle_f64x2::<0x44>(t0, t2);
        let s1 = _mm512_shuffle_f64x2::<0x44>(t1, t3);
        let s2 = _mm512_shuffle_f64x2::<0xEE>(t0, t2);
        let s3 = _mm512_shuffle_f64x2::<0xEE>(t1, t3);
        let s4 = _mm512_shuffle_f64x2::<0x44>(t4, t6);
        let s5 = _mm512_shuffle_f64x2::<0x44>(t5, t7);
        let s6 = _mm512_shuffle_f64x2::<0xEE>(t4, t6);
        let s7 = _mm512_shuffle_f64x2::<0xEE>(t5, t7);

        [
            _mm512_shuffle_f64x2::<0x88>(s0, s4),
            _mm512_shuffle_f64x2::<0x88>(s1, s5),
            _mm512_shuffle_f64x2::<0xDD>(s0, s4),
            _mm512_shuffle_f64x2::<0xDD>(s1, s5),
            _mm512_shuffle_f64x2::<0x88>(s2, s6),
            _mm512_shuffle_f64x2::<0x88>(s3, s7),
            _mm512_shuffle_f64x2::<0xDD>(s2, s6),
            _mm512_shuffle_f64x2::<0xDD>(s3, s7),
        ]
    }

    /// Pack `A` (`m x kc`, col-major, stride `lda`) into strips of `24 x kc` (no transpose).
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_a_nn_24(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f64,
        lda: usize,
        dst_base: *mut f64,
    ) {
        let full_s1 = s1.min(m / MR_AVX512_F64);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(4);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = a.add(p * lda + s * MR_AVX512_F64);
                        if batch == 4 {
                            let d0 = dst_base.add((s * kc + p) * MR_AVX512_F64);
                            let d1 = dst_base.add(((s + 1) * kc + p) * MR_AVX512_F64);
                            let d2 = dst_base.add(((s + 2) * kc + p) * MR_AVX512_F64);
                            let d3 = dst_base.add(((s + 3) * kc + p) * MR_AVX512_F64);
                            _mm512_store_pd(d0, _mm512_loadu_pd(col));
                            _mm512_store_pd(d0.add(8), _mm512_loadu_pd(col.add(8)));
                            _mm512_store_pd(d0.add(16), _mm512_loadu_pd(col.add(16)));
                            _mm512_store_pd(d1, _mm512_loadu_pd(col.add(24)));
                            _mm512_store_pd(d1.add(8), _mm512_loadu_pd(col.add(32)));
                            _mm512_store_pd(d1.add(16), _mm512_loadu_pd(col.add(40)));
                            _mm512_store_pd(d2, _mm512_loadu_pd(col.add(48)));
                            _mm512_store_pd(d2.add(8), _mm512_loadu_pd(col.add(56)));
                            _mm512_store_pd(d2.add(16), _mm512_loadu_pd(col.add(64)));
                            _mm512_store_pd(d3, _mm512_loadu_pd(col.add(72)));
                            _mm512_store_pd(d3.add(8), _mm512_loadu_pd(col.add(80)));
                            _mm512_store_pd(d3.add(16), _mm512_loadu_pd(col.add(88)));
                        } else {
                            for bi in 0..batch {
                                let src = col.add(bi * MR_AVX512_F64);
                                let dst = dst_base.add(((s + bi) * kc + p) * MR_AVX512_F64);
                                _mm512_store_pd(dst, _mm512_loadu_pd(src));
                                _mm512_store_pd(dst.add(8), _mm512_loadu_pd(src.add(8)));
                                _mm512_store_pd(dst.add(16), _mm512_loadu_pd(src.add(16)));
                            }
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let ir = st * MR_AVX512_F64;
            let rem = m - ir;
            let m0 = lane_mask8(0, 0, rem);
            let m1 = lane_mask8(8, 0, rem);
            let m2 = lane_mask8(16, 0, rem);
            let z = _mm512_setzero_pd();
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX512_F64) };
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = if m0 != 0 { _mm512_maskz_loadu_pd(m0, src) } else { z };
                    let v1 = if m1 != 0 { _mm512_maskz_loadu_pd(m1, src.add(8)) } else { z };
                    let v2 = if m2 != 0 { _mm512_maskz_loadu_pd(m2, src.add(16)) } else { z };
                    _mm512_store_pd(dst, v0);
                    _mm512_store_pd(dst.add(8), v1);
                    _mm512_store_pd(dst.add(16), v2);
                    dst = dst.add(MR_AVX512_F64);
                }
            }
        }
    }

    /// Pack `A^T` where `A` is `kc x m` col-major (stride `lda`) into strips of `24 x kc`
    /// (`dst[(s * kc + p) * 24 + r] = A[p, s * 24 + r]`) via 8x8 AVX-512 transposes.
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_a_t_24(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f64,
        lda: usize,
        dst_base: *mut f64,
    ) {
        let z = _mm512_setzero_pd();
        for st in s0..s1 {
            let ir = st * MR_AVX512_F64;
            let rem_m = (m - ir).min(MR_AVX512_F64);
            let strip_dst = unsafe { dst_base.add(st * kc * MR_AVX512_F64) };

            for sub in 0..3 {
                let col_off = sub * 8;
                let sub_rem = rem_m.saturating_sub(col_off).min(8);
                let mut p = 0usize;
                if sub_rem == 8 {
                    let c0 = unsafe { a.add((ir + col_off) * lda) };
                    let c1 = unsafe { a.add((ir + col_off + 1) * lda) };
                    let c2 = unsafe { a.add((ir + col_off + 2) * lda) };
                    let c3 = unsafe { a.add((ir + col_off + 3) * lda) };
                    let c4 = unsafe { a.add((ir + col_off + 4) * lda) };
                    let c5 = unsafe { a.add((ir + col_off + 5) * lda) };
                    let c6 = unsafe { a.add((ir + col_off + 6) * lda) };
                    let c7 = unsafe { a.add((ir + col_off + 7) * lda) };
                    while p + 8 <= kc {
                        unsafe {
                            let tr = transpose_8x8_pd(
                                _mm512_loadu_pd(c0.add(p)),
                                _mm512_loadu_pd(c1.add(p)),
                                _mm512_loadu_pd(c2.add(p)),
                                _mm512_loadu_pd(c3.add(p)),
                                _mm512_loadu_pd(c4.add(p)),
                                _mm512_loadu_pd(c5.add(p)),
                                _mm512_loadu_pd(c6.add(p)),
                                _mm512_loadu_pd(c7.add(p)),
                            );
                            for q in 0..8 {
                                _mm512_store_pd(
                                    strip_dst.add((p + q) * MR_AVX512_F64 + col_off),
                                    tr[q],
                                );
                            }
                        }
                        p += 8;
                    }
                    if p < kc {
                        let pm = lane_mask8(0, 0, kc - p);
                        unsafe {
                            let tr = transpose_8x8_pd(
                                _mm512_maskz_loadu_pd(pm, c0.add(p)),
                                _mm512_maskz_loadu_pd(pm, c1.add(p)),
                                _mm512_maskz_loadu_pd(pm, c2.add(p)),
                                _mm512_maskz_loadu_pd(pm, c3.add(p)),
                                _mm512_maskz_loadu_pd(pm, c4.add(p)),
                                _mm512_maskz_loadu_pd(pm, c5.add(p)),
                                _mm512_maskz_loadu_pd(pm, c6.add(p)),
                                _mm512_maskz_loadu_pd(pm, c7.add(p)),
                            );
                            for q in 0..(kc - p) {
                                _mm512_store_pd(
                                    strip_dst.add((p + q) * MR_AVX512_F64 + col_off),
                                    tr[q],
                                );
                            }
                        }
                    }
                } else if sub_rem == 0 {
                    for pp in 0..kc {
                        unsafe {
                            _mm512_store_pd(strip_dst.add(pp * MR_AVX512_F64 + col_off), z);
                        }
                    }
                } else {
                    while p < kc {
                        let chunk = (kc - p).min(8);
                        let pm = lane_mask8(0, 0, chunk);
                        let mut rs = [z; 8];
                        for jj in 0..sub_rem {
                            unsafe {
                                rs[jj] = _mm512_maskz_loadu_pd(
                                    pm,
                                    a.add((ir + col_off + jj) * lda + p),
                                );
                            }
                        }
                        let tr = unsafe {
                            transpose_8x8_pd(
                                rs[0], rs[1], rs[2], rs[3], rs[4], rs[5], rs[6], rs[7],
                            )
                        };
                        for q in 0..chunk {
                            unsafe {
                                _mm512_store_pd(
                                    strip_dst.add((p + q) * MR_AVX512_F64 + col_off),
                                    tr[q],
                                );
                            }
                        }
                        p += chunk;
                    }
                }
            }
        }
    }

    /// Pack `B` (`kc x n`, col-major, stride `ldb`) into strips of `kc x 8`
    /// (`dst[(s * kc + p) * 8 + jj] = B[p, s * 8 + jj]`) using in-register 8x8 AVX-512 transposes.
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn pack_b_nn_8(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f64,
        ldb: usize,
        dst_base: *mut f64,
    ) {
        let full_s1 = s1.min(n / NR_AVX512_F64);
        for st in s0..full_s1 {
            let jr = st * NR_AVX512_F64;
            let dst = unsafe { dst_base.add(st * kc * NR_AVX512_F64) };
            let c0 = unsafe { b.add(jr * ldb) };
            let c1 = unsafe { b.add((jr + 1) * ldb) };
            let c2 = unsafe { b.add((jr + 2) * ldb) };
            let c3 = unsafe { b.add((jr + 3) * ldb) };
            let c4 = unsafe { b.add((jr + 4) * ldb) };
            let c5 = unsafe { b.add((jr + 5) * ldb) };
            let c6 = unsafe { b.add((jr + 6) * ldb) };
            let c7 = unsafe { b.add((jr + 7) * ldb) };

            let mut p = 0usize;
            while p + 8 <= kc {
                unsafe {
                    let tr = transpose_8x8_pd(
                        _mm512_loadu_pd(c0.add(p)),
                        _mm512_loadu_pd(c1.add(p)),
                        _mm512_loadu_pd(c2.add(p)),
                        _mm512_loadu_pd(c3.add(p)),
                        _mm512_loadu_pd(c4.add(p)),
                        _mm512_loadu_pd(c5.add(p)),
                        _mm512_loadu_pd(c6.add(p)),
                        _mm512_loadu_pd(c7.add(p)),
                    );
                    let dp = dst.add(p * NR_AVX512_F64);
                    _mm512_store_pd(dp, tr[0]);
                    _mm512_store_pd(dp.add(8), tr[1]);
                    _mm512_store_pd(dp.add(16), tr[2]);
                    _mm512_store_pd(dp.add(24), tr[3]);
                    _mm512_store_pd(dp.add(32), tr[4]);
                    _mm512_store_pd(dp.add(40), tr[5]);
                    _mm512_store_pd(dp.add(48), tr[6]);
                    _mm512_store_pd(dp.add(56), tr[7]);
                }
                p += 8;
            }
            if p < kc {
                let rem_p = kc - p;
                let pm = lane_mask8(0, 0, rem_p);
                unsafe {
                    let tr = transpose_8x8_pd(
                        _mm512_maskz_loadu_pd(pm, c0.add(p)),
                        _mm512_maskz_loadu_pd(pm, c1.add(p)),
                        _mm512_maskz_loadu_pd(pm, c2.add(p)),
                        _mm512_maskz_loadu_pd(pm, c3.add(p)),
                        _mm512_maskz_loadu_pd(pm, c4.add(p)),
                        _mm512_maskz_loadu_pd(pm, c5.add(p)),
                        _mm512_maskz_loadu_pd(pm, c6.add(p)),
                        _mm512_maskz_loadu_pd(pm, c7.add(p)),
                    );
                    for q in 0..rem_p {
                        _mm512_store_pd(dst.add((p + q) * NR_AVX512_F64), tr[q]);
                    }
                }
            }
        }

        if full_s1 < s1 {
            let st = full_s1;
            let jr = st * NR_AVX512_F64;
            let rem_n = n - jr;
            let dst = unsafe { dst_base.add(st * kc * NR_AVX512_F64) };
            let z = _mm512_setzero_pd();
            let mut p = 0usize;
            while p < kc {
                let chunk = (kc - p).min(8);
                let pm = lane_mask8(0, 0, chunk);
                let mut rs = [z; 8];
                for jj in 0..rem_n {
                    unsafe {
                        rs[jj] = _mm512_maskz_loadu_pd(pm, b.add((jr + jj) * ldb + p));
                    }
                }
                let tr = unsafe {
                    transpose_8x8_pd(rs[0], rs[1], rs[2], rs[3], rs[4], rs[5], rs[6], rs[7])
                };
                for q in 0..chunk {
                    unsafe {
                        _mm512_store_pd(dst.add((p + q) * NR_AVX512_F64), tr[q]);
                    }
                }
                p += chunk;
            }
        }
    }

    /// Pack `B` (`n x kc`, col-major, stride `ldb`) for NT (`B^T`) into strips of `kc x 8`.
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_b_nt_8(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f64,
        ldb: usize,
        dst_base: *mut f64,
    ) {
        let full_s1 = s1.min(n / NR_AVX512_F64);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(8);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = b.add(p * ldb + s * NR_AVX512_F64);
                        for bi in 0..batch {
                            let src = col.add(bi * NR_AVX512_F64);
                            let dst = dst_base.add(((s + bi) * kc + p) * NR_AVX512_F64);
                            _mm512_store_pd(dst, _mm512_loadu_pd(src));
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let jr = st * NR_AVX512_F64;
            let rem = n - jr;
            let mask = lane_mask8(0, 0, rem);
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX512_F64) };
            for p in 0..kc {
                unsafe {
                    let v = _mm512_maskz_loadu_pd(mask, b.add(p * ldb + jr));
                    _mm512_store_pd(dst, v);
                    dst = dst.add(NR_AVX512_F64);
                }
            }
        }
    }

    /// Zen 5 `24x8` full AVX-512 microkernel: `C[0..24, 0..8] -= ap * bp^T`.
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    pub(super) unsafe fn uk_24x8_full(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        ap_next: *const f64,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));

                    let b0 = _mm512_set1_pd(*$bp);
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);

                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);

                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c22 = _mm512_fnmadd_pd(a2, b2, c22);

                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    c23 = _mm512_fnmadd_pd(a2, b3, c23);

                    let b4 = _mm512_set1_pd(*$bp.add(4));
                    c04 = _mm512_fnmadd_pd(a0, b4, c04);
                    c14 = _mm512_fnmadd_pd(a1, b4, c14);
                    c24 = _mm512_fnmadd_pd(a2, b4, c24);

                    let b5 = _mm512_set1_pd(*$bp.add(5));
                    c05 = _mm512_fnmadd_pd(a0, b5, c05);
                    c15 = _mm512_fnmadd_pd(a1, b5, c15);
                    c25 = _mm512_fnmadd_pd(a2, b5, c25);

                    let b6 = _mm512_set1_pd(*$bp.add(6));
                    c06 = _mm512_fnmadd_pd(a0, b6, c06);
                    c16 = _mm512_fnmadd_pd(a1, b6, c16);
                    c26 = _mm512_fnmadd_pd(a2, b6, c26);

                    let b7 = _mm512_set1_pd(*$bp.add(7));
                    c07 = _mm512_fnmadd_pd(a0, b7, c07);
                    c17 = _mm512_fnmadd_pd(a1, b7, c17);
                    c27 = _mm512_fnmadd_pd(a2, b7, c27);
                }};
            }

            macro_rules! step8 {
                () => {{
                    step!(ap, bp);
                    step!(ap.add(24), bp.add(8));
                    step!(ap.add(48), bp.add(16));
                    step!(ap.add(72), bp.add(24));
                    step!(ap.add(96), bp.add(32));
                    step!(ap.add(120), bp.add(40));
                    step!(ap.add(144), bp.add(48));
                    step!(ap.add(168), bp.add(56));
                    ap = ap.add(192);
                    bp = bp.add(64);
                }};
            }

            macro_rules! pf_c_col {
                ($j:expr) => {{
                    let p = c.add($j * ldc) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(184));
                }};
            }

            if kc >= 96 {
                let mut rem = kc - 96;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(24);
                    bp = bp.add(8);
                    rem -= 1;
                }

                pf_c_col!(0);
                step8!();
                pf_c_col!(1);
                step8!();
                pf_c_col!(2);
                step8!();
                pf_c_col!(3);
                step8!();
                pf_c_col!(4);
                step8!();
                pf_c_col!(5);
                step8!();
                pf_c_col!(6);
                step8!();
                pf_c_col!(7);
                step8!();

                for _ in 0..4 {
                    step8!();
                }
            } else {
                let mut rem = kc;
                if rem >= 32 {
                    macro_rules! step4 {
                        () => {{
                            step!(ap, bp);
                            step!(ap.add(24), bp.add(8));
                            step!(ap.add(48), bp.add(16));
                            step!(ap.add(72), bp.add(24));
                            ap = ap.add(96);
                            bp = bp.add(32);
                        }};
                    }
                    pf_c_col!(0);
                    step4!();
                    pf_c_col!(1);
                    step4!();
                    pf_c_col!(2);
                    step4!();
                    pf_c_col!(3);
                    step4!();
                    pf_c_col!(4);
                    step4!();
                    pf_c_col!(5);
                    step4!();
                    pf_c_col!(6);
                    step4!();
                    pf_c_col!(7);
                    step4!();
                    rem -= 32;
                }
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem >= 4 {
                    step!(ap, bp);
                    step!(ap.add(24), bp.add(8));
                    step!(ap.add(48), bp.add(16));
                    step!(ap.add(72), bp.add(24));
                    ap = ap.add(96);
                    bp = bp.add(32);
                    rem -= 4;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(24);
                    bp = bp.add(8);
                    rem -= 1;
                }
            }

            let an = ap_next as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(an);
            _mm_prefetch::<_MM_HINT_T0>(an.add(64));
            _mm_prefetch::<_MM_HINT_T0>(an.add(128));

            macro_rules! store_col {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    let p = c.add($j * ldc);
                    _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                    _mm512_storeu_pd(p.add(8), _mm512_add_pd(_mm512_loadu_pd(p.add(8)), $r1));
                    _mm512_storeu_pd(p.add(16), _mm512_add_pd(_mm512_loadu_pd(p.add(16)), $r2));
                }};
            }
            store_col!(0, c00, c10, c20);
            store_col!(1, c01, c11, c21);
            store_col!(2, c02, c12, c22);
            store_col!(3, c03, c13, c23);
            store_col!(4, c04, c14, c24);
            store_col!(5, c05, c15, c25);
            store_col!(6, c06, c16, c26);
            store_col!(7, c07, c17, c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_24x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));
                    let b0 = _mm512_set1_pd(*$bp);
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c22 = _mm512_fnmadd_pd(a2, b2, c22);
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    c23 = _mm512_fnmadd_pd(a2, b3, c23);
                    let b4 = _mm512_set1_pd(*$bp.add(4));
                    c04 = _mm512_fnmadd_pd(a0, b4, c04);
                    c14 = _mm512_fnmadd_pd(a1, b4, c14);
                    c24 = _mm512_fnmadd_pd(a2, b4, c24);
                    let b5 = _mm512_set1_pd(*$bp.add(5));
                    c05 = _mm512_fnmadd_pd(a0, b5, c05);
                    c15 = _mm512_fnmadd_pd(a1, b5, c15);
                    c25 = _mm512_fnmadd_pd(a2, b5, c25);
                    let b6 = _mm512_set1_pd(*$bp.add(6));
                    c06 = _mm512_fnmadd_pd(a0, b6, c06);
                    c16 = _mm512_fnmadd_pd(a1, b6, c16);
                    c26 = _mm512_fnmadd_pd(a2, b6, c26);
                    let b7 = _mm512_set1_pd(*$bp.add(7));
                    c07 = _mm512_fnmadd_pd(a0, b7, c07);
                    c17 = _mm512_fnmadd_pd(a1, b7, c17);
                    c27 = _mm512_fnmadd_pd(a2, b7, c27);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m2 = lane_mask8(16, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                        _mm512_storeu_pd(p.add(8), _mm512_add_pd(_mm512_loadu_pd(p.add(8)), $r1));
                        if m2 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(16),
                                m2,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m2, p.add(16)), $r2),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10, c20);
            st!(1, c01, c11, c21);
            st!(2, c02, c12, c22);
            st!(3, c03, c13, c23);
            st!(4, c04, c14, c24);
            st!(5, c05, c15, c25);
            st!(6, c06, c16, c26);
            st!(7, c07, c17, c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_16x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);
            let (mut c04, mut c14) = (z, z);
            let (mut c05, mut c15) = (z, z);
            let (mut c06, mut c16) = (z, z);
            let (mut c07, mut c17) = (z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let b0 = _mm512_set1_pd(*$bp);
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    let b4 = _mm512_set1_pd(*$bp.add(4));
                    c04 = _mm512_fnmadd_pd(a0, b4, c04);
                    c14 = _mm512_fnmadd_pd(a1, b4, c14);
                    let b5 = _mm512_set1_pd(*$bp.add(5));
                    c05 = _mm512_fnmadd_pd(a0, b5, c05);
                    c15 = _mm512_fnmadd_pd(a1, b5, c15);
                    let b6 = _mm512_set1_pd(*$bp.add(6));
                    c06 = _mm512_fnmadd_pd(a0, b6, c06);
                    c16 = _mm512_fnmadd_pd(a1, b6, c16);
                    let b7 = _mm512_set1_pd(*$bp.add(7));
                    c07 = _mm512_fnmadd_pd(a0, b7, c07);
                    c17 = _mm512_fnmadd_pd(a1, b7, c17);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m1 = lane_mask8(8, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                        if m1 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(8),
                                m1,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10);
            st!(1, c01, c11);
            st!(2, c02, c12);
            st!(3, c03, c13);
            st!(4, c04, c14);
            st!(5, c05, c15);
            st!(6, c06, c16);
            st!(7, c07, c17);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_8x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    c0 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp), c0);
                    c1 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(1)), c1);
                    c2 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(2)), c2);
                    c3 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(3)), c3);
                    c4 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(4)), c4);
                    c5 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(5)), c5);
                    c6 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(6)), c6);
                    c7 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(7)), c7);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m0 = lane_mask8(0, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_mask_storeu_pd(
                            p,
                            m0,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                        );
                    }
                }};
            }
            st!(0, c0);
            st!(1, c1);
            st!(2, c2);
            st!(3, c3);
            st!(4, c4);
            st!(5, c5);
            st!(6, c6);
            st!(7, c7);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_24x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));
                    let b0 = _mm512_set1_pd(*$bp);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c22 = _mm512_fnmadd_pd(a2, b2, c22);
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    c23 = _mm512_fnmadd_pd(a2, b3, c23);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m2 = lane_mask8(16, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                        _mm512_storeu_pd(p.add(8), _mm512_add_pd(_mm512_loadu_pd(p.add(8)), $r1));
                        if m2 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(16),
                                m2,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m2, p.add(16)), $r2),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10, c20);
            st!(1, c01, c11, c21);
            st!(2, c02, c12, c22);
            st!(3, c03, c13, c23);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_16x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let b0 = _mm512_set1_pd(*$bp);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m1 = lane_mask8(8, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                        if m1 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(8),
                                m1,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10);
            st!(1, c01, c11);
            st!(2, c02, c12);
            st!(3, c03, c13);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_8x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    c0 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp), c0);
                    c1 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(1)), c1);
                    c2 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(2)), c2);
                    c3 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(3)), c3);
                }};
            }
            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            let m0 = lane_mask8(0, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_mask_storeu_pd(
                            p,
                            m0,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                        );
                    }
                }};
            }
            st!(0, c0);
            st!(1, c1);
            st!(2, c2);
            st!(3, c3);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn dispatch_edge_uk(
        kc: usize,
        ap: *const f64,
        bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            if nr_eff <= 4 {
                if mr_eff <= 8 {
                    uk_8x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
                } else if mr_eff <= 16 {
                    uk_16x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
                } else {
                    uk_24x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
                }
            } else if mr_eff <= 8 {
                uk_8x8_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
            } else if mr_eff <= 16 {
                uk_16x8_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
            } else {
                uk_24x8_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff);
            }
        }
    }

    // ---- Fast Unpacked Rank-1 / Rank-2 / Small-Front NN Paths ----

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank1_nn_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j * ldb);
                let vb = _mm512_set1_pd(bj);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 16 <= m {
                    let a0 = _mm512_loadu_pd(a.add(i));
                    let a1 = _mm512_loadu_pd(a.add(i + 8));
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let c1 = _mm512_loadu_pd(cj.add(i + 8));
                    _mm512_storeu_pd(cj.add(i), _mm512_fnmadd_pd(a0, vb, c0));
                    _mm512_storeu_pd(cj.add(i + 8), _mm512_fnmadd_pd(a1, vb, c1));
                    i += 16;
                }
                while i + 8 <= m {
                    let a0 = _mm512_loadu_pd(a.add(i));
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    _mm512_storeu_pd(cj.add(i), _mm512_fnmadd_pd(a0, vb, c0));
                    i += 8;
                }
                while i < m {
                    *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank2_nn_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let a1p = a.add(lda);
            for j in j0..j1 {
                let bcol = b.add(j * ldb);
                let b0s = *bcol;
                let b1s = *bcol.add(1);
                let vb0 = _mm512_set1_pd(b0s);
                let vb1 = _mm512_set1_pd(b1s);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 16 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let c1 = _mm512_loadu_pd(cj.add(i + 8));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i + 8)), vb0, c1);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1p.add(i)), vb1, r0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1p.add(i + 8)), vb1, r1);
                    _mm512_storeu_pd(cj.add(i), r0);
                    _mm512_storeu_pd(cj.add(i + 8), r1);
                    i += 16;
                }
                while i + 8 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1p.add(i)), vb1, r0);
                    _mm512_storeu_pd(cj.add(i), r0);
                    i += 8;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a1p.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    /// Direct unpacked NN fast path for small fronts (zero TLS borrow, zero packing).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn unpacked_nn_avx512(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut i = 0usize;
            while i < m {
                let mr = (m - i).min(24);
                let a_row = a.add(i);
                let c_row = c.add(i);
                let mut j = 0usize;

                if mr <= 8 {
                    let mask = lane_mask8(0, 0, mr);
                    while j + 8 <= n {
                        let z = _mm512_setzero_pd();
                        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                        let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
                        let b0 = b.add(j * ldb);
                        let b1 = b.add((j + 1) * ldb);
                        let b2 = b.add((j + 2) * ldb);
                        let b3 = b.add((j + 3) * ldb);
                        let b4 = b.add((j + 4) * ldb);
                        let b5 = b.add((j + 5) * ldb);
                        let b6 = b.add((j + 6) * ldb);
                        let b7 = b.add((j + 7) * ldb);
                        for p in 0..k {
                            let av = _mm512_maskz_loadu_pd(mask, a_row.add(p * lda));
                            c0 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b0.add(p)), c0);
                            c1 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b1.add(p)), c1);
                            c2 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b2.add(p)), c2);
                            c3 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b3.add(p)), c3);
                            c4 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b4.add(p)), c4);
                            c5 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b5.add(p)), c5);
                            c6 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b6.add(p)), c6);
                            c7 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b7.add(p)), c7);
                        }
                        for (jj, r) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
                            let cp = c_row.add((j + jj) * ldc);
                            _mm512_mask_storeu_pd(
                                cp,
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp), r),
                            );
                        }
                        j += 8;
                    }
                    while j < n {
                        let cp = c_row.add(j * ldc);
                        // Keep the same reduction order as the full tiles. A
                        // column can move into a tail when a DAG task splits TRSM.
                        let mut acc = _mm512_setzero_pd();
                        let bp = b.add(j * ldb);
                        for p in 0..k {
                            let av = _mm512_maskz_loadu_pd(mask, a_row.add(p * lda));
                            acc = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(p)), acc);
                        }
                        _mm512_mask_storeu_pd(
                            cp,
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp), acc),
                        );
                        j += 1;
                    }
                } else if mr <= 16 {
                    let mask = lane_mask8(8, 0, mr);
                    while j + 4 <= n {
                        let z = _mm512_setzero_pd();
                        let (mut c00, mut c10) = (z, z);
                        let (mut c01, mut c11) = (z, z);
                        let (mut c02, mut c12) = (z, z);
                        let (mut c03, mut c13) = (z, z);
                        let b0 = b.add(j * ldb);
                        let b1 = b.add((j + 1) * ldb);
                        let b2 = b.add((j + 2) * ldb);
                        let b3 = b.add((j + 3) * ldb);
                        for p in 0..k {
                            let ap = a_row.add(p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_maskz_loadu_pd(mask, ap.add(8));
                            let v0 = _mm512_set1_pd(*b0.add(p));
                            let v1 = _mm512_set1_pd(*b1.add(p));
                            let v2 = _mm512_set1_pd(*b2.add(p));
                            let v3 = _mm512_set1_pd(*b3.add(p));
                            c00 = _mm512_fnmadd_pd(a0, v0, c00);
                            c10 = _mm512_fnmadd_pd(a1, v0, c10);
                            c01 = _mm512_fnmadd_pd(a0, v1, c01);
                            c11 = _mm512_fnmadd_pd(a1, v1, c11);
                            c02 = _mm512_fnmadd_pd(a0, v2, c02);
                            c12 = _mm512_fnmadd_pd(a1, v2, c12);
                            c03 = _mm512_fnmadd_pd(a0, v3, c03);
                            c13 = _mm512_fnmadd_pd(a1, v3, c13);
                        }
                        for (jj, (r0, r1)) in
                            [(c00, c10), (c01, c11), (c02, c12), (c03, c13)]
                                .into_iter()
                                .enumerate()
                        {
                            let cp = c_row.add((j + jj) * ldc);
                            _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), r0));
                            _mm512_mask_storeu_pd(
                                cp.add(8),
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(8)), r1),
                            );
                        }
                        j += 4;
                    }
                    while j < n {
                        let cp = c_row.add(j * ldc);
                        let mut c00 = _mm512_setzero_pd();
                        let mut c10 = _mm512_setzero_pd();
                        let bp = b.add(j * ldb);
                        for p in 0..k {
                            let ap = a_row.add(p * lda);
                            let vb = _mm512_set1_pd(*bp.add(p));
                            c00 = _mm512_fnmadd_pd(_mm512_loadu_pd(ap), vb, c00);
                            c10 = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, ap.add(8)), vb, c10);
                        }
                        _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), c00));
                        _mm512_mask_storeu_pd(
                            cp.add(8),
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(8)), c10),
                        );
                        j += 1;
                    }
                } else {
                    let mask = lane_mask8(16, 0, mr);
                    while j + 4 <= n {
                        let z = _mm512_setzero_pd();
                        let (mut c00, mut c10, mut c20) = (z, z, z);
                        let (mut c01, mut c11, mut c21) = (z, z, z);
                        let (mut c02, mut c12, mut c22) = (z, z, z);
                        let (mut c03, mut c13, mut c23) = (z, z, z);
                        let b0 = b.add(j * ldb);
                        let b1 = b.add((j + 1) * ldb);
                        let b2 = b.add((j + 2) * ldb);
                        let b3 = b.add((j + 3) * ldb);
                        for p in 0..k {
                            let ap = a_row.add(p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_loadu_pd(ap.add(8));
                            let a2 = _mm512_maskz_loadu_pd(mask, ap.add(16));
                            let v0 = _mm512_set1_pd(*b0.add(p));
                            let v1 = _mm512_set1_pd(*b1.add(p));
                            let v2 = _mm512_set1_pd(*b2.add(p));
                            let v3 = _mm512_set1_pd(*b3.add(p));
                            c00 = _mm512_fnmadd_pd(a0, v0, c00);
                            c10 = _mm512_fnmadd_pd(a1, v0, c10);
                            c20 = _mm512_fnmadd_pd(a2, v0, c20);
                            c01 = _mm512_fnmadd_pd(a0, v1, c01);
                            c11 = _mm512_fnmadd_pd(a1, v1, c11);
                            c21 = _mm512_fnmadd_pd(a2, v1, c21);
                            c02 = _mm512_fnmadd_pd(a0, v2, c02);
                            c12 = _mm512_fnmadd_pd(a1, v2, c12);
                            c22 = _mm512_fnmadd_pd(a2, v2, c22);
                            c03 = _mm512_fnmadd_pd(a0, v3, c03);
                            c13 = _mm512_fnmadd_pd(a1, v3, c13);
                            c23 = _mm512_fnmadd_pd(a2, v3, c23);
                        }
                        for (jj, (r0, r1, r2)) in [
                            (c00, c10, c20),
                            (c01, c11, c21),
                            (c02, c12, c22),
                            (c03, c13, c23),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let cp = c_row.add((j + jj) * ldc);
                            _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), r0));
                            _mm512_storeu_pd(
                                cp.add(8),
                                _mm512_add_pd(_mm512_loadu_pd(cp.add(8)), r1),
                            );
                            _mm512_mask_storeu_pd(
                                cp.add(16),
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(16)), r2),
                            );
                        }
                        j += 4;
                    }
                    while j < n {
                        let cp = c_row.add(j * ldc);
                        let mut c00 = _mm512_setzero_pd();
                        let mut c10 = _mm512_setzero_pd();
                        let mut c20 = _mm512_setzero_pd();
                        let bp = b.add(j * ldb);
                        for p in 0..k {
                            let ap = a_row.add(p * lda);
                            let vb = _mm512_set1_pd(*bp.add(p));
                            c00 = _mm512_fnmadd_pd(_mm512_loadu_pd(ap), vb, c00);
                            c10 = _mm512_fnmadd_pd(_mm512_loadu_pd(ap.add(8)), vb, c10);
                            c20 =
                                _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, ap.add(16)), vb, c20);
                        }
                        _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), c00));
                        _mm512_storeu_pd(cp.add(8), _mm512_add_pd(_mm512_loadu_pd(cp.add(8)), c10));
                        _mm512_mask_storeu_pd(
                            cp.add(16),
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(16)), c20),
                        );
                        j += 1;
                    }
                }
                i += mr;
            }
        }
    }

    // ---- Macro-Tile Execution & Zen 5 Cache Blocking ----

    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn run_rect_macro_tile(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX512_F64;
        let is1 = ic1.div_ceil(MR_AVX512_F64);

        for js in js0..js1 {
            let jg = js * NR_AVX512_F64;
            let nr_eff = (n - jg).min(NR_AVX512_F64);
            let bp = unsafe { pb.add(js * NR_AVX512_F64 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX512_F64;
                let mr_eff = (m - ig).min(MR_AVX512_F64);
                let ap = unsafe { pa.add(is * MR_AVX512_F64 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if mr_eff == MR_AVX512_F64 && nr_eff == NR_AVX512_F64 {
                    let ap_next = if is + 1 < is1 {
                        unsafe { pa.add((is + 1) * MR_AVX512_F64 * kc) }
                    } else {
                        ap
                    };
                    unsafe { uk_24x8_full(kc, ap, bp, ct, ldc, ap_next) };
                } else {
                    unsafe { dispatch_edge_uk(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                }
            }
        }
    }

    #[inline]
    fn choose_kc_avx512(m: usize, n: usize, k: usize) -> usize {
        const KC_MAX: usize = 384;
        const L3_PACK_BUDGET_DOUBLES: usize = 8 * 1024 * 1024; // 64 MiB
        let mn = m.saturating_add(n).max(1);
        let l3_kc = (L3_PACK_BUDGET_DOUBLES / mn).clamp(128, KC_MAX);
        let kc_cap = (l3_kc & !15).max(128);
        if k <= kc_cap {
            k
        } else {
            let chunks = k.div_ceil(kc_cap);
            k.div_ceil(chunks)
        }
    }

    #[inline]
    pub(super) fn choose_tiles_avx512(m: usize, n: usize, kc: usize, nt: usize) -> (usize, usize) {
        if nt <= 1 {
            let mc_l2 = ((73_728 / kc.max(1)) / MR_AVX512_F64).clamp(2, 24) * MR_AVX512_F64;
            let nc_l3 = (512usize / NR_AVX512_F64) * NR_AVX512_F64;
            return (mc_l2, nc_l3);
        }
        let l2_budget = if nt > 8 { 49_152usize } else { 73_728usize };
        let mc_l2 = ((l2_budget / kc.max(1)) / MR_AVX512_F64).clamp(2, 16) * MR_AVX512_F64;
        let dim = m.max(n);
        let (raw_mc, raw_nc) = if dim <= 256 {
            (48usize, 24usize)
        } else if dim <= 512 {
            (48, 48)
        } else if dim <= 1024 {
            (72, 64)
        } else if dim <= 1536 {
            (96, 64)
        } else if dim <= 3072 {
            (mc_l2.min(168), 96)
        } else if kc <= 256 {
            (mc_l2, 128)
        } else {
            (mc_l2, 96)
        };
        let mc = (raw_mc / MR_AVX512_F64).max(1) * MR_AVX512_F64;
        let nc = (raw_nc / NR_AVX512_F64).max(1) * NR_AVX512_F64;
        (mc, nc)
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn pack_a_dispatch(
        layout: GemmLayout,
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        a: *const f64,
        lda: usize,
        pa: *mut f64,
    ) {
        match layout {
            GemmLayout::Nn | GemmLayout::Nt => unsafe {
                pack_a_nn_24(m, s0, s1, kc, a.add(pc * lda), lda, pa);
            },
            GemmLayout::Tn => unsafe {
                pack_a_t_24(m, s0, s1, kc, a.add(pc), lda, pa);
            },
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn pack_b_dispatch(
        layout: GemmLayout,
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        b: *const f64,
        ldb: usize,
        pb: *mut f64,
    ) {
        match layout {
            GemmLayout::Nn | GemmLayout::Tn => unsafe {
                pack_b_nn_8(n, s0, s1, kc, b.add(pc), ldb, pb);
            },
            GemmLayout::Nt => unsafe {
                pack_b_nt_8(n, s0, s1, kc, b.add(pc * ldb), ldb, pb);
            },
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_sub_avx512(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        if layout == GemmLayout::Nn {
            if k == 1 {
                unsafe { rank1_nn_range(m, 0, n, a, b, ldb, c, ldc) };
                return;
            }
            if k == 2 {
                unsafe { rank2_nn_range(m, 0, n, a, lda, b, ldb, c, ldc) };
                return;
            }
            if (m <= 48 && (n <= 64 || k <= 16)) || (k <= 16 && m <= 96 && n <= 96) {
                unsafe { unpacked_nn_avx512(m, n, k, a, lda, b, ldb, c, ldc) };
                return;
            }
        }

        TL_WS_F64.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_avx512(m, n, k);
            let (mc, nc_slab) = choose_tiles_avx512(m, n, kc_step, 1);
            let n_a = m.div_ceil(MR_AVX512_F64);
            let n_b = n.div_ceil(NR_AVX512_F64);
            let slab_strips = (nc_slab / NR_AVX512_F64).max(1);

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX512_F64, kc));
                let pb = ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX512_F64, kc));
                unsafe {
                    pack_a_dispatch(layout, m, 0, n_a, kc, pc, a, lda, pa);
                    pack_b_dispatch(layout, n, 0, n_b, kc, pc, b, ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = 0usize;
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            run_rect_macro_tile(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_sub_par_avx512<P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        nt: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        if layout == GemmLayout::Nn && (k == 1 || k == 2) {
            let chunk = 16usize;
            let n_chunks = n.div_ceil(chunk);
            par_for(n_chunks, &|ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(n);
                unsafe {
                    if k == 1 {
                        rank1_nn_range(m, j0, j1, a_s.ptr(), b_s.ptr(), ldb, c_s.ptr(), ldc);
                    } else {
                        rank2_nn_range(m, j0, j1, a_s.ptr(), lda, b_s.ptr(), ldb, c_s.ptr(), ldc);
                    }
                }
            });
            return;
        }

        let mut lease = SharedLeaseF64::acquire();
        let ws = lease.get_mut();
        let kc_step = choose_kc_avx512(m, n, k);
        let (mc, nc_slab) = choose_tiles_avx512(m, n, kc_step, nt);
        let n_a = m.div_ceil(MR_AVX512_F64);
        let n_b = n.div_ceil(NR_AVX512_F64);
        let slab_strips = (nc_slab / NR_AVX512_F64).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = 0usize;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let pa_s = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX512_F64, kc_step)));
        let pb_s = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX512_F64, kc_step)));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);

            par_for(pack_tasks, &|tid| unsafe {
                let (a_s0, a_s1) = crate::parallel::split_range(tid, n_a, pack_tasks);
                if a_s0 < a_s1 {
                    pack_a_dispatch(layout, m, a_s0, a_s1, kc, pc, a_s.ptr(), lda, pa_s.ptr());
                }
                let (b_s0, b_s1) = crate::parallel::split_range(tid, n_b, pack_tasks);
                if b_s0 < b_s1 {
                    pack_b_dispatch(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
                }
            });

            par_for(tiles_slice.len(), &|ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_rect_macro_tile(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }
}

// ============================================================================
// AVX-512 FP32 Backend (Zen 5 48x8 Microkernel, 768 FLOPs/K-step, avx512f+fma ONLY)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512_f32 {
    use std::arch::x86_64::*;

    use super::{
        GemmLayout, MR_AVX512_F32, NR_AVX512_F32, SharedLeaseF32, SyncConstPtr, SyncMutPtr,
        TL_WS_F32,
    };

    #[inline(always)]
    fn lane_mask16(base: usize, lo: usize, hi: usize) -> __mmask16 {
        let start = lo.saturating_sub(base).min(16);
        let end = hi.saturating_sub(base).min(16);
        if start >= end {
            0
        } else {
            let len = end - start;
            let ones: u16 = if len == 16 {
                0xFFFF
            } else {
                ((1u32 << len) - 1) as u16
            };
            ones << start
        }
    }

    /// Standard 8x8 f32 AVX2 transpose (available under `avx512f`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn transpose_8x8_ps(
        r0: __m256,
        r1: __m256,
        r2: __m256,
        r3: __m256,
        r4: __m256,
        r5: __m256,
        r6: __m256,
        r7: __m256,
    ) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);

        let s0 = _mm256_shuffle_ps::<0x4E>(t0, t2);
        let s0 = _mm256_blend_ps::<0xCC>(t0, s0);
        // Clean standard 4-lane shuffle:
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        let _ = s0;

        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_a_nn_48_f32(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(m / MR_AVX512_F32);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(4);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = a.add(p * lda + s * MR_AVX512_F32);
                        for bi in 0..batch {
                            let src = col.add(bi * MR_AVX512_F32);
                            let dst = dst_base.add(((s + bi) * kc + p) * MR_AVX512_F32);
                            _mm512_store_ps(dst, _mm512_loadu_ps(src));
                            _mm512_store_ps(dst.add(16), _mm512_loadu_ps(src.add(16)));
                            _mm512_store_ps(dst.add(32), _mm512_loadu_ps(src.add(32)));
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let ir = st * MR_AVX512_F32;
            let rem = m - ir;
            let m0 = lane_mask16(0, 0, rem);
            let m1 = lane_mask16(16, 0, rem);
            let m2 = lane_mask16(32, 0, rem);
            let z = _mm512_setzero_ps();
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX512_F32) };
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = if m0 != 0 { _mm512_maskz_loadu_ps(m0, src) } else { z };
                    let v1 = if m1 != 0 { _mm512_maskz_loadu_ps(m1, src.add(16)) } else { z };
                    let v2 = if m2 != 0 { _mm512_maskz_loadu_ps(m2, src.add(32)) } else { z };
                    _mm512_store_ps(dst, v0);
                    _mm512_store_ps(dst.add(16), v1);
                    _mm512_store_ps(dst.add(32), v2);
                    dst = dst.add(MR_AVX512_F32);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_a_t_48_f32(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        dst_base: *mut f32,
    ) {
        let z256 = _mm256_setzero_ps();
        for st in s0..s1 {
            let ir = st * MR_AVX512_F32;
            let rem_m = (m - ir).min(MR_AVX512_F32);
            let strip_dst = unsafe { dst_base.add(st * kc * MR_AVX512_F32) };
            for sub in 0..6 {
                let col_off = sub * 8;
                let sub_rem = rem_m.saturating_sub(col_off).min(8);
                if sub_rem == 0 {
                    for p in 0..kc {
                        unsafe {
                            _mm256_store_ps(strip_dst.add(p * MR_AVX512_F32 + col_off), z256);
                        }
                    }
                    continue;
                }
                let mut p = 0usize;
                if sub_rem == 8 {
                    let c0 = unsafe { a.add((ir + col_off) * lda) };
                    let c1 = unsafe { a.add((ir + col_off + 1) * lda) };
                    let c2 = unsafe { a.add((ir + col_off + 2) * lda) };
                    let c3 = unsafe { a.add((ir + col_off + 3) * lda) };
                    let c4 = unsafe { a.add((ir + col_off + 4) * lda) };
                    let c5 = unsafe { a.add((ir + col_off + 5) * lda) };
                    let c6 = unsafe { a.add((ir + col_off + 6) * lda) };
                    let c7 = unsafe { a.add((ir + col_off + 7) * lda) };
                    while p + 8 <= kc {
                        unsafe {
                            let tr = transpose_8x8_ps(
                                _mm256_loadu_ps(c0.add(p)),
                                _mm256_loadu_ps(c1.add(p)),
                                _mm256_loadu_ps(c2.add(p)),
                                _mm256_loadu_ps(c3.add(p)),
                                _mm256_loadu_ps(c4.add(p)),
                                _mm256_loadu_ps(c5.add(p)),
                                _mm256_loadu_ps(c6.add(p)),
                                _mm256_loadu_ps(c7.add(p)),
                            );
                            for q in 0..8 {
                                _mm256_store_ps(
                                    strip_dst.add((p + q) * MR_AVX512_F32 + col_off),
                                    tr[q],
                                );
                            }
                        }
                        p += 8;
                    }
                }
                while p < kc {
                    unsafe {
                        let d = strip_dst.add(p * MR_AVX512_F32 + col_off);
                        for jj in 0..sub_rem {
                            *d.add(jj) = *a.add((ir + col_off + jj) * lda + p);
                        }
                        for jj in sub_rem..8 {
                            *d.add(jj) = 0.0;
                        }
                    }
                    p += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_b_nn_8_f32(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f32,
        ldb: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(n / NR_AVX512_F32);
        for st in s0..full_s1 {
            let jr = st * NR_AVX512_F32;
            let dst = unsafe { dst_base.add(st * kc * NR_AVX512_F32) };
            let c0 = unsafe { b.add(jr * ldb) };
            let c1 = unsafe { b.add((jr + 1) * ldb) };
            let c2 = unsafe { b.add((jr + 2) * ldb) };
            let c3 = unsafe { b.add((jr + 3) * ldb) };
            let c4 = unsafe { b.add((jr + 4) * ldb) };
            let c5 = unsafe { b.add((jr + 5) * ldb) };
            let c6 = unsafe { b.add((jr + 6) * ldb) };
            let c7 = unsafe { b.add((jr + 7) * ldb) };

            let mut p = 0usize;
            while p + 8 <= kc {
                unsafe {
                    let tr = transpose_8x8_ps(
                        _mm256_loadu_ps(c0.add(p)),
                        _mm256_loadu_ps(c1.add(p)),
                        _mm256_loadu_ps(c2.add(p)),
                        _mm256_loadu_ps(c3.add(p)),
                        _mm256_loadu_ps(c4.add(p)),
                        _mm256_loadu_ps(c5.add(p)),
                        _mm256_loadu_ps(c6.add(p)),
                        _mm256_loadu_ps(c7.add(p)),
                    );
                    let dp = dst.add(p * NR_AVX512_F32);
                    for q in 0..8 {
                        _mm256_store_ps(dp.add(q * 8), tr[q]);
                    }
                }
                p += 8;
            }
            while p < kc {
                unsafe {
                    let dp = dst.add(p * NR_AVX512_F32);
                    *dp = *c0.add(p);
                    *dp.add(1) = *c1.add(p);
                    *dp.add(2) = *c2.add(p);
                    *dp.add(3) = *c3.add(p);
                    *dp.add(4) = *c4.add(p);
                    *dp.add(5) = *c5.add(p);
                    *dp.add(6) = *c6.add(p);
                    *dp.add(7) = *c7.add(p);
                }
                p += 1;
            }
        }

        if full_s1 < s1 {
            let st = full_s1;
            let jr = st * NR_AVX512_F32;
            let rem_n = n - jr;
            let dst = unsafe { dst_base.add(st * kc * NR_AVX512_F32) };
            for p in 0..kc {
                unsafe {
                    let dp = dst.add(p * NR_AVX512_F32);
                    for jj in 0..rem_n {
                        *dp.add(jj) = *b.add((jr + jj) * ldb + p);
                    }
                    for jj in rem_n..NR_AVX512_F32 {
                        *dp.add(jj) = 0.0;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_b_nt_8_f32(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f32,
        ldb: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(n / NR_AVX512_F32);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(8);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = b.add(p * ldb + s * NR_AVX512_F32);
                        for bi in 0..batch {
                            let src = col.add(bi * NR_AVX512_F32);
                            let dst = dst_base.add(((s + bi) * kc + p) * NR_AVX512_F32);
                            _mm256_store_ps(dst, _mm256_loadu_ps(src));
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }
        if full_s1 < s1 {
            let st = full_s1;
            let jr = st * NR_AVX512_F32;
            let rem = n - jr;
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX512_F32) };
            for p in 0..kc {
                unsafe {
                    let src = b.add(p * ldb + jr);
                    for jj in 0..rem {
                        *dst.add(jj) = *src.add(jj);
                    }
                    for jj in rem..NR_AVX512_F32 {
                        *dst.add(jj) = 0.0;
                    }
                    dst = dst.add(NR_AVX512_F32);
                }
            }
        }
    }

    /// Zen 5 `48x8` full AVX-512 FP32 microkernel: `C[0..48, 0..8] -= ap * bp^T`.
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_48x8_full_f32(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        ap_next: *const f32,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));
                    let a2 = _mm512_load_ps($ap.add(32));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);
                    c20 = _mm512_fnmadd_ps(a2, b0, c20);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);
                    c21 = _mm512_fnmadd_ps(a2, b1, c21);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);
                    c22 = _mm512_fnmadd_ps(a2, b2, c22);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);
                    c23 = _mm512_fnmadd_ps(a2, b3, c23);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);
                    c24 = _mm512_fnmadd_ps(a2, b4, c24);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);
                    c25 = _mm512_fnmadd_ps(a2, b5, c25);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);
                    c26 = _mm512_fnmadd_ps(a2, b6, c26);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                    c27 = _mm512_fnmadd_ps(a2, b7, c27);
                }};
            }

            macro_rules! step8 {
                () => {{
                    step!(ap, bp);
                    step!(ap.add(48), bp.add(8));
                    step!(ap.add(96), bp.add(16));
                    step!(ap.add(144), bp.add(24));
                    step!(ap.add(192), bp.add(32));
                    step!(ap.add(240), bp.add(40));
                    step!(ap.add(288), bp.add(48));
                    step!(ap.add(336), bp.add(56));
                    ap = ap.add(384);
                    bp = bp.add(64);
                }};
            }

            macro_rules! pf_c_col {
                ($j:expr) => {{
                    let p = c.add($j * ldc) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(188));
                }};
            }

            if kc >= 96 {
                let mut rem = kc - 96;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(48);
                    bp = bp.add(8);
                    rem -= 1;
                }
                pf_c_col!(0);
                step8!();
                pf_c_col!(1);
                step8!();
                pf_c_col!(2);
                step8!();
                pf_c_col!(3);
                step8!();
                pf_c_col!(4);
                step8!();
                pf_c_col!(5);
                step8!();
                pf_c_col!(6);
                step8!();
                pf_c_col!(7);
                step8!();
                for _ in 0..4 {
                    step8!();
                }
            } else {
                let mut rem = kc;
                while rem >= 4 {
                    step!(ap, bp);
                    step!(ap.add(48), bp.add(8));
                    step!(ap.add(96), bp.add(16));
                    step!(ap.add(144), bp.add(24));
                    ap = ap.add(192);
                    bp = bp.add(32);
                    rem -= 4;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(48);
                    bp = bp.add(8);
                    rem -= 1;
                }
            }

            let an = ap_next as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(an);
            _mm_prefetch::<_MM_HINT_T0>(an.add(64));
            _mm_prefetch::<_MM_HINT_T0>(an.add(128));

            macro_rules! store_col {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    let p = c.add($j * ldc);
                    _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), $r0));
                    _mm512_storeu_ps(p.add(16), _mm512_add_ps(_mm512_loadu_ps(p.add(16)), $r1));
                    _mm512_storeu_ps(p.add(32), _mm512_add_ps(_mm512_loadu_ps(p.add(32)), $r2));
                }};
            }
            store_col!(0, c00, c10, c20);
            store_col!(1, c01, c11, c21);
            store_col!(2, c02, c12, c22);
            store_col!(3, c03, c13, c23);
            store_col!(4, c04, c14, c24);
            store_col!(5, c05, c15, c25);
            store_col!(6, c06, c16, c26);
            store_col!(7, c07, c17, c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_32x8_edge_f32(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);
            let (mut c04, mut c14) = (z, z);
            let (mut c05, mut c15) = (z, z);
            let (mut c06, mut c16) = (z, z);
            let (mut c07, mut c17) = (z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));
                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);
                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);
                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);
                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);
                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);
                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);
                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);
                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                }};
            }

            let mut rem = kc;
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(48), bp.add(8));
                step!(ap.add(96), bp.add(16));
                step!(ap.add(144), bp.add(24));
                ap = ap.add(192);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(48);
                bp = bp.add(8);
                rem -= 1;
            }

            let m1 = lane_mask16(16, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), $r0));
                        if m1 != 0 {
                            _mm512_mask_storeu_ps(
                                p.add(16),
                                m1,
                                _mm512_add_ps(_mm512_maskz_loadu_ps(m1, p.add(16)), $r1),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10);
            st!(1, c01, c11);
            st!(2, c02, c12);
            st!(3, c03, c13);
            st!(4, c04, c14);
            st!(5, c05, c15);
            st!(6, c06, c16);
            st!(7, c07, c17);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_16x8_edge_f32(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    c0 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp), c0);
                    c1 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(1)), c1);
                    c2 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(2)), c2);
                    c3 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(3)), c3);
                    c4 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(4)), c4);
                    c5 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(5)), c5);
                    c6 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(6)), c6);
                    c7 = _mm512_fnmadd_ps(a0, _mm512_set1_ps(*$bp.add(7)), c7);
                }};
            }
            let mut rem = kc;
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(48), bp.add(8));
                step!(ap.add(96), bp.add(16));
                step!(ap.add(144), bp.add(24));
                ap = ap.add(192);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(48);
                bp = bp.add(8);
                rem -= 1;
            }
            let m0 = lane_mask16(0, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        _mm512_mask_storeu_ps(
                            p,
                            m0,
                            _mm512_add_ps(_mm512_maskz_loadu_ps(m0, p), $r0),
                        );
                    }
                }};
            }
            st!(0, c0);
            st!(1, c1);
            st!(2, c2);
            st!(3, c3);
            st!(4, c4);
            st!(5, c5);
            st!(6, c6);
            st!(7, c7);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_48x8_edge_f32(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));
                    let a2 = _mm512_load_ps($ap.add(32));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);
                    c20 = _mm512_fnmadd_ps(a2, b0, c20);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);
                    c21 = _mm512_fnmadd_ps(a2, b1, c21);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);
                    c22 = _mm512_fnmadd_ps(a2, b2, c22);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);
                    c23 = _mm512_fnmadd_ps(a2, b3, c23);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);
                    c24 = _mm512_fnmadd_ps(a2, b4, c24);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);
                    c25 = _mm512_fnmadd_ps(a2, b5, c25);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);
                    c26 = _mm512_fnmadd_ps(a2, b6, c26);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                    c27 = _mm512_fnmadd_ps(a2, b7, c27);
                }};
            }

            let mut rem = kc;
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(48), bp.add(8));
                step!(ap.add(96), bp.add(16));
                step!(ap.add(144), bp.add(24));
                ap = ap.add(192);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(48);
                bp = bp.add(8);
                rem -= 1;
            }

            let m0 = lane_mask16(0, 0, mr_eff);
            let m1 = lane_mask16(16, 0, mr_eff);
            let m2 = lane_mask16(32, 0, mr_eff);
            macro_rules! st {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    if $j < nr_eff {
                        let p = c.add($j * ldc);
                        if m0 != 0 {
                            _mm512_mask_storeu_ps(
                                p,
                                m0,
                                _mm512_add_ps(_mm512_maskz_loadu_ps(m0, p), $r0),
                            );
                        }
                        if m1 != 0 {
                            _mm512_mask_storeu_ps(
                                p.add(16),
                                m1,
                                _mm512_add_ps(_mm512_maskz_loadu_ps(m1, p.add(16)), $r1),
                            );
                        }
                        if m2 != 0 {
                            _mm512_mask_storeu_ps(
                                p.add(32),
                                m2,
                                _mm512_add_ps(_mm512_maskz_loadu_ps(m2, p.add(32)), $r2),
                            );
                        }
                    }
                }};
            }
            st!(0, c00, c10, c20);
            st!(1, c01, c11, c21);
            st!(2, c02, c12, c22);
            st!(3, c03, c13, c23);
            st!(4, c04, c14, c24);
            st!(5, c05, c15, c25);
            st!(6, c06, c16, c26);
            st!(7, c07, c17, c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn run_rect_macro_tile_f32(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f32,
        pb: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX512_F32;
        let is1 = ic1.div_ceil(MR_AVX512_F32);

        for js in js0..js1 {
            let jg = js * NR_AVX512_F32;
            let nr_eff = (n - jg).min(NR_AVX512_F32);
            let bp = unsafe { pb.add(js * NR_AVX512_F32 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX512_F32;
                let mr_eff = (m - ig).min(MR_AVX512_F32);
                let ap = unsafe { pa.add(is * MR_AVX512_F32 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if mr_eff == MR_AVX512_F32 && nr_eff == NR_AVX512_F32 {
                    let ap_next = if is + 1 < is1 {
                        unsafe { pa.add((is + 1) * MR_AVX512_F32 * kc) }
                    } else {
                        ap
                    };
                    unsafe { uk_48x8_full_f32(kc, ap, bp, ct, ldc, ap_next) };
                } else if mr_eff <= 16 {
                    unsafe { uk_16x8_edge_f32(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                } else if mr_eff <= 32 {
                    unsafe { uk_32x8_edge_f32(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                } else {
                    unsafe { uk_48x8_edge_f32(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                }
            }
        }
    }

    #[inline]
    fn choose_kc_f32<const COMPLEX: bool>(m: usize, n: usize, k: usize) -> usize {
        const KC_MAX: usize = 512;
        const L3_PACK_BUDGET_FLOATS: usize = 16 * 1024 * 1024;
        let mn = m.saturating_add(n).max(1);
        let l3_kc = (L3_PACK_BUDGET_FLOATS / mn).clamp(128, KC_MAX);
        let kc_cap = (l3_kc & !15).max(128);
        if k <= kc_cap {
            k
        } else {
            let chunks = k.div_ceil(kc_cap);
            let step = k.div_ceil(chunks);
            // Each column of a complex operand produces two real columns.
            if COMPLEX {
                step.next_multiple_of(2)
            } else {
                step
            }
        }
    }

    #[inline]
    fn choose_tiles_f32(m: usize, n: usize, kc: usize, nt: usize) -> (usize, usize) {
        if nt <= 1 {
            let mc_l2 = ((147_456 / kc.max(1)) / MR_AVX512_F32).clamp(2, 24) * MR_AVX512_F32;
            let nc_l3 = (512usize / NR_AVX512_F32) * NR_AVX512_F32;
            return (mc_l2, nc_l3);
        }
        let l2_budget = if nt > 8 { 98_304usize } else { 147_456usize };
        let mc_l2 = ((l2_budget / kc.max(1)) / MR_AVX512_F32).clamp(2, 16) * MR_AVX512_F32;
        let dim = m.max(n);
        let (raw_mc, raw_nc) = if dim <= 256 {
            (48usize, 32usize)
        } else if dim <= 512 {
            (96, 48)
        } else if dim <= 1024 {
            (96, 64)
        } else if dim <= 1536 {
            (144, 96)
        } else if dim <= 3072 {
            (mc_l2.min(192), 128)
        } else if kc <= 384 {
            (mc_l2.min(288), 160)
        } else {
            (mc_l2.min(288), 128)
        };
        let mc = (raw_mc / MR_AVX512_F32).max(1) * MR_AVX512_F32;
        let nc = (raw_nc / NR_AVX512_F32).max(1) * NR_AVX512_F32;
        (mc, nc)
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn pack_a_dispatch_f32<const COMPLEX: bool>(
        layout: GemmLayout,
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        a: *const f32,
        lda: usize,
        pa: *mut f32,
    ) {
        if COMPLEX {
            debug_assert!(matches!(layout, GemmLayout::Nn));
            // SAFETY: an induced column pair is never split by a KC boundary.
            return unsafe { super::z1m::pack_a32(m, s0, s1, kc, pc, a, lda, pa) };
        }
        match layout {
            GemmLayout::Nn | GemmLayout::Nt => unsafe {
                pack_a_nn_48_f32(m, s0, s1, kc, a.add(pc * lda), lda, pa);
            },
            GemmLayout::Tn => unsafe {
                pack_a_t_48_f32(m, s0, s1, kc, a.add(pc), lda, pa);
            },
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn pack_b_dispatch_f32(
        layout: GemmLayout,
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        b: *const f32,
        ldb: usize,
        pb: *mut f32,
    ) {
        match layout {
            GemmLayout::Nn | GemmLayout::Tn => unsafe {
                pack_b_nn_8_f32(n, s0, s1, kc, b.add(pc), ldb, pb);
            },
            GemmLayout::Nt => unsafe {
                pack_b_nt_8_f32(n, s0, s1, kc, b.add(pc * ldb), ldb, pb);
            },
        }
    }

    // Two real lanes per complex row. The first tile touching the
    // diagonal also updates a small, unused part above the diagonal.
    #[inline]
    fn first_lower_row(strip: usize) -> usize {
        (2 * strip * NR_AVX512_F32 / MR_AVX512_F32) * MR_AVX512_F32
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_sub_avx512_f32<const COMPLEX: bool>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        lower: bool,
    ) {
        TL_WS_F32.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_f32::<COMPLEX>(m, n, k);
            let (mc, nc_slab) = choose_tiles_f32(m, n, kc_step, 1);
            let n_a = m.div_ceil(MR_AVX512_F32);
            let n_b = n.div_ceil(NR_AVX512_F32);
            let mut slab_strips = (nc_slab / NR_AVX512_F32).max(1);
            if COMPLEX && lower {
                slab_strips = slab_strips.min(6);
            }

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX512_F32, kc));
                let pb = ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX512_F32, kc));
                unsafe {
                    pack_a_dispatch_f32::<COMPLEX>(layout, m, 0, n_a, kc, pc, a, lda, pa);
                    pack_b_dispatch_f32(layout, n, 0, n_b, kc, pc, b, ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = if COMPLEX && lower {
                            first_lower_row(js0)
                        } else {
                            0
                        };
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            run_rect_macro_tile_f32(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_sub_par_avx512_f32<const COMPLEX: bool, P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        lower: bool,
        nt: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        let mut lease = SharedLeaseF32::acquire();
        let ws = lease.get_mut();
        let kc_step = choose_kc_f32::<COMPLEX>(m, n, k);
        let (mc, nc_slab) = choose_tiles_f32(m, n, kc_step, nt);
        let n_a = m.div_ceil(MR_AVX512_F32);
        let n_b = n.div_ceil(NR_AVX512_F32);
        let mut slab_strips = (nc_slab / NR_AVX512_F32).max(1);
        if COMPLEX && lower {
            slab_strips = slab_strips.min(6);
        }
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = if COMPLEX && lower {
                first_lower_row(js0)
            } else {
                0
            };
            while ic < m {
                let ic1 = (ic + mc).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let pa_s = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX512_F32, kc_step)));
        let pb_s = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX512_F32, kc_step)));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);

            par_for(pack_tasks, &|tid| unsafe {
                let (a_s0, a_s1) = crate::parallel::split_range(tid, n_a, pack_tasks);
                if a_s0 < a_s1 {
                    pack_a_dispatch_f32::<COMPLEX>(
                        layout,
                        m,
                        a_s0,
                        a_s1,
                        kc,
                        pc,
                        a_s.ptr(),
                        lda,
                        pa_s.ptr(),
                    );
                }
                let (b_s0, b_s1) = crate::parallel::split_range(tid, n_b, pack_tasks);
                if b_s0 < b_s1 {
                    pack_b_dispatch_f32(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
                }
            });

            par_for(tiles_slice.len(), &|ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_rect_macro_tile_f32(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }
}

// ============================================================================
// AVX2 + FMA FP64 Backend (8x6 YMM Microkernel, 15/16 YMM, 0 Spills)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2_f64 {
    use std::arch::x86_64::*;

    use super::{
        GemmLayout, KC_AVX2_F64, MC_AVX2_F64, MR_AVX2_F64, NC_AVX2_F64, NR_AVX2_F64,
        SharedLeaseF64, SyncConstPtr, SyncMutPtr, TL_WS_F64, TileBuf8x6F64,
    };

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_a_8(
        layout: GemmLayout,
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        a: *const f64,
        lda: usize,
        dst_base: *mut f64,
    ) {
        for st in s0..s1 {
            let ir = st * MR_AVX2_F64;
            let rem = (m - ir).min(MR_AVX2_F64);
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX2_F64) };
            match layout {
                GemmLayout::Nn | GemmLayout::Nt => {
                    let a_p = unsafe { a.add(pc * lda + ir) };
                    if rem == MR_AVX2_F64 {
                        for p in 0..kc {
                            unsafe {
                                let src = a_p.add(p * lda);
                                _mm256_store_pd(dst, _mm256_loadu_pd(src));
                                _mm256_store_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
                                dst = dst.add(MR_AVX2_F64);
                            }
                        }
                    } else {
                        for p in 0..kc {
                            unsafe {
                                let src = a_p.add(p * lda);
                                for r in 0..rem {
                                    *dst.add(r) = *src.add(r);
                                }
                                for r in rem..MR_AVX2_F64 {
                                    *dst.add(r) = 0.0;
                                }
                                dst = dst.add(MR_AVX2_F64);
                            }
                        }
                    }
                }
                GemmLayout::Tn => {
                    for p in 0..kc {
                        unsafe {
                            for r in 0..rem {
                                *dst.add(r) = *a.add((ir + r) * lda + pc + p);
                            }
                            for r in rem..MR_AVX2_F64 {
                                *dst.add(r) = 0.0;
                            }
                            dst = dst.add(MR_AVX2_F64);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_b_6(
        layout: GemmLayout,
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        b: *const f64,
        ldb: usize,
        dst_base: *mut f64,
    ) {
        for st in s0..s1 {
            let jr = st * NR_AVX2_F64;
            let rem = (n - jr).min(NR_AVX2_F64);
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX2_F64) };
            match layout {
                GemmLayout::Nn | GemmLayout::Tn => {
                    for p in 0..kc {
                        unsafe {
                            for jj in 0..rem {
                                *dst.add(jj) = *b.add((jr + jj) * ldb + pc + p);
                            }
                            for jj in rem..NR_AVX2_F64 {
                                *dst.add(jj) = 0.0;
                            }
                            dst = dst.add(NR_AVX2_F64);
                        }
                    }
                }
                GemmLayout::Nt => {
                    let b_p = unsafe { b.add(pc * ldb + jr) };
                    if rem == NR_AVX2_F64 {
                        for p in 0..kc {
                            unsafe {
                                let src = b_p.add(p * ldb);
                                _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
                                _mm_storeu_pd(dst.add(4), _mm_loadu_pd(src.add(4)));
                                dst = dst.add(NR_AVX2_F64);
                            }
                        }
                    } else {
                        for p in 0..kc {
                            unsafe {
                                let src = b_p.add(p * ldb);
                                for jj in 0..rem {
                                    *dst.add(jj) = *src.add(jj);
                                }
                                for jj in rem..NR_AVX2_F64 {
                                    *dst.add(jj) = 0.0;
                                }
                                dst = dst.add(NR_AVX2_F64);
                            }
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn uk_8x6_full(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut c00 = _mm256_loadu_pd(c);
            let mut c10 = _mm256_loadu_pd(c.add(4));
            let mut c01 = _mm256_loadu_pd(c.add(ldc));
            let mut c11 = _mm256_loadu_pd(c.add(ldc + 4));
            let mut c02 = _mm256_loadu_pd(c.add(2 * ldc));
            let mut c12 = _mm256_loadu_pd(c.add(2 * ldc + 4));
            let mut c03 = _mm256_loadu_pd(c.add(3 * ldc));
            let mut c13 = _mm256_loadu_pd(c.add(3 * ldc + 4));
            let mut c04 = _mm256_loadu_pd(c.add(4 * ldc));
            let mut c14 = _mm256_loadu_pd(c.add(4 * ldc + 4));
            let mut c05 = _mm256_loadu_pd(c.add(5 * ldc));
            let mut c15 = _mm256_loadu_pd(c.add(5 * ldc + 4));

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm256_load_pd($ap);
                    let a1 = _mm256_load_pd($ap.add(4));
                    let b = _mm256_broadcast_sd(&*$bp);
                    c00 = _mm256_fnmadd_pd(a0, b, c00);
                    c10 = _mm256_fnmadd_pd(a1, b, c10);
                    let b = _mm256_broadcast_sd(&*$bp.add(1));
                    c01 = _mm256_fnmadd_pd(a0, b, c01);
                    c11 = _mm256_fnmadd_pd(a1, b, c11);
                    let b = _mm256_broadcast_sd(&*$bp.add(2));
                    c02 = _mm256_fnmadd_pd(a0, b, c02);
                    c12 = _mm256_fnmadd_pd(a1, b, c12);
                    let b = _mm256_broadcast_sd(&*$bp.add(3));
                    c03 = _mm256_fnmadd_pd(a0, b, c03);
                    c13 = _mm256_fnmadd_pd(a1, b, c13);
                    let b = _mm256_broadcast_sd(&*$bp.add(4));
                    c04 = _mm256_fnmadd_pd(a0, b, c04);
                    c14 = _mm256_fnmadd_pd(a1, b, c14);
                    let b = _mm256_broadcast_sd(&*$bp.add(5));
                    c05 = _mm256_fnmadd_pd(a0, b, c05);
                    c15 = _mm256_fnmadd_pd(a1, b, c15);
                }};
            }

            let mut rem = kc;
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(8), bp.add(6));
                step!(ap.add(16), bp.add(12));
                step!(ap.add(24), bp.add(18));
                ap = ap.add(32);
                bp = bp.add(24);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(8);
                bp = bp.add(6);
                rem -= 1;
            }

            _mm256_storeu_pd(c, c00);
            _mm256_storeu_pd(c.add(4), c10);
            _mm256_storeu_pd(c.add(ldc), c01);
            _mm256_storeu_pd(c.add(ldc + 4), c11);
            _mm256_storeu_pd(c.add(2 * ldc), c02);
            _mm256_storeu_pd(c.add(2 * ldc + 4), c12);
            _mm256_storeu_pd(c.add(3 * ldc), c03);
            _mm256_storeu_pd(c.add(3 * ldc + 4), c13);
            _mm256_storeu_pd(c.add(4 * ldc), c04);
            _mm256_storeu_pd(c.add(4 * ldc + 4), c14);
            _mm256_storeu_pd(c.add(5 * ldc), c05);
            _mm256_storeu_pd(c.add(5 * ldc + 4), c15);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn uk_8x6_edge(
        kc: usize,
        ap: *const f64,
        bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        // Seed the scratch tile from C. An edge can become a full tile
        // after a parallel split, so it must round the same sequence of FMAs.
        let mut buf = TileBuf8x6F64([0.0; MR_AVX2_F64 * NR_AVX2_F64]);
        let tile = buf.0.as_mut_ptr();
        // SAFETY: only the active mr_eff by nr_eff rectangle exists in C.
        // The local tile is disjoint and has space for all six padded columns.
        // The packers supply the same padded A and B as for a full tile.
        unsafe {
            for j in 0..nr_eff {
                std::ptr::copy_nonoverlapping(c.add(j * ldc), tile.add(j * MR_AVX2_F64), mr_eff);
            }
            uk_8x6_full(kc, ap, bp, tile, MR_AVX2_F64);
            for j in 0..nr_eff {
                std::ptr::copy_nonoverlapping(tile.add(j * MR_AVX2_F64), c.add(j * ldc), mr_eff);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_tile_avx2(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX2_F64;
        let is1 = ic1.div_ceil(MR_AVX2_F64);
        for js in js0..js1 {
            let jg = js * NR_AVX2_F64;
            let nr_eff = (n - jg).min(NR_AVX2_F64);
            let bp = unsafe { pb.add(js * NR_AVX2_F64 * kc) };
            for is in is0..is1 {
                let ig = is * MR_AVX2_F64;
                let mr_eff = (m - ig).min(MR_AVX2_F64);
                let ap = unsafe { pa.add(is * MR_AVX2_F64 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };
                if mr_eff == MR_AVX2_F64 && nr_eff == NR_AVX2_F64 {
                    unsafe { uk_8x6_full(kc, ap, bp, ct, ldc) };
                } else {
                    unsafe { uk_8x6_edge(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_sub_avx2(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        TL_WS_F64.with(|cell| {
            let mut ws = cell.borrow_mut();
            let n_a = m.div_ceil(MR_AVX2_F64);
            let n_b = n.div_ceil(NR_AVX2_F64);
            let slab_strips = (NC_AVX2_F64 / NR_AVX2_F64).max(1);
            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(KC_AVX2_F64);
                let pa = ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX2_F64, kc));
                let pb = ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX2_F64, kc));
                unsafe {
                    pack_a_8(layout, m, 0, n_a, kc, pc, a, lda, pa);
                    pack_b_6(layout, n, 0, n_b, kc, pc, b, ldb, pb);
                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = 0usize;
                        while ic < m {
                            let ic1 = (ic + MC_AVX2_F64).min(m);
                            run_tile_avx2(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_sub_par_avx2<P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        nt: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);
        let mut lease = SharedLeaseF64::acquire();
        let ws = lease.get_mut();
        let n_a = m.div_ceil(MR_AVX2_F64);
        let n_b = n.div_ceil(NR_AVX2_F64);
        let slab_strips = (96usize / NR_AVX2_F64).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = 0usize;
            while ic < m {
                let ic1 = (ic + MC_AVX2_F64).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let kc_step = KC_AVX2_F64.min(k);
        let pa_s = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX2_F64, kc_step)));
        let pb_s = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX2_F64, kc_step)));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);
            par_for(pack_tasks, &|tid| unsafe {
                let (a_s0, a_s1) = crate::parallel::split_range(tid, n_a, pack_tasks);
                if a_s0 < a_s1 {
                    pack_a_8(layout, m, a_s0, a_s1, kc, pc, a_s.ptr(), lda, pa_s.ptr());
                }
                let (b_s0, b_s1) = crate::parallel::split_range(tid, n_b, pack_tasks);
                if b_s0 < b_s1 {
                    pack_b_6(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
                }
            });
            par_for(tiles_slice.len(), &|ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_tile_avx2(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });
            pc += kc;
        }
    }
}

// ============================================================================
// AVX2 + FMA FP32 Backend (16x6 YMM Microkernel)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2_f32 {
    use std::arch::x86_64::*;

    use super::{
        GemmLayout, KC_AVX2_F32, MC_AVX2_F32, MR_AVX2_F32, NC_AVX2_F32, NR_AVX2_F32,
        SharedLeaseF32, SyncConstPtr, SyncMutPtr, TL_WS_F32, TileBuf16x6F32,
    };

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_a_16_f32(
        layout: GemmLayout,
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        a: *const f32,
        lda: usize,
        dst_base: *mut f32,
    ) {
        for st in s0..s1 {
            let ir = st * MR_AVX2_F32;
            let rem = (m - ir).min(MR_AVX2_F32);
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX2_F32) };
            match layout {
                GemmLayout::Nn | GemmLayout::Nt => {
                    let a_p = unsafe { a.add(pc * lda + ir) };
                    if rem == MR_AVX2_F32 {
                        for p in 0..kc {
                            unsafe {
                                let src = a_p.add(p * lda);
                                _mm256_store_ps(dst, _mm256_loadu_ps(src));
                                _mm256_store_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
                                dst = dst.add(MR_AVX2_F32);
                            }
                        }
                    } else {
                        for p in 0..kc {
                            unsafe {
                                let src = a_p.add(p * lda);
                                for r in 0..rem {
                                    *dst.add(r) = *src.add(r);
                                }
                                for r in rem..MR_AVX2_F32 {
                                    *dst.add(r) = 0.0;
                                }
                                dst = dst.add(MR_AVX2_F32);
                            }
                        }
                    }
                }
                GemmLayout::Tn => {
                    for p in 0..kc {
                        unsafe {
                            for r in 0..rem {
                                *dst.add(r) = *a.add((ir + r) * lda + pc + p);
                            }
                            for r in rem..MR_AVX2_F32 {
                                *dst.add(r) = 0.0;
                            }
                            dst = dst.add(MR_AVX2_F32);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_b_6_f32(
        layout: GemmLayout,
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        pc: usize,
        b: *const f32,
        ldb: usize,
        dst_base: *mut f32,
    ) {
        for st in s0..s1 {
            let jr = st * NR_AVX2_F32;
            let rem = (n - jr).min(NR_AVX2_F32);
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX2_F32) };
            match layout {
                GemmLayout::Nn | GemmLayout::Tn => {
                    for p in 0..kc {
                        unsafe {
                            for jj in 0..rem {
                                *dst.add(jj) = *b.add((jr + jj) * ldb + pc + p);
                            }
                            for jj in rem..NR_AVX2_F32 {
                                *dst.add(jj) = 0.0;
                            }
                            dst = dst.add(NR_AVX2_F32);
                        }
                    }
                }
                GemmLayout::Nt => {
                    let b_p = unsafe { b.add(pc * ldb + jr) };
                    for p in 0..kc {
                        unsafe {
                            let src = b_p.add(p * ldb);
                            for jj in 0..rem {
                                *dst.add(jj) = *src.add(jj);
                            }
                            for jj in rem..NR_AVX2_F32 {
                                *dst.add(jj) = 0.0;
                            }
                            dst = dst.add(NR_AVX2_F32);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn uk_16x6_full_f32(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            let mut c00 = _mm256_loadu_ps(c);
            let mut c10 = _mm256_loadu_ps(c.add(8));
            let mut c01 = _mm256_loadu_ps(c.add(ldc));
            let mut c11 = _mm256_loadu_ps(c.add(ldc + 8));
            let mut c02 = _mm256_loadu_ps(c.add(2 * ldc));
            let mut c12 = _mm256_loadu_ps(c.add(2 * ldc + 8));
            let mut c03 = _mm256_loadu_ps(c.add(3 * ldc));
            let mut c13 = _mm256_loadu_ps(c.add(3 * ldc + 8));
            let mut c04 = _mm256_loadu_ps(c.add(4 * ldc));
            let mut c14 = _mm256_loadu_ps(c.add(4 * ldc + 8));
            let mut c05 = _mm256_loadu_ps(c.add(5 * ldc));
            let mut c15 = _mm256_loadu_ps(c.add(5 * ldc + 8));

            for _ in 0..kc {
                let a0 = _mm256_load_ps(ap);
                let a1 = _mm256_load_ps(ap.add(8));
                let b = _mm256_broadcast_ss(&*bp);
                c00 = _mm256_fnmadd_ps(a0, b, c00);
                c10 = _mm256_fnmadd_ps(a1, b, c10);
                let b = _mm256_broadcast_ss(&*bp.add(1));
                c01 = _mm256_fnmadd_ps(a0, b, c01);
                c11 = _mm256_fnmadd_ps(a1, b, c11);
                let b = _mm256_broadcast_ss(&*bp.add(2));
                c02 = _mm256_fnmadd_ps(a0, b, c02);
                c12 = _mm256_fnmadd_ps(a1, b, c12);
                let b = _mm256_broadcast_ss(&*bp.add(3));
                c03 = _mm256_fnmadd_ps(a0, b, c03);
                c13 = _mm256_fnmadd_ps(a1, b, c13);
                let b = _mm256_broadcast_ss(&*bp.add(4));
                c04 = _mm256_fnmadd_ps(a0, b, c04);
                c14 = _mm256_fnmadd_ps(a1, b, c14);
                let b = _mm256_broadcast_ss(&*bp.add(5));
                c05 = _mm256_fnmadd_ps(a0, b, c05);
                c15 = _mm256_fnmadd_ps(a1, b, c15);
                ap = ap.add(16);
                bp = bp.add(6);
            }

            _mm256_storeu_ps(c, c00);
            _mm256_storeu_ps(c.add(8), c10);
            _mm256_storeu_ps(c.add(ldc), c01);
            _mm256_storeu_ps(c.add(ldc + 8), c11);
            _mm256_storeu_ps(c.add(2 * ldc), c02);
            _mm256_storeu_ps(c.add(2 * ldc + 8), c12);
            _mm256_storeu_ps(c.add(3 * ldc), c03);
            _mm256_storeu_ps(c.add(3 * ldc + 8), c13);
            _mm256_storeu_ps(c.add(4 * ldc), c04);
            _mm256_storeu_ps(c.add(4 * ldc + 8), c14);
            _mm256_storeu_ps(c.add(5 * ldc), c05);
            _mm256_storeu_ps(c.add(5 * ldc + 8), c15);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn uk_16x6_edge_f32(
        kc: usize,
        ap: *const f32,
        bp: *const f32,
        c: *mut f32,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        // Seed the scratch tile from C. An edge can become a full tile
        // after a parallel split, so it must round the same sequence of FMAs.
        let mut buf = TileBuf16x6F32([0.0; MR_AVX2_F32 * NR_AVX2_F32]);
        let tile = buf.0.as_mut_ptr();
        // SAFETY: only the active mr_eff by nr_eff rectangle exists in C.
        // The local tile is disjoint and has space for all six padded columns.
        // The packers supply the same padded A and B as for a full tile.
        unsafe {
            for j in 0..nr_eff {
                std::ptr::copy_nonoverlapping(c.add(j * ldc), tile.add(j * MR_AVX2_F32), mr_eff);
            }
            uk_16x6_full_f32(kc, ap, bp, tile, MR_AVX2_F32);
            for j in 0..nr_eff {
                std::ptr::copy_nonoverlapping(tile.add(j * MR_AVX2_F32), c.add(j * ldc), mr_eff);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_tile_avx2_f32(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f32,
        pb: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX2_F32;
        let is1 = ic1.div_ceil(MR_AVX2_F32);
        for js in js0..js1 {
            let jg = js * NR_AVX2_F32;
            let nr_eff = (n - jg).min(NR_AVX2_F32);
            let bp = unsafe { pb.add(js * NR_AVX2_F32 * kc) };
            for is in is0..is1 {
                let ig = is * MR_AVX2_F32;
                let mr_eff = (m - ig).min(MR_AVX2_F32);
                let ap = unsafe { pa.add(is * MR_AVX2_F32 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };
                if mr_eff == MR_AVX2_F32 && nr_eff == NR_AVX2_F32 {
                    unsafe { uk_16x6_full_f32(kc, ap, bp, ct, ldc) };
                } else {
                    unsafe { uk_16x6_edge_f32(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_sub_avx2_f32(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        TL_WS_F32.with(|cell| {
            let mut ws = cell.borrow_mut();
            let n_a = m.div_ceil(MR_AVX2_F32);
            let n_b = n.div_ceil(NR_AVX2_F32);
            let slab_strips = (NC_AVX2_F32 / NR_AVX2_F32).max(1);
            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(KC_AVX2_F32);
                let pa = ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX2_F32, kc));
                let pb = ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX2_F32, kc));
                unsafe {
                    pack_a_16_f32(layout, m, 0, n_a, kc, pc, a, lda, pa);
                    pack_b_6_f32(layout, n, 0, n_b, kc, pc, b, ldb, pb);
                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = 0usize;
                        while ic < m {
                            let ic1 = (ic + MC_AVX2_F32).min(m);
                            run_tile_avx2_f32(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_sub_par_avx2_f32<P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        nt: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);
        let mut lease = SharedLeaseF32::acquire();
        let ws = lease.get_mut();
        let n_a = m.div_ceil(MR_AVX2_F32);
        let n_b = n.div_ceil(NR_AVX2_F32);
        let slab_strips = (96usize / NR_AVX2_F32).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = 0usize;
            while ic < m {
                let ic1 = (ic + MC_AVX2_F32).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let kc_step = KC_AVX2_F32.min(k);
        let pa_s = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(n_a, MR_AVX2_F32, kc_step)));
        let pb_s = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(n_b, NR_AVX2_F32, kc_step)));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);
            par_for(pack_tasks, &|tid| unsafe {
                let (a_s0, a_s1) = crate::parallel::split_range(tid, n_a, pack_tasks);
                if a_s0 < a_s1 {
                    pack_a_16_f32(layout, m, a_s0, a_s1, kc, pc, a_s.ptr(), lda, pa_s.ptr());
                }
                let (b_s0, b_s1) = crate::parallel::split_range(tid, n_b, pack_tasks);
                if b_s0 < b_s1 {
                    pack_b_6_f32(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
                }
            });
            par_for(tiles_slice.len(), &|ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_tile_avx2_f32(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });
            pc += kc;
        }
    }
}

// ============================================================================
// Portable Scalar Backend (4x4 Register-Blocked Cache-Tiled)
// ============================================================================

mod scalar {
    use super::{
        GemmLayout, KC_SCALAR, MC_SCALAR, MR_SCALAR, NC_SCALAR, NR_SCALAR, SyncConstPtr,
        SyncMutPtr,
    };

    #[inline(always)]
    unsafe fn a_elem<T: Copy>(
        layout: GemmLayout,
        a: *const T,
        lda: usize,
        i: usize,
        p: usize,
    ) -> T {
        match layout {
            GemmLayout::Nn | GemmLayout::Nt => unsafe { *a.add(p * lda + i) },
            GemmLayout::Tn => unsafe { *a.add(i * lda + p) },
        }
    }

    #[inline(always)]
    unsafe fn b_elem<T: Copy>(
        layout: GemmLayout,
        b: *const T,
        ldb: usize,
        p: usize,
        j: usize,
    ) -> T {
        match layout {
            GemmLayout::Nn | GemmLayout::Tn => unsafe { *b.add(j * ldb + p) },
            GemmLayout::Nt => unsafe { *b.add(p * ldb + j) },
        }
    }

    pub unsafe fn gemm_sub_f64(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        let mut jc = 0usize;
        while jc < n {
            let nc = (n - jc).min(NC_SCALAR);
            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(KC_SCALAR);
                let mut ic = 0usize;
                while ic < m {
                    let mc = (m - ic).min(MC_SCALAR);
                    let mut jj = 0usize;
                    while jj + NR_SCALAR <= nc {
                        let j = jc + jj;
                        let mut ii = 0usize;
                        while ii + MR_SCALAR <= mc {
                            let i = ic + ii;
                            let mut acc = [[0.0f64; MR_SCALAR]; NR_SCALAR];
                            for p in pc..(pc + kc) {
                                unsafe {
                                    let a0 = a_elem(layout, a, lda, i, p);
                                    let a1 = a_elem(layout, a, lda, i + 1, p);
                                    let a2 = a_elem(layout, a, lda, i + 2, p);
                                    let a3 = a_elem(layout, a, lda, i + 3, p);
                                    for c_idx in 0..NR_SCALAR {
                                        let bv = b_elem(layout, b, ldb, p, j + c_idx);
                                        acc[c_idx][0] = a0.mul_add(bv, acc[c_idx][0]);
                                        acc[c_idx][1] = a1.mul_add(bv, acc[c_idx][1]);
                                        acc[c_idx][2] = a2.mul_add(bv, acc[c_idx][2]);
                                        acc[c_idx][3] = a3.mul_add(bv, acc[c_idx][3]);
                                    }
                                }
                            }
                            for c_idx in 0..NR_SCALAR {
                                for r_idx in 0..MR_SCALAR {
                                    unsafe {
                                        *c.add((j + c_idx) * ldc + i + r_idx) -= acc[c_idx][r_idx];
                                    }
                                }
                            }
                            ii += MR_SCALAR;
                        }
                        for i in (ic + ii)..(ic + mc) {
                            for c_idx in 0..NR_SCALAR {
                                let mut s = 0.0f64;
                                for p in pc..(pc + kc) {
                                    unsafe {
                                        s = a_elem(layout, a, lda, i, p)
                                            .mul_add(b_elem(layout, b, ldb, p, j + c_idx), s);
                                    }
                                }
                                unsafe {
                                    *c.add((j + c_idx) * ldc + i) -= s;
                                }
                            }
                        }
                        jj += NR_SCALAR;
                    }
                    for j in (jc + jj)..(jc + nc) {
                        for i in ic..(ic + mc) {
                            let mut s = 0.0f64;
                            for p in pc..(pc + kc) {
                                unsafe {
                                    s = a_elem(layout, a, lda, i, p)
                                        .mul_add(b_elem(layout, b, ldb, p, j), s);
                                }
                            }
                            unsafe {
                                *c.add(j * ldc + i) -= s;
                            }
                        }
                    }
                    ic += mc;
                }
                pc += kc;
            }
            jc += nc;
        }
    }

    pub unsafe fn gemm_sub_par_f64<P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);
        let chunk = 32usize;
        let n_chunks = n.div_ceil(chunk);
        par_for(n_chunks, &|ci| {
            let j0 = ci * chunk;
            let j1 = (j0 + chunk).min(n);
            let nt = j1 - j0;
            unsafe {
                let b_off = match layout {
                    GemmLayout::Nn | GemmLayout::Tn => b_s.ptr().add(j0 * ldb),
                    GemmLayout::Nt => b_s.ptr().add(j0),
                };
                gemm_sub_f64(
                    layout,
                    m,
                    nt,
                    k,
                    a_s.ptr(),
                    lda,
                    b_off,
                    ldb,
                    c_s.ptr().add(j0 * ldc),
                    ldc,
                );
            }
        });
    }

    pub unsafe fn gemm_sub_f32(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        let mut jc = 0usize;
        while jc < n {
            let nc = (n - jc).min(NC_SCALAR);
            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(KC_SCALAR);
                let mut ic = 0usize;
                while ic < m {
                    let mc = (m - ic).min(MC_SCALAR);
                    for j in jc..(jc + nc) {
                        for i in ic..(ic + mc) {
                            let mut s = 0.0f32;
                            for p in pc..(pc + kc) {
                                unsafe {
                                    s = a_elem(layout, a, lda, i, p)
                                        .mul_add(b_elem(layout, b, ldb, p, j), s);
                                }
                            }
                            unsafe {
                                *c.add(j * ldc + i) -= s;
                            }
                        }
                    }
                    ic += mc;
                }
                pc += kc;
            }
            jc += nc;
        }
    }

    pub unsafe fn gemm_sub_par_f32<P>(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        par_for: &P,
    ) where
        P: Fn(usize, &(dyn Fn(usize) + Sync)),
    {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);
        let chunk = 32usize;
        let n_chunks = n.div_ceil(chunk);
        par_for(n_chunks, &|ci| {
            let j0 = ci * chunk;
            let j1 = (j0 + chunk).min(n);
            let nt = j1 - j0;
            unsafe {
                let b_off = match layout {
                    GemmLayout::Nn | GemmLayout::Tn => b_s.ptr().add(j0 * ldb),
                    GemmLayout::Nt => b_s.ptr().add(j0),
                };
                gemm_sub_f32(
                    layout,
                    m,
                    nt,
                    k,
                    a_s.ptr(),
                    lda,
                    b_off,
                    ldb,
                    c_s.ptr().add(j0 * ldc),
                    ldc,
                );
            }
        });
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_extents_cover_strided_last_rows_and_reject_wraparound() {
        assert_eq!(checked_pack_elems(3, 24, 128), 9216);
        for (strips, block, k) in [(usize::MAX, 2, 1), (3, 2, usize::MAX / 4)] {
            assert!(std::panic::catch_unwind(|| checked_pack_elems(strips, block, k)).is_err());
        }
        assert_eq!(required_col_major_len(0, usize::MAX, usize::MAX), 0);
        assert_eq!(required_col_major_len(8, 0, usize::MAX), 0);
        assert_eq!(required_col_major_len(8, 1, usize::MAX), 8);
        assert_eq!(required_col_major_len(5, 3, 8), 21);
        assert_eq!(required_col_major_len(7, 2, usize::MAX - 7), usize::MAX);
        for (r, c, ld) in [(2, 2, usize::MAX), (1, 3, usize::MAX / 2 + 1)] {
            assert!(std::panic::catch_unwind(|| required_col_major_len(r, c, ld)).is_err());
        }
    }

    fn rand_f64(len: usize, mut seed: u64) -> Vec<f64> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let f = ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            out.push(2.0 * f - 1.0);
        }
        out
    }

    fn naive_gemm_f64(
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        c: &mut [f64],
        ldc: usize,
    ) {
        for j in 0..n {
            for i in 0..m {
                let mut s = 0.0f64;
                for p in 0..k {
                    let av = match layout {
                        GemmLayout::Nn | GemmLayout::Nt => a[p * lda + i],
                        GemmLayout::Tn => a[i * lda + p],
                    };
                    let bv = match layout {
                        GemmLayout::Nn | GemmLayout::Tn => b[j * ldb + p],
                        GemmLayout::Nt => b[p * ldb + j],
                    };
                    s += av * bv;
                }
                c[j * ldc + i] -= s;
            }
        }
    }

    fn available_levels() -> Vec<SimdLevel> {
        let mut lv = vec![SimdLevel::Scalar];
        match active_simd_level() {
            SimdLevel::Avx512 => {
                lv.push(SimdLevel::Avx2);
                lv.push(SimdLevel::Avx512);
            }
            SimdLevel::Avx2 => lv.push(SimdLevel::Avx2),
            SimdLevel::Neon => lv.push(SimdLevel::Neon),
            SimdLevel::Scalar => {}
        }
        lv
    }

    #[test]
    fn test_dgemm_all_layouts_and_edge_dims() {
        let dims = [1, 7, 8, 15, 16, 23, 24, 25, 31, 32, 48, 63, 64, 97, 129];
        let ks = [1, 2, 3, 7, 8, 15, 16, 33, 64, 97, 131];
        let levels = available_levels();

        for &layout in &[GemmLayout::Nn, GemmLayout::Nt, GemmLayout::Tn] {
            for (di, &m) in dims.iter().enumerate() {
                let n = dims[(di * 5 + 2) % dims.len()];
                let k = ks[(di * 3 + 1) % ks.len()];
                let (ar, ac) = match layout {
                    GemmLayout::Nn | GemmLayout::Nt => (m, k),
                    GemmLayout::Tn => (k, m),
                };
                let (br, bc) = match layout {
                    GemmLayout::Nn | GemmLayout::Tn => (k, n),
                    GemmLayout::Nt => (n, k),
                };
                let lda = ar + (di % 3);
                let ldb = br + ((di + 1) % 3);
                let ldc = m + ((di + 2) % 3);

                let a = rand_f64(lda * ac, 0x100 + di as u64);
                let b = rand_f64(ldb * bc, 0x200 + di as u64);
                let c0 = rand_f64(ldc * n, 0x300 + di as u64);
                let mut c_ref = c0.clone();
                naive_gemm_f64(layout, m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);

                for &lv in &levels {
                    let mut c_got = c0.clone();
                    dgemm_sub_layout_with_level(lv, layout, m, n, k, &a, lda, &b, ldb, &mut c_got, ldc);
                    let max_err = c_got
                        .iter()
                        .zip(&c_ref)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err < 1e-12,
                        "dgemm {layout:?} {lv:?} {m}x{n}x{k}: max_err={max_err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_sgemm_all_layouts_and_edge_dims() {
        let dims = [1, 7, 8, 15, 16, 24, 31, 32, 47, 48, 49, 64, 97];
        let ks = [1, 2, 7, 8, 17, 33, 65, 100];
        let levels = available_levels();

        for &layout in &[GemmLayout::Nn, GemmLayout::Nt, GemmLayout::Tn] {
            for (di, &m) in dims.iter().enumerate() {
                let n = dims[(di * 5 + 3) % dims.len()];
                let k = ks[(di * 3 + 1) % ks.len()];
                let (ar, ac) = match layout {
                    GemmLayout::Nn | GemmLayout::Nt => (m, k),
                    GemmLayout::Tn => (k, m),
                };
                let (br, bc) = match layout {
                    GemmLayout::Nn | GemmLayout::Tn => (k, n),
                    GemmLayout::Nt => (n, k),
                };
                let lda = ar + (di % 3);
                let ldb = br + ((di + 1) % 3);
                let ldc = m + ((di + 2) % 3);

                let a64 = rand_f64(lda * ac, 0x400 + di as u64);
                let b64 = rand_f64(ldb * bc, 0x500 + di as u64);
                let c64 = rand_f64(ldc * n, 0x600 + di as u64);
                let a: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
                let b: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
                let c0: Vec<f32> = c64.iter().map(|&v| v as f32).collect();

                let a_r: Vec<f64> = a.iter().map(|&v| v as f64).collect();
                let b_r: Vec<f64> = b.iter().map(|&v| v as f64).collect();
                let mut c_ref: Vec<f64> = c0.iter().map(|&v| v as f64).collect();
                naive_gemm_f64(layout, m, n, k, &a_r, lda, &b_r, ldb, &mut c_ref, ldc);

                for &lv in &levels {
                    let mut c_got = c0.clone();
                    sgemm_sub_layout_with_level(lv, layout, m, n, k, &a, lda, &b, ldb, &mut c_got, ldc);
                    let max_err = c_got
                        .iter()
                        .zip(&c_ref)
                        .map(|(&x, &y)| ((x as f64) - y).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err < 1e-4,
                        "sgemm {layout:?} {lv:?} {m}x{n}x{k}: max_err={max_err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_dgemm_tile_partition() {
        let m = 97usize;
        let n = 83usize;
        let k = 67usize;
        let lda = m + 3;
        let ldb = k + 5;
        let ldc = m + 7;
        let a = rand_f64(lda * k, 0x777);
        let b = rand_f64(ldb * n, 0x888);
        let c0 = rand_f64(ldc * n, 0x999);
        let mut c_ref = c0.clone();
        naive_gemm_f64(GemmLayout::Nn, m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);

        let mut c_tiled = c0.clone();
        for m0 in (0..m).step_by(29) {
            let m1 = (m0 + 29).min(m);
            for n0 in (0..n).step_by(23) {
                let n1 = (n0 + 23).min(n);
                dgemm_sub_tile(m0, m1, n0, n1, k, &a, lda, &b, ldb, &mut c_tiled, ldc);
            }
        }
        let max_err = c_tiled
            .iter()
            .zip(&c_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "tiled dgemm max_err={max_err:.3e}");
    }

    #[test]
    fn avx2_edge_tiles_match_full_tile_fma_order() {
        let level = SimdLevel::Avx2;
        if clamp_simd_level(level) != level {
            return;
        }
        // Exercise all row and column remainders with a padded stride, a
        // nonzero destination and a reduction that crosses both KC limits.
        for m in 1..=17 {
            for n in 6..=11 {
                for k in [3, 16, 257] {
                    let (lda, ldb, ldc) = (m + 3, k + 1, m + 5);
                    let a = rand_f64(lda * k, 0x321);
                    let b = rand_f64(ldb * n, 0x451);
                    let mut c = rand_f64(ldc * n, 0x536);
                    let narrow = |s: &[f64]| s.iter().map(|&v| v as f32).collect::<Vec<_>>();
                    let (a32, b32, mut c32) = (narrow(&a), narrow(&b), narrow(&c));
                    let (mut reference, mut reference32) = (c.clone(), c32.clone());
                    for j in 0..n {
                        for i in 0..m {
                            let idx = j * ldc + i;
                            for p in 0..k {
                                let ai = p * lda + i;
                                let bi = j * ldb + p;
                                reference[idx] = (-a[ai]).mul_add(b[bi], reference[idx]);
                                reference32[idx] = (-a32[ai]).mul_add(b32[bi], reference32[idx]);
                            }
                        }
                    }
                    dgemm_sub_with_level(level, m, n, k, &a, lda, &b, ldb, &mut c, ldc);
                    sgemm_sub_with_level(level, m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc);
                    assert!(
                        c.iter()
                            .zip(&reference)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "FP64 m={m}, n={n}, k={k}"
                    );
                    assert!(
                        c32.iter()
                            .zip(&reference32)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "FP32 m={m}, n={n}, k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn short_k_updates_preserve_bits_when_trsm_splits_columns() {
        if active_simd_level() != SimdLevel::Avx512 {
            return;
        }
        for m in [1, 8, 9, 16, 17, 24, 31, 45, 56, 85, 96] {
            for k in [3, 7, 16, 31, 48] {
                let n = 137;
                let (lda, ldb, ldc) = (m + 1, k + 3, m + 5);
                let a = rand_f64(lda * k, 0x417);
                let b = rand_f64(ldb * n, 0x28b);
                let initial = rand_f64(ldc * n, 0x562);
                let mut whole = initial.clone();
                dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut whole, ldc);
                for width in [23, 25, 32, 63] {
                    let mut chunks = initial.clone();
                    for j in (0..n).step_by(width) {
                        dgemm_sub(
                            m,
                            (n - j).min(width),
                            k,
                            &a,
                            lda,
                            &b[j * ldb..],
                            ldb,
                            &mut chunks[j * ldc..],
                            ldc,
                        );
                    }
                    assert!(
                        whole
                            .iter()
                            .zip(&chunks)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "m={m}, k={k}, width={width}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_dgemm_and_sgemm_par_dag_pool() {
        let pool = DagPool::new(8);
        let (m, n, k) = (257, 233, 197);
        let lda = m + 3;
        let ldb = k + 5;
        let ldc = m + 7;
        let a = rand_f64(lda * k, 0xA11);
        let b = rand_f64(ldb * n, 0xB22);
        let c0 = rand_f64(ldc * n, 0xC33);

        let mut c_ref = c0.clone();
        dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);
        let mut c_par = c0.clone();
        dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c_par, ldc, &pool);
        let max_err = c_par
            .iter()
            .zip(&c_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "dgemm_sub_par max_err={max_err:.3e}");

        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let c32_0: Vec<f32> = c0.iter().map(|&v| v as f32).collect();
        let mut c32_ref = c32_0.clone();
        sgemm_sub(m, n, k, &a32, lda, &b32, ldb, &mut c32_ref, ldc);
        let mut c32_par = c32_0.clone();
        sgemm_sub_par(m, n, k, &a32, lda, &b32, ldb, &mut c32_par, ldc, &pool);
        let max_err32 = c32_par
            .iter()
            .zip(&c32_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err32 < 1e-4, "sgemm_sub_par max_err={max_err32:.3e}");
    }

    #[test]
    fn test_clamp_simd_level_cross_isa_safety() {
        assert_eq!(clamp_simd_level(SimdLevel::Scalar), SimdLevel::Scalar);
        let active = active_simd_level();
        assert_eq!(clamp_simd_level(active), active);
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(clamp_simd_level(SimdLevel::Neon), SimdLevel::Scalar);
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(clamp_simd_level(SimdLevel::Avx2), SimdLevel::Scalar);
            assert_eq!(clamp_simd_level(SimdLevel::Avx512), SimdLevel::Scalar);
        }
    }

    #[test]
    fn test_gemm_sweep_1_to_128_and_blocking_edges_and_canaries() {
        let levels = available_levels();
        let sentinel_f64 = f64::from_bits(0x7FF0_0000_0000_0000_u64 ^ 0x1234_5678_9ABC_DEF0_u64);
        let sentinel_f32 = f32::from_bits(0x3F81_2345);

        // 1. Sweep every dimension 1..=128 independently (m, n, k) with deterministic companions.
        for dim in 1..=128usize {
            let m = dim;
            let n = ((dim * 17 + 5) % 37) + 1;
            let k = ((dim * 13 + 3) % 29) + 1;
            let lda = m + (dim % 3);
            let ldb = k + ((dim + 1) % 3);
            let ldc = m + 4; // extra padding rows to verify canaries

            let a = rand_f64(lda * k, 0x1000 + dim as u64);
            let b = rand_f64(ldb * n, 0x2000 + dim as u64);
            let mut c0 = vec![sentinel_f64; ldc * n + 8];
            let vals = rand_f64(ldc * n, 0x3000 + dim as u64);
            for j in 0..n {
                for i in 0..m {
                    c0[j * ldc + i] = vals[j * ldc + i];
                }
            }
            let mut c_ref = c0.clone();
            dgemm_sub_layout_with_level(
                SimdLevel::Scalar,
                GemmLayout::Nn,
                m,
                n,
                k,
                &a,
                lda,
                &b,
                ldb,
                &mut c_ref,
                ldc,
            );

            for &lv in &levels {
                if lv == SimdLevel::Scalar {
                    continue;
                }
                let mut c_got = c0.clone();
                dgemm_sub_layout_with_level(
                    lv,
                    GemmLayout::Nn,
                    m,
                    n,
                    k,
                    &a,
                    lda,
                    &b,
                    ldb,
                    &mut c_got,
                    ldc,
                );
                // Verify untouched padding & tail canaries bitwise
                for j in 0..n {
                    for i in m..ldc {
                        assert_eq!(
                            c_got[j * ldc + i].to_bits(),
                            sentinel_f64.to_bits(),
                            "dgemm canary clobbered at ({i},{j}) for {m}x{n}x{k}"
                        );
                    }
                }
                for idx in (ldc * n)..c_got.len() {
                    assert_eq!(
                        c_got[idx].to_bits(),
                        sentinel_f64.to_bits(),
                        "dgemm tail canary clobbered at {idx} for {m}x{n}x{k}"
                    );
                }
                let mut max_err = 0.0f64;
                for j in 0..n {
                    for i in 0..m {
                        max_err = max_err.max((c_got[j * ldc + i] - c_ref[j * ldc + i]).abs());
                    }
                }
                assert!(
                    max_err < 1e-11,
                    "dgemm sweep {lv:?} {m}x{n}x{k}: max_err={max_err:.3e}"
                );
            }

            // FP32 sweep on same dimensions
            let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            let mut c32_0 = vec![sentinel_f32; ldc * n + 8];
            for j in 0..n {
                for i in 0..m {
                    c32_0[j * ldc + i] = vals[j * ldc + i] as f32;
                }
            }
            let mut c32_ref = c32_0.clone();
            sgemm_sub_layout_with_level(
                SimdLevel::Scalar,
                GemmLayout::Nn,
                m,
                n,
                k,
                &a32,
                lda,
                &b32,
                ldb,
                &mut c32_ref,
                ldc,
            );
            for &lv in &levels {
                if lv == SimdLevel::Scalar {
                    continue;
                }
                let mut c32_got = c32_0.clone();
                sgemm_sub_layout_with_level(
                    lv,
                    GemmLayout::Nn,
                    m,
                    n,
                    k,
                    &a32,
                    lda,
                    &b32,
                    ldb,
                    &mut c32_got,
                    ldc,
                );
                for j in 0..n {
                    for i in m..ldc {
                        assert_eq!(c32_got[j * ldc + i].to_bits(), sentinel_f32.to_bits());
                    }
                }
                for idx in (ldc * n)..c32_got.len() {
                    assert_eq!(c32_got[idx].to_bits(), sentinel_f32.to_bits());
                }
                let mut max_err = 0.0f32;
                for j in 0..n {
                    for i in 0..m {
                        max_err =
                            max_err.max((c32_got[j * ldc + i] - c32_ref[j * ldc + i]).abs());
                    }
                }
                assert!(
                    max_err < 1e-4,
                    "sgemm sweep {lv:?} {m}x{n}x{k}: max_err={max_err:.3e}"
                );
            }
        }

        // 2. Blocking boundaries: MC/NC/KC - 1, exact, + 1 across NN/NT/TN.
        for &(m, n, k) in &[
            (127usize, 239, 127),
            (128, 240, 128),
            (129, 241, 129),
            (191, 255, 257),
        ] {
            for &layout in &[GemmLayout::Nn, GemmLayout::Nt, GemmLayout::Tn] {
                let (ar, ac) = match layout {
                    GemmLayout::Nn | GemmLayout::Nt => (m, k),
                    GemmLayout::Tn => (k, m),
                };
                let (br, bc) = match layout {
                    GemmLayout::Nn | GemmLayout::Tn => (k, n),
                    GemmLayout::Nt => (n, k),
                };
                let a = rand_f64(ar * ac, 0x5100 + m as u64);
                let b = rand_f64(br * bc, 0x5200 + n as u64);
                let c0 = rand_f64(m * n, 0x5300 + k as u64);
                let mut c_ref = c0.clone();
                dgemm_sub_layout_with_level(
                    SimdLevel::Scalar,
                    layout,
                    m,
                    n,
                    k,
                    &a,
                    ar,
                    &b,
                    br,
                    &mut c_ref,
                    m,
                );
                for &lv in &levels {
                    if lv == SimdLevel::Scalar {
                        continue;
                    }
                    let mut c_got = c0.clone();
                    dgemm_sub_layout_with_level(lv, layout, m, n, k, &a, ar, &b, br, &mut c_got, m);
                    let max_err = c_got
                        .iter()
                        .zip(&c_ref)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err < 1e-10,
                        "dgemm block edge {layout:?} {lv:?} {m}x{n}x{k}: max_err={max_err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_gemm_9800x3d() {
        use std::time::Instant;
        let pool = DagPool::new(8);
        eprintln!("Active SIMD level: {}", active_simd_level().as_str());
        for &(m, n, k, pad) in &[
            (1024usize, 1024, 256, 8),
            (2048, 2048, 512, 0),
            (2048, 2048, 512, 8),
            (2048, 2048, 2048, 8),
        ] {
            let lda = m + pad;
            let ldb = k + pad;
            let ldc = m + pad;
            let a = rand_f64(lda * k, 0x1010);
            let b = rand_f64(ldb * n, 0x2020);
            let mut c = vec![0.0f64; ldc * n];
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

            // Warmup + 1T
            dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c, ldc);
            let iters_1t = if m >= 2048 && k >= 2048 { 3 } else { 5 };
            let mut best_1t = f64::INFINITY;
            for _ in 0..iters_1t {
                let t0 = Instant::now();
                dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c, ldc);
                best_1t = best_1t.min(t0.elapsed().as_secs_f64());
            }

            // Warmup + 8T
            dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c, ldc, &pool);
            let iters_8t = 10;
            let mut best_8t = f64::INFINITY;
            for _ in 0..iters_8t {
                let t0 = Instant::now();
                dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c, ldc, &pool);
                best_8t = best_8t.min(t0.elapsed().as_secs_f64());
            }
            eprintln!(
                "dgemm_sub {m}x{n}x{k} (pad={pad}): 1T = {:.1} GFLOP/s ({:.2}ms), 8T = {:.1} GFLOP/s ({:.2}ms)",
                flops / best_1t / 1e9,
                best_1t * 1e3,
                flops / best_8t / 1e9,
                best_8t * 1e3
            );

            if pad == 8 {
                let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
                let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
                let mut c32 = vec![0.0f32; ldc * n];
                sgemm_sub(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc);
                let mut best_s1 = f64::INFINITY;
                for _ in 0..iters_1t {
                    let t0 = Instant::now();
                    sgemm_sub(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc);
                    best_s1 = best_s1.min(t0.elapsed().as_secs_f64());
                }
                sgemm_sub_par(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc, &pool);
                let mut best_s8 = f64::INFINITY;
                for _ in 0..iters_8t {
                    let t0 = Instant::now();
                    sgemm_sub_par(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc, &pool);
                    best_s8 = best_s8.min(t0.elapsed().as_secs_f64());
                }
                eprintln!(
                    "sgemm_sub {m}x{n}x{k} (pad={pad}): 1T = {:.1} GFLOP/s ({:.2}ms), 8T = {:.1} GFLOP/s ({:.2}ms)",
                    flops / best_s1 / 1e9,
                    best_s1 * 1e3,
                    flops / best_s8 / 1e9,
                    best_s8 * 1e3
                );
            }
        }
    }
}
