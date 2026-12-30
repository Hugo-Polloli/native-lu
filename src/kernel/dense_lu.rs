//! High-performance blocked rectangular panel LU with threshold partial pivoting,
//! blocked AVX-512/AVX2 TRSM, and vectorized GEMV/TRSV helpers for `native-lu`.
//!
//! All matrices use **column-major** BLAS/LAPACK layout (`A[i, j] = a[j * ld + i]`).
//!
//! Exports both `f64` and `f32` variants:
//! - Panel LU:
//!   - [`factor_panel_stop_on_delay`] / [`factor_panel_stop_on_delay_f32`]
//!   - [`factor_front_panel_threshold`] / [`factor_front_panel_threshold_f32`]
//! - Blocked TRSM:
//!   - [`dtrsm_left_lower_unit`], [`dtrsm_right_upper`], [`dtrsm_left_upper`],
//!     [`dtrsm_left_lower_unit_t`], [`dtrsm_left_upper_t`]
//!   - [`strsm_left_lower_unit`], [`strsm_right_upper`], [`strsm_left_upper`],
//!     [`strsm_left_lower_unit_t`], [`strsm_left_upper_t`]
//! - Vectorized GEMV & TRSV:
//!   - [`dgemv_n_sub`], [`dgemv_t_sub`], [`dtrsv_lower_unit`], [`dtrsv_upper`],
//!     [`dtrsv_lower_unit_t`], [`dtrsv_upper_t`]
//!   - [`sgemv_n_sub`], [`sgemv_t_sub`], [`strsv_lower_unit`], [`strsv_upper`],
//!     [`strsv_lower_unit_t`], [`strsv_upper_t`]

#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;

use super::gemm_avx512::{
    GemmLayout, dgemm_sub_par_with_raw, dgemm_sub_raw, required_col_major_len,
    sgemm_sub_par_with_raw, sgemm_sub_raw,
};
use super::{SimdLevel, active_simd_level};
use crate::parallel::DagPool;

// A representable quotient may have an overflowing or subnormal
// reciprocal. Keep the vectorized multiply on ordinary columns.
#[inline]
fn divide_f32(level: SimdLevel, x: &mut [f32], d: f32) {
    if d.is_normal() && d.abs() <= 1. / f32::MIN_POSITIVE {
        scale_slice_f32(level, x, 1. / d);
    } else {
        for v in x {
            *v /= d;
        }
    }
}

#[inline]
fn divide_f64(level: SimdLevel, x: &mut [f64], d: f64) {
    if d.is_normal() && d.abs() <= 1. / f64::MIN_POSITIVE {
        scale_slice_f64(level, x, 1. / d);
    } else {
        for v in x {
            *v /= d;
        }
    }
}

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

const TRSM_NB: usize = 16;
const TRSM_RIGHT_NB: usize = 32;
const TRSV_NB: usize = 64;
const PANEL_NB: usize = 48;
const MACRO_NB_F64: usize = 192;
const MACRO_NB_F32: usize = 240;

thread_local! {
    static TL_COL_F64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static TL_COL_F32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TL_PIV: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static TL_MACRO_PIV: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

// ============================================================================
// SIMD Vector Micro-Ops (argmax_abs, max_abs, scale, axpy_sub, dot)
// ============================================================================

#[inline]
fn argmax_abs_f64(level: SimdLevel, s: &[f64]) -> (usize, f64) {
    if s.is_empty() {
        return (0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 16 {
        return unsafe { simd_f64::argmax_abs_avx512(s) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 8 {
        return unsafe { neon_f64::argmax_abs_neon(s) };
    }
    let _ = level;
    let mut best_i = 0usize;
    let mut best_v = -1.0f64;
    for (i, &x) in s.iter().enumerate() {
        let v = x.abs();
        if !v.is_finite() {
            return (i, f64::NAN);
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v.max(0.0))
}

#[inline]
fn max_abs_f64(level: SimdLevel, s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 8 {
        return unsafe { simd_f64::max_abs_avx512(s) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 8 {
        return unsafe { neon_f64::max_abs_neon(s) };
    }
    let _ = level;
    let mut m = 0.0f64;
    for &x in s {
        let v = x.abs();
        if !v.is_finite() {
            return f64::NAN;
        }
        if v > m {
            m = v;
        }
    }
    m
}

/// Apply the same runtime-selected column operations to an exactly real
/// panel in a complex solve as to a native real panel.
#[inline]
pub(super) fn scale_real_column(x: &mut [f64], alpha: f64) {
    scale_slice_f64(active_simd_level(), x, alpha);
}

#[inline]
pub(super) fn subtract_real_column(x: &[f64], y: &mut [f64], alpha: f64) {
    assert_eq!(x.len(), y.len());
    // SAFETY: disjoint slices span the same number of readable and
    // writable elements. The dispatcher checks the current CPU.
    unsafe {
        axpy_sub_f64(
            active_simd_level(),
            x.len(),
            alpha,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

#[inline]
pub(super) fn scale_real_column_f32(x: &mut [f32], alpha: f32) {
    scale_slice_f32(active_simd_level(), x, alpha);
}

#[inline]
pub(super) fn subtract_real_column_f32(x: &[f32], y: &mut [f32], alpha: f32) {
    assert_eq!(x.len(), y.len());
    // SAFETY: disjoint slices span the same number of readable and
    // writable elements. The dispatcher checks the current CPU.
    unsafe {
        axpy_sub_f32(
            active_simd_level(),
            x.len(),
            alpha,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

#[inline]
fn scale_slice_f64(level: SimdLevel, s: &mut [f64], alpha: f64) {
    if s.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if s.len() >= 8 => {
            unsafe { simd_f64::scale_avx512(s, alpha) };
            return;
        }
        SimdLevel::Avx2 if s.len() >= 4 => {
            unsafe { simd_f64::scale_avx2(s, alpha) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 4 {
        unsafe { neon_f64::scale_neon(s, alpha) };
        return;
    }
    let _ = level;
    for x in s.iter_mut() {
        *x *= alpha;
    }
}

#[inline]
unsafe fn axpy_sub_f64(level: SimdLevel, len: usize, alpha: f64, x: *const f64, y: *mut f64) {
    if len == 0 || alpha == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if len >= 8 => {
            unsafe { simd_f64::axpy_sub_avx512(len, alpha, x, y) };
            return;
        }
        SimdLevel::Avx2 if len >= 4 => {
            unsafe { simd_f64::axpy_sub_avx2(len, alpha, x, y) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && len >= 4 {
        unsafe { neon_f64::axpy_sub_neon(len, alpha, x, y) };
        return;
    }
    let _ = level;
    for i in 0..len {
        unsafe {
            *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
        }
    }
}

#[inline]
unsafe fn dot_f64(level: SimdLevel, len: usize, a: *const f64, b: *const f64) -> f64 {
    if len == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if len >= 8 => {
            return unsafe { simd_f64::dot_avx512(len, a, b) };
        }
        SimdLevel::Avx2 if len >= 4 => {
            return unsafe { simd_f64::dot_avx2(len, a, b) };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && len >= 4 {
        return unsafe { neon_f64::dot_neon(len, a, b) };
    }
    let _ = level;
    let mut s = 0.0f64;
    for i in 0..len {
        unsafe {
            s = (*a.add(i)).mul_add(*b.add(i), s);
        }
    }
    s
}

#[inline]
fn argmax_abs_f32(level: SimdLevel, s: &[f32]) -> (usize, f32) {
    if s.is_empty() {
        return (0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 32 {
        return unsafe { simd_f32::argmax_abs_avx512(s) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 16 {
        return unsafe { neon_f32::argmax_abs_neon(s) };
    }
    let _ = level;
    let mut best_i = 0usize;
    let mut best_v = -1.0f32;
    for (i, &x) in s.iter().enumerate() {
        let v = x.abs();
        if !v.is_finite() {
            return (i, f32::NAN);
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v.max(0.0))
}

#[inline]
fn max_abs_f32(level: SimdLevel, s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 16 {
        return unsafe { simd_f32::max_abs_avx512(s) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 16 {
        return unsafe { neon_f32::max_abs_neon(s) };
    }
    let _ = level;
    let mut m = 0.0f32;
    for &x in s {
        let v = x.abs();
        if !v.is_finite() {
            return f32::NAN;
        }
        if v > m {
            m = v;
        }
    }
    m
}

#[inline]
fn scale_slice_f32(level: SimdLevel, s: &mut [f32], alpha: f32) {
    if s.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if s.len() >= 16 => {
            unsafe { simd_f32::scale_avx512(s, alpha) };
            return;
        }
        SimdLevel::Avx2 if s.len() >= 8 => {
            unsafe { simd_f32::scale_avx2(s, alpha) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && s.len() >= 8 {
        unsafe { neon_f32::scale_neon(s, alpha) };
        return;
    }
    let _ = level;
    for x in s.iter_mut() {
        *x *= alpha;
    }
}

#[inline]
unsafe fn axpy_sub_f32(level: SimdLevel, len: usize, alpha: f32, x: *const f32, y: *mut f32) {
    if len == 0 || alpha == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if len >= 16 => {
            unsafe { simd_f32::axpy_sub_avx512(len, alpha, x, y) };
            return;
        }
        SimdLevel::Avx2 if len >= 8 => {
            unsafe { simd_f32::axpy_sub_avx2(len, alpha, x, y) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && len >= 8 {
        unsafe { neon_f32::axpy_sub_neon(len, alpha, x, y) };
        return;
    }
    let _ = level;
    for i in 0..len {
        unsafe {
            *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
        }
    }
}

#[inline]
unsafe fn dot_f32(level: SimdLevel, len: usize, a: *const f32, b: *const f32) -> f32 {
    if len == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if len >= 16 => {
            return unsafe { simd_f32::dot_avx512(len, a, b) };
        }
        SimdLevel::Avx2 if len >= 8 => {
            return unsafe { simd_f32::dot_avx2(len, a, b) };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && len >= 8 {
        return unsafe { neon_f32::dot_neon(len, a, b) };
    }
    let _ = level;
    let mut s = 0.0f32;
    for i in 0..len {
        unsafe {
            s = (*a.add(i)).mul_add(*b.add(i), s);
        }
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod neon_f64 {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn max_abs_neon(s: &[f64]) -> f64 {
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let v_inf = vdupq_n_f64(f64::INFINITY);
            let mut vmax0 = vdupq_n_f64(0.0);
            let mut vmax1 = vdupq_n_f64(0.0);
            let mut all_finite: u64 = u64::MAX;

            let mut i = 0usize;
            while i + 4 <= len {
                let a0 = vabsq_f64(vld1q_f64(ptr.add(i)));
                let a1 = vabsq_f64(vld1q_f64(ptr.add(i + 2)));
                let f0 = vcltq_f64(a0, v_inf);
                let f1 = vcltq_f64(a1, v_inf);
                let f = vandq_u64(f0, f1);
                all_finite &= vgetq_lane_u64::<0>(f) & vgetq_lane_u64::<1>(f);
                vmax0 = vmaxq_f64(vmax0, a0);
                vmax1 = vmaxq_f64(vmax1, a1);
                i += 4;
            }
            while i + 2 <= len {
                let a0 = vabsq_f64(vld1q_f64(ptr.add(i)));
                let f0 = vcltq_f64(a0, v_inf);
                all_finite &= vgetq_lane_u64::<0>(f0) & vgetq_lane_u64::<1>(f0);
                vmax0 = vmaxq_f64(vmax0, a0);
                i += 2;
            }
            if all_finite != u64::MAX {
                return f64::NAN;
            }
            let vm = vmaxq_f64(vmax0, vmax1);
            let mut m = vgetq_lane_f64::<0>(vm).max(vgetq_lane_f64::<1>(vm));
            while i < len {
                let v = (*ptr.add(i)).abs();
                if !v.is_finite() {
                    return f64::NAN;
                }
                if v > m {
                    m = v;
                }
                i += 1;
            }
            m
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn argmax_abs_neon(s: &[f64]) -> (usize, f64) {
        let m = unsafe { max_abs_neon(s) };
        if !m.is_finite() {
            let mut best_i = 0usize;
            let mut best_v = -1.0f64;
            for (i, &x) in s.iter().enumerate() {
                let v = x.abs();
                if !v.is_finite() {
                    return (i, f64::NAN);
                }
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return (best_i, best_v.max(0.0));
        }
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let vm = vdupq_n_f64(m);
            let mut i = 0usize;
            while i + 2 <= len {
                let a = vabsq_f64(vld1q_f64(ptr.add(i)));
                let eq = vceqq_f64(a, vm);
                if (vgetq_lane_u64::<0>(eq) | vgetq_lane_u64::<1>(eq)) != 0 {
                    if vgetq_lane_u64::<0>(eq) != 0 {
                        return (i, m);
                    }
                    return (i + 1, m);
                }
                i += 2;
            }
            while i < len {
                if (*ptr.add(i)).abs() == m {
                    return (i, m);
                }
                i += 1;
            }
        }
        (0, m)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scale_neon(s: &mut [f64], alpha: f64) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = vdupq_n_f64(alpha);
            let mut i = 0usize;
            while i + 8 <= len {
                vst1q_f64(ptr.add(i), vmulq_f64(vld1q_f64(ptr.add(i)), va));
                vst1q_f64(ptr.add(i + 2), vmulq_f64(vld1q_f64(ptr.add(i + 2)), va));
                vst1q_f64(ptr.add(i + 4), vmulq_f64(vld1q_f64(ptr.add(i + 4)), va));
                vst1q_f64(ptr.add(i + 6), vmulq_f64(vld1q_f64(ptr.add(i + 6)), va));
                i += 8;
            }
            while i + 2 <= len {
                vst1q_f64(ptr.add(i), vmulq_f64(vld1q_f64(ptr.add(i)), va));
                i += 2;
            }
            if i < len {
                *ptr.add(i) *= alpha;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_sub_neon(len: usize, alpha: f64, x: *const f64, y: *mut f64) {
        unsafe {
            let mut i = 0usize;
            while i + 8 <= len {
                let y0 = vfmsq_n_f64(vld1q_f64(y.add(i)), vld1q_f64(x.add(i)), alpha);
                let y1 = vfmsq_n_f64(vld1q_f64(y.add(i + 2)), vld1q_f64(x.add(i + 2)), alpha);
                let y2 = vfmsq_n_f64(vld1q_f64(y.add(i + 4)), vld1q_f64(x.add(i + 4)), alpha);
                let y3 = vfmsq_n_f64(vld1q_f64(y.add(i + 6)), vld1q_f64(x.add(i + 6)), alpha);
                vst1q_f64(y.add(i), y0);
                vst1q_f64(y.add(i + 2), y1);
                vst1q_f64(y.add(i + 4), y2);
                vst1q_f64(y.add(i + 6), y3);
                i += 8;
            }
            while i + 2 <= len {
                let y0 = vfmsq_n_f64(vld1q_f64(y.add(i)), vld1q_f64(x.add(i)), alpha);
                vst1q_f64(y.add(i), y0);
                i += 2;
            }
            if i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_neon(len: usize, a: *const f64, b: *const f64) -> f64 {
        unsafe {
            let mut acc0 = vdupq_n_f64(0.0);
            let mut acc1 = vdupq_n_f64(0.0);
            let mut acc2 = vdupq_n_f64(0.0);
            let mut acc3 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 8 <= len {
                acc0 = vfmaq_f64(acc0, vld1q_f64(a.add(i)), vld1q_f64(b.add(i)));
                acc1 = vfmaq_f64(acc1, vld1q_f64(a.add(i + 2)), vld1q_f64(b.add(i + 2)));
                acc2 = vfmaq_f64(acc2, vld1q_f64(a.add(i + 4)), vld1q_f64(b.add(i + 4)));
                acc3 = vfmaq_f64(acc3, vld1q_f64(a.add(i + 6)), vld1q_f64(b.add(i + 6)));
                i += 8;
            }
            while i + 2 <= len {
                acc0 = vfmaq_f64(acc0, vld1q_f64(a.add(i)), vld1q_f64(b.add(i)));
                i += 2;
            }
            let sum_v = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
            let mut s = vgetq_lane_f64::<0>(sum_v) + vgetq_lane_f64::<1>(sum_v);
            if i < len {
                s = (*a.add(i)).mul_add(*b.add(i), s);
            }
            s
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dgemv_n_sub_neon(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        unsafe {
            let mut cols: [*const f64; 4] = [std::ptr::null(); 4];
            let mut xs: [f64; 4] = [0.0; 4];
            let mut count = 0usize;

            for j in 0..n {
                let xj = *x.add(j);
                if xj == 0.0 {
                    continue;
                }
                cols[count] = a.add(j * lda);
                xs[count] = xj;
                count += 1;
                if count == 4 {
                    let (a0, a1, a2, a3) = (cols[0], cols[1], cols[2], cols[3]);
                    let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
                    let mut i = 0usize;
                    while i + 4 <= m {
                        let mut y0 = vld1q_f64(y.add(i));
                        let mut y1 = vld1q_f64(y.add(i + 2));
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a0.add(i)), x0);
                        y1 = vfmsq_n_f64(y1, vld1q_f64(a0.add(i + 2)), x0);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a1.add(i)), x1);
                        y1 = vfmsq_n_f64(y1, vld1q_f64(a1.add(i + 2)), x1);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a2.add(i)), x2);
                        y1 = vfmsq_n_f64(y1, vld1q_f64(a2.add(i + 2)), x2);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a3.add(i)), x3);
                        y1 = vfmsq_n_f64(y1, vld1q_f64(a3.add(i + 2)), x3);
                        vst1q_f64(y.add(i), y0);
                        vst1q_f64(y.add(i + 2), y1);
                        i += 4;
                    }
                    while i + 2 <= m {
                        let mut y0 = vld1q_f64(y.add(i));
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a0.add(i)), x0);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a1.add(i)), x1);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a2.add(i)), x2);
                        y0 = vfmsq_n_f64(y0, vld1q_f64(a3.add(i)), x3);
                        vst1q_f64(y.add(i), y0);
                        i += 2;
                    }
                    if i < m {
                        let mut yi = *y.add(i);
                        yi = (-x0).mul_add(*a0.add(i), yi);
                        yi = (-x1).mul_add(*a1.add(i), yi);
                        yi = (-x2).mul_add(*a2.add(i), yi);
                        yi = (-x3).mul_add(*a3.add(i), yi);
                        *y.add(i) = yi;
                    }
                    count = 0;
                }
            }
            for c in 0..count {
                axpy_sub_neon(m, xs[c], cols[c], y);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dgemv_t_sub_neon(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let a0 = a.add(j * lda);
                let a1 = a.add((j + 1) * lda);
                let a2 = a.add((j + 2) * lda);
                let a3 = a.add((j + 3) * lda);
                let mut acc0 = vdupq_n_f64(0.0);
                let mut acc1 = vdupq_n_f64(0.0);
                let mut acc2 = vdupq_n_f64(0.0);
                let mut acc3 = vdupq_n_f64(0.0);
                let mut i = 0usize;
                while i + 2 <= m {
                    let xv = vld1q_f64(x.add(i));
                    acc0 = vfmaq_f64(acc0, vld1q_f64(a0.add(i)), xv);
                    acc1 = vfmaq_f64(acc1, vld1q_f64(a1.add(i)), xv);
                    acc2 = vfmaq_f64(acc2, vld1q_f64(a2.add(i)), xv);
                    acc3 = vfmaq_f64(acc3, vld1q_f64(a3.add(i)), xv);
                    i += 2;
                }
                let mut s0 = vgetq_lane_f64::<0>(acc0) + vgetq_lane_f64::<1>(acc0);
                let mut s1 = vgetq_lane_f64::<0>(acc1) + vgetq_lane_f64::<1>(acc1);
                let mut s2 = vgetq_lane_f64::<0>(acc2) + vgetq_lane_f64::<1>(acc2);
                let mut s3 = vgetq_lane_f64::<0>(acc3) + vgetq_lane_f64::<1>(acc3);
                if i < m {
                    let xi = *x.add(i);
                    s0 = (*a0.add(i)).mul_add(xi, s0);
                    s1 = (*a1.add(i)).mul_add(xi, s1);
                    s2 = (*a2.add(i)).mul_add(xi, s2);
                    s3 = (*a3.add(i)).mul_add(xi, s3);
                }
                *y.add(j) -= s0;
                *y.add(j + 1) -= s1;
                *y.add(j + 2) -= s2;
                *y.add(j + 3) -= s3;
                j += 4;
            }
            while j < n {
                *y.add(j) -= dot_neon(m, a.add(j * lda), x);
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_f32 {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn max_abs_neon(s: &[f32]) -> f32 {
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let v_inf = vdupq_n_f32(f32::INFINITY);
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            let mut all_finite: u32 = u32::MAX;

            let mut i = 0usize;
            while i + 8 <= len {
                let a0 = vabsq_f32(vld1q_f32(ptr.add(i)));
                let a1 = vabsq_f32(vld1q_f32(ptr.add(i + 4)));
                let f = vandq_u32(vcltq_f32(a0, v_inf), vcltq_f32(a1, v_inf));
                all_finite &= vminvq_u32(f);
                vmax0 = vmaxq_f32(vmax0, a0);
                vmax1 = vmaxq_f32(vmax1, a1);
                i += 8;
            }
            while i + 4 <= len {
                let a0 = vabsq_f32(vld1q_f32(ptr.add(i)));
                let f0 = vcltq_f32(a0, v_inf);
                all_finite &= vminvq_u32(f0);
                vmax0 = vmaxq_f32(vmax0, a0);
                i += 4;
            }
            if all_finite != u32::MAX {
                return f32::NAN;
            }
            let vm = vmaxq_f32(vmax0, vmax1);
            let mut m = vmaxvq_f32(vm);
            while i < len {
                let v = (*ptr.add(i)).abs();
                if !v.is_finite() {
                    return f32::NAN;
                }
                if v > m {
                    m = v;
                }
                i += 1;
            }
            m
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn argmax_abs_neon(s: &[f32]) -> (usize, f32) {
        let m = unsafe { max_abs_neon(s) };
        if !m.is_finite() {
            let mut best_i = 0usize;
            let mut best_v = -1.0f32;
            for (i, &x) in s.iter().enumerate() {
                let v = x.abs();
                if !v.is_finite() {
                    return (i, f32::NAN);
                }
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return (best_i, best_v.max(0.0));
        }
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let vm = vdupq_n_f32(m);
            let mut i = 0usize;
            while i + 4 <= len {
                let a = vabsq_f32(vld1q_f32(ptr.add(i)));
                let eq = vceqq_f32(a, vm);
                if vmaxvq_u32(eq) != 0 {
                    if vgetq_lane_u32::<0>(eq) != 0 {
                        return (i, m);
                    }
                    if vgetq_lane_u32::<1>(eq) != 0 {
                        return (i + 1, m);
                    }
                    if vgetq_lane_u32::<2>(eq) != 0 {
                        return (i + 2, m);
                    }
                    return (i + 3, m);
                }
                i += 4;
            }
            while i < len {
                if (*ptr.add(i)).abs() == m {
                    return (i, m);
                }
                i += 1;
            }
        }
        (0, m)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scale_neon(s: &mut [f32], alpha: f32) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = vdupq_n_f32(alpha);
            let mut i = 0usize;
            while i + 16 <= len {
                vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), va));
                vst1q_f32(ptr.add(i + 4), vmulq_f32(vld1q_f32(ptr.add(i + 4)), va));
                vst1q_f32(ptr.add(i + 8), vmulq_f32(vld1q_f32(ptr.add(i + 8)), va));
                vst1q_f32(ptr.add(i + 12), vmulq_f32(vld1q_f32(ptr.add(i + 12)), va));
                i += 16;
            }
            while i + 4 <= len {
                vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), va));
                i += 4;
            }
            while i < len {
                *ptr.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_sub_neon(len: usize, alpha: f32, x: *const f32, y: *mut f32) {
        unsafe {
            let mut i = 0usize;
            while i + 16 <= len {
                let y0 = vfmsq_n_f32(vld1q_f32(y.add(i)), vld1q_f32(x.add(i)), alpha);
                let y1 = vfmsq_n_f32(vld1q_f32(y.add(i + 4)), vld1q_f32(x.add(i + 4)), alpha);
                let y2 = vfmsq_n_f32(vld1q_f32(y.add(i + 8)), vld1q_f32(x.add(i + 8)), alpha);
                let y3 = vfmsq_n_f32(vld1q_f32(y.add(i + 12)), vld1q_f32(x.add(i + 12)), alpha);
                vst1q_f32(y.add(i), y0);
                vst1q_f32(y.add(i + 4), y1);
                vst1q_f32(y.add(i + 8), y2);
                vst1q_f32(y.add(i + 12), y3);
                i += 16;
            }
            while i + 4 <= len {
                let y0 = vfmsq_n_f32(vld1q_f32(y.add(i)), vld1q_f32(x.add(i)), alpha);
                vst1q_f32(y.add(i), y0);
                i += 4;
            }
            while i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_neon(len: usize, a: *const f32, b: *const f32) -> f32 {
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= len {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
                i += 16;
            }
            while i + 4 <= len {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
                i += 4;
            }
            let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            let mut s = vaddvq_f32(sum_v);
            while i < len {
                s = (*a.add(i)).mul_add(*b.add(i), s);
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sgemv_n_sub_neon(
        m: usize,
        n: usize,
        a: *const f32,
        lda: usize,
        x: *const f32,
        y: *mut f32,
    ) {
        unsafe {
            let mut cols: [*const f32; 4] = [std::ptr::null(); 4];
            let mut xs: [f32; 4] = [0.0; 4];
            let mut count = 0usize;

            for j in 0..n {
                let xj = *x.add(j);
                if xj == 0.0 {
                    continue;
                }
                cols[count] = a.add(j * lda);
                xs[count] = xj;
                count += 1;
                if count == 4 {
                    let (a0, a1, a2, a3) = (cols[0], cols[1], cols[2], cols[3]);
                    let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
                    let mut i = 0usize;
                    while i + 8 <= m {
                        let mut y0 = vld1q_f32(y.add(i));
                        let mut y1 = vld1q_f32(y.add(i + 4));
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a0.add(i)), x0);
                        y1 = vfmsq_n_f32(y1, vld1q_f32(a0.add(i + 4)), x0);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a1.add(i)), x1);
                        y1 = vfmsq_n_f32(y1, vld1q_f32(a1.add(i + 4)), x1);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a2.add(i)), x2);
                        y1 = vfmsq_n_f32(y1, vld1q_f32(a2.add(i + 4)), x2);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a3.add(i)), x3);
                        y1 = vfmsq_n_f32(y1, vld1q_f32(a3.add(i + 4)), x3);
                        vst1q_f32(y.add(i), y0);
                        vst1q_f32(y.add(i + 4), y1);
                        i += 8;
                    }
                    while i + 4 <= m {
                        let mut y0 = vld1q_f32(y.add(i));
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a0.add(i)), x0);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a1.add(i)), x1);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a2.add(i)), x2);
                        y0 = vfmsq_n_f32(y0, vld1q_f32(a3.add(i)), x3);
                        vst1q_f32(y.add(i), y0);
                        i += 4;
                    }
                    while i < m {
                        let mut yi = *y.add(i);
                        yi = (-x0).mul_add(*a0.add(i), yi);
                        yi = (-x1).mul_add(*a1.add(i), yi);
                        yi = (-x2).mul_add(*a2.add(i), yi);
                        yi = (-x3).mul_add(*a3.add(i), yi);
                        *y.add(i) = yi;
                        i += 1;
                    }
                    count = 0;
                }
            }
            for c in 0..count {
                axpy_sub_neon(m, xs[c], cols[c], y);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sgemv_t_sub_neon(
        m: usize,
        n: usize,
        a: *const f32,
        lda: usize,
        x: *const f32,
        y: *mut f32,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let a0 = a.add(j * lda);
                let a1 = a.add((j + 1) * lda);
                let a2 = a.add((j + 2) * lda);
                let a3 = a.add((j + 3) * lda);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i + 4 <= m {
                    let xv = vld1q_f32(x.add(i));
                    acc0 = vfmaq_f32(acc0, vld1q_f32(a0.add(i)), xv);
                    acc1 = vfmaq_f32(acc1, vld1q_f32(a1.add(i)), xv);
                    acc2 = vfmaq_f32(acc2, vld1q_f32(a2.add(i)), xv);
                    acc3 = vfmaq_f32(acc3, vld1q_f32(a3.add(i)), xv);
                    i += 4;
                }
                let mut s0 = vaddvq_f32(acc0);
                let mut s1 = vaddvq_f32(acc1);
                let mut s2 = vaddvq_f32(acc2);
                let mut s3 = vaddvq_f32(acc3);
                while i < m {
                    let xi = *x.add(i);
                    s0 = (*a0.add(i)).mul_add(xi, s0);
                    s1 = (*a1.add(i)).mul_add(xi, s1);
                    s2 = (*a2.add(i)).mul_add(xi, s2);
                    s3 = (*a3.add(i)).mul_add(xi, s3);
                    i += 1;
                }
                *y.add(j) -= s0;
                *y.add(j + 1) -= s1;
                *y.add(j + 2) -= s2;
                *y.add(j + 3) -= s3;
                j += 4;
            }
            while j < n {
                *y.add(j) -= dot_neon(m, a.add(j * lda), x);
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_f64 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn max_abs_avx512(s: &[f64]) -> f64 {
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
            let v_inf = _mm512_set1_pd(f64::INFINITY);
            let mut vmax0 = _mm512_setzero_pd();
            let mut vmax1 = _mm512_setzero_pd();
            let mut bad: __mmask8 = 0;

            let mut i = 0usize;
            while i + 16 <= len {
                let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                    abs_mask,
                ));
                let a1 = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 8))),
                    abs_mask,
                ));
                bad |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
                bad |= _mm512_cmp_pd_mask(a1, v_inf, _CMP_NLT_UQ);
                vmax0 = _mm512_max_pd(vmax0, a0);
                vmax1 = _mm512_max_pd(vmax1, a1);
                i += 16;
            }
            while i + 8 <= len {
                let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                    abs_mask,
                ));
                bad |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
                vmax0 = _mm512_max_pd(vmax0, a0);
                i += 8;
            }
            if bad != 0 {
                return f64::NAN;
            }
            let vmax = _mm512_max_pd(vmax0, vmax1);
            let mut buf = [0.0f64; 8];
            _mm512_storeu_pd(buf.as_mut_ptr(), vmax);
            let mut m = buf[0]
                .max(buf[1])
                .max(buf[2])
                .max(buf[3])
                .max(buf[4])
                .max(buf[5])
                .max(buf[6])
                .max(buf[7]);
            while i < len {
                let v = (*ptr.add(i)).abs();
                if !v.is_finite() {
                    return f64::NAN;
                }
                if v > m {
                    m = v;
                }
                i += 1;
            }
            m
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn argmax_abs_avx512(s: &[f64]) -> (usize, f64) {
        let m = unsafe { max_abs_avx512(s) };
        if !m.is_finite() {
            for (i, &x) in s.iter().enumerate() {
                if !x.is_finite() {
                    return (i, f64::NAN);
                }
            }
            return (0, f64::NAN);
        }
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
            let vm = _mm512_set1_pd(m);
            let mut i = 0usize;
            while i + 8 <= len {
                let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                    abs_mask,
                ));
                let eq = _mm512_cmp_pd_mask(a0, vm, _CMP_EQ_OQ);
                if eq != 0 {
                    return (i + eq.trailing_zeros() as usize, m);
                }
                i += 8;
            }
            while i < len {
                if (*ptr.add(i)).abs() == m {
                    return (i, m);
                }
                i += 1;
            }
        }
        (0, m)
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn scale_avx512(s: &mut [f64], alpha: f64) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = _mm512_set1_pd(alpha);
            let mut i = 0usize;
            while i + 16 <= len {
                _mm512_storeu_pd(ptr.add(i), _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i)), va));
                _mm512_storeu_pd(
                    ptr.add(i + 8),
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i + 8)), va),
                );
                i += 16;
            }
            while i + 8 <= len {
                _mm512_storeu_pd(ptr.add(i), _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i)), va));
                i += 8;
            }
            while i < len {
                *ptr.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_avx2(s: &mut [f64], alpha: f64) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = _mm256_set1_pd(alpha);
            let mut i = 0usize;
            while i + 8 <= len {
                _mm256_storeu_pd(ptr.add(i), _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i)), va));
                _mm256_storeu_pd(
                    ptr.add(i + 4),
                    _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i + 4)), va),
                );
                i += 8;
            }
            while i + 4 <= len {
                _mm256_storeu_pd(ptr.add(i), _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i)), va));
                i += 4;
            }
            while i < len {
                *ptr.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn axpy_sub_avx512(len: usize, alpha: f64, x: *const f64, y: *mut f64) {
        unsafe {
            let va = _mm512_set1_pd(alpha);
            let mut i = 0usize;
            while i + 16 <= len {
                let y0 = _mm512_loadu_pd(y.add(i));
                let y1 = _mm512_loadu_pd(y.add(i + 8));
                _mm512_storeu_pd(y.add(i), _mm512_fnmadd_pd(_mm512_loadu_pd(x.add(i)), va, y0));
                _mm512_storeu_pd(
                    y.add(i + 8),
                    _mm512_fnmadd_pd(_mm512_loadu_pd(x.add(i + 8)), va, y1),
                );
                i += 16;
            }
            while i + 8 <= len {
                let y0 = _mm512_loadu_pd(y.add(i));
                _mm512_storeu_pd(y.add(i), _mm512_fnmadd_pd(_mm512_loadu_pd(x.add(i)), va, y0));
                i += 8;
            }
            while i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_sub_avx2(len: usize, alpha: f64, x: *const f64, y: *mut f64) {
        unsafe {
            let va = _mm256_set1_pd(alpha);
            let mut i = 0usize;
            while i + 8 <= len {
                let y0 = _mm256_loadu_pd(y.add(i));
                let y1 = _mm256_loadu_pd(y.add(i + 4));
                _mm256_storeu_pd(y.add(i), _mm256_fnmadd_pd(_mm256_loadu_pd(x.add(i)), va, y0));
                _mm256_storeu_pd(
                    y.add(i + 4),
                    _mm256_fnmadd_pd(_mm256_loadu_pd(x.add(i + 4)), va, y1),
                );
                i += 8;
            }
            while i + 4 <= len {
                let y0 = _mm256_loadu_pd(y.add(i));
                _mm256_storeu_pd(y.add(i), _mm256_fnmadd_pd(_mm256_loadu_pd(x.add(i)), va, y0));
                i += 4;
            }
            while i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn dot_avx512(len: usize, a: *const f64, b: *const f64) -> f64 {
        unsafe {
            let mut s0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= len {
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a.add(i)), _mm512_loadu_pd(b.add(i)), s0);
                s1 = _mm512_fmadd_pd(
                    _mm512_loadu_pd(a.add(i + 8)),
                    _mm512_loadu_pd(b.add(i + 8)),
                    s1,
                );
                i += 16;
            }
            while i + 8 <= len {
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a.add(i)), _mm512_loadu_pd(b.add(i)), s0);
                i += 8;
            }
            let sum = _mm512_add_pd(s0, s1);
            let mut buf = [0.0f64; 8];
            _mm512_storeu_pd(buf.as_mut_ptr(), sum);
            let mut acc = (buf[0] + buf[1]) + (buf[2] + buf[3]) + (buf[4] + buf[5]) + (buf[6] + buf[7]);
            while i < len {
                acc = (*a.add(i)).mul_add(*b.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(len: usize, a: *const f64, b: *const f64) -> f64 {
        unsafe {
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), s0);
                s1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(a.add(i + 4)),
                    _mm256_loadu_pd(b.add(i + 4)),
                    s1,
                );
                i += 8;
            }
            while i + 4 <= len {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), s0);
                i += 4;
            }
            let sum = _mm256_add_pd(s0, s1);
            let mut buf = [0.0f64; 4];
            _mm256_storeu_pd(buf.as_mut_ptr(), sum);
            let mut acc = (buf[0] + buf[1]) + (buf[2] + buf[3]);
            while i < len {
                acc = (*a.add(i)).mul_add(*b.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    /// 8-column unrolled AVX-512 `y[0..m] -= A[0..m, 0..n] * x[0..n]`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn dgemv_n_sub_avx512(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        const ROW_BLK: usize = 512;
        unsafe {
            let mut i0 = 0usize;
            while i0 < m {
                let i1 = (i0 + ROW_BLK).min(m);
                let mut j = 0usize;
                while j + 8 <= n {
                    let v0 = _mm512_set1_pd(*x.add(j));
                    let v1 = _mm512_set1_pd(*x.add(j + 1));
                    let v2 = _mm512_set1_pd(*x.add(j + 2));
                    let v3 = _mm512_set1_pd(*x.add(j + 3));
                    let v4 = _mm512_set1_pd(*x.add(j + 4));
                    let v5 = _mm512_set1_pd(*x.add(j + 5));
                    let v6 = _mm512_set1_pd(*x.add(j + 6));
                    let v7 = _mm512_set1_pd(*x.add(j + 7));
                    let a0 = a.add(j * lda);
                    let a1 = a.add((j + 1) * lda);
                    let a2 = a.add((j + 2) * lda);
                    let a3 = a.add((j + 3) * lda);
                    let a4 = a.add((j + 4) * lda);
                    let a5 = a.add((j + 5) * lda);
                    let a6 = a.add((j + 6) * lda);
                    let a7 = a.add((j + 7) * lda);
                    let mut i = i0;
                    while i + 16 <= i1 {
                        let mut r0 = _mm512_loadu_pd(y.add(i));
                        let mut r1 = _mm512_loadu_pd(y.add(i + 8));
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i)), v0, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i + 8)), v0, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i)), v1, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i + 8)), v1, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i)), v2, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i + 8)), v2, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i)), v3, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i + 8)), v3, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a4.add(i)), v4, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a4.add(i + 8)), v4, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a5.add(i)), v5, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a5.add(i + 8)), v5, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a6.add(i)), v6, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a6.add(i + 8)), v6, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a7.add(i)), v7, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a7.add(i + 8)), v7, r1);
                        _mm512_storeu_pd(y.add(i), r0);
                        _mm512_storeu_pd(y.add(i + 8), r1);
                        i += 16;
                    }
                    while i + 8 <= i1 {
                        let mut r0 = _mm512_loadu_pd(y.add(i));
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i)), v0, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i)), v1, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i)), v2, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i)), v3, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a4.add(i)), v4, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a5.add(i)), v5, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a6.add(i)), v6, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a7.add(i)), v7, r0);
                        _mm512_storeu_pd(y.add(i), r0);
                        i += 8;
                    }
                    if i < i1 {
                        let (s0, s1, s2, s3) =
                            (*x.add(j), *x.add(j + 1), *x.add(j + 2), *x.add(j + 3));
                        let (s4, s5, s6, s7) =
                            (*x.add(j + 4), *x.add(j + 5), *x.add(j + 6), *x.add(j + 7));
                        while i < i1 {
                            let mut r = *y.add(i);
                            r = (-*a0.add(i)).mul_add(s0, r);
                            r = (-*a1.add(i)).mul_add(s1, r);
                            r = (-*a2.add(i)).mul_add(s2, r);
                            r = (-*a3.add(i)).mul_add(s3, r);
                            r = (-*a4.add(i)).mul_add(s4, r);
                            r = (-*a5.add(i)).mul_add(s5, r);
                            r = (-*a6.add(i)).mul_add(s6, r);
                            r = (-*a7.add(i)).mul_add(s7, r);
                            *y.add(i) = r;
                            i += 1;
                        }
                    }
                    j += 8;
                }
                while j + 4 <= n {
                    let v0 = _mm512_set1_pd(*x.add(j));
                    let v1 = _mm512_set1_pd(*x.add(j + 1));
                    let v2 = _mm512_set1_pd(*x.add(j + 2));
                    let v3 = _mm512_set1_pd(*x.add(j + 3));
                    let a0 = a.add(j * lda);
                    let a1 = a.add((j + 1) * lda);
                    let a2 = a.add((j + 2) * lda);
                    let a3 = a.add((j + 3) * lda);
                    let mut i = i0;
                    while i + 16 <= i1 {
                        let mut r0 = _mm512_loadu_pd(y.add(i));
                        let mut r1 = _mm512_loadu_pd(y.add(i + 8));
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i)), v0, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i + 8)), v0, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i)), v1, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i + 8)), v1, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i)), v2, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i + 8)), v2, r1);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i)), v3, r0);
                        r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i + 8)), v3, r1);
                        _mm512_storeu_pd(y.add(i), r0);
                        _mm512_storeu_pd(y.add(i + 8), r1);
                        i += 16;
                    }
                    while i + 8 <= i1 {
                        let mut r0 = _mm512_loadu_pd(y.add(i));
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a0.add(i)), v0, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a1.add(i)), v1, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a2.add(i)), v2, r0);
                        r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a3.add(i)), v3, r0);
                        _mm512_storeu_pd(y.add(i), r0);
                        i += 8;
                    }
                    let (s0, s1, s2, s3) = (*x.add(j), *x.add(j + 1), *x.add(j + 2), *x.add(j + 3));
                    while i < i1 {
                        let mut r = *y.add(i);
                        r = (-*a0.add(i)).mul_add(s0, r);
                        r = (-*a1.add(i)).mul_add(s1, r);
                        r = (-*a2.add(i)).mul_add(s2, r);
                        r = (-*a3.add(i)).mul_add(s3, r);
                        *y.add(i) = r;
                        i += 1;
                    }
                    j += 4;
                }
                while j < n {
                    let s0 = *x.add(j);
                    if s0 != 0.0 {
                        axpy_sub_avx512(i1 - i0, s0, a.add(j * lda + i0), y.add(i0));
                    }
                    j += 1;
                }
                i0 = i1;
            }
        }
    }

    /// 4-column unrolled AVX2 `y[0..m] -= A[0..m, 0..n] * x[0..n]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dgemv_n_sub_avx2(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        const ROW_BLK: usize = 512;
        unsafe {
            let mut i0 = 0usize;
            while i0 < m {
                let i1 = (i0 + ROW_BLK).min(m);
                let mut j = 0usize;
                while j + 4 <= n {
                    let v0 = _mm256_set1_pd(*x.add(j));
                    let v1 = _mm256_set1_pd(*x.add(j + 1));
                    let v2 = _mm256_set1_pd(*x.add(j + 2));
                    let v3 = _mm256_set1_pd(*x.add(j + 3));
                    let a0 = a.add(j * lda);
                    let a1 = a.add((j + 1) * lda);
                    let a2 = a.add((j + 2) * lda);
                    let a3 = a.add((j + 3) * lda);
                    let mut i = i0;
                    while i + 8 <= i1 {
                        let mut r0 = _mm256_loadu_pd(y.add(i));
                        let mut r1 = _mm256_loadu_pd(y.add(i + 4));
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a0.add(i)), v0, r0);
                        r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a0.add(i + 4)), v0, r1);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a1.add(i)), v1, r0);
                        r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a1.add(i + 4)), v1, r1);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a2.add(i)), v2, r0);
                        r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a2.add(i + 4)), v2, r1);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a3.add(i)), v3, r0);
                        r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a3.add(i + 4)), v3, r1);
                        _mm256_storeu_pd(y.add(i), r0);
                        _mm256_storeu_pd(y.add(i + 4), r1);
                        i += 8;
                    }
                    while i + 4 <= i1 {
                        let mut r0 = _mm256_loadu_pd(y.add(i));
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a0.add(i)), v0, r0);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a1.add(i)), v1, r0);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a2.add(i)), v2, r0);
                        r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a3.add(i)), v3, r0);
                        _mm256_storeu_pd(y.add(i), r0);
                        i += 4;
                    }
                    let (s0, s1, s2, s3) = (*x.add(j), *x.add(j + 1), *x.add(j + 2), *x.add(j + 3));
                    while i < i1 {
                        let mut r = *y.add(i);
                        r = (-*a0.add(i)).mul_add(s0, r);
                        r = (-*a1.add(i)).mul_add(s1, r);
                        r = (-*a2.add(i)).mul_add(s2, r);
                        r = (-*a3.add(i)).mul_add(s3, r);
                        *y.add(i) = r;
                        i += 1;
                    }
                    j += 4;
                }
                while j < n {
                    let s0 = *x.add(j);
                    if s0 != 0.0 {
                        axpy_sub_avx2(i1 - i0, s0, a.add(j * lda + i0), y.add(i0));
                    }
                    j += 1;
                }
                i0 = i1;
            }
        }
    }

    /// 4-column unrolled AVX2 `y[0..n] -= A[0..m, 0..n]^T * x[0..m]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dgemv_t_sub_avx2(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let a0 = a.add(j * lda);
                let a1 = a.add((j + 1) * lda);
                let a2 = a.add((j + 2) * lda);
                let a3 = a.add((j + 3) * lda);
                let mut s0 = _mm256_setzero_pd();
                let mut s1 = _mm256_setzero_pd();
                let mut s2 = _mm256_setzero_pd();
                let mut s3 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i + 4 <= m {
                    let xv = _mm256_loadu_pd(x.add(i));
                    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0.add(i)), xv, s0);
                    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1.add(i)), xv, s1);
                    s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2.add(i)), xv, s2);
                    s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3.add(i)), xv, s3);
                    i += 4;
                }
                let mut b0 = [0.0f64; 4];
                let mut b1 = [0.0f64; 4];
                let mut b2 = [0.0f64; 4];
                let mut b3 = [0.0f64; 4];
                _mm256_storeu_pd(b0.as_mut_ptr(), s0);
                _mm256_storeu_pd(b1.as_mut_ptr(), s1);
                _mm256_storeu_pd(b2.as_mut_ptr(), s2);
                _mm256_storeu_pd(b3.as_mut_ptr(), s3);
                let mut r0: f64 = b0.iter().sum();
                let mut r1: f64 = b1.iter().sum();
                let mut r2: f64 = b2.iter().sum();
                let mut r3: f64 = b3.iter().sum();
                while i < m {
                    let xv = *x.add(i);
                    r0 = (*a0.add(i)).mul_add(xv, r0);
                    r1 = (*a1.add(i)).mul_add(xv, r1);
                    r2 = (*a2.add(i)).mul_add(xv, r2);
                    r3 = (*a3.add(i)).mul_add(xv, r3);
                    i += 1;
                }
                *y.add(j) -= r0;
                *y.add(j + 1) -= r1;
                *y.add(j + 2) -= r2;
                *y.add(j + 3) -= r3;
                j += 4;
            }
            while j < n {
                *y.add(j) -= dot_avx2(m, a.add(j * lda), x);
                j += 1;
            }
        }
    }

    /// 4-column unrolled AVX-512 `y[0..n] -= A[0..m, 0..n]^T * x[0..m]`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn dgemv_t_sub_avx512(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        x: *const f64,
        y: *mut f64,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let a0 = a.add(j * lda);
                let a1 = a.add((j + 1) * lda);
                let a2 = a.add((j + 2) * lda);
                let a3 = a.add((j + 3) * lda);
                let mut s0 = _mm512_setzero_pd();
                let mut s1 = _mm512_setzero_pd();
                let mut s2 = _mm512_setzero_pd();
                let mut s3 = _mm512_setzero_pd();
                let mut i = 0usize;
                while i + 8 <= m {
                    let xv = _mm512_loadu_pd(x.add(i));
                    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0.add(i)), xv, s0);
                    s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a1.add(i)), xv, s1);
                    s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a2.add(i)), xv, s2);
                    s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a3.add(i)), xv, s3);
                    i += 8;
                }
                let mut b0 = [0.0f64; 8];
                let mut b1 = [0.0f64; 8];
                let mut b2 = [0.0f64; 8];
                let mut b3 = [0.0f64; 8];
                _mm512_storeu_pd(b0.as_mut_ptr(), s0);
                _mm512_storeu_pd(b1.as_mut_ptr(), s1);
                _mm512_storeu_pd(b2.as_mut_ptr(), s2);
                _mm512_storeu_pd(b3.as_mut_ptr(), s3);
                let mut r0: f64 = b0.iter().sum();
                let mut r1: f64 = b1.iter().sum();
                let mut r2: f64 = b2.iter().sum();
                let mut r3: f64 = b3.iter().sum();
                while i < m {
                    let xv = *x.add(i);
                    r0 = (*a0.add(i)).mul_add(xv, r0);
                    r1 = (*a1.add(i)).mul_add(xv, r1);
                    r2 = (*a2.add(i)).mul_add(xv, r2);
                    r3 = (*a3.add(i)).mul_add(xv, r3);
                    i += 1;
                }
                *y.add(j) -= r0;
                *y.add(j + 1) -= r1;
                *y.add(j + 2) -= r2;
                *y.add(j + 3) -= r3;
                j += 4;
            }
            while j < n {
                *y.add(j) -= dot_avx512(m, a.add(j * lda), x);
                j += 1;
            }
        }
    }

    #[inline(always)]
    fn lane_mask8(len: usize) -> __mmask8 {
        if len >= 8 { 0xFF } else { (1u8 << len) - 1 }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn transpose_8x8_pd(r: [__m512d; 8]) -> [__m512d; 8] {
        let t0 = _mm512_unpacklo_pd(r[0], r[1]);
        let t1 = _mm512_unpackhi_pd(r[0], r[1]);
        let t2 = _mm512_unpacklo_pd(r[2], r[3]);
        let t3 = _mm512_unpackhi_pd(r[2], r[3]);
        let t4 = _mm512_unpacklo_pd(r[4], r[5]);
        let t5 = _mm512_unpackhi_pd(r[4], r[5]);
        let t6 = _mm512_unpacklo_pd(r[6], r[7]);
        let t7 = _mm512_unpackhi_pd(r[6], r[7]);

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

    /// AVX-512 register-blocked `L * X = B` for `kb <= 16` across 8 columns at a time
    /// using in-register 8x8 transposes (zero scalar per-column loops!).
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsm_left_lower_unit_blk16_avx512(
        kb: usize,
        n: usize,
        l: *const f64,
        ldl: usize,
        b: *mut f64,
        ldb: usize,
    ) {
        debug_assert!(kb > 0 && kb <= 16);
        unsafe {
            let z = _mm512_setzero_pd();
            let mut j = 0usize;
            if kb <= 8 {
                let rm = lane_mask8(kb);
                while j < n {
                    let nb = (n - j).min(8);
                    let mut cols = [z; 8];
                    for jj in 0..nb {
                        cols[jj] = _mm512_maskz_loadu_pd(rm, b.add((j + jj) * ldb));
                    }
                    let mut r = transpose_8x8_pd(cols);
                    for p in 0..kb {
                        let rp = r[p];
                        let lp = l.add(p * ldl);
                        for i in (p + 1)..kb {
                            r[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*lp.add(i)), rp, r[i]);
                        }
                    }
                    let out = transpose_8x8_pd(r);
                    for jj in 0..nb {
                        _mm512_mask_storeu_pd(b.add((j + jj) * ldb), rm, out[jj]);
                    }
                    j += nb;
                }
            } else {
                let bot = kb - 8;
                let rm1 = lane_mask8(bot);
                while j < n {
                    let nb = (n - j).min(8);
                    let mut c_top = [z; 8];
                    let mut c_bot = [z; 8];
                    for jj in 0..nb {
                        let bp = b.add((j + jj) * ldb);
                        c_top[jj] = _mm512_loadu_pd(bp);
                        c_bot[jj] = _mm512_maskz_loadu_pd(rm1, bp.add(8));
                    }
                    let mut rt = transpose_8x8_pd(c_top);
                    let mut rb = transpose_8x8_pd(c_bot);

                    // Top 8x8 solve + update bottom `bot` rows simultaneously from rt[p]
                    for p in 0..8 {
                        let rp = rt[p];
                        let lp = l.add(p * ldl);
                        for i in (p + 1)..8 {
                            rt[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*lp.add(i)), rp, rt[i]);
                        }
                        for i in 0..bot {
                            rb[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*lp.add(8 + i)), rp, rb[i]);
                        }
                    }
                    // Bottom `bot x bot` solve
                    for p in 0..bot {
                        let rp = rb[p];
                        let lp = l.add((8 + p) * ldl + 8);
                        for i in (p + 1)..bot {
                            rb[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*lp.add(i)), rp, rb[i]);
                        }
                    }

                    let ot = transpose_8x8_pd(rt);
                    let ob = transpose_8x8_pd(rb);
                    for jj in 0..nb {
                        let bp = b.add((j + jj) * ldb);
                        _mm512_storeu_pd(bp, ot[jj]);
                        _mm512_mask_storeu_pd(bp.add(8), rm1, ob[jj]);
                    }
                    j += nb;
                }
            }
        }
    }

    /// AVX-512 register-blocked `U * X = B` for `kb <= 16` across 8 columns at a time.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsm_left_upper_blk16_avx512(
        kb: usize,
        n: usize,
        u: *const f64,
        ldu: usize,
        b: *mut f64,
        ldb: usize,
    ) {
        debug_assert!(kb > 0 && kb <= 16);
        unsafe {
            let z = _mm512_setzero_pd();
            let mut inv_d = [0.0f64; 16];
            for p in 0..kb {
                inv_d[p] = 1.0 / *u.add(p * ldu + p);
            }
            let mut j = 0usize;
            if kb <= 8 {
                let rm = lane_mask8(kb);
                while j < n {
                    let nb = (n - j).min(8);
                    let mut cols = [z; 8];
                    for jj in 0..nb {
                        cols[jj] = _mm512_maskz_loadu_pd(rm, b.add((j + jj) * ldb));
                    }
                    let mut r = transpose_8x8_pd(cols);
                    for p in (0..kb).rev() {
                        let rp = _mm512_mul_pd(r[p], _mm512_set1_pd(inv_d[p]));
                        r[p] = rp;
                        let up = u.add(p * ldu);
                        for i in 0..p {
                            r[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*up.add(i)), rp, r[i]);
                        }
                    }
                    let out = transpose_8x8_pd(r);
                    for jj in 0..nb {
                        _mm512_mask_storeu_pd(b.add((j + jj) * ldb), rm, out[jj]);
                    }
                    j += nb;
                }
            } else {
                let bot = kb - 8;
                let rm1 = lane_mask8(bot);
                while j < n {
                    let nb = (n - j).min(8);
                    let mut c_top = [z; 8];
                    let mut c_bot = [z; 8];
                    for jj in 0..nb {
                        let bp = b.add((j + jj) * ldb);
                        c_top[jj] = _mm512_loadu_pd(bp);
                        c_bot[jj] = _mm512_maskz_loadu_pd(rm1, bp.add(8));
                    }
                    let mut rt = transpose_8x8_pd(c_top);
                    let mut rb = transpose_8x8_pd(c_bot);

                    for p in (0..bot).rev() {
                        let rp = _mm512_mul_pd(rb[p], _mm512_set1_pd(inv_d[8 + p]));
                        rb[p] = rp;
                        let up = u.add((8 + p) * ldu);
                        for i in 0..p {
                            rb[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*up.add(8 + i)), rp, rb[i]);
                        }
                        for i in 0..8 {
                            rt[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*up.add(i)), rp, rt[i]);
                        }
                    }
                    for p in (0..8).rev() {
                        let rp = _mm512_mul_pd(rt[p], _mm512_set1_pd(inv_d[p]));
                        rt[p] = rp;
                        let up = u.add(p * ldu);
                        for i in 0..p {
                            rt[i] = _mm512_fnmadd_pd(_mm512_set1_pd(*up.add(i)), rp, rt[i]);
                        }
                    }

                    let ot = transpose_8x8_pd(rt);
                    let ob = transpose_8x8_pd(rb);
                    for jj in 0..nb {
                        let bp = b.add((j + jj) * ldb);
                        _mm512_storeu_pd(bp, ot[jj]);
                        _mm512_mask_storeu_pd(bp.add(8), rm1, ob[jj]);
                    }
                    j += nb;
                }
            }
        }
    }

    /// 4-column unrolled fused AVX-512 `X * U = B` base block (`kb <= 32`) with fused reciprocal scale.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsm_right_upper_blk_avx512(
        m: usize,
        kb: usize,
        u: *const f64,
        ldu: usize,
        b: *mut f64,
        ldb: usize,
    ) {
        unsafe {
            for j in 0..kb {
                let bj = b.add(j * ldb);
                let uj = u.add(j * ldu);
                let inv_d = 1.0 / *uj.add(j);
                if j > 0 {
                    dgemv_n_sub_avx512(m, j, b, ldb, uj, bj);
                }
                scale_avx512(std::slice::from_raw_parts_mut(bj, m), inv_d);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_f32 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn max_abs_avx512(s: &[f32]) -> f32 {
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF_u32 as i32);
            let v_inf = _mm512_set1_ps(f32::INFINITY);
            let mut vmax0 = _mm512_setzero_ps();
            let mut vmax1 = _mm512_setzero_ps();
            let mut bad: __mmask16 = 0;

            let mut i = 0usize;
            while i + 32 <= len {
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                    abs_mask,
                ));
                let a1 = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 16))),
                    abs_mask,
                ));
                bad |= _mm512_cmp_ps_mask(a0, v_inf, _CMP_NLT_UQ);
                bad |= _mm512_cmp_ps_mask(a1, v_inf, _CMP_NLT_UQ);
                vmax0 = _mm512_max_ps(vmax0, a0);
                vmax1 = _mm512_max_ps(vmax1, a1);
                i += 32;
            }
            while i + 16 <= len {
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                    abs_mask,
                ));
                bad |= _mm512_cmp_ps_mask(a0, v_inf, _CMP_NLT_UQ);
                vmax0 = _mm512_max_ps(vmax0, a0);
                i += 16;
            }
            if bad != 0 {
                return f32::NAN;
            }
            let vmax = _mm512_max_ps(vmax0, vmax1);
            let mut buf = [0.0f32; 16];
            _mm512_storeu_ps(buf.as_mut_ptr(), vmax);
            let mut m = buf.iter().copied().fold(0.0f32, f32::max);
            while i < len {
                let v = (*ptr.add(i)).abs();
                if !v.is_finite() {
                    return f32::NAN;
                }
                if v > m {
                    m = v;
                }
                i += 1;
            }
            m
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn argmax_abs_avx512(s: &[f32]) -> (usize, f32) {
        let m = unsafe { max_abs_avx512(s) };
        if !m.is_finite() {
            for (i, &x) in s.iter().enumerate() {
                if !x.is_finite() {
                    return (i, f32::NAN);
                }
            }
            return (0, f32::NAN);
        }
        unsafe {
            let ptr = s.as_ptr();
            let len = s.len();
            let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF_u32 as i32);
            let vm = _mm512_set1_ps(m);
            let mut i = 0usize;
            while i + 16 <= len {
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                    abs_mask,
                ));
                let eq = _mm512_cmp_ps_mask(a0, vm, _CMP_EQ_OQ);
                if eq != 0 {
                    return (i + eq.trailing_zeros() as usize, m);
                }
                i += 16;
            }
            while i < len {
                if (*ptr.add(i)).abs() == m {
                    return (i, m);
                }
                i += 1;
            }
        }
        (0, m)
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn scale_avx512(s: &mut [f32], alpha: f32) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = _mm512_set1_ps(alpha);
            let mut i = 0usize;
            while i + 32 <= len {
                _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), va));
                _mm512_storeu_ps(
                    ptr.add(i + 16),
                    _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 16)), va),
                );
                i += 32;
            }
            while i + 16 <= len {
                _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), va));
                i += 16;
            }
            while i < len {
                *ptr.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_avx2(s: &mut [f32], alpha: f32) {
        unsafe {
            let ptr = s.as_mut_ptr();
            let len = s.len();
            let va = _mm256_set1_ps(alpha);
            let mut i = 0usize;
            while i + 8 <= len {
                _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), va));
                i += 8;
            }
            while i < len {
                *ptr.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn axpy_sub_avx512(len: usize, alpha: f32, x: *const f32, y: *mut f32) {
        unsafe {
            let va = _mm512_set1_ps(alpha);
            let mut i = 0usize;
            while i + 32 <= len {
                let y0 = _mm512_loadu_ps(y.add(i));
                let y1 = _mm512_loadu_ps(y.add(i + 16));
                _mm512_storeu_ps(y.add(i), _mm512_fnmadd_ps(_mm512_loadu_ps(x.add(i)), va, y0));
                _mm512_storeu_ps(
                    y.add(i + 16),
                    _mm512_fnmadd_ps(_mm512_loadu_ps(x.add(i + 16)), va, y1),
                );
                i += 32;
            }
            while i + 16 <= len {
                let y0 = _mm512_loadu_ps(y.add(i));
                _mm512_storeu_ps(y.add(i), _mm512_fnmadd_ps(_mm512_loadu_ps(x.add(i)), va, y0));
                i += 16;
            }
            while i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_sub_avx2(len: usize, alpha: f32, x: *const f32, y: *mut f32) {
        unsafe {
            let va = _mm256_set1_ps(alpha);
            let mut i = 0usize;
            while i + 8 <= len {
                let y0 = _mm256_loadu_ps(y.add(i));
                _mm256_storeu_ps(y.add(i), _mm256_fnmadd_ps(_mm256_loadu_ps(x.add(i)), va, y0));
                i += 8;
            }
            while i < len {
                *y.add(i) = (-alpha).mul_add(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn dot_avx512(len: usize, a: *const f32, b: *const f32) -> f32 {
        unsafe {
            let mut s0 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= len {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), s0);
                i += 16;
            }
            let mut buf = [0.0f32; 16];
            _mm512_storeu_ps(buf.as_mut_ptr(), s0);
            let mut acc: f32 = buf.iter().sum();
            while i < len {
                acc = (*a.add(i)).mul_add(*b.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(len: usize, a: *const f32, b: *const f32) -> f32 {
        unsafe {
            let mut s0 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= len {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
                i += 8;
            }
            let mut buf = [0.0f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), s0);
            let mut acc: f32 = buf.iter().sum();
            while i < len {
                acc = (*a.add(i)).mul_add(*b.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn sgemv_n_sub_avx512(
        m: usize,
        n: usize,
        a: *const f32,
        lda: usize,
        x: *const f32,
        y: *mut f32,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let v0 = _mm512_set1_ps(*x.add(j));
                let v1 = _mm512_set1_ps(*x.add(j + 1));
                let v2 = _mm512_set1_ps(*x.add(j + 2));
                let v3 = _mm512_set1_ps(*x.add(j + 3));
                let a0 = a.add(j * lda);
                let a1 = a.add((j + 1) * lda);
                let a2 = a.add((j + 2) * lda);
                let a3 = a.add((j + 3) * lda);
                let mut i = 0usize;
                while i + 16 <= m {
                    let mut r = _mm512_loadu_ps(y.add(i));
                    r = _mm512_fnmadd_ps(_mm512_loadu_ps(a0.add(i)), v0, r);
                    r = _mm512_fnmadd_ps(_mm512_loadu_ps(a1.add(i)), v1, r);
                    r = _mm512_fnmadd_ps(_mm512_loadu_ps(a2.add(i)), v2, r);
                    r = _mm512_fnmadd_ps(_mm512_loadu_ps(a3.add(i)), v3, r);
                    _mm512_storeu_ps(y.add(i), r);
                    i += 16;
                }
                let (s0, s1, s2, s3) = (*x.add(j), *x.add(j + 1), *x.add(j + 2), *x.add(j + 3));
                while i < m {
                    let mut r = *y.add(i);
                    r = (-*a0.add(i)).mul_add(s0, r);
                    r = (-*a1.add(i)).mul_add(s1, r);
                    r = (-*a2.add(i)).mul_add(s2, r);
                    r = (-*a3.add(i)).mul_add(s3, r);
                    *y.add(i) = r;
                    i += 1;
                }
                j += 4;
            }
            while j < n {
                let s0 = *x.add(j);
                if s0 != 0.0 {
                    axpy_sub_avx512(m, s0, a.add(j * lda), y);
                }
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn sgemv_t_sub_avx512(
        m: usize,
        n: usize,
        a: *const f32,
        lda: usize,
        x: *const f32,
        y: *mut f32,
    ) {
        unsafe {
            for j in 0..n {
                *y.add(j) -= dot_avx512(m, a.add(j * lda), x);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn transpose_8x8_ps(r: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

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
    pub unsafe fn strsm_left_lower_unit_blk16_avx512(
        kb: usize,
        n: usize,
        l: *const f32,
        ldl: usize,
        b: *mut f32,
        ldb: usize,
    ) {
        debug_assert!(kb > 0 && kb <= 16);
        unsafe {
            let z = _mm256_setzero_ps();
            let mut j = 0usize;
            if kb <= 8 {
                while j + 8 <= n {
                    let mut cols = [z; 8];
                    if kb == 8 {
                        for jj in 0..8 {
                            cols[jj] = _mm256_loadu_ps(b.add((j + jj) * ldb));
                        }
                    } else {
                        for jj in 0..8 {
                            let mut tmp = [0.0f32; 8];
                            let bp = b.add((j + jj) * ldb);
                            for ii in 0..kb {
                                tmp[ii] = *bp.add(ii);
                            }
                            cols[jj] = _mm256_loadu_ps(tmp.as_ptr());
                        }
                    }
                    let mut r = transpose_8x8_ps(cols);
                    for p in 0..kb {
                        let rp = r[p];
                        let lp = l.add(p * ldl);
                        for i in (p + 1)..kb {
                            r[i] = _mm256_fnmadd_ps(_mm256_set1_ps(*lp.add(i)), rp, r[i]);
                        }
                    }
                    let out = transpose_8x8_ps(r);
                    if kb == 8 {
                        for jj in 0..8 {
                            _mm256_storeu_ps(b.add((j + jj) * ldb), out[jj]);
                        }
                    } else {
                        for jj in 0..8 {
                            let mut tmp = [0.0f32; 8];
                            _mm256_storeu_ps(tmp.as_mut_ptr(), out[jj]);
                            let bp = b.add((j + jj) * ldb);
                            for ii in 0..kb {
                                *bp.add(ii) = tmp[ii];
                            }
                        }
                    }
                    j += 8;
                }
            } else {
                let bot = kb - 8;
                while j + 8 <= n {
                    let mut c_top = [z; 8];
                    let mut c_bot = [z; 8];
                    for jj in 0..8 {
                        let bp = b.add((j + jj) * ldb);
                        c_top[jj] = _mm256_loadu_ps(bp);
                        if bot == 8 {
                            c_bot[jj] = _mm256_loadu_ps(bp.add(8));
                        } else {
                            let mut tmp = [0.0f32; 8];
                            for ii in 0..bot {
                                tmp[ii] = *bp.add(8 + ii);
                            }
                            c_bot[jj] = _mm256_loadu_ps(tmp.as_ptr());
                        }
                    }
                    let mut rt = transpose_8x8_ps(c_top);
                    let mut rb = transpose_8x8_ps(c_bot);
                    for p in 0..8 {
                        let rp = rt[p];
                        let lp = l.add(p * ldl);
                        for i in (p + 1)..8 {
                            rt[i] = _mm256_fnmadd_ps(_mm256_set1_ps(*lp.add(i)), rp, rt[i]);
                        }
                        for i in 0..bot {
                            rb[i] = _mm256_fnmadd_ps(_mm256_set1_ps(*lp.add(8 + i)), rp, rb[i]);
                        }
                    }
                    for p in 0..bot {
                        let rp = rb[p];
                        let lp = l.add((8 + p) * ldl + 8);
                        for i in (p + 1)..bot {
                            rb[i] = _mm256_fnmadd_ps(_mm256_set1_ps(*lp.add(i)), rp, rb[i]);
                        }
                    }
                    let ot = transpose_8x8_ps(rt);
                    let ob = transpose_8x8_ps(rb);
                    for jj in 0..8 {
                        let bp = b.add((j + jj) * ldb);
                        _mm256_storeu_ps(bp, ot[jj]);
                        if bot == 8 {
                            _mm256_storeu_ps(bp.add(8), ob[jj]);
                        } else {
                            let mut tmp = [0.0f32; 8];
                            _mm256_storeu_ps(tmp.as_mut_ptr(), ob[jj]);
                            for ii in 0..bot {
                                *bp.add(8 + ii) = tmp[ii];
                            }
                        }
                    }
                    j += 8;
                }
            }
            while j < n {
                let bj = b.add(j * ldb);
                for p in 0..kb {
                    let bp = *bj.add(p);
                    if bp != 0.0 {
                        let lp = l.add(p * ldl);
                        for i in (p + 1)..kb {
                            *bj.add(i) = (-bp).mul_add(*lp.add(i), *bj.add(i));
                        }
                    }
                }
                j += 1;
            }
        }
    }
}

// ============================================================================
// Public FP64 GEMV & TRSV (for solve.rs)
// ============================================================================

/// Computes `y[0..m] -= A[0..m, 0..n] * x[0..n]` (col-major `A` with stride `lda >= m`).
pub fn dgemv_n_sub(m: usize, n: usize, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(lda >= m);
    assert!(x.len() >= n && y.len() >= m);
    assert!(a.len() >= required_col_major_len(m, n, lda));
    unsafe {
        dgemv_n_sub_raw(
            active_simd_level(),
            m,
            n,
            a.as_ptr(),
            lda,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

#[inline]
unsafe fn dgemv_n_sub_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    a: *const f64,
    lda: usize,
    x: *const f64,
    y: *mut f64,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if m >= 8 => {
            unsafe { simd_f64::dgemv_n_sub_avx512(m, n, a, lda, x, y) };
            return;
        }
        SimdLevel::Avx2 if m >= 4 => {
            unsafe { simd_f64::dgemv_n_sub_avx2(m, n, a, lda, x, y) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && m >= 4 {
        unsafe { neon_f64::dgemv_n_sub_neon(m, n, a, lda, x, y) };
        return;
    }
    for j in 0..n {
        let xj = unsafe { *x.add(j) };
        if xj != 0.0 {
            unsafe { axpy_sub_f64(level, m, xj, a.add(j * lda), y) };
        }
    }
}

/// Parallel `y[0..m] -= A[0..m, 0..n] * x[0..n]` via [`DagPool`].
///
/// Uses disjoint row slabs for tall matrices (`m >= n`) and contiguous column slabs with a tiny
/// thread-local reduction for wide matrices (`n > m`, such as multifrontal `U12` blocks).
pub fn dgemv_n_sub_par(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    y: &mut [f64],
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    let req_a = required_col_major_len(m, n, lda);
    assert!(lda >= m && x.len() >= n && y.len() >= m && a.len() >= req_a);
    let level = active_simd_level();
    let work = m.saturating_mul(n);
    let nt = pool.num_threads();
    if nt <= 1 || work < 393_216 {
        unsafe {
            dgemv_n_sub_raw(level, m, n, a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr());
        }
        return;
    }
    if n > m && n >= 256 && m <= 2048 {
        let n_chunks = nt.min(n / 64).max(1);
        if n_chunks > 1 {
            let mut acc = vec![0.0_f64; n_chunks * m];
            let a_p = SyncConstPtr(a.as_ptr());
            let x_p = SyncConstPtr(x.as_ptr());
            let acc_p = SyncMutPtr(acc.as_mut_ptr());
            pool.parallel_for_chunks(n_chunks, 1, |c0, c1| {
                for c in c0..c1 {
                    let (j0, j1) = crate::parallel::split_range(c, n, n_chunks);
                    if j1 > j0 {
                        unsafe {
                            dgemv_n_sub_raw(
                                level,
                                m,
                                j1 - j0,
                                a_p.ptr().add(j0 * lda),
                                lda,
                                x_p.ptr().add(j0),
                                acc_p.ptr().add(c * m),
                            );
                        }
                    }
                }
            });
            for c in 0..n_chunks {
                let src = &acc[c * m..(c + 1) * m];
                for i in 0..m {
                    y[i] += src[i];
                }
            }
            return;
        }
    }
    if m < 256 {
        unsafe {
            dgemv_n_sub_raw(level, m, n, a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr());
        }
        return;
    }
    let a_p = SyncConstPtr(a.as_ptr());
    let x_p = SyncConstPtr(x.as_ptr());
    let y_p = SyncMutPtr(y.as_mut_ptr());
    let chunk = (m.div_ceil(nt)).max(64);
    pool.parallel_for_chunks(m, chunk, |i0, i1| unsafe {
        dgemv_n_sub_raw(level, i1 - i0, n, a_p.ptr().add(i0), lda, x_p.ptr(), y_p.ptr().add(i0));
    });
}

/// Computes `y[0..n] -= A[0..m, 0..n]^T * x[0..m]` (col-major `A` with stride `lda >= m`).
pub fn dgemv_t_sub(m: usize, n: usize, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(lda >= m);
    assert!(x.len() >= m && y.len() >= n);
    assert!(a.len() >= required_col_major_len(m, n, lda));
    unsafe {
        dgemv_t_sub_raw(
            active_simd_level(),
            m,
            n,
            a.as_ptr(),
            lda,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

/// Parallel `y[0..n] -= A[0..m, 0..n]^T * x[0..m]` across disjoint column slabs via [`DagPool`].
pub fn dgemv_t_sub_par(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    y: &mut [f64],
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        lda >= m && x.len() >= m && y.len() >= n && a.len() >= required_col_major_len(m, n, lda)
    );
    let level = active_simd_level();
    let work = m.saturating_mul(n);
    if pool.num_threads() <= 1 || n < 128 || work < 393_216 {
        unsafe {
            dgemv_t_sub_raw(level, m, n, a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr());
        }
        return;
    }
    let a_p = SyncConstPtr(a.as_ptr());
    let x_p = SyncConstPtr(x.as_ptr());
    let y_p = SyncMutPtr(y.as_mut_ptr());
    let chunk = (n.div_ceil(pool.num_threads())).max(32);
    pool.parallel_for_chunks(n, chunk, |j0, j1| unsafe {
        dgemv_t_sub_raw(
            level,
            m,
            j1 - j0,
            a_p.ptr().add(j0 * lda),
            lda,
            x_p.ptr(),
            y_p.ptr().add(j0),
        );
    });
}

#[inline]
unsafe fn dgemv_t_sub_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    a: *const f64,
    lda: usize,
    x: *const f64,
    y: *mut f64,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512 if m >= 8 => {
            unsafe { simd_f64::dgemv_t_sub_avx512(m, n, a, lda, x, y) };
            return;
        }
        SimdLevel::Avx2 if m >= 4 => {
            unsafe { simd_f64::dgemv_t_sub_avx2(m, n, a, lda, x, y) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && m >= 4 {
        unsafe { neon_f64::dgemv_t_sub_neon(m, n, a, lda, x, y) };
        return;
    }
    for j in 0..n {
        unsafe {
            *y.add(j) -= dot_f64(level, m, a.add(j * lda), x);
        }
    }
}

/// Parallel `L * x = x` (unit lower triangular col-major) using [`DagPool`] on large trailing GEMVs.
pub fn dtrsv_lower_unit_par(n: usize, l: &[f64], ldl: usize, x: &mut [f64], pool: &DagPool) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    let level = active_simd_level();
    if pool.num_threads() <= 1 || n < 768 {
        unsafe { dtrsv_lower_unit_raw(level, n, l.as_ptr(), ldl, x.as_mut_ptr()) };
        return;
    }
    let nb = 192usize;
    let l_ptr = l.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + nb).min(n);
        let kb = k1 - k0;
        unsafe {
            dtrsv_lower_unit_raw(level, kb, l_ptr.add(k0 * ldl + k0), ldl, x_ptr.add(k0));
        }
        let rem = n - k1;
        if rem > 0 {
            if rem >= 256 && rem.saturating_mul(kb) >= 393_216 {
                let a_p = SyncConstPtr(unsafe { l_ptr.add(k0 * ldl + k1) });
                let x_src = SyncConstPtr(unsafe { x_ptr.add(k0) });
                let y_dst = SyncMutPtr(unsafe { x_ptr.add(k1) });
                let chunk = (rem.div_ceil(pool.num_threads())).max(64);
                pool.parallel_for_chunks(rem, chunk, |i0, i1| unsafe {
                    dgemv_n_sub_raw(
                        level,
                        i1 - i0,
                        kb,
                        a_p.ptr().add(i0),
                        ldl,
                        x_src.ptr(),
                        y_dst.ptr().add(i0),
                    );
                });
            } else {
                unsafe {
                    dgemv_n_sub_raw(
                        level,
                        rem,
                        kb,
                        l_ptr.add(k0 * ldl + k1),
                        ldl,
                        x_ptr.add(k0),
                        x_ptr.add(k1),
                    );
                }
            }
        }
        k0 = k1;
    }
}

/// Parallel `U * x = x` (upper triangular col-major) using [`DagPool`] on large trailing GEMVs.
pub fn dtrsv_upper_par(n: usize, u: &[f64], ldu: usize, x: &mut [f64], pool: &DagPool) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    let level = active_simd_level();
    if pool.num_threads() <= 1 || n < 768 {
        unsafe { dtrsv_upper_raw(level, n, u.as_ptr(), ldu, x.as_mut_ptr()) };
        return;
    }
    let nb = 192usize;
    let u_ptr = u.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(nb);
        let kb = k1 - k0;
        unsafe {
            dtrsv_upper_raw(level, kb, u_ptr.add(k0 * ldu + k0), ldu, x_ptr.add(k0));
        }
        if k0 > 0 {
            if k0 >= 256 && k0.saturating_mul(kb) >= 393_216 {
                let a_p = SyncConstPtr(unsafe { u_ptr.add(k0 * ldu) });
                let x_src = SyncConstPtr(unsafe { x_ptr.add(k0) });
                let y_dst = SyncMutPtr(x_ptr);
                let chunk = (k0.div_ceil(pool.num_threads())).max(64);
                pool.parallel_for_chunks(k0, chunk, |i0, i1| unsafe {
                    dgemv_n_sub_raw(
                        level,
                        i1 - i0,
                        kb,
                        a_p.ptr().add(i0),
                        ldu,
                        x_src.ptr(),
                        y_dst.ptr().add(i0),
                    );
                });
            } else {
                unsafe {
                    dgemv_n_sub_raw(level, k0, kb, u_ptr.add(k0 * ldu), ldu, x_ptr.add(k0), x_ptr);
                }
            }
        }
        k1 = k0;
    }
}

/// Solves `L * x = x` in-place where `L` is `n x n` unit lower triangular col-major.
pub fn dtrsv_lower_unit(n: usize, l: &[f64], ldl: usize, x: &mut [f64]) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    unsafe {
        dtrsv_lower_unit_raw(active_simd_level(), n, l.as_ptr(), ldl, x.as_mut_ptr());
    }
}

unsafe fn dtrsv_lower_unit_raw(level: SimdLevel, n: usize, l: *const f64, ldl: usize, x: *mut f64) {
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSV_NB).min(n);
        for j in k0..k1 {
            let xj = unsafe { *x.add(j) };
            if xj != 0.0 && j + 1 < k1 {
                unsafe {
                    axpy_sub_f64(
                        level,
                        k1 - (j + 1),
                        xj,
                        l.add(j * ldl + j + 1),
                        x.add(j + 1),
                    );
                }
            }
        }
        if k1 < n {
            unsafe {
                dgemv_n_sub_raw(
                    level,
                    n - k1,
                    k1 - k0,
                    l.add(k0 * ldl + k1),
                    ldl,
                    x.add(k0),
                    x.add(k1),
                );
            }
        }
        k0 = k1;
    }
}

/// Solves `U * x = x` in-place where `U` is `n x n` upper triangular col-major.
pub fn dtrsv_upper(n: usize, u: &[f64], ldu: usize, x: &mut [f64]) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    unsafe {
        dtrsv_upper_raw(active_simd_level(), n, u.as_ptr(), ldu, x.as_mut_ptr());
    }
}

unsafe fn dtrsv_upper_raw(level: SimdLevel, n: usize, u: *const f64, ldu: usize, x: *mut f64) {
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSV_NB);
        for j in (k0..k1).rev() {
            unsafe {
                let diag = *u.add(j * ldu + j);
                let xj = *x.add(j) / diag;
                *x.add(j) = xj;
                if xj != 0.0 && j > k0 {
                    axpy_sub_f64(level, j - k0, xj, u.add(j * ldu + k0), x.add(k0));
                }
            }
        }
        if k0 > 0 {
            unsafe {
                dgemv_n_sub_raw(level, k0, k1 - k0, u.add(k0 * ldu), ldu, x.add(k0), x);
            }
        }
        k1 = k0;
    }
}

/// Solves `L^T * x = x` in-place where `L` is `n x n` unit lower triangular col-major.
pub fn dtrsv_lower_unit_t(n: usize, l: &[f64], ldl: usize, x: &mut [f64]) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    let level = active_simd_level();
    let l_ptr = l.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSV_NB);
        for j in (k0..k1).rev() {
            if j + 1 < k1 {
                unsafe {
                    *x_ptr.add(j) -=
                        dot_f64(level, k1 - (j + 1), l_ptr.add(j * ldl + j + 1), x_ptr.add(j + 1));
                }
            }
        }
        if k0 > 0 {
            unsafe {
                dgemv_t_sub_raw(level, k1 - k0, k0, l_ptr.add(k0), ldl, x_ptr.add(k0), x_ptr);
            }
        }
        k1 = k0;
    }
}

/// Solves `U^T * x = x` in-place where `U` is `n x n` upper triangular col-major.
pub fn dtrsv_upper_t(n: usize, u: &[f64], ldu: usize, x: &mut [f64]) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSV_NB).min(n);
        for j in k0..k1 {
            unsafe {
                let mut sum = *x_ptr.add(j);
                if j > k0 {
                    sum -= dot_f64(level, j - k0, u_ptr.add(j * ldu + k0), x_ptr.add(k0));
                }
                *x_ptr.add(j) = sum / *u_ptr.add(j * ldu + j);
            }
        }
        if k1 < n {
            unsafe {
                dgemv_t_sub_raw(
                    level,
                    k1 - k0,
                    n - k1,
                    u_ptr.add(k1 * ldu + k0),
                    ldu,
                    x_ptr.add(k0),
                    x_ptr.add(k1),
                );
            }
        }
        k0 = k1;
    }
}

// ============================================================================
// Public FP64 Blocked AVX-512 TRSM
// ============================================================================

/// Solves `L * X = B` in-place (`B <- L^{-1} * B`), where `L` is `m x m` unit lower triangular
/// col-major (stride `ldl`) and `B` is `m x n` col-major (stride `ldb`).
pub fn dtrsm_left_lower_unit(m: usize, n: usize, l: &[f64], ldl: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldl >= m && ldb >= m);
    assert!(l.len() >= required_col_major_len(m, m, ldl));
    assert!(b.len() >= required_col_major_len(m, n, ldb));
    unsafe {
        dtrsm_left_lower_unit_raw(
            active_simd_level(),
            m,
            n,
            l.as_ptr(),
            ldl,
            b.as_mut_ptr(),
            ldb,
        );
    }
}

unsafe fn dtrsm_left_lower_unit_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    l: *const f64,
    ldl: usize,
    b: *mut f64,
    ldb: usize,
) {
    let mut k0 = 0usize;
    while k0 < m {
        let k1 = (k0 + TRSM_NB).min(m);
        let kb = k1 - k0;

        #[cfg(target_arch = "x86_64")]
        if level == SimdLevel::Avx512 && n >= 4 {
            unsafe {
                simd_f64::trsm_left_lower_unit_blk16_avx512(
                    kb,
                    n,
                    l.add(k0 * ldl + k0),
                    ldl,
                    b.add(k0),
                    ldb,
                );
            }
        } else {
            for j in 0..n {
                let bj = unsafe { b.add(j * ldb + k0) };
                for p in 0..kb {
                    let bp = unsafe { *bj.add(p) };
                    if bp != 0.0 && p + 1 < kb {
                        unsafe {
                            axpy_sub_f64(
                                level,
                                kb - (p + 1),
                                bp,
                                l.add((k0 + p) * ldl + k0 + p + 1),
                                bj.add(p + 1),
                            );
                        }
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for j in 0..n {
                let bj = unsafe { b.add(j * ldb + k0) };
                for p in 0..kb {
                    let bp = unsafe { *bj.add(p) };
                    if bp != 0.0 && p + 1 < kb {
                        unsafe {
                            axpy_sub_f64(
                                level,
                                kb - (p + 1),
                                bp,
                                l.add((k0 + p) * ldl + k0 + p + 1),
                                bj.add(p + 1),
                            );
                        }
                    }
                }
            }
        }

        // Trailing BLAS-3 update: B[k1..m, 0..n] -= L[k1..m, k0..k1] * B[k0..k1, 0..n]
        if k1 < m {
            unsafe {
                dgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    m - k1,
                    n,
                    kb,
                    l.add(k0 * ldl + k1),
                    ldl,
                    b.add(k0),
                    ldb,
                    b.add(k1),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

/// Parallel `L * X = B` (`B <- L^{-1} * B`) across disjoint column slabs via [`DagPool`].
pub fn dtrsm_left_lower_unit_par(
    m: usize,
    n: usize,
    l: &[f64],
    ldl: usize,
    b: &mut [f64],
    ldb: usize,
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldl >= m
            && ldb >= m
            && l.len() >= required_col_major_len(m, m, ldl)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    if pool.num_threads() <= 1 || n < 64 || m.saturating_mul(m).saturating_mul(n) < 262_144 {
        dtrsm_left_lower_unit(m, n, l, ldl, b, ldb);
        return;
    }
    let level = active_simd_level();
    let l_p = SyncConstPtr(l.as_ptr());
    let b_p = SyncMutPtr(b.as_mut_ptr());
    let chunk = (n / (pool.num_threads() * 2).max(1))
        .clamp(24, 128)
        .next_multiple_of(8);
    pool.parallel_for_chunks(n, chunk, |j0, j1| unsafe {
        dtrsm_left_lower_unit_raw(
            level,
            m,
            j1 - j0,
            l_p.ptr(),
            ldl,
            b_p.ptr().add(j0 * ldb),
            ldb,
        );
    });
}

/// Parallel `X * U = B` (`B <- B * U^{-1}`) across disjoint row slabs via [`DagPool`].
pub fn dtrsm_right_upper_par(
    m: usize,
    n: usize,
    u: &[f64],
    ldu: usize,
    b: &mut [f64],
    ldb: usize,
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldu >= n
            && ldb >= m
            && u.len() >= required_col_major_len(n, n, ldu)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    if pool.num_threads() <= 1 || m < 64 || m.saturating_mul(n).saturating_mul(n) < 262_144 {
        dtrsm_right_upper(m, n, u, ldu, b, ldb);
        return;
    }
    let level = active_simd_level();
    let u_p = SyncConstPtr(u.as_ptr());
    let b_p = SyncMutPtr(b.as_mut_ptr());
    let chunk = (m / (pool.num_threads() * 2).max(1)).clamp(48, 192);
    pool.parallel_for_chunks(m, chunk, |i0, i1| unsafe {
        dtrsm_right_upper_raw(level, i1 - i0, n, u_p.ptr(), ldu, b_p.ptr().add(i0), ldb);
    });
}

/// Solves `X * U = B` in-place (`B <- B * U^{-1}`), where `U` is `n x n` upper triangular
/// col-major (stride `ldu`) and `B` is `m x n` col-major (stride `ldb`).
pub fn dtrsm_right_upper(m: usize, n: usize, u: &[f64], ldu: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldu >= n && ldb >= m);
    assert!(u.len() >= required_col_major_len(n, n, ldu));
    assert!(b.len() >= required_col_major_len(m, n, ldb));
    unsafe {
        dtrsm_right_upper_raw(
            active_simd_level(),
            m,
            n,
            u.as_ptr(),
            ldu,
            b.as_mut_ptr(),
            ldb,
        );
    }
}

unsafe fn dtrsm_right_upper_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    u: *const f64,
    ldu: usize,
    b: *mut f64,
    ldb: usize,
) {
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSM_RIGHT_NB).min(n);
        let kb = k1 - k0;

        // The AVX-512 block precomputes reciprocals. Use direct
        // division on extreme diagonals, including subnormal ones.
        #[cfg(target_arch = "x86_64")]
        let fast = level == SimdLevel::Avx512
            && m >= 8
            && (k0..k1).all(|j| {
                let d = unsafe { *u.add(j * ldu + j) };
                d.is_normal() && d.abs() <= 1. / f64::MIN_POSITIVE
            });
        #[cfg(not(target_arch = "x86_64"))]
        let fast = false;
        if fast {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                simd_f64::trsm_right_upper_blk_avx512(
                    m,
                    kb,
                    u.add(k0 * ldu + k0),
                    ldu,
                    b.add(k0 * ldb),
                    ldb,
                );
            }
        } else {
            for j in 0..kb {
                let bj = unsafe { b.add((k0 + j) * ldb) };
                for p in 0..j {
                    let upj = unsafe { *u.add((k0 + j) * ldu + k0 + p) };
                    if upj != 0.0 {
                        unsafe {
                            axpy_sub_f64(level, m, upj, b.add((k0 + p) * ldb), bj);
                        }
                    }
                }
                let diag = unsafe { *u.add((k0 + j) * ldu + k0 + j) };
                let col_slice = unsafe { std::slice::from_raw_parts_mut(bj, m) };
                divide_f64(level, col_slice, diag);
            }
        }

        // Trailing BLAS-3 update: B[0..m, k1..n] -= B[0..m, k0..k1] * U[k0..k1, k1..n]
        if k1 < n {
            unsafe {
                dgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    m,
                    n - k1,
                    kb,
                    b.add(k0 * ldb),
                    ldb,
                    u.add(k1 * ldu + k0),
                    ldu,
                    b.add(k1 * ldb),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

/// Solves `U * X = B` in-place (`B <- U^{-1} * B`), where `U` is `m x m` upper triangular
/// col-major and `B` is `m x n` col-major.
pub fn dtrsm_left_upper(m: usize, n: usize, u: &[f64], ldu: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldu >= m && ldb >= m);
    assert!(u.len() >= required_col_major_len(m, m, ldu));
    assert!(b.len() >= required_col_major_len(m, n, ldb));
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k1 = m;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSM_NB);
        let kb = k1 - k0;
        #[cfg(target_arch = "x86_64")]
        if level == SimdLevel::Avx512 && n >= 4 {
            unsafe {
                simd_f64::trsm_left_upper_blk16_avx512(
                    kb,
                    n,
                    u_ptr.add(k0 * ldu + k0),
                    ldu,
                    b_ptr.add(k0),
                    ldb,
                );
            }
        } else {
            for j in 0..n {
                let bj = unsafe { b_ptr.add(j * ldb + k0) };
                for p in (0..kb).rev() {
                    unsafe {
                        let xp = *bj.add(p) / *u_ptr.add((k0 + p) * ldu + k0 + p);
                        *bj.add(p) = xp;
                        if xp != 0.0 && p > 0 {
                            axpy_sub_f64(level, p, xp, u_ptr.add((k0 + p) * ldu + k0), bj);
                        }
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for j in 0..n {
                let bj = unsafe { b_ptr.add(j * ldb + k0) };
                for p in (0..kb).rev() {
                    unsafe {
                        let xp = *bj.add(p) / *u_ptr.add((k0 + p) * ldu + k0 + p);
                        *bj.add(p) = xp;
                        if xp != 0.0 && p > 0 {
                            axpy_sub_f64(level, p, xp, u_ptr.add((k0 + p) * ldu + k0), bj);
                        }
                    }
                }
            }
        }
        if k0 > 0 {
            unsafe {
                dgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    k0,
                    n,
                    kb,
                    u_ptr.add(k0 * ldu),
                    ldu,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr,
                    ldb,
                );
            }
        }
        k1 = k0;
    }
}

/// Solves `L^T * X = B` in-place (`B <- L^{-T} * B`), where `L` is `m x m` unit lower
/// triangular col-major and `B` is `m x n` col-major.
pub fn dtrsm_left_lower_unit_t(
    m: usize,
    n: usize,
    l: &[f64],
    ldl: usize,
    b: &mut [f64],
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldl >= m && ldb >= m);
    assert!(l.len() >= required_col_major_len(m, m, ldl));
    assert!(b.len() >= required_col_major_len(m, n, ldb));
    let level = active_simd_level();
    let l_ptr = l.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k1 = m;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSM_NB);
        let kb = k1 - k0;
        for j in 0..n {
            let bj = unsafe { b_ptr.add(j * ldb + k0) };
            for p in (0..kb).rev() {
                if p + 1 < kb {
                    unsafe {
                        *bj.add(p) -= dot_f64(
                            level,
                            kb - (p + 1),
                            l_ptr.add((k0 + p) * ldl + k0 + p + 1),
                            bj.add(p + 1),
                        );
                    }
                }
            }
        }
        if k0 > 0 {
            unsafe {
                dgemm_sub_raw(
                    level,
                    GemmLayout::Tn,
                    k0,
                    n,
                    kb,
                    l_ptr.add(k0),
                    ldl,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr,
                    ldb,
                );
            }
        }
        k1 = k0;
    }
}

/// Solves `U^T * X = B` in-place (`B <- U^{-T} * B`), where `U` is `m x m` upper triangular
/// col-major and `B` is `m x n` col-major.
pub fn dtrsm_left_upper_t(m: usize, n: usize, u: &[f64], ldu: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldu >= m && ldb >= m);
    assert!(u.len() >= required_col_major_len(m, m, ldu));
    assert!(b.len() >= required_col_major_len(m, n, ldb));
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < m {
        let k1 = (k0 + TRSM_NB).min(m);
        let kb = k1 - k0;
        for j in 0..n {
            let bj = unsafe { b_ptr.add(j * ldb + k0) };
            for p in 0..kb {
                unsafe {
                    let mut sum = *bj.add(p);
                    if p > 0 {
                        sum -= dot_f64(level, p, u_ptr.add((k0 + p) * ldu + k0), bj);
                    }
                    *bj.add(p) = sum / *u_ptr.add((k0 + p) * ldu + k0 + p);
                }
            }
        }
        if k1 < m {
            unsafe {
                dgemm_sub_raw(
                    level,
                    GemmLayout::Tn,
                    m - k1,
                    n,
                    kb,
                    u_ptr.add(k1 * ldu + k0),
                    ldu,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr.add(k1),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

// ============================================================================
// FP64 Row Swaps & Panel LU with Threshold Pivoting + Delayed Pivots
// ============================================================================

#[inline]
unsafe fn apply_row_swaps_raw_f64(ptr: *mut f64, ld: usize, n_cols: usize, pivs: &[usize]) {
    let mut j = 0usize;
    while j + 4 <= n_cols {
        let c0 = unsafe { ptr.add(j * ld) };
        let c1 = unsafe { ptr.add((j + 1) * ld) };
        let c2 = unsafe { ptr.add((j + 2) * ld) };
        let c3 = unsafe { ptr.add((j + 3) * ld) };
        for (i, &p) in pivs.iter().enumerate() {
            if p != i {
                unsafe {
                    std::ptr::swap(c0.add(i), c0.add(p));
                    std::ptr::swap(c1.add(i), c1.add(p));
                    std::ptr::swap(c2.add(i), c2.add(p));
                    std::ptr::swap(c3.add(i), c3.add(p));
                }
            }
        }
        j += 4;
    }
    while j < n_cols {
        let cj = unsafe { ptr.add(j * ld) };
        for (i, &p) in pivs.iter().enumerate() {
            if p != i {
                unsafe {
                    std::ptr::swap(cj.add(i), cj.add(p));
                }
            }
        }
        j += 1;
    }
}

/// Factors up to `jb` columns of a column-major panel `panel` (`m_rem x jb`, stride `ld`)
/// with threshold partial pivoting restricted to fully-summed rows `0..k_fs_rows` while checking
/// the threshold `|piv| >= pivot_tol * max_{i in j..m_rem} |col[i]|` against the FULL column.
///
/// Uses left-looking updates into a thread-local scratch column BEFORE committing each column:
/// - If column `j` fails the threshold test (or `max_fs <= small_pivot_tol`) and `allow_delay` is
///   `true`, returns `k_panel = j` immediately WITHOUT modifying columns `j..jb`.
/// - All accepted columns `0..k_panel` contain exact `L11/U11` and `L21` with all row swaps
///   `piv_out[0..k_panel]` already applied to columns `0..k_panel`.
/// - Columns `k_panel..jb` are untouched so the caller can uniformly apply `piv_out[0..k_panel]`,
///   `dtrsm_left_lower_unit`, and `dgemm_sub` to all remaining columns `[k + k_panel .. n_f)`.
pub fn factor_panel_stop_on_delay(
    panel: &mut [f64],
    ld: usize,
    m_rem: usize,
    k_fs_rows: usize,
    jb: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    allow_delay: bool,
    piv_out: &mut [usize],
    tiny_pivots: &mut usize,
) -> usize {
    if jb == 0 || m_rem == 0 || k_fs_rows == 0 {
        return 0;
    }
    assert!(ld >= m_rem);
    assert!(k_fs_rows <= m_rem);
    assert!(jb <= k_fs_rows);
    assert!(piv_out.len() >= jb);
    let req_panel = required_col_major_len(m_rem, jb, ld);
    assert!(panel.len() >= req_panel);

    let level = active_simd_level();
    let ptr = panel.as_mut_ptr();

    TL_COL_F64.with(|cell| {
        let mut col_buf = cell.borrow_mut();
        if col_buf.len() < m_rem {
            col_buf.resize(m_rem, 0.0);
        }
        let col = &mut col_buf[..m_rem];

        for j in 0..jb {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr.add(j * ld), col.as_mut_ptr(), m_rem);
            }
            for s in 0..j {
                let p = piv_out[s];
                if p != s {
                    col.swap(s, p);
                }
            }
            if j > 0 {
                unsafe {
                    let col_p = col.as_mut_ptr();
                    dtrsv_lower_unit_raw(level, j, ptr, ld, col_p);
                    dgemv_n_sub_raw(
                        level,
                        m_rem - j,
                        j,
                        ptr.add(j),
                        ld,
                        col_p,
                        col_p.add(j),
                    );
                }
            }

            let (p_rel, max_fs) = argmax_abs_f64(level, &col[j..k_fs_rows]);
            let p_best = j + p_rel;
            let max_upd = if k_fs_rows < m_rem {
                max_abs_f64(level, &col[k_fs_rows..m_rem])
            } else {
                0.0
            };
            let col_max = if !max_fs.is_finite() || !max_upd.is_finite() {
                f64::NAN
            } else {
                max_fs.max(max_upd)
            };

            let diag_abs = col[j].abs();
            let chosen_p = if col_max.is_finite()
                && diag_abs >= pivot_tol * col_max
                && diag_abs > small_pivot_tol
            {
                j
            } else if col_max.is_finite()
                && max_fs >= pivot_tol * col_max
                && max_fs > small_pivot_tol
            {
                p_best
            } else if allow_delay {
                return j;
            } else {
                let p = p_best;
                let v = col[p];
                if !v.is_finite() || v.abs() <= small_pivot_tol {
                    let eps = if small_pivot_tol > 0.0 {
                        small_pivot_tol
                    } else {
                        1e-13
                    };
                    col[p] = if v.is_sign_negative() && v.is_finite() {
                        -eps
                    } else {
                        eps
                    };
                    *tiny_pivots += 1;
                }
                p
            };

            unsafe {
                std::ptr::copy_nonoverlapping(col.as_ptr(), ptr.add(j * ld), m_rem);
            }
            piv_out[j] = chosen_p;
            if chosen_p != j {
                for c in 0..=j {
                    unsafe {
                        let cp = ptr.add(c * ld);
                        std::ptr::swap(cp.add(j), cp.add(chosen_p));
                    }
                }
            }
            let piv = unsafe { *ptr.add(j * ld + j) };
            if j + 1 < m_rem {
                let tail = unsafe {
                    std::slice::from_raw_parts_mut(ptr.add(j * ld + j + 1), m_rem - (j + 1))
                };
                divide_f64(level, tail, piv);
            }
        }
        jb
    })
}

/// Internal raw-pointer left-looking panel LU that swaps any delayed column directly with the
/// last active column (`*active_end - 1`) inside the panel instead of aborting and flushing a
/// low-rank update across the entire trailing front.
///
/// Swaps the full column `0..m_f` (including already-computed `U12` entries in rows `0..k`) and
/// `col_perm`, decrements `*active_end`, and retries position `j` with the newly swapped-in
/// candidate column.
///
/// # Safety
/// - `front_ptr` must be valid for column-major `(n_f - 1) * ld + m_f` elements (`*active_end <= n_f`).
/// - Columns `[k..*active_end)` must all have identical update history through row/col `k`.
unsafe fn factor_panel_delay_swap_raw_f64(
    level: SimdLevel,
    front_ptr: *mut f64,
    ld: usize,
    m_f: usize,
    k: usize,
    k_f: usize,
    active_end: &mut usize,
    target_jb: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    allow_delay: bool,
    col_perm: &mut [usize],
    piv_out: &mut [usize],
    tiny_pivots: &mut usize,
) -> usize {
    let m_rem = m_f - k;
    let k_fs_rows = k_f - k;
    if target_jb == 0 || m_rem == 0 || k_fs_rows == 0 || k >= *active_end {
        return 0;
    }
    let panel_ptr = unsafe { front_ptr.add(k * ld + k) };

    TL_COL_F64.with(|cell| {
        let mut col_buf = cell.borrow_mut();
        if col_buf.len() < m_rem {
            col_buf.resize(m_rem, 0.0);
        }
        let col = &mut col_buf[..m_rem];

        let mut j = 0usize;
        while j < target_jb && k + j < *active_end {
            unsafe {
                std::ptr::copy_nonoverlapping(panel_ptr.add(j * ld), col.as_mut_ptr(), m_rem);
            }
            for s in 0..j {
                let p = piv_out[s];
                if p != s {
                    col.swap(s, p);
                }
            }
            if j > 0 {
                unsafe {
                    let col_p = col.as_mut_ptr();
                    dtrsv_lower_unit_raw(level, j, panel_ptr, ld, col_p);
                    dgemv_n_sub_raw(
                        level,
                        m_rem - j,
                        j,
                        panel_ptr.add(j),
                        ld,
                        col_p,
                        col_p.add(j),
                    );
                }
            }

            let (p_rel, max_fs) = argmax_abs_f64(level, &col[j..k_fs_rows]);
            let p_best = j + p_rel;
            let max_upd = if k_fs_rows < m_rem {
                max_abs_f64(level, &col[k_fs_rows..m_rem])
            } else {
                0.0
            };
            let col_max = if !max_fs.is_finite() || !max_upd.is_finite() {
                f64::NAN
            } else {
                max_fs.max(max_upd)
            };

            let diag_abs = col[j].abs();
            let chosen_p = if col_max.is_finite()
                && diag_abs >= pivot_tol * col_max
                && diag_abs > small_pivot_tol
            {
                j
            } else if col_max.is_finite()
                && max_fs >= pivot_tol * col_max
                && max_fs > small_pivot_tol
            {
                p_best
            } else if allow_delay {
                let col_idx = k + j;
                let last = *active_end - 1;
                if col_idx != last {
                    unsafe {
                        std::ptr::swap_nonoverlapping(
                            front_ptr.add(col_idx * ld),
                            front_ptr.add(last * ld),
                            m_f,
                        );
                    }
                    col_perm.swap(col_idx, last);
                }
                *active_end -= 1;
                continue;
            } else {
                let p = p_best;
                let v = col[p];
                if !v.is_finite() || v.abs() <= small_pivot_tol {
                    let eps = if small_pivot_tol > 0.0 {
                        small_pivot_tol
                    } else {
                        1e-13
                    };
                    col[p] = if v.is_sign_negative() && v.is_finite() {
                        -eps
                    } else {
                        eps
                    };
                    *tiny_pivots += 1;
                }
                p
            };

            unsafe {
                std::ptr::copy_nonoverlapping(col.as_ptr(), panel_ptr.add(j * ld), m_rem);
            }
            piv_out[j] = chosen_p;
            if chosen_p != j {
                for c in 0..=j {
                    unsafe {
                        let cp = panel_ptr.add(c * ld);
                        std::ptr::swap(cp.add(j), cp.add(chosen_p));
                    }
                }
            }
            let piv = unsafe { *panel_ptr.add(j * ld + j) };
            if j + 1 < m_rem {
                let tail = unsafe {
                    std::slice::from_raw_parts_mut(panel_ptr.add(j * ld + j + 1), m_rem - (j + 1))
                };
                divide_f64(level, tail, piv);
            }
            j += 1;
        }
        j
    })
}

/// Full blocked partial LU factorization of an `m_f x n_f` column-major frontal matrix `front`
/// (stride `ld >= m_f`) with `k_f` fully-summed rows and columns (`k_f <= m_f`, `k_f <= n_f`).
///
/// Postcondition (returning `k_elim <= k_f`):
/// - `row_perm[0..m_f]` and `col_perm[0..n_f]` are permuted in-place by every row/col swap.
/// - `delayed_cols` is populated with `col_perm[k_elim..k_f]` (the delayed fully-summed cols).
/// - `front[0..k_elim, 0..k_elim]` holds `L11` (unit lower) + `U11` (upper).
/// - `front[k_elim..m_f, 0..k_elim]` holds `L21`.
/// - `front[0..k_elim, k_elim..n_f]` holds `U12`.
/// - `front[k_elim..m_f, k_elim..n_f]` holds the Schur complement `S22 = F22 - L21 * U12`
///   (with delayed rows `[k_elim..k_f)` and delayed columns `[k_elim..k_f)` placed first).
/// - Satisfies exact identity `P * F_orig * Q == [[L11, 0], [L21, I]] * [[U11, U12], [0, S22]]`.
pub fn factor_front_panel_threshold(
    front: &mut [f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
) -> usize {
    let mut tiny = 0usize;
    factor_front_panel_threshold_with_stats(
        front,
        ld,
        m_f,
        n_f,
        k_f,
        pivot_tol,
        small_pivot_tol,
        row_perm,
        col_perm,
        delayed_cols,
        &mut tiny,
    )
}

/// Same as [`factor_front_panel_threshold`] and additionally reports `tiny_pivots` count.
pub fn factor_front_panel_threshold_with_stats(
    front: &mut [f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
    tiny_pivots: &mut usize,
) -> usize {
    factor_front_panel_threshold_par_with(
        front,
        ld,
        m_f,
        n_f,
        k_f,
        pivot_tol,
        small_pivot_tol,
        row_perm,
        col_perm,
        delayed_cols,
        tiny_pivots,
        1,
        |count, f| {
            for i in 0..count {
                f(i);
            }
        },
    )
}

/// Multi-threaded [`factor_front_panel_threshold`] using [`DagPool`] for large trailing Schur updates.
pub fn factor_front_panel_threshold_par(
    front: &mut [f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
    tiny_pivots: &mut usize,
    pool: &DagPool,
) -> usize {
    factor_front_panel_threshold_par_with(
        front,
        ld,
        m_f,
        n_f,
        k_f,
        pivot_tol,
        small_pivot_tol,
        row_perm,
        col_perm,
        delayed_cols,
        tiny_pivots,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    )
}

/// Parallel-capable blocked partial LU of an `m_f x n_f` frontal matrix using `dgemm_sub_par_with`
/// on large trailing Schur updates.
pub(crate) fn factor_front_panel_threshold_par_with<P>(
    front: &mut [f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f64,
    small_pivot_tol: f64,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
    tiny_pivots: &mut usize,
    num_threads: usize,
    par_for: P,
) -> usize
where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    delayed_cols.clear();
    if k_f == 0 || m_f == 0 || n_f == 0 {
        return 0;
    }
    assert!(ld >= m_f);
    assert!(k_f <= m_f && k_f <= n_f);
    let needed = required_col_major_len(m_f, n_f, ld);
    assert!(front.len() >= needed);
    assert!(row_perm.len() >= m_f);
    assert!(col_perm.len() >= n_f);

    let level = active_simd_level();
    let allow_delay = k_f < m_f;
    let mut k = 0usize;
    let mut active_end = k_f;
    let ptr = front.as_mut_ptr();

    TL_PIV.with(|piv_cell| {
        TL_MACRO_PIV.with(|macro_piv_cell| {
            let mut piv_buf = piv_cell.borrow_mut();
            if piv_buf.len() < PANEL_NB {
                piv_buf.resize(PANEL_NB, 0);
            }
            let mut macro_piv_buf = macro_piv_cell.borrow_mut();
            if macro_piv_buf.len() < MACRO_NB_F64 {
                macro_piv_buf.resize(MACRO_NB_F64, 0);
            }

            while k < active_end {
                let macro_cols = (active_end - k).min(MACRO_NB_F64);
                let use_macro = macro_cols > PANEL_NB
                    && (n_f - (k + macro_cols)) >= 64
                    && (m_f - (k + macro_cols)) >= 64;

                if use_macro {
                    let k_macro = k;
                    let orig_macro_end = k_macro + macro_cols;
                    let mut macro_end = orig_macro_end;
                    let mut k_sub = k_macro;
                    let mut any_macro_swap = false;

                    while k_sub < macro_end {
                        let jb = (macro_end - k_sub).min(PANEL_NB);
                        let k_panel = unsafe {
                            factor_panel_delay_swap_raw_f64(
                                level,
                                ptr,
                                ld,
                                m_f,
                                k_sub,
                                k_f,
                                &mut macro_end,
                                jb,
                                pivot_tol,
                                small_pivot_tol,
                                allow_delay,
                                col_perm,
                                &mut piv_buf[..jb],
                                tiny_pivots,
                            )
                        };

                        if k_panel > 0 {
                            let pivs = &piv_buf[..k_panel];
                            let k_in = k_sub - k_macro;
                            let mut any_inner_swap = false;
                            for (i, &p) in pivs.iter().enumerate() {
                                macro_piv_buf[k_in + i] = k_in + p;
                                if p != i {
                                    row_perm.swap(k_sub + i, k_sub + p);
                                    any_inner_swap = true;
                                    any_macro_swap = true;
                                }
                            }
                            if k_in > 0 && any_inner_swap {
                                unsafe {
                                    apply_row_swaps_raw_f64(
                                        ptr.add(k_macro * ld + k_sub),
                                        ld,
                                        k_in,
                                        pivs,
                                    );
                                }
                            }
                            let inner_trail_cols = orig_macro_end - (k_sub + k_panel);
                            if inner_trail_cols > 0 {
                                unsafe {
                                    let right_ptr = ptr.add((k_sub + k_panel) * ld + k_sub);
                                    let l11_ptr = ptr.add(k_sub * ld + k_sub);
                                    if any_inner_swap {
                                        apply_row_swaps_raw_f64(
                                            right_ptr,
                                            ld,
                                            inner_trail_cols,
                                            pivs,
                                        );
                                    }
                                    dtrsm_left_lower_unit_raw(
                                        level,
                                        k_panel,
                                        inner_trail_cols,
                                        l11_ptr,
                                        ld,
                                        right_ptr,
                                        ld,
                                    );
                                    let inner_trail_rows = m_f - (k_sub + k_panel);
                                    if inner_trail_rows > 0 {
                                        let l21_ptr = ptr.add(k_sub * ld + k_sub + k_panel);
                                        let f22_ptr =
                                            ptr.add((k_sub + k_panel) * ld + k_sub + k_panel);
                                        let work = inner_trail_rows
                                            .saturating_mul(inner_trail_cols)
                                            .saturating_mul(k_panel);
                                        if num_threads > 1 && work >= 262_144 {
                                            dgemm_sub_par_with_raw(
                                                level,
                                                GemmLayout::Nn,
                                                inner_trail_rows,
                                                inner_trail_cols,
                                                k_panel,
                                                l21_ptr,
                                                ld,
                                                right_ptr,
                                                ld,
                                                f22_ptr,
                                                ld,
                                                num_threads,
                                                &par_for,
                                            );
                                        } else {
                                            dgemm_sub_raw(
                                                level,
                                                GemmLayout::Nn,
                                                inner_trail_rows,
                                                inner_trail_cols,
                                                k_panel,
                                                l21_ptr,
                                                ld,
                                                right_ptr,
                                                ld,
                                                f22_ptr,
                                                ld,
                                            );
                                        }
                                    }
                                }
                            }
                            k_sub += k_panel;
                        }
                    }

                    debug_assert_eq!(k_sub, macro_end);
                    let k_macro_elim = macro_end - k_macro;
                    if k_macro_elim > 0 {
                        let mpivs = &macro_piv_buf[..k_macro_elim];
                        if k_macro > 0 && any_macro_swap {
                            if num_threads > 1 && k_macro >= 128 {
                                let left_s = SyncMutPtr(unsafe { ptr.add(k_macro) });
                                let chunk = (k_macro / (num_threads * 2).max(1)).clamp(32, 128);
                                let n_chunks = k_macro.div_ceil(chunk);
                                par_for(n_chunks, &|ci| {
                                    let j0 = ci * chunk;
                                    let j1 = (j0 + chunk).min(k_macro);
                                    unsafe {
                                        apply_row_swaps_raw_f64(
                                            left_s.ptr().add(j0 * ld),
                                            ld,
                                            j1 - j0,
                                            mpivs,
                                        );
                                    }
                                });
                            } else {
                                unsafe {
                                    apply_row_swaps_raw_f64(ptr.add(k_macro), ld, k_macro, mpivs);
                                }
                            }
                        }

                        let trail_cols = n_f - orig_macro_end;
                        if trail_cols > 0 {
                            unsafe {
                                let right_ptr = ptr.add(orig_macro_end * ld + k_macro);
                                let l11_ptr = ptr.add(k_macro * ld + k_macro);

                                if num_threads > 1
                                    && trail_cols >= 64
                                    && k_macro_elim.saturating_mul(trail_cols) >= 4096
                                {
                                    let l11_s = SyncConstPtr(l11_ptr);
                                    let right_s = SyncMutPtr(right_ptr);
                                    let chunk = (trail_cols / (num_threads * 2).max(1))
                                        .clamp(24, 128)
                                        .next_multiple_of(8);
                                    let n_chunks = trail_cols.div_ceil(chunk);
                                    par_for(n_chunks, &|ci| {
                                        let j0 = ci * chunk;
                                        let j1 = (j0 + chunk).min(trail_cols);
                                        let cj = right_s.ptr().add(j0 * ld);
                                        if any_macro_swap {
                                            apply_row_swaps_raw_f64(cj, ld, j1 - j0, mpivs);
                                        }
                                        dtrsm_left_lower_unit_raw(
                                            level,
                                            k_macro_elim,
                                            j1 - j0,
                                            l11_s.ptr(),
                                            ld,
                                            cj,
                                            ld,
                                        );
                                    });
                                } else {
                                    if any_macro_swap {
                                        apply_row_swaps_raw_f64(right_ptr, ld, trail_cols, mpivs);
                                    }
                                    dtrsm_left_lower_unit_raw(
                                        level,
                                        k_macro_elim,
                                        trail_cols,
                                        l11_ptr,
                                        ld,
                                        right_ptr,
                                        ld,
                                    );
                                }

                                let trail_rows = m_f - macro_end;
                                if trail_rows > 0 {
                                    let l21_ptr = ptr.add(k_macro * ld + macro_end);
                                    let f22_ptr = ptr.add(orig_macro_end * ld + macro_end);
                                    let work = trail_rows
                                        .saturating_mul(trail_cols)
                                        .saturating_mul(k_macro_elim);
                                    if num_threads > 1 && work >= 262_144 {
                                        dgemm_sub_par_with_raw(
                                            level,
                                            GemmLayout::Nn,
                                            trail_rows,
                                            trail_cols,
                                            k_macro_elim,
                                            l21_ptr,
                                            ld,
                                            right_ptr,
                                            ld,
                                            f22_ptr,
                                            ld,
                                            num_threads,
                                            &par_for,
                                        );
                                    } else {
                                        dgemm_sub_raw(
                                            level,
                                            GemmLayout::Nn,
                                            trail_rows,
                                            trail_cols,
                                            k_macro_elim,
                                            l21_ptr,
                                            ld,
                                            right_ptr,
                                            ld,
                                            f22_ptr,
                                            ld,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Move any columns delayed inside the macro-panel to the back of `active_end`.
                    let n_del_macro = orig_macro_end - macro_end;
                    if n_del_macro > 0 {
                        let n_move = n_del_macro.min(active_end - orig_macro_end);
                        for i in 0..n_move {
                            let c_src = macro_end + i;
                            let c_dst = active_end - 1 - i;
                            unsafe {
                                std::ptr::swap_nonoverlapping(
                                    ptr.add(c_src * ld),
                                    ptr.add(c_dst * ld),
                                    m_f,
                                );
                            }
                            col_perm.swap(c_src, c_dst);
                        }
                        active_end -= n_del_macro;
                    }
                    k = macro_end;
                    continue;
                }

                let jb = (active_end - k).min(PANEL_NB);
                let k_panel = unsafe {
                    factor_panel_delay_swap_raw_f64(
                        level,
                        ptr,
                        ld,
                        m_f,
                        k,
                        k_f,
                        &mut active_end,
                        jb,
                        pivot_tol,
                        small_pivot_tol,
                        allow_delay,
                        col_perm,
                        &mut piv_buf[..jb],
                        tiny_pivots,
                    )
                };

                if k_panel > 0 {
                    let pivs = &piv_buf[..k_panel];
                    let mut any_swap = false;
                    for (i, &p) in pivs.iter().enumerate() {
                        if p != i {
                            row_perm.swap(k + i, k + p);
                            any_swap = true;
                        }
                    }
                    if k > 0 && any_swap {
                        if num_threads > 1 && k >= 128 {
                            let left_s = SyncMutPtr(unsafe { ptr.add(k) });
                            let chunk = (k / (num_threads * 2).max(1)).clamp(32, 128);
                            let n_chunks = k.div_ceil(chunk);
                            par_for(n_chunks, &|ci| {
                                let j0 = ci * chunk;
                                let j1 = (j0 + chunk).min(k);
                                unsafe {
                                    apply_row_swaps_raw_f64(
                                        left_s.ptr().add(j0 * ld),
                                        ld,
                                        j1 - j0,
                                        pivs,
                                    );
                                }
                            });
                        } else {
                            unsafe {
                                apply_row_swaps_raw_f64(ptr.add(k), ld, k, pivs);
                            }
                        }
                    }
                    let trail_cols = n_f - (k + k_panel);
                    if trail_cols > 0 {
                        unsafe {
                            let right_ptr = ptr.add((k + k_panel) * ld + k);
                            let l11_ptr = ptr.add(k * ld + k);

                            // Fused parallel row-swap + U12 = L11^{-1} * F12 over disjoint column slabs!
                            if num_threads > 1
                                && trail_cols >= 64
                                && k_panel.saturating_mul(trail_cols) >= 4096
                            {
                                let l11_s = SyncConstPtr(l11_ptr);
                                let right_s = SyncMutPtr(right_ptr);
                                let chunk = (trail_cols / (num_threads * 2).max(1))
                                    .clamp(24, 128)
                                    .next_multiple_of(8);
                                let n_chunks = trail_cols.div_ceil(chunk);
                                par_for(n_chunks, &|ci| {
                                    let j0 = ci * chunk;
                                    let j1 = (j0 + chunk).min(trail_cols);
                                    let cj = right_s.ptr().add(j0 * ld);
                                    if any_swap {
                                        apply_row_swaps_raw_f64(cj, ld, j1 - j0, pivs);
                                    }
                                    dtrsm_left_lower_unit_raw(
                                        level,
                                        k_panel,
                                        j1 - j0,
                                        l11_s.ptr(),
                                        ld,
                                        cj,
                                        ld,
                                    );
                                });
                            } else {
                                if any_swap {
                                    apply_row_swaps_raw_f64(right_ptr, ld, trail_cols, pivs);
                                }
                                dtrsm_left_lower_unit_raw(
                                    level,
                                    k_panel,
                                    trail_cols,
                                    l11_ptr,
                                    ld,
                                    right_ptr,
                                    ld,
                                );
                            }

                            // F22 -= L21 * U12
                            let trail_rows = m_f - (k + k_panel);
                            if trail_rows > 0 {
                                let l21_ptr = ptr.add(k * ld + k + k_panel);
                                let u12_ptr = right_ptr;
                                let f22_ptr = ptr.add((k + k_panel) * ld + k + k_panel);
                                let work = trail_rows
                                    .saturating_mul(trail_cols)
                                    .saturating_mul(k_panel);
                                if num_threads > 1 && work >= 262_144 {
                                    dgemm_sub_par_with_raw(
                                        level,
                                        GemmLayout::Nn,
                                        trail_rows,
                                        trail_cols,
                                        k_panel,
                                        l21_ptr,
                                        ld,
                                        u12_ptr,
                                        ld,
                                        f22_ptr,
                                        ld,
                                        num_threads,
                                        &par_for,
                                    );
                                } else {
                                    dgemm_sub_raw(
                                        level,
                                        GemmLayout::Nn,
                                        trail_rows,
                                        trail_cols,
                                        k_panel,
                                        l21_ptr,
                                        ld,
                                        u12_ptr,
                                        ld,
                                        f22_ptr,
                                        ld,
                                    );
                                }
                            }
                        }
                    }
                    k += k_panel;
                }
            }
        });
    });

    delayed_cols.extend_from_slice(&col_perm[k..k_f]);
    k
}

// ============================================================================
// Public FP32 GEMV, TRSV, TRSM & Panel LU (for fp32.rs)
// ============================================================================

/// Computes `y[0..m] -= A[0..m, 0..n] * x[0..n]` in `f32`.
pub fn sgemv_n_sub(m: usize, n: usize, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    let req_a = required_col_major_len(m, n, lda);
    assert!(lda >= m && x.len() >= n && y.len() >= m && a.len() >= req_a);
    unsafe {
        sgemv_n_sub_raw(
            active_simd_level(),
            m,
            n,
            a.as_ptr(),
            lda,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

/// Parallel `y[0..m] -= A[0..m, 0..n] * x[0..n]` in `f32` via [`DagPool`].
///
/// Uses disjoint row slabs for tall matrices (`m >= n`) and contiguous column slabs with a tiny
/// thread-local reduction for wide matrices (`n > m`, such as multifrontal `U12` blocks).
pub fn sgemv_n_sub_par(
    m: usize,
    n: usize,
    a: &[f32],
    lda: usize,
    x: &[f32],
    y: &mut [f32],
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    let req_a = required_col_major_len(m, n, lda);
    assert!(lda >= m && x.len() >= n && y.len() >= m && a.len() >= req_a);
    let level = active_simd_level();
    let work = m.saturating_mul(n);
    let nt = pool.num_threads();
    if nt <= 1 || work < 524_288 {
        unsafe {
            sgemv_n_sub_raw(level, m, n, a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr());
        }
        return;
    }
    if n > m && n >= 256 && m <= 2048 {
        let n_chunks = nt.min(n / 64).max(1);
        if n_chunks > 1 {
            let mut acc = vec![0.0_f32; n_chunks * m];
            let a_p = SyncConstPtr(a.as_ptr());
            let x_p = SyncConstPtr(x.as_ptr());
            let acc_p = SyncMutPtr(acc.as_mut_ptr());
            pool.parallel_for_chunks(n_chunks, 1, |c0, c1| {
                for c in c0..c1 {
                    let (j0, j1) = crate::parallel::split_range(c, n, n_chunks);
                    if j1 > j0 {
                        unsafe {
                            sgemv_n_sub_raw(
                                level,
                                m,
                                j1 - j0,
                                a_p.ptr().add(j0 * lda),
                                lda,
                                x_p.ptr().add(j0),
                                acc_p.ptr().add(c * m),
                            );
                        }
                    }
                }
            });
            for c in 0..n_chunks {
                let src = &acc[c * m..(c + 1) * m];
                for i in 0..m {
                    y[i] += src[i];
                }
            }
            return;
        }
    }
    if m < 256 {
        unsafe {
            sgemv_n_sub_raw(level, m, n, a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr());
        }
        return;
    }
    let a_p = SyncConstPtr(a.as_ptr());
    let x_p = SyncConstPtr(x.as_ptr());
    let y_p = SyncMutPtr(y.as_mut_ptr());
    let chunk = (m.div_ceil(nt)).max(64);
    pool.parallel_for_chunks(m, chunk, |i0, i1| unsafe {
        sgemv_n_sub_raw(level, i1 - i0, n, a_p.ptr().add(i0), lda, x_p.ptr(), y_p.ptr().add(i0));
    });
}

#[inline]
unsafe fn sgemv_n_sub_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    a: *const f32,
    lda: usize,
    x: *const f32,
    y: *mut f32,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && m >= 16 {
        unsafe { simd_f32::sgemv_n_sub_avx512(m, n, a, lda, x, y) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && m >= 8 {
        unsafe { neon_f32::sgemv_n_sub_neon(m, n, a, lda, x, y) };
        return;
    }
    for j in 0..n {
        let xj = unsafe { *x.add(j) };
        if xj != 0.0 {
            unsafe { axpy_sub_f32(level, m, xj, a.add(j * lda), y) };
        }
    }
}

/// Computes `y[0..n] -= A[0..m, 0..n]^T * x[0..m]` in `f32`.
pub fn sgemv_t_sub(m: usize, n: usize, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        lda >= m && x.len() >= m && y.len() >= n && a.len() >= required_col_major_len(m, n, lda)
    );
    unsafe {
        sgemv_t_sub_raw(
            active_simd_level(),
            m,
            n,
            a.as_ptr(),
            lda,
            x.as_ptr(),
            y.as_mut_ptr(),
        );
    }
}

#[inline]
unsafe fn sgemv_t_sub_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    a: *const f32,
    lda: usize,
    x: *const f32,
    y: *mut f32,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && m >= 16 {
        unsafe { simd_f32::sgemv_t_sub_avx512(m, n, a, lda, x, y) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && m >= 8 {
        unsafe { neon_f32::sgemv_t_sub_neon(m, n, a, lda, x, y) };
        return;
    }
    for j in 0..n {
        unsafe {
            *y.add(j) -= dot_f32(level, m, a.add(j * lda), x);
        }
    }
}

/// Solves `L * x = x` in-place in `f32` (`L` unit lower triangular col-major).
pub fn strsv_lower_unit(n: usize, l: &[f32], ldl: usize, x: &mut [f32]) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    unsafe {
        strsv_lower_unit_raw(active_simd_level(), n, l.as_ptr(), ldl, x.as_mut_ptr());
    }
}

/// Parallel `L * x = x` (unit lower triangular col-major `f32`) using [`DagPool`] on large trailing GEMVs.
pub fn strsv_lower_unit_par(n: usize, l: &[f32], ldl: usize, x: &mut [f32], pool: &DagPool) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    let level = active_simd_level();
    if pool.num_threads() <= 1 || n < 768 {
        unsafe { strsv_lower_unit_raw(level, n, l.as_ptr(), ldl, x.as_mut_ptr()) };
        return;
    }
    let nb = 192usize;
    let l_ptr = l.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + nb).min(n);
        let kb = k1 - k0;
        unsafe {
            strsv_lower_unit_raw(level, kb, l_ptr.add(k0 * ldl + k0), ldl, x_ptr.add(k0));
        }
        let rem = n - k1;
        if rem > 0 {
            if rem >= 256 && rem.saturating_mul(kb) >= 524_288 {
                let a_p = SyncConstPtr(unsafe { l_ptr.add(k0 * ldl + k1) });
                let x_src = SyncConstPtr(unsafe { x_ptr.add(k0) });
                let y_dst = SyncMutPtr(unsafe { x_ptr.add(k1) });
                let chunk = (rem.div_ceil(pool.num_threads())).max(64);
                pool.parallel_for_chunks(rem, chunk, |i0, i1| unsafe {
                    sgemv_n_sub_raw(
                        level,
                        i1 - i0,
                        kb,
                        a_p.ptr().add(i0),
                        ldl,
                        x_src.ptr(),
                        y_dst.ptr().add(i0),
                    );
                });
            } else {
                unsafe {
                    sgemv_n_sub_raw(
                        level,
                        rem,
                        kb,
                        l_ptr.add(k0 * ldl + k1),
                        ldl,
                        x_ptr.add(k0),
                        x_ptr.add(k1),
                    );
                }
            }
        }
        k0 = k1;
    }
}

unsafe fn strsv_lower_unit_raw(
    level: SimdLevel,
    n: usize,
    l: *const f32,
    ldl: usize,
    x: *mut f32,
) {
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSV_NB).min(n);
        for j in k0..k1 {
            let xj = unsafe { *x.add(j) };
            if xj != 0.0 && j + 1 < k1 {
                unsafe {
                    axpy_sub_f32(
                        level,
                        k1 - (j + 1),
                        xj,
                        l.add(j * ldl + j + 1),
                        x.add(j + 1),
                    );
                }
            }
        }
        if k1 < n {
            unsafe {
                sgemv_n_sub_raw(
                    level,
                    n - k1,
                    k1 - k0,
                    l.add(k0 * ldl + k1),
                    ldl,
                    x.add(k0),
                    x.add(k1),
                );
            }
        }
        k0 = k1;
    }
}

/// Solves `U * x = x` in-place in `f32`.
pub fn strsv_upper(n: usize, u: &[f32], ldu: usize, x: &mut [f32]) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    unsafe {
        strsv_upper_raw(active_simd_level(), n, u.as_ptr(), ldu, x.as_mut_ptr());
    }
}

unsafe fn strsv_upper_raw(
    level: SimdLevel,
    n: usize,
    u_ptr: *const f32,
    ldu: usize,
    x_ptr: *mut f32,
) {
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSV_NB);
        for j in (k0..k1).rev() {
            unsafe {
                let xj = *x_ptr.add(j) / *u_ptr.add(j * ldu + j);
                *x_ptr.add(j) = xj;
                if xj != 0.0 && j > k0 {
                    axpy_sub_f32(level, j - k0, xj, u_ptr.add(j * ldu + k0), x_ptr.add(k0));
                }
            }
        }
        if k0 > 0 {
            unsafe {
                sgemv_n_sub_raw(level, k0, k1 - k0, u_ptr.add(k0 * ldu), ldu, x_ptr.add(k0), x_ptr);
            }
        }
        k1 = k0;
    }
}

/// Parallel `U * x = x` (upper triangular col-major `f32`) using [`DagPool`] on large trailing GEMVs.
pub fn strsv_upper_par(n: usize, u: &[f32], ldu: usize, x: &mut [f32], pool: &DagPool) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    let level = active_simd_level();
    if pool.num_threads() <= 1 || n < 768 {
        unsafe { strsv_upper_raw(level, n, u.as_ptr(), ldu, x.as_mut_ptr()) };
        return;
    }
    let nb = 192usize;
    let u_ptr = u.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(nb);
        let kb = k1 - k0;
        unsafe {
            strsv_upper_raw(level, kb, u_ptr.add(k0 * ldu + k0), ldu, x_ptr.add(k0));
        }
        if k0 > 0 {
            if k0 >= 256 && k0.saturating_mul(kb) >= 524_288 {
                let a_p = SyncConstPtr(unsafe { u_ptr.add(k0 * ldu) });
                let x_src = SyncConstPtr(unsafe { x_ptr.add(k0) });
                let y_dst = SyncMutPtr(x_ptr);
                let chunk = (k0.div_ceil(pool.num_threads())).max(64);
                pool.parallel_for_chunks(k0, chunk, |i0, i1| unsafe {
                    sgemv_n_sub_raw(
                        level,
                        i1 - i0,
                        kb,
                        a_p.ptr().add(i0),
                        ldu,
                        x_src.ptr(),
                        y_dst.ptr().add(i0),
                    );
                });
            } else {
                unsafe {
                    sgemv_n_sub_raw(level, k0, kb, u_ptr.add(k0 * ldu), ldu, x_ptr.add(k0), x_ptr);
                }
            }
        }
        k1 = k0;
    }
}

/// Solves `L^T * x = x` in-place in `f32`.
pub fn strsv_lower_unit_t(n: usize, l: &[f32], ldl: usize, x: &mut [f32]) {
    if n <= 1 {
        return;
    }
    assert!(ldl >= n && x.len() >= n && l.len() >= required_col_major_len(n, n, ldl));
    let level = active_simd_level();
    let l_ptr = l.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSV_NB);
        for j in (k0..k1).rev() {
            if j + 1 < k1 {
                unsafe {
                    *x_ptr.add(j) -=
                        dot_f32(level, k1 - (j + 1), l_ptr.add(j * ldl + j + 1), x_ptr.add(j + 1));
                }
            }
        }
        if k0 > 0 {
            unsafe {
                sgemv_t_sub_raw(level, k1 - k0, k0, l_ptr.add(k0), ldl, x_ptr.add(k0), x_ptr);
            }
        }
        k1 = k0;
    }
}

/// Solves `U^T * x = x` in-place in `f32`.
pub fn strsv_upper_t(n: usize, u: &[f32], ldu: usize, x: &mut [f32]) {
    if n == 0 {
        return;
    }
    assert!(ldu >= n && x.len() >= n && u.len() >= required_col_major_len(n, n, ldu));
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let x_ptr = x.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSV_NB).min(n);
        for j in k0..k1 {
            unsafe {
                let mut sum = *x_ptr.add(j);
                if j > k0 {
                    sum -= dot_f32(level, j - k0, u_ptr.add(j * ldu + k0), x_ptr.add(k0));
                }
                *x_ptr.add(j) = sum / *u_ptr.add(j * ldu + j);
            }
        }
        if k1 < n {
            unsafe {
                sgemv_t_sub_raw(
                    level,
                    k1 - k0,
                    n - k1,
                    u_ptr.add(k1 * ldu + k0),
                    ldu,
                    x_ptr.add(k0),
                    x_ptr.add(k1),
                );
            }
        }
        k0 = k1;
    }
}

/// Solves `L * X = B` in-place in `f32`.
pub fn strsm_left_lower_unit(m: usize, n: usize, l: &[f32], ldl: usize, b: &mut [f32], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldl >= m
            && ldb >= m
            && l.len() >= required_col_major_len(m, m, ldl)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    unsafe {
        strsm_left_lower_unit_raw(
            active_simd_level(),
            m,
            n,
            l.as_ptr(),
            ldl,
            b.as_mut_ptr(),
            ldb,
        );
    }
}

unsafe fn strsm_left_lower_unit_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    l: *const f32,
    ldl: usize,
    b: *mut f32,
    ldb: usize,
) {
    let mut k0 = 0usize;
    while k0 < m {
        let k1 = (k0 + TRSM_NB).min(m);
        let kb = k1 - k0;
        #[cfg(target_arch = "x86_64")]
        if level == SimdLevel::Avx512 && n >= 8 {
            unsafe {
                simd_f32::strsm_left_lower_unit_blk16_avx512(
                    kb,
                    n,
                    l.add(k0 * ldl + k0),
                    ldl,
                    b.add(k0),
                    ldb,
                );
            }
        } else {
            for j in 0..n {
                let bj = unsafe { b.add(j * ldb + k0) };
                for p in 0..kb {
                    let bp = unsafe { *bj.add(p) };
                    if bp != 0.0 && p + 1 < kb {
                        unsafe {
                            axpy_sub_f32(
                                level,
                                kb - (p + 1),
                                bp,
                                l.add((k0 + p) * ldl + k0 + p + 1),
                                bj.add(p + 1),
                            );
                        }
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for j in 0..n {
                let bj = unsafe { b.add(j * ldb + k0) };
                for p in 0..kb {
                    let bp = unsafe { *bj.add(p) };
                    if bp != 0.0 && p + 1 < kb {
                        unsafe {
                            axpy_sub_f32(
                                level,
                                kb - (p + 1),
                                bp,
                                l.add((k0 + p) * ldl + k0 + p + 1),
                                bj.add(p + 1),
                            );
                        }
                    }
                }
            }
        }
        if k1 < m {
            unsafe {
                sgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    m - k1,
                    n,
                    kb,
                    l.add(k0 * ldl + k1),
                    ldl,
                    b.add(k0),
                    ldb,
                    b.add(k1),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

/// Parallel FP32 `L * X = B` across disjoint column slabs via [`DagPool`].
pub fn strsm_left_lower_unit_par(
    m: usize,
    n: usize,
    l: &[f32],
    ldl: usize,
    b: &mut [f32],
    ldb: usize,
    pool: &DagPool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldl >= m
            && ldb >= m
            && l.len() >= required_col_major_len(m, m, ldl)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    if pool.num_threads() <= 1 || n < 64 || m.saturating_mul(n) < 65_536 {
        strsm_left_lower_unit(m, n, l, ldl, b, ldb);
        return;
    }
    let level = active_simd_level();
    let l_p = SyncConstPtr(l.as_ptr());
    let b_p = SyncMutPtr(b.as_mut_ptr());
    let chunk = (n / (pool.num_threads() * 2).max(1)).clamp(32, 128);
    pool.parallel_for_chunks(n, chunk, |j0, j1| unsafe {
        strsm_left_lower_unit_raw(
            level,
            m,
            j1 - j0,
            l_p.ptr(),
            ldl,
            b_p.ptr().add(j0 * ldb),
            ldb,
        );
    });
}

/// Solves `X * U = B` in-place in `f32`.
pub fn strsm_right_upper(m: usize, n: usize, u: &[f32], ldu: usize, b: &mut [f32], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldu >= n
            && ldb >= m
            && u.len() >= required_col_major_len(n, n, ldu)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + TRSM_NB).min(n);
        let kb = k1 - k0;
        for j in 0..kb {
            let bj = unsafe { b_ptr.add((k0 + j) * ldb) };
            for p in 0..j {
                let upj = unsafe { *u_ptr.add((k0 + j) * ldu + k0 + p) };
                if upj != 0.0 {
                    unsafe { axpy_sub_f32(level, m, upj, b_ptr.add((k0 + p) * ldb), bj) };
                }
            }
            let diag = unsafe { *u_ptr.add((k0 + j) * ldu + k0 + j) };
            let col_slice = unsafe { std::slice::from_raw_parts_mut(bj, m) };
            divide_f32(level, col_slice, diag);
        }
        if k1 < n {
            unsafe {
                sgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    m,
                    n - k1,
                    kb,
                    b_ptr.add(k0 * ldb),
                    ldb,
                    u_ptr.add(k1 * ldu + k0),
                    ldu,
                    b_ptr.add(k1 * ldb),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

/// Solves `U * X = B` in-place in `f32`.
pub fn strsm_left_upper(m: usize, n: usize, u: &[f32], ldu: usize, b: &mut [f32], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldu >= m
            && ldb >= m
            && u.len() >= required_col_major_len(m, m, ldu)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k1 = m;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSM_NB);
        let kb = k1 - k0;
        for j in 0..n {
            let bj = unsafe { b_ptr.add(j * ldb + k0) };
            for p in (0..kb).rev() {
                unsafe {
                    let xp = *bj.add(p) / *u_ptr.add((k0 + p) * ldu + k0 + p);
                    *bj.add(p) = xp;
                    if xp != 0.0 && p > 0 {
                        axpy_sub_f32(level, p, xp, u_ptr.add((k0 + p) * ldu + k0), bj);
                    }
                }
            }
        }
        if k0 > 0 {
            unsafe {
                sgemm_sub_raw(
                    level,
                    GemmLayout::Nn,
                    k0,
                    n,
                    kb,
                    u_ptr.add(k0 * ldu),
                    ldu,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr,
                    ldb,
                );
            }
        }
        k1 = k0;
    }
}

/// Solves `L^T * X = B` in-place in `f32`.
pub fn strsm_left_lower_unit_t(
    m: usize,
    n: usize,
    l: &[f32],
    ldl: usize,
    b: &mut [f32],
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldl >= m
            && ldb >= m
            && l.len() >= required_col_major_len(m, m, ldl)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    let level = active_simd_level();
    let l_ptr = l.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k1 = m;
    while k1 > 0 {
        let k0 = k1.saturating_sub(TRSM_NB);
        let kb = k1 - k0;
        for j in 0..n {
            let bj = unsafe { b_ptr.add(j * ldb + k0) };
            for p in (0..kb).rev() {
                if p + 1 < kb {
                    unsafe {
                        *bj.add(p) -= dot_f32(
                            level,
                            kb - (p + 1),
                            l_ptr.add((k0 + p) * ldl + k0 + p + 1),
                            bj.add(p + 1),
                        );
                    }
                }
            }
        }
        if k0 > 0 {
            unsafe {
                sgemm_sub_raw(
                    level,
                    GemmLayout::Tn,
                    k0,
                    n,
                    kb,
                    l_ptr.add(k0),
                    ldl,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr,
                    ldb,
                );
            }
        }
        k1 = k0;
    }
}

/// Solves `U^T * X = B` in-place in `f32`.
pub fn strsm_left_upper_t(m: usize, n: usize, u: &[f32], ldu: usize, b: &mut [f32], ldb: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        ldu >= m
            && ldb >= m
            && u.len() >= required_col_major_len(m, m, ldu)
            && b.len() >= required_col_major_len(m, n, ldb)
    );
    let level = active_simd_level();
    let u_ptr = u.as_ptr();
    let b_ptr = b.as_mut_ptr();
    let mut k0 = 0usize;
    while k0 < m {
        let k1 = (k0 + TRSM_NB).min(m);
        let kb = k1 - k0;
        for j in 0..n {
            let bj = unsafe { b_ptr.add(j * ldb + k0) };
            for p in 0..kb {
                unsafe {
                    let mut sum = *bj.add(p);
                    if p > 0 {
                        sum -= dot_f32(level, p, u_ptr.add((k0 + p) * ldu + k0), bj);
                    }
                    *bj.add(p) = sum / *u_ptr.add((k0 + p) * ldu + k0 + p);
                }
            }
        }
        if k1 < m {
            unsafe {
                sgemm_sub_raw(
                    level,
                    GemmLayout::Tn,
                    m - k1,
                    n,
                    kb,
                    u_ptr.add(k1 * ldu + k0),
                    ldu,
                    b_ptr.add(k0),
                    ldb,
                    b_ptr.add(k1),
                    ldb,
                );
            }
        }
        k0 = k1;
    }
}

#[inline]
unsafe fn apply_row_swaps_raw_f32(ptr: *mut f32, ld: usize, n_cols: usize, pivs: &[usize]) {
    let mut j = 0usize;
    while j + 4 <= n_cols {
        let c0 = unsafe { ptr.add(j * ld) };
        let c1 = unsafe { ptr.add((j + 1) * ld) };
        let c2 = unsafe { ptr.add((j + 2) * ld) };
        let c3 = unsafe { ptr.add((j + 3) * ld) };
        for (i, &p) in pivs.iter().enumerate() {
            if p != i {
                unsafe {
                    std::ptr::swap(c0.add(i), c0.add(p));
                    std::ptr::swap(c1.add(i), c1.add(p));
                    std::ptr::swap(c2.add(i), c2.add(p));
                    std::ptr::swap(c3.add(i), c3.add(p));
                }
            }
        }
        j += 4;
    }
    while j < n_cols {
        let cj = unsafe { ptr.add(j * ld) };
        for (i, &p) in pivs.iter().enumerate() {
            if p != i {
                unsafe {
                    std::ptr::swap(cj.add(i), cj.add(p));
                }
            }
        }
        j += 1;
    }
}

/// FP32 equivalent of [`factor_panel_stop_on_delay`].
pub fn factor_panel_stop_on_delay_f32(
    panel: &mut [f32],
    ld: usize,
    m_rem: usize,
    k_fs_rows: usize,
    jb: usize,
    pivot_tol: f32,
    small_pivot_tol: f32,
    allow_delay: bool,
    piv_out: &mut [usize],
    tiny_pivots: &mut usize,
) -> usize {
    if jb == 0 || m_rem == 0 || k_fs_rows == 0 {
        return 0;
    }
    assert!(ld >= m_rem && k_fs_rows <= m_rem && jb <= k_fs_rows && piv_out.len() >= jb);
    let req_panel = required_col_major_len(m_rem, jb, ld);
    assert!(panel.len() >= req_panel);

    let level = active_simd_level();
    let ptr = panel.as_mut_ptr();

    TL_COL_F32.with(|cell| {
        let mut col_buf = cell.borrow_mut();
        if col_buf.len() < m_rem {
            col_buf.resize(m_rem, 0.0);
        }
        let col = &mut col_buf[..m_rem];

        for j in 0..jb {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr.add(j * ld), col.as_mut_ptr(), m_rem);
            }
            for s in 0..j {
                let p = piv_out[s];
                if p != s {
                    col.swap(s, p);
                }
            }
            if j > 0 {
                unsafe {
                    let col_p = col.as_mut_ptr();
                    strsv_lower_unit_raw(level, j, ptr, ld, col_p);
                    sgemv_n_sub_raw(
                        level,
                        m_rem - j,
                        j,
                        ptr.add(j),
                        ld,
                        col_p,
                        col_p.add(j),
                    );
                }
            }

            let (p_rel, max_fs) = argmax_abs_f32(level, &col[j..k_fs_rows]);
            let p_best = j + p_rel;
            let max_upd = if k_fs_rows < m_rem {
                max_abs_f32(level, &col[k_fs_rows..m_rem])
            } else {
                0.0
            };
            let col_max = if !max_fs.is_finite() || !max_upd.is_finite() {
                f32::NAN
            } else {
                max_fs.max(max_upd)
            };

            let diag_abs = col[j].abs();
            let chosen_p = if col_max.is_finite()
                && diag_abs >= pivot_tol * col_max
                && diag_abs > small_pivot_tol
            {
                j
            } else if col_max.is_finite()
                && max_fs >= pivot_tol * col_max
                && max_fs > small_pivot_tol
            {
                p_best
            } else if allow_delay {
                return j;
            } else {
                let p = p_best;
                let v = col[p];
                if !v.is_finite() || v.abs() <= small_pivot_tol {
                    let eps = if small_pivot_tol > 0.0 {
                        small_pivot_tol
                    } else {
                        1e-6
                    };
                    col[p] = if v.is_sign_negative() && v.is_finite() {
                        -eps
                    } else {
                        eps
                    };
                    *tiny_pivots += 1;
                }
                p
            };

            unsafe {
                std::ptr::copy_nonoverlapping(col.as_ptr(), ptr.add(j * ld), m_rem);
            }
            piv_out[j] = chosen_p;
            if chosen_p != j {
                for c in 0..=j {
                    unsafe {
                        let cp = ptr.add(c * ld);
                        std::ptr::swap(cp.add(j), cp.add(chosen_p));
                    }
                }
            }
            let piv = unsafe { *ptr.add(j * ld + j) };
            if j + 1 < m_rem {
                let tail = unsafe {
                    std::slice::from_raw_parts_mut(ptr.add(j * ld + j + 1), m_rem - (j + 1))
                };
                divide_f32(level, tail, piv);
            }
        }
        jb
    })
}

/// FP32 equivalent of [`factor_panel_delay_swap_raw_f64`].
unsafe fn factor_panel_delay_swap_raw_f32(
    level: SimdLevel,
    front_ptr: *mut f32,
    ld: usize,
    m_f: usize,
    k: usize,
    k_f: usize,
    active_end: &mut usize,
    target_jb: usize,
    pivot_tol: f32,
    small_pivot_tol: f32,
    allow_delay: bool,
    col_perm: &mut [usize],
    piv_out: &mut [usize],
    tiny_pivots: &mut usize,
) -> usize {
    let m_rem = m_f - k;
    let k_fs_rows = k_f - k;
    if target_jb == 0 || m_rem == 0 || k_fs_rows == 0 || k >= *active_end {
        return 0;
    }
    let panel_ptr = unsafe { front_ptr.add(k * ld + k) };

    TL_COL_F32.with(|cell| {
        let mut col_buf = cell.borrow_mut();
        if col_buf.len() < m_rem {
            col_buf.resize(m_rem, 0.0);
        }
        let col = &mut col_buf[..m_rem];

        let mut j = 0usize;
        while j < target_jb && k + j < *active_end {
            unsafe {
                std::ptr::copy_nonoverlapping(panel_ptr.add(j * ld), col.as_mut_ptr(), m_rem);
            }
            for s in 0..j {
                let p = piv_out[s];
                if p != s {
                    col.swap(s, p);
                }
            }
            if j > 0 {
                unsafe {
                    let col_p = col.as_mut_ptr();
                    strsv_lower_unit_raw(level, j, panel_ptr, ld, col_p);
                    sgemv_n_sub_raw(
                        level,
                        m_rem - j,
                        j,
                        panel_ptr.add(j),
                        ld,
                        col_p,
                        col_p.add(j),
                    );
                }
            }

            let (p_rel, max_fs) = argmax_abs_f32(level, &col[j..k_fs_rows]);
            let p_best = j + p_rel;
            let max_upd = if k_fs_rows < m_rem {
                max_abs_f32(level, &col[k_fs_rows..m_rem])
            } else {
                0.0
            };
            let col_max = if !max_fs.is_finite() || !max_upd.is_finite() {
                f32::NAN
            } else {
                max_fs.max(max_upd)
            };

            let diag_abs = col[j].abs();
            let chosen_p = if col_max.is_finite()
                && diag_abs >= pivot_tol * col_max
                && diag_abs > small_pivot_tol
            {
                j
            } else if col_max.is_finite()
                && max_fs >= pivot_tol * col_max
                && max_fs > small_pivot_tol
            {
                p_best
            } else if allow_delay {
                let col_idx = k + j;
                let last = *active_end - 1;
                if col_idx != last {
                    unsafe {
                        std::ptr::swap_nonoverlapping(
                            front_ptr.add(col_idx * ld),
                            front_ptr.add(last * ld),
                            m_f,
                        );
                    }
                    col_perm.swap(col_idx, last);
                }
                *active_end -= 1;
                continue;
            } else {
                let p = p_best;
                let v = col[p];
                if !v.is_finite() || v.abs() <= small_pivot_tol {
                    let eps = if small_pivot_tol > 0.0 {
                        small_pivot_tol
                    } else {
                        1e-6
                    };
                    col[p] = if v.is_sign_negative() && v.is_finite() {
                        -eps
                    } else {
                        eps
                    };
                    *tiny_pivots += 1;
                }
                p
            };

            unsafe {
                std::ptr::copy_nonoverlapping(col.as_ptr(), panel_ptr.add(j * ld), m_rem);
            }
            piv_out[j] = chosen_p;
            if chosen_p != j {
                for c in 0..=j {
                    unsafe {
                        let cp = panel_ptr.add(c * ld);
                        std::ptr::swap(cp.add(j), cp.add(chosen_p));
                    }
                }
            }
            let piv = unsafe { *panel_ptr.add(j * ld + j) };
            if j + 1 < m_rem {
                let tail = unsafe {
                    std::slice::from_raw_parts_mut(panel_ptr.add(j * ld + j + 1), m_rem - (j + 1))
                };
                divide_f32(level, tail, piv);
            }
            j += 1;
        }
        j
    })
}

/// FP32 equivalent of [`factor_front_panel_threshold`].
pub fn factor_front_panel_threshold_f32(
    front: &mut [f32],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f32,
    small_pivot_tol: f32,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
) -> usize {
    let mut tiny = 0usize;
    factor_front_panel_threshold_f32_par_with(
        front,
        ld,
        m_f,
        n_f,
        k_f,
        pivot_tol,
        small_pivot_tol,
        row_perm,
        col_perm,
        delayed_cols,
        &mut tiny,
        1,
        |count, f| {
            for i in 0..count {
                f(i);
            }
        },
    )
}

/// Multi-threaded FP32 [`factor_front_panel_threshold_f32`] using [`DagPool`].
pub fn factor_front_panel_threshold_f32_par(
    front: &mut [f32],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f32,
    small_pivot_tol: f32,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
    tiny_pivots: &mut usize,
    pool: &DagPool,
) -> usize {
    factor_front_panel_threshold_f32_par_with(
        front,
        ld,
        m_f,
        n_f,
        k_f,
        pivot_tol,
        small_pivot_tol,
        row_perm,
        col_perm,
        delayed_cols,
        tiny_pivots,
        pool.num_threads(),
        |count, f| pool.parallel_for(count, f),
    )
}

/// Parallel-capable FP32 equivalent of [`factor_front_panel_threshold_par_with`].
pub(crate) fn factor_front_panel_threshold_f32_par_with<P>(
    front: &mut [f32],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_f: usize,
    pivot_tol: f32,
    small_pivot_tol: f32,
    row_perm: &mut [usize],
    col_perm: &mut [usize],
    delayed_cols: &mut Vec<usize>,
    tiny_pivots: &mut usize,
    num_threads: usize,
    par_for: P,
) -> usize
where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    delayed_cols.clear();
    if k_f == 0 || m_f == 0 || n_f == 0 {
        return 0;
    }
    assert!(ld >= m_f && k_f <= m_f && k_f <= n_f);
    let needed = required_col_major_len(m_f, n_f, ld);
    assert!(front.len() >= needed);
    assert!(row_perm.len() >= m_f && col_perm.len() >= n_f);

    let level = active_simd_level();
    let allow_delay = k_f < m_f;
    let mut k = 0usize;
    let mut active_end = k_f;
    let ptr = front.as_mut_ptr();

    TL_PIV.with(|piv_cell| {
        TL_MACRO_PIV.with(|macro_piv_cell| {
            let mut piv_buf = piv_cell.borrow_mut();
            if piv_buf.len() < PANEL_NB {
                piv_buf.resize(PANEL_NB, 0);
            }
            let mut macro_piv_buf = macro_piv_cell.borrow_mut();
            if macro_piv_buf.len() < MACRO_NB_F32 {
                macro_piv_buf.resize(MACRO_NB_F32, 0);
            }

            while k < active_end {
                let macro_cols = (active_end - k).min(MACRO_NB_F32);
                let use_macro = macro_cols > PANEL_NB
                    && (n_f - (k + macro_cols)) >= 64
                    && (m_f - (k + macro_cols)) >= 64;

                if use_macro {
                    let k_macro = k;
                    let orig_macro_end = k_macro + macro_cols;
                    let mut macro_end = orig_macro_end;
                    let mut k_sub = k_macro;
                    let mut any_macro_swap = false;

                    while k_sub < macro_end {
                        let jb = (macro_end - k_sub).min(PANEL_NB);
                        let k_panel = unsafe {
                            factor_panel_delay_swap_raw_f32(
                                level,
                                ptr,
                                ld,
                                m_f,
                                k_sub,
                                k_f,
                                &mut macro_end,
                                jb,
                                pivot_tol,
                                small_pivot_tol,
                                allow_delay,
                                col_perm,
                                &mut piv_buf[..jb],
                                tiny_pivots,
                            )
                        };

                        if k_panel > 0 {
                            let pivs = &piv_buf[..k_panel];
                            let k_in = k_sub - k_macro;
                            let mut any_inner_swap = false;
                            for (i, &p) in pivs.iter().enumerate() {
                                macro_piv_buf[k_in + i] = k_in + p;
                                if p != i {
                                    row_perm.swap(k_sub + i, k_sub + p);
                                    any_inner_swap = true;
                                    any_macro_swap = true;
                                }
                            }
                            if k_in > 0 && any_inner_swap {
                                unsafe {
                                    apply_row_swaps_raw_f32(
                                        ptr.add(k_macro * ld + k_sub),
                                        ld,
                                        k_in,
                                        pivs,
                                    );
                                }
                            }
                            let inner_trail_cols = orig_macro_end - (k_sub + k_panel);
                            if inner_trail_cols > 0 {
                                unsafe {
                                    let right_ptr = ptr.add((k_sub + k_panel) * ld + k_sub);
                                    let l11_ptr = ptr.add(k_sub * ld + k_sub);
                                    if any_inner_swap {
                                        apply_row_swaps_raw_f32(
                                            right_ptr,
                                            ld,
                                            inner_trail_cols,
                                            pivs,
                                        );
                                    }
                                    strsm_left_lower_unit_raw(
                                        level,
                                        k_panel,
                                        inner_trail_cols,
                                        l11_ptr,
                                        ld,
                                        right_ptr,
                                        ld,
                                    );
                                    let inner_trail_rows = m_f - (k_sub + k_panel);
                                    if inner_trail_rows > 0 {
                                        let l21_ptr = ptr.add(k_sub * ld + k_sub + k_panel);
                                        let f22_ptr =
                                            ptr.add((k_sub + k_panel) * ld + k_sub + k_panel);
                                        let work = inner_trail_rows
                                            .saturating_mul(inner_trail_cols)
                                            .saturating_mul(k_panel);
                                        if num_threads > 1 && work >= 524_288 {
                                            sgemm_sub_par_with_raw(
                                                level,
                                                GemmLayout::Nn,
                                                inner_trail_rows,
                                                inner_trail_cols,
                                                k_panel,
                                                l21_ptr,
                                                ld,
                                                right_ptr,
                                                ld,
                                                f22_ptr,
                                                ld,
                                                num_threads,
                                                &par_for,
                                            );
                                        } else {
                                            sgemm_sub_raw(
                                                level,
                                                GemmLayout::Nn,
                                                inner_trail_rows,
                                                inner_trail_cols,
                                                k_panel,
                                                l21_ptr,
                                                ld,
                                                right_ptr,
                                                ld,
                                                f22_ptr,
                                                ld,
                                            );
                                        }
                                    }
                                }
                            }
                            k_sub += k_panel;
                        }
                    }

                    debug_assert_eq!(k_sub, macro_end);
                    let k_macro_elim = macro_end - k_macro;
                    if k_macro_elim > 0 {
                        let mpivs = &macro_piv_buf[..k_macro_elim];
                        if k_macro > 0 && any_macro_swap {
                            if num_threads > 1 && k_macro >= 128 {
                                let left_s = SyncMutPtr(unsafe { ptr.add(k_macro) });
                                let chunk = (k_macro / (num_threads * 2).max(1)).clamp(32, 128);
                                let n_chunks = k_macro.div_ceil(chunk);
                                par_for(n_chunks, &|ci| {
                                    let j0 = ci * chunk;
                                    let j1 = (j0 + chunk).min(k_macro);
                                    unsafe {
                                        apply_row_swaps_raw_f32(
                                            left_s.ptr().add(j0 * ld),
                                            ld,
                                            j1 - j0,
                                            mpivs,
                                        );
                                    }
                                });
                            } else {
                                unsafe {
                                    apply_row_swaps_raw_f32(ptr.add(k_macro), ld, k_macro, mpivs);
                                }
                            }
                        }

                        let trail_cols = n_f - orig_macro_end;
                        if trail_cols > 0 {
                            unsafe {
                                let right_ptr = ptr.add(orig_macro_end * ld + k_macro);
                                let l11_ptr = ptr.add(k_macro * ld + k_macro);

                                if num_threads > 1
                                    && trail_cols >= 64
                                    && k_macro_elim.saturating_mul(trail_cols) >= 4096
                                {
                                    let l11_s = SyncConstPtr(l11_ptr);
                                    let right_s = SyncMutPtr(right_ptr);
                                    let chunk =
                                        (trail_cols / (num_threads * 2).max(1)).clamp(32, 128);
                                    let n_chunks = trail_cols.div_ceil(chunk);
                                    par_for(n_chunks, &|ci| {
                                        let j0 = ci * chunk;
                                        let j1 = (j0 + chunk).min(trail_cols);
                                        let cj = right_s.ptr().add(j0 * ld);
                                        if any_macro_swap {
                                            apply_row_swaps_raw_f32(cj, ld, j1 - j0, mpivs);
                                        }
                                        strsm_left_lower_unit_raw(
                                            level,
                                            k_macro_elim,
                                            j1 - j0,
                                            l11_s.ptr(),
                                            ld,
                                            cj,
                                            ld,
                                        );
                                    });
                                } else {
                                    if any_macro_swap {
                                        apply_row_swaps_raw_f32(right_ptr, ld, trail_cols, mpivs);
                                    }
                                    strsm_left_lower_unit_raw(
                                        level,
                                        k_macro_elim,
                                        trail_cols,
                                        l11_ptr,
                                        ld,
                                        right_ptr,
                                        ld,
                                    );
                                }

                                let trail_rows = m_f - macro_end;
                                if trail_rows > 0 {
                                    let l21_ptr = ptr.add(k_macro * ld + macro_end);
                                    let f22_ptr = ptr.add(orig_macro_end * ld + macro_end);
                                    let work = trail_rows
                                        .saturating_mul(trail_cols)
                                        .saturating_mul(k_macro_elim);
                                    if num_threads > 1 && work >= 524_288 {
                                        sgemm_sub_par_with_raw(
                                            level,
                                            GemmLayout::Nn,
                                            trail_rows,
                                            trail_cols,
                                            k_macro_elim,
                                            l21_ptr,
                                            ld,
                                            right_ptr,
                                            ld,
                                            f22_ptr,
                                            ld,
                                            num_threads,
                                            &par_for,
                                        );
                                    } else {
                                        sgemm_sub_raw(
                                            level,
                                            GemmLayout::Nn,
                                            trail_rows,
                                            trail_cols,
                                            k_macro_elim,
                                            l21_ptr,
                                            ld,
                                            right_ptr,
                                            ld,
                                            f22_ptr,
                                            ld,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let n_del_macro = orig_macro_end - macro_end;
                    if n_del_macro > 0 {
                        let n_move = n_del_macro.min(active_end - orig_macro_end);
                        for i in 0..n_move {
                            let c_src = macro_end + i;
                            let c_dst = active_end - 1 - i;
                            unsafe {
                                std::ptr::swap_nonoverlapping(
                                    ptr.add(c_src * ld),
                                    ptr.add(c_dst * ld),
                                    m_f,
                                );
                            }
                            col_perm.swap(c_src, c_dst);
                        }
                        active_end -= n_del_macro;
                    }
                    k = macro_end;
                    continue;
                }

                let jb = (active_end - k).min(PANEL_NB);
                let k_panel = unsafe {
                    factor_panel_delay_swap_raw_f32(
                        level,
                        ptr,
                        ld,
                        m_f,
                        k,
                        k_f,
                        &mut active_end,
                        jb,
                        pivot_tol,
                        small_pivot_tol,
                        allow_delay,
                        col_perm,
                        &mut piv_buf[..jb],
                        tiny_pivots,
                    )
                };

                if k_panel > 0 {
                    let pivs = &piv_buf[..k_panel];
                    let mut any_swap = false;
                    for (i, &p) in pivs.iter().enumerate() {
                        if p != i {
                            row_perm.swap(k + i, k + p);
                            any_swap = true;
                        }
                    }
                    if k > 0 && any_swap {
                        if num_threads > 1 && k >= 128 {
                            let left_s = SyncMutPtr(unsafe { ptr.add(k) });
                            let chunk = (k / (num_threads * 2).max(1)).clamp(32, 128);
                            let n_chunks = k.div_ceil(chunk);
                            par_for(n_chunks, &|ci| {
                                let j0 = ci * chunk;
                                let j1 = (j0 + chunk).min(k);
                                unsafe {
                                    apply_row_swaps_raw_f32(
                                        left_s.ptr().add(j0 * ld),
                                        ld,
                                        j1 - j0,
                                        pivs,
                                    );
                                }
                            });
                        } else {
                            unsafe {
                                apply_row_swaps_raw_f32(ptr.add(k), ld, k, pivs);
                            }
                        }
                    }
                    let trail_cols = n_f - (k + k_panel);
                    if trail_cols > 0 {
                        unsafe {
                            let right_ptr = ptr.add((k + k_panel) * ld + k);
                            let l11_ptr = ptr.add(k * ld + k);

                            if num_threads > 1
                                && trail_cols >= 64
                                && k_panel.saturating_mul(trail_cols) >= 4096
                            {
                                let l11_s = SyncConstPtr(l11_ptr);
                                let right_s = SyncMutPtr(right_ptr);
                                let chunk = (trail_cols / (num_threads * 2).max(1)).clamp(32, 128);
                                let n_chunks = trail_cols.div_ceil(chunk);
                                par_for(n_chunks, &|ci| {
                                    let j0 = ci * chunk;
                                    let j1 = (j0 + chunk).min(trail_cols);
                                    let cj = right_s.ptr().add(j0 * ld);
                                    if any_swap {
                                        apply_row_swaps_raw_f32(cj, ld, j1 - j0, pivs);
                                    }
                                    strsm_left_lower_unit_raw(
                                        level,
                                        k_panel,
                                        j1 - j0,
                                        l11_s.ptr(),
                                        ld,
                                        cj,
                                        ld,
                                    );
                                });
                            } else {
                                if any_swap {
                                    apply_row_swaps_raw_f32(right_ptr, ld, trail_cols, pivs);
                                }
                                strsm_left_lower_unit_raw(
                                    level,
                                    k_panel,
                                    trail_cols,
                                    l11_ptr,
                                    ld,
                                    right_ptr,
                                    ld,
                                );
                            }

                            let trail_rows = m_f - (k + k_panel);
                            if trail_rows > 0 {
                                let l21_ptr = ptr.add(k * ld + k + k_panel);
                                let u12_ptr = right_ptr;
                                let f22_ptr = ptr.add((k + k_panel) * ld + k + k_panel);
                                let work = trail_rows
                                    .saturating_mul(trail_cols)
                                    .saturating_mul(k_panel);
                                if num_threads > 1 && work >= 524_288 {
                                    sgemm_sub_par_with_raw(
                                        level,
                                        GemmLayout::Nn,
                                        trail_rows,
                                        trail_cols,
                                        k_panel,
                                        l21_ptr,
                                        ld,
                                        u12_ptr,
                                        ld,
                                        f22_ptr,
                                        ld,
                                        num_threads,
                                        &par_for,
                                    );
                                } else {
                                    sgemm_sub_raw(
                                        level,
                                        GemmLayout::Nn,
                                        trail_rows,
                                        trail_cols,
                                        k_panel,
                                        l21_ptr,
                                        ld,
                                        u12_ptr,
                                        ld,
                                        f22_ptr,
                                        ld,
                                    );
                                }
                            }
                        }
                    }
                    k += k_panel;
                }
            }
        });
    });

    delayed_cols.extend_from_slice(&col_perm[k..k_f]);
    k
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_divisors_preserve_representable_ratios() {
        for d in [f64::MAX, f64::from_bits(4), -f64::MAX, -f64::from_bits(4)] {
            let mut panel = [d, d / 2.];
            let count = factor_panel_stop_on_delay(
                &mut panel,
                2,
                2,
                1,
                1,
                0.1,
                0.,
                false,
                &mut [0],
                &mut 0,
            );
            assert_eq!(count, 1);
            assert_eq!(panel[1], 0.5, "FP64 panel for {d:e}");
            for m in [3, 32, 41] {
                let mut rhs = vec![d; m];
                dtrsm_right_upper(m, 1, &[d], 1, &mut rhs, m);
                assert!(
                    rhs.iter().all(|&x| x == 1.),
                    "FP64 TRSM for {d:e} and m={m}"
                );
            }
        }
        for d in [f32::MAX, f32::from_bits(4), -f32::MAX, -f32::from_bits(4)] {
            let mut panel = [d, d / 2.];
            let count = factor_panel_stop_on_delay_f32(
                &mut panel,
                2,
                2,
                1,
                1,
                0.1,
                0.,
                false,
                &mut [0],
                &mut 0,
            );
            assert_eq!(count, 1);
            assert_eq!(panel[1], 0.5, "FP32 panel for {d:e}");
            for m in [3, 32, 41] {
                let mut rhs = vec![d; m];
                strsm_right_upper(m, 1, &[d], 1, &mut rhs, m);
                assert!(
                    rhs.iter().all(|&x| x == 1.),
                    "FP32 TRSM for {d:e} and m={m}"
                );
            }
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

    #[test]
    fn test_trsm_all_variants() {
        for &(m, n) in &[(1, 1), (7, 5), (24, 17), (32, 32), (65, 49), (97, 73)] {
            let ldl = m + 3;
            let ldb = m + 5;
            let scale_l = 1.0 / (m as f64).max(1.0);
            let mut l: Vec<f64> = rand_f64(ldl * m, 0x101 + m as u64)
                .into_iter()
                .map(|v| v * scale_l)
                .collect();
            let mut u = rand_f64(ldl * m, 0x202 + m as u64);
            for j in 0..m {
                l[j * ldl + j] = 1.0;
                u[j * ldl + j] = if u[j * ldl + j] >= 0.0 {
                    u[j * ldl + j] + 4.0
                } else {
                    u[j * ldl + j] - 4.0
                };
            }
            let b0 = rand_f64(ldb * n, 0x303 + n as u64);

            // 1. Left Lower Unit: L * X = B
            let mut x = b0.clone();
            dtrsm_left_lower_unit(m, n, &l, ldl, &mut x, ldb);
            let mut max_err = 0.0f64;
            for j in 0..n {
                for i in 0..m {
                    let mut s = x[j * ldb + i];
                    for p in 0..i {
                        s += l[p * ldl + i] * x[j * ldb + p];
                    }
                    max_err = max_err.max((s - b0[j * ldb + i]).abs());
                }
            }
            assert!(max_err < 1e-11, "dtrsm_left_lower_unit {m}x{n}: {max_err:.3e}");

            // 2. Left Upper: U * X = B
            let mut x = b0.clone();
            dtrsm_left_upper(m, n, &u, ldl, &mut x, ldb);
            let mut max_err = 0.0f64;
            for j in 0..n {
                for i in 0..m {
                    let mut s = 0.0;
                    for p in i..m {
                        s += u[p * ldl + i] * x[j * ldb + p];
                    }
                    max_err = max_err.max((s - b0[j * ldb + i]).abs());
                }
            }
            assert!(max_err < 1e-11, "dtrsm_left_upper {m}x{n}: {max_err:.3e}");

            // 3. Left Lower Unit Transpose: L^T * X = B
            let mut x = b0.clone();
            dtrsm_left_lower_unit_t(m, n, &l, ldl, &mut x, ldb);
            let mut max_err = 0.0f64;
            for j in 0..n {
                for i in 0..m {
                    let mut s = x[j * ldb + i];
                    for p in (i + 1)..m {
                        s += l[i * ldl + p] * x[j * ldb + p];
                    }
                    max_err = max_err.max((s - b0[j * ldb + i]).abs());
                }
            }
            assert!(max_err < 1e-11, "dtrsm_left_lower_unit_t {m}x{n}: {max_err:.3e}");

            // 4. Left Upper Transpose: U^T * X = B
            let mut x = b0.clone();
            dtrsm_left_upper_t(m, n, &u, ldl, &mut x, ldb);
            let mut max_err = 0.0f64;
            for j in 0..n {
                for i in 0..m {
                    let mut s = 0.0;
                    for p in 0..=i {
                        s += u[i * ldl + p] * x[j * ldb + p];
                    }
                    max_err = max_err.max((s - b0[j * ldb + i]).abs());
                }
            }
            assert!(max_err < 1e-11, "dtrsm_left_upper_t {m}x{n}: {max_err:.3e}");

            // 5. Right Upper: X * U_n = B (U_n is n x n)
            let ldu_n = n + 2;
            let mut un = rand_f64(ldu_n * n, 0x404 + n as u64);
            for j in 0..n {
                un[j * ldu_n + j] = if un[j * ldu_n + j] >= 0.0 {
                    un[j * ldu_n + j] + 4.0
                } else {
                    un[j * ldu_n + j] - 4.0
                };
            }
            let mut x = b0.clone();
            dtrsm_right_upper(m, n, &un, ldu_n, &mut x, ldb);
            let mut max_err = 0.0f64;
            for j in 0..n {
                for i in 0..m {
                    let mut s = 0.0;
                    for p in 0..=j {
                        s += x[p * ldb + i] * un[j * ldu_n + p];
                    }
                    max_err = max_err.max((s - b0[j * ldb + i]).abs());
                }
            }
            assert!(max_err < 1e-11, "dtrsm_right_upper {m}x{n}: {max_err:.3e}");
        }
    }

    #[test]
    fn test_trsv_and_gemv() {
        for &n in &[1usize, 7, 16, 33, 64, 97, 135] {
            let ld = n + 3;
            let scale = 1.0 / (n as f64).max(1.0);
            let mut a: Vec<f64> = rand_f64(ld * n, 0x555 + n as u64)
                .into_iter()
                .map(|v| v * scale)
                .collect();
            for j in 0..n {
                a[j * ld + j] = if a[j * ld + j] >= 0.0 {
                    a[j * ld + j] + 5.0
                } else {
                    a[j * ld + j] - 5.0
                };
            }
            let x_true = rand_f64(n, 0x666 + n as u64);

            // L * x = b
            let mut b = vec![0.0; n];
            for i in 0..n {
                let mut s = x_true[i];
                for j in 0..i {
                    s += a[j * ld + i] * x_true[j];
                }
                b[i] = s;
            }
            let mut x = b.clone();
            dtrsv_lower_unit(n, &a, ld, &mut x);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-11, "dtrsv_lower_unit n={n}: {err:.3e}");

            // U * x = b
            let mut b = vec![0.0; n];
            for i in 0..n {
                let mut s = 0.0;
                for j in i..n {
                    s += a[j * ld + i] * x_true[j];
                }
                b[i] = s;
            }
            let mut x = b.clone();
            dtrsv_upper(n, &a, ld, &mut x);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-11, "dtrsv_upper n={n}: {err:.3e}");

            // L^T * x = b
            let mut b = vec![0.0; n];
            for i in 0..n {
                let mut s = x_true[i];
                for j in (i + 1)..n {
                    s += a[i * ld + j] * x_true[j];
                }
                b[i] = s;
            }
            let mut x = b.clone();
            dtrsv_lower_unit_t(n, &a, ld, &mut x);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-11, "dtrsv_lower_unit_t n={n}: {err:.3e}");

            // U^T * x = b
            let mut b = vec![0.0; n];
            for i in 0..n {
                let mut s = 0.0;
                for j in 0..=i {
                    s += a[i * ld + j] * x_true[j];
                }
                b[i] = s;
            }
            let mut x = b.clone();
            dtrsv_upper_t(n, &a, ld, &mut x);
            let err = x.iter().zip(&x_true).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-11, "dtrsv_upper_t n={n}: {err:.3e}");
        }
    }

    #[test]
    fn test_factor_front_panel_threshold_with_delays_and_root() {
        for &(m_f, n_f, k_f, inject_delays) in &[
            (16, 16, 16, false),
            (40, 35, 20, false),
            (96, 88, 72, true),
            (140, 130, 80, true),
            (75, 75, 75, false),
        ] {
            let ld = m_f + 4;
            let mut f0 = rand_f64(ld * n_f, 0x900 + (m_f * 13 + k_f) as u64);
            if inject_delays {
                // Make columns 2, 7, 65 have tiny entries in 0..k_f and huge entries in k_f..m_f
                for &bad_col in &[2usize, 7, 65] {
                    if bad_col < k_f {
                        for i in 0..k_f {
                            f0[bad_col * ld + i] *= 1e-4;
                        }
                        for i in k_f..m_f {
                            f0[bad_col * ld + i] *= 100.0;
                        }
                    }
                }
            }

            let mut f = f0.clone();
            let mut rp: Vec<usize> = (0..m_f).collect();
            let mut cp: Vec<usize> = (0..n_f).collect();
            let mut delayed = Vec::new();
            let k_elim = factor_front_panel_threshold(
                &mut f,
                ld,
                m_f,
                n_f,
                k_f,
                0.1,
                1e-13,
                &mut rp,
                &mut cp,
                &mut delayed,
            );

            if inject_delays {
                assert!(k_elim < k_f, "expected delays for {m_f}x{n_f} k_f={k_f}");
                assert_eq!(delayed.len(), k_f - k_elim);
            } else if k_f == m_f {
                assert_eq!(k_elim, k_f);
                assert!(delayed.is_empty());
            }

            // Reconstruct [[L11, 0], [L21, I]] * [[U11, U12], [0, S22]] and compare with P * F0 * Q
            let mut max_err = 0.0f64;
            let mut max_val = 0.0f64;
            for j in 0..n_f {
                for i in 0..m_f {
                    let orig = f0[cp[j] * ld + rp[i]];
                    max_val = max_val.max(orig.abs());
                    let mut rec = 0.0f64;
                    let k_lim = k_elim.min(i + 1).min(j + 1);
                    for p in 0..k_lim {
                        let l_ip = if i == p { 1.0 } else { f[p * ld + i] };
                        let u_pj = f[j * ld + p];
                        rec += l_ip * u_pj;
                    }
                    if i >= k_elim && j >= k_elim {
                        rec += f[j * ld + i];
                    }
                    max_err = max_err.max((rec - orig).abs());
                }
            }
            let rel_err = max_err / max_val.max(1.0);
            assert!(
                rel_err < 1e-12,
                "factor_front {m_f}x{n_f} k_f={k_f} k_elim={k_elim}: rel_err={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_trsm_par_and_f32_panel_lu() {
        let pool = DagPool::new(8);
        let (m, n) = (128usize, 160usize);
        let scale = 1.0 / (m as f64);
        let mut l: Vec<f64> = rand_f64(m * m, 0x1111).into_iter().map(|v| v * scale).collect();
        let mut u: Vec<f64> = rand_f64(n * n, 0x2222).into_iter().map(|v| v * (1.0 / n as f64)).collect();
        for i in 0..m {
            l[i * m + i] = 1.0;
        }
        for i in 0..n {
            u[i * n + i] = 4.0;
        }
        let b0 = rand_f64(m * n, 0x3333);

        let mut x1 = b0.clone();
        let mut x8 = b0.clone();
        dtrsm_left_lower_unit(m, n, &l, m, &mut x1, m);
        dtrsm_left_lower_unit_par(m, n, &l, m, &mut x8, m, &pool);
        let err = x1.iter().zip(&x8).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-13, "dtrsm_left_lower_unit_par diff={err:.3e}");

        let mut y1 = b0.clone();
        let mut y8 = b0.clone();
        dtrsm_right_upper(m, n, &u, n, &mut y1, m);
        dtrsm_right_upper_par(m, n, &u, n, &mut y8, m, &pool);
        let err = y1.iter().zip(&y8).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-13, "dtrsm_right_upper_par diff={err:.3e}");

        // FP32 front panel LU with delays
        let (mf, nf, kf) = (80usize, 76usize, 48usize);
        let ld = mf + 4;
        let mut f0: Vec<f32> = rand_f64(ld * nf, 0x4444).into_iter().map(|v| v as f32).collect();
        for i in 0..kf {
            f0[5 * ld + i] *= 1e-3;
        }
        for i in kf..mf {
            f0[5 * ld + i] *= 50.0;
        }
        let mut f = f0.clone();
        let mut rp: Vec<usize> = (0..mf).collect();
        let mut cp: Vec<usize> = (0..nf).collect();
        let mut delayed = Vec::new();
        let k_elim = factor_front_panel_threshold_f32(
            &mut f, ld, mf, nf, kf, 0.1, 1e-6, &mut rp, &mut cp, &mut delayed,
        );
        assert!(k_elim < kf && delayed.len() == kf - k_elim);
        let mut max_err = 0.0f64;
        let mut max_val = 0.0f64;
        for j in 0..nf {
            for i in 0..mf {
                let orig = f0[cp[j] * ld + rp[i]] as f64;
                max_val = max_val.max(orig.abs());
                let mut rec = 0.0f64;
                let k_lim = k_elim.min(i + 1).min(j + 1);
                for p in 0..k_lim {
                    let l_ip = if i == p { 1.0 } else { f[p * ld + i] as f64 };
                    rec += l_ip * (f[j * ld + p] as f64);
                }
                if i >= k_elim && j >= k_elim {
                    rec += f[j * ld + i] as f64;
                }
                max_err = max_err.max((rec - orig).abs());
            }
        }
        assert!(max_err / max_val.max(1.0) < 1e-4, "f32 front LU rel_err={}", max_err / max_val.max(1.0));
    }

    #[test]
    fn test_macro_panel_front_lu_f64_with_delays() {
        let pool = DagPool::new(4);
        // Exercises MACRO_NB_F64 = 192 (`m >= 220`, `k_f > MACRO_NB_F64`) with forced delayed pivots.
        let (mf, nf, kf) = (232usize, 226usize, 208usize);
        let ld = mf + 8;
        let mut f0 = rand_f64(ld * nf, 0x5151);
        for i in 0..kf.min(nf) {
            f0[i * ld + i] += 6.0;
        }
        // Force delayed pivots across both the first macro-panel and second micro-panel.
        for &bad_col in &[7usize, 73, 155, 195] {
            for i in 0..kf {
                f0[bad_col * ld + i] *= 1e-5;
            }
            for i in kf..mf {
                f0[bad_col * ld + i] *= 80.0;
            }
        }

        for use_par in [false, true] {
            let mut f = f0.clone();
            let mut rp: Vec<usize> = (0..mf).collect();
            let mut cp: Vec<usize> = (0..nf).collect();
            let mut delayed = Vec::new();
            let mut tiny = 0usize;
            let k_elim = if use_par {
                factor_front_panel_threshold_par(
                    &mut f, ld, mf, nf, kf, 0.1, 1e-13, &mut rp, &mut cp, &mut delayed, &mut tiny,
                    &pool,
                )
            } else {
                factor_front_panel_threshold(
                    &mut f, ld, mf, nf, kf, 0.1, 1e-13, &mut rp, &mut cp, &mut delayed,
                )
            };
            assert!(
                k_elim < kf && delayed.len() == kf - k_elim,
                "expected delayed pivots in f64 macro-panel (use_par={use_par}, k_elim={k_elim}, kf={kf})"
            );
            let mut max_err = 0.0f64;
            let mut max_val = 0.0f64;
            for j in 0..nf {
                for i in 0..mf {
                    let orig = f0[cp[j] * ld + rp[i]];
                    max_val = max_val.max(orig.abs());
                    let mut rec = 0.0f64;
                    let k_lim = k_elim.min(i + 1).min(j + 1);
                    for p in 0..k_lim {
                        let l_ip = if i == p { 1.0 } else { f[p * ld + i] };
                        rec += l_ip * f[j * ld + p];
                    }
                    if i >= k_elim && j >= k_elim {
                        rec += f[j * ld + i];
                    }
                    max_err = max_err.max((rec - orig).abs());
                }
            }
            let rel = max_err / max_val.max(1.0);
            assert!(
                rel < 1e-11,
                "f64 macro-panel LU reconstruction failed (use_par={use_par}): rel_err={rel:.3e}"
            );
        }
    }

    #[test]
    fn test_macro_panel_front_lu_f32_with_delays() {
        let pool = DagPool::new(4);
        // Exercises MACRO_NB_F32 = 240 (`m >= 260`, `k_f > MACRO_NB_F32`) with forced delayed pivots.
        let (mf, nf, kf) = (272usize, 266usize, 252usize);
        let ld = mf + 8;
        let mut f0: Vec<f32> = rand_f64(ld * nf, 0x6262).into_iter().map(|v| v as f32).collect();
        for i in 0..kf.min(nf) {
            f0[i * ld + i] += 8.0;
        }
        for &bad_col in &[11usize, 97, 203, 243] {
            for i in 0..kf {
                f0[bad_col * ld + i] *= 1e-4;
            }
            for i in kf..mf {
                f0[bad_col * ld + i] *= 60.0;
            }
        }

        for use_par in [false, true] {
            let mut f = f0.clone();
            let mut rp: Vec<usize> = (0..mf).collect();
            let mut cp: Vec<usize> = (0..nf).collect();
            let mut delayed = Vec::new();
            let mut tiny = 0usize;
            let k_elim = if use_par {
                factor_front_panel_threshold_f32_par(
                    &mut f, ld, mf, nf, kf, 0.1, 1e-6, &mut rp, &mut cp, &mut delayed, &mut tiny,
                    &pool,
                )
            } else {
                factor_front_panel_threshold_f32(
                    &mut f, ld, mf, nf, kf, 0.1, 1e-6, &mut rp, &mut cp, &mut delayed,
                )
            };
            assert!(
                k_elim < kf && delayed.len() == kf - k_elim,
                "expected delayed pivots in f32 macro-panel (use_par={use_par}, k_elim={k_elim}, kf={kf})"
            );
            let mut max_err = 0.0f64;
            let mut max_val = 0.0f64;
            for j in 0..nf {
                for i in 0..mf {
                    let orig = f0[cp[j] * ld + rp[i]] as f64;
                    max_val = max_val.max(orig.abs());
                    let mut rec = 0.0f64;
                    let k_lim = k_elim.min(i + 1).min(j + 1);
                    for p in 0..k_lim {
                        let l_ip = if i == p { 1.0 } else { f[p * ld + i] as f64 };
                        rec += l_ip * (f[j * ld + p] as f64);
                    }
                    if i >= k_elim && j >= k_elim {
                        rec += f[j * ld + i] as f64;
                    }
                    max_err = max_err.max((rec - orig).abs());
                }
            }
            let rel = max_err / max_val.max(1.0);
            assert!(
                rel < 1e-3,
                "f32 macro-panel LU reconstruction failed (use_par={use_par}): rel_err={rel:.3e}"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_front_shapes_9800x3d() {
        use std::time::Instant;
        use super::super::gemm_avx512::{dgemm_sub, dgemm_sub_par, sgemm_sub, sgemm_sub_par};
        let pool = DagPool::new(8);

        eprintln!("=== GEMM Rectangular Front Shapes (m x n x k) ===");
        for &(m, n, k) in &[
            (64usize, 64, 32),
            (128, 128, 32),
            (128, 128, 64),
            (192, 192, 64),
            (256, 256, 64),
            (384, 384, 64),
            (512, 512, 64),
            (512, 512, 128),
            (768, 768, 64),
            (1024, 1024, 64),
            (1024, 1024, 256),
            (1536, 1536, 128),
            (2048, 2048, 256),
        ] {
            let lda = m + 8;
            let ldb = k + 8;
            let ldc = m + 8;
            let a = rand_f64(lda * k, 0x101);
            let b = rand_f64(ldb * n, 0x202);
            let mut c = vec![0.0f64; ldc * n];
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let iters = if flops < 2e7 { 40 } else if flops < 2e8 { 15 } else { 6 };

            dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c, ldc);
            let mut b1 = f64::INFINITY;
            for _ in 0..iters {
                let t = Instant::now();
                dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c, ldc);
                b1 = b1.min(t.elapsed().as_secs_f64());
            }
            dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c, ldc, &pool);
            let mut b8 = f64::INFINITY;
            for _ in 0..iters {
                let t = Instant::now();
                dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c, ldc, &pool);
                b8 = b8.min(t.elapsed().as_secs_f64());
            }

            let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            let mut c32 = vec![0.0f32; ldc * n];
            sgemm_sub(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc);
            let mut s1 = f64::INFINITY;
            for _ in 0..iters {
                let t = Instant::now();
                sgemm_sub(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc);
                s1 = s1.min(t.elapsed().as_secs_f64());
            }
            sgemm_sub_par(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc, &pool);
            let mut s8 = f64::INFINITY;
            for _ in 0..iters {
                let t = Instant::now();
                sgemm_sub_par(m, n, k, &a32, lda, &b32, ldb, &mut c32, ldc, &pool);
                s8 = s8.min(t.elapsed().as_secs_f64());
            }

            eprintln!(
                "  {:4}x{:4}x{:3} | dgemm 1T={:5.1} 8T={:6.1} | sgemm 1T={:5.1} 8T={:6.1} GFLOP/s",
                m, n, k,
                flops / b1 / 1e9, flops / b8 / 1e9,
                flops / s1 / 1e9, flops / s8 / 1e9,
            );
        }

        eprintln!("=== TRSM Front Shapes (k x n left_lower_unit, m x k right_upper) ===");
        for &(m, k) in &[(192usize, 64), (512, 64), (1024, 64), (1024, 256), (2048, 256)] {
            let ldl = k + 8;
            let ldb = k + 8;
            let scale = 1.0 / (k as f64);
            let mut l: Vec<f64> = rand_f64(ldl * k, 0x303).into_iter().map(|v| v * scale).collect();
            for i in 0..k { l[i * ldl + i] = 1.0; }
            let b0 = rand_f64(ldb * m, 0x404);
            let flops_l = (k as f64) * (k as f64) * (m as f64);
            let iters = if flops_l < 1e7 { 30 } else { 10 };

            let mut x = b0.clone();
            dtrsm_left_lower_unit(k, m, &l, ldl, &mut x, ldb);
            let mut t1 = f64::INFINITY;
            for _ in 0..iters {
                x.copy_from_slice(&b0);
                let t = Instant::now();
                dtrsm_left_lower_unit(k, m, &l, ldl, &mut x, ldb);
                t1 = t1.min(t.elapsed().as_secs_f64());
            }
            let mut t8 = f64::INFINITY;
            for _ in 0..iters {
                x.copy_from_slice(&b0);
                let t = Instant::now();
                dtrsm_left_lower_unit_par(k, m, &l, ldl, &mut x, ldb, &pool);
                t8 = t8.min(t.elapsed().as_secs_f64());
            }

            let ldu = k + 8;
            let ldb_r = m + 8;
            let mut u = l.clone();
            for i in 0..k { u[i * ldu + i] = 4.0; }
            let b0_r = rand_f64(ldb_r * k, 0x505);
            let mut xr = b0_r.clone();
            let mut tr1 = f64::INFINITY;
            for _ in 0..iters {
                xr.copy_from_slice(&b0_r);
                let t = Instant::now();
                dtrsm_right_upper(m, k, &u, ldu, &mut xr, ldb_r);
                tr1 = tr1.min(t.elapsed().as_secs_f64());
            }
            let mut tr8 = f64::INFINITY;
            for _ in 0..iters {
                xr.copy_from_slice(&b0_r);
                let t = Instant::now();
                dtrsm_right_upper_par(m, k, &u, ldu, &mut xr, ldb_r, &pool);
                tr8 = tr8.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "  m={:4} k={:3} | trsm_L 1T={:5.1} 8T={:5.1} | trsm_R 1T={:5.1} 8T={:5.1} GFLOP/s",
                m, k,
                flops_l / t1 / 1e9, flops_l / t8 / 1e9,
                flops_l / tr1 / 1e9, flops_l / tr8 / 1e9,
            );
        }

        eprintln!("=== Front Partial LU (m_f x m_f, k_f) ===");
        for &(mf, kf) in &[(192usize, 64), (512, 128), (1024, 256), (1024, 1024), (2048, 512)] {
            let ld = mf + 8;
            let mut f0 = rand_f64(ld * mf, 0x606);
            for i in 0..mf { f0[i * ld + i] += 20.0; }
            // Exact partial LU flops: 2*kf*mf^2 - 2*kf^2*mf + (2/3)*kf^3
            let flops = 2.0 * (kf as f64) * (mf as f64).powi(2)
                - 2.0 * (kf as f64).powi(2) * (mf as f64)
                + (2.0 / 3.0) * (kf as f64).powi(3);
            let iters = if flops < 2e8 { 6 } else { 3 };
            let mut f = f0.clone();
            let mut rp = vec![0usize; mf];
            let mut cp = vec![0usize; mf];
            let mut del = Vec::new();
            let mut tiny = 0usize;

            let mut t1 = f64::INFINITY;
            for _ in 0..iters {
                f.copy_from_slice(&f0);
                for i in 0..mf { rp[i] = i; cp[i] = i; }
                let t = Instant::now();
                let _ = factor_front_panel_threshold(&mut f, ld, mf, mf, kf, 0.1, 1e-13, &mut rp, &mut cp, &mut del);
                t1 = t1.min(t.elapsed().as_secs_f64());
            }
            let mut t8 = f64::INFINITY;
            for _ in 0..iters {
                f.copy_from_slice(&f0);
                for i in 0..mf { rp[i] = i; cp[i] = i; }
                let t = Instant::now();
                let _ = factor_front_panel_threshold_par(&mut f, ld, mf, mf, kf, 0.1, 1e-13, &mut rp, &mut cp, &mut del, &mut tiny, &pool);
                t8 = t8.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "  {:4}x{:4} k={:4} | front_lu 1T={:5.1} ({:6.2}ms) | 8T={:5.1} ({:6.2}ms) GFLOP/s",
                mf, mf, kf,
                flops / t1 / 1e9, t1 * 1e3,
                flops / t8 / 1e9, t8 * 1e3,
            );
        }
    }
}
