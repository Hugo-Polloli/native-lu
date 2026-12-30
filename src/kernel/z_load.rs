//! Borrowed factor coefficients. Storage keeps the native precision of
//! the front. A triangular kernel reads either the strict lower triangle
//! or U (including D), so one binary multiplier applies to the whole view.
use super::{C32, PivotScalar, Z};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub(crate) struct Coefficients<'a, T> {
    pub(crate) data: &'a [T],
    factor: f64,
}

impl<'a, T: Stored> Coefficients<'a, T> {
    #[inline]
    pub(crate) fn new(data: &'a [T], factor: f64) -> Self {
        debug_assert!(T::NARROW || factor == 1.);
        Self { data, factor }
    }
    #[inline]
    pub(crate) fn len(self) -> usize {
        self.data.len()
    }
    #[inline]
    pub(crate) fn slice(self, range: impl std::slice::SliceIndex<[T], Output = [T]>) -> Self {
        Self {
            data: &self.data[range],
            ..self
        }
    }
    #[inline]
    pub(crate) fn at(self, i: usize) -> Z {
        self.expand(self.data[i])
    }
    #[inline]
    pub(crate) fn expand(self, value: T) -> Z {
        if T::NARROW {
            value.wide() * self.factor
        } else {
            value.wide()
        }
    }
    // SAFETY: the caller checks dispatch and that the full tile lies
    // inside this view, including when it starts mid-column.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn four(self, i: usize) -> __m512d {
        debug_assert!(i.checked_add(4).is_some_and(|end| end <= self.data.len()));
        unsafe { T::four(self.data.as_ptr().add(i), self.factor) }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn pair(self, i: usize) -> __m256d {
        debug_assert!(i.checked_add(2).is_some_and(|end| end <= self.data.len()));
        unsafe { T::pair(self.data.as_ptr().add(i), self.factor) }
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(crate) unsafe fn pair(self, i: usize) -> float64x2x2_t {
        debug_assert!(i.checked_add(2).is_some_and(|end| end <= self.data.len()));
        unsafe { T::pair(self.data.as_ptr().add(i), self.factor) }
    }
}

impl<'a> Coefficients<'a, Z> {
    #[inline]
    pub(crate) fn plain(data: &'a [Z]) -> Self {
        Self::new(data, 1.)
    }
}

pub(crate) trait Stored: PivotScalar + Send + Sync {
    const NARROW: bool;
    /// # Safety
    /// AVX-512F enabled. The pointer addresses four adjacent entries.
    #[cfg(target_arch = "x86_64")]
    unsafe fn four(p: *const Self, scale: f64) -> __m512d;
    /// # Safety
    /// AVX2 enabled. The pointer addresses two adjacent entries.
    #[cfg(target_arch = "x86_64")]
    unsafe fn pair(p: *const Self, scale: f64) -> __m256d;
    /// # Safety
    /// NEON enabled. The pointer addresses two adjacent entries.
    #[cfg(target_arch = "aarch64")]
    unsafe fn pair(p: *const Self, scale: f64) -> float64x2x2_t;
}

// Z and C32 are repr(C) pairs. The real implementations read half
// as many lanes and insert zero imaginary parts. Expand four real
// numbers from the low half only, even at the last unpadded column.
impl Stored for Z {
    const NARROW: bool = false;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn four(p: *const Self, _scale: f64) -> __m512d {
        unsafe { _mm512_loadu_pd(p.cast()) }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pair(p: *const Self, _scale: f64) -> __m256d {
        unsafe { _mm256_loadu_pd(p.cast()) }
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn pair(p: *const Self, _scale: f64) -> float64x2x2_t {
        unsafe { vld2q_f64(p.cast()) }
    }
}

impl Stored for f64 {
    const NARROW: bool = false;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn four(p: *const Self, _scale: f64) -> __m512d {
        unsafe { _mm512_maskz_expandloadu_pd(0x55, p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pair(p: *const Self, _scale: f64) -> __m256d {
        let x = unsafe { _mm_loadu_pd(p) };
        _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_insertf128_pd::<0>(_mm256_setzero_pd(), x))
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn pair(p: *const Self, _scale: f64) -> float64x2x2_t {
        float64x2x2_t(unsafe { vld1q_f64(p) }, vdupq_n_f64(0.))
    }
}

impl Stored for C32 {
    const NARROW: bool = true;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn four(p: *const Self, scale: f64) -> __m512d {
        let x = unsafe { _mm256_loadu_ps(p.cast()) };
        _mm512_mul_pd(_mm512_cvtps_pd(x), _mm512_set1_pd(scale))
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pair(p: *const Self, scale: f64) -> __m256d {
        let x = unsafe { _mm_loadu_ps(p.cast()) };
        _mm256_mul_pd(_mm256_cvtps_pd(x), _mm256_set1_pd(scale))
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn pair(p: *const Self, scale: f64) -> float64x2x2_t {
        let x = unsafe { vld2_f32(p.cast()) };
        float64x2x2_t(
            vmulq_n_f64(vcvt_f64_f32(x.0), scale),
            vmulq_n_f64(vcvt_f64_f32(x.1), scale),
        )
    }
}

impl Stored for f32 {
    const NARROW: bool = true;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn four(p: *const Self, scale: f64) -> __m512d {
        let x = unsafe { _mm_loadu_ps(p) };
        let lo = _mm256_cvtps_pd(x);
        let z = _mm512_maskz_expand_pd(0x55, _mm512_castpd256_pd512(lo));
        _mm512_mul_pd(z, _mm512_set1_pd(scale))
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pair(p: *const Self, scale: f64) -> __m256d {
        let x = unsafe { _mm256_set_pd(0., *p.add(1) as f64, 0., *p as f64) };
        _mm256_mul_pd(x, _mm256_set1_pd(scale))
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn pair(p: *const Self, scale: f64) -> float64x2x2_t {
        let x = unsafe { vld1_f32(p) };
        float64x2x2_t(vmulq_n_f64(vcvt_f64_f32(x), scale), vdupq_n_f64(0.))
    }
}
