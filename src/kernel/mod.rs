//! High-performance dense linear algebra and SIMD microkernels for `native-lu`.
//!
//! All dense matrices in `src/kernel/` use standard BLAS/LAPACK **column-major** layout:
//! `A[i, j] = a[j * ld + i]` with leading dimension `ld >= n_rows`.
//!
//! Runtime ISA dispatch (zero compile-time `-C target-cpu=native` required):
//! - AVX-512 (`avx512f,fma`)
//! - AVX2 (`avx2,fma`)
//! - AArch64 NEON (`neon`)
//! - Portable scalar fallback

pub mod dense_lu;
pub mod gemm_avx512;
pub mod z;
mod zvec;

use std::sync::OnceLock;

/// Active SIMD instruction set level detected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Avx512,
    Avx2,
    Neon,
    Scalar,
}

impl SimdLevel {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            SimdLevel::Avx512 => "avx512",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Neon => "neon",
            SimdLevel::Scalar => "scalar",
        }
    }
}

static DETECTED_SIMD: OnceLock<SimdLevel> = OnceLock::new();

/// Returns the highest supported SIMD level on the current CPU, cached once per process.
#[inline]
pub fn active_simd_level() -> SimdLevel {
    *DETECTED_SIMD.get_or_init(detect_simd_level)
}

fn detect_simd_level() -> SimdLevel {
    #[cfg(feature = "bench-force-scalar")]
    {
        if std::env::var_os("NATIVE_LU_FORCE_SCALAR").is_some_and(|v| v == "1") {
            return SimdLevel::Scalar;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdLevel::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdLevel::Avx2
        } else {
            SimdLevel::Scalar
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdLevel::Scalar
    }
}
