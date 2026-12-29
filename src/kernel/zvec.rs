//! Interleaved column updates for complex panels and triangular solves.
use super::{SimdLevel, active_simd_level};
use crate::C64 as Z;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sub_wide(x: &[Z], y: &mut [Z], alpha: Z) {
    use std::arch::x86_64::*;
    let a = _mm512_set1_pd(alpha.re);
    let b = _mm512_set_pd(
        -alpha.im, alpha.im, -alpha.im, alpha.im, -alpha.im, alpha.im, -alpha.im, alpha.im,
    );
    // SAFETY: x and y have equal length, and one complex number occupies two
    // adjacent f64 lanes. Only the complete groups of four are loaded here.
    for i in 0..x.len() / 4 {
        unsafe {
            let p = y.as_mut_ptr().add(4 * i).cast::<f64>();
            let u = _mm512_loadu_pd(x.as_ptr().add(4 * i).cast());
            let v = _mm512_fnmadd_pd(u, a, _mm512_loadu_pd(p));
            _mm512_storeu_pd(p, _mm512_fmadd_pd(_mm512_permute_pd::<0x55>(u), b, v));
        }
    }
    let i = x.len() / 4 * 4;
    scalar(&x[i..], &mut y[i..], alpha);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sub_avx2(x: &[Z], y: &mut [Z], alpha: Z) {
    use std::arch::x86_64::*;
    let a = _mm256_set1_pd(alpha.re);
    let b = _mm256_set_pd(-alpha.im, alpha.im, -alpha.im, alpha.im);
    for i in 0..x.len() / 2 {
        // SAFETY: as for sub_wide, in groups of two complex entries.
        unsafe {
            let p = y.as_mut_ptr().add(2 * i).cast::<f64>();
            let u = _mm256_loadu_pd(x.as_ptr().add(2 * i).cast());
            let v = _mm256_fnmadd_pd(u, a, _mm256_loadu_pd(p));
            _mm256_storeu_pd(p, _mm256_fmadd_pd(_mm256_permute_pd::<5>(u), b, v));
        }
    }
    if x.len() % 2 != 0 {
        let i = x.len() - 1;
        y[i] -= x[i] * alpha;
    }
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sub_neon(x: &[Z], y: &mut [Z], alpha: Z) {
    use std::arch::aarch64::*;
    for i in 0..x.len() / 2 {
        // SAFETY: vld2q/vst2q consume two consecutive repr(C) pairs.
        unsafe {
            let p = y.as_mut_ptr().add(2 * i).cast::<f64>();
            let u = vld2q_f64(x.as_ptr().add(2 * i).cast());
            let v = vld2q_f64(p);
            let re = vfmaq_n_f64(vfmsq_n_f64(v.0, u.0, alpha.re), u.1, alpha.im);
            let im = vfmsq_n_f64(vfmsq_n_f64(v.1, u.1, alpha.re), u.0, alpha.im);
            vst2q_f64(p, float64x2x2_t(re, im));
        }
    }
    if x.len() % 2 != 0 {
        let i = x.len() - 1;
        y[i] -= x[i] * alpha;
    }
}

#[inline]
fn scalar(x: &[Z], y: &mut [Z], alpha: Z) {
    for (a, b) in x.iter().zip(y) {
        *b -= *a * alpha
    }
}

#[inline]
pub(super) fn sub(x: &[Z], y: &mut [Z], alpha: Z) {
    assert_eq!(x.len(), y.len());
    if x.len() >= 8 {
        // SAFETY: active_simd_level checks all required CPU features.
        match active_simd_level() {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => return unsafe { sub_wide(x, y, alpha) },
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => return unsafe { sub_avx2(x, y, alpha) },
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => return unsafe { sub_neon(x, y, alpha) },
            _ => {}
        }
    }
    scalar(x, y, alpha);
}

// Fuse four adjacent AXPYs. Each destination stays in registers across the
// four columns. The lane order and rounding match consecutive sub_wide calls.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn panel_wide(a: &[Z], ld: usize, x: &[Z], y: &mut [Z]) {
    use std::arch::x86_64::*;
    const K: usize = 4;
    const R: usize = 4;
    let mut re = [_mm512_setzero_pd(); K];
    let mut im = re;
    for j in 0..K {
        re[j] = _mm512_set1_pd(x[j].re);
        let b = x[j].im;
        im[j] = _mm512_set_pd(-b, b, -b, b, -b, b, -b, b);
    }
    let mut i = 0;
    while i + R * 4 <= y.len() {
        let mut acc = [_mm512_setzero_pd(); R];
        // SAFETY: sub_many checks the rectangle. Every R-register tile
        // covers only rows i..i+4*R inside all K columns and the output.
        unsafe {
            let p = y.as_mut_ptr().add(i);
            for r in 0..R {
                acc[r] = _mm512_loadu_pd(p.add(4 * r).cast());
            }
            for j in 0..K {
                for r in 0..R {
                    let u = _mm512_loadu_pd(a.as_ptr().add(j * ld + i + 4 * r).cast());
                    let v = _mm512_fnmadd_pd(u, re[j], acc[r]);
                    acc[r] = _mm512_fmadd_pd(_mm512_permute_pd::<0x55>(u), im[j], v);
                }
            }
            for r in 0..R {
                _mm512_storeu_pd(p.add(4 * r).cast(), acc[r]);
            }
        }
        i += R * 4;
    }
    if i < y.len() {
        for j in 0..K {
            // SAFETY: the tail has the same length in both checked slices.
            unsafe {
                sub_wide(&a[j * ld + i..j * ld + y.len()], &mut y[i..], x[j]);
            }
        }
    }
}

#[inline]
pub(super) fn sub_many(a: &[Z], ld: usize, x: &[Z], y: &mut [Z]) {
    if y.is_empty() || x.is_empty() {
        return;
    }
    super::z::check(y.len(), x.len(), a, ld);
    let mut off = 0;
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 4 && y.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        while off + 4 <= x.len() {
            // SAFETY: features selected above. The next four source columns
            // and weights are in range and cannot alias the destination.
            unsafe {
                panel_wide(&a[off * ld..], ld, &x[off..], y);
            }
            off += 4;
        }
    }
    while off < x.len() {
        sub(&a[off * ld..off * ld + y.len()], y, x[off]);
        off += 1;
    }
}

// Dot without conjugation. Keep the two products independent until the
// horizontal reduction. Transpose solves then stream columns instead of
// walking the packed factor with a full leading-dimension stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_wide(x: &[Z], y: &[Z]) -> Z {
    use std::arch::x86_64::*;
    let mut r = [_mm512_setzero_pd(); 2];
    let mut i = r;
    let n = x.len() / 8 * 8;
    for off in (0..n).step_by(8) {
        for j in 0..2 {
            // SAFETY: the two complete four-pair loads are in both slices.
            let (a, b) = unsafe {
                (
                    _mm512_loadu_pd(x.as_ptr().add(off + j * 4).cast()),
                    _mm512_loadu_pd(y.as_ptr().add(off + j * 4).cast()),
                )
            };
            r[j] = _mm512_fmadd_pd(a, b, r[j]);
            i[j] = _mm512_fmadd_pd(a, _mm512_permute_pd::<0x55>(b), i[j]);
        }
    }
    let re = _mm512_add_pd(r[0], r[1]);
    let im = _mm512_add_pd(i[0], i[1]);
    let re = _mm512_mask_sub_pd(re, 0xaa, _mm512_setzero_pd(), re);
    Z::new(_mm512_reduce_add_pd(re), _mm512_reduce_add_pd(im)) + dot_scalar(&x[n..], &y[n..])
}
#[inline]
fn dot_scalar(x: &[Z], y: &[Z]) -> Z {
    x.iter().zip(y).fold(Z::ZERO, |z, (&a, &b)| z + a * b)
}

#[inline]
pub(super) fn dot(x: &[Z], y: &[Z]) -> Z {
    assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        // SAFETY: the dispatch level includes AVX-512F and FMA.
        return unsafe { dot_wide(x, y) };
    }
    dot_scalar(x, y)
}

// Use one Smith ratio and reciprocal per column. A tiny component can affect
// a quotient even if the naive ratio would underflow, so keep exactly the
// scalar division's safe range and use Baudin-Smith outside it.
pub(super) fn divide(col: &mut [Z], pivot: Z) {
    let safe = |x: f64| x == 0. || (1e-70..=1e70).contains(&x.abs());
    if safe(pivot.re) && safe(pivot.im) && col.iter().all(|z| safe(z.re) && safe(z.im)) {
        if pivot.re.abs() >= pivot.im.abs() {
            let r = pivot.im / pivot.re;
            let t = 1. / (pivot.re + pivot.im * r);
            for z in col {
                *z = Z::new((z.re + z.im * r) * t, (z.im - z.re * r) * t);
            }
        } else {
            let r = pivot.re / pivot.im;
            let t = 1. / (pivot.im + pivot.re * r);
            for z in col {
                *z = Z::new((z.im + z.re * r) * t, (z.im * r - z.re) * t);
            }
        }
    } else {
        for z in col {
            *z /= pivot
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_updates_match_individual_columns_on_exact_footprints() {
        let sample = |i: usize| Z::new((i as f64 + 0.1).sin(), (i as f64 * 0.75).cos());
        for rows in [1, 3, 7, 8, 15, 16, 17, 25, 32, 63, 130, 513] {
            for cols in [1, 3, 4, 5, 11, 64, 67] {
                let ld = rows + 5;
                let a = (0..(cols - 1) * ld + rows).map(sample).collect::<Vec<_>>();
                let x = (1..=cols).map(sample).collect::<Vec<_>>();
                let mut expected = (0..rows).map(sample).collect::<Vec<_>>();
                let mut actual = expected.clone();
                for j in 0..cols {
                    sub(&a[j * ld..j * ld + rows], &mut expected, x[j]);
                }
                sub_many(&a, ld, &x, &mut actual);
                assert_eq!(expected, actual, "{rows} x {cols}");
            }
        }
    }
}
