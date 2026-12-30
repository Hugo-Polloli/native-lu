//! Interleaved column updates for complex panels and triangular solves.
use super::{
    SimdLevel, active_simd_level,
    z::{Coefficients as View, Stored},
};
use crate::C64 as Z;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sub_wide<T: Stored>(x: View<'_, T>, y: &mut [Z], alpha: Z) {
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
            let u = x.four(4 * i);
            let v = _mm512_fnmadd_pd(u, a, _mm512_loadu_pd(p));
            _mm512_storeu_pd(p, _mm512_fmadd_pd(_mm512_permute_pd::<0x55>(u), b, v));
        }
    }
    let i = x.len() / 4 * 4;
    scalar(x.slice(i..), &mut y[i..], alpha);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sub_avx2<T: Stored>(x: View<'_, T>, y: &mut [Z], alpha: Z) {
    use std::arch::x86_64::*;
    let a = _mm256_set1_pd(alpha.re);
    let b = _mm256_set_pd(-alpha.im, alpha.im, -alpha.im, alpha.im);
    for i in 0..x.len() / 2 {
        // SAFETY: as for sub_wide, in groups of two complex entries.
        unsafe {
            let p = y.as_mut_ptr().add(2 * i).cast::<f64>();
            let u = x.pair(2 * i);
            let v = _mm256_fnmadd_pd(u, a, _mm256_loadu_pd(p));
            _mm256_storeu_pd(p, _mm256_fmadd_pd(_mm256_permute_pd::<5>(u), b, v));
        }
    }
    if x.len() % 2 != 0 {
        let i = x.len() - 1;
        y[i] -= x.at(i) * alpha;
    }
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sub_neon<T: Stored>(x: View<'_, T>, y: &mut [Z], alpha: Z) {
    use std::arch::aarch64::*;
    for i in 0..x.len() / 2 {
        // SAFETY: vld2q/vst2q consume two consecutive repr(C) pairs.
        unsafe {
            let p = y.as_mut_ptr().add(2 * i).cast::<f64>();
            let u = x.pair(2 * i);
            let v = vld2q_f64(p);
            let re = vfmaq_n_f64(vfmsq_n_f64(v.0, u.0, alpha.re), u.1, alpha.im);
            let im = vfmsq_n_f64(vfmsq_n_f64(v.1, u.1, alpha.re), u.0, alpha.im);
            vst2q_f64(p, float64x2x2_t(re, im));
        }
    }
    if x.len() % 2 != 0 {
        let i = x.len() - 1;
        y[i] -= x.at(i) * alpha;
    }
}

#[inline]
fn scalar<T: Stored>(x: View<'_, T>, y: &mut [Z], alpha: Z) {
    for (&a, b) in x.data.iter().zip(y) {
        *b -= x.expand(a) * alpha
    }
}

#[inline]
pub(super) fn sub(x: &[Z], y: &mut [Z], alpha: Z) {
    sub_column(View::plain(x), y, alpha)
}
#[inline]
pub(super) fn sub_column<T: Stored>(x: View<'_, T>, y: &mut [Z], alpha: Z) {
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
unsafe fn panel_wide<T: Stored>(a: View<'_, T>, ld: usize, x: &[Z], y: &mut [Z]) {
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
                    let u = a.four(j * ld + i + 4 * r);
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
                sub_wide(a.slice(j * ld + i..j * ld + y.len()), &mut y[i..], x[j]);
            }
        }
    }
}

#[inline]
pub(super) fn sub_many<T: Stored>(a: View<'_, T>, ld: usize, x: &[Z], y: &mut [Z]) {
    if y.is_empty() || x.is_empty() {
        return;
    }
    super::z::check(y.len(), x.len(), a.data, ld);
    let mut off = 0;
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 4 && y.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        while off + 4 <= x.len() {
            // SAFETY: features selected above. The next four source columns
            // and weights are in range and cannot alias the destination.
            unsafe {
                panel_wide(a.slice(off * ld..), ld, &x[off..], y);
            }
            off += 4;
        }
    }
    while off < x.len() {
        sub_column(a.slice(off * ld..off * ld + y.len()), y, x[off]);
        off += 1;
    }
}

// Dot without conjugation. Keep the two products independent until the
// horizontal reduction. Transpose solves then stream columns instead of
// walking the packed factor with a full leading-dimension stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_wide<T: Stored>(x: View<'_, T>, y: &[Z]) -> Z {
    use std::arch::x86_64::*;
    let mut r = [_mm512_setzero_pd(); 2];
    let mut i = r;
    let n = x.len() / 8 * 8;
    for off in (0..n).step_by(8) {
        for j in 0..2 {
            // SAFETY: the two complete four-pair loads are in both slices.
            let (a, b) = unsafe {
                (
                    x.four(off + j * 4),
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
    Z::new(_mm512_reduce_add_pd(re), _mm512_reduce_add_pd(im)) + dot_scalar(x.slice(n..), &y[n..])
}
#[inline]
fn dot_scalar<T: Stored>(x: View<'_, T>, y: &[Z]) -> Z {
    x.data
        .iter()
        .zip(y)
        .fold(Z::ZERO, |z, (&a, &b)| z + x.expand(a) * b)
}

#[inline]
pub(super) fn dot<T: Stored>(x: View<'_, T>, y: &[Z]) -> Z {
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
    fn extreme_binary_scales_match_explicit_widening() {
        use super::super::z::C32;
        fn check<T: Stored>(a: &[T], exponent: i32) {
            let scale = 2f64.powi(exponent);
            let d = View::new(a, scale);
            let wide: Vec<_> = a.iter().map(|&v| v.wide() * scale).collect();
            let expected = View::plain(&wide);
            let input: Vec<_> = (0..a.len()).map(|i| Z::new(1. + i as f64, 0.5)).collect();
            let b = Z::new(1.25, -0.75);
            let mut x = vec![Z::ZERO; a.len()];
            let mut y = x.clone();
            sub_column(d, &mut x, b);
            sub_column(expected, &mut y, b);
            assert_eq!(x, y);
            assert_eq!(dot(d, &input), dot(expected, &input));
            assert_eq!(dot_scalar(d, &input), dot_scalar(expected, &input));
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                x.fill(Z::ZERO);
                y.fill(Z::ZERO);
                // SAFETY: checked AVX2 and FMA. x and y span the entire view.
                unsafe {
                    sub_avx2(d, &mut x, b);
                    sub_avx2(expected, &mut y, b);
                }
                assert_eq!(x, y);
            }
        }
        let edge = [
            -0.0,
            f32::from_bits(1),
            -f32::MIN_POSITIVE,
            f32::MAX,
            -0.3125,
        ];
        let r: [f32; 19] = std::array::from_fn(|i| edge[i % 5]);
        let z = r.map(|v| C32::narrow(Z::new(v as f64, -v as f64)));
        for exp in [-768, 768] {
            check(&r, exp);
            check(&z, exp + 44);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn compact_avx2_pairs_include_the_unpadded_tail() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        fn run<T: Stored>(a: &[T], scale: f64) {
            let view = View::new(a, scale);
            let wide: Vec<_> = a.iter().map(|&v| view.expand(v)).collect();
            let b = Z::new(1.25, -0.75);
            let mut x = vec![Z::new(0.125, 0.0625); a.len()];
            let mut y = x.clone();
            // SAFETY: checked AVX2 and FMA, all slices have equal length.
            unsafe {
                sub_avx2(view, &mut x, b);
                sub_avx2(View::plain(&wide), &mut y, b);
            }
            assert_eq!(x, y);
        }
        let a = [0.25f32, 1., -2., -4.5, 8., -10.5, 1.25];
        let z = a.map(|v| super::super::z::C32::narrow(Z::new(v as f64, -2. * v as f64)));
        for len in [6, 7] {
            run(&a[..len], 2f64.powi(20));
            run(&a.map(f64::from)[..len], 1.);
            run(&z[..len], 2f64.powi(-12));
        }
    }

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
                sub_many(View::plain(&a), ld, &x, &mut actual);
                assert_eq!(expected, actual, "{rows} x {cols}");
            }
        }
    }
}
