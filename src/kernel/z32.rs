//! Complex single-precision preconditioner. Fronts and Schur complements
//! and saved panels stay in FP32. Triangular solves widen coefficients
//! as they load them. Refinement uses the original matrix.
use super::{DagPool, LuError, LuOptions, PivotScalar, Z};
use crate::kernel::{
    active_simd_level,
    gemm_avx512::{GemmLayout, sgemm_sub_par_with_raw},
};
use std::cell::Cell;

#[derive(Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub(crate) struct C32 {
    re: f32,
    im: f32,
}
impl C32 {
    #[inline]
    pub(crate) fn narrow(z: Z) -> Self {
        Self {
            re: z.re as f32,
            im: z.im as f32,
        }
    }
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self {
            re: self.re * b.re - self.im * b.im,
            im: self.re * b.im + self.im * b.re,
        }
    }
}

impl From<f32> for C32 {
    fn from(re: f32) -> Self {
        Self { re, im: 0. }
    }
}

impl std::ops::AddAssign for C32 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

thread_local! {
    static EXPANDED: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

// A pivot possibly formed by single-precision cancellation cannot
// certify rank. Retry the full factorization in double precision.
pub(super) fn guard32(z: Z, scale: f64) -> Result<(), LuError> {
    if !z.is_finite()
        || z.maxabs() <= (16. * f32::EPSILON as f64 * scale).max(f32::MIN_POSITIVE as f64)
    {
        return Err(LuError::NumericalBreakdown(
            "weak complex FP32 pivot".into(),
        ));
    }
    Ok(())
}

impl super::symmetric::SymmetricScalar for C32 {
    #[inline]
    fn form_u(self, b: Self) -> Self {
        // Compute (S L) (q D / S) / S without a binary32 intermediate.
        Self::narrow((self.wide() * b.wide()) * (1. / Self::L_SCALE))
    }
    fn conjugate(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    fn real_part(self) -> Self {
        Self {
            re: self.re,
            im: 0.,
        }
    }

    fn update_column(a: &[Self], ld: usize, weights: &[Self], dst: &mut [Self]) {
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        #[cfg(target_arch = "x86_64")]
        let start = if weights.len() >= 4
            && dst.len() >= 16
            && active_simd_level() == super::SimdLevel::Avx512
        {
            super::check(dst.len(), weights.len(), a, ld);
            let mut start = 0;
            for group in weights.as_chunks::<4>().0 {
                // SAFETY: dispatch and the full strided footprint were
                // checked above. Four updates share a single load/store.
                unsafe { sub_wide(&a[start * ld..], ld, dst, group) };
                start += 4;
            }
            start
        } else {
            0
        };
        for (p, &w) in weights.iter().enumerate().skip(start) {
            Self::subtract(&a[p * ld..p * ld + dst.len()], dst, w);
        }
    }

    fn lower_update(n: usize, k: usize, a: &[Self], ld: usize, b: &mut [Self], pool: &DagPool) {
        update(n, n, k, a, b, ld, Some(pool), true);
    }
}

impl PivotScalar for C32 {
    const L_SCALE: f64 = (1_u64 << 44) as f64;
    #[inline]
    fn upper(self) -> Self {
        const INV: f32 = 1. / (C32::L_SCALE as f32);
        Self {
            re: self.re * INV,
            im: self.im * INV,
        }
    }

    #[inline]
    fn wide(self) -> Z {
        Z::new(self.re as f64, self.im as f64)
    }

    fn protected(self, scale: f64, _: &LuOptions, _: &mut usize) -> Result<Self, LuError> {
        let undo = 1. / Self::L_SCALE;
        guard32(self.wide() * undo, scale * undo)?;
        Ok(self)
    }

    fn divide(x: &mut [Self], alpha: Self) {
        let inv = Self::narrow(alpha.wide().recip());
        if (alpha.re != 0. && !inv.re.is_normal()) || (alpha.im != 0. && !inv.im.is_normal()) {
            for v in x {
                *v = Self::narrow(v.wide() / alpha.wide());
            }
        } else {
            for v in x {
                *v = v.mul(inv);
            }
        }
    }

    fn subtract(x: &[Self], y: &mut [Self], alpha: Self) {
        assert_eq!(x.len(), y.len());
        #[cfg(target_arch = "x86_64")]
        if x.len() >= 16 && active_simd_level() == super::SimdLevel::Avx512 {
            // SAFETY: dispatch verified both ISA features, and the two
            // equal-length slices have non-overlapping footprints.
            return unsafe { sub_wide(x, x.len(), y, &[alpha]) };
        }
        scalar_sub(x, y, alpha);
    }

    fn finish(
        f: &mut [Self],
        ld: usize,
        m: usize,
        start: usize,
        end: usize,
        cols: std::ops::Range<usize>,
        pool: Option<&DagPool>,
    ) {
        if end == start || cols.is_empty() {
            return;
        }
        let k = end - start;
        let n = cols.len();
        let (left, rest) = f.split_at_mut(cols.start * ld);
        let right = &mut rest[start..(n - 1) * ld + m];
        let l = &left[start * ld + start..];
        let trsm = |_: usize, part: &mut [Self]| {
            let nrhs = part.len().div_ceil(ld);
            let block = if nrhs >= 6 && k >= 32 { 16 } else { k };
            for j0 in (0..k).step_by(block) {
                let j1 = (j0 + block).min(k);
                for col in part.chunks_mut(ld) {
                    for j in j0..j1 {
                        let x = col[j].upper();
                        col[j] = x;
                        Self::subtract(&l[j * ld + j + 1..j * ld + j1], &mut col[j + 1..j1], x);
                    }
                }
                // The solved rows of each RHS are already the B panel.
                // Reuse the 1m kernel for the rectangular part of TRSM.
                if j1 < k {
                    update(
                        k - j1,
                        nrhs,
                        j1 - j0,
                        &l[j0 * ld + j1..],
                        &mut part[j0..],
                        ld,
                        None,
                        false,
                    );
                }
            }
        };
        if let Some(p) = pool.filter(|p| p.num_threads() > 1 && n >= 64 && k * n >= 6144) {
            let span = n
                .div_ceil(p.num_threads() * 2)
                .clamp(24, 128)
                .next_multiple_of(8);
            crate::parallel::for_chunks_mut(p, right, span.saturating_mul(ld), trsm);
        } else {
            trsm(0, right);
        }
        update(m - end, n, k, &l[k..], right, ld, pool, false);
    }
}

#[inline]
fn scalar_sub(x: &[C32], y: &mut [C32], alpha: C32) {
    for (&a, b) in x.iter().zip(y) {
        let z = a.mul(alpha);
        b.re -= z.re;
        b.im -= z.im;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sub_wide<const N: usize>(x: &[C32], ld: usize, y: &mut [C32], weights: &[C32; N]) {
    use std::arch::x86_64::*;
    let a = weights.map(|w| _mm512_set1_ps(w.re));
    let b =
        weights.map(|w| _mm512_mask_blend_ps(0xaaaa, _mm512_set1_ps(w.im), _mm512_set1_ps(-w.im)));
    let stop = y.len() / 8 * 8;
    for i in (0..stop).step_by(8) {
        // SAFETY: a full group contains eight repr(C) pairs of f32.
        // Each checked column has at least y.len() active pairs.
        unsafe {
            let p = y.as_mut_ptr().add(i).cast::<f32>();
            let mut v = _mm512_loadu_ps(p);
            for j in 0..N {
                let u = _mm512_loadu_ps(x.as_ptr().add(j * ld + i).cast());
                v = _mm512_fnmadd_ps(u, a[j], v);
                v = _mm512_fmadd_ps(_mm512_permute_ps::<0xb1>(u), b[j], v);
            }
            _mm512_storeu_ps(p, v);
        }
    }
    for (j, &w) in weights.iter().enumerate() {
        scalar_sub(&x[j * ld + stop..j * ld + y.len()], &mut y[stop..], w);
    }
}

fn update(
    m: usize,
    n: usize,
    k: usize,
    left: &[C32],
    right: &mut [C32],
    ld: usize,
    pool: Option<&DagPool>,
    lower: bool,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert!(!lower || m >= n);
    super::check(m, k, left, ld);
    super::check(
        m.checked_add(k).expect("panel height overflow"),
        n,
        right,
        ld,
    );
    let direct = |right: &mut [C32]| {
        for (j, col) in right.chunks_mut(ld).take(n).enumerate() {
            let (top, below) = col.split_at_mut(k);
            let first = if lower { j } else { 0 };
            <C32 as super::symmetric::SymmetricScalar>::update_column(
                &left[first..],
                ld,
                top,
                &mut below[first..m],
            );
        }
    };
    if m < 16 || k < 5 || n < 6 {
        return direct(right);
    }
    #[cfg(target_arch = "x86_64")]
    if active_simd_level() == super::SimdLevel::Avx512 {
        // SAFETY: both footprints checked above. The exclusive right
        // slice contains k input and m output pairs in each column.
        return unsafe {
            crate::kernel::gemm_avx512::z1m::product32(
                m,
                n,
                k,
                left.as_ptr().cast(),
                right.as_mut_ptr().cast(),
                ld,
                pool,
                lower,
            )
        };
    }
    // The real representation of a complex column is [re, im] followed
    // by [-im, re]. B and C already have the required interleaved layout.
    let mut a = EXPANDED.take();
    a.clear();
    let Some(len) = m.checked_mul(k).and_then(|n| n.checked_mul(4)) else {
        return direct(right);
    };
    if a.try_reserve_exact(len).is_err() {
        return direct(right);
    }
    a.resize(len, 0.);
    for (p, cols) in a.chunks_exact_mut(4 * m).enumerate() {
        let (re, im) = cols.split_at_mut(2 * m);
        for ((&z, r), i) in left[p * ld..][..m]
            .iter()
            .zip(re.chunks_exact_mut(2))
            .zip(im.chunks_exact_mut(2))
        {
            r.copy_from_slice(&[z.re, z.im]);
            i.copy_from_slice(&[-z.im, z.re]);
        }
    }
    let b = right.as_mut_ptr().cast::<f32>();
    // Skip full blocks above the diagonal, leaving a small amount of
    // redundant work in each diagonal block to keep the SGEMMs wide.
    let width = if lower { 128 } else { n };
    for j in (0..n).step_by(width) {
        let w = width.min(n - j);
        let first = if lower { j } else { 0 };
        // SAFETY: the checks above cover n strided columns of k + m
        // pairs. B reads the first k, C writes only rows k+first..k+m.
        // Each separate A column also has at least m complex rows.
        unsafe {
            let top = b.add(2 * j * ld);
            sgemm_sub_par_with_raw(
                active_simd_level(),
                GemmLayout::Nn,
                2 * (m - first),
                w,
                2 * k,
                a.as_ptr().add(2 * first),
                2 * m,
                top,
                2 * ld,
                top.add(2 * (k + first)),
                2 * ld,
                pool.map_or(1, DagPool::num_threads),
                |count, f| {
                    if let Some(pool) = pool {
                        pool.parallel_for_nested(count, f);
                    } else {
                        for i in 0..count {
                            f(i);
                        }
                    }
                },
            );
        }
    }
    if a.capacity() * size_of::<f32>() <= 4 * 1024 * 1024 {
        EXPANDED.set(a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_mixed_trsm_checks_offset_tail_and_schur_product() {
        let pool = DagPool::new(2);
        // A nonzero leading offset and a gap before the RHS exercise
        // inherited panels after a column delay. Never read the padding.
        for (start, width, trailing, nrhs) in [
            (0, 15, 2, 1),
            (3, 32, 16, 8),
            (11, 49, 39, 67),
            (2, 97, 17, 137),
            (6, 96, 0, 64),
        ] {
            let end = start + width;
            let m = end + trailing;
            let ld = m + 7;
            let cols = (end + 3)..(end + 3 + nrhs);
            let stop = (cols.end - 1) * ld + m;
            let mut f = vec![
                C32 {
                    re: f32::NAN,
                    im: f32::NAN
                };
                stop
            ];
            let value = |i, j| C32 {
                re: (((i * 17 + j * 7) % 31) as f32 - 15.) / 512.,
                im: (((i * 11 + j * 13) % 29) as f32 - 14.) / 512.,
            };
            for j in start..end {
                for i in j + 1..m {
                    f[j * ld + i] = C32::narrow(value(i, j).wide() * C32::L_SCALE);
                }
            }
            for j in cols.clone() {
                for i in start..m {
                    f[j * ld + i] = value(i + 29, j + 31);
                }
            }
            let mut expected: Vec<_> = f.iter().map(|z| z.wide()).collect();
            for c in cols.clone() {
                for j in start..end {
                    let x = expected[c * ld + j] * (1. / C32::L_SCALE);
                    expected[c * ld + j] = x;
                    for i in j + 1..m {
                        expected[c * ld + i] -= f[j * ld + i].wide() * x;
                    }
                }
            }
            for policy in [None, Some(&pool)] {
                let mut actual = f.clone();
                C32::finish(&mut actual, ld, m, start, end, cols.clone(), policy);
                for (j, (&got, want)) in actual.iter().zip(&expected).enumerate() {
                    if want.re.is_nan() {
                        assert!(got.re.is_nan() && got.im.is_nan(), "padding at {j}");
                    } else {
                        assert!(
                            (got.wide() - *want).maxabs()
                                < if cols.contains(&(j / ld)) && j % ld < end {
                                    5e-8 / C32::L_SCALE
                                } else {
                                    5e-8
                                },
                            "width={width} index={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_column_update_matches_sequential_subtraction() {
        for len in [0, 1, 7, 16, 17, 23, 24, 25, 117] {
            for k in [0, 1, 3, 4, 5, 7, 9, 20, 33] {
                let ld = len + 5;
                let entry = |i: usize| C32 {
                    re: ((i + 1) as f32).sin(),
                    im: ((i * 3) as f32).cos(),
                };
                let a: Vec<_> = (0..k * ld).map(entry).collect();
                let w: Vec<_> = (0..k).map(|p| entry(p + 500)).collect();
                let mut d: Vec<_> = (0..len).map(|p| entry(p + 700)).collect();
                let mut expected = d.clone();
                for (p, &x) in w.iter().enumerate() {
                    C32::subtract(&a[p * ld..p * ld + len], &mut expected, x);
                }
                <C32 as super::super::symmetric::SymmetricScalar>::update_column(
                    &a, ld, &w, &mut d,
                );
                assert!(d == expected, "len={len}, k={k}");
            }
        }
    }

    #[test]
    fn stored_pivot_remains_normal_after_splitting() {
        let scale = C32::L_SCALE * f64::from(f32::MIN_POSITIVE);
        let small = C32::narrow(Z::from(0.5 * scale));
        let ok = C32::narrow(Z::from(4. * scale));
        let opts = LuOptions::default();
        assert!(small.protected(scale, &opts, &mut 0).is_err());
        let d = ok.protected(scale, &opts, &mut 0).unwrap().upper();
        assert!(d.re.is_normal());
        let mut col = [ok];
        C32::divide(&mut col, d);
        assert_eq!(col[0].wide(), Z::from(C32::L_SCALE));
        let sub = C32::from(f32::from_bits(4));
        let mut col = [sub];
        C32::divide(&mut col, sub);
        assert_eq!(col[0].wide(), Z::ONE);
    }

    #[test]
    fn mixed_panel_leaves_inherited_padding_and_trailing_storage_untouched() {
        let pool = DagPool::new(2);
        let m = 43;
        let ld = 3 * m;
        let guard = C32 {
            re: 1. + f32::EPSILON,
            im: -1e-34,
        };
        let mut f = vec![guard; ld * m + 7];
        for j in 0..m {
            f[j * ld..j * ld + m].fill(C32 {
                re: -0.02,
                im: 0.01,
            });
            f[j * ld + j] = C32::from(2.);
        }
        let mut rows = (0..m).collect::<Vec<_>>();
        let mut cols = rows.clone();
        let k = super::super::panel_from(
            &mut f,
            ld,
            &mut rows,
            &mut cols,
            m,
            true,
            &vec![1.; m],
            None,
            &LuOptions::default(),
            &mut 0,
            Some(&pool),
            0,
        )
        .unwrap();
        assert_eq!(k, m);
        for col in f[..ld * m].chunks_exact(ld) {
            assert!(col[m..].iter().all(|&z| z == guard));
        }
        assert!(f[ld * m..].iter().all(|&z| z == guard));
    }

    #[test]
    fn complex_single_strided_updates_across_pack_boundaries() {
        let pool = DagPool::new(2);
        // k=257 splits the expanded K length 514 at an odd boundary
        // unless the scheduler aligns it to a complete complex pair.
        for (m, n, k) in [
            (7, 5, 3),
            (16, 6, 5),
            (23, 8, 11),
            (24, 9, 96),
            (25, 16, 257),
            (143, 49, 35),
            (151, 65, 259),
            (193, 193, 21),
        ] {
            let ld = m + k + 5;
            let make = |t: usize| C32 {
                re: (t.wrapping_mul(13) % 17) as f32 * 0.125 - 1.,
                im: (t.wrapping_mul(7) % 19) as f32 * 0.125 - 1.,
            };
            let a: Vec<_> = (0..(k - 1) * ld + m).map(make).collect();
            let input: Vec<_> = (0..(n - 1) * ld + k + m).map(|t| make(t + 29)).collect();
            let mut reference = input.clone();
            for j in 0..n {
                for p in 0..k {
                    let b = input[j * ld + p];
                    for i in 0..m {
                        let c = &mut reference[j * ld + k + i];
                        let z = a[p * ld + i].mul(b);
                        c.re -= z.re;
                        c.im -= z.im;
                    }
                }
            }
            for pool in [None, Some(&pool)] {
                for lower in [false, true] {
                    let mut right = input.clone();
                    update(m, n, k, &a, &mut right, ld, pool, lower);
                    for (i, (x, y)) in reference.iter().zip(right).enumerate() {
                        if lower && (k..k + i / ld).contains(&(i % ld)) {
                            continue;
                        }
                        assert_eq!(
                            (x.re, x.im),
                            (y.re, y.im),
                            "{m}x{n}x{k} at {i}, lower={lower}"
                        );
                    }
                }
            }
        }
    }
}
