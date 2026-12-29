//! Complex single-precision multifrontal preconditioner. The factor and
//! Schur update are computed in FP32, then widened for triangular solves,
//! assembly into parent fronts and refinement against the original matrix.
use super::{DagPool, LuError, LuOptions, PivotScalar, Z, panel_from};
use crate::kernel::{
    active_simd_level,
    gemm_avx512::{GemmLayout, sgemm_sub_par_with_raw},
};
use crate::parallel::for_chunks_mut;
use std::cell::Cell;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct C32 {
    re: f32,
    im: f32,
}
impl C32 {
    #[inline]
    fn narrow(z: Z) -> Self {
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

thread_local! {
    static FRONT: Cell<Vec<C32>> = const { Cell::new(Vec::new()) };
    static EXPANDED: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

// A nested job may execute a second front while this one is still live.
// Take ownership until the last worker has finished with the workspace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn panel32(
    f: &mut [Z],
    ld: usize,
    rows: &mut [usize],
    cols: &mut [usize],
    candidates: usize,
    root: bool,
    scale: &[f64],
    row_max: Option<&[f64]>,
    opts: &LuOptions,
    pool: &DagPool,
    symmetric: bool,
) -> Result<(usize, bool), LuError> {
    let m = rows.len();
    super::check(m, m, f, ld);
    if m == 0 {
        return Ok((0, symmetric));
    }
    let mut work = FRONT.take();
    // An inherited slab can have a much larger leading dimension. Touch
    // only the active square and, for LDL^T, only the lower half. At a
    // root pivot switch the kernel reconstructs the missing upper half.
    let stride = if m % 512 == 0 { m + 8 } else { m };
    let size = stride
        .checked_mul(m)
        .ok_or_else(|| LuError::AllocationFailed("complex FP32 front overflow".into()))?;
    work.try_reserve_exact(size.saturating_sub(work.len()))
        .map_err(|_| LuError::AllocationFailed("complex FP32 front".into()))?;
    work.resize(size, C32::default());
    let width = if size >= 131072 && pool.has_idle_workers() {
        m.div_ceil(2 * pool.num_threads()).max(4)
    } else {
        m
    };
    for_chunks_mut(pool, &mut work, width * stride, |off, part| {
        for (i, col) in part.chunks_exact_mut(stride).enumerate() {
            let j = off / stride + i;
            let first = if symmetric { j } else { 0 };
            for (dst, &v) in col[first..m].iter_mut().zip(&f[j * ld + first..j * ld + m]) {
                *dst = C32::narrow(v);
            }
        }
    });
    let result = if symmetric {
        super::symmetric_panel::<_, false>(
            &mut work, stride, rows, cols, candidates, root, scale, row_max, opts, &mut 0, pool,
        )?
    } else {
        (
            panel_from(
                &mut work,
                stride,
                rows,
                cols,
                candidates,
                root,
                scale,
                row_max,
                opts,
                &mut 0,
                Some(pool),
                0,
            )?,
            false,
        )
    };
    for_chunks_mut(pool, &mut f[..(m - 1) * ld + m], width * ld, |off, part| {
        for (i, col) in part.chunks_mut(ld).enumerate() {
            let j = off / ld + i;
            let first = if result.1 { j } else { 0 };
            for (z, &v) in col[first..m]
                .iter_mut()
                .zip(&work[j * stride + first..j * stride + m])
            {
                *z = v.wide();
            }
        }
    });
    if work.capacity() * size_of::<C32>() <= 8 * 1024 * 1024 {
        FRONT.set(work);
    }
    Ok(result)
}

impl super::symmetric::SymmetricScalar for C32 {
    #[inline]
    fn product(self, b: Self) -> Self {
        self.mul(b)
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
        for (i, &w) in weights.iter().enumerate() {
            Self::subtract(&a[i * ld..i * ld + dst.len()], dst, w);
        }
    }

    fn lower_update(n: usize, k: usize, a: &[Self], ld: usize, b: &mut [Self], pool: &DagPool) {
        update(n, n, k, a, b, ld, Some(pool), true);
    }
}

impl PivotScalar for C32 {
    #[inline]
    fn wide(self) -> Z {
        Z::new(self.re as f64, self.im as f64)
    }

    fn protected(self, scale: f64, _: &LuOptions, _: &mut usize) -> Result<Self, LuError> {
        let abs = self.wide().maxabs();
        // A pivot possibly formed by single-precision cancellation cannot
        // certify rank. Retry the full factorization in double precision.
        if abs <= (16. * f32::EPSILON as f64 * scale).max(f32::MIN_POSITIVE as f64)
            || !self.wide().is_finite()
        {
            return Err(LuError::NumericalBreakdown(
                "weak complex FP32 pivot".into(),
            ));
        }
        Ok(self)
    }

    fn divide(x: &mut [Self], alpha: Self) {
        let inv = Self::narrow(alpha.wide().recip());
        if inv.re.is_subnormal() || inv.im.is_subnormal() {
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
            return unsafe { sub_wide(x, y, alpha) };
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
            for col in part.chunks_mut(ld) {
                for j in 0..k {
                    let x = col[j];
                    Self::subtract(&l[j * ld + j + 1..j * ld + k], &mut col[j + 1..k], x);
                }
            }
        };
        if let Some(p) = pool.filter(|p| p.num_threads() > 1 && n >= 64 && k * n >= 6144) {
            let span = n.div_ceil(p.num_threads() * 2).clamp(24, 128);
            crate::parallel::for_chunks_mut(p, right, span * ld, trsm);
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
unsafe fn sub_wide(x: &[C32], y: &mut [C32], alpha: C32) {
    use std::arch::x86_64::*;
    let a = _mm512_set1_ps(alpha.re);
    let b = _mm512_mask_blend_ps(0xaaaa, _mm512_set1_ps(alpha.im), _mm512_set1_ps(-alpha.im));
    let stop = x.len() / 8 * 8;
    for i in (0..stop).step_by(8) {
        // SAFETY: a full group contains eight repr(C) pairs of f32.
        unsafe {
            let p = y.as_mut_ptr().add(i).cast::<f32>();
            let u = _mm512_loadu_ps(x.as_ptr().add(i).cast());
            let v = _mm512_fnmadd_ps(u, a, _mm512_loadu_ps(p));
            _mm512_storeu_ps(p, _mm512_fmadd_ps(_mm512_permute_ps::<0xb1>(u), b, v));
        }
    }
    scalar_sub(&x[stop..], &mut y[stop..], alpha);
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
    super::check(m + k, n, right, ld);
    let direct = |right: &mut [C32]| {
        for (j, col) in right.chunks_mut(ld).take(n).enumerate() {
            let (top, below) = col.split_at_mut(k);
            let first = if lower { j } else { 0 };
            for (p, &x) in top.iter().enumerate() {
                C32::subtract(&left[p * ld..][first..m], &mut below[first..m], x);
            }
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
    fn mixed_panel_leaves_inherited_padding_and_trailing_storage_untouched() {
        let pool = DagPool::new(2);
        let m = 43;
        let ld = 3 * m;
        let guard = Z::new(1. + f64::EPSILON, -1e-70);
        let mut f = vec![guard; ld * m + 7];
        for j in 0..m {
            f[j * ld..j * ld + m].fill(Z::new(-0.02, 0.01));
            f[j * ld + j] = Z::from(2.);
        }
        let mut rows = (0..m).collect::<Vec<_>>();
        let mut cols = rows.clone();
        let k = panel32(
            &mut f,
            ld,
            &mut rows,
            &mut cols,
            m,
            true,
            &vec![1.; m],
            None,
            &LuOptions::default(),
            &pool,
            false,
        )
        .unwrap();
        assert_eq!(k, (m, false));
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
