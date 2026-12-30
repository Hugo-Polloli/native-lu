//! Row panels for a narrow block of complex right-hand sides. Stream the
//! original factor in either direction and broadcast each coefficient across
//! RHS columns. No transpose temporary or expansion into a real matrix.
use super::{Coefficients as View, DagPool, Stored, Z, check};
use crate::kernel::zvec;

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Row<const W: usize>(pub [Z; W]);
impl<const W: usize> Default for Row<W> {
    fn default() -> Self {
        Self([Z::ZERO; W])
    }
}
impl<const W: usize> std::ops::AddAssign for Row<W> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for (u, v) in self.0.iter_mut().zip(rhs.0) {
            *u += v;
        }
    }
}
impl<const W: usize> Row<W> {
    #[inline]
    pub(crate) fn divide(&mut self, d: Z) {
        zvec::divide(&mut self.0, d);
    }
}

#[inline]
fn direct<F: Stored, const W: usize>(
    a: View<'_, F>,
    ld: usize,
    x: &[Row<W>],
    y: &mut [Row<W>],
    t: bool,
) {
    for (i, dst) in y.iter_mut().enumerate() {
        for (p, src) in x.iter().enumerate() {
            let alpha = a.at(if t { i * ld + p } else { p * ld + i });
            for j in 0..W {
                dst.0[j] -= alpha * src.0[j];
            }
        }
    }
}

// One or two ZMM registers per RHS row. Keep four destination rows live
// while streaming each source row once. A stripe of four complex entries
// spans a cache line. For A^T, all four streams are contiguous along K.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn stripe<F: Stored, const W: usize, const H: usize, const T: bool>(
    a: View<'_, F>,
    ld: usize,
    x: &[Row<W>],
    y: &mut [Row<W>],
) {
    use std::arch::x86_64::*;
    debug_assert!((W == 4 || W == 8) && H <= 4 && y.len() == H);
    let mut acc = [[_mm512_setzero_pd(); 2]; H];
    let sign = _mm512_set_epi64(0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN);
    for i in 0..H {
        for j in 0..W / 4 {
            // SAFETY: each load covers four complete repr(C) pairs.
            acc[i][j] = unsafe { _mm512_loadu_pd(y[i].0.as_ptr().add(4 * j).cast()) };
        }
    }
    for (p, src) in x.iter().enumerate() {
        for j in 0..W / 4 {
            // SAFETY: W is a multiple of four. Checked matrix footprint
            // covers H destination rows in either orientation.
            let v = unsafe { _mm512_loadu_pd(src.0.as_ptr().add(4 * j).cast()) };
            let r = _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(_mm512_permute_pd::<0x55>(v)),
                sign,
            ));
            for i in 0..H {
                let c = a.expand(unsafe {
                    *a.data
                        .get_unchecked(if T { i * ld + p } else { p * ld + i })
                });
                let z = _mm512_fnmadd_pd(_mm512_set1_pd(c.re), v, acc[i][j]);
                acc[i][j] = _mm512_fnmadd_pd(_mm512_set1_pd(c.im), r, z);
            }
        }
    }
    for i in 0..H {
        for j in 0..W / 4 {
            // SAFETY: exactly the same four complete pairs as the load.
            unsafe {
                _mm512_storeu_pd(y[i].0.as_mut_ptr().add(4 * j).cast(), acc[i][j]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn wide<F: Stored, const W: usize, const T: bool>(
    a: View<'_, F>,
    ld: usize,
    x: &[Row<W>],
    y: &mut [Row<W>],
) {
    // Limit simultaneously touched columns for non-transposed factors.
    let tile = if T { x.len() } else { 64 };
    for (u, src) in x.chunks(tile).enumerate() {
        for (v, dst) in y.chunks_mut(4).enumerate() {
            let (i, p) = (4 * v, tile * u);
            let block = a.slice(if T { i * ld + p } else { p * ld + i }..);
            // SAFETY: All strips are subsets of the checked rectangular
            // matrix. Even the shortest strip has its precise row count.
            unsafe {
                match dst.len() {
                    4 => stripe::<F, W, 4, T>(block, ld, src, dst),
                    3 => stripe::<F, W, 3, T>(block, ld, src, dst),
                    2 => stripe::<F, W, 2, T>(block, ld, src, dst),
                    1 => stripe::<F, W, 1, T>(block, ld, src, dst),
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// Y -= op(A) X. A is column-major and both dense panels are row-major.
pub(crate) fn update<F: Stored, const W: usize>(
    a: View<'_, F>,
    ld: usize,
    x: &[Row<W>],
    y: &mut [Row<W>],
    t: bool,
    pool: Option<&DagPool>,
) {
    if y.is_empty() || x.is_empty() {
        return;
    }
    let (m, k) = (y.len(), x.len());
    if t {
        check(k, m, a.data, ld);
    } else {
        check(m, k, a.data, ld);
    }
    let task = |off: usize, dst: &mut [Row<W>]| {
        let block = a.slice(if t { off * ld } else { off }..);
        #[cfg(target_arch = "x86_64")]
        if (W == 4 || W == 8) && super::active_simd_level() == super::SimdLevel::Avx512 {
            // SAFETY: level includes FMA. Each task holds exclusive full
            // output rows. The A offset is relative to the checked matrix.
            return unsafe {
                if t {
                    wide::<F, W, true>(block, ld, x, dst)
                } else {
                    wide::<F, W, false>(block, ld, x, dst)
                }
            };
        }
        direct(block, ld, x, dst, t);
    };
    if let Some(p) = pool.filter(|p| p.num_threads() > 1 && m >= 64 && m * k >= 16384) {
        let width = m.div_ceil(p.num_threads()).next_multiple_of(4).max(16);
        crate::parallel::for_chunks_mut(p, y, width, task);
    } else {
        task(0, y);
    }
}

/// In-place triangular solve. L has unit diagonal, U is non-unit.
/// Limit dependencies to a small diagonal block before updating the rest.
pub(crate) fn triangular<F: Stored, const W: usize>(
    a: View<'_, F>,
    ld: usize,
    b: &mut [Row<W>],
    lower: bool,
    t: bool,
    pool: Option<&DagPool>,
) {
    let n = b.len();
    if n == 0 {
        return;
    }
    check(n, n, a.data, ld);
    let forward = lower != t;
    let mut done = 0;
    while done < n {
        let k = (n - done).min(24);
        let start = if forward { done } else { n - done - k };
        let (before, tail) = b.split_at_mut(start);
        let (diag, after) = tail.split_at_mut(k);
        for j in 0..k {
            let i = if forward { j } else { k - 1 - j };
            let c = start + i;
            if !lower {
                diag[i].divide(a.at(c * ld + c));
            }
            if j + 1 == k {
                break;
            }
            let (src, dst, r) = if forward {
                let (s, d) = diag.split_at_mut(i + 1);
                (&s[i..], d, c + 1)
            } else {
                let (d, s) = diag.split_at_mut(i);
                (&s[..1], d, start)
            };
            let offset = if t { r * ld + c } else { c * ld + r };
            update(a.slice(offset..), ld, src, dst, t, None);
        }
        done += k;
        if done == n {
            break;
        }
        let (dst, r) = if forward { (after, done) } else { (before, 0) };
        let offset = if t { r * ld + start } else { start * ld + r };
        update(a.slice(offset..), ld, diag, dst, t, pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn z(i: usize, j: usize) -> Z {
        Z::new(
            ((19 * i + 7 * j + 5) % 53) as f64 / 31. - 0.5,
            ((13 * i + 23 * j + 9) % 29) as f64 / 17. - 0.75,
        )
    }

    fn panels<const W: usize>(pool: &DagPool) {
        let row = |i| Row::<W>(std::array::from_fn(|j| z(i, j)));
        for t in [false, true] {
            for &(m, k) in &[(1, 1), (3, 65), (6, 64), (9, 127), (131, 131)] {
                let (r, c) = if t { (k, m) } else { (m, k) };
                let ld = r + 3;
                // Exact extent, unaligned start, and poisoned padding.
                let mut a = vec![Z::new(f64::NAN, f64::NAN); 1 + (c - 1) * ld + r];
                for j in 0..c {
                    for i in 0..r {
                        a[1 + j * ld + i] = z(2 * i + 1, j + 1);
                    }
                }
                let x: Vec<_> = (0..k).map(row).collect();
                let mut y: Vec<_> = (0..m).map(row).collect();
                update(View::plain(&a[1..]), ld, &x, &mut y, t, Some(pool));
                for (i, dst) in y.iter().enumerate() {
                    for j in 0..W {
                        let mut expected = z(i, j);
                        for p in 0..k {
                            let coeff = if t {
                                z(2 * p + 1, i + 1)
                            } else {
                                z(2 * i + 1, p + 1)
                            };
                            expected -= coeff * z(p, j);
                        }
                        assert!((dst.0[j] - expected).norm() < 1e-11);
                    }
                }
            }

            for lower in [true, false] {
                let n = 53;
                let ld = n + 2;
                let mut a = vec![Z::new(f64::NAN, f64::NAN); (n - 1) * ld + n];
                let mut b = vec![Row::<W>::default(); n];
                for j in 0..n {
                    for i in 0..n {
                        if (lower && i < j) || (!lower && i > j) {
                            continue;
                        }
                        let c = if i == j {
                            if lower { Z::ONE } else { Z::new(4., -0.1) }
                        } else {
                            z(i, j) * Z::from(0.002)
                        };
                        if i != j || !lower {
                            a[j * ld + i] = c;
                        }
                        let (r, p) = if t { (j, i) } else { (i, j) };
                        for q in 0..W {
                            b[r].0[q] += c * z(p, q);
                        }
                    }
                }
                triangular(View::plain(&a), ld, &mut b, lower, t, Some(pool));
                for (i, dst) in b.iter().enumerate() {
                    for j in 0..W {
                        assert!((dst.0[j] - z(i, j)).norm() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn exact_panel_footprints_and_unit_diagonal() {
        for threads in [1, 2] {
            let pool = DagPool::new(threads);
            panels::<4>(&pool);
            panels::<8>(&pool);
        }
    }
}
