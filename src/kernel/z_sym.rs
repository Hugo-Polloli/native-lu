//! Thresholded LDL^T or LDL^H on a symmetric or Hermitian front.
//! A front assembled from only one triangle of a nearly symmetric matrix
//! is used as a preconditioner under the caller's residual guard.
//! A weak diagonal is delayed in both dimensions. At a root we can switch
//! the remaining Schur complement to row-pivoted LU without restarting.
use super::{DagPool, LuError, LuOptions, PivotScalar, Z, panel_from, update_below};
use crate::kernel::zvec;

const MAX_SYM_BLOCK: usize = 64;

fn swap_lower<T: SymmetricScalar, const ADJOINT: bool>(
    f: &mut [T],
    ld: usize,
    m: usize,
    a: usize,
    b: usize,
) {
    if a == b {
        return;
    }
    debug_assert!(a < b);
    f.swap(a * ld + a, b * ld + b);
    for j in 0..a {
        f.swap(j * ld + a, j * ld + b)
    }
    for j in a + 1..b {
        let u = a * ld + j;
        let v = j * ld + b;
        f.swap(u, v);
        if ADJOINT {
            f[u] = f[u].conjugate();
            f[v] = f[v].conjugate();
        }
    }
    if ADJOINT {
        f[a * ld + b] = f[a * ld + b].conjugate();
    }
    for j in b + 1..m {
        f.swap(a * ld + j, b * ld + j)
    }
}

// D L^T is materialized in the otherwise unused upper rows. For the
// trailing submatrix only its lower half will be consumed by the parent.
fn finish<T: SymmetricScalar, const ADJOINT: bool>(
    f: &mut [T],
    ld: usize,
    m: usize,
    start: usize,
    end: usize,
    pool: &DagPool,
) {
    if end == m || start == end {
        return;
    }
    let n = m - end;
    let k = end - start;
    let (left, right) = f[..(m - 1) * ld + m].split_at_mut(end * ld);
    assert!(k <= MAX_SYM_BLOCK);
    let mut d = [T::default(); MAX_SYM_BLOCK];
    for j in 0..k {
        d[j] = left[(start + j) * ld + (start + j)];
    }
    let fill = |off: usize, part: &mut [T]| {
        for (i, col) in part.chunks_mut(ld).enumerate() {
            let row = end + off / ld + i;
            for j in 0..k {
                let z = left[(start + j) * ld + row];
                col[start + j] = if ADJOINT { z.conjugate() } else { z }.form_u(d[j]);
            }
        }
    };
    if k * n >= 16384 && pool.num_threads() > 1 {
        let w = n.div_ceil(pool.num_threads()).clamp(32, 128);
        crate::parallel::for_chunks_mut(pool, right, w.saturating_mul(ld), fill);
    } else {
        fill(0, right);
    }
    let a = &left[start * ld + end..];
    let b = &mut right[start..];
    T::lower_update(n, k, a, ld, b, pool);
}

pub(crate) trait SymmetricScalar: PivotScalar + Send + Sync {
    // Form a stored upper entry from a stored (possibly conjugated)
    // multiplier and diagonal. The product includes the multiplier scale.
    fn form_u(self, b: Self) -> Self;
    fn conjugate(self) -> Self;
    fn real_part(self) -> Self;
    fn update_column(a: &[Self], ld: usize, weights: &[Self], dst: &mut [Self]);
    fn lower_update(n: usize, k: usize, a: &[Self], ld: usize, b: &mut [Self], pool: &DagPool);
}

impl SymmetricScalar for Z {
    #[inline]
    fn form_u(self, b: Self) -> Self {
        self * b
    }
    fn conjugate(self) -> Self {
        self.conj()
    }
    fn real_part(self) -> Self {
        Z::from(self.re)
    }
    fn update_column(a: &[Self], ld: usize, weights: &[Self], dst: &mut [Self]) {
        zvec::sub_many(super::Coefficients::plain(a), ld, weights, dst);
    }
    fn lower_update(n: usize, k: usize, a: &[Self], ld: usize, b: &mut [Self], pool: &DagPool) {
        super::check(n, k, a, ld);
        super::check(n + k, n, b, ld);
        #[cfg(target_arch = "x86_64")]
        if super::active_simd_level() == super::SimdLevel::Avx512 && n >= 12 && k >= 4 {
            let p = b.as_mut_ptr();
            // SAFETY: the checked m by m front contains an n by k panel on
            // the left. The right n columns hold k input and n output rows,
            // disjoint even though they have the same leading dimension.
            unsafe {
                crate::kernel::gemm_avx512::z1m::product(
                    n,
                    n,
                    k,
                    a.as_ptr(),
                    ld,
                    p,
                    ld,
                    p.add(k),
                    ld,
                    Some(pool),
                    true,
                )
            }
        } else {
            update_below(n, n, k, a, ld, b, ld, Some(pool));
        }
        #[cfg(not(target_arch = "x86_64"))]
        update_below(n, n, k, a, ld, b, ld, Some(pool));
    }
}

/// Return the elimination count and whether the upper triangle is implicit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn symmetric_panel<T: SymmetricScalar, const ADJOINT: bool>(
    f: &mut [T],
    ld: usize,
    rows: &mut [usize],
    cols: &mut [usize],
    candidates: usize,
    root: bool,
    scale: &[f64],
    row_max: Option<&[f64]>,
    opts: &LuOptions,
    tiny: &mut usize,
    pool: &DagPool,
) -> Result<(usize, bool), LuError> {
    let m = rows.len();
    assert!(cols.len() == m && candidates <= m);
    super::check(m, m, f, ld);
    debug_assert_eq!(rows, cols);
    // Keep the remaining part of a rejected column pristine until we know
    // whether to delay it. Accepted columns form a single rank-k update.
    let mut col = vec![T::default(); m];
    let mut weights = [T::default(); MAX_SYM_BLOCK];
    let (mut k, mut end) = (0, candidates);
    while k < end {
        let start = k;
        let limit = (k + if m - k >= 384 { MAX_SYM_BLOCK } else { 24 }).min(end);
        while k < limit {
            col[k..].copy_from_slice(&f[k * ld + k..k * ld + m]);
            for j in start..k {
                let z = f[j * ld + k];
                weights[j - start] = if ADJOINT { z.conjugate() } else { z }.form_u(f[j * ld + j]);
            }
            T::update_column(
                &f[start * ld + k..],
                ld,
                &weights[..k - start],
                &mut col[k..],
            );
            if ADJOINT && col[k].wide().is_finite() {
                col[k] = col[k].real_part();
            }
            let (max, half) = super::column_max(&col[k..])?;
            let pivot = if half {
                (col[k].wide() * 0.5).abs1()
            } else {
                col[k].wide().abs1()
            };
            if col[k].wide() == Z::ZERO || pivot < opts.pivot_tol * max {
                break;
            }
            let d = col[k].protected(scale[cols[k]], opts, tiny)?.upper();
            col[k] = d;
            T::divide(&mut col[k + 1..], d);
            f[k * ld + k..k * ld + m].copy_from_slice(&col[k..]);
            k += 1;
        }
        finish::<T, ADJOINT>(f, ld, m, start, k, pool);
        if ADJOINT {
            // A Hermitian Schur complement has a real diagonal. Strip
            // only roundoff after checking both components for overflow.
            for j in k..m {
                let d = &mut f[j * ld + j];
                if !d.wide().is_finite() {
                    return Err(LuError::NumericalBreakdown(
                        "nonfinite Hermitian diagonal".into(),
                    ));
                }
                *d = d.real_part();
            }
        }
        if k < limit {
            if root {
                // Expand U=D L^T above the accepted diagonal. Reflect the
                // uneliminated block, then pivot only the remaining columns.
                for j in 0..m {
                    for i in j + 1..m {
                        let mut value = f[j * ld + i];
                        if ADJOINT {
                            value = value.conjugate();
                        }
                        f[i * ld + j] = if j < k {
                            value.form_u(f[j * ld + j])
                        } else {
                            value
                        };
                    }
                }
                let done = panel_from(
                    f,
                    ld,
                    rows,
                    cols,
                    candidates,
                    root,
                    scale,
                    row_max,
                    opts,
                    tiny,
                    Some(pool),
                    k,
                )?;
                return Ok((done, false));
            }
            end -= 1;
            swap_lower::<T, ADJOINT>(f, ld, m, k, end);
            rows.swap(k, end);
            cols.swap(k, end);
        }
    }
    Ok((k, true))
}
