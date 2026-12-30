//! Real arithmetic for an exactly real subtree of a complex solve.
//! The pivot protocol, permutations and delay handling are shared with
//! complex LU. Only storage and dense arithmetic change.
use super::{
    DagPool, LuError, LuOptions, PivotScalar, Z, check, guard, symmetric::SymmetricScalar,
};
use crate::kernel::{
    active_simd_level,
    dense_lu::{
        dgemv_n_sub, dtrsm_left_lower_unit, dtrsm_left_lower_unit_par, scale_real_column,
        scale_real_column_f32, sgemv_n_sub, strsm_left_lower_unit, strsm_left_lower_unit_par,
        subtract_real_column, subtract_real_column_f32,
    },
    gemm_avx512::{GemmLayout, dgemm_sub_par_with_raw, sgemm_sub_par_with_raw},
};

fn protect_double(v: f64, scale: f64, opts: &LuOptions, tiny: &mut usize) -> Result<f64, LuError> {
    guard(v.wide(), scale, opts, tiny).map(|p| p.re)
}

fn protect_single(v: f32, scale: f64, _: &LuOptions, _: &mut usize) -> Result<f32, LuError> {
    super::mixed::guard32(v.wide(), scale)?;
    Ok(v)
}

// Use the native dense kernels of each precision. Both variants must
// address the same strided panel and skip the same triangular regions.
macro_rules! real_panel {
    ($ty:ty, $update:ident, $protect:ident, $subtract:ident, $scale:ident,
     $trsm:ident, $trsm_par:ident, $gemv:ident, $gemm:ident) => {
        impl PivotScalar for $ty {
            #[inline]
            fn wide(self) -> Z {
                Z::from(f64::from(self))
            }

            fn protected(
                self,
                scale: f64,
                opts: &LuOptions,
                tiny: &mut usize,
            ) -> Result<Self, LuError> {
                $protect(self, scale, opts, tiny)
            }

            fn subtract(x: &[Self], y: &mut [Self], alpha: Self) {
                $subtract(x, y, alpha);
            }

            fn divide(x: &mut [Self], alpha: Self) {
                let r = alpha.recip();
                if r.is_normal() {
                    $scale(x, r);
                } else {
                    for z in x {
                        *z /= alpha;
                    }
                }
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
                if start == end || cols.is_empty() {
                    return;
                }
                let (k, n) = (end - start, cols.len());
                let (left, rest) = f.split_at_mut(cols.start * ld);
                let right = &mut rest[start..(n - 1) * ld + m];
                let l = &left[start * ld + start..];
                if let Some(p) = pool {
                    $trsm_par(k, n, l, ld, right, ld, p);
                } else {
                    $trsm(k, n, l, ld, right, ld);
                }
                $update(m - end, n, k, &l[k..], ld, right, pool, false);
            }
        }

        impl SymmetricScalar for $ty {
            #[inline]
            fn form_u(self, b: Self) -> Self {
                self * b
            }
            fn conjugate(self) -> Self {
                self
            }
            fn real_part(self) -> Self {
                self
            }
            fn update_column(a: &[Self], ld: usize, weights: &[Self], dst: &mut [Self]) {
                $gemv(dst.len(), weights.len(), a, ld, weights, dst);
            }
            fn lower_update(
                n: usize,
                k: usize,
                a: &[Self],
                ld: usize,
                b: &mut [Self],
                pool: &DagPool,
            ) {
                $update(n, n, k, a, ld, b, Some(pool), true);
            }
        }

        // B and C share columns. For a lower update skip all rows above
        // each diagonal strip. Entries above its diagonal are not consumed.
        #[allow(clippy::too_many_arguments)]
        fn $update(
            m: usize,
            n: usize,
            k: usize,
            a: &[$ty],
            ld: usize,
            b: &mut [$ty],
            pool: Option<&DagPool>,
            lower: bool,
        ) {
            if m == 0 || n == 0 || k == 0 {
                return;
            }
            check(m, k, a, ld);
            check(k + m, n, b, ld);
            assert!(!lower || m == n);
            let stride = if lower { 128 } else { n };
            let p = b.as_mut_ptr();
            for j in (0..n).step_by(stride) {
                let i = if lower { j } else { 0 };
                // SAFETY: the checked footprint of A contains rows i..m of each
                // of k columns. Each B column has k input rows followed by m
                // distinct output rows, so no input aliases a write.
                unsafe {
                    let top = p.add(j * ld);
                    $gemm(
                        active_simd_level(),
                        GemmLayout::Nn,
                        m - i,
                        (n - j).min(stride),
                        k,
                        a.as_ptr().add(i),
                        ld,
                        top,
                        ld,
                        top.add(k + i),
                        ld,
                        pool.map_or(1, DagPool::num_threads),
                        |count, job| {
                            if let Some(pool) = pool {
                                pool.parallel_for_nested(count, job);
                            } else {
                                for t in 0..count {
                                    job(t);
                                }
                            }
                        },
                    );
                }
            }
        }
    };
}

real_panel!(
    f64,
    update,
    protect_double,
    subtract_real_column,
    scale_real_column,
    dtrsm_left_lower_unit,
    dtrsm_left_lower_unit_par,
    dgemv_n_sub,
    dgemm_sub_par_with_raw
);
real_panel!(
    f32,
    update32,
    protect_single,
    subtract_real_column_f32,
    scale_real_column_f32,
    strsm_left_lower_unit,
    strsm_left_lower_unit_par,
    sgemv_n_sub,
    sgemm_sub_par_with_raw
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_schur_updates_preserve_the_input_rows_and_strides() {
        let pool = DagPool::new(2);
        for (m, n, k) in [(7, 9, 3), (145, 145, 67), (384, 384, 13), (65, 33, 96)] {
            let ld = m + k + 1;
            let make = |i: usize| ((i * 3389 % 151) as f64 - 75.) / 64.;
            let a: Vec<_> = (0..(k - 1) * ld + m).map(make).collect();
            let input: Vec<_> = (0..(n - 1) * ld + k + m).map(|i| make(7 + i)).collect();
            for lower in [false, true] {
                if lower && m != n {
                    continue;
                }
                let mut out = input.clone();
                update(m, n, k, &a, ld, &mut out, Some(&pool), lower);
                let a32: Vec<_> = a.iter().map(|&v| v as f32).collect();
                let mut out32: Vec<_> = input.iter().map(|&v| v as f32).collect();
                update32(m, n, k, &a32, ld, &mut out32, Some(&pool), lower);
                for (i, &z) in out.iter().enumerate() {
                    let (row, col) = (i % ld, i / ld);
                    let mut expected = input[i];
                    if row >= k && row < k + m {
                        if lower && row - k < col {
                            continue;
                        }
                        for p in 0..k {
                            expected -= a[p * ld + row - k] * input[col * ld + p];
                        }
                    }
                    assert_eq!(z, expected);
                    assert_eq!(f64::from(out32[i]), expected);
                }
            }
        }
    }
}
