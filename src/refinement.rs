//! A normwise pass can hide an equation with a tiny right-hand side. On
//! suspect columns, estimate max_i |r_i| / (|b| + |op(A)| |x|)_i on the
//! original CSC matrix. The normwise tolerance remains an acceptance gate.

// Asking ordinary binary64 sparse products to resolve a much smaller relative
// error in every equation can trigger corrections for summation noise alone.
pub(crate) fn row_target(tol: f64) -> f64 {
    tol.max(1e-10)
}

/// A correction can shrink both sides of an equation by orders of
/// magnitude while its relative error rounds to within a few ulps of
/// one. For ratios indistinguishable at this precision,
/// allow another step only on a substantial drop in the largest residual
/// among the equations still above the row target.
#[derive(Clone, Copy, Default)]
pub(crate) struct RowError {
    pub relative: f64,
    unresolved: f64,
}

impl RowError {
    pub const INVALID: Self = Self {
        relative: f64::INFINITY,
        unresolved: f64::INFINITY,
    };

    fn include(&mut self, residual: f64, relative: f64, tol: f64) {
        self.relative = self.relative.max(relative);
        if relative > tol {
            self.unresolved = self.unresolved.max(residual);
        }
    }

    pub fn improves(self, prior: Self) -> bool {
        self.relative < prior.relative
            || (self.relative.is_finite()
                && self.relative <= prior.relative * (1. + 32. * f64::EPSILON)
                && self.unresolved < 0.5 * prior.unresolved)
    }
}

pub(crate) fn correction_cutoff(tol: f64) -> f64 {
    0.01 * tol
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn row_scales<T: Copy>(
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    x: &[T],
    b: &[T],
    transpose: bool,
    tol: f64,
    residual: impl Fn(usize) -> f64,
    abs: impl Fn(T) -> f64,
    scale: &mut [f64],
) {
    for (s, &bi) in scale.iter_mut().zip(b) {
        *s = abs(bi);
    }
    for j in 0..x.len() {
        let span = col_ptr[j]..col_ptr[j + 1];
        if transpose {
            // In a transposed solve one column is an entire equation.
            // A partial sum suffices to rule out a large row error.
            let r = residual(j);
            let mut s = scale[j];
            for p in span {
                // At equality the rounded product may be a hair above
                // the true bound, even though division gives r / s > tol.
                if r == 0. || r < tol * s {
                    break;
                }
                s += abs(values[p]) * abs(x[row_idx[p]]);
            }
            scale[j] = s;
        } else {
            let xj = abs(x[j]);
            if xj == 0. {
                continue;
            }
            for p in span {
                scale[row_idx[p]] += abs(values[p]) * xj;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn row_error<T: Copy>(
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    x: &[T],
    b: &[T],
    transpose: bool,
    tol: f64,
    residual: impl Fn(usize) -> f64,
    abs: impl Fn(T) -> f64,
    scale: &mut [f64],
) -> RowError {
    // Partial scales from transposed products must also support the
    // tighter cutoff for restricted corrections.
    row_scales(
        col_ptr,
        row_idx,
        values,
        x,
        b,
        transpose,
        correction_cutoff(tol),
        &residual,
        &abs,
        scale,
    );
    let mut worst = RowError::default();
    let mut overflow = false;
    for (i, &den) in scale.iter().enumerate() {
        let r = residual(i);
        if !r.is_finite() || den.is_nan() {
            return RowError::INVALID;
        }
        // Even a subnormal right-hand side can be wholly unsatisfied.
        // Leave an exact zero alone, including the empty 0/0 equation.
        if r == 0. {
            continue;
        }
        if den.is_finite() {
            worst.include(r, r / den, tol);
        } else {
            overflow = true;
        }
    }
    if overflow {
        // Only overflowing rows need another pass. Scale the larger factor
        // first so even MAX * min_subnormal retains its contribution.
        // Keep ordinary scales intact for the correction mask. For the
        // overflowing rows MAX remains a conservative lower bound on the
        // unscaled denominator.
        let mut scaled = vec![0.; scale.len()];
        for (i, &s) in scale.iter().enumerate() {
            if s.is_infinite() {
                let v = abs(b[i]);
                if !v.is_finite() {
                    return RowError::INVALID;
                }
                scaled[i] = v / f64::MAX;
            }
        }
        for j in 0..x.len() {
            for p in col_ptr[j]..col_ptr[j + 1] {
                let i = row_idx[p];
                let (d, k) = if transpose { (j, i) } else { (i, j) };
                if scale[d].is_infinite() {
                    let u = abs(values[p]);
                    let v = abs(x[k]);
                    if !u.is_finite() || !v.is_finite() {
                        return RowError::INVALID;
                    }
                    scaled[d] += (u.max(v) / f64::MAX) * u.min(v);
                }
            }
        }
        for (i, den) in scale.iter_mut().enumerate() {
            if den.is_infinite() {
                *den = f64::MAX;
                // The sum of finite terms can overflow even in scaled
                // units, in which case every finite residual is negligible.
                if scaled[i] > 0. {
                    let r = residual(i);
                    worst.include(r, (r / f64::MAX) / scaled[i], tol);
                }
            }
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_error_preserves_scales_for_correction_mask() {
        let mut scales = [0.; 3];
        let r = [1e294, 0., 1e-20];
        let error = row_error(
            &[0, 1, 2, 3],
            &[0, 1, 2],
            &[1e308, 1., 1.],
            &[1. - 1e-14, 1., 0.],
            &[1e308, 1., 1e-20],
            false,
            1e-10,
            |i| r[i],
            f64::abs,
            &mut scales,
        );
        assert_eq!(error.relative, 1.);
        assert_eq!(scales, [f64::MAX, 2., 1e-20]);
        assert!(r[0] <= 1e-12 * scales[0]);
    }

    #[test]
    fn transpose_partial_bound_at_a_rounding_boundary() {
        let b = 1.5 + f64::EPSILON;
        let tol = b * 2_f64.powi(-33);
        let r = tol * b;
        assert!(r / b > tol);
        let error = row_error(
            &[0, 1],
            &[0],
            &[100.],
            &[1.],
            &[b],
            true,
            tol,
            |_| r,
            f64::abs,
            &mut [0.],
        );
        assert!(error.relative <= tol);
    }

    #[test]
    fn componentwise_extremes() {
        let measure = |a: f64, b: f64, r: f64| {
            row_error(
                &[0, 1],
                &[0],
                &[a],
                &[1.],
                &[b],
                false,
                1e-10,
                |_| r,
                f64::abs,
                &mut [0.],
            )
            .relative
        };
        assert_eq!(measure(0., 0., 0.), 0.);
        assert_eq!(measure(0., f64::from_bits(1), f64::from_bits(1)), 1.);
        assert_eq!(measure(0., 0., 1e-319), f64::INFINITY);
        assert_eq!(measure(f64::INFINITY, 1., 1.), f64::INFINITY);
        assert_eq!(measure(f64::MAX, f64::MAX, f64::MAX), 0.5);
        assert_eq!(measure(0., 1., f64::NAN), f64::INFINITY);
    }
}
