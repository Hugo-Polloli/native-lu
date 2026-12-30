//! A second check for a small pivot in a double-precision factor.
//!
//! With a nonzero pivot in row r and column c, solve A x = e_r and
//! A^T y = e_c. In exact arithmetic y^T A x = x_c = y_r. For a rank
//! loss, x and y instead approximate right and left null vectors. The
//! linear error terms vanish in the bilinear form, even when either
//! one-sided residual alone is inconclusive. Use a two-word sum so that
//! this cancellation does not happen inside the diagnostic itself.
//! This is a numerical rejection test, not an exact rank certificate.
use super::solve::{dd_add_pair, two_prod};
use crate::{C64 as Z, LuError};

#[derive(Default)]
struct Dot {
    hi: f64,
    lo: f64,
    lost: f64,
}

impl Dot {
    #[inline]
    fn add(&mut self, a: f64, x: f64, y: f64, scale: &mut f64) {
        if a == 0. || x == 0. || y == 0. {
            return;
        }
        let (ax, e) = two_prod(a, x);
        let (p, r) = two_prod(ax, y);
        const FULL_PRECISION: f64 = f64::MIN_POSITIVE * ((1_u64 << 54) as f64);
        if !p.is_finite() || !ax.is_finite() {
            *scale = f64::INFINITY;
            return;
        }
        // Below the normal range a product's low word may be rounded.
        // Bound the loss instead of disqualifying the entire projection
        // because of one far-away, exponentially decaying component.
        if ax.abs() < FULL_PRECISION || p.abs() < FULL_PRECISION {
            self.lost += 4.
                * f64::MIN_POSITIVE
                * (1.
                    + if ax.abs() < FULL_PRECISION {
                        y.abs()
                    } else {
                        0.
                    });
        }
        *scale += p.abs();
        (self.hi, self.lo) = dd_add_pair(self.hi, self.lo, p, e.mul_add(y, r));
    }

    fn result(&self) -> f64 {
        self.hi + self.lo
    }
}

#[derive(Default)]
struct Bilinear {
    re: Dot,
    im: Dot,
    magnitude: f64,
}

impl Bilinear {
    fn add(&mut self, a: Z, x: Z, y: Z) {
        let scale = &mut self.magnitude;
        self.re.add(a.re, x.re, y.re, scale);
        if a.im != 0. || x.im != 0. || y.im != 0. {
            self.re.add(-a.im, x.im, y.re, scale);
            self.re.add(-a.im, x.re, y.im, scale);
            self.re.add(-a.re, x.im, y.im, scale);
            self.im.add(a.im, x.re, y.re, scale);
            self.im.add(a.re, x.im, y.re, scale);
            self.im.add(a.re, x.re, y.im, scale);
            self.im.add(-a.im, x.im, y.im, scale);
        }
    }

    // The two inverse entries must agree. Require both a second-order
    // cancellation and an inferred pivot below the ordinary strict floor.
    fn confirms_loss(&self, x: Z, y: Z, relative_pivot: f64) -> bool {
        const EPS: f64 = f64::EPSILON;
        let s = x.maxabs().min(y.maxabs());
        if !s.is_normal()
            || !x.is_finite()
            || !y.is_finite()
            || (x - y).maxabs() > s * 1e-5
            || !self.magnitude.is_normal()
        {
            return false;
        }
        let d = Z::new(self.re.result(), self.im.result());
        let bound = d.maxabs() + self.re.lost.max(self.im.lost);
        d.is_finite()
            && bound <= self.magnitude * (EPS * EPS.sqrt())
            && bound <= s * 1e-5
            && bound / s * relative_pivot <= 2.8e-15
    }
}

// The maximum absolute value in a saved panel is available during
// the copy. For M >= 1 an explicit update satisfies |L| |U| <= M².
// With an implicit upper the corresponding bound is (M M) M, with
// the same evaluation order as D(j) L(i,j) L(:,j). Taking the maximum
// over panels and dividing by the smallest column scale bounds every
// per-column estimate below, even when a delayed pivot changes fronts.
#[derive(Default)]
pub(crate) struct Peak(std::sync::atomic::AtomicU64);

impl Peak {
    pub(crate) fn include(&self, value: f64) {
        use std::sync::atomic::Ordering::Relaxed;
        let bits = value.abs().to_bits();
        if bits > self.0.load(Relaxed) {
            self.0.fetch_max(bits, Relaxed);
        }
    }
    pub(crate) fn value(&self) -> f64 {
        f64::from_bits(self.0.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub(crate) fn bound(&self, least: f64) -> f64 {
        if least > 0. && least.is_finite() && self.value().is_finite() {
            (self.value() / least).max(1.)
        } else {
            f64::INFINITY
        }
    }
}

// Track growth for each column along its update path. A long chain can
// amplify U or an intermediate Schur complement while D remains small.
// Unrelated branches can contain much smaller, genuine pivots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_growth<T: Copy>(
    rows: usize,
    cols: &[usize],
    k: usize,
    l: &[T],
    u: &[T],
    implicit: bool,
    magnitude: impl Fn(T) -> f64,
    scale: impl Fn(usize) -> f64,
    growth: &mut [f64],
) {
    if k == 0 {
        return;
    }
    let peak = |values: &[T]| {
        f64::from_bits(
            values
                .iter()
                .map(|&x| magnitude(x).to_bits())
                .max()
                .unwrap_or(0),
        )
    };
    // The largest earlier multiplier bounds the intermediate updates
    // including terms later cancelled by another column of this panel.
    let mut max_l = 1.0f64;
    let mut carry = 1.0f64;
    for (j, &c) in cols.iter().enumerate() {
        let hi = if implicit {
            (0..j.min(k))
                .map(|i| magnitude(l[i * rows + i]) * magnitude(l[i * rows + j]))
                .fold(0., f64::max)
        } else if j < k {
            peak(&l[j * rows..j * rows + j])
        } else {
            peak(&u[(j - k) * k..(j + 1 - k) * k])
        };
        let norm = scale(c);
        if hi > 0. {
            growth[c] = growth[c].max(carry);
            if norm > 0. && hi * max_l > norm * growth[c] {
                growth[c] = ((hi * max_l) / norm).min(f64::MAX);
            }
        }
        if j < k {
            let d = magnitude(l[j * rows + j]);
            if norm > 0. && d > norm * growth[c] {
                growth[c] = (d / norm).min(f64::MAX);
            }
            carry = carry.max(growth[c]);
            max_l = max_l.max(peak(&l[j * rows + j + 1..(j + 1) * rows]));
        }
    }
}
#[derive(Clone, Copy)]
struct Candidate {
    row: usize,
    col: usize,
    relative: f64,
    score: f64,
    high_growth: bool,
}

pub(crate) struct Candidates([Option<Candidate>; 2]);

pub(super) fn growth_cutoff(pivot_tol: f64, n: usize) -> f64 {
    let tol = pivot_tol.max(f64::EPSILON);
    let second = if n <= PROBE_LIMIT { tol.min(0.5) } else { 0.5 };
    (1024. * f64::EPSILON / tol / second).min(1e-3)
}

impl Candidates {
    pub(crate) fn weakest(
        diagonals: impl Iterator<Item = (usize, usize, f64, f64)> + Clone,
        pr: &[usize],
        pc: &[usize],
        pivot_tol: f64,
        envelope: f64,
        calculate: impl FnOnce(&mut [f64]),
    ) -> Option<Self> {
        let mut result = [None::<Candidate>; 2];
        // Growth includes each column's upper entries and its preceding
        // multipliers. The allowance only schedules a pair of inverse
        // solves. It does not change the strict rank rejection floor.
        // A cancelled entry may be carried past another threshold
        // pivot before reaching the diagonal. Reserve that additional
        // amplification in the screening bound.
        let cutoff = growth_cutoff(pivot_tol, pc.len());
        // Use the same multiplication order as the precise test. All
        // factors are nonnegative. An infinite bound forces the exact
        // pass, including cases with extreme uniform input scales.
        if envelope.is_finite()
            && !diagonals
                .clone()
                .any(|(_, _, d, s)| d <= envelope * cutoff * s)
        {
            return None;
        }
        let mut peaks = vec![1.; pc.len()];
        calculate(&mut peaks);
        for (r, c, d, scale) in diagonals {
            let growth = peaks[c];
            if !scale.is_finite() || scale <= 0. {
                continue;
            }
            if d <= growth * cutoff * scale {
                let relative = d / scale;
                let score = relative / growth;
                if result[1].is_some_and(|p| p.score <= score) {
                    continue;
                }
                let candidate = Some(Candidate {
                    row: pr[r],
                    col: pc[c],
                    relative,
                    score,
                    high_growth: pivot_tol < 1. && growth * f64::EPSILON.sqrt() > 1.,
                });
                if result[0].is_none_or(|p| score < p.score) {
                    result[1] = result[0];
                    result[0] = candidate;
                } else {
                    result[1] = candidate;
                }
            }
        }
        result[0].map(|_| Self(result))
    }

    // Err(Singular) indicates an apparent rank loss. Ok(true) asks
    // for a single pass with full threshold partial pivoting.
    pub(crate) fn needs_repivot<T: Scalar>(
        self,
        n: usize,
        pool: Option<&crate::parallel::DagPool>,
        line_scale: impl Fn(usize, usize) -> f64 + Sync,
        solve: impl Fn(&[T], bool) -> Result<Vec<T>, LuError> + Sync,
        entries: impl Iterator<Item = (usize, usize, T)> + Clone + Sync,
    ) -> Result<bool, LuError> {
        // The inverse columns are independent until the coupled test.
        // On a large real problem allow the pool to share this work.
        // Complex panel solves already dispatch their own tree tasks.
        let mut results = [Ok((false, None)), Ok((false, None))];
        let assess = |i: usize| {
            let Some(pivot) = self.0[i] else {
                return Ok((false, None));
            };
            pivot.check(
                n,
                line_scale(pivot.row, pivot.col),
                &solve,
                entries.clone(),
                pool,
            )
        };
        if let Some(p) = pool.filter(|p| p.num_threads() > 1 && n >= 4096 && self.0[1].is_some()) {
            crate::parallel::for_chunks_mut(p, &mut results, 1, |i, target| target[0] = assess(i));
        } else {
            for (i, v) in results.iter_mut().enumerate() {
                *v = assess(i);
                if v.is_err() {
                    break;
                }
            }
        }
        let [first, second] = results;
        let (a, left) = first?;
        let (b, right) = second?;
        if let (Some(x), Some(y)) = (left, right) {
            if (x.uncertain || y.uncertain) && y.coupled_loss(&x, entries) {
                return Err(LuError::Singular(format!(
                    "coupled cancellation in columns {} and {}",
                    x.pivot.col, y.pivot.col
                )));
            }
        }
        Ok(a || b)
    }
}
// Accumulate the bilinear screen in working precision. For high
// growth also check both inverse columns against the original matrix
// in the same pass, keeping the column and row sums in their original
// order. The two-word test remains the only test that can reject rank.
pub(crate) trait Scalar:
    Send
    + Sync
    + Copy
    + Default
    + From<f64>
    + Into<Z>
    + std::ops::Mul<Output = Self>
    + std::ops::SubAssign
    + std::ops::AddAssign
{
}
impl Scalar for f64 {}
impl Scalar for Z {}

struct Projection<T> {
    sum: Z,
    scale: f64,
    // Ax - b and A^T y - c, saved only when a correction is needed.
    residuals: Option<[Vec<T>; 2]>,
}

fn project<T: Scalar, const VERIFY: bool>(
    x: &[T],
    y: &[T],
    r: usize,
    c: usize,
    unit: f64,
    entries: impl Iterator<Item = (usize, usize, T)>,
) -> Projection<T> {
    let mut res = vec![(T::default(), 0.); if VERIFY { x.len() } else { 0 }];
    let mut tr = res.clone();
    if VERIFY {
        res[r] = (T::from(-unit), unit);
        tr[c] = (T::from(-unit), unit);
    }
    let mut sum = Z::ZERO;
    let mut err = Z::ZERO;
    let mut scale = 0.;
    for (i, j, a) in entries {
        let ax = a * x[j];
        let av = a.into().abs1();
        let am = av * x[j].into().abs1();
        let ym = y[i].into().abs1();
        if VERIFY {
            res[i].0 += ax;
            res[i].1 += am;
            tr[j].0 += a * y[i];
            tr[j].1 += av * ym;
        }
        let term: Z = (ax * y[i]).into();
        let corr = term - err;
        let next = sum + corr;
        err = (next - sum) - corr;
        sum = next;
        scale += am * ym;
    }
    let inaccurate = |values: &[(T, f64)]| {
        // These are inverse columns, not user solutions. Compare the
        // largest residual with the whole product so that an almost
        // empty equation does not force a full refactorization.
        let (mut residual, mut magnitude) = (0.0f64, 0.0f64);
        for &(z, s) in values {
            let z = z.into();
            if !z.is_finite() || !s.is_finite() {
                return true;
            }
            residual = residual.max(z.maxabs());
            magnitude = magnitude.max(s);
        }
        residual > 1e-10 * magnitude + f64::MIN_POSITIVE * 1e6
    };
    let residuals = (VERIFY && (inaccurate(&res) || inaccurate(&tr)))
        .then(|| [res, tr].map(|v| v.into_iter().map(|(r, _)| r).collect()));
    Projection {
        sum,
        scale,
        residuals,
    }
}

// Two nearly cancelled pivots can share a regular component. If both
// projections are poorly resolved, eliminate that direction in the
// 2 by 2 matrix Y^T A X before testing the remaining one. Form the
// resulting vectors explicitly and accumulate a new bilinear form
// against A. A small determinant alone is not evidence of rank loss.
struct Probe<T> {
    x: Vec<T>,
    y: Vec<T>,
    unit: f64,
    pivot: Candidate,
    uncertain: bool,
}

impl<T: Copy + Into<Z>> Probe<T> {
    fn coupled_loss(
        &self,
        other: &Self,
        entries: impl Iterator<Item = (usize, usize, T)> + Clone,
    ) -> bool {
        let mut a = Bilinear::default();
        let mut b = Bilinear::default();
        let mut left = Bilinear::default();
        let mut right = Bilinear::default();
        for (i, j, z) in entries.clone() {
            left.add(z.into(), self.x[j].into(), self.y[i].into());
            right.add(z.into(), other.x[j].into(), other.y[i].into());
            a.add(z.into(), other.x[j].into(), self.y[i].into());
            b.add(z.into(), self.x[j].into(), other.y[i].into());
        }
        let d = [
            [
                Z::new(left.re.result(), left.im.result()),
                Z::new(a.re.result(), a.im.result()),
            ],
            [
                Z::new(b.re.result(), b.im.result()),
                Z::new(right.re.result(), right.im.result()),
            ],
        ];
        let (mut row, mut col) = (0, 0);
        for i in 0..2 {
            for j in 0..2 {
                if !d[i][j].is_finite() {
                    return false;
                }
                if d[i][j].maxabs() > d[row][col].maxabs() {
                    (row, col) = (i, j);
                }
            }
        }
        let p = d[row][col];
        if !p.maxabs().is_normal() {
            return false;
        }
        let alpha = d[row][1 - col] / p;
        let beta = d[1 - row][col] / p;
        let both = [self, other];
        let (first, second) = (both[col], both[1 - col]);
        let (top, bottom) = (both[row], both[1 - row]);
        let mix = |a: &[T], b: &[T], z: Z| {
            a.iter()
                .zip(b)
                .map(|(&l, &r)| Into::<Z>::into(l) - z * Into::<Z>::into(r))
                .collect::<Vec<_>>()
        };
        let x = mix(&second.x, &first.x, alpha);
        let y = mix(&bottom.y, &top.y, beta);
        let xc = x[bottom.pivot.col] * bottom.unit - beta * (x[top.pivot.col] * top.unit);
        let yr = y[second.pivot.row] * second.unit - alpha * (y[first.pivot.row] * first.unit);
        let mut dot = Bilinear::default();
        for (i, j, z) in entries {
            dot.add(z.into(), x[j], y[i]);
        }
        dot.confirms_loss(xc, yr, self.pivot.relative.max(other.pivot.relative))
    }
}

impl Candidate {
    fn check<T: Scalar>(
        self,
        n: usize,
        line_scale: f64,
        solve: impl Fn(&[T], bool) -> Result<Vec<T>, LuError> + Sync,
        entries: impl Iterator<Item = (usize, usize, T)> + Clone,
        pool: Option<&crate::parallel::DagPool>,
    ) -> Result<(bool, Option<Probe<T>>), LuError> {
        // Scale both right-hand sides by a binary approximation to
        // sqrt(min(row_max, col_max)) in *original* coordinates. Then
        // even at extreme uniform scales the product of A with the two
        // inverse vectors has moderate magnitude. The anchors in the
        // bilinear identity must carry the same factor.
        let unit = probe_scale(line_scale);
        // Each candidate has two independent directions. Real triangular
        // solves run serially, so a four-worker pool can serve both pairs.
        let (mut x, mut y) = if let Some(p) = pool.filter(|p| n >= 4096 && p.num_threads() >= 4) {
            let mut pair = [Ok(Vec::new()), Ok(Vec::new())];
            crate::parallel::for_chunks_mut(p, &mut pair, 1, |i, out| {
                let mut b = vec![T::default(); n];
                b[if i == 0 { self.row } else { self.col }] = T::from(unit);
                out[0] = solve(&b, i == 1);
            });
            let [x, y] = pair;
            (x?, y?)
        } else {
            let mut b = vec![T::default(); n];
            b[self.row] = T::from(unit);
            let x = solve(&b, false)?;
            b[self.row] = T::default();
            b[self.col] = T::from(unit);
            (x, solve(&b, true)?)
        };
        let mut refined = false;
        loop {
            if x.iter().chain(&y).any(|&v| !v.into().is_finite()) {
                return Ok((self.high_growth, None));
            }
            let xc: Z = Into::<Z>::into(x[self.col]) * unit;
            let yr: Z = Into::<Z>::into(y[self.row]) * unit;
            let anchor = xc.maxabs().min(yr.maxabs());
            let disagree = !anchor.is_normal() || (xc - yr).maxabs() > 1e-5 * anchor;
            if disagree && !self.high_growth {
                return Ok((false, None));
            }
            let Projection {
                sum,
                scale,
                residuals,
            } = if self.high_growth {
                project::<T, true>(&x, &y, self.row, self.col, unit, entries.clone())
            } else {
                project::<T, false>(&x, &y, self.row, self.col, unit, entries.clone())
            };
            let mut retry = residuals.is_some();
            if !refined && let Some([rx, ry]) = residuals {
                refined = true;
                // A high-growth panel can lose digits in just one inverse
                // column. Correct both with the current factors, then repeat
                // the two-sided test against the original matrix.
                for (v, d) in x.iter_mut().zip(solve(&rx, false)?) {
                    *v -= d;
                }
                for (v, d) in y.iter_mut().zip(solve(&ry, true)?) {
                    *v -= d;
                }
                continue;
            }
            if disagree {
                return Ok((retry || refined, None));
            }
            // The compensated sum leaves a first-order error proportional
            // to the absolute terms, including the two rounded products.
            // Leave extra margin for the real and imaginary cross terms.
            let screened =
                sum.is_finite() && sum.maxabs() > 2e-5 * anchor + 128. * f64::EPSILON * scale;
            // A pair can share a regular component even when each
            // separate projection is small compared with its inverse entry.
            let uncertain = !screened || (scale.is_normal() && anchor <= 1e-12 * scale);
            if !screened {
                let mut dot = Bilinear::default();
                for (i, j, a) in entries.clone() {
                    dot.add(a.into(), x[j].into(), y[i].into());
                }
                if dot.confirms_loss(xc, yr, self.relative) {
                    return Err(LuError::Singular(format!(
                        "cancelled pivot in row {} and column {}",
                        self.row, self.col
                    )));
                }
                retry |= self.high_growth && dot.confirms_loss(xc, yr, 0.);
            }
            return Ok((
                retry,
                Some(Probe {
                    x,
                    y,
                    unit,
                    pivot: self,
                    uncertain,
                }),
            ));
        }
    }
}

// Larger complex factors may also qualify by work per stored entry.
const PROBE_LIMIT: usize = 4096;

pub(crate) fn probe_small_system(opts: &crate::LuOptions, n: usize) -> bool {
    opts.small_pivot_tol == 0. && (2..=PROBE_LIMIT).contains(&n)
}

pub(crate) fn probe_rhs<T: Scalar>(n: usize, h: f64) -> Vec<T> {
    (0..n)
        .map(|i| T::from(h * (1.0 + 0.5 * ((i as f64) * 0.7 + 1.).sin())))
        .collect()
}

pub(crate) fn probe_scale(peak: f64) -> f64 {
    let exp = ((peak.to_bits() >> 52) as i32 - 1023) / 2;
    f64::from_bits(((exp + 1023) as u64) << 52)
}

// A small cancellation error can grow along a chain of triangular
// updates until every individual pivot looks ordinary. Probe the action
// of the inverse on a nonconstant vector, weighting each response by the
// largest original coefficient in its column. Check the transpose too:
// a large off-diagonal entry can amplify just one direction. Confirm with the same
// two-sided projection as the pivot test.
// Amplification alone never establishes rank loss.
pub(crate) fn check_inverse<T: Scalar>(
    n: usize,
    peak: f64,
    solve: impl Fn(&[T], bool) -> Result<Vec<T>, LuError> + Sync,
    entries: impl Iterator<Item = (usize, usize, T)> + Clone,
) -> Result<(), LuError> {
    let h = probe_scale(peak);
    let mut b = probe_rhs(n, h);
    let x = solve(&b, false)?;
    let mut high = 0.;
    let mut c = 0;
    for (_, j, z) in entries.clone() {
        let v = z.into().maxabs() * x[j].into().maxabs();
        if v > high {
            high = v;
            c = j;
        }
    }
    let cutoff = 4096. * f64::EPSILON;
    if high * cutoff < h {
        return Ok(());
    }
    b.fill(T::default());
    b[c] = T::from(h);
    let y = solve(&b, true)?;
    let mut high = 0.;
    let mut row = 0;
    for (i, _, z) in entries.clone() {
        let v = z.into().maxabs() * y[i].into().maxabs();
        if v > high {
            high = v;
            row = i;
        }
    }
    if high * cutoff >= h {
        let mut rc = 0.0f64;
        let mut cc = 0.0f64;
        for (i, j, z) in entries.clone() {
            if i == row {
                rc = rc.max(z.into().maxabs());
            }
            if j == c {
                cc = cc.max(z.into().maxabs());
            }
        }
        let line = rc.min(cc);
        let rel = h / (line * y[row].into().maxabs());
        Candidate {
            row,
            col: c,
            relative: rel,
            score: rel,
            high_growth: false,
        }
        .check(n, line, solve, entries, None)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn growth_envelope_handles_the_cutoff_and_extreme_scales() {
        // Include equality, an exponent where the absolute test
        // underflows, and an overflowing conservative envelope.
        let id = [0];
        let peak = Peak::default();
        peak.include(-32.);
        peak.include(8.);
        let cutoff = 2048. * f64::EPSILON;
        let bound = peak.bound(0.25);
        assert_eq!(bound, 128.);
        let candidate = |d, s, b| {
            Candidates::weakest([(0, 0, d, s)].into_iter(), &id, &id, 1., b, |p| p[0] = 128.)
        };
        assert!(candidate(bound * cutoff * 0.25, 0.25, bound).is_some());
        assert!(candidate((bound * cutoff * 0.25).next_up(), 0.25, bound).is_none());
        let tiny = f64::from_bits(1);
        assert!(candidate(0., tiny, peak.bound(tiny)).is_some());
        assert!(candidate(1., 1., peak.bound(0.)).is_none());
        peak.include(f64::NAN);
        assert!(!peak.value().is_finite());
        assert_eq!(peak.bound(1.), f64::INFINITY);
        assert!(candidate(1e-14, 1., peak.bound(1.)).is_some());
        assert!(
            Candidates::weakest([(0, 0, 1., 1.)].into_iter(), &id, &id, 1., 1., |_| panic!(
                "well-scaled"
            ))
            .is_none()
        );
    }

    #[test]
    fn plain_transpose_and_uncertain_products() {
        let mut dot = Bilinear::default();
        let a = Z::new(0.75, -1.25);
        let x = Z::new(-1.75, 2.25);
        let y = Z::new(5.5, -7.);
        dot.add(a, x, y);
        assert_eq!(Z::new(dot.re.result(), dot.im.result()), a * x * y);
        dot.add(-a, x, y);
        assert!(dot.confirms_loss(x, x, 1e-10));
        assert!(!dot.confirms_loss(x, y, 1e-10));
        dot.add(Z::from(1e-24), Z::ONE, x);
        assert!(dot.confirms_loss(x, x, 1e-10));
        dot.add(Z::new(0., 1e-15), Z::ONE, x);
        assert!(!dot.confirms_loss(x, x, 1e-10));
        let mut short = Bilinear::default();
        short.add(a, x, y);
        short.add(-a, x, y);
        short.add(Z::from(f64::MIN_POSITIVE), Z::from(2.), Z::ONE);
        assert!(short.confirms_loss(x, x, 1e-10));
        for z in [f64::MAX, f64::NAN] {
            let mut scaled = Bilinear::default();
            scaled.add(a, x, y);
            scaled.add(-a, x, y);
            scaled.add(Z::from(z), Z::from(2.), Z::ONE);
            assert!(!scaled.confirms_loss(x, x, 1e-10));
        }
    }
}
