use super::numeric::{ComplexLuSolver, FactorPath, Factors, Symmetry, breakdown, shape};
use crate::parallel::{DagPool, for_chunks_mut};
use crate::{C64 as Z, ComplexCscMatrix as Matrix, ComplexOp, LuError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

fn inf(v: &[Z]) -> f64 {
    let (mut sq, mut extreme) = (0f64, 0f64);
    for &z in v {
        if !z.is_finite() {
            return f64::INFINITY;
        }
        let s = z.re * z.re + z.im * z.im;
        if s.is_normal() {
            sq = sq.max(s);
        } else if z != Z::ZERO {
            extreme = extreme.max(z.norm());
        }
    }
    sq.sqrt().max(extreme)
}
fn l2(v: &[Z]) -> f64 {
    v.iter().fold(0f64, |a, z| a.hypot(z.norm()))
}
fn add_product(hi: &mut f64, lo: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let sum = *hi + p;
    let r = sum - *hi;
    *lo += (*hi - (sum - r)) + (p - r) + x.mul_add(y, -p);
    *hi = sum
}
#[inline]
fn subtract(hi: &mut Z, lo: &mut Z, z: Z, w: Z) {
    add_product(&mut hi.re, &mut lo.re, -z.re, w.re);
    add_product(&mut hi.im, &mut lo.im, -z.re, w.im);
    if z.im != 0. {
        add_product(&mut hi.re, &mut lo.re, z.im, w.im);
        add_product(&mut hi.im, &mut lo.im, -z.im, w.re);
    }
}

#[derive(Clone, Copy, Default)]
struct Sum {
    hi: Z,
    lo: Z,
    norm: f64,
}

// Work by contiguous CSC columns. The transpose can form each residual entry
// independently. For a normal solve, accumulate compensated partial sums over
// each column group's row interval, then merge in ascending column order.
fn parallel_residual(
    a: &Matrix,
    x: &[Z],
    b: &[Z],
    t: bool,
    norm: &mut Option<f64>,
    pool: &DagPool,
) -> (Vec<Z>, f64, f64) {
    let n = a.n();
    let count = pool
        .num_threads()
        .min(128 * 1024 * 1024 / size_of::<Sum>() / n.max(1));
    if count < 2 || a.nnz() < 160_000 {
        return residual(
            a,
            x,
            b,
            t,
            *norm.get_or_insert_with(|| if t { a.one_norm() } else { a.inf_norm() }),
        );
    }
    let measure = norm.is_none();
    let largest = AtomicU64::new(0);
    let mut r = b.to_vec();
    let block = n.div_ceil(4 * count).max(1024);
    if t {
        for_chunks_mut(pool, &mut r, block, |off, dst| {
            let mut max = 0f64;
            for (j, hi) in dst.iter_mut().enumerate() {
                let j = off + j;
                let mut lo = Z::ZERO;
                let mut sum = 0.;
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let z = a.values[p];
                    subtract(hi, &mut lo, z, x[a.row_idx[p]]);
                    if measure {
                        sum += z.norm();
                    }
                }
                *hi += lo;
                max = max.max(sum);
            }
            if measure {
                largest.fetch_max(max.to_bits(), Ordering::Relaxed);
            }
        });
    } else {
        let mut partials = vec![(0usize, Vec::<Sum>::new()); count];
        for_chunks_mut(pool, &mut partials, 1, |job, part| {
            let first = job * n / count;
            let end = (job + 1) * n / count;
            let (mut min, mut max) = (n, 0);
            for j in first..end {
                let (p, q) = (a.col_ptr[j], a.col_ptr[j + 1]);
                if p != q {
                    min = min.min(a.row_idx[p]);
                    max = max.max(a.row_idx[q - 1] + 1);
                }
            }
            let mut sums = vec![Sum::default(); max.saturating_sub(min)];
            for j in first..end {
                let v = x[j];
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let z = a.values[p];
                    let s = &mut sums[a.row_idx[p] - min];
                    subtract(&mut s.hi, &mut s.lo, z, v);
                    if measure {
                        s.norm += z.norm();
                    }
                }
            }
            part[0] = (min, sums);
        });
        for_chunks_mut(pool, &mut r, block, |off, dst| {
            let mut tails = vec![Z::ZERO; dst.len()];
            let mut norms = if measure {
                vec![0.; dst.len()]
            } else {
                Vec::new()
            };
            for (base, chunk) in &partials {
                let lo = off.max(*base);
                let end = (off + dst.len()).min(base + chunk.len());
                if lo >= end {
                    continue;
                }
                for (p, s) in chunk[lo - base..end - base].iter().enumerate() {
                    let i = lo - off + p;
                    let hi = &mut dst[i];
                    let tail = &mut tails[i];
                    add_product(&mut hi.re, &mut tail.re, s.hi.re, 1.);
                    add_product(&mut hi.im, &mut tail.im, s.hi.im, 1.);
                    *tail += s.lo;
                    if measure {
                        norms[i] += s.norm;
                    }
                }
            }
            for (v, w) in dst.iter_mut().zip(tails) {
                *v += w;
            }
            if measure {
                largest.fetch_max(
                    norms.into_iter().fold(0., f64::max).to_bits(),
                    Ordering::Relaxed,
                );
            }
        });
    }
    let an = *norm.get_or_insert_with(|| f64::from_bits(largest.into_inner()));
    finish_residual(r, x, b, an)
}

pub(super) fn residual(a: &Matrix, x: &[Z], b: &[Z], t: bool, an: f64) -> (Vec<Z>, f64, f64) {
    let mut r = b.to_vec();
    let mut tail = vec![Z::ZERO; b.len()];
    for j in 0..a.n() {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let (i, j) = if t { (j, i) } else { (i, j) };
            let z = a.values[p];
            let w = x[j];
            subtract(&mut r[i], &mut tail[i], z, w);
        }
    }
    for (v, w) in r.iter_mut().zip(tail) {
        *v += w
    }
    finish_residual(r, x, b, an)
}
fn condition_bound(an: f64, xn: f64, bn: f64) -> f64 {
    if bn == 0. {
        return if xn == 0. { 0. } else { f64::INFINITY };
    }
    if !an.is_finite() || !xn.is_finite() || !bn.is_finite() {
        return f64::INFINITY;
    }
    let prod = an * xn;
    if prod.is_finite() {
        prod / bn
    } else {
        (an / bn) * xn
    }
}
fn finish_residual(r: Vec<Z>, x: &[Z], b: &[Z], an: f64) -> (Vec<Z>, f64, f64) {
    let (rn, xn, bn) = (inf(&r), inf(x), inf(b));
    let eta = crate::matrix::backward_error_ratio(rn, an, xn, bn);
    let sol_ratio = condition_bound(an, xn, bn);
    (r, eta, sol_ratio)
}
fn rotate(c: f64, s: Z, u: Z, v: Z) -> (Z, Z) {
    (u * c + s * v, v * c - s.conj() * u)
}
// One restart of right-preconditioned GMRES. Complex Arnoldi uses a
// Hermitian inner product even for the ordinary transpose solve.
fn cycle(
    a: &Matrix,
    f: &Factors,
    r: &[Z],
    t: bool,
    pool: &DagPool,
    steps: &mut usize,
) -> Option<Vec<Z>> {
    let n = a.n();
    let m = n.min(15);
    let beta = l2(r);
    if beta == 0. || !beta.is_finite() {
        return None;
    }
    let mut v = vec![r.iter().map(|&z| z / Z::from(beta)).collect::<Vec<_>>()];
    let mut z = Vec::new();
    let mut rot = vec![];
    let mut h = vec![vec![Z::ZERO; m + 1]; m];
    let mut g = vec![Z::ZERO; m + 1];
    g[0] = beta.into();
    for j in 0..m {
        *steps += 1;
        z.push(f.once_with_pool(&v[j], t, Some(pool)));
        let mut w = vec![Z::ZERO; n];
        a.apply(&z[j], &mut w, t);
        let col = &mut h[j];
        for i in 0..=j {
            let dot = v[i]
                .iter()
                .zip(&w)
                .fold(Z::ZERO, |s, (&u, &b)| s + u.conj() * b);
            col[i] = dot;
            for k in 0..n {
                w[k] -= v[i][k] * dot
            }
        }
        let sub = l2(&w);
        col[j + 1] = sub.into();
        for (i, &(c, s)) in rot.iter().enumerate() {
            (col[i], col[i + 1]) = rotate(c, s, col[i], col[i + 1])
        }
        let d = col[j].norm().hypot(sub);
        if d == 0. || !d.is_finite() {
            return None;
        }
        let phase = if col[j] == Z::ZERO {
            Z::ONE
        } else {
            col[j] / Z::from(col[j].norm())
        };
        let c = col[j].norm() / d;
        let s = phase * (sub / d);
        rot.push((c, s));
        col[j] = phase * d;
        (g[j], g[j + 1]) = rotate(c, s, g[j], g[j + 1]);
        if sub == 0. || g[j + 1].norm() <= beta * 1e-14 {
            break;
        }
        v.push(w.iter().map(|&x| x / Z::from(sub)).collect())
    }
    let mut out = vec![Z::ZERO; n];
    for j in (0..z.len()).rev() {
        let y = g[j] / h[j][j];
        for i in 0..j {
            g[i] -= y * h[j][i]
        }
        for i in 0..n {
            out[i] += z[j][i] * y
        }
    }
    Some(out)
}
// A correction for one column cannot improve the certificate of another.
// Keep the original CSC product in compensated arithmetic. For a block, use
// independent RHS columns as parallel tasks instead of allocating an array
// of partial sums for every worker on every residual pass.
struct Refinement<'a> {
    a: &'a Matrix,
    factors: &'a Factors,
    pool: &'a DagPool,
    b: &'a [Z],
    t: bool,
    by_column: bool,
    norm: &'a mut Option<f64>,
}

#[derive(Clone, Default)]
struct Assessment {
    // Always the full residual when GMRES may run. Once the normwise
    // tolerance is met, choose the next classical correction RHS instead.
    residual: Vec<Z>,
    alternative: Option<Vec<Z>>,
    eta: f64,
    sol_ratio: f64,
    row: crate::refinement::RowError,
    attempts: usize,
}

fn magnitude(z: Z) -> f64 {
    let squared = z.re * z.re + z.im * z.im;
    if squared.is_normal() {
        squared.sqrt()
    } else {
        z.norm()
    }
}

impl Assessment {
    fn new(
        a: &Matrix,
        x: &[Z],
        b: &[Z],
        t: bool,
        result: (Vec<Z>, f64, f64),
        opts: &crate::LuOptions,
    ) -> Self {
        let (mut residual, eta, sol_ratio) = result;
        // Compensated products resolve row errors at the requested tolerance.
        let tol = opts.ir_tol;
        let mut alternative = None;
        // abs1(r) >= |r| and max(|Re b|,|Im b|) <= |b|. Most columns
        // need no additional pass over the matrix or scratch allocation.
        let row = if opts.ir_max_iters != 0
            && eta <= opts.ir_tol
            && residual
                .iter()
                .zip(b)
                .any(|(&r, &bi)| r.abs1() > tol * bi.re.abs().max(bi.im.abs()))
        {
            let cutoff = crate::refinement::correction_cutoff(tol);
            let mut scales = vec![0.; x.len()];
            let row = crate::refinement::row_error(
                &a.col_ptr,
                &a.row_idx,
                &a.values,
                x,
                b,
                t,
                tol,
                |i| magnitude(residual[i]),
                magnitude,
                &mut scales,
            );
            if row.relative > tol && row.relative.is_finite() {
                // Compensation can expose noise from a large, already
                // accurate equation. Propagating it through the factors may
                // completely erase a tiny equation. Keep the opposite RHS
                // for one retry, charged to the same per-column budget.
                for (i, den) in scales.into_iter().enumerate() {
                    let abs = magnitude(residual[i]);
                    if abs > 0. && abs <= cutoff * den.min(f64::MAX) {
                        if alternative.is_none() {
                            alternative = Some(residual.clone());
                        }
                        residual[i] = Z::ZERO;
                    }
                }
            }
            row
        } else {
            crate::refinement::RowError::default()
        };
        Self {
            residual,
            alternative,
            eta,
            sol_ratio,
            row,
            attempts: 0,
        }
    }

    fn retry_other_rhs(&mut self) -> bool {
        if let Some(rhs) = self.alternative.take() {
            self.residual = rhs;
            true
        } else {
            false
        }
    }

    fn improves(&self, prior: &Self, tol: f64) -> bool {
        if prior.eta > tol {
            self.eta < prior.eta
        } else {
            self.eta <= tol && self.row.improves(prior.row)
        }
    }

    fn needs_correction(&self, tol: f64) -> bool {
        self.eta > tol || self.row.relative > tol
    }
}

impl Refinement<'_> {
    fn evaluate(&mut self, x: &[Z], indices: &[usize], opts: &crate::LuOptions) -> Vec<Assessment> {
        let n = self.a.n();
        if let [j] = indices {
            let b = &self.b[j * n..][..n];
            let result = parallel_residual(self.a, x, b, self.by_column, self.norm, self.pool);
            return vec![Assessment::new(self.a, x, b, self.by_column, result, opts)];
        }
        let norm = *self.norm.get_or_insert_with(|| {
            if self.by_column {
                self.a.one_norm()
            } else {
                self.a.inf_norm()
            }
        });
        let mut results = vec![Assessment::default(); indices.len()];
        for_chunks_mut(self.pool, &mut results, 1, |off, part| {
            for (p, r) in part.iter_mut().enumerate() {
                let i = off + p;
                let b = &self.b[indices[i] * n..][..n];
                let xi = &x[i * n..][..n];
                let result = residual(self.a, xi, b, self.by_column, norm);
                *r = Assessment::new(self.a, xi, b, self.by_column, result, opts);
            }
        });
        results
    }

    fn classical(
        &mut self,
        x: &mut [Z],
        opts: &crate::LuOptions,
        steps: &mut usize,
    ) -> Vec<Assessment> {
        let n = self.a.n();
        let mut active: Vec<_> = (0..x.len() / n).collect();
        let mut best = self.evaluate(x, &active, opts);
        active.retain(|&j| best[j].needs_correction(opts.ir_tol));
        let mut right = Vec::new();
        let mut trial = Vec::new();
        for step in 1..=opts.ir_max_iters {
            if active.is_empty() {
                break;
            }
            *steps = (*steps).max(step);
            trial.resize(n * active.len(), Z::ZERO);
            if let [j] = active.as_slice() {
                self.factors
                    .initial_solve(&best[*j].residual, 1, self.t, &mut trial, self.pool);
            } else {
                right.clear();
                right.reserve(n * active.len());
                for &j in &active {
                    right.extend_from_slice(&best[j].residual);
                }
                self.factors
                    .initial_solve(&right, active.len(), self.t, &mut trial, self.pool);
            }
            for (col, &j) in trial.chunks_mut(n).zip(&active) {
                for (value, &old) in col.iter_mut().zip(&x[j * n..]) {
                    *value += old;
                }
            }
            let errors = self.evaluate(&trial, &active, opts);
            let mut next = 0;
            for (i, mut candidate) in errors.into_iter().enumerate() {
                let j = active[i];
                let prior = &mut best[j];
                prior.attempts = step;
                if candidate.improves(prior, opts.ir_tol) {
                    candidate.attempts = step;
                    x[j * n..][..n].copy_from_slice(&trial[i * n..][..n]);
                    // A normwise stall goes to GMRES. Once the normwise
                    // target is met, rank subsequent corrections by row error.
                    if candidate.needs_correction(opts.ir_tol)
                        && (candidate.eta <= opts.ir_tol || candidate.eta <= prior.eta * 0.5)
                    {
                        active[next] = j;
                        next += 1;
                    }
                    best[j] = candidate;
                } else if prior.retry_other_rhs() {
                    active[next] = j;
                    next += 1;
                }
            }
            active.truncate(next);
        }
        best
    }
}

impl ComplexLuSolver {
    pub fn solve(&mut self, b: &[Z]) -> Result<Vec<Z>, LuError> {
        self.solve_multi_rhs_op(b, 1, ComplexOp::N)
    }
    pub fn solve_transpose(&mut self, b: &[Z]) -> Result<Vec<Z>, LuError> {
        self.solve_multi_rhs_op(b, 1, ComplexOp::T)
    }
    pub fn solve_adjoint(&mut self, b: &[Z]) -> Result<Vec<Z>, LuError> {
        self.solve_multi_rhs_op(b, 1, ComplexOp::H)
    }
    pub fn solve_hermitian(&mut self, b: &[Z]) -> Result<Vec<Z>, LuError> {
        self.solve_adjoint(b)
    }
    pub fn solve_multi_rhs(&mut self, b: &[Z], nrhs: usize) -> Result<Vec<Z>, LuError> {
        self.solve_multi_rhs_op(b, nrhs, ComplexOp::N)
    }
    pub fn solve_multi_rhs_op(
        &mut self,
        b: &[Z],
        nrhs: usize,
        op: ComplexOp,
    ) -> Result<Vec<Z>, LuError> {
        let mut out = vec![Z::ZERO; b.len()];
        self.solve_multi_rhs_op_into(b, nrhs, op, &mut out)?;
        Ok(out)
    }
    pub fn solve_into(&mut self, b: &[Z], x: &mut [Z]) -> Result<(), LuError> {
        self.solve_multi_rhs_into(b, 1, x)
    }
    pub fn solve_transpose_into(&mut self, b: &[Z], x: &mut [Z]) -> Result<(), LuError> {
        self.solve_multi_rhs_transpose_into(b, 1, x)
    }
    pub fn solve_adjoint_into(&mut self, b: &[Z], x: &mut [Z]) -> Result<(), LuError> {
        self.solve_multi_rhs_adjoint_into(b, 1, x)
    }

    /// Reverse-mode differentiation of complex `A x = b` for a real-valued loss `L(x)`,
    /// reusing the cached LU factorization with zero extra factorizations.
    ///
    /// Uses the Euclidean / PyTorch Wirtinger gradient convention: for any complex variable
    /// `z = u + i*v`, `grad_z = dL/du + i * dL/dv = 2 * dL/d(conj(z))`, so
    /// `dL = Re(grad_z^H * dz)`.
    ///
    /// Given forward solution `x` and upstream gradient `grad_x`, computes `(grad_a_vals, grad_b)`:
    /// - Solves `A^H w = grad_x`
    /// - `grad_b = w`
    /// - `grad_a_vals[p] = -w[i] * conj(x[j])` on the analyzed CSC sparsity pattern.
    pub fn backward(&mut self, x: &[Z], grad_x: &[Z]) -> Result<(Vec<Z>, Vec<Z>), LuError> {
        let mut grad_a = vec![Z::ZERO; self.nnz()];
        let mut grad_b = vec![Z::ZERO; self.n()];
        self.backward_into(x, grad_x, &mut grad_a, &mut grad_b)?;
        Ok((grad_a, grad_b))
    }

    /// Preallocated reverse-mode differentiation of complex `A x = b` into `grad_a_vals` and `grad_b`.
    pub fn backward_into(
        &mut self,
        x: &[Z],
        grad_x: &[Z],
        grad_a_vals: &mut [Z],
        grad_b: &mut [Z],
    ) -> Result<(), LuError> {
        self.backward_optional_into(Some(x), grad_x, Some(grad_a_vals), grad_b)
    }

    pub(crate) fn backward_optional_into(
        &mut self,
        x: Option<&[Z]>,
        grad_x: &[Z],
        grad_a_vals: Option<&mut [Z]>,
        grad_b: &mut [Z],
    ) -> Result<(), LuError> {
        let n = self.n();
        let nnz = self.nnz();
        if !self.is_factored() {
            return Err(LuError::InvalidOption("not factored".into()));
        }
        if grad_x.len() != n || grad_b.len() != n {
            return Err(shape());
        }
        if let Some(ga) = grad_a_vals.as_ref() {
            let xv = x.ok_or_else(|| LuError::InvalidOption("backward requires x".into()))?;
            if xv.len() != n || ga.len() != nnz {
                return Err(shape());
            }
            if xv.iter().any(|z| !z.is_finite()) {
                return Err(LuError::InvalidMatrix("nonfinite x in complex backward".into()));
            }
        }
        if n == 0 {
            return Ok(());
        }
        self.solve_adjoint_into(grad_x, grad_b)?;
        if let Some(ga) = grad_a_vals {
            let xv = x.expect("validated above");
            let a = self.matrix.as_ref().expect("matrix present");
            for j in 0..n {
                let xj_conj = xv[j].conj();
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let g = -(grad_b[a.row_idx[p]] * xj_conj);
                    if !g.is_finite() {
                        return Err(breakdown());
                    }
                    ga[p] = g;
                }
            }
        }
        Ok(())
    }
    pub fn solve_in_place(&mut self, x: &mut [Z]) -> Result<(), LuError> {
        let b = x.to_vec();
        self.solve_into(&b, x)
    }
    pub fn solve_multi_rhs_into(
        &mut self,
        b: &[Z],
        nrhs: usize,
        x: &mut [Z],
    ) -> Result<(), LuError> {
        self.solve_multi_rhs_op_into(b, nrhs, ComplexOp::N, x)
    }
    pub fn solve_multi_rhs_transpose_into(
        &mut self,
        b: &[Z],
        nrhs: usize,
        x: &mut [Z],
    ) -> Result<(), LuError> {
        self.solve_multi_rhs_op_into(b, nrhs, ComplexOp::T, x)
    }
    pub fn solve_multi_rhs_adjoint_into(
        &mut self,
        b: &[Z],
        nrhs: usize,
        x: &mut [Z],
    ) -> Result<(), LuError> {
        self.solve_multi_rhs_op_into(b, nrhs, ComplexOp::H, x)
    }
    pub fn solve_multi_rhs_op_into(
        &mut self,
        b: &[Z],
        nrhs: usize,
        op: ComplexOp,
        out: &mut [Z],
    ) -> Result<(), LuError> {
        let n = self.n();
        if n.checked_mul(nrhs) != Some(b.len()) || out.len() != b.len() {
            return Err(shape());
        }
        if b.iter().any(|z| !z.is_finite()) {
            return Err(LuError::InvalidMatrix("nonfinite RHS".into()));
        }
        if !self.is_factored() {
            return Err(LuError::InvalidOption("not factored".into()));
        }
        let start = Instant::now();
        // A single-precision factor may fail solely from rounding.
        // Retain an exact transpose or Hermitian structure for the
        // double attempt. A failed double Hermitian or approximate
        // symmetry check still has general LU as its last resort.
        let result = loop {
            let mixed = self.stats.precision_used == crate::ActualPrecision::Fp32;
            let kind = match self.factors.as_ref() {
                Some(Factors::Panels {
                    symmetric_input, ..
                }) => *symmetric_input,
                _ => Symmetry::General,
            };
            let mut opts = self.opts.clone();
            if mixed {
                opts.ir_tol = opts.ir_tol.min(crate::numeric::fp32::FP32_IR_TARGET_TOL);
            }
            let attempt = self.solve_attempt(b, nrhs, op, out, &opts);
            if !(matches!(attempt, Err(LuError::NumericalBreakdown(_)))
                || attempt.is_ok() && self.stats.backward_err > opts.ir_tol)
            {
                break attempt;
            }
            let retry = match (mixed, kind) {
                (true, Symmetry::Exact | Symmetry::HermitianBlocks) => FactorPath::Double,
                (true, _) | (false, Symmetry::Roundoff | Symmetry::HermitianBlocks) => {
                    FactorPath::General
                }
                _ => break attempt,
            };
            self.mixed_solve_failed |= mixed;
            if let Err(e) = self.factor_stored(Instant::now(), retry) {
                break Err(e);
            }
        };
        if result.is_ok() {
            self.stats.solve_ms = start.elapsed().as_secs_f64() * 1000.;
        } else {
            self.stats.solve_ms = 0.;
            self.stats.ir_iters = 0;
            self.stats.gmres_inner_iters = 0;
            self.stats.backward_err = f64::INFINITY;
        }
        result
    }
    fn solve_attempt(
        &mut self,
        b: &[Z],
        nrhs: usize,
        op: ComplexOp,
        out: &mut [Z],
        opts: &crate::LuOptions,
    ) -> Result<(), LuError> {
        let n = self.n();
        let f = self
            .factors
            .as_ref()
            .ok_or_else(|| LuError::InvalidOption("not factored".into()))?;
        let a = self.matrix.as_ref().unwrap();
        let t = op != ComplexOp::N;
        let adj = op == ComplexOp::H;
        let by_column = t || f.is_symmetric();
        let norm = &mut self.norms[by_column as usize];
        let pool = self.pool.as_ref().unwrap();
        self.stats.backward_err = 0.;
        self.stats.ir_iters = 0;
        self.stats.gmres_inner_iters = 0;
        // Limit each dense panel to 64 MiB. Active corrections and
        // their trial solutions use the same bound as the initial block.
        let batch = (256 * 1024 * 1024 / size_of::<Z>() / 4 / n.max(1))
            .clamp(1, 32)
            .min(nrhs.max(1));
        let span = n.saturating_mul(batch).max(1);
        for (b, dst) in b.chunks(span).zip(out.chunks_mut(span)) {
            let conjugate: Vec<_>;
            let b = if adj {
                conjugate = b.iter().map(|z| z.conj()).collect();
                &conjugate[..]
            } else {
                b
            };
            f.initial_solve(b, b.len() / n, t, dst, pool);
            let mut refinement = Refinement {
                a,
                factors: f,
                pool,
                b,
                t,
                by_column,
                norm,
            };
            let best = refinement.classical(dst, opts, &mut self.stats.ir_iters);
            for ((b, x), mut best) in b.chunks(n).zip(dst.chunks_mut(n)).zip(best) {
                if opts.ir_max_iters > 0 && opts.use_gmres_ir && best.eta > opts.ir_tol {
                    let mut cycles = 0;
                    let mut steps = best.attempts;
                    while best.needs_correction(opts.ir_tol) {
                        let mut next = if best.eta > opts.ir_tol {
                            if cycles == 8 {
                                break;
                            }
                            cycles += 1;
                            let Some(dx) = cycle(
                                a,
                                f,
                                &best.residual,
                                t,
                                pool,
                                &mut self.stats.gmres_inner_iters,
                            ) else {
                                break;
                            };
                            dx
                        } else {
                            // A Krylov correction reached the normwise target.
                            // Use only this column's remaining classical steps
                            // if a smaller equation is still unsatisfied.
                            if steps >= opts.ir_max_iters {
                                break;
                            }
                            steps += 1;
                            self.stats.ir_iters = self.stats.ir_iters.max(steps);
                            let mut dx = vec![Z::ZERO; n];
                            f.initial_solve(&best.residual, 1, t, &mut dx, pool);
                            dx
                        };
                        for i in 0..n {
                            next[i] += x[i]
                        }
                        let result = parallel_residual(a, &next, b, by_column, norm, pool);
                        let candidate = Assessment::new(a, &next, b, by_column, result, opts);
                        if !candidate.improves(&best, opts.ir_tol) {
                            if best.retry_other_rhs() {
                                continue;
                            }
                            break;
                        }
                        x.copy_from_slice(&next);
                        best = candidate;
                    }
                }
                const FP32_SOL_RATIO_LIMIT: f64 = 1.0 / (f32::EPSILON as f64);
                if self.stats.precision_used == crate::ActualPrecision::Fp32
                    && (best.row.relative > opts.ir_tol
                        || !best.sol_ratio.is_finite()
                        || best.sol_ratio > FP32_SOL_RATIO_LIMIT)
                {
                    return Err(LuError::NumericalBreakdown(format!(
                        "complex FP32-IR exceeded FP32 resolution (row_err={:e}, sol_ratio={:e})",
                        best.row.relative, best.sol_ratio
                    )));
                }
                let eta = best.eta;
                if !eta.is_finite() || x.iter().any(|z| !z.is_finite()) {
                    self.stats.backward_err = f64::INFINITY;
                    return Err(breakdown());
                }
                self.stats.backward_err = self.stats.backward_err.max(eta);
                if opts.ir_max_iters > 0 && eta > opts.ir_tol.max(1e-4) {
                    return Err(LuError::NumericalBreakdown(format!(
                        "complex refinement stalled at {eta:e}"
                    )));
                }
                if adj {
                    for z in x {
                        *z = z.conj();
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BtfMode, LuOptions};
    #[test]
    fn compensated_parallel_residual_keeps_cross_group_cancellation() {
        let n = 420usize;
        let mut v = vec![Z::ZERO; n * n];
        for i in 1..n {
            v[i * n + i] = Z::new(1.7, -0.2);
            v[(n - 1 - i) * n + i] = Z::new(0.13, i as f64 / 104.);
        }
        v[0] = Z::from(1e20);
        v[n] = Z::new(1., 2.);
        v[(n - 1) * n] = Z::from(-1e20);
        let a = Matrix::new(
            n,
            n,
            (0..=n).map(|i| i * n).collect(),
            (0..n).cycle().take(n * n).collect(),
            v,
        )
        .unwrap();
        let x = vec![Z::ONE; n];
        let b = vec![Z::ZERO; n];
        let pool = DagPool::new(2);
        for t in [false, true] {
            let norm = if t { a.one_norm() } else { a.inf_norm() };
            let (r, eta, _) = residual(&a, &x, &b, t, norm);
            let mut cached = None;
            for _ in 0..2 {
                let (actual, error, _) = parallel_residual(&a, &x, &b, t, &mut cached, &pool);
                assert_eq!(cached, Some(norm));
                assert_eq!(error, eta);
                assert_eq!(actual, r);
                if !t {
                    assert_eq!(actual[0], Z::new(-1., -2.));
                }
            }
        }
    }

    #[test]
    fn isotropic_rhs_gmres_and_dd_cancellation() {
        let a = Matrix::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![Z::new(2., 1.), Z::from(1.), Z::new(0., 2.), Z::new(-1., 1.)],
        )
        .unwrap();
        let b = [Z::ONE, Z::new(0., 1.)];
        // An intentionally mismatched preconditioner forces two Arnoldi steps.
        let identity = Matrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![Z::ONE; 2]).unwrap();
        let s = ComplexLuSolver::analyze_and_factor(
            &identity,
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        for t in [false, true] {
            let mut steps = 0;
            let x = cycle(
                &a,
                s.factors.as_ref().unwrap(),
                &b,
                t,
                s.pool.as_ref().unwrap(),
                &mut steps,
            )
            .unwrap();
            assert_eq!(steps, 2);
            assert!(residual(&a, &x, &b, t, a.inf_norm()).1 < 1e-14)
        }
        let q = Matrix::new(
            3,
            3,
            vec![0, 1, 2, 3],
            vec![0, 0, 0],
            vec![Z::from(1e20), Z::new(1., 2.), Z::from(-1e20)],
        )
        .unwrap();
        assert_eq!(
            residual(&q, &[Z::ONE; 3], &[Z::ZERO; 3], false, q.inf_norm()).0[0],
            Z::new(-1., -2.)
        );
    }
}
