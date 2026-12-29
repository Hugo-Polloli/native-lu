use super::numeric::{ComplexLuSolver, Factors, breakdown, shape};
use crate::{C64 as Z, ComplexCscMatrix as Matrix, ComplexOp, LuError};
use std::time::Instant;

fn inf(v: &[Z]) -> f64 {
    v.iter()
        .map(|z| {
            if z.is_finite() {
                z.norm()
            } else {
                f64::INFINITY
            }
        })
        .fold(0., f64::max)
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
pub(super) fn residual(a: &Matrix, x: &[Z], b: &[Z], t: bool, an: f64) -> (Vec<Z>, f64) {
    let mut r = b.to_vec();
    let mut tail = vec![Z::ZERO; b.len()];
    for j in 0..a.n() {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let (i, j) = if t { (j, i) } else { (i, j) };
            let z = a.values[p];
            let w = x[j];
            add_product(&mut r[i].re, &mut tail[i].re, -z.re, w.re);
            add_product(&mut r[i].re, &mut tail[i].re, z.im, w.im);
            add_product(&mut r[i].im, &mut tail[i].im, -z.re, w.im);
            add_product(&mut r[i].im, &mut tail[i].im, -z.im, w.re);
        }
    }
    for (v, w) in r.iter_mut().zip(tail) {
        *v += w
    }
    let (rn, xn, bn) = (inf(&r), inf(x), inf(b));
    let d = an * xn + bn;
    let eta = if !rn.is_finite() || !an.is_finite() || !xn.is_finite() || !bn.is_finite() {
        f64::INFINITY
    } else if rn == 0. {
        0.
    } else if d.is_infinite() {
        if xn >= 1. {
            ((rn * 0.5) / xn) / (0.5 * an + 0.5 * bn / xn)
        } else {
            (rn * 0.5) / (an * (0.5 * xn) + 0.5 * bn)
        }
    } else {
        rn / d
    };
    (r, eta)
}
fn rotate(c: f64, s: Z, u: Z, v: Z) -> (Z, Z) {
    (u * c + s * v, v * c - s.conj() * u)
}
// One restart of right-preconditioned GMRES. Complex Arnoldi uses a
// Hermitian inner product even for the ordinary transpose solve.
fn cycle(a: &Matrix, f: &Factors, r: &[Z], t: bool, steps: &mut usize) -> Option<Vec<Z>> {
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
        z.push(f.once(&v[j], t));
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
        let start = Instant::now();
        let n = self.n();
        if n.checked_mul(nrhs) != Some(b.len()) || out.len() != b.len() {
            return Err(shape());
        }
        if b.iter().any(|z| !z.is_finite()) {
            return Err(LuError::InvalidMatrix("nonfinite RHS".into()));
        }
        let f = self
            .factors
            .as_ref()
            .ok_or_else(|| LuError::InvalidOption("not factored".into()))?;
        let a = self.matrix.as_ref().unwrap();
        let t = op != ComplexOp::N;
        let adj = op == ComplexOp::H;
        let norm = *self.norms[t as usize]
            .get_or_insert_with(|| if t { a.one_norm() } else { a.inf_norm() });
        self.stats.backward_err = 0.;
        self.stats.ir_iters = 0;
        self.stats.gmres_inner_iters = 0;
        for (b, dst) in b.chunks(n.max(1)).zip(out.chunks_mut(n.max(1))) {
            let conjugate: Vec<_>;
            let b = if adj {
                conjugate = b.iter().map(|z| z.conj()).collect();
                &conjugate[..]
            } else {
                b
            };
            let mut x = f.once(b, t);
            let (mut r, mut eta) = residual(a, &x, b, t, norm);
            let mut steps = 0;
            for _ in 0..self.opts.ir_max_iters {
                if eta <= self.opts.ir_tol {
                    break;
                }
                let mut next = f.once(&r, t);
                for i in 0..n {
                    next[i] += x[i]
                }
                let (res, e) = residual(a, &next, b, t, norm);
                steps += 1;
                if !(e < eta) {
                    break;
                }
                let stalled = e > eta * 0.5;
                x = next;
                r = res;
                eta = e;
                if stalled {
                    break;
                }
            }
            if self.opts.ir_max_iters > 0 && self.opts.use_gmres_ir {
                for _ in 0..8 {
                    if eta <= self.opts.ir_tol {
                        break;
                    }
                    let Some(mut next) = cycle(a, f, &r, t, &mut self.stats.gmres_inner_iters)
                    else {
                        break;
                    };
                    for i in 0..n {
                        next[i] += x[i]
                    }
                    let (res, e) = residual(a, &next, b, t, norm);
                    if !(e < eta) {
                        break;
                    }
                    x = next;
                    r = res;
                    eta = e;
                }
            }
            if !eta.is_finite() || x.iter().any(|z| !z.is_finite()) {
                return Err(breakdown());
            }
            if self.opts.ir_max_iters > 0 && eta > self.opts.ir_tol.max(1e-4) {
                return Err(LuError::NumericalBreakdown(format!(
                    "complex refinement stalled at {eta:e}"
                )));
            }
            self.stats.ir_iters = self.stats.ir_iters.max(steps);
            self.stats.backward_err = self.stats.backward_err.max(eta);
            for (dst, z) in dst.iter_mut().zip(x) {
                *dst = if adj { z.conj() } else { z }
            }
        }
        self.stats.solve_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BtfMode, LuOptions};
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
            let x = cycle(&a, s.factors.as_ref().unwrap(), &b, t, &mut steps).unwrap();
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
