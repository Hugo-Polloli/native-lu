//! Normwise stopping alone can miss an entire small equation. In this example
//! elimination rounds 1 + 1e-20 to 1, so back substitution loses both small
//! components. Repeat the check on a batch with independently converged columns.
use native_lu::{
    BtfMode, C64 as Z, ComplexCscMatrix, ComplexLuSolver, ComplexOp, CscMatrix, LuOptions,
    LuSolver, OrderingStrategy, PrecisionMode, ScalingMode,
};

const ROW: &[usize] = &[0, 2, 1, 2, 0, 1];
const COL: &[usize] = &[0, 0, 1, 1, 2, 2];
const TINY: f64 = 1e-20;

fn opts(precision: PrecisionMode) -> LuOptions {
    LuOptions {
        precision,
        num_threads: 1,
        ordering: OrderingStrategy::Natural,
        scaling: ScalingMode::None,
        btf: BtfMode::Off,
        use_gmres_ir: false,
        ir_max_iters: 1,
        ..LuOptions::default()
    }
}

#[test]
fn small_equation_real() {
    let a = CscMatrix::from_triplets(3, 3, ROW, COL, &[2., 1., 2., 1., 1., 1.]).unwrap();
    let b = [1., 1., TINY];
    for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
        let mut lu = LuSolver::analyze_and_factor(&a, opts(precision)).unwrap();
        let check = |x: &[f64]| {
            assert!(
                (x[0] + x[1] - TINY).abs() <= 1e-10 * TINY,
                "{precision:?} {x:?}"
            );
            assert_eq!(x[2], 1.);
        };
        check(&lu.solve(&b).unwrap());
        check(&lu.solve_transpose(&b).unwrap());
        let mut batch = [0.; 12];
        batch[3..6].copy_from_slice(&b);
        batch[9..].copy_from_slice(&[1., 1., 0.]);
        let x = lu.solve_multi_rhs(&batch, 4).unwrap();
        check(&x[3..6]);
        assert_eq!(&x[..3], &[0.; 3]);
        assert_eq!(&x[6..], &[0., 0., 0., 0., 0., 1.]);
        assert!(lu.stats().ir_iters <= 1);
        assert!(lu.stats().backward_err <= 1e-12);
    }
    let mut unrefined = opts(PrecisionMode::Fp64);
    unrefined.ir_max_iters = 0;
    let mut lu = LuSolver::analyze_and_factor(&a, unrefined).unwrap();
    assert_eq!(lu.solve(&b).unwrap(), [0., 0., 1.]);
    assert_eq!(lu.stats().ir_iters, 0);
}

#[test]
fn subnormal_equation_is_not_discarded() {
    // The small even mantissa permits an exactly representable split.
    let tiny = f64::from_bits(20_000);
    let a = CscMatrix::from_triplets(3, 3, ROW, COL, &[2., 1., 2., 1., 1., 1.]).unwrap();
    let mut lu = LuSolver::analyze_and_factor(&a, opts(PrecisionMode::Fp64)).unwrap();
    let x = lu.solve(&[1., 1., tiny]).unwrap();
    assert_eq!(x[0] + x[1], tiny);
    assert_eq!(x[2], 1.);
}

#[test]
fn small_equation_complex() {
    let u = Z::new(1., 0.5);
    let v = Z::new(2., 0.);
    for w in [u, Z::new(0.5, 0.25)] {
        let a = ComplexCscMatrix::from_triplets(3, 3, ROW, COL, &[v, u, v, u, w, w]).unwrap();
        for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
            let mut lu = ComplexLuSolver::analyze_and_factor(&a, opts(precision)).unwrap();
            for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
                let (top, last) = match op {
                    ComplexOp::N => (w, u),
                    ComplexOp::T => (u, w),
                    ComplexOp::H => (u.conj(), w.conj()),
                };
                let b = [top, top, last * TINY];
                let check = |x: &[Z]| {
                    assert!(
                        (last * (x[0] + x[1]) - b[2]).norm() <= 1e-10 * b[2].norm(),
                        "{precision:?} {op:?} {x:?}"
                    );
                    assert!((x[2] - Z::ONE).norm() < 1e-12);
                };
                check(&lu.solve_multi_rhs_op(&b, 1, op).unwrap());
                let mut batch = [Z::ZERO; 24];
                batch[6..9].copy_from_slice(&b);
                batch[21..].copy_from_slice(&b);
                let x = lu.solve_multi_rhs_op(&batch, 8, op).unwrap();
                check(&x[6..9]);
                check(&x[21..]);
                assert_eq!(&x[..6], &[Z::ZERO; 6]);
                assert_eq!(&x[9..21], &[Z::ZERO; 12]);
                assert!(lu.stats().ir_iters <= 1);
                assert!(lu.stats().backward_err <= 1e-12);
            }
        }
    }
}

#[test]
fn shrinking_a_real_equation_can_leave_the_ratio_at_one() {
    // When the small unknowns initially have the wrong sign, both the
    // residual and the row scale shrink before their ratio can improve.
    for (d, u, tiny) in [
        (2., 3., 1e-35),
        (2.3, 1.1, 1e-35),
        // The large residual shrinks by 16 orders of magnitude, but
        // the ratio rounds from just below 1 to 1 after the first step.
        (2., 3., 4e-33),
    ] {
        let a = CscMatrix::from_triplets(3, 3, ROW, COL, &[d, 1., d, 1., u, u]).unwrap();
        let mut options = opts(PrecisionMode::Fp64);
        options.ir_max_iters = 5;
        let b = [1., 1., tiny];
        let mut lu = LuSolver::analyze_and_factor(&a, options).unwrap();
        let check = |x: &[f64]| {
            assert!((x[0] + x[1] - b[2]).abs() <= 1e-10 * b[2], "{x:?}");
        };
        check(&lu.solve(&b).unwrap());
        for x in lu.solve_multi_rhs(&b.repeat(8), 8).unwrap().chunks_exact(3) {
            check(x);
        }
    }
}

#[test]
fn complex_correction_keeps_a_small_equation_below_rounding_noise() {
    // Dividing by 1 + 0.5i yields a rounded 0.8 - 0.4i. A compensated
    // residual exposes the rounding in the first two equations. Propagating
    // it through the factors can swallow the entire last equation again.
    for (d, u, value, budget) in [
        (2., Z::new(1., 0.5), 1e-35, 1),
        (2., Z::new(1., 0.3), 1e-35, 5),
        (2.3, Z::new(1., 0.5), -2e-35, 5),
    ] {
        let tiny = Z::from(value);
        let b = [Z::ONE, Z::ONE, tiny];
        for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
            let (last, top) = match op {
                ComplexOp::N => (Z::ONE, u),
                ComplexOp::T => (u, Z::ONE),
                ComplexOp::H => (u.conj(), Z::ONE),
            };
            let v = Z::from(d);
            let a = ComplexCscMatrix::from_triplets(3, 3, ROW, COL, &[v, last, v, last, top, top])
                .unwrap();
            for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
                let mut options = opts(precision);
                for columns in [1, 8] {
                    // A batched kernel can start with two rounded nonzero
                    // components. Removing those can take an extra step.
                    let budget = if columns == 1 && op == ComplexOp::N {
                        budget
                    } else {
                        5
                    };
                    options.ir_max_iters = budget;
                    let mut lu = ComplexLuSolver::analyze_and_factor(&a, options.clone()).unwrap();
                    let mut rhs = vec![Z::ZERO; 3 * columns];
                    rhs[..3].copy_from_slice(&b);
                    if columns > 1 {
                        rhs[12..15].copy_from_slice(&b);
                        rhs[21..].copy_from_slice(&[u, u, Z::ZERO]);
                    }
                    let x = lu.solve_multi_rhs_op(&rhs, columns, op).unwrap();
                    for (r, y) in rhs.chunks_exact(3).zip(x.chunks_exact(3)) {
                        if r == b {
                            assert!(
                                (y[0] + y[1] - tiny).norm() <= 1e-10 * tiny.norm(),
                                "{precision:?} {op:?} {budget} {columns} {y:?}"
                            );
                        } else if r[0] == Z::ZERO {
                            assert_eq!(y, &[Z::ZERO; 3]);
                        } else {
                            assert!((y[2] - Z::ONE).norm() <= 1e-12);
                        }
                    }
                    assert!(lu.stats().ir_iters <= budget);
                    assert!(lu.stats().backward_err <= 1e-12);
                }
            }
        }
    }
}

#[test]
fn dominant_residual_in_a_satisfied_equation_is_not_propagated() {
    use native_lu::numeric::gp_lu::{GpFactors, GpPivotPolicy, GpWorkspace, gp_factor_into};
    use native_lu::numeric::solve::solve_with_ir;
    let a = CscMatrix::from_triplets(3, 3, &[0, 1, 2], &[0, 1, 2], &[1.; 3]).unwrap();
    // In this approximate inverse the last output is (b[2] + b[0]) - b[1].
    // The correction to the first component swamps the last RHS and makes
    // the trial's third component negative. The first equation is already
    // accurate to 14 digits, so a correction confined to the third works.
    let d = 1. - 64. * f64::EPSILON;
    let m = CscMatrix::from_triplets(
        3,
        3,
        &[0, 2, 1, 2, 2],
        &[0, 0, 1, 1, 2],
        &[d, -d, 1., 1., 1.],
    )
    .unwrap();
    let mut options = opts(PrecisionMode::Fp64);
    let mut factors = GpFactors::default();
    gp_factor_into(
        &m,
        None,
        &options,
        GpPivotPolicy::Strict,
        &mut GpWorkspace::with_capacity(3),
        &mut factors,
    )
    .unwrap();
    let b = [1., 1., TINY];
    let mut x = [0.; 3];
    let (steps, eta) = solve_with_ir(&a, &factors, &b, &mut x, &options).unwrap();
    assert_eq!(steps, 1);
    assert_eq!(x[2], TINY);
    assert!(eta < options.ir_tol);

    // With an exact first pivot only the last residual is nonzero. A bad
    // last pivot makes the trial worse. Keep the normwise pass without
    // retrying the same correction.
    let mut wrong = m;
    wrong.values[0] = 1.;
    wrong.values[1] = -1.;
    wrong.values[4] = -1.;
    gp_factor_into(
        &wrong,
        None,
        &options,
        GpPivotPolicy::Strict,
        &mut GpWorkspace::with_capacity(3),
        &mut factors,
    )
    .unwrap();
    options.ir_max_iters = 2;
    let (steps, eta) = solve_with_ir(&a, &factors, &b, &mut x, &options).unwrap();
    assert_eq!(steps, 1);
    assert_eq!(x[2], 0.);
    assert!(eta < options.ir_tol);
}

#[test]
fn mixed_small_equation_retries_in_double_when_rows_stall() {
    // Decimal entries force rounding in the single-precision panels.
    // The global norm already passes as the correction budget runs out.
    let mut options = opts(PrecisionMode::Fp32Ir);
    let a = CscMatrix::from_triplets(3, 3, ROW, COL, &[2.3, 1.3, 2.3, 1.3, 1.3, 1.3]).unwrap();
    let b = [1.3, 1.3, 1.3 * TINY];
    for nrhs in [1, 4] {
        let mut lu = LuSolver::analyze_and_factor(&a, options.clone()).unwrap();
        let x = if nrhs == 1 {
            lu.solve(&b).unwrap()
        } else {
            let mut rows = vec![0.; nrhs * 3];
            rows[..3].copy_from_slice(&b);
            lu.solve_multi_rhs(&rows, nrhs).unwrap()
        };
        assert!((x[0] + x[1] - TINY).abs() <= 1e-10 * TINY, "{nrhs} {x:?}");
        assert!(lu.stats().backward_err <= 1e-12);
    }
    let u = Z::new(1., 0.3);
    let v = Z::new(2.3, 0.);
    let z = ComplexCscMatrix::from_triplets(3, 3, ROW, COL, &[v, u, v, u, u, u]).unwrap();
    for max_iters in [1, 5] {
        options.ir_max_iters = max_iters;
        let mut lu = ComplexLuSolver::analyze_and_factor(&z, options.clone()).unwrap();
        let x = lu.solve(&[u, u, u * TINY]).unwrap();
        assert!(
            (x[0] + x[1] - Z::from(TINY)).norm() <= 1e-10 * TINY,
            "{max_iters} {x:?}"
        );
        assert!(lu.stats().backward_err <= 1e-12);
    }
}
