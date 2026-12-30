use native_lu::ffi::*;
use native_lu::{
    ActualPrecision, BtfMode, C64 as Z, ComplexCscMatrix as A, ComplexLuSolver as Solver,
    ComplexOp as Op, LuOptions, OrderingStrategy, PrecisionMode, ScalingMode,
};
use std::ptr::null;
fn check(a: &A, s: &mut Solver) {
    let n = a.n();
    let x: Vec<_> = (0..n)
        .map(|i| Z::new((i as f64).cos(), 0.2 + i as f64 / n as f64))
        .collect();
    for op in [Op::N, Op::T, Op::H] {
        let mut b = vec![Z::ZERO; n];
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let z = a.values[p];
                match op {
                    Op::N => b[i] += z * x[j],
                    Op::T => b[j] += z * x[i],
                    Op::H => b[j] += z.conj() * x[i],
                }
            }
        }
        let mut bb = b.clone();
        bb.extend(b.iter().map(|z| *z * Z::new(0., 1.)));
        let y = s.solve_multi_rhs_op(&bb, 2, op).unwrap();
        assert!(s.stats().backward_err < 1e-12);
        for i in 0..n {
            assert!(
                (y[i] - x[i]).norm() < 1e-9,
                "{op:?} {i} {:?} {:?}",
                y[i],
                x[i]
            );
            assert!((y[n + i] - x[i] * Z::new(0., 1.)).norm() < 1e-9)
        }
    }
}
fn opts() -> LuOptions {
    LuOptions {
        num_threads: 2,
        ..Default::default()
    }
}
#[test]
fn matrix_market_symmetries() {
    for (sym, mirror) in [
        ("symmetric", Z::new(1., 2.)),
        ("hermitian", Z::new(1., -2.)),
        ("skew-symmetric", Z::new(-1., -2.)),
        ("general", Z::new(0., 3.)),
    ] {
        let entries = match sym {
            "skew-symmetric" => "1\n2 1 1 2",
            "general" => "4\n2 1 1 2\n1 2 0 3\n1 1 3 2\n2 2 2 0",
            _ => "3\n1 1 4 0\n2 1 1 2\n2 2 -3 0",
        };
        let file =
            format!("%%MatrixMarket matrix coordinate complex {sym}\n% fixture\n2 2 {entries}\n");
        let a = A::from_mtx_reader(file.as_bytes()).unwrap();
        assert_eq!(a.values[a.col_ptr[1]], mirror);
        check(&a, &mut Solver::analyze_and_factor(&a, opts()).unwrap());
    }
    assert!(
        A::from_mtx_reader(
            &b"%%MatrixMarket matrix coordinate complex hermitian\n1 1 1\n1 1 0 1"[..]
        )
        .is_err()
    );
}
#[test]
fn indefinite_grid_and_block_engines() {
    for (w, btf) in [
        (23, BtfMode::Off),
        (11, BtfMode::Force),
        (20, BtfMode::Force),
        (6, BtfMode::Force),
    ] {
        let n = w * w;
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            for (j, z) in [
                (i, Z::new(0.7, 0.12)),
                (i + 1, Z::new(-1., 0.03)),
                (i + w, Z::new(-1., -0.01)),
            ] {
                if j >= n || j == i + 1 && j % w == 0 {
                    continue;
                }
                r.push(i);
                c.push(j);
                v.push(z);
                if j != i {
                    r.push(j);
                    c.push(i);
                    v.push(z)
                }
            }
        }
        let mut a = A::from_triplets(n, n, &r, &c, &v).unwrap();
        let mut s = Solver::analyze_and_factor(&a, LuOptions { btf, ..opts() }).unwrap();
        check(&a, &mut s);
        for z in &mut a.values {
            *z = z.conj()
        }
        s.refactor_values(&a.values).unwrap();
        check(&a, &mut s);
        if btf == BtfMode::Off {
            assert!(s.stats().num_supernodes > 1);
            assert!(s.extract_lu_csc().is_some())
        }
    }
}
#[test]
fn forced_delay_and_pivot_breaking_refactor() {
    let mut a = A::new(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![Z::ONE, Z::from(0.2), Z::new(0., 1.), Z::ONE],
    )
    .unwrap();
    for btf in [BtfMode::Off, BtfMode::Force] {
        let mut s = Solver::analyze_and_factor(
            &a,
            LuOptions {
                scaling: ScalingMode::None,
                ordering: OrderingStrategy::Natural,
                pivot_tol: 1.,
                btf,
                ..opts()
            },
        )
        .unwrap();
        check(&a, &mut s);
        a.values[0] = Z::ZERO;
        a.values[1] = Z::ONE;
        s.refactor_values(&a.values).unwrap();
        check(&a, &mut s);
        assert!(s.refactor_values(&[Z::ONE; 4]).is_err());
        assert!(!s.is_factored());
        assert!(s.solve(&[Z::ONE; 2]).is_err());
        s.refactor_values(&a.values).unwrap();
        check(&a, &mut s);
        assert!(s.refactor_values(&[Z::new(1., f64::NAN); 4]).is_err());
        assert!(s.solve(&[Z::new(f64::NAN, 0.); 2]).is_err());
        a.values[0] = Z::ONE;
        a.values[1] = Z::from(0.2)
    }
}
#[test]
fn unscaled_triangular_and_singleton_guard() {
    let a = A::new(
        2,
        2,
        vec![0, 1, 3],
        vec![0, 0, 1],
        vec![Z::ONE, Z::new(0., 1e16), Z::ONE],
    )
    .unwrap();
    let mut solver = Solver::analyze_and_factor(
        &a,
        LuOptions {
            scaling: ScalingMode::None,
            ordering: OrderingStrategy::Natural,
            btf: BtfMode::Off,
            ..opts()
        },
    )
    .unwrap();
    assert_eq!(solver.solve(&[Z::ONE, Z::ZERO]).unwrap(), [Z::ONE, Z::ZERO]);
    let a = A::new(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![Z::ONE, Z::new(0., 1e-18)],
    )
    .unwrap();
    let solver = Solver::analyze_and_factor(
        &a,
        LuOptions {
            btf: BtfMode::Force,
            small_pivot_tol: 1e-12,
            ..opts()
        },
    )
    .unwrap();
    assert_eq!(solver.stats().num_singletons, 2);
    assert_eq!(solver.stats().tiny_pivots, 1);
}
#[test]
fn failed_complex_solve_clears_the_last_success() {
    let a = A::new(1, 1, vec![0, 1], vec![0], vec![Z::new(0.25, 0.)]).unwrap();
    let mut solver = Solver::analyze_and_factor(&a, opts()).unwrap();
    assert_eq!(solver.solve(&[Z::ONE]).unwrap()[0], Z::new(4., 0.));
    assert!(solver.solve(&[Z::new(f64::MAX, 0.)]).is_err());
    let stats = solver.stats();
    assert_eq!(stats.solve_ms, 0.);
    assert_eq!(stats.backward_err, f64::INFINITY);
    assert_eq!((stats.ir_iters, stats.gmres_inner_iters), (0, 0));
    assert_eq!(solver.solve(&[Z::ONE]).unwrap()[0], Z::new(4., 0.));
    assert_eq!(solver.stats().backward_err, 0.);
}

#[test]
fn extreme_division_and_scaling() {
    // A naive d/c rounds to zero here, losing a representable real quotient.
    let z = Z::new(0., 2f64.powi(1000)) / Z::new(2f64.powi(600), 2f64.powi(-600));
    assert_eq!(z.re, 2f64.powi(-800));
    assert_eq!(z.im, 2f64.powi(400));
    for d in [1e-310, 1e-200, 1e200, f64::MAX] {
        let z = Z::new(d, d);
        assert!((z / z - Z::ONE).norm() < 1e-14)
    }
    let a = A::new(
        3,
        3,
        vec![0, 1, 2, 3],
        vec![1, 2, 0],
        vec![Z::new(0., 1e-120), Z::new(1e120, -1e120), Z::new(-1., 1.)],
    )
    .unwrap();
    for scaling in [
        ScalingMode::Mc64,
        ScalingMode::Ruiz,
        ScalingMode::Auto,
        ScalingMode::None,
    ] {
        let mut s = Solver::analyze_and_factor(
            &a,
            LuOptions {
                scaling,
                btf: BtfMode::Off,
                ..opts()
            },
        )
        .unwrap();
        check(&a, &mut s)
    }
}
#[test]
fn concurrent_abi_alias_and_duplicates() {
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| unsafe {
                let mut h = std::ptr::null_mut();
                let v = [Z::new(1., 2.), Z::new(0., -1.)];
                let p = [0i64, 2];
                let r = [0i64, 0];
                let opts = NativeLuOptions {
                    precision: NATIVE_LU_PRECISION_FP32_IR,
                    num_threads: 1,
                    ..Default::default()
                };
                assert_eq!(
                    native_lu_z_analyze_i64(1, 2, p.as_ptr(), r.as_ptr(), null(), &opts, &mut h),
                    0
                );
                let mut precision = -99;
                assert_eq!(native_lu_z_factor_precision(h, &mut precision), 0);
                assert_eq!(precision, NATIVE_LU_PRECISION_NOT_FACTORED);
                assert_eq!(native_lu_z_factor(h, v.as_ptr()), 0);
                assert_eq!(native_lu_z_factor_precision(h, &mut precision), 0);
                assert!(matches!(
                    precision,
                    NATIVE_LU_PRECISION_FP64_FALLBACK | NATIVE_LU_PRECISION_FP32_IR
                ));
                assert_eq!(
                    native_lu_z_factor_precision(h, std::ptr::null_mut()),
                    NATIVE_LU_ERR_INVALID_ARGS
                );
                let mut b = Z::new(1., -1.);
                assert_eq!(native_lu_z_solve_adjoint(h, &b, &mut b), 0);
                assert_eq!(b, Z::ONE);
                assert_eq!(native_lu_z_solve_multi(h, 1, 9, &b, &mut b), -1);
                for (width, expected) in [(0, 0), (-1, NATIVE_LU_ERR_INVALID_ARGS)] {
                    assert_eq!(
                        native_lu_z_solve_multi(h, width, 2, null(), std::ptr::null_mut()),
                        expected
                    );
                }
                // Reject a bad U buffer before touching L.
                let mut lp = [-1i64; 2];
                let mut lr = [-1i64; 1];
                let mut lv = [Z::ZERO; 1];
                let mut up = [-1i64; 2];
                let mut ur = [-1i64; 1];
                assert_eq!(
                    native_lu_z_extract_lu_csc(
                        h,
                        lp.as_mut_ptr(),
                        lr.as_mut_ptr(),
                        lv.as_mut_ptr(),
                        up.as_mut_ptr(),
                        ur.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    NATIVE_LU_ERR_INVALID_ARGS
                );
                assert_eq!(lp, [-1, -1]);
                assert_eq!(lr, [-1]);
                assert_eq!(lv, [Z::ZERO]);
                assert_eq!(
                    native_lu_z_refactor(h, [Z::new(3., f64::NAN); 2].as_ptr()),
                    -1
                );
                native_lu_z_free(h)
            });
        }
    });
}

#[test]
fn phase_only_upper_refactor_across_btf_blocks() {
    // All singleton magnitudes and both couplings stay fixed while phase changes.
    let mut a = A::new(
        4,
        4,
        vec![0, 1, 2, 5, 7],
        vec![0, 1, 0, 2, 3, 2, 3],
        vec![
            Z::ONE,
            Z::new(1., 1.),
            Z::new(0., 2.),
            Z::from(2.),
            Z::from(-1.),
            Z::new(1., 1.),
            Z::from(3.),
        ],
    )
    .unwrap();
    let mut s = Solver::analyze_and_factor(
        &a,
        LuOptions {
            btf: BtfMode::Force,
            ..opts()
        },
    )
    .unwrap();
    assert!(s.stats().num_btf_blocks > 1);
    check(&a, &mut s);
    for value in &mut a.values {
        *value = value.conj()
    }
    s.refactor_values(&a.values).unwrap();
    check(&a, &mut s);
}

#[test]
fn numerical_delays_cross_supernode_boundaries() {
    let n = 96;
    let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
    for j in 0..n {
        for (i, z) in [
            (j, Z::from(1e-4)),
            ((j + 1) % n, Z::new(1., 0.25)),
            ((j + n - 1) % n, Z::from(-0.2)),
        ] {
            r.push(i);
            c.push(j);
            v.push(z);
        }
    }
    let a = A::from_triplets(n, n, &r, &c, &v).unwrap();
    let mut s = Solver::analyze_and_factor(
        &a,
        LuOptions {
            btf: BtfMode::Off,
            ordering: OrderingStrategy::Natural,
            scaling: ScalingMode::None,
            supernode_relax: 1,
            pivot_tol: 1.,
            ..opts()
        },
    )
    .unwrap();
    assert!(s.stats().delayed_pivots > 0);
    check(&a, &mut s);
}

#[test]
fn many_rhs_across_symmetric_and_general_refactors() {
    // One dense separator and many smaller supernodes. Column 33 starts a
    // partial batch. All unknowns are independent across right-hand sides.
    let n = 269usize;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in j..n {
            if i > j + 2 && j < 62 && i != j + 109 {
                continue;
            }
            let z = if i == j {
                Z::new(4., 0.7)
            } else {
                Z::new(
                    0.01 * ((i * 23 + j) as f64).cos(),
                    0.003 * ((i + 17 * j) as f64).sin(),
                )
            };
            r.push(i);
            c.push(j);
            v.push(z);
            if i != j {
                r.push(j);
                c.push(i);
                v.push(z);
            }
        }
    }
    let mut a = A::from_triplets(n, n, &r, &c, &v).unwrap();
    let mut s = Solver::analyze_and_factor(
        &a,
        LuOptions {
            scaling: ScalingMode::None,
            ordering: OrderingStrategy::Natural,
            btf: BtfMode::Off,
            ir_max_iters: 0,
            ..opts()
        },
    )
    .unwrap();
    let original_flops = s.stats().flops_factor;
    let original = a.values[1];
    for (delta, nrhs) in [(Z::ZERO, 37), (Z::new(0.4, -0.5), 9), (Z::ZERO, 4)] {
        a.values[1] = original + delta;
        s.refactor_values(&a.values).unwrap();
        if delta != Z::ZERO {
            assert!(s.stats().flops_factor > original_flops * 1.8);
        } else {
            assert_eq!(s.stats().flops_factor, original_flops);
        }
        let expected: Vec<_> = (0..n * nrhs)
            .map(|p| Z::new(((p * p + 1) as f64).sin(), ((p * 3 + 13) as f64).cos()))
            .collect();
        for op in [Op::N, Op::T, Op::H] {
            let mut b = vec![Z::ZERO; n * nrhs];
            for (x, rhs) in expected.chunks(n).zip(b.chunks_mut(n)) {
                for j in 0..n {
                    for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                        let (i, z) = (a.row_idx[p], a.values[p]);
                        match op {
                            Op::N => rhs[i] += z * x[j],
                            Op::T => rhs[j] += z * x[i],
                            Op::H => rhs[j] += z.conj() * x[i],
                        }
                    }
                }
            }
            let actual = s.solve_multi_rhs_op(&b, nrhs, op).unwrap();
            assert!(s.stats().backward_err < 1e-13);
            for (p, (&x, &y)) in expected.iter().zip(&actual).enumerate() {
                assert!((x - y).norm() < 1e-12, "{op:?} {p}: {x:?} vs {y:?}");
            }
        }
    }
}

fn coupled_dense(n: usize) -> A {
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..n {
            row.push(i);
            col.push(j);
            val.push(if i == j {
                Z::new(4.0, -0.5)
            } else {
                Z::new(0.01 * ((i * j + 2) as f64).cos(), -0.001)
            });
        }
    }
    A::from_triplets(n, n, &row, &col, &val).unwrap()
}

#[test]
fn roundoff_symmetric_rechecks_full_values_after_refactor() {
    let mut a = coupled_dense(129);
    let mut solver = Solver::analyze_and_factor(
        &a,
        LuOptions {
            btf: BtfMode::Off,
            ordering: OrderingStrategy::Natural,
            ..opts()
        },
    )
    .unwrap();
    let symmetric_cost = solver.stats().flops_factor;
    let pos = a.col_ptr[1];
    let orig = a.values[pos];
    for change in [f64::EPSILON, 0.125, -f64::EPSILON, 0.] {
        a.values[pos] = orig + Z::new(0., change);
        solver.refactor_values(&a.values).unwrap();
        if change.abs() <= f64::EPSILON {
            assert_eq!(solver.stats().flops_factor, symmetric_cost);
        } else {
            assert!(solver.stats().flops_factor > 1.8 * symmetric_cost);
        }
        check(&a, &mut solver);
    }
}

#[test]
fn complex_mixed_refinement_and_rank_guard() {
    let opts = LuOptions {
        precision: PrecisionMode::Fp32Ir,
        btf: BtfMode::Off,
        scaling: ScalingMode::None,
        ordering: OrderingStrategy::Natural,
        ..opts()
    };
    let mut a = coupled_dense(253);
    a.values[1] += Z::new(0.1, 0.125);
    let mut s = Solver::analyze_and_factor(&a, opts.clone()).unwrap();
    assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
    check(&a, &mut s);
    assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
    assert!(s.stats().ir_iters > 0);
    // Columns that differ below the FP32 rounding threshold must use
    // double precision to decide rank. Then restore the original values.
    let mut v = a.values.clone();
    let n = a.n();
    v.copy_within(..n, n);
    v[n + 1] += Z::from(2e-10);
    s.refactor_values(&v).unwrap();
    assert_eq!(s.stats().precision_used, ActualPrecision::Fp64Fallback);
    let b = vec![Z::ONE; n];
    s.solve(&b).unwrap();
    assert!(s.stats().backward_err < 1e-12);
    v.copy_within(..n, n);
    assert!(s.refactor_values(&v).is_err());
    assert!(!s.is_factored());
    assert_eq!(s.stats().nnz_l + s.stats().nnz_u, 0);
    assert_eq!(s.stats().factor_ms, 0.);
    assert_eq!(s.stats().solve_ms, 0.);
    assert_eq!(s.stats().n, n);
    s.refactor_values(&a.values).unwrap();
    assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
    check(&a, &mut s);
    // A tolerance that cannot be met forces one fresh full precision
    // factorization, even after several successful FP32 solves.
    let mut tight = Solver::analyze_and_factor(
        &a,
        LuOptions {
            ir_tol: 0.,
            ir_max_iters: 1,
            use_gmres_ir: false,
            ..opts.clone()
        },
    )
    .unwrap();
    assert_eq!(tight.stats().precision_used, ActualPrecision::Fp32);
    tight.solve(&b).unwrap();
    assert_eq!(tight.stats().precision_used, ActualPrecision::Fp64Fallback);
    check(&a, &mut tight);
    tight.refactor_values(&a.values).unwrap();
    assert_eq!(tight.stats().precision_used, ActualPrecision::Fp64Fallback);
    tight.analyze(&a).unwrap();
    tight.factor(&a).unwrap();
    assert_eq!(tight.stats().precision_used, ActualPrecision::Fp32);
    let mut loose = Solver::analyze_and_factor(
        &a,
        LuOptions {
            ir_tol: 1e-3,
            ..opts.clone()
        },
    )
    .unwrap();
    loose.solve(&b).unwrap();
    assert!(loose.stats().ir_iters > 0);
    assert!(loose.stats().backward_err <= 1e-12);
    assert_eq!(loose.stats().precision_used, ActualPrecision::Fp32);
    let mut no_ir = Solver::analyze_and_factor(
        &a,
        LuOptions {
            ir_max_iters: 0,
            ..opts
        },
    )
    .unwrap();
    assert_eq!(no_ir.stats().precision_used, ActualPrecision::Fp64Fallback);
    check(&a, &mut no_ir);
}

#[test]
fn mixed_precision_balances_extreme_entries_and_retries_outside_range() {
    let a = coupled_dense(83);
    for (scale, expected) in [
        (1e-150, ActualPrecision::Fp32),
        (1e150, ActualPrecision::Fp32),
        (1e-280, ActualPrecision::Fp64Fallback),
        (1e290, ActualPrecision::Fp64Fallback),
    ] {
        let mut scaled = a.clone();
        scaled.values.iter_mut().for_each(|z| *z = *z * scale);
        let mut solver = Solver::analyze_and_factor(
            &scaled,
            LuOptions {
                btf: BtfMode::Off,
                precision: PrecisionMode::Fp32Ir,
                ordering: OrderingStrategy::Natural,
                scaling: ScalingMode::None,
                ..opts()
            },
        )
        .unwrap();
        assert_eq!(solver.stats().precision_used, expected);
        check(&scaled, &mut solver);
        assert_eq!(solver.stats().precision_used, expected);
        solver.refactor_values(&a.values).unwrap();
        assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
        check(&a, &mut solver);
    }
}

#[test]
fn cli_hermitian_external_rhs_and_dump() {
    use std::{fs, process::Command};
    let root = std::env::temp_dir().join(format!("native-lu-complex-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let matrix = root.join("input.mtx");
    let rhs = root.join("rhs.bin");
    let out = root.join("x.bin");
    fs::write(
        &matrix,
        "%%MatrixMarket matrix coordinate complex hermitian\n2 2 3\n1 1 4 0\n2 1 1 2\n2 2 -3 0\n",
    )
    .unwrap();
    // A [1, i]^T = [6+i, 1-i]^T.
    fs::write(
        &rhs,
        [6f64, 1., 1., -1.]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_native-lu-bench"))
        .arg("--mtx")
        .arg(&matrix)
        .arg("--rhs")
        .arg(&rhs)
        .arg("--dump-x")
        .arg(&out)
        .args([
            "--threads",
            "1",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--refactor-iters",
            "1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    assert!(
        String::from_utf8(run.stdout)
            .unwrap()
            .contains("\"status\":\"ok\"")
    );
    let bytes = fs::read(&out).unwrap();
    assert_eq!(bytes.len(), 32);
    for (lane, want) in bytes.chunks_exact(8).zip([1., 0., 0., 1.]) {
        assert!((f64::from_le_bytes(lane.try_into().unwrap()) - want).abs() < 1e-14)
    }
    for path in [matrix, rhs, out] {
        fs::remove_file(path).unwrap()
    }
    fs::remove_dir(root).unwrap()
}
