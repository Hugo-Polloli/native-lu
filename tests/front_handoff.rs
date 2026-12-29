//! Sparse arrowhead systems with a broad dense separator. Two independent
//! leaves cover the entire separator. A small third leaf covers a proper
//! subset so the last leaf and the parent remain different supernodes.
use native_lu::{
    ActualPrecision, BtfMode, C64 as Z, ComplexCscMatrix, ComplexLuSolver, ComplexOp, CscMatrix,
    LuOptions, LuSolver, OrderingStrategy, PrecisionMode, ScalingMode,
};

fn arrow(m: usize, delays: bool) -> CscMatrix {
    const WIDTH: usize = 31;
    const BASE: usize = WIDTH * 2 + 1;
    let n = BASE + m;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    let mut add = |i, j, v| {
        row.push(i);
        col.push(j);
        val.push(v);
    };
    for j in 0..n {
        let weak = delays && matches!(j, 0 | WIDTH | BASE);
        add(j, j, if weak { 1e-7 } else { 6. });
        for i in j + 1..n {
            if j < BASE - 1 {
                if i < BASE && (i == BASE - 1 || i / WIDTH != j / WIDTH) {
                    continue;
                }
            } else if j == BASE - 1 && i != BASE && i != BASE + 5 {
                continue;
            }
            let v = if (i, j) == (BASE, 0) || (i, j) == (BASE + 1, WIDTH) {
                1.
            } else {
                0.0007 * ((i * 13 + j * 7) as f64 + 0.1).cos()
            };
            add(i, j, v);
            add(j, i, v);
        }
    }
    CscMatrix::from_triplets(n, n, &row, &col, &val).unwrap()
}

fn options(precision: PrecisionMode) -> LuOptions {
    LuOptions {
        precision,
        num_threads: 2,
        ordering: OrderingStrategy::Natural,
        btf: BtfMode::Off,
        scaling: ScalingMode::None,
        supernode_relax: 1,
        pivot_tol: 0.5,
        ..Default::default()
    }
}

#[test]
fn sibling_updates_and_delayed_refactors_in_both_real_precisions() {
    // The full leaves cross the 1 MiB FP32 threshold. Their inherited
    // strides differ from the parent and both end with a partial tile.
    let a = arrow(497, false);
    let b = arrow(497, true);
    let n = a.n_cols;
    let x = (0..n).map(|i| (i as f64).sin()).collect::<Vec<_>>();
    let mut rhs = vec![0.; n];
    for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
        let mut solver = LuSolver::analyze_and_factor(&a, options(precision)).unwrap();
        assert!(solver.stats().num_supernodes >= 4);
        for (index, mat) in [&a, &b, &a].into_iter().enumerate() {
            if index != 0 {
                solver.refactor_values(&mat.values).unwrap();
            }
            assert_eq!(solver.stats().delayed_pivots > 0, index == 1);
            let mode = if precision == PrecisionMode::Fp64 {
                ActualPrecision::Fp64
            } else {
                ActualPrecision::Fp32
            };
            assert_eq!(solver.stats().precision_used, mode);
            mat.spmv(&x, &mut rhs);
            for got in [
                solver.solve(&rhs).unwrap(),
                solver.solve_transpose(&rhs).unwrap(),
            ] {
                assert!(x.iter().zip(got).all(|(&x, y)| (x - y).abs() < 1e-9));
            }
            assert_eq!(solver.stats().precision_used, mode);
        }
    }
}

#[test]
fn complex_delayed_symmetric_children_and_root_pivoting() {
    let a = arrow(201, false);
    let b = arrow(201, true);
    let n = a.n_cols;
    let values = |a: &CscMatrix| {
        a.values
            .iter()
            .map(|&v| Z::new(v, v * 0.0625))
            .collect::<Vec<_>>()
    };
    let mut z =
        ComplexCscMatrix::new(n, n, a.col_ptr.clone(), a.row_idx.clone(), values(&a)).unwrap();
    let x = (0..8 * n)
        .map(|i| Z::new((i as f64).cos(), (i as f64 * 0.13).sin()))
        .collect::<Vec<_>>();
    for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
        let mut solver = ComplexLuSolver::analyze_and_factor(&z, options(precision)).unwrap();
        for (index, mat) in [&a, &b, &a].into_iter().enumerate() {
            z.values = values(mat);
            if index != 0 {
                solver.refactor_values(&z.values).unwrap();
            }
            assert!(solver.stats().num_supernodes >= 4);
            assert_eq!(solver.stats().delayed_pivots > 0, index == 1);
            let (l, u) = solver.extract_lu_csc().unwrap();
            assert_eq!((l.n(), u.n()), (n, n));
            for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
                let mut rhs = vec![Z::ZERO; x.len()];
                for (src, dst) in x.chunks(n).zip(rhs.chunks_mut(n)) {
                    for j in 0..n {
                        for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                            let (i, v) = (z.row_idx[p], z.values[p]);
                            match op {
                                ComplexOp::N => dst[i] += v * src[j],
                                ComplexOp::T => dst[j] += v * src[i],
                                ComplexOp::H => dst[j] += v.conj() * src[i],
                            }
                        }
                    }
                }
                let got = solver.solve_multi_rhs_op(&rhs, 8, op).unwrap();
                assert!(x.iter().zip(got).all(|(&x, y)| (x - y).norm() < 1e-9));
                assert!(solver.stats().backward_err < 1e-12);
                if precision == PrecisionMode::Fp32Ir {
                    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
                }
            }
        }
    }
}

// Three nested cliques share all but the last five rows of the root.
// Each intervening long, thin branch forces a new fundamental supernode.
// The thin branches are larger than their siblings in the elimination
// tree, so the dense child appears first in ascending-size postorder.
#[test]
fn chained_direct_updates_then_a_partial_parent() {
    const ROOT: usize = 161;
    const N: usize = ROOT + 209;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    let mut add = |i: usize, j: usize, z: Z| {
        row.push(i);
        col.push(j);
        val.push(z);
    };
    for j in 0..N {
        add(j, j, Z::new(4., (j as f64).sin()));
    }
    let dense: Vec<_> = (0..11).chain(25..36).chain(73..80).chain(ROOT..N).collect();
    for (p, &j) in dense.iter().enumerate() {
        for &i in &dense[p + 1..] {
            if j < ROOT && i >= N - 5 {
                continue;
            }
            let z = Z::new(0.004 * ((17 * i + j) as f64).sin(), -0.002);
            add(i, j, z);
            add(j, i, z);
        }
    }
    for (start, end) in [(11, 25), (36, 73), (80, ROOT)] {
        for j in start..end {
            let z = Z::new(0.1, -0.01);
            add(j + 1, j, z);
            add(j, j + 1, z);
        }
    }
    let mut a = ComplexCscMatrix::from_triplets(N, N, &row, &col, &val).unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(&a, options(PrecisionMode::Fp64)).unwrap();
    assert!(solver.stats().num_supernodes >= 7);
    let x: Vec<_> = (0..N).map(|p| Z::new((p as f64).cos(), 0.05)).collect();
    let original = a.values.clone();
    let complex_flops = solver.stats().flops_factor;
    for pass in 0..7 {
        if pass != 0 {
            a.values.copy_from_slice(&original);
            match pass {
                1 => a.values[1] += Z::new(0.1, 0.12),
                2..=5 => {
                    // A chain of real children can pass its slab directly up
                    // the tree. At a complex parent it must first widen.
                    for z in &mut a.values {
                        z.im = 0.;
                    }
                    if pass == 3 || pass == 4 {
                        a.values.last_mut().unwrap().im = 0.25;
                    }
                    if pass == 4 {
                        a.values[1].im = 0.125;
                    }
                    if pass == 5 {
                        a.values[1].re -= 0.02;
                    }
                }
                _ => {}
            }
            solver.refactor_values(&a.values).unwrap();
            if pass == 2 {
                assert_eq!(4.0 * solver.stats().flops_factor, complex_flops);
            }
        }
        let mut b = vec![Z::ZERO; N];
        for j in 0..N {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                b[a.row_idx[p]] += a.values[p] * x[j];
            }
        }
        let got = solver.solve(&b).unwrap();
        assert!(x.iter().zip(got).all(|(&x, y)| (x - y).norm() < 1e-12));
        assert_eq!(solver.stats().delayed_pivots, 0);
    }
}
