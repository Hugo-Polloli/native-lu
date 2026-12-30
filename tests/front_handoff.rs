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

fn star(leaves: usize) -> CscMatrix {
    let n = leaves + 1;
    let col_ptr = (0..n).map(|i| 2 * i).chain([3 * leaves + 1]).collect();
    let rows = (0..leaves).flat_map(|i| [i, leaves]).chain(0..n).collect();
    let values = (0..leaves)
        .flat_map(|_| [leaves as f64, 1.])
        .chain(std::iter::repeat_n(1., n))
        .collect();
    CscMatrix::new(n, n, col_ptr, rows, values).unwrap()
}

// The last row is the average of all leaf rows. A long sequence of
// rounded divisions and adds must not manufacture a usable root pivot.
#[test]
fn many_real_children_cancel_at_the_root() {
    for leaves in [193, 255, 1000] {
        let a = star(leaves);
        let mut good = a.values.clone();
        *good.last_mut().unwrap() += 0.0625;
        for precision in [PrecisionMode::Fp32Ir, PrecisionMode::Fp64] {
            let mut s = LuSolver::analyze_and_factor(
                &CscMatrix {
                    values: good.clone(),
                    ..a.clone()
                },
                options(precision),
            )
            .unwrap();
            let bad = s.refactor_values(&a.values);
            assert!(
                matches!(bad, Err(native_lu::LuError::Singular(_))),
                "{leaves} {precision:?} {bad:?}"
            );
            assert!(!s.is_factored());
            s.refactor_values(&good).unwrap();
            let mut rhs = vec![1.; leaves + 1];
            rhs[leaves] = 1.0625;
            let x = s.solve(&rhs).unwrap();
            assert!((x[leaves] - 1.).abs() < 1e-10);
        }
    }
}

#[test]
fn many_complex_children_cancel_at_the_root() {
    for leaves in [193, 255, 1000] {
        let a = star(leaves);
        for u in [Z::ONE, Z::new(0., 1.)] {
            let mut z = ComplexCscMatrix {
                n_rows: a.n_rows,
                n_cols: a.n_cols,
                col_ptr: a.col_ptr.clone(),
                row_idx: a.row_idx.clone(),
                values: a.values.iter().copied().map(Z::from).collect(),
            };
            for i in 0..leaves {
                z.values[2 * i + 1] = u;
                z.values[2 * leaves + i] = u.conj();
            }
            let bad = z.values.clone();
            *z.values.last_mut().unwrap() = Z::from(1.0625);
            for precision in [PrecisionMode::Fp32Ir, PrecisionMode::Fp64] {
                let mut s = ComplexLuSolver::analyze_and_factor(&z, options(precision)).unwrap();
                let result = s.refactor_values(&bad);
                assert!(
                    matches!(result, Err(native_lu::LuError::Singular(_))),
                    "{leaves} {u:?} {precision:?} {result:?}"
                );
                assert!(!s.is_factored());
                s.refactor_values(&z.values).unwrap();
                let x = s.solve(&z.values[2 * leaves..]).unwrap();
                assert!((x[leaves] - Z::ONE).norm() < 1e-10);
            }
        }
    }
}

// Both chains have diagonal 1/4, subdiagonal -1 and an edge from the
// root to their first column. Opposite signs on the last row produce
// exactly +4^length and -4^length at the root. The remaining update
// cancels its diagonal but disappears next to either large term.
fn cancellation_chains(length: usize) -> CscMatrix {
    let n = 2 * length + 2;
    let last = n - 1;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    let mut push = |i, j, x| {
        rows.push(i);
        cols.push(j);
        values.push(x);
    };
    for off in [0, length] {
        for j in off..off + length {
            push(j, j, 0.25);
            if j + 1 < off + length {
                push(j + 1, j, -1.);
            }
        }
        push(off, last, 1.);
        push(last, off + length - 1, if off == 0 { -1. } else { 1. });
    }
    let coupling = 2f64.powi(length as i32 - 12);
    push(last - 1, last - 1, 2.);
    push(last, last - 1, coupling);
    push(last - 1, last, coupling);
    push(last, last, coupling * coupling / 2.);
    CscMatrix::from_triplets(n, n, &rows, &cols, &values).unwrap()
}

fn require_singular_front(a: &CscMatrix, tol: f64, relax: usize) {
    check_front_rank(a, tol, relax, true);
}

fn check_front_rank(a: &CscMatrix, tol: f64, relax: usize, singular: bool) {
    let expected = |e: Option<native_lu::LuError>| {
        if singular {
            matches!(e, Some(native_lu::LuError::Singular(_)))
        } else {
            e.is_none()
        }
    };
    let z = ComplexCscMatrix {
        n_rows: a.n_rows,
        n_cols: a.n_cols,
        col_ptr: a.col_ptr.clone(),
        row_idx: a.row_idx.clone(),
        values: a.values.iter().copied().map(Z::from).collect(),
    };
    for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
        let mut opts = options(precision);
        opts.pivot_tol = tol;
        opts.supernode_relax = relax;
        assert!(
            expected(LuSolver::analyze_and_factor(a, opts.clone()).err()),
            "real {precision:?} n={} relax={relax}",
            a.n_rows
        );
        for imaginary in [false, true] {
            let mut input = z.clone();
            if imaginary {
                // A common complex scale keeps all dependencies intact.
                for v in &mut input.values {
                    *v *= Z::new(0., 1.);
                }
            }
            assert!(
                expected(ComplexLuSolver::analyze_and_factor(&input, opts.clone()).err()),
                "complex {precision:?} n={} relax={relax} imaginary={imaginary}",
                a.n_rows
            );
        }
    }
}

#[test]
fn ambiguous_schur_complements_need_two_sided_confirmation() {
    // At t=100 and t=1000, rounding the three separate divisions can
    // leave a pivot above the rejection threshold even though the exact
    // Schur complement is d - t^2 (1/3 + 1/6 - 1/2) = d.
    for t in [100., 1000.] {
        let mut a = CscMatrix::new(
            4,
            4,
            vec![0, 2, 4, 6, 10],
            vec![0, 3, 1, 3, 2, 3, 0, 1, 2, 3],
            vec![3., t, 6., t, -2., t, t, t, t, 0.],
        )
        .unwrap();
        for relax in [1, 4] {
            a.values[9] = 0.;
            require_singular_front(&a, 0.001, relax);
            a.values[9] = 1e-10;
            for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
                let mut opts = options(precision);
                opts.pivot_tol = 0.001;
                opts.supernode_relax = relax;
                LuSolver::analyze_and_factor(&a, opts.clone()).unwrap();
                let z = ComplexCscMatrix {
                    n_rows: 4,
                    n_cols: 4,
                    col_ptr: a.col_ptr.clone(),
                    row_idx: a.row_idx.clone(),
                    values: a.values.iter().map(|&x| Z::new(0., x)).collect(),
                };
                ComplexLuSolver::analyze_and_factor(&z, opts).unwrap();
            }
        }
    }
}

#[test]
fn ambiguous_dense_children_have_opposite_inverse_actions() {
    // Two well-conditioned dense blocks H and -H cancel exactly.
    // The final leaf then cancels the diagonal exactly as well.
    for m in [64, 128] {
        let n = 2 * m + 2;
        let mut rows = vec![];
        let mut cols = vec![];
        let mut values = vec![];
        let mut add = |i, j, x| {
            rows.push(i);
            cols.push(j);
            values.push(x);
        };
        for (off, s) in [(0, 1.), (m, -1.)] {
            for j in off..off + m {
                for i in off..off + m {
                    add(
                        i,
                        j,
                        s * ((if i == j { 1. } else { 0. }) + 1. / m as f64) / 8.,
                    );
                }
                add(j, n - 1, 1.);
                add(n - 1, j, 1.);
            }
        }
        add(n - 2, n - 2, 2.);
        add(n - 1, n - 2, 2f64.powi(-8));
        add(n - 2, n - 1, 2f64.powi(-8));
        add(n - 1, n - 1, 2f64.powi(-17));
        let a = CscMatrix::from_triplets(n, n, &rows, &cols, &values).unwrap();
        require_singular_front(&a, 0.1, 4);
    }
}

#[test]
fn wide_separator_retains_small_entries_despite_opposite_growth() {
    for off_diagonal in [false, true] {
        opposite_growth(off_diagonal, false);
    }
    // A disconnected large coefficient must not suppress growth
    // detection on the two small chains.
    opposite_growth(false, true);
}

fn opposite_growth(off_diagonal: bool, large_leading: bool) {
    // At the last variable each chain contributes exactly +/- 4^27.
    // The extra identity rows widen the separator but cannot affect
    // the last equation. The 1/2 entry must survive on either side of a row swap.
    let mut r = vec![];
    let mut c = vec![];
    let mut v = vec![];
    let mut add = |i, j, x| {
        r.push(i);
        c.push(j);
        v.push(x);
    };
    let offset = usize::from(large_leading);
    if large_leading {
        add(0, 0, 1e10);
    }
    let n = 67 + offset;
    let last = n - 1;
    let target = last - usize::from(off_diagonal);
    for start in [offset, 27 + offset] {
        for j in start..start + 27 {
            add(j, j, 0.25);
            if j < start + 26 {
                add(j + 1, j, -1.);
            }
        }
        add(start, last, 1.);
        add(target, start + 26, if start == offset { -1. } else { 1. });
        for j in (54 + offset)..target {
            add(j, start + 26, 1.);
        }
    }
    for j in (54 + offset)..target {
        add(j, j, 1.);
    }
    if off_diagonal {
        add(last, target, 1.);
    }
    add(target, last, 0.5);
    let mut a = CscMatrix::from_triplets(n, n, &r, &c, &v).unwrap();
    let mut b = vec![0.; n];
    b[target] = 1.;
    // Amalgamation can move one of the opposing updates from sibling
    // assembly into the panel. Keep both the solve and failure behavior
    // across repeated changes of the same sparsity pattern.
    for relax in [1, 4, 16] {
        for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
            *a.values.last_mut().unwrap() = 0.5;
            let mut opts = options(precision);
            opts.pivot_tol = 0.1;
            opts.supernode_relax = relax;
            let mut real = LuSolver::analyze_and_factor(&a, opts.clone()).unwrap();
            assert_eq!(real.solve(&b).unwrap()[last], 2.);
            let mut z = ComplexCscMatrix {
                n_rows: n,
                n_cols: n,
                col_ptr: a.col_ptr.clone(),
                row_idx: a.row_idx.clone(),
                values: a.values.iter().map(|&x| Z::new(0., x)).collect(),
            };
            let mut complex = ComplexLuSolver::analyze_and_factor(&z, opts).unwrap();
            let complex_b = b.iter().map(|&x| Z::new(0., x)).collect::<Vec<_>>();
            assert_eq!(complex.solve(&complex_b).unwrap()[last], Z::from(2.));
            *a.values.last_mut().unwrap() = 0.;
            *z.values.last_mut().unwrap() = Z::ZERO;
            assert!(matches!(
                real.refactor_values(&a.values),
                Err(native_lu::LuError::Singular(_))
            ));
            assert!(matches!(
                complex.refactor_values(&z.values),
                Err(native_lu::LuError::Singular(_))
            ));
            assert!(real.solve(&b).is_err());
            assert!(complex.solve(&complex_b).is_err());
            *a.values.last_mut().unwrap() = 0.25;
            *z.values.last_mut().unwrap() = Z::new(0., 0.25);
            real.refactor_values(&a.values).unwrap();
            complex.refactor_values(&z.values).unwrap();
            assert_eq!(real.solve(&b).unwrap()[last], 4.);
            assert_eq!(complex.solve(&complex_b).unwrap()[last], Z::from(4.));
        }
    }
}

#[test]
fn inaccurate_inverse_columns_keep_the_first_factorization() {
    // A small first pivot grows the second front by 1e9 even though
    // cond_2(A) is about five. The full-threshold retry would delay
    // column zero. Check that this witness distinguishes both paths.
    let a = CscMatrix::new(
        4,
        4,
        vec![0, 3, 5, 8, 10],
        vec![0, 1, 2, 0, 1, 0, 2, 3, 2, 3],
        vec![1e-9, 1., 1., 1., 1., 1., 2., 1., 1., 4.],
    )
    .unwrap();
    let mut opts = options(PrecisionMode::Fp64);
    opts.pivot_tol = 1.;
    let strong = LuSolver::analyze_and_factor(&a, opts.clone()).unwrap();
    assert_eq!(strong.stats().delayed_pivots, 1);
    opts.pivot_tol = 1e-11;
    let mut solver = LuSolver::analyze_and_factor(&a, opts).unwrap();
    for factor in 0..2 {
        if factor != 0 {
            solver.refactor_values(&a.values).unwrap();
        }
        assert_eq!(solver.stats().delayed_pivots, 0);
        let x = solver.solve(&[2. + 1e-9, 2., 4., 5.]).unwrap();
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-11));
    }
}

#[test]
fn single_child_growth_cannot_certify_dependent_columns() {
    // The second separator column is exactly 3/4 of its predecessor.
    // Successively longer chains amplify both f32 and f64 roundoff.
    for p in [8, 9, 11, 12, 13, 14, 17] {
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        let mut add = |i, j, x| {
            r.push(i);
            c.push(j);
            v.push(x);
        };
        for j in 0..p {
            add(j, j, 0.125);
            add(j + 1, j, -1.);
        }
        add(p, p, 0.5);
        add(p + 1, p, 1.);
        add(p + 2, p, 1.);
        for (j, m) in [(p + 1, 1.), (p + 2, 0.75)] {
            add(0, j, 65. / 64. * m);
            add(p + 1, j, 1.5 * m);
            add(p + 2, j, 0.25 * m);
            add(j, j + 2, 1.);
            add(j + 2, j + 2, 1.);
        }
        let a = CscMatrix::from_triplets(p + 5, p + 5, &r, &c, &v).unwrap();
        require_singular_front(&a, 0.1, 1);
        // Mixing in part of a third column keeps the dependence while
        // changing both support and the coefficients in the first two rows.
        r.extend([0, 1]);
        c.extend([p + 2, p + 2]);
        v.extend([1. / 64., -0.125]);
        let mut a = CscMatrix::from_triplets(p + 5, p + 5, &r, &c, &v).unwrap();
        require_singular_front(&a, 0.1, 1);
        let diag = a.col_ptr[p + 2]
            + a.row_idx[a.col_ptr[p + 2]..a.col_ptr[p + 3]]
                .binary_search(&(p + 2))
                .unwrap();
        a.values[diag] += 1e-6;
        let mut opts = options(PrecisionMode::Fp64);
        opts.pivot_tol = 0.1;
        LuSolver::analyze_and_factor(&a, opts).unwrap();
    }
}

#[test]
fn ambiguous_pivot_survives_an_unrelated_smaller_pivot_and_a_long_tail() {
    // The first variant has another, legitimate pivot of size 2^-46.
    // In the second, a symmetric row/column addition couples a long,
    // strongly dominated tridiagonal chain without changing the rank.
    for tail in [false, true] {
        let n = if tail { 104 } else { 6 };
        let t = if tail { 1000. } else { 10000. };
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        let mut add = |i, j, x| {
            r.push(i);
            c.push(j);
            v.push(x);
        };
        for (j, d) in [3., 6., -2.].into_iter().enumerate() {
            add(j, j, d);
            add(3, j, t);
            add(j, 3, t);
        }
        if tail {
            for j in 4..n {
                add(j, j, 1000.);
                if j + 1 < n {
                    add(j + 1, j, 1.);
                    add(j, j + 1, 1.);
                }
            }
            for (j, d) in [(4, 1000.), (5, 1.)] {
                add(3, j, d / 1024.);
                add(j, 3, d / 1024.);
            }
            add(3, 3, 1000. / (1024. * 1024.));
        } else {
            add(0, 4, 1.);
            add(4, 4, 1.);
            add(5, 4, 1.);
            add(4, 5, 1.);
            add(5, 5, 1. + 2f64.powi(-46));
        }
        let a = CscMatrix::from_triplets(n, n, &r, &c, &v).unwrap();
        require_singular_front(&a, 1. / t, 1);
        require_singular_front(&a, 1. / t, 4);
        if tail {
            // Rotate the dependent column behind two pivots. A large
            // multiplier now carries the cancellation through U12 and
            // the next front no longer sees a small diagonal directly.
            for j in &mut c {
                *j = match *j {
                    3 => 5,
                    4 => 3,
                    5 => 4,
                    j => j,
                };
            }
            r.push(n - 1);
            c.push(n - 2);
            v.push(0.5);
            let rotated = CscMatrix::from_triplets(n, n, &r, &c, &v).unwrap();
            require_singular_front(&rotated, 0.0005, 4);
            // Without the tail, a fundamental panel can hide the
            // cancellation in a multiplier that rounded to zero.
            let (mut i, mut j, mut x) = (vec![], vec![], vec![]);
            for ((p, q), z) in r.into_iter().zip(c).zip(v) {
                if p < 6 && q < 6 {
                    i.push(p);
                    j.push(q);
                    x.push(z);
                }
            }
            let short = CscMatrix::from_triplets(6, 6, &i, &j, &x).unwrap();
            require_singular_front(&short, 0.0005, 1);
        }
    }
}

#[test]
fn growth_crosses_an_intermediate_update_column() {
    // The two chains contribute 2^26 + 2 and -2^26 to a column
    // that the middle node passes on. Its sibling contributes -1/4.
    let mut r = vec![];
    let mut c = vec![];
    let mut v = vec![];
    let mut add = |i, j, x| {
        r.push(i);
        c.push(j);
        v.push(x);
    };
    for start in [0, 13] {
        for j in start..start + 13 {
            add(j, j, 0.25);
            if j < start + 12 {
                add(j + 1, j, -1.);
            }
        }
        add(start, 28, if start == 0 { 1. + 2f64.powi(-25) } else { 1. });
        add(28, start + 12, if start == 0 { -1. } else { 1. });
        add(26, start + 12, 1.);
    }
    add(26, 26, 1.);
    add(27, 27, 1.);
    add(27, 28, 0.5);
    add(28, 27, 0.5);
    add(28, 28, -1.75);
    let a = CscMatrix::from_triplets(29, 29, &r, &c, &v).unwrap();
    require_singular_front(&a, 0.1, 1);
}

#[test]
fn off_diagonal_growth_between_chains_does_not_hide_rank_loss() {
    // The products (3/16)(5/16) and (15/64)(1/4) agree exactly.
    // The inverse chains therefore make opposing contributions of
    // (256/15)^m. Dividing by the four diagonal values separately
    // leaves different rounding errors in the two branches.
    for m in [5, 7, 10, 12, 16] {
        let root = 4 * m;
        for extra in [false, true] {
            let n = root + 1 + usize::from(extra);
            let mut r = vec![];
            let mut c = vec![];
            let mut v = vec![];
            let mut add = |i, j, x| {
                r.push(i);
                c.push(j);
                v.push(x);
            };
            for (start, first, second) in [(0, 3. / 16., 5. / 16.), (2 * m, 15. / 64., 0.25)] {
                for i in 0..2 * m {
                    let j = start + i;
                    add(j, j, if i < m { first } else { second });
                    if i + 1 < 2 * m {
                        add(j + 1, j, -1.);
                    }
                }
                add(start, root, 1.);
                add(root, start + 2 * m - 1, if start == 0 { -1. } else { 1. });
            }
            if extra {
                // In the extended case the cancellation happens before
                // the last pivot, in a rank-one 2 by 2 separator.
                for i in root..n {
                    for j in root..n {
                        add(i, j, 1.);
                    }
                }
            }
            let a = CscMatrix::from_triplets(n, n, &r, &c, &v).unwrap();
            for relax in [1, 16] {
                require_singular_front(&a, 0.1, relax);
            }
        }
    }
}

#[test]
fn ambiguous_pivot_survives_independent_nearly_singular_blocks() {
    // Two genuine pivots are smaller than the cancelled pivot computed
    // by ordinary LU. They must not evict it from both inverse probes.
    for offset in [0, 4] {
        let q = 4 - offset;
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        let mut add = |i, j, x| {
            r.push(i);
            c.push(j);
            v.push(x);
        };
        for j in [q, q + 2] {
            add(j, j, 1.);
            add(j, j + 1, 1.);
            add(j + 1, j, 1.);
            add(j + 1, j + 1, 1. + 2f64.powi(-46));
        }
        for (i, d) in [3., 6., -2.].into_iter().enumerate() {
            add(i + offset, i + offset, d);
            add(i + offset, 3 + offset, 1e4);
            add(3 + offset, i + offset, 1e4);
        }
        let a = CscMatrix::from_triplets(8, 8, &r, &c, &v).unwrap();
        require_singular_front(&a, 1e-5, 1);
        r.push(3 + offset);
        c.push(3 + offset);
        v.push(1e-6);
        let b = CscMatrix::from_triplets(8, 8, &r, &c, &v).unwrap();
        let mut o = options(PrecisionMode::Fp64);
        o.pivot_tol = 1e-5;
        LuSolver::analyze_and_factor(&b, o).unwrap();
    }
}

#[test]
fn ambiguous_pivots_share_a_nonsingular_component() {
    // The first three entries contribute t²(1/3 + 1/6 - 1/2) = 0.
    // The remaining 2 by 2 matrix is rank one. Both individual
    // inverse projections can retain its common nonzero component.
    for (t, e) in [
        (1e3, 1e-4),
        (1e4, 1e-7),
        (1e5, 2f64.powi(-30)),
        (1e6, 2f64.powi(-24)),
    ] {
        let mut r = vec![0, 1, 2];
        let mut c = r.clone();
        let mut v = vec![3., 6., -2.];
        for (i, d) in [(3, t), (4, -t)] {
            for j in 0..3 {
                r.extend([i, j]);
                c.extend([j, i]);
                v.extend([d, d]);
            }
            for j in 3..5 {
                r.push(i);
                c.push(j);
                v.push(e);
            }
        }
        let a = CscMatrix::from_triplets(5, 5, &r, &c, &v).unwrap();
        let mut b = a.clone();
        *b.values.last_mut().unwrap() += 1e-5;
        for relax in [1, 4, 16] {
            require_singular_front(&a, 1. / t, relax);
            check_front_rank(&b, 1. / t, relax, false);
        }
    }
}

#[test]
fn cancellation_travels_through_either_triangular_factor() {
    // Eliminating the first three variables gives a coupling
    // d - (1/30 + 1/70 - 1/21) = d. Each step of the bidiagonal
    // chain amplifies any rounding error by 1/t. Transposition
    // switches the amplification from one triangular factor to the other.
    for (t, steps, tol) in [(0.125, 9usize, 0.1), (1. / 512., 6, 0.001)] {
        let n = steps + 4;
        let mut r = vec![0, 1, 2, 3, 3, 3, 0, 1, 2];
        let mut c = vec![0, 1, 2, 0, 1, 2, n - 1, n - 1, n - 1];
        let mut v = vec![30., 70., -21., 1., 1., 1., 1., 1., 1.];
        for i in 3..n - 1 {
            r.extend([i, i + 1]);
            c.extend([i, i]);
            v.extend([t, 1.]);
        }
        for d in [0., 1e-12, 0.5] {
            let mut rows = r.clone();
            let mut cols = c.clone();
            let mut values = v.clone();
            if d != 0. {
                rows.push(3);
                cols.push(n - 1);
                values.push(d);
            }
            for (row, col, pivot) in [(&rows, &cols, tol), (&cols, &rows, 1.)] {
                let a = CscMatrix::from_triplets(n, n, row, col, &values).unwrap();
                for relax in [1, 16] {
                    check_front_rank(&a, pivot, relax, d == 0.);
                }
            }
        }
    }
}

#[test]
fn coupled_pivots_with_unequal_weights() {
    // The Schur complement is 2^-10 [1,3]^T [1,3].
    let mut r = vec![0, 1, 2];
    let mut c = r.clone();
    let mut v = vec![6., 12., -4.];
    for (i, w) in [(3, 1.), (4, 3.)] {
        for j in 0..3 {
            r.extend([i, j]);
            c.extend([j, i]);
            v.extend([1024. * w; 2]);
        }
        for (j, z) in [(3, 1.), (4, 3.)] {
            r.push(i);
            c.push(j);
            v.push(w * z / 1024.);
        }
    }
    let mut a = CscMatrix::from_triplets(5, 5, &r, &c, &v).unwrap();
    for relax in [1, 16] {
        require_singular_front(&a, 0.001, relax);
    }
    *a.values.last_mut().unwrap() += 1e-5;
    for relax in [1, 16] {
        check_front_rank(&a, 0.001, relax, false);
    }
}

#[test]
fn ambiguous_pivot_checks_preserve_uniform_binary_scaling() {
    for exponent in [-990, 0, 990] {
        let values = [3., 1e4, 6., 1e4, -2., 1e4, 1e4, 1e4, 1e4].map(|z| z * 2f64.powi(exponent));
        let a = CscMatrix::new(
            4,
            4,
            vec![0, 2, 4, 6, 9],
            vec![0, 3, 1, 3, 2, 3, 0, 1, 2],
            values.to_vec(),
        )
        .unwrap();
        require_singular_front(&a, 1e-5, 1);
    }
}

#[test]
fn cancelling_last_column_can_remain_in_single_precision() {
    // Eight lost bits leave ample precision for iterative refinement.
    // An upper-bound estimate for a later update is irrelevant here.
    let a = ComplexCscMatrix::new(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![
            Z::from(1.),
            Z::from(1.),
            Z::from(1.),
            Z::new(1. + 1. / 512., 1e-4),
        ],
    )
    .unwrap();
    let mut opts = options(PrecisionMode::Fp32Ir);
    opts.pivot_tol = 0.1;
    let mut solver = ComplexLuSolver::analyze_and_factor(&a, opts).unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
    let b = [Z::new(0.5, -1.), Z::new(1., 1.)];
    let x = solver.solve(&b).unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
    assert!((x[0] + x[1] - b[0]).abs1() < 1e-10);
    assert!((x[0] + a.values[3] * x[1] - b[1]).abs1() < 1e-10);
}

#[test]
fn short_star_extreme_growth_preserves_root_and_control() {
    // All three divisions are exact. With a loose pivot threshold the
    // contributions are -2^54, +2^54, +1. Adding the first two in f64
    // can erase the original diagonal before the last leaf is applied.
    let m = 2.0_f64.powi(27);
    let mut a = CscMatrix::new(
        4,
        4,
        vec![0, 2, 4, 6, 10],
        vec![0, 3, 1, 3, 2, 3, 0, 1, 2, 3],
        vec![1., m, -1., m, -1., 1., m, m, 1., -1.],
    )
    .unwrap();
    let mut opts = options(PrecisionMode::Fp64);
    opts.pivot_tol = 1e-12;
    for d in [-1., -0.5] {
        a.values[9] = d;
        let z = ComplexCscMatrix {
            n_rows: 4,
            n_cols: 4,
            col_ptr: a.col_ptr.clone(),
            row_idx: a.row_idx.clone(),
            values: a
                .values
                .iter()
                .enumerate()
                .map(|(i, &v)| match i {
                    1 | 3 | 5 => Z::new(0., v),
                    6..=8 => Z::new(0., -v),
                    _ => Z::from(v),
                })
                .collect(),
        };
        let real = LuSolver::analyze_and_factor(&a, opts.clone());
        let herm = ComplexLuSolver::analyze_and_factor(&z, opts.clone());
        if d == -1. {
            assert!(matches!(real, Err(native_lu::LuError::Singular(_))));
            assert!(matches!(herm, Err(native_lu::LuError::Singular(_))));
        } else {
            // The residual at the root is 1/2, well above the input
            // threshold. The accepted solve must retain that information.
            let x = real.unwrap().solve(&[0., 0., 0., 1.]).unwrap();
            assert_eq!(x[3], 2.);
            let mut herm = herm.unwrap();
            let x = herm.solve(&[Z::ZERO, Z::ZERO, Z::ZERO, Z::ONE]).unwrap();
            assert_eq!(x[3], Z::from(2.));
        }
    }
}

#[test]
fn short_cancelling_chains_reject_a_spurious_root() {
    for length in [4usize, 6] {
        let a = cancellation_chains(length);
        let mut opts = options(PrecisionMode::Fp32Ir);
        opts.pivot_tol = 0.1;
        let result = LuSolver::analyze_and_factor(&a, opts.clone());
        assert!(
            matches!(result, Err(native_lu::LuError::Singular(_))),
            "real {length}"
        );
        let mut z = ComplexCscMatrix {
            n_rows: a.n_rows,
            n_cols: a.n_cols,
            col_ptr: a.col_ptr.clone(),
            row_idx: a.row_idx.clone(),
            values: a.values.iter().copied().map(Z::from).collect(),
        };
        for imaginary in [false, true] {
            if imaginary {
                // Multiplying the final row by i and column by -i leaves
                // the singular Schur complement unchanged.
                for (i, v) in z.row_idx.iter().zip(&mut z.values) {
                    if *i == z.n_rows - 1 {
                        *v *= Z::new(0., 1.);
                    }
                }
                for v in &mut z.values[z.col_ptr[z.n_cols - 1]..] {
                    *v *= Z::new(0., -1.);
                }
            }
            let result = ComplexLuSolver::analyze_and_factor(&z, opts.clone());
            assert!(
                matches!(result, Err(native_lu::LuError::Singular(_))),
                "z {length} {imaginary}"
            );
        }
    }
}

#[test]
fn small_schur_entry_survives_two_opposite_large_updates() {
    // At the last separator the two updates are -1 and +1. The input
    // entry is smaller than the rounding error of the intermediate sum.
    let d = 2.0f64.powi(-25);
    let z = ComplexCscMatrix::new(
        4,
        4,
        vec![0, 3, 6, 10, 14],
        vec![0, 2, 3, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
        [1., 1., 1., 1., 1., -1., 1., 1., 3., d, 1., -1., d, 3.]
            .map(Z::from)
            .to_vec(),
    )
    .unwrap();
    let s = ComplexLuSolver::analyze_and_factor(&z, options(PrecisionMode::Fp32Ir)).unwrap();
    assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
    let (l, u) = s.extract_lu_csc().unwrap();
    assert!(l.values.contains(&Z::from(d)) && u.values.contains(&Z::from(d)));
}
