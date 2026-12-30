use native_lu::{
    ActualPrecision, BtfMode, C64 as Z, ComplexCscMatrix, ComplexLuSolver, ComplexOp, LuError,
    LuOptions, OrderingStrategy, PrecisionMode, ScalingMode,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u64() % ((hi - lo) as u64)) as i32
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn dense_to_csc(n: usize, a: &[Z]) -> ComplexCscMatrix {
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let z = a[j * n + i];
            if z != Z::ZERO {
                rows.push(i);
                cols.push(j);
                vals.push(z);
            }
        }
    }
    ComplexCscMatrix::from_triplets(n, n, &rows, &cols, &vals).unwrap()
}

fn random_singular_complex(rng: &mut Rng, n: usize) -> ComplexCscMatrix {
    let p = (4.0 / n as f64).min(1.0);
    let mut a = vec![Z::ZERO; n * n];
    for j in 0..n {
        for i in 0..n {
            if i == j || rng.f64() < p {
                let re = rng.range(-5, 6) as f64;
                let im = if i == j && rng.f64() >= p {
                    0.0
                } else {
                    rng.range(-5, 6) as f64
                };
                a[j * n + i] = Z::new(re, im);
            }
        }
    }
    let mut perm: Vec<usize> = (0..n).collect();
    for i in 0..3 {
        let j = i + rng.usize(n - i);
        perm.swap(i, j);
    }
    let (r0, r1, r2) = (perm[0], perm[1], perm[2]);
    for j in 0..n {
        a[j * n + r0] = a[j * n + r1] - a[j * n + r2] * 2.0;
    }
    dense_to_csc(n, &a)
}

fn complex_laplacian(k: usize, rand_weights: bool, asym: bool, seed: u64) -> ComplexCscMatrix {
    let mut rng = Rng::new(seed);
    let n = k * k;
    let mut rows = Vec::with_capacity(5 * n);
    let mut cols = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    let mut col_sum = vec![Z::ZERO; n];

    let mut add_edge = |u: usize, v: usize, rng: &mut Rng| {
        let make = |r: &mut Rng| {
            let mag = if rand_weights {
                r.range(1, 1000) as f64
            } else {
                1.0
            };
            let im = r.range(1, 5) as f64;
            Z::new(mag, mag * im)
        };
        let w_uv = make(rng);
        let w_vu = if asym { make(rng) } else { w_uv };
        rows.push(u);
        cols.push(v);
        vals.push(-w_uv);
        col_sum[v] += w_uv;

        rows.push(v);
        cols.push(u);
        vals.push(-w_vu);
        col_sum[u] += w_vu;
    };

    for r in 0..k {
        for c in 0..k {
            let u = r * k + c;
            if r + 1 < k {
                add_edge(u, (r + 1) * k + c, &mut rng);
            }
            if c + 1 < k {
                add_edge(u, r * k + c + 1, &mut rng);
            }
        }
    }
    for i in 0..n {
        rows.push(i);
        cols.push(i);
        vals.push(col_sum[i]);
    }
    ComplexCscMatrix::from_triplets(n, n, &rows, &cols, &vals).unwrap()
}

fn verify_solve_all_ops(
    a: &ComplexCscMatrix,
    solver: &mut ComplexLuSolver,
    r_scale: &[f64],
    c_scale: &[f64],
) {
    let n = a.n();
    for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
        // Choose x_true inversely scaled to the active column scales so b = op(A) * x_true
        // avoids catastrophic cancellation before the solve while still spanning all decades.
        let s = if op == ComplexOp::N { c_scale } else { r_scale };
        let x_true: Vec<Z> = (0..n)
            .map(|i| {
                Z::new(
                    1.0 + 0.1 * ((i as f64) * 0.7).sin(),
                    -0.5 + 0.2 * ((i as f64) * 0.3).cos(),
                ) * (1.0 / s[i])
            })
            .collect();
        let mut b = vec![Z::ZERO; n];
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let z = a.values[p];
                match op {
                    ComplexOp::N => b[i] += z * x_true[j],
                    ComplexOp::T => b[j] += z * x_true[i],
                    ComplexOp::H => b[j] += z.conj() * x_true[i],
                }
            }
        }
        let x = solver.solve_multi_rhs_op(&b, 1, op).unwrap();
        assert!(
            solver.stats().backward_err < 1e-12,
            "op={op:?} backward_err={:e}",
            solver.stats().backward_err
        );
        let mut ax = vec![Z::ZERO; n];
        let mut abs_ax = vec![0.0f64; n];
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let z = a.values[p];
                match op {
                    ComplexOp::N => {
                        ax[i] += z * x[j];
                        abs_ax[i] += z.norm() * x[j].norm();
                    }
                    ComplexOp::T => {
                        ax[j] += z * x[i];
                        abs_ax[j] += z.norm() * x[i].norm();
                    }
                    ComplexOp::H => {
                        ax[j] += z.conj() * x[i];
                        abs_ax[j] += z.norm() * x[i].norm();
                    }
                }
            }
        }
        for i in 0..n {
            let denom = b[i].norm() + abs_ax[i];
            if denom > 0.0 {
                let row_err = (b[i] - ax[i]).norm() / denom;
                assert!(row_err < 1e-11, "op={op:?} i={i} row_err={row_err:e}");
            }
            let rel_fwd = (x[i] - x_true[i]).norm() / x_true[i].norm().max(1e-300);
            assert!(rel_fwd < 1e-10, "op={op:?} i={i} rel_fwd={rel_fwd:e}");
        }
    }
}

#[test]
fn complex_btf_dense_and_gp_reject_singular_linear_combinations() {
    let mut rng = Rng::new(0x5eed_c0de_2026);
    let sizes = [4, 5, 6, 8, 20, 60, 120];
    let defaults = LuOptions {
        num_threads: 1,
        ..Default::default()
    };
    let force = LuOptions {
        btf: BtfMode::Force,
        ..defaults.clone()
    };
    let gp = LuOptions {
        btf_small_block_limit: 1,
        ..force.clone()
    };
    for trial in 0..140 {
        let n = sizes[trial % sizes.len()];
        let a = random_singular_complex(&mut rng, n);
        for opts in [&defaults, &force, &gp] {
            match ComplexLuSolver::analyze_and_factor(&a, opts.clone()) {
                Err(LuError::Singular(_) | LuError::StructurallySingular { .. }) => {}
                Err(err) => panic!("trial {trial}, n={n}, {opts:?}: unexpected error {err}"),
                Ok(_) => panic!("trial {trial}, n={n}, {opts:?}: accepted dependent rows"),
            }
        }
    }
}

#[test]
fn complex_dense_and_gp_accept_badly_scaled_equilibrated_blocks() {
    let mut rng = Rng::new(0xbaad_5ca1_e123);
    for (n, exp_span, global_exp) in [(5, 30, 0), (12, 30, 0), (30, 25, 250), (48, 20, -250)] {
        let mut a = vec![Z::ZERO; n * n];
        for j in 0..n {
            // Diagonally dominant base before extreme row/col power-of-two scaling
            // guarantees well-conditioned equilibrated block.
            a[j * n + j] = Z::new(4.0 + rng.f64(), 0.5 + rng.f64());
            for i in 0..n {
                if i != j && rng.f64() < (3.0 / n as f64).min(0.6) {
                    let re = (rng.f64() - 0.5) * 0.5;
                    let im = (rng.f64() - 0.5) * 0.5;
                    a[j * n + i] = Z::new(re, im);
                }
            }
        }
        let r_scale: Vec<f64> = (0..n)
            .map(|_| 2.0f64.powi(rng.range(-exp_span, exp_span + 1) + global_exp))
            .collect();
        let c_scale: Vec<f64> = (0..n)
            .map(|_| 2.0f64.powi(rng.range(-exp_span, exp_span + 1)))
            .collect();
        for j in 0..n {
            for i in 0..n {
                a[j * n + i] = a[j * n + i] * r_scale[i] * c_scale[j];
            }
        }
        let mat = dense_to_csc(n, &a);
        for opts in [
            LuOptions {
                num_threads: 1,
                btf: BtfMode::Force,
                ..Default::default()
            },
            LuOptions {
                num_threads: 1,
                btf: BtfMode::Force,
                btf_small_block_limit: 1,
                ..Default::default()
            },
            LuOptions {
                num_threads: 1,
                ..Default::default()
            },
        ] {
            let mut solver = ComplexLuSolver::analyze_and_factor(&mat, opts.clone())
                .unwrap_or_else(|e| {
                    panic!("false reject n={n} span={exp_span} opts={opts:?}: {e}")
                });
            verify_solve_all_ops(&mat, &mut solver, &r_scale, &c_scale);
        }
    }

    // Untouched trace-species pivot (1e-20) alongside O(1) entries must survive
    // strict mode in both dense and GP BTF blocks without false singular rejection.
    let trace = ComplexCscMatrix::from_triplets(
        3,
        3,
        &[0, 1, 0, 1, 2],
        &[0, 0, 1, 1, 2],
        &[
            Z::new(3.0, 1.0),
            Z::new(1.0, -0.5),
            Z::new(0.5, 0.25),
            Z::new(2.0, 0.5),
            Z::new(1e-20, -1e-20),
        ],
    )
    .unwrap();
    for limit in [64, 1] {
        let mut s = ComplexLuSolver::analyze_and_factor(
            &trace,
            LuOptions {
                num_threads: 1,
                btf: BtfMode::Force,
                btf_small_block_limit: limit,
                scaling: ScalingMode::None,
                ..Default::default()
            },
        )
        .unwrap();
        verify_solve_all_ops(&trace, &mut s, &[1.0; 3], &[1.0; 3]);
    }

    // Perturbation mode on singular dense block with subnormal entry must perturb
    // cleanly without overflowing tiny_thresh / |piv|.
    let subnormal_singular = ComplexCscMatrix::from_triplets(
        2,
        2,
        &[0, 1, 0, 1],
        &[0, 0, 1, 1],
        &[
            Z::new(1.0, 0.0),
            Z::new(1.0, 0.0),
            Z::new(1.0, 0.0),
            Z::new(1.0, f64::from_bits(1)),
        ],
    )
    .unwrap();
    let perturbed = ComplexLuSolver::analyze_and_factor(
        &subnormal_singular,
        LuOptions {
            num_threads: 1,
            btf: BtfMode::Force,
            small_pivot_tol: 1e-8,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(perturbed.stats().tiny_pivots >= 1);
}

#[test]
fn complex_singular_grid_laplacians_rejected_in_fp32_and_fp64() {
    // Test both <= 4096 (k=25, n=625) and > 4096 (k=66, n=4356) across unit-sym,
    // rand-sym, and rand-asym complex Neumann Laplacians in both FP32-IR and FP64.
    for &(k, seed_base) in &[(25usize, 100u64), (66usize, 200u64)] {
        for &(rand_w, asym, label) in &[
            (false, false, "unit_sym"),
            (true, false, "rand_sym"),
            (true, true, "rand_asym"),
        ] {
            let mat = complex_laplacian(
                k,
                rand_w,
                asym,
                seed_base + u64::from(rand_w) * 10 + u64::from(asym),
            );
            for precision in [PrecisionMode::Fp32Ir, PrecisionMode::Fp64] {
                let res = ComplexLuSolver::analyze_and_factor(
                    &mat,
                    LuOptions {
                        precision,
                        num_threads: 2,
                        ..Default::default()
                    },
                );
                assert!(
                    matches!(res, Err(LuError::Singular(_))),
                    "k={k} {label} {precision:?} unexpectedly accepted singular Laplacian"
                );
            }
        }
    }
}

#[test]
fn complex_fp32_keeps_well_conditioned_grid_and_escalates_extreme_sol_ratio() {
    // Well-conditioned shifted 2D complex grid (n=625 and n=4356) stays in FP32.
    for k in [25usize, 66usize] {
        let mut mat = complex_laplacian(k, false, false, 77);
        for j in 0..mat.n() {
            for p in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                if mat.row_idx[p] == j {
                    mat.values[p] += Z::new(0.25, 0.15);
                }
            }
        }
        let mut solver = ComplexLuSolver::analyze_and_factor(
            &mat,
            LuOptions {
                precision: PrecisionMode::Fp32Ir,
                num_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            solver.stats().precision_used,
            ActualPrecision::Fp32,
            "k={k} shifted grid should stay FP32 at factor"
        );
        let b: Vec<Z> = (0..mat.n())
            .map(|i| Z::new(((i as f64) * 0.3).sin(), ((i as f64) * 0.5).cos()))
            .collect();
        let _x = solver.solve(&b).unwrap();
        assert_eq!(
            solver.stats().precision_used,
            ActualPrecision::Fp32,
            "k={k} shifted grid should stay FP32 after solve"
        );
        assert!(solver.stats().backward_err < 1e-12);
    }

    // Solve-time escalation: diagonal matrix with 1e9 scale ratio stays FP32 at factor
    // (row-scaled probe is O(1)), then a RHS aligned with the tiny pivot yields
    // ||A|| ||x|| / ||b|| = 1e9 > 1/f32::EPSILON, escalating cleanly to FP64Fallback.
    let diag = ComplexCscMatrix::from_triplets(
        2,
        2,
        &[0, 1],
        &[0, 1],
        &[Z::new(1e9, 0.0), Z::new(1.0, 0.25)],
    )
    .unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &diag,
        LuOptions {
            precision: PrecisionMode::Fp32Ir,
            btf: BtfMode::Off,
            scaling: ScalingMode::None,
            ordering: OrderingStrategy::Natural,
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
    let x = solver.solve(&[Z::ZERO, Z::new(1.0, 0.25)]).unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp64Fallback);
    assert!((x[0]).norm() < 1e-14 && (x[1] - Z::ONE).norm() < 1e-14);
}
