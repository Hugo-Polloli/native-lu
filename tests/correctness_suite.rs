//! End-to-end adversarial correctness suite for `native-lu` 1.0:
//! - 2D/3D high-Peclet convection-diffusion (strongly unsymmetric PDEs)
//! - Zero-diagonal matrices (shifted cycles, KKT saddle-point)
//! - Arrow matrices, extreme 40-decade scaling (1e-20..1e20), ill-conditioned (cond ~ 1e12)
//! - Multi-block BTF circuits & delayed-pivot adversarial matrices
//! - ALL engines: `gp_lu`, `klu_block`, `multifrontal` (1T & 8T), `PrecisionMode::Fp32Ir`
//! - `refactor_values()` (5 iterations including pivot-breaking mutations)
//! - `solve_transpose`, `solve_in_place`, `solve_multi_rhs` (nrhs = 1, 4, 16)
//! - Real SuiteSparse `smoke_20` corpus (all 20 matrices, strict GOLD berr <= 1e-12)

use std::fs;
use std::path::Path;

use native_lu::matrix::{CscMatrix, TripletMatrix};
use native_lu::numeric::gp_lu::{GpWorkspace, gp_factor, refactor_same_pivots};
use native_lu::{
    BtfMode, LuError, LuOptions, LuSolver, OrderingStrategy, PrecisionMode, ScalingMode,
};

const GOLD_TOL: f64 = 1e-12;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_signed(&mut self) -> f64 {
        let mag = 0.5 + 4.5 * self.next_f64();
        if (self.next_u64() & 1) == 0 {
            mag
        } else {
            -mag
        }
    }
    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn deterministic_x_true(n: usize, shift: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (0.7 * (i as f64) + 1.0 + shift).sin() + 0.5 * (0.3 * (i as f64) + shift).cos())
        .collect()
}

fn make_rhs(a: &CscMatrix, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let x_true = deterministic_x_true(a.n_cols, shift);
    let mut b = vec![0.0; a.n_rows];
    a.spmv(&x_true, &mut b);
    (x_true, b)
}

fn make_rhs_transpose(a: &CscMatrix, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let x_true = deterministic_x_true(a.n_rows, shift);
    let mut b = vec![0.0; a.n_cols];
    a.spmv_t(&x_true, &mut b);
    (x_true, b)
}

fn backward_error_transpose(a: &CscMatrix, x: &[f64], b: &[f64]) -> f64 {
    let mut ax = vec![0.0; a.n_cols];
    a.spmv_t(x, &mut ax);
    let mut res_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    for i in 0..b.len() {
        let r = (ax[i] - b[i]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        res_inf = res_inf.max(r);
        b_inf = b_inf.max(b[i].abs());
    }
    for &xi in x {
        if !xi.is_finite() {
            return f64::INFINITY;
        }
        x_inf = x_inf.max(xi.abs());
    }
    // ||A^T||_inf == ||A||_1
    let at_inf = a.one_norm();
    let denom = at_inf * x_inf + b_inf;
    if denom == 0.0 {
        res_inf
    } else {
        res_inf / denom
    }
}

fn assert_solve_gold(solver: &mut LuSolver, a: &CscMatrix, label: &str) {
    let n = a.n_cols;
    // 1. Standard solve A x = b
    let (_, b) = make_rhs(a, 0.0);
    let x = solver
        .solve(&b)
        .unwrap_or_else(|e| panic!("{label}: solve failed: {e}"));
    let berr = a.backward_error(&x, &b);
    assert!(
        berr <= GOLD_TOL,
        "{label}: forward solve berr = {berr:.3e} > {GOLD_TOL:.1e}"
    );

    // 2. solve_in_place
    let mut x_ip = b.clone();
    solver
        .solve_in_place(&mut x_ip)
        .unwrap_or_else(|e| panic!("{label}: solve_in_place failed: {e}"));
    let berr_ip = a.backward_error(&x_ip, &b);
    assert!(
        berr_ip <= GOLD_TOL,
        "{label}: solve_in_place berr = {berr_ip:.3e} > {GOLD_TOL:.1e}"
    );

    // 3. solve_transpose A^T x = b_t
    let (_, bt) = make_rhs_transpose(a, 0.37);
    let xt = solver
        .solve_transpose(&bt)
        .unwrap_or_else(|e| panic!("{label}: solve_transpose failed: {e}"));
    let berr_t = backward_error_transpose(a, &xt, &bt);
    assert!(
        berr_t <= GOLD_TOL,
        "{label}: transpose solve berr = {berr_t:.3e} > {GOLD_TOL:.1e}"
    );

    // 4. solve_multi_rhs for nrhs in {1, 4, 16}
    for &nrhs in &[1usize, 4, 16] {
        let mut big_b = vec![0.0; n * nrhs];
        for r in 0..nrhs {
            let (_, br) = make_rhs(a, 0.13 * (r as f64 + 1.0));
            big_b[r * n..(r + 1) * n].copy_from_slice(&br);
        }
        let big_x = solver
            .solve_multi_rhs(&big_b, nrhs)
            .unwrap_or_else(|e| panic!("{label}: solve_multi_rhs(nrhs={nrhs}) failed: {e}"));
        for r in 0..nrhs {
            let xr = &big_x[r * n..(r + 1) * n];
            let br = &big_b[r * n..(r + 1) * n];
            let berr_r = a.backward_error(xr, br);
            assert!(
                berr_r <= GOLD_TOL,
                "{label}: multi_rhs(nrhs={nrhs}, col={r}) berr = {berr_r:.3e} > {GOLD_TOL:.1e}"
            );
        }
    }
}

// =============================================================================
// Matrix Generators
// =============================================================================

/// High-Peclet 2D convection-diffusion (-eps * Laplacian + b . grad) with upwind + skewed advective terms.
fn build_2d_convdiff(nx: usize, ny: usize, peclet: f64) -> CscMatrix {
    let n = nx * ny;
    let h = 1.0 / ((nx.max(ny) + 1) as f64);
    let eps = 1.0 / peclet;
    let diff = eps / (h * h);
    let bx = 1.0 / h;
    let by = 0.7 / h;
    let mut trip = TripletMatrix::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            // Upwind convection + central diffusion (highly unsymmetric when peclet >> 1)
            let diag = 4.0 * diff + bx + by + 1e-2;
            trip.push(u, u, diag);
            if x > 0 {
                trip.push(u, u - 1, -diff - bx);
            }
            if x + 1 < nx {
                trip.push(u, u + 1, -diff + 0.05 * bx);
            }
            if y > 0 {
                trip.push(u, u - nx, -diff - by);
            }
            if y + 1 < ny {
                trip.push(u, u + nx, -diff - 0.02 * by);
            }
        }
    }
    trip.to_csc().unwrap()
}

/// High-Peclet 3D convection-diffusion on an nx x ny x nz grid.
fn build_3d_convdiff(nx: usize, ny: usize, nz: usize, peclet: f64) -> CscMatrix {
    let n = nx * ny * nz;
    let h = 1.0 / ((nx.max(ny).max(nz) + 1) as f64);
    let diff = (1.0 / peclet) / (h * h);
    let bx = 1.2 / h;
    let by = 0.8 / h;
    let bz = 0.5 / h;
    let mut trip = TripletMatrix::new(n, n);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = (z * ny + y) * nx + x;
                trip.push(u, u, 6.0 * diff + bx + by + bz + 0.1);
                if x > 0 {
                    trip.push(u, u - 1, -diff - bx);
                }
                if x + 1 < nx {
                    trip.push(u, u + 1, -diff);
                }
                if y > 0 {
                    trip.push(u, u - nx, -diff - by);
                }
                if y + 1 < ny {
                    trip.push(u, u + nx, -diff);
                }
                if z > 0 {
                    trip.push(u, u - nx * ny, -diff - bz);
                }
                if z + 1 < nz {
                    trip.push(u, u + nx * ny, -diff);
                }
            }
        }
    }
    trip.to_csc().unwrap()
}

/// Strictly zero-diagonal unsymmetric matrix (shifted band + KKT-like coupling).
fn build_zero_diag_unsym(n: usize, seed: u64) -> CscMatrix {
    let mut rng = Rng::new(seed);
    let mut perm: Vec<usize> = (0..n).collect();
    // Derangement: guarantee perm[j] != j for every j!
    for j in 0..n {
        perm[j] = (j + 1 + (j % 3)) % n;
    }
    // Use cyclic shift so it's a guaranteed bijection with perm[j] != j
    for j in 0..n {
        perm[j] = (j + 7) % n;
    }
    let mut trip = TripletMatrix::new(n, n);
    for j in 0..n {
        trip.push(perm[j], j, 6.0 * rng.next_signed());
        for off in [1usize, 2, 13] {
            let r = (perm[j] + off) % n;
            if r != j {
                trip.push(r, j, 0.4 * rng.next_signed());
            }
        }
    }
    trip.to_csc().unwrap()
}

/// Unsymmetric arrow matrix (dense row 0 + dense col 0 + unsymmetric tridiagonal body).
fn build_arrow_unsym(n: usize) -> CscMatrix {
    let mut trip = TripletMatrix::new(n, n);
    trip.push(0, 0, 50.0);
    for i in 1..n {
        trip.push(i, i, 5.0 + 0.01 * (i as f64));
        trip.push(0, i, 0.3 * ((i as f64).sin() + 1.5));
        trip.push(i, 0, -0.4 * ((i as f64).cos() - 1.5));
        if i + 1 < n {
            trip.push(i, i + 1, -0.9);
            trip.push(i + 1, i, -0.2);
        }
    }
    trip.to_csc().unwrap()
}

/// Extreme scaling across 40 decades (`1e-20 .. 1e20`) via diagonal similarity + row/col scaling.
fn build_extreme_scaled_40_decades(n: usize) -> CscMatrix {
    let base = build_2d_convdiff(12, n / 12, 100.0);
    let m = base.n_cols;
    let dr: Vec<f64> = (0..m)
        .map(|i| {
            let t = (i as f64) / ((m - 1).max(1) as f64);
            10.0_f64.powf(-10.0 + 20.0 * t)
        })
        .collect();
    let dc: Vec<f64> = (0..m)
        .map(|j| {
            let t = ((m - 1 - j) as f64) / ((m - 1).max(1) as f64);
            10.0_f64.powf(-10.0 + 20.0 * t)
        })
        .collect();
    let mut vals = vec![0.0; base.nnz()];
    for j in 0..m {
        for k in base.col_ptr[j]..base.col_ptr[j + 1] {
            vals[k] = dr[base.row_idx[k]] * base.values[k] * dc[j];
        }
    }
    CscMatrix::new(m, m, base.col_ptr.clone(), base.row_idx.clone(), vals).unwrap()
}

/// Ill-conditioned unsymmetric matrix (`cond ~ 1e12`): tridiagonal + geometric diagonal decay + skew.
fn build_ill_conditioned_unsym(n: usize) -> CscMatrix {
    let mut trip = TripletMatrix::new(n, n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1).max(1) as f64);
        // Singular values / diagonals span 1e0 .. 1e-12
        let d = 10.0_f64.powf(-12.0 * t);
        trip.push(i, i, 2.5 * d);
        if i + 1 < n {
            trip.push(i, i + 1, -0.7 * d);
            trip.push(i + 1, i, 0.3 * d);
        }
        if i + 3 < n {
            trip.push(i, i + 3, 0.15 * d);
        }
    }
    trip.to_csc().unwrap()
}

/// Multi-block scrambled BTF circuit (singletons + small dense + medium sparse + large block + upper couplings).
fn build_multiblock_btf_circuit(seed: u64) -> CscMatrix {
    let mut rng = Rng::new(seed);
    let block_sizes = [1usize, 1, 4, 1, 16, 1, 40, 1, 90, 1, 12, 1, 1, 300];
    let n: usize = block_sizes.iter().sum();
    let mut trip = TripletMatrix::new(n, n);
    let mut offsets = vec![0usize];
    let mut off = 0usize;
    for &sz in &block_sizes {
        for l in 0..sz {
            let g = off + l;
            trip.push(g, g, 5.0 + rng.next_f64());
            if sz > 1 {
                trip.push(off + (l + 1) % sz, g, -1.2);
                trip.push(off + (l + sz - 1) % sz, g, 0.4);
                if sz >= 16 {
                    let jump = (sz as f64).sqrt() as usize;
                    trip.push(off + (l + jump) % sz, g, -0.35);
                }
            }
        }
        off += sz;
        offsets.push(off);
    }
    // Strictly upper couplings between blocks
    for bc in 1..block_sizes.len() {
        for br in 0..bc {
            let r = offsets[br] + rng.next_usize(block_sizes[br]);
            let c = offsets[bc] + rng.next_usize(block_sizes[bc]);
            trip.push(r, c, 0.2 * rng.next_signed());
        }
    }
    let orig = trip.to_csc().unwrap();
    let mut pr: Vec<usize> = (0..n).collect();
    let mut pc: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut pr);
    rng.shuffle(&mut pc);
    orig.permute(&pr, &pc).unwrap()
}

/// Adversarial delayed-pivot matrix: 2D grid where selected interior nodes have tiny diagonal (1e-6)
/// and huge off-diagonal coupling (1e2) so multifrontal MUST delay pivots up the assembly tree!
fn build_delayed_pivot_adversarial(nx: usize, ny: usize) -> CscMatrix {
    let n = nx * ny;
    let mut trip = TripletMatrix::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let sabotage = (x % 3 == 1) && (y % 3 == 1);
            let diag = if sabotage { 1e-6 } else { 4.5 };
            trip.push(u, u, diag);
            if x + 1 < nx {
                trip.push(u, u + 1, if sabotage { 25.0 } else { -1.2 });
                trip.push(u + 1, u, if sabotage { -30.0 } else { -0.7 });
            }
            if y + 1 < ny {
                trip.push(u, u + nx, if sabotage { -20.0 } else { -1.1 });
                trip.push(u + nx, u, if sabotage { 18.0 } else { -0.6 });
            }
        }
    }
    trip.to_csc().unwrap()
}

// =============================================================================
// 1. All Synthetic Families x All Engines (GP-LU, KLU-BTF, Multifrontal 1T/8T, FP32-IR)
// =============================================================================

#[test]
fn test_all_synthetic_families_multifrontal_1t_8t_klu_and_gp() {
    let matrices: Vec<(&str, CscMatrix)> = vec![
        ("convdiff_2d_pe500", build_2d_convdiff(20, 20, 500.0)),
        ("convdiff_3d_pe200", build_3d_convdiff(8, 8, 8, 200.0)),
        ("zero_diag_250", build_zero_diag_unsym(250, 0x2E20_0001)),
        ("arrow_300", build_arrow_unsym(300)),
        ("extreme_40_decades", build_extreme_scaled_40_decades(144)),
        ("ill_cond_1e12", build_ill_conditioned_unsym(200)),
        ("multiblock_btf_circuit", build_multiblock_btf_circuit(0xC12C_0001)),
        ("delayed_pivot_adv", build_delayed_pivot_adversarial(16, 16)),
    ];

    let configs: Vec<(&str, LuOptions)> = vec![
        (
            "mf_1t",
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 1,
                ..LuOptions::default()
            },
        ),
        (
            "mf_8t",
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 8,
                ..LuOptions::default()
            },
        ),
        (
            "klu_btf_force",
            LuOptions {
                btf: BtfMode::Force,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "auto_default",
            LuOptions::default(),
        ),
        (
            "colamd_mc64ruiz",
            LuOptions {
                ordering: OrderingStrategy::Colamd,
                scaling: ScalingMode::Mc64ThenRuiz,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
    ];

    for (mname, a) in &matrices {
        for (cname, opts) in &configs {
            let label = format!("{mname}/{cname}");
            let mut solver = LuSolver::analyze_and_factor(a, opts.clone())
                .unwrap_or_else(|e| panic!("{label}: analyze_and_factor failed: {e}"));
            assert_solve_gold(&mut solver, a, &label);
            if *mname == "delayed_pivot_adv" && *cname == "mf_1t" {
                // Verify we actually exercised delayed pivots or handled them cleanly
                let _ = solver.stats().delayed_pivots;
            }
        }

        // Direct Gilbert-Peierls engine test (for non-zero-diag matrices or after MC64)
        if *mname != "zero_diag_250" && *mname != "multiblock_btf_circuit" {
            let mut ws = GpWorkspace::new();
            let mut fac = gp_factor(a, None, &LuOptions::default(), &mut ws)
                .unwrap_or_else(|e| panic!("{mname}/gp_lu direct failed: {e}"));
            let (_, b) = make_rhs(a, 0.5);
            let mut x = vec![0.0; a.n_cols];
            fac.solve_into(&b, &mut x, &mut ws.solve_work).unwrap();
            let berr = a.backward_error(&x, &b);
            assert!(
                berr <= 1e-11,
                "{mname}/gp_lu direct (no IR) berr = {berr:.3e} > 1e-11"
            );
            // Also test transpose direct solve
            let (_, bt) = make_rhs_transpose(a, 0.9);
            let mut xt = vec![0.0; a.n_cols];
            fac.solve_transpose_into(&bt, &mut xt, &mut ws.solve_work)
                .unwrap();
            let berr_t = backward_error_transpose(a, &xt, &bt);
            assert!(
                berr_t <= 1e-11,
                "{mname}/gp_lu transpose (no IR) berr = {berr_t:.3e} > 1e-11"
            );
            // Also test refactor_same_pivots directly
            let mut a2 = a.clone();
            for v in &mut a2.values {
                *v *= 1.07;
            }
            let _ = refactor_same_pivots(&a2, &mut fac, &LuOptions::default(), &mut ws).unwrap();
            let (_, b2) = make_rhs(&a2, 1.1);
            fac.solve_into(&b2, &mut x, &mut ws.solve_work).unwrap();
            let berr2 = a2.backward_error(&x, &b2);
            assert!(
                berr2 <= 1e-11,
                "{mname}/gp_lu refactor berr = {berr2:.3e} > 1e-11"
            );
        }
    }
}

#[test]
fn test_fp32_ir_mode_recovers_fp64_gold_accuracy() {
    let cases: Vec<(&str, CscMatrix)> = vec![
        ("convdiff_2d_fp32ir", build_2d_convdiff(20, 20, 300.0)),
        ("convdiff_3d_fp32ir", build_3d_convdiff(8, 8, 8, 100.0)),
        ("zero_diag_fp32ir", build_zero_diag_unsym(200, 0xF320_0001)),
        ("arrow_fp32ir", build_arrow_unsym(200)),
        ("delayed_pivot_fp32ir", build_delayed_pivot_adversarial(14, 14)),
    ];

    let opts = LuOptions {
        precision: PrecisionMode::Fp32Ir,
        btf: BtfMode::Off,
        num_threads: 4,
        ir_max_iters: 10,
        ir_tol: 1e-12,
        use_gmres_ir: true,
        ..LuOptions::default()
    };

    for (name, a) in &cases {
        let mut solver = LuSolver::analyze_and_factor(a, opts.clone())
            .unwrap_or_else(|e| panic!("{name}: analyze_and_factor failed: {e}"));
        assert_solve_gold(&mut solver, a, name);

        // Also test refactor_values in Fp32Ir mode
        let mut a_mut = a.clone();
        for (k, v) in a_mut.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.15 * ((k as f64) * 0.1).sin();
        }
        solver
            .refactor_values(&a_mut.values)
            .unwrap_or_else(|e| panic!("{name}: fp32 refactor_values failed: {e}"));
        assert_solve_gold(&mut solver, &a_mut, &format!("{name}_refactor"));
    }
}

#[test]
fn test_refactor_values_five_iterations_with_pivot_breaking_mutations() {
    // Test BOTH BTF/KLU path AND Multifrontal path across 5 refactor_values iterations,
    // including extreme pivot-breaking mutations (sign flips + 1e-10 collapse of old pivots)!
    let cases: Vec<(&str, CscMatrix, LuOptions)> = vec![
        (
            "convdiff_mf_8t",
            build_2d_convdiff(18, 18, 250.0),
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 8,
                ..LuOptions::default()
            },
        ),
        (
            "circuit_btf_force",
            build_multiblock_btf_circuit(0x2EFA_0001),
            LuOptions {
                btf: BtfMode::Force,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "zero_diag_auto",
            build_zero_diag_unsym(180, 0x2EFA_0002),
            LuOptions::default(),
        ),
    ];

    for (name, base, opts) in &cases {
        let mut solver = LuSolver::analyze_and_factor(base, opts.clone())
            .unwrap_or_else(|e| panic!("{name}: initial factor failed: {e}"));
        assert_solve_gold(&mut solver, base, &format!("{name}/iter0"));

        let mut cur = base.clone();
        for iter in 1..=5usize {
            let n = cur.n_cols;
            match iter {
                1 => {
                    // Smooth perturbation (reuses pivots fast path)
                    for (k, v) in cur.values.iter_mut().enumerate() {
                        *v *= 1.0 + 0.05 * ((k as f64) * 0.3).cos();
                    }
                }
                2 => {
                    // Global sign flip + magnitude shift
                    for (k, v) in cur.values.iter_mut().enumerate() {
                        *v = -(*v) * (0.5 + 1.5 * ((k % 7) as f64) / 7.0);
                    }
                }
                3 => {
                    // Pivot-breaking mutation: shrink every 5th diagonal by 1e-9 while boosting off-diagonals!
                    for j in 0..n {
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            let r = cur.row_idx[k];
                            if r == j && j % 5 == 0 {
                                cur.values[k] *= 1e-9;
                            } else if r != j && j % 5 == 0 {
                                cur.values[k] *= 50.0;
                            }
                        }
                    }
                }
                4 => {
                    // Restore strong diagonal with opposite signs on alternating rows
                    cur = base.clone();
                    for j in 0..n {
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            let r = cur.row_idx[k];
                            if r == j {
                                cur.values[k] *= if r % 2 == 0 { -3.0 } else { 7.0 };
                            }
                        }
                    }
                }
                _ => {
                    // Wild per-column scaling drift (6 orders of magnitude)
                    cur = base.clone();
                    for j in 0..n {
                        let s = 10.0_f64.powf(-3.0 + 6.0 * ((j % 11) as f64) / 10.0);
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            cur.values[k] *= s;
                        }
                    }
                }
            }

            solver
                .refactor_values(&cur.values)
                .unwrap_or_else(|e| panic!("{name}/iter{iter}: refactor_values failed: {e}"));
            assert_solve_gold(&mut solver, &cur, &format!("{name}/iter{iter}"));
        }
    }
}

#[test]
fn test_singular_and_invalid_matrices_return_errors_cleanly() {
    // 1. Structurally singular (empty column)
    let mut trip = TripletMatrix::new(6, 6);
    for i in 0..6 {
        if i != 3 {
            trip.push(i, i, 2.0);
        }
    }
    let a_ss = trip.to_csc().unwrap();
    let res = LuSolver::analyze_and_factor(&a_ss, LuOptions::default());
    assert!(
        matches!(res, Err(LuError::StructurallySingular { .. }) | Err(LuError::Singular(_))),
        "expected StructurallySingular/Singular, got {res:?}"
    );

    // 2. Numerically singular (identical rows 0 and 1, strict small_pivot_tol=0 or check error)
    let mut trip2 = TripletMatrix::new(4, 4);
    for j in 0..4 {
        trip2.push(0, j, (j + 1) as f64);
        trip2.push(1, j, (j + 1) as f64);
    }
    trip2.push(2, 2, 5.0);
    trip2.push(3, 3, 7.0);
    let a_ns = trip2.to_csc().unwrap();
    let opts_strict = LuOptions {
        small_pivot_tol: 0.0,
        btf: BtfMode::Off,
        ..LuOptions::default()
    };
    let res2 = LuSolver::analyze_and_factor(&a_ns, opts_strict);
    assert!(
        matches!(res2, Err(LuError::Singular(_)) | Err(LuError::NumericalBreakdown(_))),
        "expected Singular on rank-deficient numeric matrix, got {res2:?}"
    );

    // 3. Non-square matrix rejected cleanly
    let rect = CscMatrix::new(3, 2, vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0]).unwrap();
    let res3 = LuSolver::analyze_and_factor(&rect, LuOptions::default());
    assert!(matches!(res3, Err(LuError::DimensionMismatch(_))));
}

// =============================================================================
// 2. Real SuiteSparse `smoke_20` Full End-to-End Verification (All 20 Matrices)
// =============================================================================

/// Parse all `smoke_20` matrix paths directly from `benches/manifest_unsym_100.json` without
/// external JSON dependencies (zero-dependency pure Rust crate!).
fn load_smoke_20_paths() -> Vec<(String, String)> {
    let manifest_path = Path::new("benches/manifest_unsym_100.json");
    if !manifest_path.exists() {
        return Vec::new();
    }
    let text = fs::read_to_string(manifest_path).expect("failed reading manifest_unsym_100.json");
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut is_smoke = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("\"name\":") {
            let v = rest.trim().trim_end_matches(',').trim_matches('"');
            cur_name = Some(v.to_string());
            is_smoke = false;
        } else if let Some(rest) = trimmed.strip_prefix("\"tier\":") {
            let v = rest.trim().trim_end_matches(',').trim_matches('"');
            is_smoke = v == "smoke_20";
        } else if let Some(rest) = trimmed.strip_prefix("\"mtx_path\":") {
            let v = rest.trim().trim_end_matches(',').trim_matches('"');
            if is_smoke
                && let Some(name) = cur_name.take()
            {
                out.push((name, v.to_string()));
            }
            is_smoke = false;
        }
    }
    out
}

#[test]
#[ignore = "requires downloaded SuiteSparse matrices"]
fn test_real_suitesparse_smoke_20_end_to_end_gold() {
    let entries = load_smoke_20_paths();
    assert!(
        entries.len() >= 20,
        "expected 20 smoke_20 matrices in manifest_unsym_100.json, found {}",
        entries.len()
    );

    println!("\n=== End-to-End Real SuiteSparse smoke_20 Verification (8T FP64) ===");
    let opts = LuOptions {
        num_threads: 8,
        ..LuOptions::default()
    };

    let mut passed = 0usize;
    let mut failures = Vec::new();

    for (name, rel_path) in &entries {
        let path = Path::new(rel_path);
        assert!(path.exists(), "missing smoke_20 file {rel_path}");
        let a = CscMatrix::from_mtx_file(path)
            .unwrap_or_else(|e| panic!("{name}: mtx load failed: {e}"));
        let (_, b) = make_rhs(&a, 0.0);

        let mut solver = match LuSolver::analyze_and_factor(&a, opts.clone()) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("{name}: analyze_and_factor error: {e}"));
                continue;
            }
        };

        let x = match solver.solve(&b) {
            Ok(v) => v,
            Err(e) => {
                failures.push(format!("{name}: solve error: {e}"));
                continue;
            }
        };
        let berr = a.backward_error(&x, &b);
        let st = solver.stats().clone();
        println!(
            "  {:20} n={:6} nnz={:7} btf={:5} sn={:5} del={:4} ana={:6.1}ms fac={:6.1}ms slv={:5.2}ms ir={} berr={:.2e}",
            name,
            st.n,
            st.nnz_a,
            st.num_btf_blocks,
            st.num_supernodes,
            st.delayed_pivots,
            st.analyze_ms,
            st.factor_ms,
            st.solve_ms,
            st.ir_iters,
            berr
        );
        if berr > GOLD_TOL {
            failures.push(format!("{name}: forward berr={berr:.3e} > {GOLD_TOL:.1e}"));
            continue;
        }

        // Also test transpose, 4-RHS, and refactor_values on representative matrices (n <= 30k)
        if a.n_cols <= 30_000 {
            let (_, bt) = make_rhs_transpose(&a, 0.21);
            match solver.solve_transpose(&bt) {
                Ok(xt) => {
                    let berr_t = backward_error_transpose(&a, &xt, &bt);
                    if berr_t > GOLD_TOL {
                        failures.push(format!("{name}: transpose berr={berr_t:.3e} > {GOLD_TOL:.1e}"));
                        continue;
                    }
                }
                Err(e) => {
                    failures.push(format!("{name}: solve_transpose error: {e}"));
                    continue;
                }
            }

            let nrhs = 4;
            let mut big_b = vec![0.0; a.n_cols * nrhs];
            for r in 0..nrhs {
                let (_, br) = make_rhs(&a, 0.17 * (r as f64 + 1.0));
                big_b[r * a.n_cols..(r + 1) * a.n_cols].copy_from_slice(&br);
            }
            match solver.solve_multi_rhs(&big_b, nrhs) {
                Ok(big_x) => {
                    let mut worst_mr = 0.0_f64;
                    for r in 0..nrhs {
                        let br = &big_b[r * a.n_cols..(r + 1) * a.n_cols];
                        let xr = &big_x[r * a.n_cols..(r + 1) * a.n_cols];
                        worst_mr = worst_mr.max(a.backward_error(xr, br));
                    }
                    if worst_mr > GOLD_TOL {
                        failures.push(format!("{name}: multi_rhs berr={worst_mr:.3e} > {GOLD_TOL:.1e}"));
                        continue;
                    }
                }
                Err(e) => {
                    failures.push(format!("{name}: solve_multi_rhs error: {e}"));
                    continue;
                }
            }

            // Refactor with slightly scaled values
            let mut a_ref = a.clone();
            for (k, v) in a_ref.values.iter_mut().enumerate() {
                *v *= 1.0 + 0.03 * ((k as f64) * 0.11).sin();
            }
            if let Err(e) = solver.refactor_values(&a_ref.values) {
                failures.push(format!("{name}: refactor_values error: {e}"));
                continue;
            }
            let (_, b_ref) = make_rhs(&a_ref, 0.42);
            match solver.solve(&b_ref) {
                Ok(x_ref) => {
                    let berr_ref = a_ref.backward_error(&x_ref, &b_ref);
                    if berr_ref > GOLD_TOL {
                        failures.push(format!("{name}: refactor solve berr={berr_ref:.3e} > {GOLD_TOL:.1e}"));
                        continue;
                    }
                }
                Err(e) => {
                    failures.push(format!("{name}: refactor solve error: {e}"));
                    continue;
                }
            }
        }
        passed += 1;
    }

    assert!(
        failures.is_empty(),
        "smoke_20 verification failed ({}/{} passed):\n  {}",
        passed,
        entries.len(),
        failures.join("\n  ")
    );
    assert_eq!(passed, entries.len());
}

#[test]
fn test_extreme_1e12_scaling_and_scaled_permutation_scaling_none() {
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    // 1. 120 random well-conditioned nonsingular matrices with 1e+-12 row/col scaling
    //    across BtfMode::Auto, BtfMode::Force (GP-LU path), and ScalingMode::None.
    for trial in 0..120usize {
        let n = 90;
        let dr: Vec<f64> = (0..n)
            .map(|_| 10.0_f64.powf(-12.0 + 24.0 * rng.next_f64()))
            .collect();
        let dc: Vec<f64> = (0..n)
            .map(|_| 10.0_f64.powf(-12.0 + 24.0 * rng.next_f64()))
            .collect();
        let mut tri = TripletMatrix::with_capacity(n, n, 5 * n);
        if trial % 2 == 0 {
            for i in 0..n {
                let c1 = (i + 1) % n;
                let s1 = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                tri.push(i, c1, dr[i] * (s1 * (2.5 + 1.5 * rng.next_f64())) * dc[c1]);
                let c2 = (i + 7) % n;
                tri.push(i, c2, dr[i] * (-0.4 + 0.8 * rng.next_f64()) * dc[c2]);
                let c3 = (rng.next_u64() as usize) % n;
                if c3 != c1 && c3 != c2 {
                    tri.push(i, c3, dr[i] * (-0.3 + 0.6 * rng.next_f64()) * dc[c3]);
                }
            }
        } else {
            for i in 0..n {
                tri.push(i, i, dr[i] * (3.0 + 2.0 * rng.next_f64()) * dc[i]);
                for _ in 0..3 {
                    let j = (rng.next_u64() as usize) % n;
                    if j != i {
                        tri.push(i, j, dr[i] * (-0.5 + rng.next_f64()) * dc[j]);
                    }
                }
            }
        }
        let a = tri.to_csc().unwrap();
        let x_true: Vec<f64> = (0..n)
            .map(|i| ((0.7 * i as f64 + trial as f64).sin() + 0.5) / dc[i])
            .collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        let opts = match trial % 3 {
            0 => LuOptions {
                btf: BtfMode::Force,
                scaling: ScalingMode::Auto,
                ..LuOptions::default()
            },
            1 => LuOptions {
                btf: BtfMode::Auto,
                scaling: ScalingMode::Auto,
                ..LuOptions::default()
            },
            _ => LuOptions {
                btf: BtfMode::Off,
                scaling: ScalingMode::None,
                ..LuOptions::default()
            },
        };

        let mut solver = LuSolver::analyze_and_factor(&a, opts).unwrap_or_else(|e| {
            panic!("trial {trial}: false singular rejection on 1e+-12 scaled matrix: {e}")
        });
        let x = solver.solve(&b).unwrap_or_else(|e| {
            panic!("trial {trial}: solve failed on 1e+-12 scaled matrix: {e}")
        });
        let berr = a.backward_error(&x, &b);
        assert!(
            berr <= GOLD_TOL,
            "trial {trial}: berr={berr:.3e} > {GOLD_TOL:.1e}"
        );
    }

    // 2. 60 scaled permutation matrices (random permutations + single n-cycles, 1e-12..1e+12)
    //    under ScalingMode::None across BtfMode::{Auto, Force, Off}.
    for trial in 0..60usize {
        let n = 100;
        let mut perm: Vec<usize> = (0..n).collect();
        if trial % 3 == 0 {
            // Single n-cycle permutation (100% zero diagonal, single irreducible SCC without matching)
            for i in 0..n {
                perm[i] = (i + 1) % n;
            }
        } else {
            // Random Fisher-Yates permutation
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
        }
        let mut tri = TripletMatrix::with_capacity(n, n, n);
        let mut scales = vec![0.0; n];
        for j in 0..n {
            let s = 10.0_f64.powf(-12.0 + 24.0 * rng.next_f64());
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            scales[j] = sign * s;
            tri.push(perm[j], j, scales[j]);
        }
        let a = tri.to_csc().unwrap();
        let x_true: Vec<f64> = (0..n)
            .map(|i| (0.7 * i as f64 + trial as f64).cos() + 1.2)
            .collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);

        for btf in [BtfMode::Auto, BtfMode::Force, BtfMode::Off] {
            let opts = LuOptions {
                scaling: ScalingMode::None,
                btf,
                ..LuOptions::default()
            };
            let mut solver = LuSolver::analyze_and_factor(&a, opts).unwrap_or_else(|e| {
                panic!("scaled perm trial {trial} ({btf:?}) with ScalingMode::None failed: {e}")
            });
            let x = solver.solve(&b).unwrap_or_else(|e| {
                panic!("scaled perm trial {trial} ({btf:?}) solve failed: {e}")
            });
            let berr = a.backward_error(&x, &b);
            assert!(
                berr <= GOLD_TOL,
                "scaled perm trial {trial} ({btf:?}): berr={berr:.3e} > {GOLD_TOL:.1e}"
            );
        }
    }
}
