//! Gen-3 Adversarial Red-Team Suite for `native-lu` 1.0:
//! 1. Singular & Rank-Deficient Stress (empty row/col, all-zero, identical rows/cols,
//!    Hall-violating bipartite graph, numerical rank deficiency, near-singular cond ~ 1e14..1e16)
//! 2. Zero-Diagonal & 50-Decade Extreme Scaling (100% zero-diagonal permutation, shifted-cycle,
//!    KKT saddle-point, 1e-25..1e25 extreme scaling with MC64 + Ruiz + GMRES-IR)
//! 3. Pathological Shapes & Bad Inputs (n=0,1,2, upper/lower triangular, dense arrow/star hub n=2000,
//!    50-component disconnected, explicit stored zeros, unsorted/duplicate CSC, NaN/+-Inf in A and b)
//! 4. Concurrent C-ABI (16 OS threads x 200+ cycles, mixed Fp64/Fp32Ir, error paths) &
//!    Memory Leak Stress (1,000+ analyze/factor/refactor/solve/free cycles with Windows RSS measurement)
//! 5. Refactor Mutation Adversarial Test (10 sequential refactor_values steps: sign flips, zeroed
//!    old pivots, 1e6 scale jumps, pattern-preserving rank drop, post-error recovery)

use std::ffi::CStr;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use native_lu::ffi::c_api::{
    NATIVE_LU_BTF_AUTO, NATIVE_LU_BTF_FORCE, NATIVE_LU_BTF_OFF, NATIVE_LU_ERR_INVALID_ARGS,
    NATIVE_LU_ERR_NOT_FACTORED, NATIVE_LU_ERR_PANIC, NATIVE_LU_OK, NATIVE_LU_PRECISION_FP32_IR,
    NATIVE_LU_PRECISION_FP64, NativeLuHandle, NativeLuOptions, NativeLuStats, native_lu_analyze,
    native_lu_analyze_i64, native_lu_default_options, native_lu_factor, native_lu_free,
    native_lu_last_error, native_lu_refactor, native_lu_solve, native_lu_solve_in_place,
    native_lu_solve_multi, native_lu_solve_transpose, native_lu_stats,
};
use native_lu::matrix::{CscMatrix, TripletMatrix};
use native_lu::{BtfMode, LuError, LuOptions, LuSolver, PrecisionMode, ScalingMode};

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
        let mag = 0.5 + 3.5 * self.next_f64();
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

fn make_rhs(a: &CscMatrix, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let x_true: Vec<f64> = (0..a.n_cols)
        .map(|i| (0.7 * (i as f64) + 1.0 + shift).sin() + 0.5 * (0.3 * (i as f64) + shift).cos())
        .collect();
    let mut b = vec![0.0; a.n_rows];
    a.spmv(&x_true, &mut b);
    (x_true, b)
}

fn make_rhs_t(a: &CscMatrix, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let x_true: Vec<f64> = (0..a.n_rows)
        .map(|i| (0.5 * (i as f64) + shift).cos() - 0.3 * (0.9 * (i as f64) + shift).sin())
        .collect();
    let mut b = vec![0.0; a.n_cols];
    a.spmv_t(&x_true, &mut b);
    b.iter().for_each(|v| assert!(v.is_finite()));
    (x_true, b)
}

fn berr_transpose(a: &CscMatrix, x: &[f64], b: &[f64]) -> f64 {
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
    let denom = a.one_norm() * x_inf + b_inf;
    if denom == 0.0 {
        res_inf
    } else {
        res_inf / denom
    }
}

fn build_unsym_grid(nx: usize, ny: usize, diag_boost: f64) -> CscMatrix {
    let n = nx * ny;
    let mut trip = TripletMatrix::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            trip.push(u, u, 5.2 + diag_boost);
            if x + 1 < nx {
                trip.push(u, u + 1, -1.7);
                trip.push(u + 1, u, -0.35);
            }
            if y + 1 < ny {
                trip.push(u, u + nx, -1.4);
                trip.push(u + nx, u, -0.65);
            }
        }
    }
    trip.to_csc().unwrap()
}

fn csc_to_i32(a: &CscMatrix) -> (Vec<i32>, Vec<i32>) {
    (
        a.col_ptr.iter().map(|&v| v as i32).collect(),
        a.row_idx.iter().map(|&v| v as i32).collect(),
    )
}

fn csc_to_i64(a: &CscMatrix) -> (Vec<i64>, Vec<i64>) {
    (
        a.col_ptr.iter().map(|&v| v as i64).collect(),
        a.row_idx.iter().map(|&v| v as i64).collect(),
    )
}

#[cfg(windows)]
fn process_memory_bytes() -> (usize, usize) {
    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            ppsmem_counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCountersEx {
        cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    assert!(ok != 0, "K32GetProcessMemoryInfo failed");
    (pmc.working_set_size, pmc.private_usage)
}

#[cfg(not(windows))]
fn process_memory_bytes() -> (usize, usize) {
    (0, 0)
}

// =============================================================================
// GATE 1: Singular & Rank-Deficient Stress
// =============================================================================

#[test]
fn gate1_singular_and_rank_deficient_stress() {
    let mut defects: Vec<String> = Vec::new();

    // 1A. Structurally singular matrices
    // (i) Empty row (row 3 empty, n=12)
    let mut t_empty_row = TripletMatrix::new(12, 12);
    for i in 0..12 {
        if i != 3 {
            t_empty_row.push(i, i, 3.0);
        }
        t_empty_row.push((i + 1) % 12, i, if (i + 1) % 12 == 3 { 0.0 } else { 0.5 });
    }
    // Remove row 3 cleanly
    let mut t_er = TripletMatrix::new(12, 12);
    for j in 0..12 {
        if j != 3 {
            t_er.push(j, j, 3.0);
        } else {
            t_er.push(0, 3, 2.0);
        }
    }
    let a_empty_row = t_er.to_csc().unwrap();

    // (ii) Empty col (col 5 empty, n=12)
    let mut t_ec = TripletMatrix::new(12, 12);
    for i in 0..12 {
        if i != 5 {
            t_ec.push(i, i, 4.0);
        } else {
            t_ec.push(5, 0, 2.0);
        }
    }
    let a_empty_col = t_ec.to_csc().unwrap();

    // (iii) All-zero matrix (empty nnz AND explicit stored zeros)
    let a_all_zero_empty = CscMatrix::new(8, 8, vec![0; 9], vec![], vec![]).unwrap();
    let mut t_zero_expl = TripletMatrix::new(8, 8);
    for i in 0..8 {
        t_zero_expl.push(i, i, 0.0);
        t_zero_expl.push((i + 1) % 8, i, 0.0);
    }
    let a_all_zero_explicit = t_zero_expl.to_csc().unwrap();

    // (iv) Hall-violating bipartite structure (n=12):
    // Every row and column is non-empty, yet columns {0,1,2,3} only touch rows {0,1,2} -> rank <= 11!
    let mut t_hall = TripletMatrix::new(12, 12);
    for c in 0..4 {
        for r in 0..3 {
            t_hall.push(r, c, 1.0 + (r + c) as f64);
        }
    }
    for c in 4..12 {
        t_hall.push(c, c, 5.0);
        t_hall.push(3, c, 0.7);
        t_hall.push((c + 1) % 12, c, 0.3);
    }
    let a_hall = t_hall.to_csc().unwrap();

    let struct_cases: Vec<(&str, &CscMatrix)> = vec![
        ("empty_row_12", &a_empty_row),
        ("empty_col_12", &a_empty_col),
        ("all_zero_empty_8", &a_all_zero_empty),
        ("all_zero_explicit_8", &a_all_zero_explicit),
        ("hall_violation_12", &a_hall),
    ];

    let struct_opts: Vec<(&str, LuOptions)> = vec![
        ("default", LuOptions::default()),
        (
            "strict_tol0",
            LuOptions {
                small_pivot_tol: 0.0,
                ..LuOptions::default()
            },
        ),
        (
            "scaling_none_default",
            LuOptions {
                scaling: ScalingMode::None,
                btf: BtfMode::Off,
                ..LuOptions::default()
            },
        ),
        (
            "scaling_none_tol0",
            LuOptions {
                scaling: ScalingMode::None,
                btf: BtfMode::Off,
                small_pivot_tol: 0.0,
                ..LuOptions::default()
            },
        ),
        (
            "scaling_ruiz_default",
            LuOptions {
                scaling: ScalingMode::Ruiz,
                btf: BtfMode::Off,
                ..LuOptions::default()
            },
        ),
    ];

    for (name, mat) in &struct_cases {
        for (oname, opts) in &struct_opts {
            let res = LuSolver::analyze_and_factor(mat, opts.clone());
            match res {
                Err(LuError::StructurallySingular { .. }) | Err(LuError::Singular(_)) => {}
                other => {
                    defects.push(format!(
                        "STRUCTURAL_SINGULAR_NOT_REJECTED: {name}/{oname} returned {}",
                        match other {
                            Ok(_) => "Ok(solver)".to_string(),
                            Err(e) => format!("Err({e:?})"),
                        }
                    ));
                }
            }
        }
    }

    // 1B. Numerically singular matrices (full structural rank, exact det = 0)
    // (i) Identical rows (n=8, dense/GP)
    let mut t_dup_row_8 = TripletMatrix::new(8, 8);
    for i in 0..8 {
        t_dup_row_8.push(i, i, 4.0);
        if i + 1 < 8 {
            t_dup_row_8.push(i, i + 1, 1.0);
            t_dup_row_8.push(i + 1, i, -0.5);
        }
    }
    // Overwrite row 0 and row 1 to be identical [1, 2, 3, 4] in cols 0..4
    let mut t_dr8 = TripletMatrix::new(8, 8);
    for j in 0..4 {
        t_dr8.push(0, j, (j + 1) as f64);
        t_dr8.push(1, j, (j + 1) as f64);
    }
    for i in 2..8 {
        t_dr8.push(i, i, 5.0 + i as f64);
        t_dr8.push(i, (i + 1) % 8, 0.7);
    }
    let a_dup_row_8 = t_dr8.to_csc().unwrap();

    // (ii) Identical columns (n=8, full structural rank)
    let a_dup_col_8 = a_dup_row_8.transpose();

    // (iii) Medium numerically singular (n=64, linear combination row[2] = 2*row[0] - 3*row[1])
    let base_64 = build_unsym_grid(8, 8, 0.0);
    let mut t_num_64 = TripletMatrix::new(64, 64);
    // Copy all rows except row 2
    let csr_64 = base_64.to_csr();
    for i in 0..64 {
        if i == 2 {
            continue;
        }
        for k in csr_64.row_ptr[i]..csr_64.row_ptr[i + 1] {
            t_num_64.push(i, csr_64.col_idx[k], csr_64.values[k]);
        }
    }
    // Set row 2 = 2 * row 0 - 3 * row 1 (exact numerical rank drop, full structural rank)
    for k in csr_64.row_ptr[0]..csr_64.row_ptr[0 + 1] {
        t_num_64.push(2, csr_64.col_idx[k], 2.0 * csr_64.values[k]);
    }
    for k in csr_64.row_ptr[1]..csr_64.row_ptr[1 + 1] {
        t_num_64.push(2, csr_64.col_idx[k], -3.0 * csr_64.values[k]);
    }
    // Add matching entry (2,2) into row 0 and row 1 too so row 2 still has (2,2) nonzero -> full structural rank
    let a_num_64 = {
        let mut t = TripletMatrix::new(64, 64);
        let csr = base_64.to_csr();
        for i in 0..64 {
            if i == 1 {
                continue;
            }
            for k in csr.row_ptr[i]..csr.row_ptr[i + 1] {
                t.push(i, csr.col_idx[k], csr.values[k]);
                if i == 0 {
                    // Make row 1 exact multiple 2.5 * row 0, and add (0,1) already exists!
                    t.push(1, csr.col_idx[k], 2.5 * csr.values[k]);
                }
            }
        }
        t.to_csc().unwrap()
    };

    // (iv) Large numerically singular (n=256, 16x16 grid with row 1 == 2.5 * row 0 -> forces Multifrontal!)
    let a_num_256 = {
        let base = build_unsym_grid(16, 16, 0.0);
        let csr = base.to_csr();
        let mut t = TripletMatrix::new(256, 256);
        for i in 0..256 {
            if i == 1 {
                continue;
            }
            for k in csr.row_ptr[i]..csr.row_ptr[i + 1] {
                t.push(i, csr.col_idx[k], csr.values[k]);
                if i == 0 {
                    t.push(1, csr.col_idx[k], 2.5 * csr.values[k]);
                }
            }
        }
        t.to_csc().unwrap()
    };

    let num_cases: Vec<(&str, &CscMatrix)> = vec![
        ("dup_row_8", &a_dup_row_8),
        ("dup_col_8", &a_dup_col_8),
        ("rank_def_64", &a_num_64),
        ("rank_def_256_mf", &a_num_256),
    ];

    let num_opts: Vec<(&str, LuOptions)> = vec![
        (
            "strict_tol0_auto",
            LuOptions {
                small_pivot_tol: 0.0,
                ..LuOptions::default()
            },
        ),
        (
            "strict_tol0_mf",
            LuOptions {
                small_pivot_tol: 0.0,
                btf: BtfMode::Off,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "strict_tol0_btf",
            LuOptions {
                small_pivot_tol: 0.0,
                btf: BtfMode::Force,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        ("default_auto", LuOptions::default()),
        (
            "default_mf",
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "default_btf",
            LuOptions {
                btf: BtfMode::Force,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "default_fp32ir",
            LuOptions {
                btf: BtfMode::Off,
                precision: PrecisionMode::Fp32Ir,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
    ];

    for (name, mat) in &num_cases {
        for (oname, opts) in &num_opts {
            let res = LuSolver::analyze_and_factor(mat, opts.clone());
            match res {
                Err(LuError::Singular(_)) | Err(LuError::StructurallySingular { .. }) => {}
                Ok(mut solver) => {
                    // Check what happens when solving an inconsistent RHS b = [1, 0, ...]
                    let mut b = vec![0.0; mat.n_cols];
                    b[0] = 1.0;
                    let sres = solver.solve(&b);
                    let detail = match sres {
                        Ok(x) => {
                            let berr = mat.backward_error(&x, &b);
                            let xinf = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                            format!("silently returned Ok(x) with max|x|={xinf:.3e}, berr={berr:.3e}, tiny_pivots={}", solver.stats().tiny_pivots)
                        }
                        Err(e) => format!("factor succeeded, solve returned Err({e:?})"),
                    };
                    defects.push(format!(
                        "NUMERIC_SINGULAR_NOT_REJECTED: {name}/{oname} -> {detail}"
                    ));
                }
                Err(e) => {
                    defects.push(format!(
                        "NUMERIC_SINGULAR_WRONG_ERR: {name}/{oname} -> Err({e:?})"
                    ));
                }
            }
        }
    }

    // 1C. Near-singular matrices (cond ~ 1e14, 1e15, 1e16)
    for &exp in &[14.0_f64, 15.0, 16.0] {
        let n = 128;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..n {
            let t = (i as f64) / ((n - 1) as f64);
            let d = 10.0_f64.powf(-exp * t);
            trip.push(i, i, 2.5 * d);
            if i + 1 < n {
                trip.push(i, i + 1, -0.6 * d);
                trip.push(i + 1, i, 0.35 * d);
            }
            if i + 2 < n {
                trip.push(i, i + 2, 0.1 * d);
            }
        }
        let a_near = trip.to_csc().unwrap();
        let (_, b) = make_rhs(&a_near, exp);

        for (oname, opts) in [
            ("default", LuOptions::default()),
            (
                "mf_4t",
                LuOptions {
                    btf: BtfMode::Off,
                    num_threads: 4,
                    ..LuOptions::default()
                },
            ),
        ] {
            match LuSolver::analyze_and_factor(&a_near, opts) {
                Ok(mut solver) => match solver.solve(&b) {
                    Ok(x) => {
                        assert!(
                            x.iter().all(|v| v.is_finite()),
                            "near_singular_1e{exp}/{oname}: non-finite solution returned!"
                        );
                        let berr = a_near.backward_error(&x, &b);
                        if exp <= 15.0 {
                            assert!(
                                berr <= 1e-11,
                                "near_singular_1e{exp}/{oname}: berr={berr:.3e} > 1e-11"
                            );
                        }
                    }
                    Err(LuError::Singular(_)) | Err(LuError::NumericalBreakdown(_)) => {}
                    Err(e) => panic!("near_singular_1e{exp}/{oname}: unexpected error {e:?}"),
                },
                Err(LuError::Singular(_)) | Err(LuError::NumericalBreakdown(_)) => {}
                Err(e) => panic!("near_singular_1e{exp}/{oname}: unexpected factor error {e:?}"),
            }
        }
    }

    // 1D. Opt-in perturbation (small_pivot_tol = 1e-13) on numerically singular matrix:
    // verify finite, non-panicking behavior when caller explicitly opts in to pivot perturbation.
    {
        let opts_perturb = LuOptions {
            small_pivot_tol: 1e-13,
            btf: BtfMode::Off,
            num_threads: 2,
            ..LuOptions::default()
        };
        let mut b = vec![1.0; a_dup_row_8.n_cols];
        b[1] = 1.0; // consistent with row 0 == row 1
        match LuSolver::analyze_and_factor(&a_dup_row_8, opts_perturb) {
            Ok(mut s) => {
                let x = s.solve(&b).expect("opt-in perturb solve failed");
                assert!(
                    x.iter().all(|v| v.is_finite()),
                    "opt-in perturbation produced non-finite solution"
                );
            }
            Err(LuError::Singular(_)) | Err(LuError::NumericalBreakdown(_)) => {}
            Err(e) => panic!("opt-in perturbation unexpected error: {e:?}"),
        }
    }

    if !defects.is_empty() {
        panic!(
            "Gate 1 Singular/Rank-Deficient defects found ({}):\n  {}",
            defects.len(),
            defects.join("\n  ")
        );
    }
}

// =============================================================================
// GATE 2: Zero-Diagonal & 50-Decade Extreme Scaling (1e-25 .. 1e25)
// =============================================================================

#[test]
fn gate2_zero_diagonal_and_50_decade_extreme_scaling() {
    let mut rng = Rng::new(0x50DE_CADE);

    // 2A. 100% zero-diagonal pure permutation matrix (n=200)
    let a_perm = {
        let n = 200;
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            let r = (j + 13) % n;
            assert_ne!(r, j);
            trip.push(r, j, rng.next_signed());
        }
        trip.to_csc().unwrap()
    };

    // 2B. 100% zero-diagonal shifted-cycle unsymmetric matrix (n=300)
    let a_shifted_cycle = {
        let n = 300;
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            let p = (j + 11) % n;
            trip.push(p, j, 5.0 * rng.next_signed());
            for off in [1usize, 3, 19] {
                let r = (p + off) % n;
                if r != j {
                    trip.push(r, j, 0.35 * rng.next_signed());
                }
            }
        }
        trip.to_csc().unwrap()
    };

    // 2C. 100% zero-diagonal KKT saddle-point matrix ([0, B^T; B, 0] + skew off-diag, n=256)
    let a_zero_diag_saddle = {
        let m = 128;
        let n = 2 * m;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..m {
            // B block in lower-left (m+i, j) and C block in upper-right (i, m+j)
            trip.push(m + i, i, 4.0 + 0.01 * (i as f64));
            trip.push(i, m + i, -3.5 - 0.01 * (i as f64));
            if i + 1 < m {
                trip.push(m + i, i + 1, -0.9);
                trip.push(i + 1, m + i, 0.7);
                trip.push(m + i + 1, i, 0.4);
                trip.push(i, m + i + 1, -0.5);
            }
            if i + 5 < m {
                // Off-diagonal coupling within top-left without touching diagonal
                trip.push(i, i + 5, 0.2);
                trip.push(i + 5, i, -0.15);
            }
        }
        trip.to_csc().unwrap()
    };

    // Verify strictly 0 nonzero diagonals
    for (name, mat) in [
        ("zero_diag_perm_200", &a_perm),
        ("zero_diag_shifted_300", &a_shifted_cycle),
        ("zero_diag_saddle_256", &a_zero_diag_saddle),
    ] {
        for j in 0..mat.n_cols {
            for k in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                assert_ne!(
                    mat.row_idx[k], j,
                    "{name} unexpectedly has a diagonal entry at {j}"
                );
            }
        }
    }

    // 2D. 50-decade extreme scaling (1e-25 .. 1e25) on 2D unsymmetric grid (n=196)
    let scale_50_decades = |base: &CscMatrix| -> CscMatrix {
        let m = base.n_cols;
        let dr: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64) / ((m - 1).max(1) as f64);
                10.0_f64.powf(-12.5 + 25.0 * t)
            })
            .collect();
        let dc: Vec<f64> = (0..m)
            .map(|j| {
                let t = (j as f64) / ((m - 1).max(1) as f64);
                10.0_f64.powf(-12.5 + 25.0 * t)
            })
            .collect();
        let mut vals = vec![0.0; base.nnz()];
        for j in 0..m {
            for k in base.col_ptr[j]..base.col_ptr[j + 1] {
                vals[k] = dr[base.row_idx[k]] * base.values[k] * dc[j];
            }
        }
        CscMatrix::new(m, m, base.col_ptr.clone(), base.row_idx.clone(), vals).unwrap()
    };

    let a_50dec_grid = scale_50_decades(&build_unsym_grid(14, 14, 0.0));
    let a_50dec_zero_diag = scale_50_decades(&a_shifted_cycle);

    // Check actual dynamic range >= 1e48
    for (name, mat) in [
        ("50dec_grid_196", &a_50dec_grid),
        ("50dec_zero_diag_300", &a_50dec_zero_diag),
    ] {
        let mut min_v = f64::INFINITY;
        let mut max_v = 0.0_f64;
        for &v in &mat.values {
            let av = v.abs();
            if av > 0.0 {
                min_v = min_v.min(av);
                max_v = max_v.max(av);
            }
        }
        assert!(
            max_v / min_v >= 1e48,
            "{name}: dynamic range {:.2e} < 1e48",
            max_v / min_v
        );
    }

    let cases: Vec<(&str, &CscMatrix)> = vec![
        ("zero_diag_perm_200", &a_perm),
        ("zero_diag_shifted_300", &a_shifted_cycle),
        ("zero_diag_saddle_256", &a_zero_diag_saddle),
        ("50dec_grid_196", &a_50dec_grid),
        ("50dec_zero_diag_300", &a_50dec_zero_diag),
    ];

    let configs: Vec<(&str, LuOptions)> = vec![
        ("auto_default", LuOptions::default()),
        (
            "mc64_ruiz_gmres_mf",
            LuOptions {
                scaling: ScalingMode::Mc64ThenRuiz,
                btf: BtfMode::Off,
                use_gmres_ir: true,
                ir_max_iters: 10,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "mc64_ruiz_gmres_btf",
            LuOptions {
                scaling: ScalingMode::Mc64ThenRuiz,
                btf: BtfMode::Force,
                use_gmres_ir: true,
                ir_max_iters: 10,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "fp32ir_mc64_ruiz",
            LuOptions {
                scaling: ScalingMode::Mc64ThenRuiz,
                btf: BtfMode::Off,
                precision: PrecisionMode::Fp32Ir,
                use_gmres_ir: true,
                ir_max_iters: 10,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
    ];

    for (name, mat) in &cases {
        let (_, b) = make_rhs(mat, 0.2);
        let (_, bt) = make_rhs_t(mat, 0.4);
        for (cname, opts) in &configs {
            let label = format!("{name}/{cname}");
            match LuSolver::analyze_and_factor(mat, opts.clone()) {
                Ok(mut solver) => {
                    match solver.solve(&b) {
                        Ok(x) => {
                            assert!(
                                x.iter().all(|v| v.is_finite()),
                                "{label}: non-finite x returned"
                            );
                            let berr = mat.backward_error(&x, &b);
                            assert!(
                                berr <= GOLD_TOL,
                                "{label}: forward berr = {berr:.3e} > {GOLD_TOL:.1e}"
                            );
                        }
                        Err(LuError::NumericalBreakdown(_)) => {
                            // Allowed only if truly unrepresentable, never on zero-diag O(1) matrices
                            assert!(
                                name.starts_with("50dec"),
                                "{label}: unexpected NumericalBreakdown on well-scaled zero-diag matrix"
                            );
                        }
                        Err(e) => panic!("{label}: unexpected solve error: {e:?}"),
                    }

                    match solver.solve_transpose(&bt) {
                        Ok(xt) => {
                            assert!(
                                xt.iter().all(|v| v.is_finite()),
                                "{label}: non-finite transpose x returned"
                            );
                            let berr_t = berr_transpose(mat, &xt, &bt);
                            assert!(
                                berr_t <= GOLD_TOL,
                                "{label}: transpose berr = {berr_t:.3e} > {GOLD_TOL:.1e}"
                            );
                        }
                        Err(LuError::NumericalBreakdown(_)) => {
                            assert!(name.starts_with("50dec"));
                        }
                        Err(e) => panic!("{label}: unexpected transpose error: {e:?}"),
                    }
                }
                Err(LuError::NumericalBreakdown(_)) => {
                    assert!(
                        name.starts_with("50dec"),
                        "{label}: unexpected factor NumericalBreakdown"
                    );
                }
                Err(e) => panic!("{label}: unexpected analyze/factor error: {e:?}"),
            }
        }
    }
}

// =============================================================================
// GATE 3: Pathological Shapes & Bad Inputs
// =============================================================================

#[test]
fn gate3_pathological_shapes_and_bad_inputs() {
    let mut defects: Vec<String> = Vec::new();

    // 3A. n = 0
    {
        let a0 = CscMatrix::new(0, 0, vec![0], vec![], vec![]).unwrap();
        let mut solver = LuSolver::analyze_and_factor(&a0, LuOptions::default())
            .expect("n=0 analyze_and_factor failed");
        assert!(solver.solve(&[]).unwrap().is_empty());
        assert!(solver.solve_transpose(&[]).unwrap().is_empty());
        assert!(solver.solve_multi_rhs(&[], 0).unwrap().is_empty());
        assert!(solver.solve_multi_rhs(&[], 3).unwrap().is_empty());
        solver.refactor_values(&[]).unwrap();

        // C-ABI n=0 cleanly returns INVALID_ARGS
        let cp = [0i32];
        let mut h: *mut NativeLuHandle = ptr::null_mut();
        let rc = unsafe {
            native_lu_analyze(0, 0, cp.as_ptr(), ptr::null(), ptr::null(), ptr::null(), &mut h)
        };
        assert_eq!(rc, NATIVE_LU_ERR_INVALID_ARGS);
        assert!(h.is_null());
    }

    // 3B. n = 1 (nonzero and zero)
    {
        let a1 = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![42.0]).unwrap();
        for opts in [
            LuOptions::default(),
            LuOptions {
                btf: BtfMode::Force,
                ..LuOptions::default()
            },
            LuOptions {
                btf: BtfMode::Off,
                precision: PrecisionMode::Fp32Ir,
                ..LuOptions::default()
            },
        ] {
            let mut s = LuSolver::analyze_and_factor(&a1, opts).unwrap();
            let x = s.solve(&[84.0]).unwrap();
            assert!((x[0] - 2.0).abs() <= 1e-14);
            let xt = s.solve_transpose(&[-21.0]).unwrap();
            assert!((xt[0] + 0.5).abs() <= 1e-14);
        }

        let a1_zero = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![0.0]).unwrap();
        let res = LuSolver::analyze_and_factor(&a1_zero, LuOptions::default());
        assert!(
            matches!(
                res,
                Err(LuError::Singular(_)) | Err(LuError::StructurallySingular { .. })
            ),
            "1x1 zero matrix not rejected: {res:?}"
        );
    }

    // 3C. n = 2 (anti-diagonal zero-diag, triangular, general unsymmetric)
    {
        let a2_anti =
            CscMatrix::new(2, 2, vec![0, 1, 2], vec![1, 0], vec![-5.0, 3.0]).unwrap();
        let mut s = LuSolver::analyze_and_factor(&a2_anti, LuOptions::default()).unwrap();
        let (_, b) = make_rhs(&a2_anti, 0.1);
        let x = s.solve(&b).unwrap();
        assert!(a2_anti.backward_error(&x, &b) <= 1e-14);
    }

    // 3D. Strictly upper/lower triangular (invertible with diagonal, AND nilpotent zero-diag)
    {
        let n = 250;
        let mut t_upper = TripletMatrix::new(n, n);
        let mut t_lower = TripletMatrix::new(n, n);
        let mut t_nilp = TripletMatrix::new(n, n);
        for i in 0..n {
            t_upper.push(i, i, 2.0 + 0.01 * (i as f64));
            t_lower.push(i, i, -3.0 - 0.01 * (i as f64));
            if i + 1 < n {
                t_upper.push(i, i + 1, 0.8);
                t_lower.push(i + 1, i, -0.7);
                t_nilp.push(i, i + 1, 1.0);
            }
            if i + 7 < n {
                t_upper.push(i, i + 7, -0.3);
                t_lower.push(i + 7, i, 0.4);
            }
        }
        let a_up = t_upper.to_csc().unwrap();
        let a_lo = t_lower.to_csc().unwrap();
        let a_nilp = t_nilp.to_csc().unwrap();

        for (name, mat) in [("upper_tri_250", &a_up), ("lower_tri_250", &a_lo)] {
            for btf in [BtfMode::Auto, BtfMode::Force, BtfMode::Off] {
                let opts = LuOptions {
                    btf,
                    num_threads: 4,
                    ..LuOptions::default()
                };
                let mut s = LuSolver::analyze_and_factor(mat, opts).unwrap();
                let (_, b) = make_rhs(mat, 0.3);
                let x = s.solve(&b).unwrap();
                let berr = mat.backward_error(&x, &b);
                assert!(berr <= GOLD_TOL, "{name}/{btf:?}: berr={berr:.3e}");
            }
        }
        let res_nilp = LuSolver::analyze_and_factor(&a_nilp, LuOptions::default());
        assert!(
            matches!(
                res_nilp,
                Err(LuError::StructurallySingular { .. }) | Err(LuError::Singular(_))
            ),
            "strictly upper nilpotent matrix not rejected: {res_nilp:?}"
        );
    }

    // 3E. Dense arrow / star hub (n = 2000)
    {
        let n = 2000;
        let mut trip = TripletMatrix::new(n, n);
        trip.push(0, 0, 120.0);
        for i in 1..n {
            trip.push(i, i, 5.0 + 0.001 * (i as f64));
            trip.push(0, i, 0.25 * ((i as f64).sin() + 1.2));
            trip.push(i, 0, -0.3 * ((i as f64).cos() - 1.2));
            if i + 1 < n {
                trip.push(i, i + 1, -0.8);
                trip.push(i + 1, i, -0.2);
            }
        }
        let a_arrow = trip.to_csc().unwrap();
        let (_, b) = make_rhs(&a_arrow, 0.7);
        for btf in [BtfMode::Auto, BtfMode::Off] {
            let opts = LuOptions {
                btf,
                num_threads: 4,
                ..LuOptions::default()
            };
            let mut s = LuSolver::analyze_and_factor(&a_arrow, opts).unwrap();
            let x = s.solve(&b).unwrap();
            let berr = a_arrow.backward_error(&x, &b);
            assert!(berr <= GOLD_TOL, "arrow_2000/{btf:?}: berr={berr:.3e}");
        }
    }

    // 3F. Disconnected 50-component matrix (scrambled)
    {
        let mut rng = Rng::new(0x50C0_0050);
        let mut comp_sizes = Vec::with_capacity(50);
        for c in 0..50 {
            comp_sizes.push(1 + (c % 25));
        }
        let n: usize = comp_sizes.iter().sum();
        let mut trip = TripletMatrix::new(n, n);
        let mut off = 0usize;
        for &sz in &comp_sizes {
            for l in 0..sz {
                let g = off + l;
                trip.push(g, g, 4.5 + rng.next_f64());
                if sz > 1 {
                    trip.push(off + (l + 1) % sz, g, -1.1);
                    trip.push(off + (l + sz - 1) % sz, g, 0.45);
                }
            }
            off += sz;
        }
        let orig = trip.to_csc().unwrap();
        let mut pr: Vec<usize> = (0..n).collect();
        let mut pc: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut pr);
        rng.shuffle(&mut pc);
        let a_disc = orig.permute(&pr, &pc).unwrap();
        let (_, b) = make_rhs(&a_disc, 0.9);
        for btf in [BtfMode::Auto, BtfMode::Force, BtfMode::Off] {
            let opts = LuOptions {
                btf,
                num_threads: 4,
                ..LuOptions::default()
            };
            let mut s = LuSolver::analyze_and_factor(&a_disc, opts).unwrap();
            let x = s.solve(&b).unwrap();
            let berr = a_disc.backward_error(&x, &b);
            assert!(
                berr <= GOLD_TOL,
                "disconnected_50comp/{btf:?}: berr={berr:.3e}"
            );
        }
    }

    // 3G. Explicit stored zeros (including 0.0 on diagonals where off-diag provides full matching!)
    {
        let n = 64;
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            // Explicit zero on diagonal!
            trip.push(j, j, 0.0);
            // Nonzero shifted cycle
            trip.push((j + 3) % n, j, 4.0 + 0.05 * (j as f64));
            trip.push((j + 4) % n, j, -0.8);
            // Extra explicit stored zero off-diagonal
            trip.push((j + 11) % n, j, 0.0);
        }
        let a_expl_zero = trip.to_csc().unwrap();
        let (_, b) = make_rhs(&a_expl_zero, 1.1);
        for btf in [BtfMode::Auto, BtfMode::Force, BtfMode::Off] {
            let opts = LuOptions {
                btf,
                num_threads: 4,
                ..LuOptions::default()
            };
            let mut s = LuSolver::analyze_and_factor(&a_expl_zero, opts)
                .unwrap_or_else(|e| panic!("explicit_zeros/{btf:?} failed: {e}"));
            let x = s.solve(&b).unwrap();
            let berr = a_expl_zero.backward_error(&x, &b);
            assert!(berr <= GOLD_TOL, "explicit_zeros/{btf:?}: berr={berr:.3e}");
        }
    }

    // 3H. Unsorted & duplicate CSC inputs (Rust API + C-ABI with ValueMap::Permute & Accumulate)
    {
        // Unsorted rows in col 0: [2, 0] and duplicate row 1 in col 1: [1, 1, 0]
        let cp = vec![0usize, 2, 5, 7];
        let ri = vec![2usize, 0, 1, 1, 0, 2, 1];
        let vals = vec![1.0, 5.0, 2.0, 3.0, -1.0, 6.0, -0.5];

        // Strict CscMatrix::new MUST reject unsorted/duplicate
        assert!(matches!(
            CscMatrix::new(3, 3, cp.clone(), ri.clone(), vals.clone()),
            Err(LuError::InvalidMatrix(_))
        ));

        // CscMatrix::from_csc_unsorted MUST canonicalize & sum duplicates cleanly
        let canon = CscMatrix::from_csc_unsorted(3, 3, &cp, &ri, &vals).unwrap();
        let mut s = LuSolver::analyze_and_factor(&canon, LuOptions::default()).unwrap();
        let (_, b) = make_rhs(&canon, 0.2);
        let x = s.solve(&b).unwrap();
        assert!(canon.backward_error(&x, &b) <= 1e-14);

        // C-ABI analyze + factor + refactor with unsorted & duplicate rows
        let cp32: Vec<i32> = cp.iter().map(|&v| v as i32).collect();
        let ri32: Vec<i32> = ri.iter().map(|&v| v as i32).collect();
        let mut h: *mut NativeLuHandle = ptr::null_mut();
        unsafe {
            assert_eq!(
                native_lu_analyze(
                    3,
                    vals.len() as i32,
                    cp32.as_ptr(),
                    ri32.as_ptr(),
                    vals.as_ptr(),
                    ptr::null(),
                    &mut h,
                ),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, vals.as_ptr()), NATIVE_LU_OK);
            let mut xc = vec![0.0; 3];
            assert_eq!(native_lu_solve(h, b.as_ptr(), xc.as_mut_ptr()), NATIVE_LU_OK);
            assert!(canon.backward_error(&xc, &b) <= 1e-14);

            // Refactor with updated raw duplicate values
            let vals2 = vec![1.5, 6.0, 2.5, 4.0, -0.8, 7.0, -0.2];
            let canon2 = CscMatrix::from_csc_unsorted(3, 3, &cp, &ri, &vals2).unwrap();
            let (_, b2) = make_rhs(&canon2, 0.5);
            assert_eq!(native_lu_refactor(h, vals2.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_solve(h, b2.as_ptr(), xc.as_mut_ptr()), NATIVE_LU_OK);
            assert!(canon2.backward_error(&xc, &b2) <= 1e-14);
            native_lu_free(h);
        }
    }

    // 3I. NaN and +/-Inf in A and in b (Rust API + C-ABI)
    {
        let good = build_unsym_grid(6, 6, 0.0);
        let n = good.n_cols;

        // Non-finite A rejected at construction, factor_values, refactor_values, and C-ABI
        for &bad_v in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_vals = good.values.clone();
            let mid = bad_vals.len() / 2;
            bad_vals[mid] = bad_v;
            assert!(matches!(
                CscMatrix::new(n, n, good.col_ptr.clone(), good.row_idx.clone(), bad_vals.clone()),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                CscMatrix::from_csc_unsorted(n, n, &good.col_ptr, &good.row_idx, &bad_vals),
                Err(LuError::InvalidMatrix(_))
            ));

            let mut solver = LuSolver::analyze_and_factor(&good, LuOptions::default()).unwrap();
            assert!(matches!(
                solver.factor_values(&bad_vals),
                Err(LuError::InvalidMatrix(_))
            ));
            assert!(matches!(
                solver.refactor_values(&bad_vals),
                Err(LuError::InvalidMatrix(_))
            ));

            // C-ABI non-finite A
            let (cp32, ri32) = csc_to_i32(&good);
            let mut h: *mut NativeLuHandle = ptr::null_mut();
            assert_eq!(
                unsafe {
                    native_lu_analyze(
                        n as i32,
                        bad_vals.len() as i32,
                        cp32.as_ptr(),
                        ri32.as_ptr(),
                        bad_vals.as_ptr(),
                        ptr::null(),
                        &mut h,
                    )
                },
                NATIVE_LU_ERR_INVALID_ARGS
            );
            assert!(h.is_null());

            // Non-finite b in Rust LuSolver (solve, solve_in_place, solve_transpose, solve_multi_rhs)
            let (_, mut b_bad) = make_rhs(&good, 0.0);
            b_bad[n / 2] = bad_v;

            for (label, opts) in [
                ("default", LuOptions::default()),
                (
                    "ir0",
                    LuOptions {
                        ir_max_iters: 0,
                        ..LuOptions::default()
                    },
                ),
                (
                    "fp32ir",
                    LuOptions {
                        btf: BtfMode::Off,
                        precision: PrecisionMode::Fp32Ir,
                        ..LuOptions::default()
                    },
                ),
            ] {
                let mut s = LuSolver::analyze_and_factor(&good, opts).unwrap();
                if let Ok(x) = s.solve(&b_bad) {
                    defects.push(format!(
                        "NONFINITE_RHS_ACCEPTED: LuSolver::solve({label}, bad_v={bad_v}) returned Ok(len={}, has_nonfinite={})",
                        x.len(),
                        x.iter().any(|v| !v.is_finite())
                    ));
                }
                let mut b_ip = b_bad.clone();
                if s.solve_in_place(&mut b_ip).is_ok() {
                    defects.push(format!(
                        "NONFINITE_RHS_ACCEPTED: LuSolver::solve_in_place({label}, bad_v={bad_v}) returned Ok"
                    ));
                }
                if s.solve_transpose(&b_bad).is_ok() {
                    defects.push(format!(
                        "NONFINITE_RHS_ACCEPTED: LuSolver::solve_transpose({label}, bad_v={bad_v}) returned Ok"
                    ));
                }
                let mut big_b = vec![1.0; n * 3];
                big_b[n + 2] = bad_v;
                if s.solve_multi_rhs(&big_b, 3).is_ok() {
                    defects.push(format!(
                        "NONFINITE_RHS_ACCEPTED: LuSolver::solve_multi_rhs({label}, bad_v={bad_v}) returned Ok"
                    ));
                }
            }

            // Non-finite b in C-ABI (MUST return NATIVE_LU_ERR_INVALID_ARGS)
            let mut hc: *mut NativeLuHandle = ptr::null_mut();
            unsafe {
                assert_eq!(
                    native_lu_analyze(
                        n as i32,
                        good.nnz() as i32,
                        cp32.as_ptr(),
                        ri32.as_ptr(),
                        good.values.as_ptr(),
                        ptr::null(),
                        &mut hc
                    ),
                    NATIVE_LU_OK
                );
                assert_eq!(native_lu_factor(hc, good.values.as_ptr()), NATIVE_LU_OK);
                let mut x_out = vec![0.0; n];
                assert_eq!(
                    native_lu_solve(hc, b_bad.as_ptr(), x_out.as_mut_ptr()),
                    NATIVE_LU_ERR_INVALID_ARGS
                );
                assert_eq!(
                    native_lu_solve_transpose(hc, b_bad.as_ptr(), x_out.as_mut_ptr()),
                    NATIVE_LU_ERR_INVALID_ARGS
                );
                let mut big_b = vec![1.0; n * 2];
                let mut big_x = vec![0.0; n * 2];
                big_b[n + 1] = bad_v;
                assert_eq!(
                    native_lu_solve_multi(hc, 2, big_b.as_ptr(), big_x.as_mut_ptr()),
                    NATIVE_LU_ERR_INVALID_ARGS
                );
                native_lu_free(hc);
            }
        }
    }

    if !defects.is_empty() {
        panic!(
            "Gate 3 Pathological Shapes / Bad Input defects found ({}):\n  {}",
            defects.len(),
            defects.join("\n  ")
        );
    }
}

// =============================================================================
// GATE 4: Concurrent C-ABI (16 Threads x 200+ Cycles) & Memory Leak Stress (1,000+ Cycles)
// =============================================================================

#[test]
fn gate4_concurrent_c_abi_16_threads_and_rss_leak_stress() {
    // Part A: 16 OS threads x 200 cycles = 3,200 concurrent full C-ABI lifecycles
    let base_grids: Vec<Arc<CscMatrix>> = vec![
        Arc::new(build_unsym_grid(8, 8, 0.0)),
        Arc::new(build_unsym_grid(9, 9, 0.2)),
        Arc::new(build_unsym_grid(10, 10, 0.5)),
        Arc::new(build_unsym_grid(12, 12, 0.1)),
    ];
    let completed = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::with_capacity(16);

    for tid in 0..16usize {
        let grids = base_grids.clone();
        let done_counter = completed.clone();
        joins.push(thread::spawn(move || {
            let a = &grids[tid % grids.len()];
            let n = a.n_cols;
            let (cp32, ri32) = csc_to_i32(a);
            let (cp64, ri64) = csc_to_i64(a);
            let (_, b_base) = make_rhs(a, tid as f64 * 0.1);
            let (_, bt_base) = make_rhs_t(a, tid as f64 * 0.17);
            let mut x = vec![0.0; n];
            let mut xt = vec![0.0; n];
            let mut multi_b = vec![0.0; n * 4];
            let mut multi_x = vec![0.0; n * 4];
            for r in 0..4 {
                let (_, br) = make_rhs(a, (tid * 4 + r) as f64 * 0.05);
                multi_b[r * n..(r + 1) * n].copy_from_slice(&br);
            }

            let mut cur_vals = a.values.clone();
            let mut a_mut = (**a).clone();

            for cycle in 0..200usize {
                unsafe {
                let mut opts = NativeLuOptions::default();
                assert_eq!(native_lu_default_options(&mut opts), NATIVE_LU_OK);
                opts.num_threads = 1; // keep 16 concurrent OS threads cleanly scheduled
                opts.precision = if (tid + cycle) % 5 == 0 {
                    NATIVE_LU_PRECISION_FP32_IR
                } else {
                    NATIVE_LU_PRECISION_FP64
                };
                opts.btf = match (tid + cycle) % 3 {
                    0 => NATIVE_LU_BTF_AUTO,
                    1 => NATIVE_LU_BTF_OFF,
                    _ => NATIVE_LU_BTF_FORCE,
                };

                let mut h: *mut NativeLuHandle = ptr::null_mut();
                let rc = if cycle % 2 == 0 {
                    native_lu_analyze(
                        n as i32,
                        a.nnz() as i32,
                        cp32.as_ptr(),
                        ri32.as_ptr(),
                        a.values.as_ptr(),
                        &opts,
                        &mut h,
                    )
                } else {
                    native_lu_analyze_i64(
                        n as i64,
                        a.nnz() as i64,
                        cp64.as_ptr(),
                        ri64.as_ptr(),
                        a.values.as_ptr(),
                        &opts,
                        &mut h,
                    )
                };
                assert_eq!(rc, NATIVE_LU_OK, "tid={tid} cycle={cycle}: analyze rc={rc}");
                assert!(!h.is_null());

                // Interleaved error path check every 25 cycles: solve before factor + NaN RHS + NULL
                if cycle % 25 == 0 {
                    assert_eq!(
                        native_lu_solve(h, b_base.as_ptr(), x.as_mut_ptr()),
                        NATIVE_LU_ERR_NOT_FACTORED
                    );
                    let err = CStr::from_ptr(native_lu_last_error()).to_str().unwrap();
                    assert!(!err.is_empty());
                    assert_eq!(
                        native_lu_factor(ptr::null_mut(), a.values.as_ptr()),
                        NATIVE_LU_ERR_INVALID_ARGS
                    );
                }

                let rc_f = native_lu_factor(h, a.values.as_ptr());
                assert_ne!(rc_f, NATIVE_LU_ERR_PANIC);
                assert_eq!(rc_f, NATIVE_LU_OK, "tid={tid} cycle={cycle}: factor rc={rc_f}");

                // Forward solve (aliased on odd cycles)
                if cycle % 2 == 1 {
                    x.copy_from_slice(&b_base);
                    assert_eq!(native_lu_solve(h, x.as_ptr(), x.as_mut_ptr()), NATIVE_LU_OK);
                } else {
                    assert_eq!(native_lu_solve(h, b_base.as_ptr(), x.as_mut_ptr()), NATIVE_LU_OK);
                }
                let berr = a.backward_error(&x, &b_base);
                assert!(berr <= GOLD_TOL, "tid={tid} cycle={cycle}: solve berr={berr:.3e}");

                // Transpose solve
                assert_eq!(
                    native_lu_solve_transpose(h, bt_base.as_ptr(), xt.as_mut_ptr()),
                    NATIVE_LU_OK
                );
                let berr_t = berr_transpose(a, &xt, &bt_base);
                assert!(
                    berr_t <= GOLD_TOL,
                    "tid={tid} cycle={cycle}: transpose berr={berr_t:.3e}"
                );

                // Multi-RHS solve (every 4th cycle)
                if cycle % 4 == 0 {
                    assert_eq!(
                        native_lu_solve_multi(h, 4, multi_b.as_ptr(), multi_x.as_mut_ptr()),
                        NATIVE_LU_OK
                    );
                    for r in 0..4 {
                        let br = &multi_b[r * n..(r + 1) * n];
                        let xr = &multi_x[r * n..(r + 1) * n];
                        let berr_r = a.backward_error(xr, br);
                        assert!(
                            berr_r <= GOLD_TOL,
                            "tid={tid} cycle={cycle} rhs={r}: multi berr={berr_r:.3e}"
                        );
                    }
                }

                // Refactor with mutated values
                let scale = 1.0 + 0.05 * ((cycle % 11) as f64 + 1.0);
                for (k, &v) in a.values.iter().enumerate() {
                    cur_vals[k] = v * scale;
                }
                a_mut.values.copy_from_slice(&cur_vals);
                assert_eq!(native_lu_refactor(h, cur_vals.as_ptr()), NATIVE_LU_OK);
                let mut b_ref = b_base.clone();
                for v in &mut b_ref {
                    *v *= scale;
                }
                assert_eq!(native_lu_solve_in_place(h, b_ref.as_mut_ptr()), NATIVE_LU_OK);
                let berr_ref = a_mut.backward_error(&b_ref, &b_base.iter().map(|v| v * scale).collect::<Vec<_>>());
                assert!(
                    berr_ref <= GOLD_TOL,
                    "tid={tid} cycle={cycle}: refactor berr={berr_ref:.3e}"
                );

                // NaN RHS rejection on live handle (must not corrupt handle)
                if cycle % 40 == 0 {
                    let mut b_nan = b_base.clone();
                    b_nan[0] = f64::NAN;
                    assert_eq!(
                        native_lu_solve(h, b_nan.as_ptr(), x.as_mut_ptr()),
                        NATIVE_LU_ERR_INVALID_ARGS
                    );
                }

                let mut st = NativeLuStats::default();
                assert_eq!(native_lu_stats(h, &mut st), NATIVE_LU_OK);
                assert_eq!(st.n, n as i64);

                native_lu_free(h);
                native_lu_free(ptr::null_mut());
                done_counter.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }

    for j in joins {
        j.join().expect("concurrent C-ABI worker thread panicked");
    }
    assert_eq!(completed.load(Ordering::Relaxed), 16 * 200);

    // Part B: 1,000-cycle RSS / PrivateUsage memory leak check across Multifrontal, BTF, and FP32-IR
    let a_leak = build_unsym_grid(20, 20, 0.0); // n = 400, nnz = 1,920
    let n = a_leak.n_cols;
    let (cp32, ri32) = csc_to_i32(&a_leak);
    let (_, b_leak) = make_rhs(&a_leak, 0.0);
    let mut x_leak = vec![0.0; n];

    let mut rss_after_warmup = (0usize, 0usize);
    let mut rss_mid = (0usize, 0usize);

    for iter in 0..1000usize {
        unsafe {
            let mut opts = NativeLuOptions::default();
            assert_eq!(native_lu_default_options(&mut opts), NATIVE_LU_OK);
            opts.num_threads = 2;
            opts.precision = if iter % 3 == 0 {
                NATIVE_LU_PRECISION_FP32_IR
            } else {
                NATIVE_LU_PRECISION_FP64
            };
            opts.btf = if iter % 3 == 1 {
                NATIVE_LU_BTF_FORCE
            } else {
                NATIVE_LU_BTF_OFF
            };

            let mut h: *mut NativeLuHandle = ptr::null_mut();
            assert_eq!(
                native_lu_analyze(
                    n as i32,
                    a_leak.nnz() as i32,
                    cp32.as_ptr(),
                    ri32.as_ptr(),
                    a_leak.values.as_ptr(),
                    &opts,
                    &mut h,
                ),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, a_leak.values.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_refactor(h, a_leak.values.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_solve(h, b_leak.as_ptr(), x_leak.as_mut_ptr()), NATIVE_LU_OK);
            assert!(a_leak.backward_error(&x_leak, &b_leak) <= GOLD_TOL);
            native_lu_free(h);
        }

        if iter == 99 {
            rss_after_warmup = process_memory_bytes();
        } else if iter == 499 {
            rss_mid = process_memory_bytes();
        }
    }
    let rss_end = process_memory_bytes();

    let ws_delta_mb = (rss_end.0 as isize - rss_after_warmup.0 as isize) as f64 / (1024.0 * 1024.0);
    let priv_delta_mb =
        (rss_end.1 as isize - rss_after_warmup.1 as isize) as f64 / (1024.0 * 1024.0);
    println!(
        "RSS_LEAK_AUDIT (n=400, 1000 cycles): warmup100=(WS {:.2} MB, Priv {:.2} MB), mid500=(WS {:.2} MB, Priv {:.2} MB), end1000=(WS {:.2} MB, Priv {:.2} MB), delta900=(WS {:+.2} MB, Priv {:+.2} MB)",
        rss_after_warmup.0 as f64 / (1024.0 * 1024.0),
        rss_after_warmup.1 as f64 / (1024.0 * 1024.0),
        rss_mid.0 as f64 / (1024.0 * 1024.0),
        rss_mid.1 as f64 / (1024.0 * 1024.0),
        rss_end.0 as f64 / (1024.0 * 1024.0),
        rss_end.1 as f64 / (1024.0 * 1024.0),
        ws_delta_mb,
        priv_delta_mb,
    );
    assert!(
        priv_delta_mb < 16.0 && ws_delta_mb < 24.0,
        "Memory leak suspected over 900 analyze/factor/free cycles: WS delta = {ws_delta_mb:+.2} MB, PrivateUsage delta = {priv_delta_mb:+.2} MB"
    );
}

// =============================================================================
// GATE 5: 10-Step Adversarial Refactor Mutation Test
// =============================================================================

#[test]
fn gate5_refactor_mutation_adversarial_10_steps() {
    let base = build_unsym_grid(14, 14, 0.0); // n = 196
    let n = base.n_cols;
    let mut defects: Vec<String> = Vec::new();

    let configs: Vec<(&str, LuOptions)> = vec![
        (
            "mf_4t_strict",
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 4,
                small_pivot_tol: 0.0,
                ..LuOptions::default()
            },
        ),
        (
            "mf_4t_default",
            LuOptions {
                btf: BtfMode::Off,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "btf_4t_strict",
            LuOptions {
                btf: BtfMode::Force,
                num_threads: 4,
                small_pivot_tol: 0.0,
                ..LuOptions::default()
            },
        ),
        (
            "btf_4t_default",
            LuOptions {
                btf: BtfMode::Force,
                num_threads: 4,
                ..LuOptions::default()
            },
        ),
        (
            "fp32ir_4t",
            LuOptions {
                btf: BtfMode::Off,
                precision: PrecisionMode::Fp32Ir,
                num_threads: 4,
                ir_max_iters: 10,
                ..LuOptions::default()
            },
        ),
    ];

    for (cname, opts) in &configs {
        let mut solver = LuSolver::analyze_and_factor(&base, opts.clone())
            .unwrap_or_else(|e| panic!("{cname}: initial factor failed: {e}"));
        let (_, b0) = make_rhs(&base, 0.0);
        let x0 = solver.solve(&b0).unwrap();
        assert!(base.backward_error(&x0, &b0) <= GOLD_TOL);

        let mut cur = base.clone();
        for step in 1..=10usize {
            match step {
                1 => {
                    // Step 1: Smooth 5% perturbation
                    for (k, v) in cur.values.iter_mut().enumerate() {
                        *v *= 1.0 + 0.05 * ((k as f64) * 0.2).sin();
                    }
                }
                2 => {
                    // Step 2: Global sign flip (-A)
                    for v in &mut cur.values {
                        *v = -(*v);
                    }
                }
                3 => {
                    // Step 3: Zeroed old pivots (every 4th interior diagonal set to exact 0.0)
                    cur = base.clone();
                    for j in 0..n {
                        if j % 4 == 2 && j > 14 && j + 14 < n {
                            for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                                if cur.row_idx[k] == j {
                                    cur.values[k] = 0.0;
                                } else {
                                    cur.values[k] *= 3.0;
                                }
                            }
                        }
                    }
                }
                4 => {
                    // Step 4: 1e6 upward scale jump
                    cur = base.clone();
                    for v in &mut cur.values {
                        *v *= 1e6;
                    }
                }
                5 => {
                    // Step 5: 1e-6 downward scale jump (1e12 swing from step 4)
                    cur = base.clone();
                    for v in &mut cur.values {
                        *v *= 1e-6;
                    }
                }
                6 => {
                    // Step 6: Per-column alternating 1e-6 .. 1e6 scale jumps
                    cur = base.clone();
                    for j in 0..n {
                        let s = if j % 2 == 0 { 1e6 } else { 1e-6 };
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            cur.values[k] *= s;
                        }
                    }
                }
                7 => {
                    // Step 7: Extreme sign-flip + off-diagonal dominance
                    cur = base.clone();
                    for j in 0..n {
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            if cur.row_idx[k] == j {
                                cur.values[k] = if j % 2 == 0 { -0.25 } else { 0.35 };
                            } else {
                                cur.values[k] *= -4.0;
                            }
                        }
                    }
                }
                8 => {
                    // Step 8: Pattern-preserving rank drop (zero out entire column 17's values!)
                    cur = base.clone();
                    for k in cur.col_ptr[17]..cur.col_ptr[18] {
                        cur.values[k] = 0.0;
                    }
                    let res = solver.refactor_values(&cur.values);
                    match res {
                        Err(LuError::Singular(_))
                        | Err(LuError::StructurallySingular { .. })
                        | Err(LuError::NumericalBreakdown(_)) => {}
                        Ok(()) => {
                            let mut b_inc = vec![0.0; n];
                            b_inc[17] = 1.0;
                            let detail = match solver.solve(&b_inc) {
                                Ok(x) => format!(
                                    "silently returned Ok, berr={:.3e}, tiny_pivots={}",
                                    cur.backward_error(&x, &b_inc),
                                    solver.stats().tiny_pivots
                                ),
                                Err(e) => format!("refactor Ok, solve Err({e:?})"),
                            };
                            defects.push(format!(
                                "REFACTOR_RANK_DROP_NOT_REJECTED: {cname}/step8 -> {detail}"
                            ));
                        }
                        Err(e) => {
                            defects.push(format!(
                                "REFACTOR_RANK_DROP_WRONG_ERR: {cname}/step8 -> {e:?}"
                            ));
                        }
                    }
                    continue;
                }
                9 => {
                    // Step 9: Recovery after rank-drop error! Restore nonsingular values and refactor/factor.
                    cur = base.clone();
                    for (k, v) in cur.values.iter_mut().enumerate() {
                        *v *= 1.2 + 0.1 * ((k % 5) as f64);
                    }
                }
                _ => {
                    // Step 10: Final nonsingular mutation + transpose + multi-RHS check
                    cur = base.clone();
                    for j in 0..n {
                        for k in cur.col_ptr[j]..cur.col_ptr[j + 1] {
                            cur.values[k] *= if cur.row_idx[k] == j { 2.5 } else { -0.6 };
                        }
                    }
                }
            }

            let res = solver.refactor_values(&cur.values);
            if let Err(e) = res {
                defects.push(format!(
                    "REFACTOR_STEP_FAILED: {cname}/step{step} -> {e:?}"
                ));
                continue;
            }
            let (_, b) = make_rhs(&cur, step as f64 * 0.3);
            let x = match solver.solve(&b) {
                Ok(v) => v,
                Err(e) => {
                    defects.push(format!(
                        "REFACTOR_SOLVE_FAILED: {cname}/step{step} -> {e:?}"
                    ));
                    continue;
                }
            };
            let berr = cur.backward_error(&x, &b);
            if !berr.is_finite() || berr > GOLD_TOL {
                defects.push(format!(
                    "REFACTOR_ACCURACY_FAIL: {cname}/step{step} berr={berr:.3e} > {GOLD_TOL:.1e}"
                ));
            }

            if step == 10 {
                let (_, bt) = make_rhs_t(&cur, 1.9);
                let xt = solver.solve_transpose(&bt).unwrap();
                let berr_t = berr_transpose(&cur, &xt, &bt);
                if !berr_t.is_finite() || berr_t > GOLD_TOL {
                    defects.push(format!(
                        "REFACTOR_TRANSPOSE_FAIL: {cname}/step10 berr_t={berr_t:.3e}"
                    ));
                }
            }
        }
    }

    if !defects.is_empty() {
        panic!(
            "Gate 5 Refactor Mutation defects found ({}):\n  {}",
            defects.len(),
            defects.join("\n  ")
        );
    }
}

/// Gate 6: Regression for delayed-pivot bloat guard (`effective_pivot_tol` must never drop to 0.0
/// unguarded under `num_child_delayed >= 256` with `scaling=Ruiz/None, btf=Off, ir_max_iters=5`)
/// and IR convergence guard (`solve` / `solve_transpose` / `solve_multi_rhs` must never silently
/// return `Ok` when final backward error exceeds `ir_tol.max(1e-4)` or is non-finite).
#[test]
fn gate6_delayed_pivot_floor_and_ir_divergence_guard() {
    struct LocalRng(u64);
    impl LocalRng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn f(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn u(&mut self, k: usize) -> usize {
            ((self.next() >> 8) % k as u64) as usize
        }
        fn s(&mut self) -> f64 {
            self.f() * 2.0 - 1.0
        }
        fn perm(&mut self, n: usize) -> Vec<usize> {
            let mut p: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = self.u(i + 1);
                p.swap(i, j);
            }
            p
        }
    }

    // Build a 3D convection-diffusion grid + 800 bordered columns with random row/col permutation
    // (n = 1080), which triggers >900 delayed pivots under scaling=Ruiz/None + btf=Off.
    let mut rng = LocalRng(0xBAD1_2026_1227_0001);
    let (nx, ny, nz) = (7usize, 8usize, 5usize);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    let id = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = id(x, y, z);
                let mut d = 0.1;
                let mut nb = Vec::new();
                if x > 0 {
                    nb.push((id(x - 1, y, z), -1.0 - 0.8 * rng.f()));
                }
                if x + 1 < nx {
                    nb.push((id(x + 1, y, z), -1.0 + 0.8 * rng.f()));
                }
                if y > 0 {
                    nb.push((id(x, y - 1, z), -1.0 - 0.8 * rng.f()));
                }
                if y + 1 < ny {
                    nb.push((id(x, y + 1, z), -1.0 + 0.8 * rng.f()));
                }
                if z > 0 {
                    nb.push((id(x, y, z - 1), -1.0));
                }
                if z + 1 < nz {
                    nb.push((id(x, y, z + 1), -1.0));
                }
                for (j, v) in nb {
                    rows.push(i);
                    cols.push(j);
                    vals.push(v);
                    d += v.abs();
                }
                rows.push(i);
                cols.push(i);
                vals.push(d * (0.6 + 0.8 * rng.f()));
            }
        }
    }
    let mut n = nx * ny * nz;
    for _ in 0..800 {
        rows.push(n);
        cols.push(n);
        vals.push(1.0 + rng.f());
        for _ in 0..3 {
            rows.push(rng.u(n));
            cols.push(n);
            vals.push(rng.s());
            if rng.u(4) == 0 {
                rows.push(n);
                cols.push(rng.u(n));
                vals.push(0.3 * rng.s());
            }
        }
        n += 1;
    }
    let p = rng.perm(n);
    let q = rng.perm(n);
    for r in &mut rows {
        *r = p[*r];
    }
    for c in &mut cols {
        *c = q[*c];
    }
    let a = CscMatrix::from_triplets(n, n, &rows, &cols, &vals).unwrap();
    let (_, b) = make_rhs(&a, 0.7);
    let (_, bt) = make_rhs_t(&a, 1.3);
    let mut b_multi = Vec::with_capacity(3 * n);
    b_multi.extend_from_slice(&b);
    b_multi.extend(b.iter().map(|v| 2.0 * v));
    b_multi.extend(b.iter().map(|v| -0.5 * v));

    for scaling in [ScalingMode::Ruiz, ScalingMode::None] {
        for ir_max_iters in [5usize, 0usize] {
            let opts = LuOptions {
                num_threads: 1,
                scaling,
                btf: BtfMode::Off,
                ir_max_iters,
                ..LuOptions::default()
            };
            let mut solver = LuSolver::analyze_and_factor(&a, opts)
                .unwrap_or_else(|e| panic!("factor failed ({scaling:?}, ir={ir_max_iters}): {e:?}"));
            assert!(
                solver.stats().delayed_pivots >= 256,
                "expected high delayed_pivots (>=256) to exercise bloat guard, got {}",
                solver.stats().delayed_pivots
            );

            let x = solver
                .solve(&b)
                .unwrap_or_else(|e| panic!("solve failed ({scaling:?}, ir={ir_max_iters}): {e:?}"));
            let berr = a.backward_error(&x, &b);
            assert!(
                berr <= GOLD_TOL,
                "normal solve ({scaling:?}, ir={ir_max_iters}): berr={berr:.3e} > {GOLD_TOL:.1e}"
            );

            let xt = solver
                .solve_transpose(&bt)
                .unwrap_or_else(|e| panic!("transpose failed ({scaling:?}, ir={ir_max_iters}): {e:?}"));
            let berr_t = berr_transpose(&a, &xt, &bt);
            assert!(
                berr_t <= GOLD_TOL,
                "transpose solve ({scaling:?}, ir={ir_max_iters}): berr_t={berr_t:.3e} > {GOLD_TOL:.1e}"
            );

            let xm = solver
                .solve_multi_rhs(&b_multi, 3)
                .unwrap_or_else(|e| panic!("multi_rhs failed ({scaling:?}, ir={ir_max_iters}): {e:?}"));
            for col in 0..3 {
                let bc = &b_multi[col * n..(col + 1) * n];
                let xc = &xm[col * n..(col + 1) * n];
                let bm = a.backward_error(xc, bc);
                assert!(
                    bm <= GOLD_TOL,
                    "multi_rhs col {col} ({scaling:?}, ir={ir_max_iters}): berr={bm:.3e} > {GOLD_TOL:.1e}"
                );
            }
        }
    }

    // Verify IR divergence guard: an inconsistent RHS on an explicitly perturbed singular matrix
    // (`small_pivot_tol > 0.0`) cannot achieve `berr <= 1e-4`, so `solve`, `solve_transpose`, and
    // `solve_multi_rhs` must return `Err(LuError::NumericalBreakdown(_))` when IR is enabled.
    let mut sing = TripletMatrix::new(8, 8);
    for i in 0..8 {
        sing.push(i, i, 2.0);
        if i + 1 < 8 {
            sing.push(i, i + 1, 0.5);
        }
    }
    // Overwrite row 1 to equal row 0 (rank 7/8).
    let mut s_rows = Vec::new();
    let mut s_cols = Vec::new();
    let mut s_vals = Vec::new();
    let base_s = sing.to_csc().unwrap();
    for j in 0..8 {
        for k in base_s.col_ptr[j]..base_s.col_ptr[j + 1] {
            let r = base_s.row_idx[k];
            if r != 1 {
                s_rows.push(r);
                s_cols.push(j);
                s_vals.push(base_s.values[k]);
                if r == 0 {
                    s_rows.push(1);
                    s_cols.push(j);
                    s_vals.push(base_s.values[k]);
                }
            }
        }
    }
    let a_sing = CscMatrix::from_triplets(8, 8, &s_rows, &s_cols, &s_vals).unwrap();
    let opts_guard = LuOptions {
        num_threads: 1,
        btf: BtfMode::Off,
        scaling: ScalingMode::None,
        small_pivot_tol: 0.5,
        ir_max_iters: 5,
        use_gmres_ir: true,
        ..LuOptions::default()
    };
    let mut sg = LuSolver::analyze_and_factor(&a_sing, opts_guard.clone()).unwrap();
    // Inconsistent RHS: row 0 == row 1 in A, but b[0] = 1.0 != b[1] = -1.0
    let b_inc = [1.0, -1.0, 0.5, -0.5, 1.0, 0.2, -0.3, 0.7];
    assert!(
        matches!(sg.solve(&b_inc), Err(LuError::NumericalBreakdown(_))),
        "solve must return Err(NumericalBreakdown) when IR cannot converge"
    );
    let mut b_inc_multi = Vec::with_capacity(16);
    b_inc_multi.extend_from_slice(&b_inc);
    b_inc_multi.extend_from_slice(&b_inc);
    assert!(
        matches!(
            sg.solve_multi_rhs(&b_inc_multi, 2),
            Err(LuError::NumericalBreakdown(_))
        ),
        "solve_multi_rhs must return Err(NumericalBreakdown) when IR cannot converge"
    );
    // Transpose inconsistent RHS: build A^T so col 0 == col 1 -> (A^T)^T has row 0 == row 1
    let a_sing_t = CscMatrix::from_triplets(8, 8, &s_cols, &s_rows, &s_vals).unwrap();
    let mut sg_t = LuSolver::analyze_and_factor(&a_sing_t, opts_guard).unwrap();
    assert!(
        matches!(
            sg_t.solve_transpose(&b_inc),
            Err(LuError::NumericalBreakdown(_))
        ),
        "solve_transpose must return Err(NumericalBreakdown) when IR cannot converge"
    );
}
