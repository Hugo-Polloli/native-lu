//! Changing-values refactorization example for `native-lu`.
//!
//! Demonstrates analyzing a nonsymmetric sparse matrix once, factoring and
//! solving `A x = b`, then updating the numerical values non-uniformly on the
//! same CSC sparsity pattern and calling `refactor_values()` without redoing
//! symbolic analysis. Asserts normwise backward error `<= 1e-12` at every step.

use native_lu::{CscMatrix, LuOptions, LuSolver};

fn build_system(grid: usize, step: usize) -> (CscMatrix, Vec<f64>) {
    let n = grid * grid;
    let mut rows = Vec::with_capacity(n * 5);
    let mut cols = Vec::with_capacity(n * 5);
    let mut vals = Vec::with_capacity(n * 5);

    // 2D nonsymmetric convection-diffusion Jacobian with spatially varying
    // coefficients that change non-uniformly across Newton-like steps.
    let adv_x = 1.5 + 0.65 * (step as f64);
    let adv_y = -0.9 + 0.45 * (step as f64);
    let react = 0.25 + 0.35 * ((step + 1) as f64);

    for j in 0..grid {
        for i in 0..grid {
            let col = j * grid + i;
            let local_mod = 1.0 + 0.15 * ((col as f64) * 0.13 + (step as f64) * 0.7).sin();

            // Diagonal entry
            rows.push(col);
            cols.push(col);
            vals.push((4.0 + react) * local_mod);

            // Asymmetric 4-neighbor stencil
            if i > 0 {
                rows.push(col - 1);
                cols.push(col);
                vals.push(-1.0 - 0.5 * adv_x * local_mod);
            }
            if i + 1 < grid {
                rows.push(col + 1);
                cols.push(col);
                vals.push(-1.0 + 0.5 * adv_x * local_mod);
            }
            if j > 0 {
                rows.push(col - grid);
                cols.push(col);
                vals.push(-1.0 - 0.5 * adv_y * local_mod);
            }
            if j + 1 < grid {
                rows.push(col + grid);
                cols.push(col);
                vals.push(-1.0 + 0.5 * adv_y * local_mod);
            }
        }
    }

    let mat = CscMatrix::from_triplets(n, n, &rows, &cols, &vals).expect("valid CSC");
    let x_true: Vec<f64> = (0..n)
        .map(|i| (0.7 * (i as f64) + 1.0 + 0.3 * (step as f64)).sin() + 0.5 * (0.2 * (i as f64)).cos())
        .collect();
    let mut b = vec![0.0; n];
    mat.spmv(&x_true, &mut b);
    (mat, b)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let grid = 32;
    let (a0, b0) = build_system(grid, 0);

    let mut solver = LuSolver::new(LuOptions::default());
    solver.analyze(&a0)?;
    solver.factor(&a0)?;

    let x0 = solver.solve(&b0)?;
    let berr0 = a0.backward_error(&x0, &b0);
    println!(
        "step 0 (initial factor): n={} nnz={} berr={:.3e}",
        a0.n_cols,
        a0.nnz(),
        berr0
    );
    assert!(
        berr0 <= 1e-12,
        "initial solve backward error {berr0:.3e} exceeded 1e-12"
    );

    // Refactor across 5 genuinely changing numerical matrices with identical CSC pattern.
    for step in 1..=5 {
        let (ak, bk) = build_system(grid, step);
        assert_eq!(a0.col_ptr, ak.col_ptr, "CSC col_ptr changed");
        assert_eq!(a0.row_idx, ak.row_idx, "CSC row_idx changed");
        assert_ne!(a0.values, ak.values, "numerical values did not change");

        solver.refactor_values(&ak.values)?;
        let xk = solver.solve(&bk)?;
        let berr = ak.backward_error(&xk, &bk);
        println!(
            "step {step} (refactor):       n={} nnz={} berr={:.3e}",
            ak.n_cols,
            ak.nnz(),
            berr
        );
        assert!(
            berr <= 1e-12,
            "step {step} refactored solve backward error {berr:.3e} exceeded 1e-12"
        );
    }

    println!("OK: initial solve and 5 changing-value refactors all achieved berr <= 1e-12.");
    Ok(())
}
