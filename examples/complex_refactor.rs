use native_lu::{C64, ComplexCscMatrix, ComplexLuSolver, LuOptions};
fn main() -> Result<(), native_lu::LuError> {
    let mut a = ComplexCscMatrix::new(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![
            C64::new(2., 1.),
            C64::new(-1., 0.),
            C64::new(0., 1.),
            C64::new(3., -1.),
        ],
    )?;
    let mut solver = ComplexLuSolver::analyze_and_factor(&a, LuOptions::default())?;
    let b = [C64::ONE, C64::new(0., 1.)];
    for omega in [1., 2., 4.] {
        a.values[0].im = omega;
        solver.refactor_values(&a.values)?;
        let x = solver.solve(&b)?;
        let err = a.backward_error(&x, &b);
        assert!(err < 1e-12);
        println!("omega={omega} x={x:?} eta={err:e}");
    }
    Ok(())
}
