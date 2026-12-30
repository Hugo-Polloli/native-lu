use native_lu::ffi::{
    NATIVE_LU_ERR_INVALID_ARGS, NATIVE_LU_ERR_NOT_FACTORED, NATIVE_LU_OK, NativeLuComplex64,
    NativeLuHandle, NativeLuOptions, NativeLuZHandle, native_lu_analyze, native_lu_backward,
    native_lu_default_options, native_lu_factor, native_lu_free, native_lu_solve,
    native_lu_z_analyze, native_lu_z_backward, native_lu_z_factor, native_lu_z_free,
    native_lu_z_solve,
};
use native_lu::{
    BtfMode, C64, ComplexCscMatrix, ComplexLuSolver, CscMatrix, LuOptions, LuSolver, PrecisionMode,
    ScalingMode, TripletMatrix,
};

fn real_loss_and_grad(x: &[f64]) -> (f64, Vec<f64>) {
    let mut loss = 0.0;
    let mut grad = Vec::with_capacity(x.len());
    for (i, &xi) in x.iter().enumerate() {
        let w = 0.8 + 0.11 * ((i % 7) as f64);
        let c = -0.35 + 0.17 * ((i % 5) as f64);
        loss += 0.5 * w * xi * xi + c * xi.sin();
        grad.push(w * xi + c * xi.cos());
    }
    (loss, grad)
}

// Real-valued loss L(x) = sum_i (w_i * |x_i|^2 + Re(conj(c_i) * x_i))
// Euclidean / PyTorch Wirtinger gradient: dL/d(Re x_i) + i * dL/d(Im x_i) = 2 * w_i * x_i + c_i
fn complex_loss_and_grad(x: &[C64]) -> (f64, Vec<C64>) {
    let mut loss = 0.0;
    let mut grad = Vec::with_capacity(x.len());
    for (i, &xi) in x.iter().enumerate() {
        let w = 0.65 + 0.13 * ((i % 5) as f64);
        let c = C64::new(-0.25 + 0.19 * ((i % 4) as f64), 0.3 - 0.14 * ((i % 3) as f64));
        loss += w * (xi.re * xi.re + xi.im * xi.im) + (c.conj() * xi).re;
        grad.push(xi * (2.0 * w) + c);
    }
    (loss, grad)
}

fn build_unsym_real(n: usize) -> CscMatrix {
    let mut t = TripletMatrix::with_capacity(n, n, 6 * n);
    for i in 0..n {
        t.push(i, i, if i % 3 == 0 { -3.5 } else { 4.2 } + 0.04 * i as f64);
        if i + 1 < n {
            t.push(i, i + 1, -1.4);
            t.push(i + 1, i, 0.55);
        }
        if i + 3 < n {
            t.push(i, i + 3, 0.31);
        }
        if i + 5 < n {
            t.push(i + 5, i, -0.27);
        }
    }
    // Include an explicit stored zero entry to verify gradient evaluation on the sparsity pattern.
    t.push(0, n - 1, 0.0);
    t.to_csc().unwrap()
}

fn build_btf_real(n: usize) -> CscMatrix {
    // Upper block-triangular matrix with 3 coupled blocks and off-diagonal coupling blocks
    let mut t = TripletMatrix::with_capacity(n, n, 6 * n);
    let b = n / 3;
    for blk in 0..3 {
        let lo = blk * b;
        let hi = if blk == 2 { n } else { (blk + 1) * b };
        for i in lo..hi {
            t.push(i, i, 3.2 - 0.2 * ((i % 4) as f64));
            if i + 1 < hi {
                t.push(i, i + 1, -0.9);
                t.push(i + 1, i, 0.45);
            }
            if i == lo && hi - lo > 2 {
                t.push(hi - 1, lo, 0.6);
            }
        }
        // Coupling to later block (keeps upper BTF structure)
        if blk < 2 {
            let next_lo = (blk + 1) * b;
            t.push(lo, next_lo, 0.75);
            t.push(hi - 1, next_lo + 1, -0.4);
        }
    }
    t.to_csc().unwrap()
}

fn check_real_lu_fd(a: &CscMatrix, b: &[f64], opts: LuOptions) -> (f64, f64) {
    let mut solver = LuSolver::analyze_and_factor(a, opts.clone()).unwrap();
    let x = solver.solve(b).unwrap();
    let (_, grad_x) = real_loss_and_grad(&x);
    let (grad_a, grad_b) = solver.backward(&x, &grad_x).unwrap();

    let eps = 5e-4;
    // Reference finite-difference oracle uses FP64 so FD perturbations don't inherit FP32-IR tol noise.
    let mut fd_opts = opts;
    fd_opts.precision = PrecisionMode::Fp64;
    let mut fd_solver = LuSolver::analyze_and_factor(a, fd_opts).unwrap();

    let scale_b = grad_b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let mut max_rel_b = 0.0_f64;
    let mut b_pert = b.to_vec();
    for i in 0..b.len() {
        let orig = b_pert[i];
        let mut eval = |delta: f64| -> f64 {
            b_pert[i] = orig + delta;
            real_loss_and_grad(&fd_solver.solve(&b_pert).unwrap()).0
        };
        let fd = (8.0 * (eval(eps) - eval(-eps)) - (eval(2.0 * eps) - eval(-2.0 * eps)))
            / (12.0 * eps);
        b_pert[i] = orig;
        let rel = (grad_b[i] - fd).abs() / fd.abs().max(grad_b[i].abs()).max(1e-2 * scale_b);
        assert!(
            rel < 1e-9,
            "grad_b[{i}] mismatch: analytic={} fd={fd} rel={rel:e}",
            grad_b[i]
        );
        max_rel_b = max_rel_b.max(rel);
    }

    let scale_a = grad_a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let mut max_rel_a = 0.0_f64;
    let mut vals_pert = a.values.clone();
    for p in 0..a.values.len() {
        let orig = vals_pert[p];
        let mut eval = |delta: f64| -> f64 {
            vals_pert[p] = orig + delta;
            fd_solver.refactor_values(&vals_pert).unwrap();
            real_loss_and_grad(&fd_solver.solve(b).unwrap()).0
        };
        let fd = (8.0 * (eval(eps) - eval(-eps)) - (eval(2.0 * eps) - eval(-2.0 * eps)))
            / (12.0 * eps);
        vals_pert[p] = orig;
        let rel = (grad_a[p] - fd).abs() / fd.abs().max(grad_a[p].abs()).max(1e-2 * scale_a);
        assert!(
            rel < 1e-9,
            "grad_a[{p}] mismatch: analytic={} fd={fd} rel={rel:e}",
            grad_a[p]
        );
        max_rel_a = max_rel_a.max(rel);
    }
    (max_rel_a, max_rel_b)
}

#[test]
fn real_lu_backward_finite_differences_all_modes() {
    let a_unsym = build_unsym_real(18);
    let b_unsym: Vec<f64> = (0..18).map(|i| (i as f64 * 0.63 + 0.1).cos()).collect();
    let a_btf = build_btf_real(18);
    let b_btf: Vec<f64> = (0..18).map(|i| (i as f64 * 0.41).sin() - 0.2).collect();

    let mut worst_a = 0.0_f64;
    let mut worst_b = 0.0_f64;
    for (mat, rhs) in [(&a_unsym, &b_unsym), (&a_btf, &b_btf)] {
        for btf in [BtfMode::Auto, BtfMode::Off] {
            for scaling in [ScalingMode::Auto, ScalingMode::None] {
                for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
                    let (ra, rb) = check_real_lu_fd(
                        mat,
                        rhs,
                        LuOptions {
                            btf,
                            scaling,
                            precision,
                            num_threads: 1,
                            ..Default::default()
                        },
                    );
                    worst_a = worst_a.max(ra);
                    worst_b = worst_b.max(rb);
                }
            }
        }
    }
    eprintln!("native-lu real backward FD: worst_rel_a={worst_a:e}, worst_rel_b={worst_b:e}");
}

#[test]
fn complex_lu_backward_finite_differences() {
    let n = 14;
    let eps = 1e-4;
    // Build a strongly unsymmetric complex matrix (neither symmetric nor Hermitian!)
    let mut cp = vec![0];
    let mut ri = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let v = if i == j {
                Some(C64::new(
                    if j % 2 == 0 { 3.4 } else { -2.9 },
                    0.5 - 0.12 * ((j % 4) as f64),
                ))
            } else if i + 1 == j {
                Some(C64::new(-0.8, 0.65))
            } else if i == j + 1 {
                Some(C64::new(0.45, 0.35))
            } else if i + 3 == j {
                Some(C64::new(0.2, -0.4))
            } else if i == j + 4 {
                Some(C64::new(-0.15, 0.25))
            } else {
                None
            };
            if let Some(z) = v {
                ri.push(i);
                vals.push(z);
            }
        }
        cp.push(ri.len());
    }
    let a = ComplexCscMatrix::new(n, n, cp, ri, vals).unwrap();
    let b: Vec<C64> = (0..n)
        .map(|i| C64::new((i as f64 * 0.7).cos(), (i as f64 * 1.1).sin()))
        .collect();

    let mut worst_a = 0.0_f64;
    let mut worst_b = 0.0_f64;
    for btf in [BtfMode::Auto, BtfMode::Off] {
        let opts = LuOptions {
            btf,
            num_threads: 1,
            ..Default::default()
        };
        let mut solver = ComplexLuSolver::analyze_and_factor(&a, opts.clone()).unwrap();
        let x = solver.solve(&b).unwrap();
        let (_, grad_x) = complex_loss_and_grad(&x);
        let (grad_a, grad_b) = solver.backward(&x, &grad_x).unwrap();

        let mut fd_solver = ComplexLuSolver::analyze_and_factor(&a, opts).unwrap();
        let scale_b = grad_b.iter().map(|v| v.norm()).fold(0.0_f64, f64::max).max(1.0);
        let mut b_pert = b.clone();
        for i in 0..n {
            let orig = b_pert[i];
            let mut eval = |delta: C64| -> f64 {
                b_pert[i] = orig + delta;
                complex_loss_and_grad(&fd_solver.solve(&b_pert).unwrap()).0
            };
            let fd_re = (8.0 * (eval(C64::new(eps, 0.0)) - eval(C64::new(-eps, 0.0)))
                - (eval(C64::new(2.0 * eps, 0.0)) - eval(C64::new(-2.0 * eps, 0.0))))
                / (12.0 * eps);
            let fd_im = (8.0 * (eval(C64::new(0.0, eps)) - eval(C64::new(0.0, -eps)))
                - (eval(C64::new(0.0, 2.0 * eps)) - eval(C64::new(0.0, -2.0 * eps))))
                / (12.0 * eps);
            b_pert[i] = orig;

            let fd = C64::new(fd_re, fd_im);
            let rel = (grad_b[i] - fd).norm() / fd.norm().max(grad_b[i].norm()).max(1e-2 * scale_b);
            assert!(
                rel < 1e-9,
                "complex grad_b[{i}] mismatch: analytic={:?} fd={fd:?} rel={rel:e}",
                grad_b[i]
            );
            worst_b = worst_b.max(rel);
        }

        let scale_a = grad_a.iter().map(|v| v.norm()).fold(0.0_f64, f64::max).max(1.0);
        let mut vals_pert = a.values.clone();
        for p in 0..a.values.len() {
            let orig = vals_pert[p];
            let mut eval = |delta: C64| -> f64 {
                vals_pert[p] = orig + delta;
                fd_solver.refactor_values(&vals_pert).unwrap();
                complex_loss_and_grad(&fd_solver.solve(&b).unwrap()).0
            };
            let fd_re = (8.0 * (eval(C64::new(eps, 0.0)) - eval(C64::new(-eps, 0.0)))
                - (eval(C64::new(2.0 * eps, 0.0)) - eval(C64::new(-2.0 * eps, 0.0))))
                / (12.0 * eps);
            let fd_im = (8.0 * (eval(C64::new(0.0, eps)) - eval(C64::new(0.0, -eps)))
                - (eval(C64::new(0.0, 2.0 * eps)) - eval(C64::new(0.0, -2.0 * eps))))
                / (12.0 * eps);
            vals_pert[p] = orig;

            let fd = C64::new(fd_re, fd_im);
            let rel = (grad_a[p] - fd).norm() / fd.norm().max(grad_a[p].norm()).max(1e-2 * scale_a);
            assert!(
                rel < 1e-9,
                "complex grad_a[{p}] mismatch: analytic={:?} fd={fd:?} rel={rel:e}",
                grad_a[p]
            );
            worst_a = worst_a.max(rel);
        }
    }
    eprintln!("native-lu complex backward FD: worst_rel_a={worst_a:e}, worst_rel_b={worst_b:e}");
}

#[test]
fn c_abi_backward_real_and_complex_with_unsorted_and_duplicate_csc() {
    // Raw unsorted CSC with duplicate entries to verify ValueMap::Accumulate reverse chain rule!
    let n = 3_i32;
    let cp = [0_i32, 3, 6, 8];
    let ri = [1_i32, 0, 1, 2, 0, 1, 2, 1]; // col 0 has unsorted & duplicate row 1!
    let raw_vals = [0.4_f64, 3.5, 0.35, -0.6, 0.8, -2.7, 4.1, 0.9];
    let b = [1.2_f64, -0.7, 0.5];
    let eps = 5e-6;

    unsafe {
        let mut opts = NativeLuOptions::default();
        assert_eq!(native_lu_default_options(&mut opts), NATIVE_LU_OK);
        opts.num_threads = 1;
        let mut h: *mut NativeLuHandle = std::ptr::null_mut();
        assert_eq!(
            native_lu_analyze(
                n,
                raw_vals.len() as i32,
                cp.as_ptr(),
                ri.as_ptr(),
                raw_vals.as_ptr(),
                &opts,
                &mut h
            ),
            NATIVE_LU_OK
        );
        // Before factor -> NOT_FACTORED
        let mut ga = vec![0.0; raw_vals.len()];
        let mut gb = vec![0.0; n as usize];
        assert_eq!(
            native_lu_backward(h, b.as_ptr(), b.as_ptr(), ga.as_mut_ptr(), gb.as_mut_ptr()),
            NATIVE_LU_ERR_NOT_FACTORED
        );
        assert_eq!(native_lu_factor(h, raw_vals.as_ptr()), NATIVE_LU_OK);
        let mut x = vec![0.0; n as usize];
        assert_eq!(native_lu_solve(h, b.as_ptr(), x.as_mut_ptr()), NATIVE_LU_OK);
        let (_, gx) = real_loss_and_grad(&x);

        // Aliasing: grad_b == grad_x
        gb.copy_from_slice(&gx);
        assert_eq!(
            native_lu_backward(
                h,
                x.as_ptr(),
                gb.as_ptr(),
                ga.as_mut_ptr(),
                gb.as_mut_ptr()
            ),
            NATIVE_LU_OK
        );
        // Duplicate entries at raw index 0 and 2 both correspond to (row=1, col=0) -> identical grad!
        assert_eq!(ga[0], ga[2]);

        // Finite difference check on EVERY raw entry (including duplicates)
        let mut pert = raw_vals.to_vec();
        let mut xp = vec![0.0; n as usize];
        for p in 0..pert.len() {
            let orig = pert[p];
            pert[p] = orig + eps;
            assert_eq!(native_lu_factor(h, pert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_solve(h, b.as_ptr(), xp.as_mut_ptr()), NATIVE_LU_OK);
            let lp = real_loss_and_grad(&xp).0;
            pert[p] = orig - eps;
            assert_eq!(native_lu_factor(h, pert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_solve(h, b.as_ptr(), xp.as_mut_ptr()), NATIVE_LU_OK);
            let lm = real_loss_and_grad(&xp).0;
            pert[p] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ga[p] - fd).abs() / fd.abs().max(ga[p].abs()).max(1e-12);
            assert!(rel < 1e-9, "C ABI real raw[{p}] rel={rel:e}");
        }

        // Optional NULL outputs
        assert_eq!(native_lu_factor(h, raw_vals.as_ptr()), NATIVE_LU_OK);
        let mut gb2 = vec![0.0; n as usize];
        assert_eq!(
            native_lu_backward(
                h,
                std::ptr::null(),
                gx.as_ptr(),
                std::ptr::null_mut(),
                gb2.as_mut_ptr()
            ),
            NATIVE_LU_OK
        );
        for (u, v) in gb2.iter().zip(&gb) {
            assert!((u - v).abs() < 1e-14);
        }
        assert_eq!(
            native_lu_backward(
                h,
                std::ptr::null(),
                gx.as_ptr(),
                ga.as_mut_ptr(),
                gb2.as_mut_ptr()
            ),
            NATIVE_LU_ERR_INVALID_ARGS
        );
        native_lu_free(h);

        // Complex C ABI with duplicate raw CSC entries
        let z_vals: Vec<NativeLuComplex64> = raw_vals
            .iter()
            .enumerate()
            .map(|(k, &v)| C64::new(v, 0.25 * ((k as f64) - 3.0)))
            .collect();
        let zb = [C64::new(1.0, -0.5), C64::new(-0.3, 0.8), C64::new(0.4, 0.2)];
        let mut zh: *mut NativeLuZHandle = std::ptr::null_mut();
        assert_eq!(
            native_lu_z_analyze(
                n,
                z_vals.len() as i32,
                cp.as_ptr(),
                ri.as_ptr(),
                z_vals.as_ptr(),
                &opts,
                &mut zh
            ),
            NATIVE_LU_OK
        );
        assert_eq!(native_lu_z_factor(zh, z_vals.as_ptr()), NATIVE_LU_OK);
        let mut zx = vec![C64::ZERO; n as usize];
        assert_eq!(native_lu_z_solve(zh, zb.as_ptr(), zx.as_mut_ptr()), NATIVE_LU_OK);
        let (_, zgx) = complex_loss_and_grad(&zx);
        let mut zga = vec![C64::ZERO; z_vals.len()];
        let mut zgb = zgx.clone();
        assert_eq!(
            native_lu_z_backward(
                zh,
                zx.as_ptr(),
                zgb.as_ptr(),
                zga.as_mut_ptr(),
                zgb.as_mut_ptr()
            ),
            NATIVE_LU_OK
        );
        assert_eq!(zga[0], zga[2]);

        let mut zpert = z_vals.clone();
        let mut zxp = vec![C64::ZERO; n as usize];
        for p in 0..zpert.len() {
            let orig = zpert[p];
            zpert[p] = orig + C64::new(eps, 0.0);
            assert_eq!(native_lu_z_factor(zh, zpert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_z_solve(zh, zb.as_ptr(), zxp.as_mut_ptr()), NATIVE_LU_OK);
            let lp = complex_loss_and_grad(&zxp).0;
            zpert[p] = orig - C64::new(eps, 0.0);
            assert_eq!(native_lu_z_factor(zh, zpert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_z_solve(zh, zb.as_ptr(), zxp.as_mut_ptr()), NATIVE_LU_OK);
            let lm = complex_loss_and_grad(&zxp).0;
            let fd_re = (lp - lm) / (2.0 * eps);

            zpert[p] = orig + C64::new(0.0, eps);
            assert_eq!(native_lu_z_factor(zh, zpert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_z_solve(zh, zb.as_ptr(), zxp.as_mut_ptr()), NATIVE_LU_OK);
            let lp = complex_loss_and_grad(&zxp).0;
            zpert[p] = orig - C64::new(0.0, eps);
            assert_eq!(native_lu_z_factor(zh, zpert.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_z_solve(zh, zb.as_ptr(), zxp.as_mut_ptr()), NATIVE_LU_OK);
            let lm = complex_loss_and_grad(&zxp).0;
            let fd_im = (lp - lm) / (2.0 * eps);
            zpert[p] = orig;

            let fd = C64::new(fd_re, fd_im);
            let rel = (zga[p] - fd).norm() / fd.norm().max(zga[p].norm()).max(1e-12);
            assert!(rel < 1e-9, "C ABI complex raw[{p}] rel={rel:e}");
        }
        native_lu_z_free(zh);
    }
}
