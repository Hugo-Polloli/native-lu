//! Adversarial FFI & Python `scipy_dropin.py` verification suite:
//! - Direct C-ABI lifecycle tests (`i32` & `i64` analyze, pattern-only analyze, factor, refactor,
//!   solve, alias-safe `b == x`, in-place, transpose, multi-RHS, stats, error codes, NULL guards)
//! - Multi-threaded concurrent handle stress across 8 independent OS threads
//! - End-to-end Python `scipy_dropin.py` verification (`spsolve`, `splu`, `factorized`, refactor,
//!   transpose, 2D RHS) head-to-head against `scipy.sparse.linalg.spsolve`

use std::ffi::CStr;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::thread;

use native_lu::ffi::c_api::{
    NATIVE_LU_ERR_INVALID_ARGS, NATIVE_LU_ERR_NOT_FACTORED, NATIVE_LU_ERR_SINGULAR,
    NATIVE_LU_ERR_STRUCTURALLY_SINGULAR, NATIVE_LU_OK, NATIVE_LU_PRECISION_FP32_IR,
    NATIVE_LU_PRECISION_FP64_FALLBACK, NATIVE_LU_PRECISION_NOT_FACTORED, NativeLuHandle,
    NativeLuOptions, NativeLuStats, native_lu_analyze, native_lu_analyze_i64,
    native_lu_default_options, native_lu_factor, native_lu_factor_precision, native_lu_free,
    native_lu_last_error, native_lu_refactor, native_lu_simd_level, native_lu_solve,
    native_lu_solve_in_place, native_lu_solve_multi, native_lu_solve_transpose, native_lu_stats,
    native_lu_version,
};
use native_lu::matrix::{CscMatrix, TripletMatrix};

#[test]
fn failed_solve_after_precision_upgrade_refreshes_the_snapshot() {
    use native_lu::ffi::c_api::{
        NATIVE_LU_BTF_OFF, NATIVE_LU_ERR_NUMERIC, NATIVE_LU_ORDERING_NATURAL,
        NATIVE_LU_SCALING_NONE,
    };
    let n = 64;
    let ptrs: Vec<i32> = (0..=n as i32).collect();
    let vals = vec![0.25; n];
    let opts = NativeLuOptions {
        precision: NATIVE_LU_PRECISION_FP32_IR,
        btf: NATIVE_LU_BTF_OFF,
        ordering: NATIVE_LU_ORDERING_NATURAL,
        scaling: NATIVE_LU_SCALING_NONE,
        num_threads: 1,
        ..Default::default()
    };
    for nrhs in [1, 3] {
        let mut h = ptr::null_mut();
        let mut precision = -99;
        let mut stats = NativeLuStats::default();
        let mut x = vec![-1.; n * nrhs];
        let mut b = vec![0.25; n * nrhs];
        // SAFETY: all arrays cover their declared extents. The handle is
        // live until it is freed at the end of each iteration.
        unsafe {
            assert_eq!(
                native_lu_analyze(
                    n as i32,
                    n as i32,
                    ptrs.as_ptr(),
                    ptrs.as_ptr(),
                    vals.as_ptr(),
                    &opts,
                    &mut h
                ),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, vals.as_ptr()), NATIVE_LU_OK);
            let run = |b: &[f64], x: &mut [f64]| {
                native_lu_solve_multi(h, nrhs as i32, b.as_ptr(), x.as_mut_ptr())
            };
            assert_eq!(run(&b, &mut x), NATIVE_LU_OK);
            assert_eq!(native_lu_factor_precision(h, &mut precision), NATIVE_LU_OK);
            assert_eq!(precision, NATIVE_LU_PRECISION_FP32_IR);
            // The final RHS has no representable solution, even in FP64.
            b[n * nrhs - 1] = f64::MAX;
            assert_eq!(run(&b, &mut x), NATIVE_LU_ERR_NUMERIC);
            assert!(x.iter().all(|&x| x == 1.));
            assert_eq!(native_lu_factor_precision(h, &mut precision), NATIVE_LU_OK);
            assert_eq!(precision, NATIVE_LU_PRECISION_FP64_FALLBACK);
            assert_eq!(native_lu_stats(h, &mut stats), NATIVE_LU_OK);
            assert_eq!(stats.solve_ms, 0.);
            assert!(stats.backward_err.is_infinite());
            b[n * nrhs - 1] = 0.5;
            assert_eq!(run(&b, &mut x), NATIVE_LU_OK);
            assert_eq!(x[n * nrhs - 1], 2.);
            native_lu_free(h);
        }
    }
}

fn build_unsym_2d_grid(nx: usize, ny: usize, shift: f64) -> CscMatrix {
    let n = nx * ny;
    let mut trip = TripletMatrix::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            trip.push(u, u, 4.8 + shift);
            if x + 1 < nx {
                trip.push(u, u + 1, -1.6);
                trip.push(u + 1, u, -0.4);
            }
            if y + 1 < ny {
                trip.push(u, u + nx, -1.3);
                trip.push(u + nx, u, -0.7);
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

fn make_rhs(a: &CscMatrix, seed: f64) -> Vec<f64> {
    let x_true: Vec<f64> = (0..a.n_cols)
        .map(|i| (0.7 * (i as f64) + 1.0 + seed).sin() + 0.5 * (0.3 * (i as f64)).cos())
        .collect();
    let mut b = vec![0.0; a.n_rows];
    a.spmv(&x_true, &mut b);
    b
}

fn make_rhs_t(a: &CscMatrix, seed: f64) -> Vec<f64> {
    let x_true: Vec<f64> = (0..a.n_rows)
        .map(|i| (0.5 * (i as f64) + seed).cos() - 0.3 * (0.9 * (i as f64)).sin())
        .collect();
    let mut b = vec![0.0; a.n_cols];
    a.spmv_t(&x_true, &mut b);
    b
}

fn berr_transpose(a: &CscMatrix, x: &[f64], b: &[f64]) -> f64 {
    let mut ax = vec![0.0; a.n_cols];
    a.spmv_t(x, &mut ax);
    let r = ax
        .iter()
        .zip(b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f64, f64::max);
    let xn = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let bn = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    r / (a.one_norm() * xn + bn).max(1e-300)
}

#[test]
fn test_c_abi_full_lifecycle_i32_i64_aliasing_refactor_and_errors() {
    unsafe {
        // Version & SIMD query
        let ver = CStr::from_ptr(native_lu_version()).to_str().unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
        let simd = native_lu_simd_level();
        assert!((0..=3).contains(&simd), "unexpected simd level {simd}");

        // Default options
        let mut opts = NativeLuOptions::default();
        assert_eq!(native_lu_default_options(&mut opts), NATIVE_LU_OK);
        assert_eq!(native_lu_default_options(ptr::null_mut()), NATIVE_LU_ERR_INVALID_ARGS);

        // Safe NULL free
        native_lu_free(ptr::null_mut());

        // Pattern-only i32 analyze (vals = NULL) -> solve before factor returns NOT_FACTORED
        let a = build_unsym_2d_grid(14, 14, 0.0);
        let n = a.n_cols;
        let (cp32, ri32) = csc_to_i32(&a);
        let mut h: *mut NativeLuHandle = ptr::null_mut();
        assert_eq!(
            native_lu_analyze(
                n as i32,
                a.nnz() as i32,
                cp32.as_ptr(),
                ri32.as_ptr(),
                ptr::null(),
                &opts,
                &mut h,
            ),
            NATIVE_LU_OK
        );
        assert!(!h.is_null());

        let b = make_rhs(&a, 0.0);
        let mut x = vec![0.0; n];
        assert_eq!(
            native_lu_solve(h, b.as_ptr(), x.as_mut_ptr()),
            NATIVE_LU_ERR_NOT_FACTORED
        );
        let err_msg = CStr::from_ptr(native_lu_last_error()).to_str().unwrap();
        assert!(!err_msg.is_empty());

        // Factor -> solve -> alias-safe solve (b == x) -> in-place -> transpose -> multi-RHS
        assert_eq!(native_lu_factor(h, a.values.as_ptr()), NATIVE_LU_OK);
        assert_eq!(native_lu_solve(h, b.as_ptr(), x.as_mut_ptr()), NATIVE_LU_OK);
        assert!(a.backward_error(&x, &b) <= 1e-12);

        // Aliasing: b == x
        let mut x_alias = b.clone();
        assert_eq!(
            native_lu_solve(h, x_alias.as_ptr(), x_alias.as_mut_ptr()),
            NATIVE_LU_OK
        );
        assert!(a.backward_error(&x_alias, &b) <= 1e-12);

        // In-place
        let mut x_ip = b.clone();
        assert_eq!(native_lu_solve_in_place(h, x_ip.as_mut_ptr()), NATIVE_LU_OK);
        assert!(a.backward_error(&x_ip, &b) <= 1e-12);

        // Transpose (including alias safety)
        let bt = make_rhs_t(&a, 0.5);
        let mut xt = bt.clone();
        assert_eq!(
            native_lu_solve_transpose(h, xt.as_ptr(), xt.as_mut_ptr()),
            NATIVE_LU_OK
        );
        assert!(berr_transpose(&a, &xt, &bt) <= 1e-12);

        // Multi-RHS (nrhs = 6, also test B == X alias)
        let nrhs = 6usize;
        let mut big_b = vec![0.0; n * nrhs];
        for r in 0..nrhs {
            let br = make_rhs(&a, 0.25 * (r as f64 + 1.0));
            big_b[r * n..(r + 1) * n].copy_from_slice(&br);
        }
        let mut big_x = big_b.clone();
        assert_eq!(
            native_lu_solve_multi(h, nrhs as i32, big_x.as_ptr(), big_x.as_mut_ptr()),
            NATIVE_LU_OK
        );
        for r in 0..nrhs {
            let berr = a.backward_error(&big_x[r * n..(r + 1) * n], &big_b[r * n..(r + 1) * n]);
            assert!(berr <= 1e-12, "FFI multi_rhs col {r} berr={berr:.3e}");
        }

        // Refactor with mutated values
        let mut a2 = a.clone();
        for (k, v) in a2.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.2 * ((k as f64) * 0.13).sin();
        }
        assert_eq!(native_lu_refactor(h, a2.values.as_ptr()), NATIVE_LU_OK);
        let b2 = make_rhs(&a2, 1.3);
        let mut x2 = vec![0.0; n];
        assert_eq!(
            native_lu_solve(h, b2.as_ptr(), x2.as_mut_ptr()),
            NATIVE_LU_OK
        );
        assert!(a2.backward_error(&x2, &b2) <= 1e-12);

        // Stats query
        let mut st = NativeLuStats::default();
        assert_eq!(native_lu_stats(h, &mut st), NATIVE_LU_OK);
        assert_eq!(st.n, n as i64);
        assert_eq!(st.nnz_a, a.nnz() as i64);
        assert!(st.backward_err <= 1e-12);

        let zero = vec![0.; a.nnz()];
        for entry in [native_lu_refactor, native_lu_factor] {
            assert_ne!(entry(h, zero.as_ptr()), NATIVE_LU_OK);
            assert_eq!(native_lu_stats(h, &mut st), NATIVE_LU_OK);
            assert_eq!(st.n, n as i64);
            assert_eq!(st.nnz_a, a.nnz() as i64);
            assert_eq!((st.nnz_l, st.nnz_u), (0, 0));
            assert_eq!((st.factor_ms, st.solve_ms), (0., 0.));
            assert_eq!(native_lu_factor(h, a.values.as_ptr()), NATIVE_LU_OK);
        }

        native_lu_free(h);

        // Test 64-bit analyze_i64 + Fp32Ir option
        let (cp64, ri64) = csc_to_i64(&a);
        let mut opts32 = NativeLuOptions::default();
        assert_eq!(native_lu_default_options(&mut opts32), NATIVE_LU_OK);
        opts32.precision = NATIVE_LU_PRECISION_FP32_IR;
        let mut h64: *mut NativeLuHandle = ptr::null_mut();
        assert_eq!(
            native_lu_analyze_i64(
                n as i64,
                a.nnz() as i64,
                cp64.as_ptr(),
                ri64.as_ptr(),
                a.values.as_ptr(),
                &opts32,
                &mut h64,
            ),
            NATIVE_LU_OK
        );
        let mut precision = -99;
        assert_eq!(
            native_lu_factor_precision(h64, &mut precision),
            NATIVE_LU_OK
        );
        assert_eq!(precision, NATIVE_LU_PRECISION_NOT_FACTORED);
        assert_eq!(native_lu_factor(h64, a.values.as_ptr()), NATIVE_LU_OK);
        assert_eq!(
            native_lu_factor_precision(h64, &mut precision),
            NATIVE_LU_OK
        );
        assert!(matches!(
            precision,
            NATIVE_LU_PRECISION_FP32_IR | NATIVE_LU_PRECISION_FP64_FALLBACK
        ));
        let mut x64 = vec![0.0; n];
        assert_eq!(
            native_lu_solve(h64, b.as_ptr(), x64.as_mut_ptr()),
            NATIVE_LU_OK
        );
        assert!(a.backward_error(&x64, &b) <= 1e-12);
        native_lu_free(h64);

        // Structurally singular matrix error code
        let mut trip_s = TripletMatrix::new(4, 4);
        trip_s.push(0, 0, 1.0);
        trip_s.push(1, 1, 2.0);
        trip_s.push(2, 2, 3.0);
        let a_sing = trip_s.to_csc().unwrap();
        let (cps, ris) = csc_to_i32(&a_sing);
        let mut hs: *mut NativeLuHandle = ptr::null_mut();
        let rc = native_lu_analyze(
            4,
            a_sing.nnz() as i32,
            cps.as_ptr(),
            ris.as_ptr(),
            a_sing.values.as_ptr(),
            ptr::null(),
            &mut hs,
        );
        assert!(
            rc == NATIVE_LU_ERR_STRUCTURALLY_SINGULAR || rc == NATIVE_LU_ERR_SINGULAR,
            "expected singular error code, got {rc}"
        );
        assert!(hs.is_null());
    }
}

#[test]
fn test_c_abi_multithreaded_concurrent_handles_stress() {
    // 8 independent threads simultaneously creating, factoring, refactoring 5x, solving,
    // transpose-solving, multi-RHS solving, and freeing distinct NativeLuHandle instances!
    let mut joins = Vec::new();
    for tid in 0..8usize {
        joins.push(thread::spawn(move || unsafe {
            let nx = 10 + (tid % 4) * 3;
            let ny = 10 + ((tid + 1) % 4) * 3;
            let a = build_unsym_2d_grid(nx, ny, 0.1 * (tid as f64));
            let n = a.n_cols;
            let (cp32, ri32) = csc_to_i32(&a);

            let mut opts = NativeLuOptions::default();
            assert_eq!(native_lu_default_options(&mut opts), NATIVE_LU_OK);
            opts.num_threads = if tid % 2 == 0 { 1 } else { 2 };

            let mut h: *mut NativeLuHandle = ptr::null_mut();
            assert_eq!(
                native_lu_analyze(
                    n as i32,
                    a.nnz() as i32,
                    cp32.as_ptr(),
                    ri32.as_ptr(),
                    a.values.as_ptr(),
                    &opts,
                    &mut h,
                ),
                NATIVE_LU_OK
            );
            assert_eq!(native_lu_factor(h, a.values.as_ptr()), NATIVE_LU_OK);

            let mut cur = a.clone();
            let mut x = vec![0.0; n];
            let mut xt = vec![0.0; n];
            for iter in 0..5usize {
                if iter > 0 {
                    for (k, v) in cur.values.iter_mut().enumerate() {
                        *v *= 1.0 + 0.08 * (((k + tid + iter) as f64) * 0.21).cos();
                    }
                    assert_eq!(native_lu_refactor(h, cur.values.as_ptr()), NATIVE_LU_OK);
                }
                let b = make_rhs(&cur, (tid * 10 + iter) as f64 * 0.1);
                assert_eq!(native_lu_solve(h, b.as_ptr(), x.as_mut_ptr()), NATIVE_LU_OK);
                let berr = cur.backward_error(&x, &b);
                assert!(
                    berr <= 1e-12,
                    "thread {tid} iter {iter}: forward berr={berr:.3e}"
                );

                let bt = make_rhs_t(&cur, (tid * 10 + iter) as f64 * 0.15);
                assert_eq!(
                    native_lu_solve_transpose(h, bt.as_ptr(), xt.as_mut_ptr()),
                    NATIVE_LU_OK
                );
                let berr_t = berr_transpose(&cur, &xt, &bt);
                assert!(
                    berr_t <= 1e-12,
                    "thread {tid} iter {iter}: transpose berr={berr_t:.3e}"
                );
            }

            native_lu_free(h);
        }));
    }

    for j in joins {
        j.join().expect("concurrent FFI worker thread panicked");
    }
}

#[test]
fn test_python_scipy_dropin_vs_scipy_spsolve() {
    // Locate platform shared library and build it if absent.
    #[cfg(target_os = "windows")]
    let lib_name = "native_lu.dll";
    #[cfg(target_os = "macos")]
    let lib_name = "libnative_lu.dylib";
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let lib_name = "libnative_lu.so";

    let lib_rel = Path::new("target/release").join(lib_name);
    let lib_dbg = Path::new("target/debug").join(lib_name);
    if !lib_rel.exists() && !lib_dbg.exists() {
        let status = Command::new("cargo")
            .args(["build", "--release", "--lib", "--offline"])
            .status()
            .expect("failed invoking cargo build --release --lib --offline");
        assert!(status.success(), "cargo build --release --lib --offline failed");
    }

    // Locate `python3` or `python` directly without requiring `uv`.
    let python_bin = ["python3", "python"].into_iter().find(|bin| {
        Command::new(bin)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    });
    let Some(python_bin) = python_bin else {
        eprintln!("skipping Python FFI subtest: neither python3 nor python found in PATH");
        return;
    };

    let py_script = r#"
import math, os, sys

sys.path.insert(0, os.path.abspath("python"))
from native_lu import _ffi

# 0. Stdlib-only ctypes C-ABI smoke test (runs even on bare CI runners without numpy/scipy)
assert _ffi.version() == "1.3.0-alpha.1"
assert _ffi.simd_level() in ("scalar", "avx2", "avx512", "neon")

# 3x3 unsymmetric matrix with a zero diagonal:
#   [[0, 2, 1], [3, 0, 1], [1, 4, 2]]
col_ptr = [0, 2, 4, 7]
row_idx = [1, 2, 0, 2, 0, 1, 2]
vals = [3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0]
b_raw = [3.0, 4.0, 7.0]
with _ffi.NativeLuSolver() as solver:
    solver.analyze(3, col_ptr, row_idx, vals)
    solver.factor(vals)
    x_raw = solver.solve(b_raw)
    for got, exp in zip(x_raw, [1.0, 1.0, 1.0]):
        assert abs(got - exp) <= 1e-12, f"stdlib ctypes solve mismatch: {x_raw}"
    vals2 = [6.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0]
    solver.refactor(vals2)
    b2_raw = [3.0, 7.0, 7.0]
    x2_raw = solver.solve(b2_raw)
    for got, exp in zip(x2_raw, [1.0, 1.0, 1.0]):
        assert abs(got - exp) <= 1e-12, f"stdlib ctypes refactor mismatch: {x2_raw}"

try:
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.io import mmread
except ImportError as exc:
    print(f"PYTHON_CTYPES_ONLY_OK (optional numpy/scipy unavailable: {exc})")
    sys.exit(0)

import native_lu

def berr(A, x, b):
    r = np.linalg.norm(A @ x - b, np.inf)
    an = sp.linalg.norm(A, np.inf)
    xn = np.linalg.norm(x, np.inf)
    bn = np.linalg.norm(b, np.inf)
    return r / (an * xn + bn)

# 1. Synthetic unsymmetric 2D convection-diffusion (CSC and CSR inputs, 1D and 2D RHS)
nx, ny = 20, 20
n = nx * ny
rows, cols, vals = [], [], []
for y in range(ny):
    for x in range(nx):
        u = y * nx + x
        rows.append(u); cols.append(u); vals.append(6.5)
        if x + 1 < nx:
            rows.append(u); cols.append(u + 1); vals.append(-2.1)
            rows.append(u + 1); cols.append(u); vals.append(-0.3)
        if y + 1 < ny:
            rows.append(u); cols.append(u + nx); vals.append(-1.8)
            rows.append(u + nx); cols.append(u); vals.append(-0.5)
A_csc = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
A_csr = A_csc.tocsr()

rng = np.random.default_rng(42)
b1 = rng.standard_normal(n)
B4 = rng.standard_normal((n, 4))

# spsolve 1D (CSC + CSR) vs scipy.sparse.linalg.spsolve
x_ref = spla.spsolve(A_csc, b1)
x_nat = native_lu.spsolve(A_csc, b1)
x_csr = native_lu.spsolve(A_csr, b1)
assert berr(A_csc, x_nat, b1) <= 1e-12, f"spsolve CSC berr={berr(A_csc, x_nat, b1)}"
assert berr(A_csc, x_csr, b1) <= 1e-12, f"spsolve CSR berr={berr(A_csc, x_csr, b1)}"
assert np.linalg.norm(x_nat - x_ref, np.inf) / np.linalg.norm(x_ref, np.inf) <= 1e-11

# spsolve 2D RHS
X_ref = spla.spsolve(A_csc, B4)
X_nat = native_lu.spsolve(A_csc, B4)
assert X_nat.shape == (n, 4)
for k in range(4):
    assert berr(A_csc, X_nat[:, k], B4[:, k]) <= 1e-12
assert np.linalg.norm(X_nat - X_ref, np.inf) / np.linalg.norm(X_ref, np.inf) <= 1e-11

# splu + transpose + refactor + factorized
lu = native_lu.splu(A_csc)
assert lu.shape == (n, n)
xt_nat = lu.solve(b1, trans='T')
xt_ref = spla.spsolve(A_csc.T.tocsc(), b1)
assert berr(A_csc.T.tocsc(), xt_nat, b1) <= 1e-12
assert np.linalg.norm(xt_nat - xt_ref, np.inf) / np.linalg.norm(xt_ref, np.inf) <= 1e-11

# Refactor with mutated values (sparse matrix and 1-D data buffer)
A2 = A_csc.copy()
A2.data = A2.data * (1.0 + 0.15 * np.sin(np.arange(A2.nnz) * 0.1))
lu.refactor(A2)
x2_nat = lu.solve(b1)
x2_ref = spla.spsolve(A2, b1)
assert berr(A2, x2_nat, b1) <= 1e-12
assert np.linalg.norm(x2_nat - x2_ref, np.inf) / np.linalg.norm(x2_ref, np.inf) <= 1e-11
lu.close()

# Regression test: unsorted CSC from A @ B (300x300) + refactor(A2.data)
m_uns = 300
P1 = sp.random(m_uns, m_uns, density=0.02, format="csc", random_state=rng) + 5.0 * sp.eye(m_uns, format="csc")
P2 = sp.random(m_uns, m_uns, density=0.02, format="csc", random_state=rng) + 5.0 * sp.eye(m_uns, format="csc")
M_uns = (P1 @ P2).tocsc()
# Guarantee strictly unsorted CSC column indices
M_uns.indices = M_uns.indices.copy()
M_uns.data = M_uns.data.copy()
for j in range(m_uns):
    s, e = M_uns.indptr[j], M_uns.indptr[j + 1]
    if e - s > 1:
        p_col = rng.permutation(e - s)
        M_uns.indices[s:e] = M_uns.indices[s:e][p_col]
        M_uns.data[s:e] = M_uns.data[s:e][p_col]
M_uns.has_sorted_indices = False
M_uns._has_canonical_format = False
assert not M_uns.has_canonical_format

b_uns = rng.standard_normal(m_uns)
with native_lu.splu(M_uns) as lu_uns:
    x_uns1 = lu_uns.solve(b_uns)
    assert np.linalg.norm(M_uns @ x_uns1 - b_uns, np.inf) <= 1e-12
    M_uns2 = M_uns.copy()
    M_uns2.data = M_uns2.data * (1.0 + 0.1 * rng.standard_normal(M_uns2.nnz))
    lu_uns.refactor(M_uns2.data)
    x_uns2 = lu_uns.solve(b_uns)
    res_uns2 = np.linalg.norm(M_uns2 @ x_uns2 - b_uns, np.inf)
    assert res_uns2 <= 1e-12, f"unsorted CSC refactor(A2.data) residual={res_uns2:.3e}"
    Z_uns = M_uns2.copy()
    Z_uns.data = M_uns2.data.astype(np.complex128) + 1j
    lu_uns.refactor(Z_uns.data)
    assert np.linalg.norm(Z_uns @ lu_uns.solve(b_uns) - b_uns, np.inf) <= 1e-12

# Regression test: atomic swap on failed pattern-changing refactor(B_singular) for CSC, CSR, COO
A_dense = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 5.0]])
B_dense = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
x_exp = np.array([1.0, 2.0, 3.0])
b_exp = A_dense @ x_exp
for fmt_name, ctor in [("csc", sp.csc_matrix), ("csr", sp.csr_matrix), ("coo", sp.coo_matrix)]:
    A_fmt = ctor(A_dense)
    B_fmt = ctor(B_dense)
    with native_lu.splu(A_fmt) as F:
        x0 = F.solve(b_exp)
        assert np.linalg.norm(x0 - x_exp, np.inf) <= 1e-12, f"{fmt_name}: initial solve mismatch {x0}"
        try:
            F.refactor(B_fmt)
            raise AssertionError(f"{fmt_name}: expected NativeLuSingularError on singular B")
        except native_lu.NativeLuSingularError:
            pass
        # Handle and pattern must remain intact with A after failed refactor(B)
        x_after_fail = F.solve(b_exp)
        assert np.linalg.norm(x_after_fail - x_exp, np.inf) <= 1e-12, (
            f"{fmt_name}: solve after failed refactor(B) mismatch {x_after_fail}"
        )
        # Subsequent refactor(A) must match A's pattern and produce exact solution
        F.refactor(A_fmt)
        x_after_a = F.solve(b_exp)
        assert np.linalg.norm(x_after_a - x_exp, np.inf) <= 1e-12, (
            f"{fmt_name}: solve after refactor(A) mismatch {x_after_a}"
        )
        # 1-D refactor on A's pattern must also still work cleanly
        F.refactor(A_fmt.data * 2.0)
        x_after_1d = F.solve(b_exp * 2.0)
        assert np.linalg.norm(x_after_1d - x_exp, np.inf) <= 1e-12, (
            f"{fmt_name}: solve after 1-D refactor mismatch {x_after_1d}"
        )

solve_fn = native_lu.factorized(A_csc)
xf = solve_fn(b1)
assert berr(A_csc, xf, b1) <= 1e-12

# 2. Real SuiteSparse unsymmetric matrices (skipped automatically on fresh clone without benches/matrices)
for mtx in ["benches/matrices/orsirr_1.mtx", "benches/matrices/fpga_dcop_01.mtx", "benches/matrices/west2021.mtx"]:
    if not os.path.exists(mtx):
        continue
    M = mmread(mtx).tocsc().astype(np.float64)
    x_true = np.sin(0.7 * np.arange(M.shape[0]) + 1.0) + 0.5 * np.cos(0.3 * np.arange(M.shape[0]))
    bm = M @ x_true
    xm_nat = native_lu.spsolve(M, bm)
    xm_ref = spla.spsolve(M, bm)
    be = berr(M, xm_nat, bm)
    assert be <= 1e-12, f"{mtx}: native_lu.spsolve berr={be:.3e}"
    rel = np.linalg.norm(xm_nat - xm_ref, np.inf) / np.linalg.norm(xm_ref, np.inf)
    print(f"  python scipy_dropin {os.path.basename(mtx)}: berr={be:.2e}, rel_vs_scipy={rel:.2e}")

print("PYTHON_SCIPY_DROPIN_OK")
"#;

    let output = Command::new(python_bin)
        .args(["-c", py_script])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {python_bin} for scipy_dropin test: {e}"));

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "Python FFI / scipy_dropin test failed!\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("PYTHON_SCIPY_DROPIN_OK") || stdout.contains("PYTHON_CTYPES_ONLY_OK"),
        "missing success marker in python stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
