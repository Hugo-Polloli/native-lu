//! Adversarial verification and 9800X3D GFLOP/s benchmark suite for Pod C kernels:
//! - `dgemm_sub`, `dgemm_sub_nt`, `dgemm_sub_tn`, `dgemm_sub_tile`, `dgemm_sub_par`
//! - `sgemm_sub`, `sgemm_sub_nt`, `sgemm_sub_tn`, `sgemm_sub_par`
//! - `dtrsm_left_lower_unit`, `dtrsm_right_upper`, `dtrsm_left_upper`, `*_t`, and `strsm_*`
//! - `factor_front_panel_threshold` (full, rectangular, and adversarial delayed-pivot fronts)
//! - `dgemv_*` and `dtrsv_*`

use std::time::Instant;

use native_lu::kernel::active_simd_level;
use native_lu::kernel::dense_lu::{
    dgemv_n_sub, dgemv_t_sub, dtrsm_left_lower_unit, dtrsm_left_lower_unit_t, dtrsm_left_upper,
    dtrsm_left_upper_t, dtrsm_right_upper, dtrsv_lower_unit, dtrsv_lower_unit_t, dtrsv_upper,
    dtrsv_upper_t, factor_front_panel_threshold, factor_front_panel_threshold_f32,
    strsm_left_lower_unit, strsm_right_upper,
};
use native_lu::kernel::gemm_avx512::{
    dgemm_sub, dgemm_sub_nt, dgemm_sub_par, dgemm_sub_tile, dgemm_sub_tn, sgemm_sub, sgemm_sub_nt,
    sgemm_sub_par, sgemm_sub_tn,
};
use native_lu::parallel::DagPool;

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
    fn next_f64(&mut self) -> f64 {
        // Uniform in [-1.0, 1.0]
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

fn fill_col_major_f64(rng: &mut Rng, rows: usize, cols: usize, ld: usize) -> Vec<f64> {
    let mut buf = vec![f64::NAN; ld * cols];
    for j in 0..cols {
        for i in 0..rows {
            buf[j * ld + i] = rng.next_f64();
        }
        // Canary padding beyond `rows` to catch out-of-bounds kernel overwrites!
        for i in rows..ld {
            buf[j * ld + i] = 1.23456789e9;
        }
    }
    buf
}

fn check_padding_f64(buf: &[f64], rows: usize, cols: usize, ld: usize, label: &str) {
    for j in 0..cols {
        for i in rows..ld {
            assert_eq!(
                buf[j * ld + i],
                1.23456789e9,
                "{label}: out-of-bounds write into ld padding at ({i}, {j})"
            );
        }
    }
}

fn fill_col_major_f32(rng: &mut Rng, rows: usize, cols: usize, ld: usize) -> Vec<f32> {
    let mut buf = vec![f32::NAN; ld * cols];
    for j in 0..cols {
        for i in 0..rows {
            buf[j * ld + i] = rng.next_f64() as f32;
        }
        for i in rows..ld {
            buf[j * ld + i] = 123456.0_f32;
        }
    }
    buf
}

fn check_padding_f32(buf: &[f32], rows: usize, cols: usize, ld: usize, label: &str) {
    for j in 0..cols {
        for i in rows..ld {
            assert_eq!(
                buf[j * ld + i],
                123456.0_f32,
                "{label}: out-of-bounds write into ld padding at ({i}, {j})"
            );
        }
    }
}

fn max_rel_err_f64(got: &[f64], expected: &[f64], rows: usize, cols: usize, ld: usize) -> f64 {
    let mut max_diff = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for j in 0..cols {
        for i in 0..rows {
            let g = got[j * ld + i];
            let e = expected[j * ld + i];
            assert!(g.is_finite(), "non-finite output {g} at ({i}, {j})");
            max_diff = max_diff.max((g - e).abs());
            max_ref = max_ref.max(e.abs());
        }
    }
    max_diff / max_ref.max(1.0)
}

fn max_rel_err_f32_vs_f64(
    got: &[f32],
    expected: &[f64],
    rows: usize,
    cols: usize,
    ld: usize,
) -> f64 {
    let mut max_diff = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for j in 0..cols {
        for i in 0..rows {
            let g = got[j * ld + i] as f64;
            let e = expected[j * ld + i];
            assert!(g.is_finite(), "non-finite f32 output {g} at ({i}, {j})");
            max_diff = max_diff.max((g - e).abs());
            max_ref = max_ref.max(e.abs());
        }
    }
    max_diff / max_ref.max(1.0)
}

fn naive_dgemm_sub_nn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    for j in 0..n {
        for p in 0..k {
            let bpj = b[j * ldb + p];
            for i in 0..m {
                c[j * ldc + i] -= a[p * lda + i] * bpj;
            }
        }
    }
}

fn naive_dgemm_sub_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    for j in 0..n {
        for p in 0..k {
            let bjp = b[p * ldb + j];
            for i in 0..m {
                c[j * ldc + i] -= a[p * lda + i] * bjp;
            }
        }
    }
}

fn naive_dgemm_sub_tn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    for j in 0..n {
        for i in 0..m {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * lda + p] * b[j * ldb + p];
            }
            c[j * ldc + i] -= sum;
        }
    }
}

#[test]
fn test_dgemm_sub_edge_dimensions_and_layouts() {
    let mut rng = Rng::new(0xDE6E_0001);
    let edge_dims: &[usize] = &[
        1, 7, 8, 15, 16, 23, 24, 25, 31, 32, 48, 63, 64, 97, 128, 257, 512,
    ];
    let pool = DagPool::new(8);

    // 1. Diagonal sweep across ALL required edge dimensions (m=n=k=d) + asymmetric combos
    let mut triples: Vec<(usize, usize, usize)> = edge_dims.iter().map(|&d| (d, d, d)).collect();
    // Add rectangular cross-combinations stressing 24x8 microkernel tails & cache blocks
    triples.extend_from_slice(&[
        (1, 25, 63),
        (7, 1, 97),
        (23, 8, 15),
        (24, 7, 31),
        (25, 9, 48),
        (48, 25, 16),
        (63, 64, 25),
        (97, 31, 128),
        (128, 257, 23),
        (257, 97, 64),
        (512, 31, 48),
        (31, 512, 63),
    ]);

    for &(m, n, k) in &triples {
        let lda = m + 5;
        let ldb = k + 3;
        let ldc = m + 7;
        let a = fill_col_major_f64(&mut rng, m, k, lda);
        let b = fill_col_major_f64(&mut rng, k, n, ldb);
        let c0 = fill_col_major_f64(&mut rng, m, n, ldc);

        let mut c_ref = c0.clone();
        naive_dgemm_sub_nn(m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);

        // Serial NN
        let mut c_got = c0.clone();
        dgemm_sub(m, n, k, &a, lda, &b, ldb, &mut c_got, ldc);
        check_padding_f64(&c_got, m, n, ldc, &format!("dgemm_nn_{m}x{n}x{k}"));
        let err = max_rel_err_f64(&c_got, &c_ref, m, n, ldc);
        assert!(
            err < 1e-13,
            "dgemm_sub({m},{n},{k}) rel err = {err:.3e} >= 1e-13"
        );

        // Parallel 8T NN
        let mut c_par = c0.clone();
        dgemm_sub_par(m, n, k, &a, lda, &b, ldb, &mut c_par, ldc, &pool);
        check_padding_f64(&c_par, m, n, ldc, &format!("dgemm_par_{m}x{n}x{k}"));
        let err_par = max_rel_err_f64(&c_par, &c_ref, m, n, ldc);
        assert!(
            err_par < 1e-13,
            "dgemm_sub_par({m},{n},{k}) rel err = {err_par:.3e} >= 1e-13"
        );

        // Sub-tile check on non-trivial sizes
        if m >= 16 && n >= 16 {
            let mut c_tile = c0.clone();
            let m0 = m / 3;
            let m1 = (2 * m) / 3 + 1;
            let n0 = n / 4;
            let n1 = (3 * n) / 4 + 1;
            dgemm_sub_tile(m0, m1, n0, n1, k, &a, lda, &b, ldb, &mut c_tile, ldc);
            for j in 0..n {
                for i in 0..m {
                    let expected = if i >= m0 && i < m1 && j >= n0 && j < n1 {
                        c_ref[j * ldc + i]
                    } else {
                        c0[j * ldc + i]
                    };
                    let diff = (c_tile[j * ldc + i] - expected).abs();
                    assert!(
                        diff <= 1e-12 * expected.abs().max(1.0),
                        "dgemm_sub_tile({m},{n},{k}) mismatch at ({i},{j}): diff={diff:.3e}"
                    );
                }
            }
        }

        // NT & TN layouts on <= 128 to keep test fast
        if m <= 128 && n <= 128 && k <= 128 {
            let ldb_nt = n + 3;
            let b_nt = fill_col_major_f64(&mut rng, n, k, ldb_nt);
            let mut c_nt_ref = c0.clone();
            naive_dgemm_sub_nt(m, n, k, &a, lda, &b_nt, ldb_nt, &mut c_nt_ref, ldc);
            let mut c_nt = c0.clone();
            dgemm_sub_nt(m, n, k, &a, lda, &b_nt, ldb_nt, &mut c_nt, ldc);
            let err_nt = max_rel_err_f64(&c_nt, &c_nt_ref, m, n, ldc);
            assert!(
                err_nt < 1e-13,
                "dgemm_sub_nt({m},{n},{k}) rel err = {err_nt:.3e} >= 1e-13"
            );

            let lda_tn = k + 5;
            let a_tn = fill_col_major_f64(&mut rng, k, m, lda_tn);
            let mut c_tn_ref = c0.clone();
            naive_dgemm_sub_tn(m, n, k, &a_tn, lda_tn, &b, ldb, &mut c_tn_ref, ldc);
            let mut c_tn = c0.clone();
            dgemm_sub_tn(m, n, k, &a_tn, lda_tn, &b, ldb, &mut c_tn, ldc);
            let err_tn = max_rel_err_f64(&c_tn, &c_tn_ref, m, n, ldc);
            assert!(
                err_tn < 1e-13,
                "dgemm_sub_tn({m},{n},{k}) rel err = {err_tn:.3e} >= 1e-13"
            );
        }
    }
}

#[test]
fn test_sgemm_sub_edge_dimensions() {
    let mut rng = Rng::new(0x5E6E_0002);
    let edge_dims: &[usize] = &[
        1, 7, 8, 15, 16, 23, 24, 25, 31, 32, 48, 63, 64, 97, 128, 257, 512,
    ];
    let pool = DagPool::new(8);

    let mut triples: Vec<(usize, usize, usize)> = edge_dims.iter().map(|&d| (d, d, d)).collect();
    triples.extend_from_slice(&[
        (47, 9, 31),
        (48, 8, 63),
        (49, 17, 25),
        (97, 63, 48),
        (257, 49, 32),
    ]);

    for &(m, n, k) in &triples {
        let lda = m + 3;
        let ldb = k + 5;
        let ldc = m + 7;
        let a_f32 = fill_col_major_f32(&mut rng, m, k, lda);
        let b_f32 = fill_col_major_f32(&mut rng, k, n, ldb);
        let c0_f32 = fill_col_major_f32(&mut rng, m, n, ldc);

        let a_f64: Vec<f64> = a_f32.iter().map(|&v| v as f64).collect();
        let b_f64: Vec<f64> = b_f32.iter().map(|&v| v as f64).collect();
        let mut c_ref: Vec<f64> = c0_f32.iter().map(|&v| v as f64).collect();
        naive_dgemm_sub_nn(m, n, k, &a_f64, lda, &b_f64, ldb, &mut c_ref, ldc);

        let mut c_got = c0_f32.clone();
        sgemm_sub(m, n, k, &a_f32, lda, &b_f32, ldb, &mut c_got, ldc);
        check_padding_f32(&c_got, m, n, ldc, &format!("sgemm_nn_{m}x{n}x{k}"));
        let err = max_rel_err_f32_vs_f64(&c_got, &c_ref, m, n, ldc);
        assert!(
            err < 1e-5,
            "sgemm_sub({m},{n},{k}) rel err = {err:.3e} >= 1e-5"
        );

        let mut c_par = c0_f32.clone();
        sgemm_sub_par(m, n, k, &a_f32, lda, &b_f32, ldb, &mut c_par, ldc, &pool);
        let err_par = max_rel_err_f32_vs_f64(&c_par, &c_ref, m, n, ldc);
        assert!(
            err_par < 1e-5,
            "sgemm_sub_par({m},{n},{k}) rel err = {err_par:.3e} >= 1e-5"
        );

        if m <= 128 && n <= 128 && k <= 128 {
            let ldb_nt = n + 3;
            let b_nt = fill_col_major_f32(&mut rng, n, k, ldb_nt);
            let b_nt_64: Vec<f64> = b_nt.iter().map(|&v| v as f64).collect();
            let mut c_nt_ref: Vec<f64> = c0_f32.iter().map(|&v| v as f64).collect();
            naive_dgemm_sub_nt(m, n, k, &a_f64, lda, &b_nt_64, ldb_nt, &mut c_nt_ref, ldc);
            let mut c_nt = c0_f32.clone();
            sgemm_sub_nt(m, n, k, &a_f32, lda, &b_nt, ldb_nt, &mut c_nt, ldc);
            let err_nt = max_rel_err_f32_vs_f64(&c_nt, &c_nt_ref, m, n, ldc);
            assert!(err_nt < 1e-5, "sgemm_sub_nt({m},{n},{k}) err={err_nt:.3e}");

            let lda_tn = k + 5;
            let a_tn = fill_col_major_f32(&mut rng, k, m, lda_tn);
            let a_tn_64: Vec<f64> = a_tn.iter().map(|&v| v as f64).collect();
            let mut c_tn_ref: Vec<f64> = c0_f32.iter().map(|&v| v as f64).collect();
            naive_dgemm_sub_tn(m, n, k, &a_tn_64, lda_tn, &b_f64, ldb, &mut c_tn_ref, ldc);
            let mut c_tn = c0_f32.clone();
            sgemm_sub_tn(m, n, k, &a_tn, lda_tn, &b_f32, ldb, &mut c_tn, ldc);
            let err_tn = max_rel_err_f32_vs_f64(&c_tn, &c_tn_ref, m, n, ldc);
            assert!(err_tn < 1e-5, "sgemm_sub_tn({m},{n},{k}) err={err_tn:.3e}");
        }
    }
}

#[test]
fn test_trsm_trsv_gemv_against_naive_fp64() {
    let mut rng = Rng::new(0x7850_0003);
    let dims: &[usize] = &[1, 7, 8, 15, 16, 23, 24, 25, 31, 32, 48, 63, 64, 97, 128];

    for &m in dims {
        let n = if m <= 32 { m + 17 } else { 37 };
        let ldl = m + 3;
        let ldb = m + 5;

        // Well-conditioned unit lower L and upper U (diagonal ~ +/- 3..5, off-diag ~ 0.1/sqrt(m))
        let scale = 0.25 / (m as f64).sqrt();
        let mut l = vec![0.0_f64; ldl * m];
        let mut u = vec![0.0_f64; ldl * m];
        for j in 0..m {
            // Put garbage in unused triangles to prove kernel does not read them!
            for i in 0..j {
                l[j * ldl + i] = 99999.0;
                u[j * ldl + i] = rng.next_f64() * scale;
            }
            l[j * ldl + j] = -77777.0; // unit lower must ignore diagonal!
            u[j * ldl + j] = if (j & 1) == 0 { 3.5 } else { -4.2 };
            for i in (j + 1)..m {
                l[j * ldl + i] = rng.next_f64() * scale;
                u[j * ldl + i] = 88888.0;
            }
        }

        // Known X_true -> compute B = L * X_true, solve L * X = B
        let x_true = fill_col_major_f64(&mut rng, m, n, ldb);
        let mut b_lu = vec![0.0_f64; ldb * n];
        for j in 0..n {
            for i in 0..m {
                let mut sum = x_true[j * ldb + i];
                for p in 0..i {
                    sum += l[p * ldl + i] * x_true[j * ldb + p];
                }
                b_lu[j * ldb + i] = sum;
            }
            for i in m..ldb {
                b_lu[j * ldb + i] = 1.23456789e9;
            }
        }
        dtrsm_left_lower_unit(m, n, &l, ldl, &mut b_lu, ldb);
        check_padding_f64(&b_lu, m, n, ldb, &format!("dtrsm_ll_{m}x{n}"));
        let err = max_rel_err_f64(&b_lu, &x_true, m, n, ldb);
        assert!(err < 1e-13, "dtrsm_left_lower_unit({m},{n}) err={err:.3e}");

        // L^T * X = B
        let mut b_lt = vec![0.0_f64; ldb * n];
        for j in 0..n {
            for i in 0..m {
                let mut sum = x_true[j * ldb + i];
                for p in (i + 1)..m {
                    sum += l[i * ldl + p] * x_true[j * ldb + p];
                }
                b_lt[j * ldb + i] = sum;
            }
        }
        dtrsm_left_lower_unit_t(m, n, &l, ldl, &mut b_lt, ldb);
        let err_lt = max_rel_err_f64(&b_lt, &x_true, m, n, ldb);
        assert!(err_lt < 1e-13, "dtrsm_left_lower_unit_t({m},{n}) err={err_lt:.3e}");

        // U * X = B
        let mut b_u = vec![0.0_f64; ldb * n];
        for j in 0..n {
            for i in 0..m {
                let mut sum = 0.0;
                for p in i..m {
                    sum += u[p * ldl + i] * x_true[j * ldb + p];
                }
                b_u[j * ldb + i] = sum;
            }
        }
        dtrsm_left_upper(m, n, &u, ldl, &mut b_u, ldb);
        let err_u = max_rel_err_f64(&b_u, &x_true, m, n, ldb);
        assert!(err_u < 1e-13, "dtrsm_left_upper({m},{n}) err={err_u:.3e}");

        // U^T * X = B
        let mut b_ut = vec![0.0_f64; ldb * n];
        for j in 0..n {
            for i in 0..m {
                let mut sum = 0.0;
                for p in 0..=i {
                    sum += u[i * ldl + p] * x_true[j * ldb + p];
                }
                b_ut[j * ldb + i] = sum;
            }
        }
        dtrsm_left_upper_t(m, n, &u, ldl, &mut b_ut, ldb);
        let err_ut = max_rel_err_f64(&b_ut, &x_true, m, n, ldb);
        assert!(err_ut < 1e-13, "dtrsm_left_upper_t({m},{n}) err={err_ut:.3e}");

        // Right-side upper: X * U = B (X is n x m, U is m x m)
        let ldx_r = n + 4;
        let x_r_true = fill_col_major_f64(&mut rng, n, m, ldx_r);
        let mut b_ru = vec![0.0_f64; ldx_r * m];
        for j in 0..m {
            for i in 0..n {
                let mut sum = 0.0;
                for p in 0..=j {
                    sum += x_r_true[p * ldx_r + i] * u[j * ldl + p];
                }
                b_ru[j * ldx_r + i] = sum;
            }
            for i in n..ldx_r {
                b_ru[j * ldx_r + i] = 1.23456789e9;
            }
        }
        dtrsm_right_upper(n, m, &u, ldl, &mut b_ru, ldx_r);
        check_padding_f64(&b_ru, n, m, ldx_r, &format!("dtrsm_ru_{n}x{m}"));
        let err_ru = max_rel_err_f64(&b_ru, &x_r_true, n, m, ldx_r);
        assert!(err_ru < 1e-13, "dtrsm_right_upper({n},{m}) err={err_ru:.3e}");

        // FP32 strsm_left_lower_unit and strsm_right_upper
        let l32: Vec<f32> = l.iter().map(|&v| v as f32).collect();
        let u32: Vec<f32> = u.iter().map(|&v| v as f32).collect();
        let mut b_lu32 = vec![0.0_f32; ldb * n];
        for j in 0..n {
            for i in 0..m {
                let mut sum = x_true[j * ldb + i];
                for p in 0..i {
                    sum += (l32[p * ldl + i] as f64) * x_true[j * ldb + p];
                }
                b_lu32[j * ldb + i] = sum as f32;
            }
        }
        strsm_left_lower_unit(m, n, &l32, ldl, &mut b_lu32, ldb);
        let err32_l = max_rel_err_f32_vs_f64(&b_lu32, &x_true, m, n, ldb);
        assert!(err32_l < 1e-5, "strsm_left_lower_unit({m},{n}) err={err32_l:.3e}");

        let mut b_ru32 = vec![0.0_f32; ldx_r * m];
        for j in 0..m {
            for i in 0..n {
                let mut sum = 0.0;
                for p in 0..=j {
                    sum += x_r_true[p * ldx_r + i] * (u32[j * ldl + p] as f64);
                }
                b_ru32[j * ldx_r + i] = sum as f32;
            }
        }
        strsm_right_upper(n, m, &u32, ldl, &mut b_ru32, ldx_r);
        let err32_ru = max_rel_err_f32_vs_f64(&b_ru32, &x_r_true, n, m, ldx_r);
        assert!(err32_ru < 1e-5, "strsm_right_upper({n},{m}) err={err32_ru:.3e}");

        // TRSV + GEMV checks
        let x1: Vec<f64> = (0..m).map(|i| x_true[i]).collect();
        let mut y1 = vec![0.0_f64; m];
        for i in 0..m {
            let mut s = x1[i];
            for p in 0..i {
                s += l[p * ldl + i] * x1[p];
            }
            y1[i] = s;
        }
        dtrsv_lower_unit(m, &l, ldl, &mut y1);
        let e1 = y1.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(e1 < 1e-13, "dtrsv_lower_unit({m}) err={e1:.3e}");

        let mut y2 = vec![0.0_f64; m];
        for i in 0..m {
            let mut s = x1[i];
            for p in (i + 1)..m {
                s += l[i * ldl + p] * x1[p];
            }
            y2[i] = s;
        }
        dtrsv_lower_unit_t(m, &l, ldl, &mut y2);
        let e2 = y2.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(e2 < 1e-13, "dtrsv_lower_unit_t({m}) err={e2:.3e}");

        let mut y3 = vec![0.0_f64; m];
        for i in 0..m {
            let mut s = 0.0;
            for p in i..m {
                s += u[p * ldl + i] * x1[p];
            }
            y3[i] = s;
        }
        dtrsv_upper(m, &u, ldl, &mut y3);
        let e3 = y3.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(e3 < 1e-13, "dtrsv_upper({m}) err={e3:.3e}");

        let mut y4 = vec![0.0_f64; m];
        for i in 0..m {
            let mut s = 0.0;
            for p in 0..=i {
                s += u[i * ldl + p] * x1[p];
            }
            y4[i] = s;
        }
        dtrsv_upper_t(m, &u, ldl, &mut y4);
        let e4 = y4.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(e4 < 1e-13, "dtrsv_upper_t({m}) err={e4:.3e}");

        // GEMV_N_SUB and GEMV_T_SUB
        let a_gv = fill_col_major_f64(&mut rng, m, n, ldb);
        let xv: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let yv0: Vec<f64> = (0..m).map(|_| rng.next_f64()).collect();
        let mut yv_ref = yv0.clone();
        for j in 0..n {
            for i in 0..m {
                yv_ref[i] -= a_gv[j * ldb + i] * xv[j];
            }
        }
        let mut yv_got = yv0.clone();
        dgemv_n_sub(m, n, &a_gv, ldb, &xv, &mut yv_got);
        let egv = yv_got.iter().zip(&yv_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(egv < 1e-13 * (n as f64).max(1.0), "dgemv_n_sub({m},{n}) err={egv:.3e}");

        let xvt: Vec<f64> = (0..m).map(|_| rng.next_f64()).collect();
        let yvt0: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let mut yvt_ref = yvt0.clone();
        for j in 0..n {
            for i in 0..m {
                yvt_ref[j] -= a_gv[j * ldb + i] * xvt[i];
            }
        }
        let mut yvt_got = yvt0.clone();
        dgemv_t_sub(m, n, &a_gv, ldb, &xvt, &mut yvt_got);
        let egvt = yvt_got.iter().zip(&yvt_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(egvt < 1e-13 * (m as f64).max(1.0), "dgemv_t_sub({m},{n}) err={egvt:.3e}");
    }
}

fn verify_front_factor_identity_f64(
    f_orig: &[f64],
    f_fac: &[f64],
    ld: usize,
    m_f: usize,
    n_f: usize,
    k_elim: usize,
    row_perm: &[usize],
    col_perm: &[usize],
    tol: f64,
    label: &str,
) {
    // Reconstruct [[L11, 0], [L21, I]] * [[U11, U12], [0, S22]] and compare to F_orig[row_perm[i], col_perm[j]]!
    let mut max_diff = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for j in 0..n_f {
        for i in 0..m_f {
            let expected = f_orig[col_perm[j] * ld + row_perm[i]];
            max_ref = max_ref.max(expected.abs());
            let mut got = 0.0;
            let p_lim = i.min(j).min(k_elim);
            for p in 0..p_lim {
                got += f_fac[p * ld + i] * f_fac[j * ld + p];
            }
            if i < k_elim && j >= i {
                // L[i, i] = 1 * U[i, j]
                got += f_fac[j * ld + i];
            } else if j < i && j < k_elim {
                // L[i, j] * U[j, j]
                got += f_fac[j * ld + i] * f_fac[j * ld + j];
            } else if i >= k_elim && j >= k_elim {
                // I[i, i] * S22[i, j]
                got += f_fac[j * ld + i];
            }
            max_diff = max_diff.max((got - expected).abs());
        }
    }
    let rel = max_diff / max_ref.max(1.0);
    assert!(
        rel < tol,
        "{label}: front LU identity P*F*Q == L*U+S22 failed: rel_err={rel:.3e} >= {tol:.1e} (k_elim={k_elim})"
    );
}

#[test]
fn test_factor_front_panel_threshold_full_partial_and_delayed() {
    let mut rng = Rng::new(0xFAAC_0004);
    let cases: &[(usize, usize, usize, bool)] = &[
        (1, 1, 1, false),
        (7, 7, 7, false),
        (16, 16, 16, false),
        (24, 24, 24, false),
        (32, 32, 32, false),
        (97, 97, 97, false),
        (25, 19, 8, false),
        (64, 48, 24, false),
        (128, 97, 48, false),
        (97, 128, 63, false),
        // Adversarial delayed-pivot cases: columns inside 0..k_f have HUGE entries in F21 (rows >= k_f)
        // forcing threshold pivoting to delay them!
        (32, 24, 15, true),
        (64, 64, 32, true),
        (128, 128, 64, true),
        (135, 110, 70, true),
    ];

    for &(m_f, n_f, k_f, inject_delays) in cases {
        let ld = m_f + 5;
        let mut f_orig = fill_col_major_f64(&mut rng, m_f, n_f, ld);
        // Make fully-summed diagonal well-scaled by default
        for j in 0..k_f {
            f_orig[j * ld + j] += if (j & 1) == 0 { 4.0 } else { -4.0 };
        }
        if inject_delays {
            // Sabotage every 4th column of 0..k_f so rows 0..k_f are tiny (1e-5) while F21 has 100.0!
            for j in (0..k_f).step_by(4) {
                for i in 0..k_f {
                    f_orig[j * ld + i] *= 1e-5;
                }
                if k_f < m_f {
                    f_orig[j * ld + k_f + (j % (m_f - k_f))] = 100.0;
                }
            }
        }

        let mut f_fac = f_orig.clone();
        let mut row_perm: Vec<usize> = (0..m_f).collect();
        let mut col_perm: Vec<usize> = (0..n_f).collect();
        let mut delayed_cols = Vec::new();
        let k_elim = factor_front_panel_threshold(
            &mut f_fac,
            ld,
            m_f,
            n_f,
            k_f,
            0.1,
            1e-13,
            &mut row_perm,
            &mut col_perm,
            &mut delayed_cols,
        );
        check_padding_f64(&f_fac, m_f, n_f, ld, &format!("front_{m_f}x{n_f}x{k_f}"));
        assert_eq!(k_elim + delayed_cols.len(), k_f);
        if inject_delays && k_f < m_f {
            assert!(
                !delayed_cols.is_empty(),
                "expected delayed pivots on sabotaged front ({m_f},{n_f},{k_f})"
            );
        }
        if k_f == m_f && k_f == n_f {
            assert_eq!(k_elim, k_f, "root front must eliminate all {k_f} columns");
        }
        verify_front_factor_identity_f64(
            &f_orig,
            &f_fac,
            ld,
            m_f,
            n_f,
            k_elim,
            &row_perm,
            &col_perm,
            1e-13,
            &format!("front_{m_f}x{n_f}x{k_f}_delay={inject_delays}"),
        );

        // FP32 variant
        let mut f32_fac: Vec<f32> = f_orig.iter().map(|&v| v as f32).collect();
        let mut rp32: Vec<usize> = (0..m_f).collect();
        let mut cp32: Vec<usize> = (0..n_f).collect();
        let mut del32 = Vec::new();
        let k_elim32 = factor_front_panel_threshold_f32(
            &mut f32_fac,
            ld,
            m_f,
            n_f,
            k_f,
            0.1,
            1e-6,
            &mut rp32,
            &mut cp32,
            &mut del32,
        );
        let f32_as_64: Vec<f64> = f32_fac.iter().map(|&v| v as f64).collect();
        let f_orig_32_as_64: Vec<f64> = f_orig.iter().map(|&v| (v as f32) as f64).collect();
        verify_front_factor_identity_f64(
            &f_orig_32_as_64,
            &f32_as_64,
            ld,
            m_f,
            n_f,
            k_elim32,
            &rp32,
            &cp32,
            1e-5,
            &format!("front_f32_{m_f}x{n_f}x{k_f}_delay={inject_delays}"),
        );
    }
}

#[test]
fn test_benchmark_dgemm_and_sgemm_9800x3d_1t_8t() {
    let mut rng = Rng::new(0xBEEF_9800);
    let pool = DagPool::new(8);
    let simd = active_simd_level();

    println!("\n=== Pod C Kernel Microbenchmark (SIMD: {:?}, 1T vs 8T) ===", simd);
    for &(m, n, k, iters_1t, iters_8t) in &[
        (1024usize, 1024usize, 256usize, 5usize, 15usize),
        (1536, 1536, 512, 3, 10),
        (2048, 2048, 512, 2, 8),
    ] {
        let a = fill_col_major_f64(&mut rng, m, k, m);
        let b = fill_col_major_f64(&mut rng, k, n, k);
        let mut c = vec![0.0_f64; m * n];
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

        // Warmup + 1T best
        dgemm_sub(m, n, k, &a, m, &b, k, &mut c, m);
        let mut best_1t = f64::INFINITY;
        for _ in 0..iters_1t {
            let t0 = Instant::now();
            dgemm_sub(m, n, k, &a, m, &b, k, &mut c, m);
            best_1t = best_1t.min(t0.elapsed().as_secs_f64());
        }

        // Warmup + 8T best
        dgemm_sub_par(m, n, k, &a, m, &b, k, &mut c, m, &pool);
        let mut best_8t = f64::INFINITY;
        for _ in 0..iters_8t {
            let t0 = Instant::now();
            dgemm_sub_par(m, n, k, &a, m, &b, k, &mut c, m, &pool);
            best_8t = best_8t.min(t0.elapsed().as_secs_f64());
        }

        let gf1 = flops / (best_1t * 1e9);
        let gf8 = flops / (best_8t * 1e9);
        println!(
            "  dgemm_sub {m:4}x{n:4}x{k:3}: 1T = {gf1:6.1} GFLOP/s ({:.2} ms), 8T = {gf8:7.1} GFLOP/s ({:.2} ms), scaling = {:.2}x",
            best_1t * 1e3,
            best_8t * 1e3,
            gf8 / gf1
        );
        assert!(c[0].is_finite());

        // SGEMM check
        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let mut c32 = vec![0.0_f32; m * n];
        sgemm_sub(m, n, k, &a32, m, &b32, k, &mut c32, m);
        let mut s_best_1t = f64::INFINITY;
        for _ in 0..iters_1t {
            let t0 = Instant::now();
            sgemm_sub(m, n, k, &a32, m, &b32, k, &mut c32, m);
            s_best_1t = s_best_1t.min(t0.elapsed().as_secs_f64());
        }
        sgemm_sub_par(m, n, k, &a32, m, &b32, k, &mut c32, m, &pool);
        let mut s_best_8t = f64::INFINITY;
        for _ in 0..iters_8t {
            let t0 = Instant::now();
            sgemm_sub_par(m, n, k, &a32, m, &b32, k, &mut c32, m, &pool);
            s_best_8t = s_best_8t.min(t0.elapsed().as_secs_f64());
        }
        println!(
            "  sgemm_sub {m:4}x{n:4}x{k:3}: 1T = {:6.1} GFLOP/s ({:.2} ms), 8T = {:7.1} GFLOP/s ({:.2} ms)",
            flops / (s_best_1t * 1e9),
            s_best_1t * 1e3,
            flops / (s_best_8t * 1e9),
            s_best_8t * 1e3,
        );
        assert!(c32[0].is_finite());
    }
}
