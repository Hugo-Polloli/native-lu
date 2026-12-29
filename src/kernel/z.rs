//! Column-major complex dense primitives. All dimensions count complex numbers.
use super::{SimdLevel, active_simd_level};
use crate::numeric::multifrontal::*;
use crate::{C64 as Z, ComplexOp, LuError, LuOptions, parallel::DagPool};

const KC: usize = 96;
thread_local! {
    // Take A and U out of TLS while a nested pool can execute another panel.
    static PACK_A: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    static PACK_B: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    static PANEL_U: std::cell::Cell<Vec<Z>> = const { std::cell::Cell::new(Vec::new()) };
}
const NC: usize = 120;

type Micro = unsafe fn(usize, &[f64], &[f64], &mut [Z], usize);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! vector_kernel {
    ($name:ident,$isa:literal,$width:literal,$nr:literal,$zero:ident,$load:ident,$store:ident,$broadcast:ident,$plus:ident,$minus:ident) => {
        #[target_feature(enable=$isa)]
        pub(super) unsafe fn $name(k: usize, a: &[f64], b: &[f64], c: &mut [Z], ld: usize) {
            const MR: usize = 2 * $width;
            let mut re = [[$zero(0.); 2]; $nr];
            let mut im = re;
            // Full tiles only. Panel packers provide k pairs of MR/NR contiguous lanes.
            unsafe {
                for p in 0..k {
                    let ap = a.as_ptr().add(p * 2 * MR);
                    for h in 0..2 {
                        let ar = $load(ap.add(h * $width));
                        let ai = $load(ap.add(MR + h * $width));
                        for j in 0..$nr {
                            let br = $broadcast(*b.get_unchecked(p * 2 * $nr + j));
                            let bi = $broadcast(*b.get_unchecked(p * 2 * $nr + j + $nr));
                            re[j][h] = $plus(ai, bi, $minus(ar, br, re[j][h]));
                            im[j][h] = $minus(ar, bi, $minus(ai, br, im[j][h]));
                        }
                    }
                }
                for j in 0..$nr {
                    for h in 0..2 {
                        let mut r = [0.; $width];
                        let mut i = r;
                        $store(r.as_mut_ptr(), re[j][h]);
                        $store(i.as_mut_ptr(), im[j][h]);
                        for l in 0..$width {
                            c[j * ld + h * $width + l] += Z::new(r[l], i[l])
                        }
                    }
                }
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Z;
    use std::arch::x86_64::*;
    vector_kernel!(
        wide,
        "avx512f,fma",
        8,
        6,
        _mm512_set1_pd,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_fmadd_pd,
        _mm512_fnmadd_pd
    );
    vector_kernel!(
        narrow,
        "avx2,fma",
        4,
        3,
        _mm256_set1_pd,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_fmadd_pd,
        _mm256_fnmadd_pd
    );
}
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Z;
    use std::arch::aarch64::*;
    #[target_feature(enable = "neon")]
    unsafe fn plus(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
        vfmaq_f64(c, a, b)
    }
    #[target_feature(enable = "neon")]
    unsafe fn minus(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
        vfmsq_f64(c, a, b)
    }
    vector_kernel!(
        neon,
        "neon",
        2,
        6,
        vdupq_n_f64,
        vld1q_f64,
        vst1q_f64,
        vdupq_n_f64,
        plus,
        minus
    );
}
unsafe fn scalar(k: usize, a: &[f64], b: &[f64], c: &mut [Z], ld: usize) {
    for j in 0..4 {
        for i in 0..4 {
            let mut v = Z::ZERO;
            for p in 0..k {
                let t = 8 * p;
                v -= Z::new(a[t + i], a[t + i + 4]) * Z::new(b[t + j], b[t + j + 4])
            }
            c[j * ld + i] += v
        }
    }
}
fn kernel(level: SimdLevel) -> (usize, usize, Micro) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => (16, 6, x86::wide),
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => (8, 3, x86::narrow),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => (4, 6, arm::neon),
        _ => (4, 4, scalar),
    }
}
fn check(m: usize, n: usize, a: &[Z], ld: usize) {
    assert!(n == 0 || m == 0 || (ld >= m && a.len() >= m && (n - 1) <= (a.len() - m) / ld));
}
#[allow(clippy::too_many_arguments)]
fn update(
    m: usize,
    n: usize,
    k: usize,
    a: &[Z],
    la: usize,
    b: &[Z],
    lb: usize,
    c: &mut [Z],
    lc: usize,
    level: SimdLevel,
    pool: Option<&DagPool>,
) {
    let (mr, nr, micro) = kernel(level);
    if k < 5 || m < mr || n < nr {
        for j in 0..n {
            for p in 0..k {
                let x = b[j * lb + p];
                for i in 0..m {
                    c[j * lc + i] -= a[p * la + i] * x
                }
            }
        }
        return;
    }
    let mut pa = PACK_A.take();
    pa.resize(2 * m.next_multiple_of(mr) * k.min(KC), 0.);
    let parallel = pool.filter(|p| p.num_threads() > 1 && n >= 48 && m.saturating_mul(k) >= 8192);
    let width = parallel.map_or(NC, |p| {
        n.div_ceil(p.num_threads())
            .clamp(12, NC)
            .next_multiple_of(nr)
    });
    let (parallel_dst, serial_dst) = c.split_at_mut(if parallel.is_some() { c.len() } else { 0 });
    let chunks: Vec<_> = parallel_dst
        .chunks_mut(width * lc)
        .take(n.div_ceil(width))
        .map(std::sync::Mutex::new)
        .collect();
    for pc in (0..k).step_by(KC) {
        let kc = (k - pc).min(KC);
        // Share the packed row panels across all column chunks and workers.
        for i in (0..m).step_by(mr) {
            for p in 0..kc {
                for q in 0..mr {
                    let z = if i + q < m {
                        a[(pc + p) * la + i + q]
                    } else {
                        Z::ZERO
                    };
                    let t = 2 * (i * kc + p * mr) + q;
                    pa[t] = z.re;
                    pa[t + mr] = z.im;
                }
            }
        }
        let apply = |jc: usize, c: &mut [Z]| {
            PACK_B.with_borrow_mut(|pb| {
                let nc = (n - jc).min(width);
                pb.resize(2 * nc.next_multiple_of(nr) * kc, 0.);
                for j in (0..nc).step_by(nr) {
                    for p in 0..kc {
                        for q in 0..nr {
                            let z = if j + q < nc {
                                b[(jc + j + q) * lb + pc + p]
                            } else {
                                Z::ZERO
                            };
                            let t = 2 * (j * kc + p * nr) + q;
                            pb[t] = z.re;
                            pb[t + nr] = z.im
                        }
                    }
                }
                for i in (0..m).step_by(mr) {
                    for j in (0..nc).step_by(nr) {
                        let (aa, bb) = (&pa[2 * i * kc..], &pb[2 * j * kc..]);
                        let cc = &mut c[j * lc + i..];
                        // ISA is selected only by runtime detection. Tail stores go through a padded tile.
                        if i + mr <= m && j + nr <= nc {
                            unsafe { micro(kc, aa, bb, cc, lc) }
                        } else {
                            let mut tmp = [Z::ZERO; 96];
                            unsafe { micro(kc, aa, bb, &mut tmp, mr) }
                            for q in 0..nr.min(nc - j) {
                                for r in 0..mr.min(m - i) {
                                    cc[q * lc + r] += tmp[q * mr + r]
                                }
                            }
                        }
                    }
                }
            })
        };
        if let Some(pool) = parallel {
            pool.parallel_for_nested(chunks.len(), |j| {
                apply(j * width, &mut chunks[j].lock().unwrap())
            });
        } else {
            for (j, chunk) in serial_dst
                .chunks_mut(width * lc)
                .take(n.div_ceil(width))
                .enumerate()
            {
                apply(j * width, chunk);
            }
        }
    }
    PACK_A.set(pa);
}
/// C -= A B. A, B and C may have independent leading dimensions.
#[allow(clippy::too_many_arguments)]
pub fn zgemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[Z],
    la: usize,
    b: &[Z],
    lb: usize,
    c: &mut [Z],
    lc: usize,
    pool: Option<&DagPool>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check(m, k, a, la);
    check(k, n, b, lb);
    check(m, n, c, lc);
    update(m, n, k, a, la, b, lb, c, lc, active_simd_level(), pool)
}
pub fn extend_add(dst: &mut [Z], src: &[Z]) {
    assert_eq!(dst.len(), src.len());
    let (d, s, n) = (dst.as_mut_ptr().cast(), src.as_ptr().cast(), 2 * src.len());
    // repr(C) pairs, disjoint slices and exactly two f64 lanes per entry.
    unsafe {
        match active_simd_level() {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => add_contiguous_avx512(d, s, n),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => add_contiguous_avx2(d, s, n),
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => add_contiguous_neon(d, s, n),
            _ => add_contiguous_scalar(d, s, n),
        }
    }
}
fn at(a: &[Z], ld: usize, i: usize, j: usize, op: ComplexOp) -> Z {
    match op {
        ComplexOp::N => a[j * ld + i],
        ComplexOp::T => a[i * ld + j],
        ComplexOp::H => a[i * ld + j].conj(),
    }
}
/// y -= op(A) x
pub fn zgemv(m: usize, n: usize, a: &[Z], ld: usize, x: &[Z], y: &mut [Z], op: ComplexOp) {
    check(m, n, a, ld);
    let (r, s) = if op == ComplexOp::N { (m, n) } else { (n, m) };
    for j in 0..s {
        for i in 0..r {
            y[i] -= at(a, ld, i, j, op) * x[j]
        }
    }
}
/// Solve with the implicit unit lower or explicit upper triangle of a packed LU panel.
pub fn ztrsv(n: usize, a: &[Z], ld: usize, x: &mut [Z], lower: bool, op: ComplexOp) {
    check(n, n, a, ld);
    let forward = lower == (op == ComplexOp::N);
    for k in 0..n {
        let j = if forward { k } else { n - 1 - k };
        if !lower {
            x[j] /= at(a, ld, j, j, op)
        }
        let v = x[j];
        for i in if forward { j + 1..n } else { 0..j } {
            x[i] -= at(a, ld, i, j, op) * v
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub fn ztrsm(
    n: usize,
    nrhs: usize,
    a: &[Z],
    ld: usize,
    b: &mut [Z],
    lb: usize,
    lower: bool,
    op: ComplexOp,
) {
    check(n, nrhs, b, lb);
    if n == 0 || nrhs == 0 {
        return;
    }
    check(n, n, a, ld);
    if n <= 16 || nrhs < 4 || op != ComplexOp::N {
        for j in 0..nrhs {
            ztrsv(n, a, ld, &mut b[j * lb..], lower, op)
        }
        return;
    }
    // A diagonal block is triangular. Its off-diagonal update is rectangular.
    let mut done = 0;
    let mut solved = Vec::with_capacity(16 * nrhs);
    while done < n {
        let w = 16.min(n - done);
        let start = if lower { done } else { n - done - w };
        solved.clear();
        for j in 0..nrhs {
            let col = &mut b[j * lb + start..j * lb + start + w];
            ztrsv(w, &a[start * ld + start..], ld, col, lower, op);
            solved.extend_from_slice(col);
        }
        done += w;
        if done < n {
            let row = if lower { done } else { 0 };
            zgemm(
                n - done,
                nrhs,
                w,
                &a[start * ld + row..],
                ld,
                &solved,
                w,
                &mut b[row..],
                lb,
                None,
            )
        }
    }
}

pub(crate) fn guard(p: Z, scale: f64, opts: &LuOptions, tiny: &mut usize) -> Result<Z, LuError> {
    if !p.is_finite() {
        return Err(LuError::NumericalBreakdown("nonfinite pivot".into()));
    }
    let t = opts.small_pivot_tol * scale;
    if opts.small_pivot_tol == 0. && p.abs1() <= 2.8e-15 * scale {
        return Err(LuError::Singular("zero or cancelled pivot".into()));
    }
    if p.abs1() < t {
        *tiny += 1;
        return Ok(if p == Z::ZERO {
            Z::from(t)
        } else {
            (p / Z::from(p.norm())) * t
        });
    }
    if p == Z::ZERO {
        return Err(LuError::Singular("zero pivot".into()));
    }
    Ok(p)
}

/// The pending panel columns are transformed lazily. Delayed columns stay in
/// the trailing matrix, so every accepted pivot updates them exactly once.
#[allow(clippy::too_many_arguments)]
pub fn panel(
    f: &mut [Z],
    ld: usize,
    rows: &mut [usize],
    cols: &mut [usize],
    candidates: usize,
    root: bool,
    scale: &[f64],
    row_max: Option<&[f64]>,
    opts: &LuOptions,
    tiny: &mut usize,
    pool: Option<&DagPool>,
) -> Result<usize, LuError> {
    let m = rows.len();
    check(m, m, f, ld);
    assert_eq!(m, cols.len());
    assert!(candidates <= m);
    let mut col = vec![Z::ZERO; m];
    let mut end = candidates;
    let mut k = 0;
    while k < end {
        let start = k;
        while k < end && k < start + 32 {
            col[start..].copy_from_slice(&f[k * ld + start..k * ld + m]);
            for j in start..k {
                let x = col[j];
                for i in j + 1..m {
                    col[i] -= f[j * ld + i] * x
                }
            }
            if col[start..].iter().any(|z| !z.is_finite()) {
                return Err(LuError::NumericalBreakdown("nonfinite front".into()));
            }
            let mut best = k;
            let mut max = 0f64;
            let half = col[k..].iter().any(|v| v.abs1().is_infinite());
            let mag = |z: Z| if half { (z * 0.5).abs1() } else { z.abs1() };
            for i in k..m {
                let a = mag(col[i]);
                max = max.max(a);
                if i < candidates && a > mag(col[best]) {
                    best = i
                }
            }
            let threshold = max * opts.pivot_tol;
            if mag(col[k]) >= threshold && col[k] != Z::ZERO {
                best = k
            }
            if !root && (mag(col[best]) < threshold || col[best] == Z::ZERO) {
                end -= 1;
                cols.swap(k, end);
                for i in 0..m {
                    f.swap(k * ld + i, end * ld + i)
                }
                continue;
            }
            if best != k {
                rows.swap(k, best);
                col.swap(k, best);
                for j in 0..m {
                    f.swap(j * ld + k, j * ld + best)
                }
            }
            let mut reference = scale[cols[k]];
            if let Some(maxima) = row_max {
                reference = reference.min(maxima[rows[k]]);
            }
            let piv = guard(col[k], reference, opts, tiny)?;
            col[k] = piv;
            for z in &mut col[k + 1..] {
                *z /= piv
            }
            f[k * ld + start..k * ld + m].copy_from_slice(&col[start..]);
            k += 1;
        }
        if k == start {
            break;
        }
        if k < m {
            let (l, right) = f.split_at_mut(k * ld);
            let width = k - start;
            ztrsm(
                width,
                m - k,
                &l[start * ld + start..],
                ld,
                &mut right[start..],
                ld,
                true,
                ComplexOp::N,
            );
            // U and C occupy disjoint rows of the same strided columns.
            // Keep the compact U buffer across panels without aliasing right.
            let mut u = PANEL_U.take();
            u.clear();
            u.reserve(width * (m - k));
            for j in 0..m - k {
                u.extend_from_slice(&right[j * ld + start..j * ld + k])
            }
            zgemm(
                m - k,
                m - k,
                width,
                &l[start * ld + k..],
                ld,
                &u,
                width,
                &mut right[k..],
                ld,
                pool,
            );
            PANEL_U.set(u);
        }
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_tiles_and_tails() {
        let mut levels = vec![SimdLevel::Scalar, active_simd_level()];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            levels.push(SimdLevel::Avx2)
        }
        levels.dedup();
        let pool = DagPool::new(2);
        for &(m, n, k) in &[
            (1, 1, 1),
            (4, 5, 8),
            (8, 3, 7),
            (16, 6, 9),
            (17, 11, 33),
            (95, 119, 97),
            (97, 121, 99),
            (173, 251, 103),
        ] {
            let ld = m + 3;
            let lb = k + 1;
            let data = |size: usize| {
                (0..size)
                    .map(|i| Z::new((i as f64).sin(), (i as f64 * 1.7).cos()))
                    .collect::<Vec<_>>()
            };
            let a = data(ld * k + 1);
            let a = &a[1..];
            let b = data(n * lb);
            let mut expected = data(ld * n);
            let start = expected.clone();
            for j in 0..n {
                for i in 0..m {
                    for p in 0..k {
                        expected[j * ld + i] -= a[p * ld + i] * b[j * lb + p]
                    }
                }
            }
            for &level in &levels {
                let mut c = start.clone();
                update(m, n, k, a, ld, &b, lb, &mut c, ld, level, None);
                for (&z, &want) in c.iter().zip(&expected) {
                    assert!((z - want).norm() < 1e-12)
                }
                if level == active_simd_level() {
                    let mut d = start.clone();
                    zgemm(m, n, k, a, ld, &b, lb, &mut d, ld, Some(&pool));
                    assert_eq!(c, d)
                }
            }
        }
    }
    #[test]
    fn nonfinite_upper_entry_rejected() {
        let mut a = [Z::ONE, Z::ZERO, Z::new(f64::INFINITY, 0.), Z::ONE];
        let result = panel(
            &mut a,
            2,
            &mut [0, 1],
            &mut [0, 1],
            2,
            true,
            &[1., 1.],
            None,
            &LuOptions::default(),
            &mut 0,
            None,
        );
        assert!(matches!(result, Err(LuError::NumericalBreakdown(_))));
    }
    #[test]
    fn delayed_panel_and_extend_add() {
        let mut buf = vec![Z::ZERO; 20];
        buf[0] = Z::from(1e-6);
        buf[2] = Z::new(1., 2.);
        buf[6] = Z::new(1., -1.);
        let mut r = [0, 1, 2, 3];
        let mut c = r;
        let k = panel(
            &mut buf,
            5,
            &mut r,
            &mut c,
            2,
            false,
            &[1.; 4],
            None,
            &LuOptions::default(),
            &mut 0,
            None,
        )
        .unwrap();
        assert_eq!(k, 1);
        assert_eq!(c[1], 0);
        assert_eq!(r[0], 1);
        for n in 0..130 {
            let mut v = vec![Z::ONE; n];
            extend_add(&mut v, &vec![Z::new(0., 2.); n]);
            assert_eq!(v, vec![Z::new(1., 2.); n])
        }
    }
    #[test]
    fn triangular_all_operations() {
        let n = 35;
        let ld = 37;
        let mut a = vec![Z::ZERO; ld * n];
        for j in 0..n {
            for i in 0..n {
                a[j * ld + i] = if i == j {
                    Z::new(2., -1.)
                } else {
                    Z::new(0.01, -0.005)
                }
            }
        }
        for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
            for lower in [false, true] {
                let mut tri = a.clone();
                for i in 0..n {
                    for j in 0..n {
                        if (lower && j > i) || (!lower && i > j) {
                            tri[j * ld + i] = Z::ZERO
                        } else if lower && i == j {
                            tri[j * ld + i] = Z::ONE
                        }
                    }
                }
                let x = vec![Z::new(-1., 2.); n];
                let mut rhs = vec![Z::ZERO; ld * 5];
                for col in rhs.chunks_mut(ld) {
                    zgemv(n, n, &tri, ld, &x, col, op)
                }
                ztrsm(n, 5, &a, ld, &mut rhs, ld, lower, op);
                for col in rhs.chunks(ld) {
                    for i in 0..n {
                        assert!((col[i] + x[i]).norm() < 1e-13)
                    }
                }
            }
        }
    }
}
