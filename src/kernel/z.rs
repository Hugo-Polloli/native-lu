//! Column-major complex dense primitives. All dimensions count complex numbers.
use super::{SimdLevel, active_simd_level};
#[path = "z32.rs"]
mod mixed;
#[path = "zreal.rs"]
mod real;
#[path = "z_rhs.rs"]
pub(crate) mod rhs;
pub(crate) use mixed::C32;
#[path = "z_load.rs"]
mod load;
pub(crate) use load::{Coefficients, Stored};
#[path = "z_sym.rs"]
mod symmetric;
use crate::numeric::multifrontal::*;
use crate::{C64 as Z, ComplexOp, LuError, LuOptions, parallel::DagPool};
pub(crate) use symmetric::{SymmetricScalar, symmetric_panel};

const KC: usize = 96;
thread_local! {
    // Take A and U out of TLS while a nested pool can execute another panel.
    static PACK_A: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    static PACK_B: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    static PANEL_U: std::cell::Cell<Vec<Z>> = const { std::cell::Cell::new(Vec::new()) };
}
// PACK_B and TRANSPOSE use fixed tiles of at most NC*KC and 192²
// complex elements. Bound the two buffers whose size grows with a front.
const RETAIN_BYTES: usize = 4 * 1024 * 1024;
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
        SimdLevel::Avx2 => (8, 3, x86::narrow),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => (4, 6, arm::neon),
        _ => (4, 4, scalar),
    }
}
pub(super) fn check<T>(m: usize, n: usize, a: &[T], ld: usize) {
    if n != 0 && m != 0 {
        assert!(ld >= m && a.len() >= super::gemm_avx512::required_col_major_len(m, n, ld));
    }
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
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && m >= 12 && n >= 4 && k >= 4 {
        // The public entry point checks extents and detects the ISA. A and B
        // are shared inputs, disjoint from the unique output slice.
        unsafe {
            super::gemm_avx512::z1m::product(
                m,
                n,
                k,
                a.as_ptr(),
                la,
                b.as_ptr(),
                lb,
                c.as_mut_ptr(),
                lc,
                pool,
                false,
            )
        }
        return;
    }
    let (mr, nr, micro) = kernel(level);
    if k < 5 || m < mr || n < nr || (cfg!(target_arch = "x86_64") && level == SimdLevel::Avx512) {
        for j in 0..n {
            super::zvec::sub_many(
                Coefficients::plain(a),
                la,
                &b[j * lb..j * lb + k],
                &mut c[j * lc..j * lc + m],
            );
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
        .chunks_mut(width.saturating_mul(lc))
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
                .chunks_mut(width.saturating_mul(lc))
                .take(n.div_ceil(width))
                .enumerate()
            {
                apply(j * width, chunk);
            }
        }
    }
    if pa.capacity() * size_of::<f64>() <= RETAIN_BYTES {
        PACK_A.set(pa);
    }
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
    // SAFETY: repr(C) pairs, disjoint slices, two f64 lanes per entry.
    unsafe {
        add_lanes(d, s, n);
    }
}

pub(crate) fn extend_add_real(dst: &mut [f64], src: &[f64]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: equally long disjoint slices, one f64 lane per entry.
    unsafe {
        add_lanes(dst.as_mut_ptr(), src.as_ptr(), src.len());
    }
}

// Both arguments must span n initialized, non-overlapping f64s.
#[inline]
unsafe fn add_lanes(d: *mut f64, s: *const f64, n: usize) {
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
fn at<T: Stored>(a: Coefficients<'_, T>, ld: usize, i: usize, j: usize, op: ComplexOp) -> Z {
    match op {
        ComplexOp::N => a.at(j * ld + i),
        ComplexOp::T => a.at(i * ld + j),
        ComplexOp::H => a.at(i * ld + j).conj(),
    }
}
/// y -= op(A) x
pub fn zgemv(m: usize, n: usize, a: &[Z], ld: usize, x: &[Z], y: &mut [Z], op: ComplexOp) {
    gemv(m, n, Coefficients::plain(a), ld, x, y, op)
}
fn gemv<T: Stored>(
    m: usize,
    n: usize,
    a: Coefficients<'_, T>,
    ld: usize,
    x: &[Z],
    y: &mut [Z],
    op: ComplexOp,
) {
    check(m, n, a.data, ld);
    let (r, s) = if op == ComplexOp::N { (m, n) } else { (n, m) };
    if r == 0 || s == 0 {
        return;
    }
    assert!(x.len() >= s && y.len() >= r, "short GEMV vector");
    if op == ComplexOp::N {
        super::zvec::sub_many(a, ld, &x[..s], &mut y[..r]);
    } else if op == ComplexOp::T {
        for i in 0..r {
            y[i] -= super::zvec::dot(a.slice(i * ld..i * ld + s), &x[..s]);
        }
    } else {
        for i in 0..r {
            let mut v = y[i];
            for j in 0..s {
                v -= at(a, ld, i, j, op) * x[j]
            }
            y[i] = v;
        }
    }
}
/// Solve with the implicit unit lower or explicit upper triangle of a packed LU panel.
pub fn ztrsv(n: usize, a: &[Z], ld: usize, x: &mut [Z], lower: bool, op: ComplexOp) {
    trsv(n, Coefficients::plain(a), ld, x, lower, op)
}
fn trsv<T: Stored>(
    n: usize,
    a: Coefficients<'_, T>,
    ld: usize,
    x: &mut [Z],
    lower: bool,
    op: ComplexOp,
) {
    check(n, n, a.data, ld);
    assert!(x.len() >= n, "short TRSV vector");
    let forward = lower == (op == ComplexOp::N);
    for k in 0..n {
        let j = if forward { k } else { n - 1 - k };
        if op == ComplexOp::T {
            let range = if forward { 0..j } else { j + 1..n };
            let v = super::zvec::dot(a.slice(j * ld + range.start..j * ld + range.end), &x[range]);
            x[j] -= v;
            if !lower {
                x[j] /= a.at(j * ld + j);
            }
            continue;
        }
        if !lower {
            x[j] /= at(a, ld, j, j, op)
        }
        let v = x[j];
        let range = if forward { j + 1..n } else { 0..j };
        if op == ComplexOp::N {
            super::zvec::sub_column(
                a.slice(j * ld + range.start..j * ld + range.end),
                &mut x[range],
                v,
            );
        } else {
            for i in range {
                x[i] -= at(a, ld, i, j, op) * v
            }
        }
    }
}
/// Divide the output into disjoint contiguous pieces. Each piece streams
/// the same input vector, with no atomics on factor data or solve values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_par<T: Stored>(
    m: usize,
    n: usize,
    a: Coefficients<'_, T>,
    ld: usize,
    x: &[Z],
    y: &mut [Z],
    op: ComplexOp,
    pool: Option<&DagPool>,
) {
    let len = if op == ComplexOp::N { m } else { n };
    let Some(pool) =
        pool.filter(|p| p.num_threads() > 1 && len >= 192 && m.saturating_mul(n) >= 96 * 1024)
    else {
        return gemv(m, n, a, ld, x, y, op);
    };
    check(m, n, a.data, ld);
    let stride = len.div_ceil(pool.num_threads()).next_multiple_of(16);
    crate::parallel::for_chunks_mut(pool, &mut y[..len], stride, |off, part| {
        if op == ComplexOp::N {
            gemv(part.len(), n, a.slice(off..), ld, x, part, op);
        } else {
            gemv(m, part.len(), a.slice(off * ld..), ld, x, part, op);
        }
    });
}

pub(crate) fn trsv_par<T: Stored>(
    n: usize,
    a: Coefficients<'_, T>,
    ld: usize,
    x: &mut [Z],
    lower: bool,
    op: ComplexOp,
    pool: Option<&DagPool>,
) {
    if n < 640 || pool.is_none_or(|p| p.num_threads() <= 1) {
        return trsv(n, a, ld, x, lower, op);
    }
    check(n, n, a.data, ld);
    assert!(x.len() >= n, "short TRSV vector");
    let forward = lower == (op == ComplexOp::N);
    let mut done = 0;
    while done < n {
        let w = 128.min(n - done);
        let start = if forward { done } else { n - done - w };
        trsv(
            w,
            a.slice(start * ld + start..),
            ld,
            &mut x[start..start + w],
            lower,
            op,
        );
        done += w;
        if done == n {
            break;
        }
        let (src, dst, row) = if forward {
            let (l, r) = x.split_at_mut(done);
            (&l[start..], r, done)
        } else {
            let (l, r) = x.split_at_mut(start);
            (&r[..w], l, 0)
        };
        if op == ComplexOp::N {
            gemv_par(
                n - done,
                w,
                a.slice(start * ld + row..),
                ld,
                src,
                dst,
                op,
                pool,
            );
        } else {
            gemv_par(
                w,
                n - done,
                a.slice(row * ld + start..),
                ld,
                src,
                dst,
                op,
                pool,
            );
        }
    }
}

/// C(m,n) -= A(k,m)^T B(k,n). Pack a bounded block of the left operand
/// for the ordinary GEMM. Small right-hand sides can stream the columns
/// directly through the transpose GEMV.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgemm_t(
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
    check(k, m, a, la);
    check(k, n, b, lb);
    check(m, n, c, lc);
    if n < 4 || k < 8 || m < 8 {
        for j in 0..n {
            zgemv(k, m, a, la, &b[j * lb..], &mut c[j * lc..], ComplexOp::T);
        }
        return;
    }
    const TILE: usize = 192;
    thread_local! {
        static TRANSPOSE: std::cell::Cell<Vec<Z>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut tile = TRANSPOSE.take();
    tile.resize(k.min(TILE) * m.min(TILE), Z::ZERO);
    for p0 in (0..k).step_by(TILE) {
        let w = (k - p0).min(TILE);
        for i0 in (0..m).step_by(TILE) {
            let h = (m - i0).min(TILE);
            for i in 0..h {
                let col = &a[(i0 + i) * la + p0..][..w];
                for (p, &x) in col.iter().enumerate() {
                    tile[p * h + i] = x;
                }
            }
            zgemm(h, n, w, &tile, h, &b[p0..], lb, &mut c[i0..], lc, pool);
        }
    }
    TRANSPOSE.set(tile);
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
    if n <= 16 || nrhs < 4 || op == ComplexOp::H {
        for j in 0..nrhs {
            ztrsv(n, a, ld, &mut b[j * lb..], lower, op)
        }
        return;
    }
    // A diagonal block is triangular. Its off-diagonal update is rectangular.
    let mut done = 0;
    let mut solved = Vec::new();
    let forward = lower == (op == ComplexOp::N);
    while done < n {
        let w = 16.min(n - done);
        let start = if forward { done } else { n - done - w };
        solved.clear();
        for j in 0..nrhs {
            let col = &mut b[j * lb + start..j * lb + start + w];
            ztrsv(w, &a[start * ld + start..], ld, col, lower, op);
            if !lower || op != ComplexOp::N {
                solved.extend_from_slice(col);
            }
        }
        done += w;
        if done < n {
            if op == ComplexOp::T {
                let row = if forward { done } else { 0 };
                zgemm_t(
                    n - done,
                    nrhs,
                    w,
                    &a[row * ld + start..],
                    ld,
                    &solved,
                    w,
                    &mut b[row..],
                    lb,
                    None,
                );
                continue;
            }
            if lower {
                update_below(
                    n - done,
                    nrhs,
                    w,
                    &a[start * ld + done..],
                    ld,
                    &mut b[start..],
                    lb,
                    None,
                );
                continue;
            }
            let row = 0;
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
    let t = crate::numeric::perturbation_floor(opts.small_pivot_tol, scale)?;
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

// The right panel and its Schur complement share columns. Only disjoint
// logical rows are accessed. On AVX-512 the 1m packer reads those rows
// directly, avoiding a separate U copy for every panel.
#[allow(clippy::too_many_arguments)]
fn update_below(
    m: usize,
    n: usize,
    k: usize,
    left: &[Z],
    la: usize,
    right: &mut [Z],
    ld: usize,
    pool: Option<&DagPool>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check(m, k, left, la);
    check(
        k.checked_add(m).expect("panel height overflow"),
        n,
        right,
        ld,
    );
    #[cfg(target_arch = "x86_64")]
    if active_simd_level() == SimdLevel::Avx512 && m >= 12 && n >= 4 && k >= 4 {
        let p = right.as_mut_ptr();
        // SAFETY: [0,k) is read-only and [k,k+m) is written in each
        // column. ld >= k+m. Both raw pointers come from the unique slice.
        unsafe {
            super::gemm_avx512::z1m::product(
                m,
                n,
                k,
                left.as_ptr(),
                la,
                p,
                ld,
                p.add(k),
                ld,
                pool,
                false,
            )
        }
        return;
    }
    if k < 5 || n < 4 || m < 8 {
        for col in right.chunks_mut(ld).take(n) {
            let (top, bot) = col.split_at_mut(k);
            zgemv(m, k, left, la, top, bot, ComplexOp::N);
        }
        return;
    }
    let mut u = PANEL_U.take();
    u.clear();
    u.reserve(k * n);
    for col in right.chunks(ld).take(n) {
        u.extend_from_slice(&col[..k])
    }
    zgemm(m, n, k, left, la, &u, k, &mut right[k..], ld, pool);
    if u.capacity() * size_of::<Z>() <= RETAIN_BYTES {
        PANEL_U.set(u);
    }
}

// Solve the block row once, then update all rows below it. Inner panels
// cover only the remaining columns of the current wide block.
fn finish_panel(
    a: &mut [Z],
    ld: usize,
    m: usize,
    start: usize,
    end: usize,
    cols: std::ops::Range<usize>,
    pool: Option<&DagPool>,
) {
    if start == end || cols.is_empty() {
        return;
    }
    let width = end - start;
    let n = cols.len();
    let (left, rest) = a.split_at_mut(cols.start * ld);
    let right = &mut rest[start..(n - 1) * ld + m];
    let l = &left[start * ld + start..];
    if let Some(p) = pool.filter(|p| p.num_threads() > 1 && n >= 64 && width * n >= 6144) {
        let size = n
            .div_ceil(p.num_threads() * 2)
            .clamp(24, 128)
            .next_multiple_of(8);
        crate::parallel::for_chunks_mut(p, right, size.saturating_mul(ld), |off, chunk| {
            ztrsm(
                width,
                (n - off / ld).min(size),
                l,
                ld,
                chunk,
                ld,
                true,
                ComplexOp::N,
            )
        });
    } else {
        ztrsm(width, n, l, ld, right, ld, true, ComplexOp::N);
    }
    update_below(m - end, n, width, &l[width..], ld, right, ld, pool);
}

fn swap_columns<T>(a: &mut [T], ld: usize, m: usize, first: usize, second: usize) {
    if first == second {
        return;
    }
    let (left, right) = a.split_at_mut(second * ld);
    left[first * ld..first * ld + m].swap_with_slice(&mut right[..m]);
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
    panel_from(
        f, ld, rows, cols, candidates, root, scale, row_max, opts, tiny, pool, 0,
    )
}

// Both precisions use the same threshold pivot selection, row permutations,
// and block delay protocol. Only column arithmetic and updates differ.
pub(crate) trait PivotScalar: Copy + Default {
    // Scale stored multipliers and inversely scale U. The default is
    // ordinary LU, including all double-precision and real kernels.
    const L_SCALE: f64 = 1.;
    #[inline]
    fn upper(self) -> Self {
        self
    }
    fn wide(self) -> Z;
    fn protected(self, scale: f64, opts: &LuOptions, tiny: &mut usize) -> Result<Self, LuError>;
    fn subtract(x: &[Self], y: &mut [Self], alpha: Self);
    fn divide(x: &mut [Self], alpha: Self);
    fn finish(
        f: &mut [Self],
        ld: usize,
        m: usize,
        start: usize,
        end: usize,
        cols: std::ops::Range<usize>,
        pool: Option<&DagPool>,
    );
}

impl PivotScalar for Z {
    #[inline]
    fn wide(self) -> Z {
        self
    }
    fn protected(self, scale: f64, opts: &LuOptions, tiny: &mut usize) -> Result<Self, LuError> {
        guard(self, scale, opts, tiny)
    }
    #[inline]
    fn subtract(x: &[Self], y: &mut [Self], alpha: Self) {
        super::zvec::sub(x, y, alpha)
    }
    #[inline]
    fn divide(x: &mut [Self], alpha: Self) {
        super::zvec::divide(x, alpha)
    }
    fn finish(
        f: &mut [Self],
        ld: usize,
        m: usize,
        start: usize,
        end: usize,
        cols: std::ops::Range<usize>,
        pool: Option<&DagPool>,
    ) {
        finish_panel(f, ld, m, start, end, cols, pool)
    }
}

// abs1 is nonnegative, so the bit order agrees with its numeric
// order. A maximum reduction avoids a branch for every candidate.
// Infinite sums can still come from finite components. Rescale only
// in that exceptional case and reject actual non-finite arithmetic.
#[inline]
fn column_max<T: PivotScalar>(col: &[T]) -> Result<(f64, bool), LuError> {
    let peak = col
        .iter()
        .map(|&z| z.wide().abs1().to_bits())
        .max()
        .unwrap_or(0);
    if peak < f64::INFINITY.to_bits() {
        return Ok((f64::from_bits(peak), false));
    }
    if col.iter().any(|&z| !z.wide().is_finite()) {
        return Err(LuError::NumericalBreakdown("nonfinite front".into()));
    }
    Ok((
        col.iter()
            .map(|&z| (z.wide() * 0.5).abs1())
            .fold(0., f64::max),
        true,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn panel_from<T: PivotScalar>(
    f: &mut [T],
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
    mut k: usize,
) -> Result<usize, LuError> {
    let m = rows.len();
    check(m, m, f, ld);
    assert_eq!(m, cols.len());
    assert!(candidates <= m);
    let mut col = vec![T::default(); m];
    let mut end = candidates;
    while k < end {
        let block = k;
        let limit = (k + if m - k >= 256 { 96 } else { 32 }).min(end);
        let mut active = limit;
        while k < active {
            let start = k;
            while k < active && k < start + 16 {
                col[start..].copy_from_slice(&f[k * ld + start..k * ld + m]);
                for j in start..k {
                    let x = col[j].upper();
                    col[j] = x;
                    T::subtract(&f[j * ld + j + 1..j * ld + m], &mut col[j + 1..], x);
                }
                if col[start..k].iter().any(|z| !z.wide().is_finite()) {
                    return Err(LuError::NumericalBreakdown("nonfinite front".into()));
                }
                let (max, half) = column_max(&col[k..])?;
                let mag = |z: T| {
                    if half {
                        (z.wide() * 0.5).abs1()
                    } else {
                        z.wide().abs1()
                    }
                };
                let threshold = max * opts.pivot_tol;
                let mut best = k;
                let mut value = mag(col[k]);
                if value < threshold || col[k].wide() == Z::ZERO {
                    for i in k + 1..candidates {
                        let a = mag(col[i]);
                        if a > value {
                            value = a;
                            best = i;
                        }
                    }
                }
                if !root && (mag(col[best]) < threshold || col[best].wide() == Z::ZERO) {
                    active -= 1;
                    cols.swap(k, active);
                    swap_columns(f, ld, m, k, active);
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
                let piv = col[k].protected(reference, opts, tiny)?.upper();
                col[k] = piv;
                T::divide(&mut col[k + 1..], piv);
                f[k * ld + start..k * ld + m].copy_from_slice(&col[start..]);
                k += 1;
            }
            T::finish(f, ld, m, start, k, k..limit, pool);
        }
        T::finish(f, ld, m, block, k, limit..m, pool);
        // Delays within this block have already received every inner
        // update. Move them after the still-untouched candidates only now.
        let delayed = limit - k;
        for i in 0..delayed.min(end - limit) {
            let (a, b) = (k + i, end - 1 - i);
            cols.swap(a, b);
            swap_columns(f, ld, m, a, b);
        }
        end -= delayed;
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_column_allows_any_legal_stride_and_checks_lengths_up_front() {
        let diag = [Z::new(1., 1.)];
        for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
            let b = if op == ComplexOp::H {
                diag[0].conj()
            } else {
                diag[0]
            };
            let mut x = [b];
            ztrsv(1, &diag, usize::MAX, &mut x, false, op);
            assert_eq!(x, [Z::ONE]);
            let mut y = [b];
            zgemv(1, 1, &diag, usize::MAX, &x, &mut y, op);
            assert_eq!(y, [Z::ZERO]);
            ztrsm(1, 1, &diag, usize::MAX, &mut [b], usize::MAX, false, op);
            let mut dst = [Z::ONE];
            let matrix = [Z::new(2., 0.); 4];
            let z = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                zgemv(2, 2, &matrix, 2, &[Z::ONE; 2], &mut dst, op)
            }));
            assert!(z.is_err());
            assert_eq!(dst, [Z::ONE]);
            let z = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ztrsv(2, &matrix, 2, &mut dst, false, op)
            }));
            assert!(z.is_err());
            assert_eq!(dst, [Z::ONE]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lower_updates_on_shared_columns_preserve_inputs_and_padding() {
        if active_simd_level() != SimdLevel::Avx512 {
            return;
        }
        let pool = DagPool::new(2);
        for (n, k) in [(73, 13), (131, 64), (153, 197)] {
            let ld = n + k + 5;
            for real in [true, false] {
                let make = |p: usize| {
                    Z::new(
                        (p % 13) as f64 / 8. - 1.,
                        if real { 0. } else { (p % 17) as f64 / 8. - 1. },
                    )
                };
                let a = (0..(k - 1) * ld + n).map(make).collect::<Vec<_>>();
                let mut bc = (0..(n - 1) * ld + n + k)
                    .map(|p| make(p + 11))
                    .collect::<Vec<_>>();
                for j in 0..n {
                    for i in 0..n {
                        bc[j * ld + k + i].im += 0.125;
                    }
                }
                let orig = bc.clone();
                let p = bc.as_mut_ptr();
                // SAFETY: n rows of each A column and k+n rows of BC checked
                // by construction. The output follows the input rows.
                unsafe {
                    crate::kernel::gemm_avx512::z1m::product(
                        n,
                        n,
                        k,
                        a.as_ptr(),
                        ld,
                        p,
                        ld,
                        p.add(k),
                        ld,
                        Some(&pool),
                        true,
                    );
                }
                for j in 0..n {
                    let off = j * ld;
                    assert_eq!(&bc[off..off + k], &orig[off..off + k]);
                    if j + 1 < n {
                        assert_eq!(&bc[off + k + n..off + ld], &orig[off + k + n..off + ld]);
                    }
                    for i in j..n {
                        let mut want = orig[off + k + i];
                        for p in 0..k {
                            want -= a[p * ld + i] * orig[off + p];
                        }
                        assert_eq!(bc[off + k + i], want, "n={n} k={k} i={i} j={j} real={real}");
                    }
                }
            }
        }
    }

    #[test]
    fn pivot_scan_distinguishes_overflowed_norms_from_invalid_components() {
        let v = [Z::ZERO, Z::new(f64::MAX, -f64::MAX)];
        assert_eq!(column_max(&v).unwrap(), (f64::MAX, true));
        assert_eq!(
            column_max(&[Z::new(1., -2.), Z::new(-4., 1.)]).unwrap(),
            (5., false)
        );
        for x in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(column_max(&[v[1], Z::new(0., x)]).is_err());
        }
    }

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
            (83, 87, 203),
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
    fn exact_real_updates_preserve_imaginary_output_and_partial_tiles() {
        let pool = DagPool::new(2);
        for (m, n, k) in [(73, 41, 12), (235, 133, 64), (143, 93, 191)] {
            let ld = m + 5;
            let make = |i: usize| Z::from((i as f64 * 1.72).cos());
            let mut a: Vec<_> = (0..ld * k).map(make).collect();
            let b: Vec<_> = (0..k * n).map(make).collect();
            for complex in [false, true] {
                if complex {
                    a[(k - 1) * ld + m - 1].im = 1e-4;
                }
                let mut expected = vec![Z::new(1.7, -0.13); ld * n + 1];
                let mut actual = expected.clone();
                update(
                    m,
                    n,
                    k,
                    &a,
                    ld,
                    &b,
                    k,
                    &mut expected,
                    ld,
                    SimdLevel::Scalar,
                    None,
                );
                zgemm(m, n, k, &a, ld, &b, k, &mut actual, ld, Some(&pool));
                for (got, want) in actual.iter().zip(&expected) {
                    assert!((*got - *want).norm() < 1e-12);
                    if !complex {
                        assert_eq!(got.im.to_bits(), want.im.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn blocked_panels_reconstruct_after_delays_and_root_pivoting() {
        let pool = DagPool::new(2);
        for (m, candidates, symmetric, root) in [
            (277usize, 211usize, false, false),
            (131, 131, true, true),
            (402, 143, true, false),
        ] {
            let ld = m + 5;
            let pad = Z::new(8.9, -1.7);
            let mut a = vec![pad; m * ld + 17];
            for j in 0..m {
                for i in 0..m {
                    let ix = i.min(j) * m + i.max(j);
                    let im = if symmetric { ix } else { i * m + j };
                    a[j * ld + i] = if i == j {
                        Z::new(2., 0.4)
                    } else {
                        Z::new(0.0007 * (ix as f64).sin(), 0.0004 * (im as f64).cos())
                    };
                }
            }
            let weak = [
                11, 39, 73, 91, 92, 93, 94, 95, 96, 98, 133, 159, 187, 190, 195, 207,
            ];
            for (p, &j) in weak.iter().enumerate() {
                if j >= candidates {
                    continue;
                }
                let i = m - 1 - p;
                a[j * ld + j] = Z::from(1e-10);
                a[j * ld + i] = Z::new(1.7, 0.2);
                if symmetric {
                    a[i * ld + j] = a[j * ld + i];
                }
            }
            let original = a.clone();
            if symmetric {
                for j in 0..m {
                    a[j * ld..j * ld + j].fill(Z::ZERO);
                }
            }
            let mut rows: Vec<_> = (0..m).collect();
            let mut cols = rows.clone();
            let scale = vec![3.; m];
            let opts = LuOptions::default();
            let (k, implicit) = if symmetric {
                symmetric_panel::<_, false>(
                    &mut a[..ld * m],
                    ld,
                    &mut rows,
                    &mut cols,
                    candidates,
                    root,
                    &scale,
                    None,
                    &opts,
                    &mut 0,
                    &pool,
                )
                .unwrap()
            } else {
                (
                    panel(
                        &mut a,
                        ld,
                        &mut rows,
                        &mut cols,
                        candidates,
                        root,
                        &scale,
                        None,
                        &opts,
                        &mut 0,
                        Some(&pool),
                    )
                    .unwrap(),
                    false,
                )
            };
            assert_eq!(implicit, symmetric && !root);
            assert_eq!(
                k,
                if root {
                    m
                } else {
                    candidates - weak.iter().filter(|&&c| c < candidates).count()
                }
            );
            for j in 0..m {
                assert!(a[j * ld + m..(j + 1) * ld].iter().all(|&x| x == pad));
                for i in 0..m {
                    if i % 7 != 0 && j % 13 != 0 && i != j {
                        continue;
                    }
                    let mut z = if i >= k && j >= k {
                        if implicit && i < j {
                            a[i * ld + j]
                        } else {
                            a[j * ld + i]
                        }
                    } else {
                        Z::ZERO
                    };
                    for p in 0..k.min(i + 1).min(j + 1) {
                        let l = if i == p { Z::ONE } else { a[p * ld + i] };
                        let u = if implicit && j > p {
                            a[p * ld + p] * a[p * ld + j]
                        } else {
                            a[j * ld + p]
                        };
                        z += l * u;
                    }
                    assert!(
                        (z - original[cols[j] * ld + rows[i]]).norm() < 1e-12,
                        "{i} {j} {k} {implicit}"
                    );
                }
            }
            assert!(a[m * ld..].iter().all(|&x| x == pad));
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
