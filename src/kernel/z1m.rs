//! Induced complex GEMM (1m). Pack each complex column of A as the pair
//! [ar, ai] and [-ai, ar]. Interleaved B and C are already in the layout
//! of real matrices with twice as many rows. The packed product can use
//! the existing 24 x 8 real kernel, including its masked edges and prefetch.
use super::{
    DagPool, PackWorkspaceF64, SharedLeaseF64, SyncConstPtr, SyncMutPtr, TL_WS_F64,
    avx512_f64::{choose_tiles_avx512, pack_b_nn_8, run_rect_macro_tile},
};
use crate::C64 as Z;
use std::arch::x86_64::*;

// The scheduler passes the row and column counts of the induced REAL
// product. Each pair of real K-columns comes from one column of A.
// B and C already have the required layout. Slices of A may be partial.
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn pack_a32(
    m: usize,
    s0: usize,
    s1: usize,
    kc: usize,
    pc: usize,
    a: *const f32,
    lda: usize,
    out: *mut f32,
) {
    const WIDTH: usize = super::MR_AVX512_F32;
    debug_assert_eq!((pc | kc | m) % 2, 0);
    let sign = _mm512_set1_epi64(0x80000000);
    for s in s0..s1 {
        let lanes = (m - s * WIDTH).min(WIDTH);
        for p in (0..kc).step_by(2) {
            // SAFETY: pack iteration p owns two full aligned strips. Only
            // materialize input pointers to present rows of column (pc+p)/2.
            unsafe {
                let src = a.add(((pc + p) / 2) * lda + s * WIDTH);
                let dst = out.add((s * kc + p) * WIDTH);
                for i in [0, 16, 32] {
                    let v = if lanes >= i + 16 {
                        _mm512_loadu_ps(src.add(i))
                    } else if lanes > i {
                        _mm512_maskz_loadu_ps(((1u32 << (lanes - i)) - 1) as u16, src.add(i))
                    } else {
                        _mm512_setzero_ps()
                    };
                    let r = _mm512_permute_ps::<0xb1>(v);
                    let imag = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(r), sign));
                    _mm512_store_ps(dst.add(i), v);
                    _mm512_store_ps(dst.add(i + WIDTH), imag);
                }
            }
        }
    }
}

/// # Safety
/// Caller checked AVX-512F/FMA, m rows of A in k columns and k+m rows
/// of BC in n columns, all in complex pairs. A is disjoint from BC.
/// The leading dimension is in pairs. A and B are read-only and the
/// next m rows of each BC column are the only output. In lower mode
/// the upper part of this output is unspecified.
#[target_feature(enable = "avx512f,fma")]
pub(in crate::kernel) unsafe fn product32(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    bc: *mut f32,
    ld: usize,
    pool: Option<&DagPool>,
    lower: bool,
) {
    use super::{GemmLayout::Nn, avx512_f32::*};
    let (mr, kr, stride) = (2 * m, 2 * k, 2 * ld);
    let par =
        pool.filter(|p| p.num_threads() > 1 && mr.saturating_mul(n).saturating_mul(kr) >= 524_288);
    // SAFETY: above the kr boundary is B, below is C. The complex
    // specialization reads only k physical A columns for kr real ones.
    unsafe {
        if let Some(p) = par {
            gemm_sub_par_avx512_f32::<true, _>(
                Nn,
                mr,
                n,
                kr,
                a,
                stride,
                bc,
                stride,
                bc.add(kr),
                stride,
                lower,
                p.num_threads(),
                &|count, f| p.parallel_for_nested(count, f),
            );
        } else {
            gemm_sub_avx512_f32::<true>(
                Nn,
                mr,
                n,
                kr,
                a,
                stride,
                bc,
                stride,
                bc.add(kr),
                stride,
                lower,
            );
        }
    }
}

const MR: usize = 12;
const NR: usize = 8;
const KC: usize = 192;

#[target_feature(enable = "avx512f,fma")]
unsafe fn pack_a(m: usize, s0: usize, s1: usize, k: usize, a: *const Z, ld: usize, out: *mut f64) {
    // All output strips are padded to 24 real rows and start at a 64-byte boundary.
    let sign = _mm512_set_epi64(0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN);
    for s in s0..s1 {
        let rows = (m - s * MR).min(MR);
        for p in 0..k {
            // SAFETY: Each strip has 48 doubles per complex column. Only form
            // pointers into a partial input strip for lanes that are present.
            unsafe {
                let src = a.add(p * ld + s * MR).cast::<f64>();
                let dst = out.add((s * k + p) * 48);
                for i in [0, 8, 16] {
                    let v = if rows * 2 >= i + 8 {
                        _mm512_loadu_pd(src.add(i))
                    } else if rows * 2 > i {
                        _mm512_maskz_loadu_pd(((1u16 << (rows * 2 - i)) - 1) as u8, src.add(i))
                    } else {
                        _mm512_setzero_pd()
                    };
                    let rotated = _mm512_permute_pd::<0x55>(v);
                    let imag =
                        _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(rotated), sign));
                    _mm512_store_pd(dst.add(i), v);
                    _mm512_store_pd(dst.add(24 + i), imag);
                }
            }
        }
    }
}

// Mesh interiors often stay exactly real until a boundary term reaches
// the elimination tree. Test both operands on every eligible update.
// Even then C can be complex, so only change the real lanes of C.
unsafe fn real_panel(p: *const Z, ld: usize, m: usize, n: usize) -> bool {
    for j in 0..n {
        // SAFETY: the caller checked every logical column of this input.
        let col = unsafe { std::slice::from_raw_parts(p.add(j * ld), m) };
        if col.iter().any(|z| z.im != 0. || !z.re.is_finite()) {
            return false;
        }
    }
    true
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn real_product(
    m: usize,
    n: usize,
    k: usize,
    a: *const Z,
    la: usize,
    b: *const Z,
    lb: usize,
    c: *mut Z,
    lc: usize,
    pool: Option<&DagPool>,
    lower: bool,
) {
    use super::avx512_f64::uk_24x8_full;
    const ROWS: usize = 24;
    let (a, b, c) = (SyncConstPtr(a), SyncConstPtr(b), SyncMutPtr(c));
    let na = m.div_ceil(ROWS);
    let nb = n.div_ceil(NR);
    let tasks = pool.map_or(1, DagPool::num_threads).min(na.max(nb));
    let compute = |ws: &mut PackWorkspaceF64| {
        let pa = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(na, ROWS, k)));
        let pb = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(nb, NR, k)));
        let tiles = &mut ws.tiles;
        tiles.clear();
        for j in (0..nb).step_by(6) {
            let start = if lower { j * NR / ROWS } else { 0 };
            for i in (start..na).step_by(4) {
                tiles.push((i, na.min(i + 4), j, nb.min(j + 6)));
            }
        }
        let pack = |t: usize| {
            // SAFETY: strip offsets are in the leased buffers. Each
            // strip belongs to exactly one worker, including its padding.
            unsafe {
                let (a0, a1) = crate::parallel::split_range(t, na, tasks);
                for s in a0..a1 {
                    let rows = (m - s * ROWS).min(ROWS);
                    for p in 0..k {
                        let src = a.ptr().add(p * la + s * ROWS);
                        let dst = pa.ptr().add((s * k + p) * ROWS);
                        let mut i = 0;
                        while i + 8 <= rows {
                            let v = src.add(i).cast::<f64>();
                            let idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
                            let r = _mm512_permutex2var_pd(
                                _mm512_loadu_pd(v),
                                idx,
                                _mm512_loadu_pd(v.add(8)),
                            );
                            _mm512_store_pd(dst.add(i), r);
                            i += 8;
                        }
                        for q in i..ROWS {
                            *dst.add(q) = if q < rows { (*src.add(q)).re } else { 0. };
                        }
                    }
                }
                let (b0, b1) = crate::parallel::split_range(t, nb, tasks);
                for s in b0..b1 {
                    let cols = (n - s * NR).min(NR);
                    for p in 0..k {
                        let dst = pb.ptr().add((s * k + p) * NR);
                        for q in 0..NR {
                            *dst.add(q) = if q < cols {
                                (*b.ptr().add((s * NR + q) * lb + p)).re
                            } else {
                                0.
                            };
                        }
                    }
                }
            }
        };
        let run = |t: usize| {
            let (i0, end, j0, last) = tiles[t];
            for j in j0..last {
                for i in i0..end {
                    let mut delta = [0.; ROWS * NR];
                    // SAFETY: both full, padded input strips have been
                    // joined. The kernel writes only to the local array.
                    unsafe {
                        let ap = pa.ptr().add(i * ROWS * k);
                        let bp = pb.ptr().add(j * NR * k);
                        let next = if i + 1 < end { ap.add(ROWS * k) } else { ap };
                        uk_24x8_full(k, ap, bp, delta.as_mut_ptr(), ROWS, next);
                        // Only the live output rows and columns are touched.
                        let rows = (m - i * ROWS).min(ROWS);
                        for q in 0..(n - j * NR).min(NR) {
                            let col = c.ptr().add((j * NR + q) * lc + i * ROWS);
                            let mut r = 0;
                            while r + 4 <= rows {
                                let dst = col.add(r).cast::<f64>();
                                let x = _mm512_loadu_pd(dst);
                                let d =
                                    _mm512_maskz_loadu_pd(0x0f, delta.as_ptr().add(q * ROWS + r));
                                let lanes = _mm512_permutexvar_pd(
                                    _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3),
                                    d,
                                );
                                _mm512_storeu_pd(dst, _mm512_mask_add_pd(x, 0x55, x, lanes));
                                r += 4;
                            }
                            for p in r..rows {
                                (*col.add(p)).re += delta[q * ROWS + p];
                            }
                        }
                    }
                }
            }
        };
        if let Some(p) = pool {
            p.parallel_for_nested(tasks, pack);
            p.parallel_for_nested(tiles.len(), run);
        } else {
            pack(0);
            for t in 0..tiles.len() {
                run(t);
            }
        }
    };
    if pool.is_some() {
        compute(SharedLeaseF64::acquire().get_mut());
    } else {
        TL_WS_F64.with_borrow_mut(compute);
    }
}

/// # Safety
/// Caller checked AVX-512F/FMA and all three logical matrix footprints.
/// B and C may share a stride, but no element read from A or B may be
/// written through C. For a lower update entries above the diagonal are
/// scratch, including any full tiles touching the diagonal.
#[target_feature(enable = "avx512f,fma")]
pub(in crate::kernel) unsafe fn product(
    m: usize,
    n: usize,
    k: usize,
    a: *const Z,
    la: usize,
    b: *const Z,
    lb: usize,
    c: *mut Z,
    lc: usize,
    pool: Option<&DagPool>,
    lower: bool,
) {
    let nt = pool.map_or(1, DagPool::num_threads);
    let par = pool.filter(|_| {
        nt > 1 && m >= 72 && n >= 40 && m.saturating_mul(n).saturating_mul(k) >= 300_000
    });
    // SAFETY: validation only reads the two disjoint input footprints
    // and finishes before any tile writes to C.
    if m >= 72
        && n >= 40
        && (12..=KC).contains(&k)
        && unsafe { real_panel(b, lb, k, n) && real_panel(a, la, m, k) }
    {
        unsafe {
            real_product(m, n, k, a, la, b, lb, c, lc, par, lower);
        }
        return;
    }
    let na = m.div_ceil(MR);
    let nb = n.div_ceil(NR);
    let (a, b, c) = (SyncConstPtr(a), SyncConstPtr(b), SyncMutPtr(c));
    let (mc, nc) = choose_tiles_avx512(2 * m, n, 2 * k.min(KC), if par.is_some() { nt } else { 1 });
    let compute = |ws: &mut PackWorkspaceF64| {
        let pa = SyncMutPtr(ws.ensure_a(super::checked_pack_elems(na, 48, k.min(KC))));
        let pb = SyncMutPtr(ws.ensure_b(super::checked_pack_elems(nb, 16, k.min(KC))));
        let strips = if lower { (nc / NR).min(6) } else { nc / NR };
        let tiles = &mut ws.tiles;
        tiles.clear();
        for j in (0..nb).step_by(strips) {
            let first = if lower { j * NR / MR * (2 * MR) } else { 0 };
            for i in (first..2 * m).step_by(mc) {
                tiles.push((i, (i + mc).min(2 * m), j, (j + strips).min(nb)));
            }
        }
        let tasks = if par.is_some() { nt.min(na.max(nb)) } else { 1 };
        for pc in (0..k).step_by(KC) {
            let kc = (k - pc).min(KC);
            // SAFETY: Each task owns complete, disjoint packed strips. Both
            // buffers are leased until all output tiles have been joined.
            let pack = |t: usize| unsafe {
                let (i, end) = crate::parallel::split_range(t, na, tasks);
                if i < end {
                    pack_a(m, i, end, kc, a.ptr().add(pc * la), la, pa.ptr())
                }
                let (j, end) = crate::parallel::split_range(t, nb, tasks);
                if j < end {
                    pack_b_nn_8(n, j, end, 2 * kc, b.ptr().add(pc).cast(), 2 * lb, pb.ptr())
                }
            };
            let run = |t: usize| {
                let (i, end, j, last) = tiles[t];
                // SAFETY: Tile boundaries are multiples of 24 real rows and
                // 8 columns, except the masked final row and column strips.
                unsafe {
                    run_rect_macro_tile(
                        2 * kc,
                        2 * m,
                        n,
                        i,
                        end,
                        j,
                        last,
                        pa.ptr(),
                        pb.ptr(),
                        c.ptr().cast(),
                        2 * lc,
                    )
                }
            };
            if let Some(p) = par {
                p.parallel_for_nested(tasks, pack);
                p.parallel_for_nested(tiles.len(), run);
            } else {
                pack(0);
                for t in 0..tiles.len() {
                    run(t)
                }
            }
        }
    };
    if par.is_some() {
        compute(SharedLeaseF64::acquire().get_mut());
    } else {
        TL_WS_F64.with_borrow_mut(compute);
    }
}
