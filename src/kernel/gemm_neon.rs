//! AArch64 NEON BLIS GEMM backend (`C <- C - op(A) * op(B)`) for `f64` and `f32`.
//!
//! - FP64: `8x6` register-blocked microkernel (`24` Q-reg accumulators, `4` A-regs, streamed B-pair
//!   loads, `4x` K-unroll, `MC=128`, `NC=240`, `KC=128`).
//! - FP32: `12x8` register-blocked microkernel (`24` Q-reg accumulators, `3` A-regs, streamed B-quad
//!   loads, `4x` K-unroll, `MC=192`, `NC=256`, `KC=256`).
//!
//! All matrices are column-major. Zero external dependencies, zero OOB reads/writes.

use std::arch::aarch64::*;

use super::{
    GemmLayout, SharedLeaseF32, SharedLeaseF64, SyncConstPtr, SyncMutPtr, TL_WS_F32, TL_WS_F64,
};

const MR_NEON_F64: usize = 8;
const NR_NEON_F64: usize = 6;
const MC_NEON_F64: usize = 128;
const NC_NEON_F64: usize = 240;
const KC_NEON_F64: usize = 128;

const MR_NEON_F32: usize = 12;
const NR_NEON_F32: usize = 8;
const MC_NEON_F32: usize = 192;
const NC_NEON_F32: usize = 256;
const KC_NEON_F32: usize = 256;

#[inline]
fn checked_pack_elems(strips: usize, block: usize, kc: usize) -> usize {
    strips
        .checked_mul(block)
        .and_then(|v| v.checked_mul(kc))
        .expect("NEON GEMM packed buffer size overflow")
}

// ============================================================================
// NEON FP64 Backend (8x6 Microkernel)
// ============================================================================

#[target_feature(enable = "neon")]
unsafe fn pack_a_8_f64(
    layout: GemmLayout,
    m: usize,
    s0: usize,
    s1: usize,
    kc: usize,
    pc: usize,
    a: *const f64,
    lda: usize,
    dst_base: *mut f64,
) {
    for st in s0..s1 {
        let ir = st * MR_NEON_F64;
        let rem = (m - ir).min(MR_NEON_F64);
        let mut dst = unsafe { dst_base.add(st * kc * MR_NEON_F64) };
        match layout {
            GemmLayout::Nn | GemmLayout::Nt => {
                let a_p = unsafe { a.add(pc * lda + ir) };
                if rem == MR_NEON_F64 {
                    for p in 0..kc {
                        unsafe {
                            let src = a_p.add(p * lda);
                            vst1q_f64(dst, vld1q_f64(src));
                            vst1q_f64(dst.add(2), vld1q_f64(src.add(2)));
                            vst1q_f64(dst.add(4), vld1q_f64(src.add(4)));
                            vst1q_f64(dst.add(6), vld1q_f64(src.add(6)));
                            dst = dst.add(MR_NEON_F64);
                        }
                    }
                } else {
                    for p in 0..kc {
                        unsafe {
                            let src = a_p.add(p * lda);
                            let mut r = 0usize;
                            while r + 2 <= rem {
                                vst1q_f64(dst.add(r), vld1q_f64(src.add(r)));
                                r += 2;
                            }
                            while r < rem {
                                *dst.add(r) = *src.add(r);
                                r += 1;
                            }
                            for z in rem..MR_NEON_F64 {
                                *dst.add(z) = 0.0;
                            }
                            dst = dst.add(MR_NEON_F64);
                        }
                    }
                }
            }
            GemmLayout::Tn => {
                for p in 0..kc {
                    unsafe {
                        for r in 0..rem {
                            *dst.add(r) = *a.add((ir + r) * lda + pc + p);
                        }
                        for z in rem..MR_NEON_F64 {
                            *dst.add(z) = 0.0;
                        }
                        dst = dst.add(MR_NEON_F64);
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn pack_b_6_f64(
    layout: GemmLayout,
    n: usize,
    s0: usize,
    s1: usize,
    kc: usize,
    pc: usize,
    b: *const f64,
    ldb: usize,
    dst_base: *mut f64,
) {
    for st in s0..s1 {
        let jr = st * NR_NEON_F64;
        let rem = (n - jr).min(NR_NEON_F64);
        let mut dst = unsafe { dst_base.add(st * kc * NR_NEON_F64) };
        match layout {
            GemmLayout::Nn | GemmLayout::Tn => {
                for p in 0..kc {
                    unsafe {
                        for jj in 0..rem {
                            *dst.add(jj) = *b.add((jr + jj) * ldb + pc + p);
                        }
                        for z in rem..NR_NEON_F64 {
                            *dst.add(z) = 0.0;
                        }
                        dst = dst.add(NR_NEON_F64);
                    }
                }
            }
            GemmLayout::Nt => {
                let b_p = unsafe { b.add(pc * ldb + jr) };
                if rem == NR_NEON_F64 {
                    for p in 0..kc {
                        unsafe {
                            let src = b_p.add(p * ldb);
                            vst1q_f64(dst, vld1q_f64(src));
                            vst1q_f64(dst.add(2), vld1q_f64(src.add(2)));
                            vst1q_f64(dst.add(4), vld1q_f64(src.add(4)));
                            dst = dst.add(NR_NEON_F64);
                        }
                    }
                } else {
                    for p in 0..kc {
                        unsafe {
                            let src = b_p.add(p * ldb);
                            let mut jj = 0usize;
                            while jj + 2 <= rem {
                                vst1q_f64(dst.add(jj), vld1q_f64(src.add(jj)));
                                jj += 2;
                            }
                            while jj < rem {
                                *dst.add(jj) = *src.add(jj);
                                jj += 1;
                            }
                            for z in rem..NR_NEON_F64 {
                                *dst.add(z) = 0.0;
                            }
                            dst = dst.add(NR_NEON_F64);
                        }
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn uk_8x6_full_f64(
    kc: usize,
    mut ap: *const f64,
    mut bp: *const f64,
    c: *mut f64,
    ldc: usize,
) {
    unsafe {
        let c0 = c;
        let c1 = c.add(ldc);
        let c2 = c.add(2 * ldc);
        let c3 = c.add(3 * ldc);
        let c4 = c.add(4 * ldc);
        let c5 = c.add(5 * ldc);

        let mut c00 = vld1q_f64(c0);
        let mut c10 = vld1q_f64(c0.add(2));
        let mut c20 = vld1q_f64(c0.add(4));
        let mut c30 = vld1q_f64(c0.add(6));

        let mut c01 = vld1q_f64(c1);
        let mut c11 = vld1q_f64(c1.add(2));
        let mut c21 = vld1q_f64(c1.add(4));
        let mut c31 = vld1q_f64(c1.add(6));

        let mut c02 = vld1q_f64(c2);
        let mut c12 = vld1q_f64(c2.add(2));
        let mut c22 = vld1q_f64(c2.add(4));
        let mut c32 = vld1q_f64(c2.add(6));

        let mut c03 = vld1q_f64(c3);
        let mut c13 = vld1q_f64(c3.add(2));
        let mut c23 = vld1q_f64(c3.add(4));
        let mut c33 = vld1q_f64(c3.add(6));

        let mut c04 = vld1q_f64(c4);
        let mut c14 = vld1q_f64(c4.add(2));
        let mut c24 = vld1q_f64(c4.add(4));
        let mut c34 = vld1q_f64(c4.add(6));

        let mut c05 = vld1q_f64(c5);
        let mut c15 = vld1q_f64(c5.add(2));
        let mut c25 = vld1q_f64(c5.add(4));
        let mut c35 = vld1q_f64(c5.add(6));

        macro_rules! step_f64 {
            () => {{
                let a0 = vld1q_f64(ap);
                let a1 = vld1q_f64(ap.add(2));
                let a2 = vld1q_f64(ap.add(4));
                let a3 = vld1q_f64(ap.add(6));

                let b01 = vld1q_f64(bp);
                c00 = vfmsq_laneq_f64::<0>(c00, a0, b01);
                c10 = vfmsq_laneq_f64::<0>(c10, a1, b01);
                c20 = vfmsq_laneq_f64::<0>(c20, a2, b01);
                c30 = vfmsq_laneq_f64::<0>(c30, a3, b01);
                c01 = vfmsq_laneq_f64::<1>(c01, a0, b01);
                c11 = vfmsq_laneq_f64::<1>(c11, a1, b01);
                c21 = vfmsq_laneq_f64::<1>(c21, a2, b01);
                c31 = vfmsq_laneq_f64::<1>(c31, a3, b01);

                let b23 = vld1q_f64(bp.add(2));
                c02 = vfmsq_laneq_f64::<0>(c02, a0, b23);
                c12 = vfmsq_laneq_f64::<0>(c12, a1, b23);
                c22 = vfmsq_laneq_f64::<0>(c22, a2, b23);
                c32 = vfmsq_laneq_f64::<0>(c32, a3, b23);
                c03 = vfmsq_laneq_f64::<1>(c03, a0, b23);
                c13 = vfmsq_laneq_f64::<1>(c13, a1, b23);
                c23 = vfmsq_laneq_f64::<1>(c23, a2, b23);
                c33 = vfmsq_laneq_f64::<1>(c33, a3, b23);

                let b45 = vld1q_f64(bp.add(4));
                c04 = vfmsq_laneq_f64::<0>(c04, a0, b45);
                c14 = vfmsq_laneq_f64::<0>(c14, a1, b45);
                c24 = vfmsq_laneq_f64::<0>(c24, a2, b45);
                c34 = vfmsq_laneq_f64::<0>(c34, a3, b45);
                c05 = vfmsq_laneq_f64::<1>(c05, a0, b45);
                c15 = vfmsq_laneq_f64::<1>(c15, a1, b45);
                c25 = vfmsq_laneq_f64::<1>(c25, a2, b45);
                c35 = vfmsq_laneq_f64::<1>(c35, a3, b45);

                ap = ap.add(MR_NEON_F64);
                bp = bp.add(NR_NEON_F64);
            }};
        }

        let mut p = kc;
        while p >= 4 {
            step_f64!();
            step_f64!();
            step_f64!();
            step_f64!();
            p -= 4;
        }
        while p > 0 {
            step_f64!();
            p -= 1;
        }

        vst1q_f64(c0, c00);
        vst1q_f64(c0.add(2), c10);
        vst1q_f64(c0.add(4), c20);
        vst1q_f64(c0.add(6), c30);

        vst1q_f64(c1, c01);
        vst1q_f64(c1.add(2), c11);
        vst1q_f64(c1.add(4), c21);
        vst1q_f64(c1.add(6), c31);

        vst1q_f64(c2, c02);
        vst1q_f64(c2.add(2), c12);
        vst1q_f64(c2.add(4), c22);
        vst1q_f64(c2.add(6), c32);

        vst1q_f64(c3, c03);
        vst1q_f64(c3.add(2), c13);
        vst1q_f64(c3.add(4), c23);
        vst1q_f64(c3.add(6), c33);

        vst1q_f64(c4, c04);
        vst1q_f64(c4.add(2), c14);
        vst1q_f64(c4.add(4), c24);
        vst1q_f64(c4.add(6), c34);

        vst1q_f64(c5, c05);
        vst1q_f64(c5.add(2), c15);
        vst1q_f64(c5.add(4), c25);
        vst1q_f64(c5.add(6), c35);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn uk_8x6_edge_f64(
    kc: usize,
    ap: *const f64,
    bp: *const f64,
    c: *mut f64,
    ldc: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut scratch = [0.0f64; MR_NEON_F64 * NR_NEON_F64];
    unsafe {
        for jj in 0..nr_eff {
            let src = c.add(jj * ldc);
            let dst = scratch.as_mut_ptr().add(jj * MR_NEON_F64);
            for ii in 0..mr_eff {
                *dst.add(ii) = *src.add(ii);
            }
        }
        uk_8x6_full_f64(kc, ap, bp, scratch.as_mut_ptr(), MR_NEON_F64);
        for jj in 0..nr_eff {
            let src = scratch.as_ptr().add(jj * MR_NEON_F64);
            let dst = c.add(jj * ldc);
            for ii in 0..mr_eff {
                *dst.add(ii) = *src.add(ii);
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn run_tile_neon_f64(
    kc: usize,
    m: usize,
    n: usize,
    ic0: usize,
    ic1: usize,
    js0: usize,
    js1: usize,
    pa: *const f64,
    pb: *const f64,
    c: *mut f64,
    ldc: usize,
) {
    let is0 = ic0 / MR_NEON_F64;
    let is1 = ic1.div_ceil(MR_NEON_F64);
    for js in js0..js1 {
        let jg = js * NR_NEON_F64;
        let nr_eff = (n - jg).min(NR_NEON_F64);
        let bp = unsafe { pb.add(js * NR_NEON_F64 * kc) };
        for is in is0..is1 {
            let ig = is * MR_NEON_F64;
            let mr_eff = (m - ig).min(MR_NEON_F64);
            let ap = unsafe { pa.add(is * MR_NEON_F64 * kc) };
            let ct = unsafe { c.add(jg * ldc + ig) };
            if mr_eff == MR_NEON_F64 && nr_eff == NR_NEON_F64 {
                unsafe { uk_8x6_full_f64(kc, ap, bp, ct, ldc) };
            } else {
                unsafe { uk_8x6_edge_f64(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn gemm_sub_neon_f64(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    TL_WS_F64.with(|cell| {
        let mut ws = cell.borrow_mut();
        let n_a = m.div_ceil(MR_NEON_F64);
        let n_b = n.div_ceil(NR_NEON_F64);
        let slab_strips = (NC_NEON_F64 / NR_NEON_F64).max(1);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_NEON_F64);
            let pa = ws.ensure_a(checked_pack_elems(n_a, MR_NEON_F64, kc));
            let pb = ws.ensure_b(checked_pack_elems(n_b, NR_NEON_F64, kc));
            unsafe {
                pack_a_8_f64(layout, m, 0, n_a, kc, pc, a, lda, pa);
                pack_b_6_f64(layout, n, 0, n_b, kc, pc, b, ldb, pb);
                let mut js0 = 0usize;
                while js0 < n_b {
                    let js1 = (js0 + slab_strips).min(n_b);
                    let mut ic = 0usize;
                    while ic < m {
                        let ic1 = (ic + MC_NEON_F64).min(m);
                        run_tile_neon_f64(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                        ic = ic1;
                    }
                    js0 = js1;
                }
            }
            pc += kc;
        }
    });
}

#[target_feature(enable = "neon")]
pub unsafe fn gemm_sub_par_neon_f64<P>(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
    nt: usize,
    par_for: &P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    let a_s = SyncConstPtr(a);
    let b_s = SyncConstPtr(b);
    let c_s = SyncMutPtr(c);
    let mut lease = SharedLeaseF64::acquire();
    let ws = lease.get_mut();
    let n_a = m.div_ceil(MR_NEON_F64);
    let n_b = n.div_ceil(NR_NEON_F64);
    let slab_strips = (96usize / NR_NEON_F64).max(1);
    let num_jslabs = n_b.div_ceil(slab_strips);

    ws.tiles.clear();
    for jsb in 0..num_jslabs {
        let js0 = jsb * slab_strips;
        let js1 = (js0 + slab_strips).min(n_b);
        let mut ic = 0usize;
        while ic < m {
            let ic1 = (ic + MC_NEON_F64).min(m);
            ws.tiles.push((ic, ic1, js0, js1));
            ic = ic1;
        }
    }

    let kc_step = KC_NEON_F64.min(k);
    let pa_s = SyncMutPtr(ws.ensure_a(checked_pack_elems(n_a, MR_NEON_F64, kc_step)));
    let pb_s = SyncMutPtr(ws.ensure_b(checked_pack_elems(n_b, NR_NEON_F64, kc_step)));
    let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
    let pack_tasks = nt.max(1);

    let mut pc = 0usize;
    while pc < k {
        let kc = (k - pc).min(kc_step);
        par_for(pack_tasks, &|tid| unsafe {
            let a_s0 = tid * n_a / pack_tasks;
            let a_s1 = (tid + 1) * n_a / pack_tasks;
            if a_s0 < a_s1 {
                pack_a_8_f64(layout, m, a_s0, a_s1, kc, pc, a_s.ptr(), lda, pa_s.ptr());
            }
            let b_s0 = tid * n_b / pack_tasks;
            let b_s1 = (tid + 1) * n_b / pack_tasks;
            if b_s0 < b_s1 {
                pack_b_6_f64(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
            }
        });
        par_for(tiles_slice.len(), &|ti| {
            let (ic0, ic1, js0, js1) = tiles_slice[ti];
            unsafe {
                run_tile_neon_f64(
                    kc,
                    m,
                    n,
                    ic0,
                    ic1,
                    js0,
                    js1,
                    pa_s.ptr(),
                    pb_s.ptr(),
                    c_s.ptr(),
                    ldc,
                );
            }
        });
        pc += kc;
    }
}

// ============================================================================
// NEON FP32 Backend (12x8 Microkernel)
// ============================================================================

#[target_feature(enable = "neon")]
unsafe fn pack_a_12_f32(
    layout: GemmLayout,
    m: usize,
    s0: usize,
    s1: usize,
    kc: usize,
    pc: usize,
    a: *const f32,
    lda: usize,
    dst_base: *mut f32,
) {
    for st in s0..s1 {
        let ir = st * MR_NEON_F32;
        let rem = (m - ir).min(MR_NEON_F32);
        let mut dst = unsafe { dst_base.add(st * kc * MR_NEON_F32) };
        match layout {
            GemmLayout::Nn | GemmLayout::Nt => {
                let a_p = unsafe { a.add(pc * lda + ir) };
                if rem == MR_NEON_F32 {
                    for p in 0..kc {
                        unsafe {
                            let src = a_p.add(p * lda);
                            vst1q_f32(dst, vld1q_f32(src));
                            vst1q_f32(dst.add(4), vld1q_f32(src.add(4)));
                            vst1q_f32(dst.add(8), vld1q_f32(src.add(8)));
                            dst = dst.add(MR_NEON_F32);
                        }
                    }
                } else {
                    for p in 0..kc {
                        unsafe {
                            let src = a_p.add(p * lda);
                            let mut r = 0usize;
                            while r + 4 <= rem {
                                vst1q_f32(dst.add(r), vld1q_f32(src.add(r)));
                                r += 4;
                            }
                            while r < rem {
                                *dst.add(r) = *src.add(r);
                                r += 1;
                            }
                            for z in rem..MR_NEON_F32 {
                                *dst.add(z) = 0.0;
                            }
                            dst = dst.add(MR_NEON_F32);
                        }
                    }
                }
            }
            GemmLayout::Tn => {
                for p in 0..kc {
                    unsafe {
                        for r in 0..rem {
                            *dst.add(r) = *a.add((ir + r) * lda + pc + p);
                        }
                        for z in rem..MR_NEON_F32 {
                            *dst.add(z) = 0.0;
                        }
                        dst = dst.add(MR_NEON_F32);
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn pack_b_8_f32(
    layout: GemmLayout,
    n: usize,
    s0: usize,
    s1: usize,
    kc: usize,
    pc: usize,
    b: *const f32,
    ldb: usize,
    dst_base: *mut f32,
) {
    for st in s0..s1 {
        let jr = st * NR_NEON_F32;
        let rem = (n - jr).min(NR_NEON_F32);
        let mut dst = unsafe { dst_base.add(st * kc * NR_NEON_F32) };
        match layout {
            GemmLayout::Nn | GemmLayout::Tn => {
                for p in 0..kc {
                    unsafe {
                        for jj in 0..rem {
                            *dst.add(jj) = *b.add((jr + jj) * ldb + pc + p);
                        }
                        for z in rem..NR_NEON_F32 {
                            *dst.add(z) = 0.0;
                        }
                        dst = dst.add(NR_NEON_F32);
                    }
                }
            }
            GemmLayout::Nt => {
                let b_p = unsafe { b.add(pc * ldb + jr) };
                if rem == NR_NEON_F32 {
                    for p in 0..kc {
                        unsafe {
                            let src = b_p.add(p * ldb);
                            vst1q_f32(dst, vld1q_f32(src));
                            vst1q_f32(dst.add(4), vld1q_f32(src.add(4)));
                            dst = dst.add(NR_NEON_F32);
                        }
                    }
                } else {
                    for p in 0..kc {
                        unsafe {
                            let src = b_p.add(p * ldb);
                            let mut jj = 0usize;
                            while jj + 4 <= rem {
                                vst1q_f32(dst.add(jj), vld1q_f32(src.add(jj)));
                                jj += 4;
                            }
                            while jj < rem {
                                *dst.add(jj) = *src.add(jj);
                                jj += 1;
                            }
                            for z in rem..NR_NEON_F32 {
                                *dst.add(z) = 0.0;
                            }
                            dst = dst.add(NR_NEON_F32);
                        }
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn uk_12x8_full_f32(
    kc: usize,
    mut ap: *const f32,
    mut bp: *const f32,
    c: *mut f32,
    ldc: usize,
) {
    unsafe {
        let c0 = c;
        let c1 = c.add(ldc);
        let c2 = c.add(2 * ldc);
        let c3 = c.add(3 * ldc);
        let c4 = c.add(4 * ldc);
        let c5 = c.add(5 * ldc);
        let c6 = c.add(6 * ldc);
        let c7 = c.add(7 * ldc);

        let mut c00 = vld1q_f32(c0);
        let mut c10 = vld1q_f32(c0.add(4));
        let mut c20 = vld1q_f32(c0.add(8));

        let mut c01 = vld1q_f32(c1);
        let mut c11 = vld1q_f32(c1.add(4));
        let mut c21 = vld1q_f32(c1.add(8));

        let mut c02 = vld1q_f32(c2);
        let mut c12 = vld1q_f32(c2.add(4));
        let mut c22 = vld1q_f32(c2.add(8));

        let mut c03 = vld1q_f32(c3);
        let mut c13 = vld1q_f32(c3.add(4));
        let mut c23 = vld1q_f32(c3.add(8));

        let mut c04 = vld1q_f32(c4);
        let mut c14 = vld1q_f32(c4.add(4));
        let mut c24 = vld1q_f32(c4.add(8));

        let mut c05 = vld1q_f32(c5);
        let mut c15 = vld1q_f32(c5.add(4));
        let mut c25 = vld1q_f32(c5.add(8));

        let mut c06 = vld1q_f32(c6);
        let mut c16 = vld1q_f32(c6.add(4));
        let mut c26 = vld1q_f32(c6.add(8));

        let mut c07 = vld1q_f32(c7);
        let mut c17 = vld1q_f32(c7.add(4));
        let mut c27 = vld1q_f32(c7.add(8));

        macro_rules! step_f32 {
            () => {{
                let a0 = vld1q_f32(ap);
                let a1 = vld1q_f32(ap.add(4));
                let a2 = vld1q_f32(ap.add(8));

                let b03 = vld1q_f32(bp);
                c00 = vfmsq_laneq_f32::<0>(c00, a0, b03);
                c10 = vfmsq_laneq_f32::<0>(c10, a1, b03);
                c20 = vfmsq_laneq_f32::<0>(c20, a2, b03);
                c01 = vfmsq_laneq_f32::<1>(c01, a0, b03);
                c11 = vfmsq_laneq_f32::<1>(c11, a1, b03);
                c21 = vfmsq_laneq_f32::<1>(c21, a2, b03);
                c02 = vfmsq_laneq_f32::<2>(c02, a0, b03);
                c12 = vfmsq_laneq_f32::<2>(c12, a1, b03);
                c22 = vfmsq_laneq_f32::<2>(c22, a2, b03);
                c03 = vfmsq_laneq_f32::<3>(c03, a0, b03);
                c13 = vfmsq_laneq_f32::<3>(c13, a1, b03);
                c23 = vfmsq_laneq_f32::<3>(c23, a2, b03);

                let b47 = vld1q_f32(bp.add(4));
                c04 = vfmsq_laneq_f32::<0>(c04, a0, b47);
                c14 = vfmsq_laneq_f32::<0>(c14, a1, b47);
                c24 = vfmsq_laneq_f32::<0>(c24, a2, b47);
                c05 = vfmsq_laneq_f32::<1>(c05, a0, b47);
                c15 = vfmsq_laneq_f32::<1>(c15, a1, b47);
                c25 = vfmsq_laneq_f32::<1>(c25, a2, b47);
                c06 = vfmsq_laneq_f32::<2>(c06, a0, b47);
                c16 = vfmsq_laneq_f32::<2>(c16, a1, b47);
                c26 = vfmsq_laneq_f32::<2>(c26, a2, b47);
                c07 = vfmsq_laneq_f32::<3>(c07, a0, b47);
                c17 = vfmsq_laneq_f32::<3>(c17, a1, b47);
                c27 = vfmsq_laneq_f32::<3>(c27, a2, b47);

                ap = ap.add(MR_NEON_F32);
                bp = bp.add(NR_NEON_F32);
            }};
        }

        let mut p = kc;
        while p >= 4 {
            step_f32!();
            step_f32!();
            step_f32!();
            step_f32!();
            p -= 4;
        }
        while p > 0 {
            step_f32!();
            p -= 1;
        }

        vst1q_f32(c0, c00);
        vst1q_f32(c0.add(4), c10);
        vst1q_f32(c0.add(8), c20);

        vst1q_f32(c1, c01);
        vst1q_f32(c1.add(4), c11);
        vst1q_f32(c1.add(8), c21);

        vst1q_f32(c2, c02);
        vst1q_f32(c2.add(4), c12);
        vst1q_f32(c2.add(8), c22);

        vst1q_f32(c3, c03);
        vst1q_f32(c3.add(4), c13);
        vst1q_f32(c3.add(8), c23);

        vst1q_f32(c4, c04);
        vst1q_f32(c4.add(4), c14);
        vst1q_f32(c4.add(8), c24);

        vst1q_f32(c5, c05);
        vst1q_f32(c5.add(4), c15);
        vst1q_f32(c5.add(8), c25);

        vst1q_f32(c6, c06);
        vst1q_f32(c6.add(4), c16);
        vst1q_f32(c6.add(8), c26);

        vst1q_f32(c7, c07);
        vst1q_f32(c7.add(4), c17);
        vst1q_f32(c7.add(8), c27);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn uk_12x8_edge_f32(
    kc: usize,
    ap: *const f32,
    bp: *const f32,
    c: *mut f32,
    ldc: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut scratch = [0.0f32; MR_NEON_F32 * NR_NEON_F32];
    unsafe {
        for jj in 0..nr_eff {
            let src = c.add(jj * ldc);
            let dst = scratch.as_mut_ptr().add(jj * MR_NEON_F32);
            for ii in 0..mr_eff {
                *dst.add(ii) = *src.add(ii);
            }
        }
        uk_12x8_full_f32(kc, ap, bp, scratch.as_mut_ptr(), MR_NEON_F32);
        for jj in 0..nr_eff {
            let src = scratch.as_ptr().add(jj * MR_NEON_F32);
            let dst = c.add(jj * ldc);
            for ii in 0..mr_eff {
                *dst.add(ii) = *src.add(ii);
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn run_tile_neon_f32(
    kc: usize,
    m: usize,
    n: usize,
    ic0: usize,
    ic1: usize,
    js0: usize,
    js1: usize,
    pa: *const f32,
    pb: *const f32,
    c: *mut f32,
    ldc: usize,
) {
    let is0 = ic0 / MR_NEON_F32;
    let is1 = ic1.div_ceil(MR_NEON_F32);
    for js in js0..js1 {
        let jg = js * NR_NEON_F32;
        let nr_eff = (n - jg).min(NR_NEON_F32);
        let bp = unsafe { pb.add(js * NR_NEON_F32 * kc) };
        for is in is0..is1 {
            let ig = is * MR_NEON_F32;
            let mr_eff = (m - ig).min(MR_NEON_F32);
            let ap = unsafe { pa.add(is * MR_NEON_F32 * kc) };
            let ct = unsafe { c.add(jg * ldc + ig) };
            if mr_eff == MR_NEON_F32 && nr_eff == NR_NEON_F32 {
                unsafe { uk_12x8_full_f32(kc, ap, bp, ct, ldc) };
            } else {
                unsafe { uk_12x8_edge_f32(kc, ap, bp, ct, ldc, mr_eff, nr_eff) };
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn gemm_sub_neon_f32(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) {
    TL_WS_F32.with(|cell| {
        let mut ws = cell.borrow_mut();
        let n_a = m.div_ceil(MR_NEON_F32);
        let n_b = n.div_ceil(NR_NEON_F32);
        let slab_strips = (NC_NEON_F32 / NR_NEON_F32).max(1);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_NEON_F32);
            let pa = ws.ensure_a(checked_pack_elems(n_a, MR_NEON_F32, kc));
            let pb = ws.ensure_b(checked_pack_elems(n_b, NR_NEON_F32, kc));
            unsafe {
                pack_a_12_f32(layout, m, 0, n_a, kc, pc, a, lda, pa);
                pack_b_8_f32(layout, n, 0, n_b, kc, pc, b, ldb, pb);
                let mut js0 = 0usize;
                while js0 < n_b {
                    let js1 = (js0 + slab_strips).min(n_b);
                    let mut ic = 0usize;
                    while ic < m {
                        let ic1 = (ic + MC_NEON_F32).min(m);
                        run_tile_neon_f32(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
                        ic = ic1;
                    }
                    js0 = js1;
                }
            }
            pc += kc;
        }
    });
}

#[target_feature(enable = "neon")]
pub unsafe fn gemm_sub_par_neon_f32<P>(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    nt: usize,
    par_for: &P,
) where
    P: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    let a_s = SyncConstPtr(a);
    let b_s = SyncConstPtr(b);
    let c_s = SyncMutPtr(c);
    let mut lease = SharedLeaseF32::acquire();
    let ws = lease.get_mut();
    let n_a = m.div_ceil(MR_NEON_F32);
    let n_b = n.div_ceil(NR_NEON_F32);
    let slab_strips = (128usize / NR_NEON_F32).max(1);
    let num_jslabs = n_b.div_ceil(slab_strips);

    ws.tiles.clear();
    for jsb in 0..num_jslabs {
        let js0 = jsb * slab_strips;
        let js1 = (js0 + slab_strips).min(n_b);
        let mut ic = 0usize;
        while ic < m {
            let ic1 = (ic + MC_NEON_F32).min(m);
            ws.tiles.push((ic, ic1, js0, js1));
            ic = ic1;
        }
    }

    let kc_step = KC_NEON_F32.min(k);
    let pa_s = SyncMutPtr(ws.ensure_a(checked_pack_elems(n_a, MR_NEON_F32, kc_step)));
    let pb_s = SyncMutPtr(ws.ensure_b(checked_pack_elems(n_b, NR_NEON_F32, kc_step)));
    let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
    let pack_tasks = nt.max(1);

    let mut pc = 0usize;
    while pc < k {
        let kc = (k - pc).min(kc_step);
        par_for(pack_tasks, &|tid| unsafe {
            let a_s0 = tid * n_a / pack_tasks;
            let a_s1 = (tid + 1) * n_a / pack_tasks;
            if a_s0 < a_s1 {
                pack_a_12_f32(layout, m, a_s0, a_s1, kc, pc, a_s.ptr(), lda, pa_s.ptr());
            }
            let b_s0 = tid * n_b / pack_tasks;
            let b_s1 = (tid + 1) * n_b / pack_tasks;
            if b_s0 < b_s1 {
                pack_b_8_f32(layout, n, b_s0, b_s1, kc, pc, b_s.ptr(), ldb, pb_s.ptr());
            }
        });
        par_for(tiles_slice.len(), &|ti| {
            let (ic0, ic1, js0, js1) = tiles_slice[ti];
            unsafe {
                run_tile_neon_f32(
                    kc,
                    m,
                    n,
                    ic0,
                    ic1,
                    js0,
                    js1,
                    pa_s.ptr(),
                    pb_s.ptr(),
                    c_s.ptr(),
                    ldc,
                );
            }
        });
        pc += kc;
    }
}
