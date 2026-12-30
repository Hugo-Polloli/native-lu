//! High-performance cache-tiered 16-bit/32-bit Approximate Minimum Degree (AMD) ordering
//! algorithm (Amestoy, Davis, Duff 1996 / 2004) with BBD-aware `P99Hybrid` dense-row detection,
//! adapted for unsymmetric matrices via the symmetrized graph `G(P_m A + (P_m A)^T)`.
//!
//! Pure Rust, zero external dependencies.
//! Public entry points:
//! - `compute_amd(n, col_ptr, row_idx) -> Vec<usize>` (symmetric CSC adjacency)
//! - `compute_amd_aat(csc, row_to_col) -> Vec<usize>` (unsymmetric CSC -> `G(P_m A + (P_m A)^T)`)
//!
//! Key architectural features:
//! 1. **Compact cache-tiered 16-bit/32-bit workspace (`Core<L>` + `nv` + `Link<V>` + `iw<V>`):**
//!    - For `n < 65,535`: `V = u16, L = u16` cuts `iw`, `head`, and `link` by 4x vs `usize`/`isize`
//!      and packs `(pe, len, elen, degree, w)` into a 16-byte `Core` record (4 per 64B cache line).
//!    - For `n >= 65,535`: `V = u32, L = u16` (with automatic lossless fallback to `L = u32` if
//!      any front exceeds 65,535) cuts workspace memory in half while keeping L2-resident `nv` hot.
//! 2. **BBD-aware `P99Hybrid` dense-row threshold ($O(n)$ L1-cache counting histogram, zero sort):**
//!    - `thr = min(max(min_floor, floor(10.0 * sqrt(n))), max(min_floor, floor(3.5 * p99(deg))))`
//!      with `min_floor = 32` (`16` for `n < 256`), and zero-allocation fast exit when
//!      `max_deg <= min_floor`.
//!    - Catches graded heavy-tail BBD borders (`c-64`, `boyd1`, `brainpc2`) while guaranteeing
//!      zero false positives on regular FEM/circuit/QP meshes.
//! 3. **Fused single-pass preprocessing & early exit:**
//!    - Single reverse scan over `row_idx` when `n_dense == 0`.
//!    - Immediate early exit with zero quotient-graph allocation if removing dense rows isolates
//!      all remaining vertices (e.g. pure arrowhead BBD graphs like `boyd1`).
//! 4. **Algorithmic fast paths (exact AMD semantics):**
//!    - `|L_me| == 1` leaf absorption, `eln == 1 && ln == 1` in-place compaction, `any_elem == 0`
//!      Phase 3/4a skip, and mass elimination of `len == 1` supervariables directly into `me`.
//! 5. **Zero-clear generation-stamped L1-hot hash table (`HashSlot<V>`)** and
//!    **zero-allocation Phase 7 postordering** reusing compact `iw[0..2n]` and `head`.

use crate::matrix::CscMatrix;

const EMPTY_PE: i32 = -1;
const HASH_MIX: u32 = 0x9E37_79B1;

// Negative Core::pe values encode parent vertices. Every live list must
// fit below the signed limit, including lists appended after compression.
// Only spare capacity can be clipped, never the requested write range.
fn iw_capacity(required: usize, preferred: usize) -> usize {
    const LIMIT: usize = i32::MAX as usize;
    assert!(
        required <= LIMIT,
        "AMD workspace exceeds 32-bit offset limit"
    );
    preferred.clamp(required, LIMIT)
}

fn initial_iw_len(entries: usize, n: usize) -> usize {
    let spare = (entries / 2).saturating_add(2 * n).saturating_add(64);
    iw_capacity(entries, entries.saturating_add(spare))
}

#[cold]
fn grow_iw<V: VertexIdx>(iw: &mut Vec<V>, required: usize, n: usize) {
    let preferred = (2 * iw.len()).max(required.saturating_add(n).saturating_add(64));
    iw.resize(iw_capacity(required, preferred), V::NONE);
}

#[inline(always)]
fn flip(x: usize) -> i32 {
    -(x as i32) - 2
}

#[inline(always)]
fn unflip(x: i32) -> usize {
    (-x - 2) as usize
}

trait VertexIdx: Copy + Eq {
    const NONE: Self;
    fn from_usize(x: usize) -> Self;
    fn to_usize(self) -> usize;
    fn to_u32(self) -> u32;
    fn alloc_zeroed_vec(len: usize) -> Vec<Self>;
}

impl VertexIdx for u16 {
    const NONE: Self = u16::MAX;
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        x as u16
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn to_u32(self) -> u32 {
        self as u32
    }
    #[inline]
    fn alloc_zeroed_vec(len: usize) -> Vec<Self> {
        vec![0u16; len]
    }
}

impl VertexIdx for u32 {
    const NONE: Self = u32::MAX;
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        x as u32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }
    #[inline]
    fn alloc_zeroed_vec(len: usize) -> Vec<Self> {
        vec![0u32; len]
    }
}

trait LenIdx: Copy + Eq {
    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    const MAX_USIZE: usize;
    fn from_usize(x: usize) -> Self;
    fn to_usize(self) -> usize;
    fn bitor(self, other: Self) -> Self;
}

impl LenIdx for u16 {
    const ZERO: Self = 0;
    const ONE: Self = 1;
    const TWO: Self = 2;
    const MAX_USIZE: usize = u16::MAX as usize;
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        x as u16
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        self | other
    }
}

impl LenIdx for u32 {
    const ZERO: Self = 0;
    const ONE: Self = 1;
    const TWO: Self = 2;
    const MAX_USIZE: usize = u32::MAX as usize;
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        x as u32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        self | other
    }
}

/// Core per-vertex metadata. For `L = u16`, this is exactly 16 bytes (4 per 64B cache line),
/// pairing `w` + `degree` + `pe` + `len` + `elen` in a single cache-line fetch.
#[repr(C)]
#[derive(Clone, Copy)]
struct Core<L: LenIdx> {
    pe: i32,
    len: L,
    elen: L,
    degree: u32,
    w: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Link<V: VertexIdx> {
    next: V,
    last: V,
}

/// Generation-stamped L1-hot hash bucket slot.
/// `stamp` stores `(step_gen << 1) | pushed_to_dup_buckets_bit`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct HashSlot<V: VertexIdx> {
    stamp: u32,
    head: V,
}

/// Computes an Approximate Minimum Degree (AMD) fill-reducing permutation `perm_c`
/// (`perm_c[new] = old`) on the symmetrized graph `G(P_m A + (P_m A)^T)` of a square
/// unsymmetric `CscMatrix`, applying exact closed-neighborhood graph compression when
/// the compression ratio reaches `1.20`.
///
/// When `row_to_col` is `Some(r2c)` (from MC64 matching), row `old_r` is mapped to
/// `r2c[old_r]` so matched pivots sit on the diagonal before symmetrization.
pub fn compute_amd_aat(csc: &CscMatrix, row_to_col: Option<&[usize]>) -> Vec<usize> {
    assert!(
        csc.is_square(),
        "compute_amd_aat requires a square matrix, got {}x{}",
        csc.n_rows,
        csc.n_cols
    );
    let n = csc.n_cols;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let (sym_ptr, sym_row, _) = super::build_sym_pattern_fast(csc, row_to_col);
    if let Some(cg) = super::try_compress_graph(n, &sym_ptr, &sym_row, 1.20) {
        let c_perm = compute_amd(cg.n_comp, &cg.col_ptr, &cg.row_idx);
        cg.expand_perm(&c_perm)
    } else {
        compute_amd(n, &sym_ptr, &sym_row)
    }
}

/// Computes an Approximate Minimum Degree (AMD) fill-reducing permutation `perm`
/// (`perm[new] = old`) for a symmetric graph of `n` vertices given in full symmetric
/// CSC adjacency `(col_ptr, row_idx)` without diagonal entries.
///
/// Diagonal entries and duplicate off-diagonal edges, if present, are safely ignored.
pub fn compute_amd(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    assert!(
        n < (i32::MAX as usize) - 2,
        "compute_amd: n={n} exceeds 32-bit workspace limit"
    );
    assert_eq!(
        col_ptr.len(),
        n + 1,
        "compute_amd: col_ptr length {} != n + 1 ({})",
        col_ptr.len(),
        n + 1
    );
    assert_eq!(
        col_ptr[0], 0,
        "compute_amd: col_ptr[0] ({}) != 0",
        col_ptr[0]
    );
    for j in 0..n {
        assert!(
            col_ptr[j] <= col_ptr[j + 1],
            "compute_amd: non-monotonic col_ptr at col {j}: {} > {}",
            col_ptr[j],
            col_ptr[j + 1]
        );
    }
    assert!(
        col_ptr[n] <= row_idx.len(),
        "compute_amd: col_ptr[n] ({}) > row_idx.len() ({})",
        col_ptr[n],
        row_idx.len()
    );
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    if n < u16::MAX as usize {
        // When n < 65,535, neither vertex IDs nor list lengths can ever exceed u16::MAX.
        compute_amd_core::<u16, u16>(n, col_ptr, row_idx)
            .expect("u16 lengths cannot overflow when n < u16::MAX")
    } else if let Some(perm) = compute_amd_core::<u32, u16>(n, col_ptr, row_idx) {
        perm
    } else {
        // Lossless fallback if a giant graph (n >= 65,535) ever forms a >65,535-wide front.
        compute_amd_core::<u32, u32>(n, col_ptr, row_idx)
            .expect("u32 lengths cannot overflow within i32::MAX vertex limit")
    }
}

/// Computes the `P99Hybrid` dense-row threshold and maximum raw column length in $O(n)$ time
/// using a capped L1-resident counting histogram (zero sorting, zero allocation when
/// `max_col_len <= min_floor`).
///
/// Formula:
///   `cap_thr = min(n, max(min_floor, floor(k_cap * sqrt(n))))`
///   `thr     = min(cap_thr, max(min_floor, floor(3.5 * max(1, p99(deg)))))`
#[inline]
fn compute_p99_dense_threshold_from_col_ptr(n: usize, col_ptr: &[usize]) -> (usize, usize) {
    let min_floor = if n < 256 { 16usize } else { 32usize };
    let cap_thr = ((10.0 * (n as f64).sqrt()) as usize).max(min_floor).min(n);

    let mut max_col_len = 0usize;
    for j in 0..n {
        let len_j = unsafe { *col_ptr.get_unchecked(j + 1) - *col_ptr.get_unchecked(j) };
        if len_j > max_col_len {
            max_col_len = len_j;
        }
    }

    if max_col_len <= min_floor {
        return (cap_thr, max_col_len);
    }

    let p99_rank = ((n - 1) * 99) / 100;
    let mut hist = vec![0u32; cap_thr + 2];
    for j in 0..n {
        let len_j = unsafe { *col_ptr.get_unchecked(j + 1) - *col_ptr.get_unchecked(j) };
        let idx = len_j.min(cap_thr + 1);
        unsafe {
            *hist.get_unchecked_mut(idx) += 1;
        }
    }

    let mut acc = 0usize;
    let mut p99 = cap_thr + 1;
    for (d, &cnt) in hist.iter().enumerate() {
        acc += cnt as usize;
        if acc > p99_rank {
            p99 = d;
            break;
        }
    }

    let bbd_thr = ((3.5 * (p99.max(1) as f64)) as usize).max(min_floor);
    let dense_threshold = cap_thr.min(bbd_thr).min(n);
    (dense_threshold, max_col_len)
}

#[cold]
fn reset_weights<L: LenIdx>(core: &mut [Core<L>], wflg: &mut i32) {
    for c in core.iter_mut() {
        if c.w != 0 {
            c.w = 1;
        }
    }
    *wflg = 2;
}

/// Cold linear-time compaction of the flat workspace `iw`.
#[cold]
fn compress_iw<V: VertexIdx, L: LenIdx>(iw: &mut [V], core: &mut [Core<L>], pfree: &mut usize) {
    let n = core.len();
    let mut live: Vec<(usize, usize)> = Vec::new();
    for j in 0..n {
        let p = core[j].pe;
        if p >= 0 {
            if core[j].len == L::ZERO {
                core[j].pe = EMPTY_PE;
            } else {
                live.push((p as usize, j));
            }
        }
    }
    live.sort_unstable_by_key(|&(p, _)| p);
    let mut dst = 0usize;
    for (src, j) in live {
        let l = core[j].len.to_usize();
        core[j].pe = dst as i32;
        if src != dst {
            iw.copy_within(src..(src + l), dst);
        }
        dst += l;
    }
    *pfree = dst;
}

#[inline(always)]
fn unlink_bucket<V: VertexIdx>(i: usize, d: usize, head: &mut [V], link: &mut [Link<V>]) {
    unsafe {
        let li = *link.get_unchecked(i);
        if li.last != V::NONE {
            link.get_unchecked_mut(li.last.to_usize()).next = li.next;
        } else {
            *head.get_unchecked_mut(d) = li.next;
        }
        if li.next != V::NONE {
            link.get_unchecked_mut(li.next.to_usize()).last = li.last;
        }
    }
}

#[inline(always)]
fn push_bucket<V: VertexIdx>(iv: V, i: usize, d: usize, head: &mut [V], link: &mut [Link<V>]) {
    unsafe {
        let oh = *head.get_unchecked(d);
        *link.get_unchecked_mut(i) = Link {
            next: oh,
            last: V::NONE,
        };
        if oh != V::NONE {
            link.get_unchecked_mut(oh.to_usize()).last = iv;
        }
        *head.get_unchecked_mut(d) = iv;
    }
}

fn compute_amd_core<V: VertexIdx, L: LenIdx>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Option<Vec<usize>> {
    // -------------------------------------------------------------------------
    // 1. Fast Preprocessing: O(n) P99Hybrid dense-candidate scan, single-pass
    //    clean copy into compact `iw<V>`, and early exit if dense removal
    //    isolates all remaining vertices.
    // -------------------------------------------------------------------------
    let (dense_threshold_usize, max_col_len) = compute_p99_dense_threshold_from_col_ptr(n, col_ptr);
    if dense_threshold_usize > L::MAX_USIZE {
        return None;
    }
    let dense_threshold = dense_threshold_usize as u32;

    let mut dense_cand: Vec<usize> = Vec::new();
    if max_col_len > dense_threshold_usize {
        for j in 0..n {
            let len_j = col_ptr[j + 1] - col_ptr[j];
            if len_j > dense_threshold_usize {
                dense_cand.push(j);
            }
        }
    }

    let mut dense_nodes: Vec<(u32, usize)> = Vec::new();
    let mut core: Vec<Core<L>>;
    let mut nv: Vec<i32>;
    let mut head: Vec<V>;
    let mut link: Vec<Link<V>>;
    let mut elim_order: Vec<V>;
    let mut iw: Vec<V>;
    let mut pfree: usize = 0;
    let mut nel: usize = 0;
    let n_active: usize;

    if dense_cand.is_empty() {
        // Fast path (`n_dense == 0` guaranteed): fused single reverse pass over `row_idx`.
        n_active = n;
        let nnz_upper = col_ptr[n];
        if nnz_upper == 0 {
            return Some((0..n).collect());
        }

        let mut core_buf: Vec<Core<L>> = Vec::with_capacity(n);
        let core_uninit = core_buf.spare_capacity_mut();
        nv = vec![1i32; n];
        head = vec![V::NONE; n];
        link = vec![
            Link {
                next: V::NONE,
                last: V::NONE,
            };
            n
        ];
        elim_order = Vec::with_capacity(n);

        iw = V::alloc_zeroed_vec(initial_iw_len(nnz_upper, n));

        let mut last_seen: Vec<u32> = Vec::new();

        for j in (0..n).rev() {
            let start = unsafe { *col_ptr.get_unchecked(j) };
            let end = unsafe { *col_ptr.get_unchecked(j + 1) };
            let cnt = end - start;
            if cnt == 0 {
                unsafe {
                    core_uninit.get_unchecked_mut(j).write(Core {
                        pe: EMPTY_PE,
                        len: L::ZERO,
                        elen: L::ZERO,
                        degree: 0,
                        w: 0,
                    });
                    *nv.get_unchecked_mut(j) = -1;
                }
                nel += 1;
                elim_order.push(V::from_usize(j));
                continue;
            }

            let pe_j = pfree;
            let src = unsafe { row_idx.as_ptr().add(start) };
            let dst = unsafe { iw.as_mut_ptr().add(pe_j) };
            let first = unsafe { *src };
            let mut prev = first;
            let mut ok = first != j;
            unsafe {
                *dst = V::from_usize(first);
            }
            for k in 1..cnt {
                let r = unsafe { *src.add(k) };
                ok &= (r > prev) & (r != j);
                prev = r;
                unsafe {
                    *dst.add(k) = V::from_usize(r);
                }
            }
            ok &= prev < n;

            let d = if ok {
                pfree = pe_j + cnt;
                cnt
            } else {
                // Cold fallback for dirty columns (duplicates, self-loops, unsorted, OOB).
                if last_seen.is_empty() {
                    last_seen = vec![u32::MAX; n];
                }
                let tag = j as u32;
                let mut cur = pe_j;
                for k in 0..cnt {
                    let r = unsafe { *src.add(k) };
                    if r != j && r < n {
                        let sl = unsafe { last_seen.get_unchecked_mut(r) };
                        if *sl != tag {
                            *sl = tag;
                            unsafe {
                                *iw.get_unchecked_mut(cur) = V::from_usize(r);
                            }
                            cur += 1;
                        }
                    }
                }
                pfree = cur;
                cur - pe_j
            };

            if d == 0 {
                unsafe {
                    core_uninit.get_unchecked_mut(j).write(Core {
                        pe: EMPTY_PE,
                        len: L::ZERO,
                        elen: L::ZERO,
                        degree: 0,
                        w: 0,
                    });
                    *nv.get_unchecked_mut(j) = -1;
                }
                nel += 1;
                elim_order.push(V::from_usize(j));
                continue;
            }

            unsafe {
                core_uninit.get_unchecked_mut(j).write(Core {
                    pe: pe_j as i32,
                    len: L::from_usize(d),
                    elen: L::ZERO,
                    degree: d as u32,
                    w: 0,
                });
            }
            push_bucket(V::from_usize(j), j, d, &mut head, &mut link);
        }
        // SAFETY: Every `j in 0..n` was initialized in the loop above.
        unsafe {
            core_buf.set_len(n);
        }
        core = core_buf;
    } else {
        // Dense-candidate path: pre-scan ONLY candidate columns (> dense_threshold).
        let mut last_seen: Vec<u32> = Vec::new();
        for &j in &dense_cand {
            let start = unsafe { *col_ptr.get_unchecked(j) };
            let end = unsafe { *col_ptr.get_unchecked(j + 1) };
            let cnt = end - start;
            let src = unsafe { row_idx.as_ptr().add(start) };
            let mut prev = unsafe { *src };
            let mut ok = prev != j;
            for k in 1..cnt {
                let r = unsafe { *src.add(k) };
                ok &= (r > prev) & (r != j);
                prev = r;
            }
            ok &= prev < n;
            let deg = if ok {
                cnt as u32
            } else {
                if last_seen.is_empty() {
                    last_seen = vec![u32::MAX; n];
                }
                let tag = j as u32;
                let mut d = 0u32;
                for k in 0..cnt {
                    let r = unsafe { *src.add(k) };
                    if r != j && r < n {
                        let sl = unsafe { last_seen.get_unchecked_mut(r) };
                        if *sl != tag {
                            *sl = tag;
                            d += 1;
                        }
                    }
                }
                d
            };
            if deg > dense_threshold {
                dense_nodes.push((deg, j));
            }
        }

        let n_dense = dense_nodes.len();
        n_active = n - n_dense;
        if n_active == 0 {
            dense_nodes.sort_unstable();
            return Some(dense_nodes.into_iter().map(|(_, v)| v).collect());
        }

        let mut is_dense = vec![0u8; n];
        for &(_, v) in &dense_nodes {
            is_dense[v] = 1;
        }

        // Single pass over non-dense columns: check cleanliness & compute active_deg.
        let mut active_deg = vec![0u32; n];
        let mut dirty = false;
        let mut nnz_active = 0usize;
        if !last_seen.is_empty() {
            last_seen.fill(u32::MAX);
        }
        for j in 0..n {
            if unsafe { *is_dense.get_unchecked(j) } != 0 {
                continue;
            }
            let start = unsafe { *col_ptr.get_unchecked(j) };
            let end = unsafe { *col_ptr.get_unchecked(j + 1) };
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let src = unsafe { row_idx.as_ptr().add(start) };
            let first = unsafe { *src };
            let mut prev = first;
            let mut ok = first != j;
            let mut deg = if first < n {
                (unsafe { *is_dense.get_unchecked(first) } == 0) as u32
            } else {
                0
            };
            for k in 1..cnt {
                let r = unsafe { *src.add(k) };
                ok &= (r > prev) & (r != j);
                prev = r;
                if r < n {
                    deg += (unsafe { *is_dense.get_unchecked(r) } == 0) as u32;
                }
            }
            ok &= prev < n;
            if !ok {
                dirty = true;
                if last_seen.is_empty() {
                    last_seen = vec![u32::MAX; n];
                }
                let tag = j as u32;
                deg = 0;
                for k in 0..cnt {
                    let r = unsafe { *src.add(k) };
                    if r != j && r < n && unsafe { *is_dense.get_unchecked(r) } == 0 {
                        let sl = unsafe { last_seen.get_unchecked_mut(r) };
                        if *sl != tag {
                            *sl = tag;
                            deg += 1;
                        }
                    }
                }
            }
            unsafe {
                *active_deg.get_unchecked_mut(j) = deg;
            }
            nnz_active += deg as usize;
        }

        // Immediate early exit if removing dense rows isolates every remaining vertex (e.g. boyd1).
        if nnz_active == 0 {
            let mut perm = Vec::with_capacity(n);
            for j in 0..n {
                if unsafe { *is_dense.get_unchecked(j) } == 0 {
                    perm.push(j);
                }
            }
            dense_nodes.sort_unstable();
            perm.extend(dense_nodes.into_iter().map(|(_, v)| v));
            return Some(perm);
        }

        let mut core_buf: Vec<Core<L>> = Vec::with_capacity(n);
        let core_uninit = core_buf.spare_capacity_mut();
        nv = vec![1i32; n];
        head = vec![V::NONE; n];
        link = vec![
            Link {
                next: V::NONE,
                last: V::NONE,
            };
            n
        ];
        elim_order = Vec::with_capacity(n_active);

        iw = V::alloc_zeroed_vec(initial_iw_len(nnz_active, n));

        if dirty {
            last_seen.fill(u32::MAX);
        }
        for j in (0..n).rev() {
            if unsafe { *is_dense.get_unchecked(j) } != 0 {
                unsafe {
                    core_uninit.get_unchecked_mut(j).write(Core {
                        pe: EMPTY_PE,
                        len: L::ZERO,
                        elen: L::ZERO,
                        degree: 0,
                        w: 0,
                    });
                    *nv.get_unchecked_mut(j) = 0;
                }
                continue;
            }
            let d = unsafe { *active_deg.get_unchecked(j) } as usize;
            if d == 0 {
                unsafe {
                    core_uninit.get_unchecked_mut(j).write(Core {
                        pe: EMPTY_PE,
                        len: L::ZERO,
                        elen: L::ZERO,
                        degree: 0,
                        w: 0,
                    });
                    *nv.get_unchecked_mut(j) = -1;
                }
                nel += 1;
                elim_order.push(V::from_usize(j));
                continue;
            }
            let pe_j = pfree;
            let start = unsafe { *col_ptr.get_unchecked(j) };
            let end = unsafe { *col_ptr.get_unchecked(j + 1) };
            if !dirty {
                for &r in &row_idx[start..end] {
                    if unsafe { *is_dense.get_unchecked(r) } == 0 {
                        unsafe {
                            *iw.get_unchecked_mut(pfree) = V::from_usize(r);
                        }
                        pfree += 1;
                    }
                }
            } else {
                let tag = j as u32;
                for &r in &row_idx[start..end] {
                    if r != j && r < n && unsafe { *is_dense.get_unchecked(r) } == 0 {
                        let sl = unsafe { last_seen.get_unchecked_mut(r) };
                        if *sl != tag {
                            *sl = tag;
                            unsafe {
                                *iw.get_unchecked_mut(pfree) = V::from_usize(r);
                            }
                            pfree += 1;
                        }
                    }
                }
            }
            unsafe {
                core_uninit.get_unchecked_mut(j).write(Core {
                    pe: pe_j as i32,
                    len: L::from_usize(d),
                    elen: L::ZERO,
                    degree: d as u32,
                    w: 0,
                });
            }
            push_bucket(V::from_usize(j), j, d, &mut head, &mut link);
        }
        // SAFETY: Every `j in 0..n` was initialized in the loop above.
        unsafe {
            core_buf.set_len(n);
        }
        core = core_buf;
    }

    // Generation-stamped L1-hot power-of-2 hash table (zero per-step clearing).
    const MAX_H_SIZE: usize = 65536;
    let max_h_cap = n.next_power_of_two().clamp(32, MAX_H_SIZE);
    let mut htable = vec![
        HashSlot::<V> {
            stamp: 0,
            head: V::NONE,
        };
        max_h_cap
    ];
    let mut cur_gen: u32 = 2; // always even; low bit == 1 means pushed to dup_buckets
    let mut dup_buckets: Vec<u32> = Vec::with_capacity(64);

    // -------------------------------------------------------------------------
    // 2. Main AMD Elimination Loop
    // -------------------------------------------------------------------------
    let mut mindeg: usize = 0;
    let mut wflg: i32 = 2;
    let mut lemax: u32 = 0;
    let wflg_limit: i32 = i32::MAX - (n as i32) - 2;
    let mut any_merged = false;

    while nel < n_active {
        // ---------------------------------------------------------------------
        // Phase 1: Select minimum-degree pivot supervariable `me`
        // ---------------------------------------------------------------------
        while mindeg < n && unsafe { *head.get_unchecked(mindeg) } == V::NONE {
            mindeg += 1;
        }
        debug_assert!(
            mindeg < n,
            "AMD: no remaining live supervariable in buckets"
        );
        let me_v = unsafe { *head.get_unchecked(mindeg) };
        let me = me_v.to_usize();
        let next_in_bucket = unsafe { link.get_unchecked(me).next };
        unsafe {
            *head.get_unchecked_mut(mindeg) = next_in_bucket;
        }
        if next_in_bucket != V::NONE {
            unsafe {
                link.get_unchecked_mut(next_in_bucket.to_usize()).last = V::NONE;
            }
        }

        let nvk = unsafe { *nv.get_unchecked(me) } as u32;
        nel += nvk as usize;
        elim_order.push(me_v);

        let me_c = unsafe { *core.get_unchecked(me) };
        let eln = me_c.elen.to_usize();
        let ln = me_c.len.to_usize();
        let deg_me = me_c.degree as usize;

        unsafe {
            *nv.get_unchecked_mut(me) = -(nvk as i32);
            core.get_unchecked_mut(me).w = 0;
        }

        if ln == 0 {
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.pe = EMPTY_PE;
                cm.len = L::ZERO;
                cm.degree = 0;
            }
            continue;
        }

        // ---------------------------------------------------------------------
        // Phase 2: Form new element `me`'s supervariable list L_me
        //          and absorb all elements in E_me into `me`
        // ---------------------------------------------------------------------
        let mut n_rem = (n_active - nel) as u32;
        let pme1: usize;
        let mut pme2: usize;
        let mut dk: u32 = 0;
        let mut any_elem: L = L::ZERO;
        let mut alloc_pfree = false;

        if eln == 0 {
            let pme = me_c.pe as usize;
            pme1 = pme;
            pme2 = pme;
            for p in pme..(pme + ln) {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                let nvi = unsafe { *nv.get_unchecked(i) };
                if nvi > 0 {
                    dk += nvi as u32;
                    unsafe {
                        *nv.get_unchecked_mut(i) = -nvi;
                        *iw.get_unchecked_mut(pme2) = iv;
                        let ci = *core.get_unchecked(i);
                        any_elem = any_elem.bitor(ci.elen);
                        unlink_bucket(i, ci.degree as usize, &mut head, &mut link);
                    }
                    pme2 += 1;
                }
            }
            let lme_len = pme2 - pme1;
            if lme_len > L::MAX_USIZE {
                return None;
            }
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.len = L::from_usize(lme_len);
                cm.degree = dk;
            }
        } else if eln == 1 && ln == 1 {
            // Single adjacent element and no adjacent variables: compact L_e in-place.
            let e = unsafe { *iw.get_unchecked(me_c.pe as usize) }.to_usize();
            let ec = unsafe { *core.get_unchecked(e) };
            if ec.pe >= 0 {
                let es = ec.pe as usize;
                pme1 = es;
                pme2 = es;
                for q in es..(es + ec.len.to_usize()) {
                    let iv = unsafe { *iw.get_unchecked(q) };
                    let i = iv.to_usize();
                    let nvi = unsafe { *nv.get_unchecked(i) };
                    if nvi > 0 {
                        dk += nvi as u32;
                        unsafe {
                            *nv.get_unchecked_mut(i) = -nvi;
                            *iw.get_unchecked_mut(pme2) = iv;
                            let ci = *core.get_unchecked(i);
                            any_elem = any_elem.bitor(ci.elen);
                            unlink_bucket(i, ci.degree as usize, &mut head, &mut link);
                        }
                        pme2 += 1;
                    }
                }
                let lme_len = pme2 - pme1;
                if lme_len > L::MAX_USIZE {
                    return None;
                }
                unsafe {
                    let ecm = core.get_unchecked_mut(e);
                    ecm.pe = flip(me);
                    ecm.len = L::ZERO;
                    ecm.w = 0;
                    let cm = core.get_unchecked_mut(me);
                    cm.pe = pme1 as i32;
                    cm.len = L::from_usize(lme_len);
                    cm.degree = dk;
                }
            } else {
                pme1 = 0;
                pme2 = 0;
            }
        } else {
            // Tight upper bound on |L_me| is min(deg_me, n_rem), avoiding premature GC.
            let max_lme = deg_me.min(n_rem as usize);
            if pfree + max_lme > iw.len() {
                compress_iw(&mut iw, &mut core, &mut pfree);
                if pfree + max_lme > iw.len() || pfree > iw.len() - iw.len().div_ceil(4) {
                    grow_iw(&mut iw, pfree + max_lme, n);
                }
            }
            let pme = unsafe { core.get_unchecked(me).pe } as usize;
            pme1 = pfree;
            pme2 = pfree;
            alloc_pfree = true;

            for p in pme..(pme + eln) {
                let e = unsafe { *iw.get_unchecked(p) }.to_usize();
                let ec = unsafe { *core.get_unchecked(e) };
                if ec.pe >= 0 {
                    let es = ec.pe as usize;
                    let el = ec.len.to_usize();
                    if pme2 + el > iw.len() {
                        grow_iw(&mut iw, pme2 + el, n);
                    }
                    for q in es..(es + el) {
                        let iv = unsafe { *iw.get_unchecked(q) };
                        let i = iv.to_usize();
                        let nvi = unsafe { *nv.get_unchecked(i) };
                        if nvi > 0 {
                            dk += nvi as u32;
                            unsafe {
                                *nv.get_unchecked_mut(i) = -nvi;
                                *iw.get_unchecked_mut(pme2) = iv;
                                let ci = *core.get_unchecked(i);
                                any_elem = any_elem.bitor(ci.elen);
                                unlink_bucket(i, ci.degree as usize, &mut head, &mut link);
                            }
                            pme2 += 1;
                        }
                    }
                    unsafe {
                        let ecm = core.get_unchecked_mut(e);
                        ecm.pe = flip(me);
                        ecm.len = L::ZERO;
                        ecm.w = 0;
                    }
                }
            }

            let var_rem = ln - eln;
            if pme2 + var_rem > iw.len() {
                grow_iw(&mut iw, pme2 + var_rem, n);
            }
            for p in (pme + eln)..(pme + ln) {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                let nvi = unsafe { *nv.get_unchecked(i) };
                if nvi > 0 {
                    dk += nvi as u32;
                    unsafe {
                        *nv.get_unchecked_mut(i) = -nvi;
                        *iw.get_unchecked_mut(pme2) = iv;
                        let ci = *core.get_unchecked(i);
                        any_elem = any_elem.bitor(ci.elen);
                        unlink_bucket(i, ci.degree as usize, &mut head, &mut link);
                    }
                    pme2 += 1;
                }
            }

            let lme_len = pme2 - pme1;
            if lme_len > L::MAX_USIZE {
                return None;
            }
            pfree = pme2;
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.pe = pme1 as i32;
                cm.len = L::from_usize(lme_len);
                cm.degree = dk;
            }
        }

        let lme_len = pme2 - pme1;
        if lme_len == 0 {
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.pe = EMPTY_PE;
                cm.len = L::ZERO;
                cm.degree = 0;
                cm.w = 0;
            }
            continue;
        }

        // ---------------------------------------------------------------------
        // Fast Path: |L_me| == 1 (degree-1 leaf / single-neighbor elimination)
        // Zero new fill edges; attach `me` to `i` and skip Phases 3-6 completely.
        // ---------------------------------------------------------------------
        if lme_len == 1 {
            let iv = unsafe { *iw.get_unchecked(pme1) };
            let i = iv.to_usize();
            if alloc_pfree && pme2 == pfree {
                pfree = pme1;
            }
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.pe = flip(i);
                cm.len = L::ZERO;
                cm.degree = 0;
                cm.w = 0;

                let nvi = (-*nv.get_unchecked(i)) as u32;
                *nv.get_unchecked_mut(i) = nvi as i32;
                let ci = core.get_unchecked_mut(i);
                let new_d = ci.degree.saturating_sub(nvk).min(n_rem - nvi);
                ci.degree = new_d;

                let d_idx = new_d as usize;
                push_bucket(iv, i, d_idx, &mut head, &mut link);
                if d_idx < mindeg {
                    mindeg = d_idx;
                }
            }
            continue;
        }

        // ---------------------------------------------------------------------
        // Phase 3: Compute external element weights |L_e \ L_me| via `w`
        //          (Skipped completely when no vertex in L_me has elements!)
        // ---------------------------------------------------------------------
        if any_elem != L::ZERO {
            if wflg > wflg_limit {
                reset_weights(&mut core, &mut wflg);
            }
            for p in pme1..pme2 {
                let i = unsafe { *iw.get_unchecked(p) }.to_usize();
                let ci = unsafe { *core.get_unchecked(i) };
                let eln_i = ci.elen.to_usize();
                if eln_i > 0 {
                    let nvi = unsafe { -*nv.get_unchecked(i) };
                    let pi = ci.pe as usize;
                    for q in pi..(pi + eln_i) {
                        let e = unsafe { *iw.get_unchecked(q) }.to_usize();
                        let ce = unsafe { core.get_unchecked_mut(e) };
                        let we = ce.w;
                        if we != 0 {
                            let base = if we >= wflg {
                                we
                            } else {
                                (ce.degree as i32) + wflg
                            };
                            ce.w = base - nvi;
                        }
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 4: Prune E_i & A_i, aggressive absorption, mass elimination of
        //          `len == 1` nodes into `me`, degree update, & zero-clear hash
        // ---------------------------------------------------------------------
        let use_hash = lme_len > 2;
        let h_size = if use_hash {
            (lme_len * 2).next_power_of_two().clamp(32, max_h_cap)
        } else {
            0
        };
        let h_mask = h_size.wrapping_sub(1);
        if use_hash {
            cur_gen = cur_gen.wrapping_add(2);
            if cur_gen == 0 {
                htable.fill(HashSlot {
                    stamp: 0,
                    head: V::NONE,
                });
                cur_gen = 2;
            }
        }

        let mut mass_elim_nv: u32 = 0;
        let mut merged_this_step = false;
        let mut hash_two = [0u32; 2];

        if any_elem == L::ZERO {
            // Specialized tight loop when every vertex in L_me has `elen == 0`.
            for p in pme1..pme2 {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                let nvi = unsafe { -*nv.get_unchecked(i) } as u32;
                let d_me = dk - nvi;
                let ci = unsafe { *core.get_unchecked(i) };
                let pi = ci.pe as usize;
                let end_all = pi + ci.len.to_usize();

                let mut dst = pi;
                let mut d_ext: u32 = 0;
                let mut hash: u32 = 0;

                for q in pi..end_all {
                    let jv = unsafe { *iw.get_unchecked(q) };
                    let nvj = unsafe { *nv.get_unchecked(jv.to_usize()) };
                    if nvj > 0 {
                        unsafe {
                            *iw.get_unchecked_mut(dst) = jv;
                        }
                        dst += 1;
                        d_ext += nvj as u32;
                        hash = hash.wrapping_add(jv.to_u32());
                    }
                }

                if dst == pi {
                    unsafe {
                        let cim = core.get_unchecked_mut(i);
                        cim.pe = flip(me);
                        cim.len = L::ZERO;
                        cim.elen = L::ZERO;
                        *nv.get_unchecked_mut(i) = 0;
                    }
                    mass_elim_nv += nvi;
                    merged_this_step = true;
                    any_merged = true;
                    continue;
                }

                if dst < end_all {
                    unsafe {
                        *iw.get_unchecked_mut(dst) = *iw.get_unchecked(pi);
                        *iw.get_unchecked_mut(pi) = me_v;
                    }
                    dst += 1;
                    let d = (d_ext + d_me).min(n_rem - nvi);
                    unsafe {
                        let cim = core.get_unchecked_mut(i);
                        cim.elen = L::ONE;
                        cim.len = L::from_usize(dst - pi);
                        cim.degree = d;
                    }
                } else {
                    let new_len = (dst - pi) + 1;
                    if new_len > L::MAX_USIZE {
                        return None;
                    }
                    if pfree + new_len > iw.len() {
                        grow_iw(&mut iw, pfree + new_len, n);
                    }
                    let new_pi = pfree;
                    iw[new_pi] = me_v;
                    for off in 0..(dst - pi) {
                        iw[new_pi + 1 + off] = iw[pi + off];
                    }
                    pfree += new_len;
                    core[i].pe = new_pi as i32;
                    core[i].elen = L::ONE;
                    core[i].len = L::from_usize(new_len);
                    core[i].degree = (d_ext + d_me).min(n_rem - nvi);
                }

                if use_hash {
                    let h = ((hash.wrapping_mul(HASH_MIX) >> 16) as usize) & h_mask;
                    let slot = unsafe { htable.get_unchecked_mut(h) };
                    let sgen = slot.stamp;
                    if (sgen ^ cur_gen) > 1 {
                        unsafe {
                            link.get_unchecked_mut(i).next = V::NONE;
                        }
                        slot.head = iv;
                        slot.stamp = cur_gen;
                    } else {
                        unsafe {
                            link.get_unchecked_mut(i).next = slot.head;
                        }
                        slot.head = iv;
                        if sgen == cur_gen {
                            slot.stamp = cur_gen | 1;
                            dup_buckets.push(h as u32);
                        }
                    }
                } else {
                    hash_two[p - pme1] = hash;
                }
            }
        } else {
            for p in pme1..pme2 {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                let nvi = unsafe { -*nv.get_unchecked(i) } as u32;
                let d_me = dk - nvi;
                let ci = unsafe { *core.get_unchecked(i) };
                let pi = ci.pe as usize;
                let eln_i = ci.elen.to_usize();
                let len_i = ci.len.to_usize();
                let end_e = pi + eln_i;
                let end_all = pi + len_i;

                let mut dst = pi;
                let mut new_eln: usize = 0;
                let mut d_ext: u32 = 0;
                let mut hash: u32 = 0;

                // 4a. Scan E_i: 1-comparison hot path for live elements; cold absorption.
                for q in pi..end_e {
                    let ev = unsafe { *iw.get_unchecked(q) };
                    let e = ev.to_usize();
                    let we = unsafe { core.get_unchecked(e).w };
                    if we > wflg {
                        unsafe {
                            *iw.get_unchecked_mut(dst) = ev;
                        }
                        dst += 1;
                        new_eln += 1;
                        d_ext += (we - wflg) as u32;
                        hash = hash.wrapping_add(ev.to_u32());
                    } else if we != 0 {
                        let ce = unsafe { core.get_unchecked_mut(e) };
                        ce.pe = flip(me);
                        ce.len = L::ZERO;
                        ce.w = 0;
                    }
                }

                // 4b. Scan A_i: keep live principal variables not in L_me (L2-hot `nv`).
                for q in end_e..end_all {
                    let jv = unsafe { *iw.get_unchecked(q) };
                    let nvj = unsafe { *nv.get_unchecked(jv.to_usize()) };
                    if nvj > 0 {
                        unsafe {
                            *iw.get_unchecked_mut(dst) = jv;
                        }
                        dst += 1;
                        d_ext += nvj as u32;
                        hash = hash.wrapping_add(jv.to_u32());
                    }
                }

                // Mass elimination: `i` is only adjacent to `me` (zero fill).
                if dst == pi {
                    unsafe {
                        let cim = core.get_unchecked_mut(i);
                        cim.pe = flip(me);
                        cim.len = L::ZERO;
                        cim.elen = L::ZERO;
                        *nv.get_unchecked_mut(i) = 0;
                    }
                    mass_elim_nv += nvi;
                    merged_this_step = true;
                    any_merged = true;
                    continue;
                }

                // Insert `me` at the end of E_i in O(1).
                if dst < end_all {
                    let ip = pi + new_eln;
                    if ip < dst {
                        unsafe {
                            *iw.get_unchecked_mut(dst) = *iw.get_unchecked(ip);
                        }
                    }
                    unsafe {
                        *iw.get_unchecked_mut(ip) = me_v;
                    }
                    new_eln += 1;
                    dst += 1;
                    let d_bound = d_ext + d_me;
                    let d = if new_eln == 1 {
                        d_bound.min(n_rem - nvi)
                    } else {
                        d_bound.min(ci.degree.saturating_add(d_me)).min(n_rem - nvi)
                    };
                    unsafe {
                        let cim = core.get_unchecked_mut(i);
                        cim.elen = L::from_usize(new_eln);
                        cim.len = L::from_usize(dst - pi);
                        cim.degree = d;
                    }
                } else {
                    let new_len = (dst - pi) + 1;
                    if new_len > L::MAX_USIZE {
                        return None;
                    }
                    if pfree + new_len > iw.len() {
                        grow_iw(&mut iw, pfree + new_len, n);
                    }
                    let new_pi = pfree;
                    for off in 0..new_eln {
                        iw[new_pi + off] = iw[pi + off];
                    }
                    iw[new_pi + new_eln] = me_v;
                    let vc = (dst - pi) - new_eln;
                    for off in 0..vc {
                        iw[new_pi + new_eln + 1 + off] = iw[pi + new_eln + off];
                    }
                    new_eln += 1;
                    pfree += new_len;
                    let d_bound = d_ext + d_me;
                    let d = if new_eln == 1 {
                        d_bound.min(n_rem - nvi)
                    } else {
                        d_bound.min(ci.degree.saturating_add(d_me)).min(n_rem - nvi)
                    };
                    core[i].pe = new_pi as i32;
                    core[i].elen = L::from_usize(new_eln);
                    core[i].len = L::from_usize(new_len);
                    core[i].degree = d;
                }

                if use_hash {
                    let h = ((hash.wrapping_mul(HASH_MIX) >> 16) as usize) & h_mask;
                    let slot = unsafe { htable.get_unchecked_mut(h) };
                    let sgen = slot.stamp;
                    if (sgen ^ cur_gen) > 1 {
                        unsafe {
                            link.get_unchecked_mut(i).next = V::NONE;
                        }
                        slot.head = iv;
                        slot.stamp = cur_gen;
                    } else {
                        unsafe {
                            link.get_unchecked_mut(i).next = slot.head;
                        }
                        slot.head = iv;
                        if sgen == cur_gen {
                            slot.stamp = cur_gen | 1;
                            dup_buckets.push(h as u32);
                        }
                    }
                } else {
                    hash_two[p - pme1] = hash;
                }
            }

            if dk > lemax {
                lemax = dk;
            }
            wflg += (lemax as i32) + 1;
            if wflg > wflg_limit {
                reset_weights(&mut core, &mut wflg);
            }
        }

        if mass_elim_nv > 0 {
            nel += mass_elim_nv as usize;
            n_rem -= mass_elim_nv;
            dk -= mass_elim_nv;
            unsafe {
                *nv.get_unchecked_mut(me) -= mass_elim_nv as i32;
                core.get_unchecked_mut(me).degree = dk;
            }
        }

        // ---------------------------------------------------------------------
        // Phase 5: Supervariable detection (colliding buckets only, zero clear!)
        // ---------------------------------------------------------------------
        if !use_hash {
            if !merged_this_step && hash_two[0] == hash_two[1] {
                let i = unsafe { *iw.get_unchecked(pme1) }.to_usize();
                let j = unsafe { *iw.get_unchecked(pme1 + 1) }.to_usize();
                let ci = unsafe { *core.get_unchecked(i) };
                let cj = unsafe { *core.get_unchecked(j) };
                if ci.len == cj.len && ci.elen == cj.elen && ci.len.to_usize() > 1 {
                    let len_i = ci.len.to_usize();
                    let pi = ci.pe as usize;
                    let pj = cj.pe as usize;
                    let eq = if len_i == 2 {
                        let off = if ci.elen == L::TWO { 0 } else { 1 };
                        unsafe { *iw.get_unchecked(pi + off) == *iw.get_unchecked(pj + off) }
                    } else {
                        if wflg > wflg_limit {
                            reset_weights(&mut core, &mut wflg);
                        }
                        for q in pi..(pi + len_i) {
                            unsafe {
                                core.get_unchecked_mut((*iw.get_unchecked(q)).to_usize()).w = wflg;
                            }
                        }
                        let mut ok = true;
                        for q in pj..(pj + len_i) {
                            if unsafe { core.get_unchecked((*iw.get_unchecked(q)).to_usize()).w }
                                != wflg
                            {
                                ok = false;
                                break;
                            }
                        }
                        wflg += 1;
                        ok
                    };
                    if eq {
                        unsafe {
                            let nvi = (-*nv.get_unchecked(i)) as u32;
                            let nvj = (-*nv.get_unchecked(j)) as u32;
                            let cjm = core.get_unchecked_mut(j);
                            cjm.pe = flip(i);
                            cjm.len = L::ZERO;
                            cjm.elen = L::ZERO;
                            *nv.get_unchecked_mut(i) += *nv.get_unchecked(j);
                            *nv.get_unchecked_mut(j) = 0;
                            core.get_unchecked_mut(i).degree = ci
                                .degree
                                .saturating_sub(nvj)
                                .min(cj.degree.saturating_sub(nvi));
                        }
                        merged_this_step = true;
                        any_merged = true;
                    }
                }
            }
        } else if !dup_buckets.is_empty() {
            for &hb in &dup_buckets {
                let mut cur = unsafe { htable.get_unchecked(hb as usize).head };
                while cur != V::NONE {
                    let i = cur.to_usize();
                    let nxt = unsafe { link.get_unchecked(i).next };
                    if nxt == V::NONE {
                        break;
                    }
                    let ci = unsafe { *core.get_unchecked(i) };
                    let len_i = ci.len.to_usize();
                    let elen_i = ci.elen;
                    let pi = ci.pe as usize;

                    if len_i == 2 {
                        let off = if elen_i == L::TWO { 0 } else { 1 };
                        let other_i = unsafe { *iw.get_unchecked(pi + off) };
                        let mut jlast = i;
                        let mut jcur = nxt;
                        while jcur != V::NONE {
                            let j = jcur.to_usize();
                            let jnext = unsafe { link.get_unchecked(j).next };
                            let cj = unsafe { *core.get_unchecked(j) };
                            if cj.len == L::TWO
                                && cj.elen == elen_i
                                && unsafe { *iw.get_unchecked(cj.pe as usize + off) } == other_i
                            {
                                unsafe {
                                    let nvi = (-*nv.get_unchecked(i)) as u32;
                                    let nvj = (-*nv.get_unchecked(j)) as u32;
                                    let cjm = core.get_unchecked_mut(j);
                                    cjm.pe = flip(i);
                                    cjm.len = L::ZERO;
                                    cjm.elen = L::ZERO;
                                    *nv.get_unchecked_mut(i) += *nv.get_unchecked(j);
                                    *nv.get_unchecked_mut(j) = 0;
                                    let cim = core.get_unchecked_mut(i);
                                    cim.degree = cim
                                        .degree
                                        .saturating_sub(nvj)
                                        .min(cj.degree.saturating_sub(nvi));
                                    link.get_unchecked_mut(jlast).next = jnext;
                                }
                                merged_this_step = true;
                                any_merged = true;
                            } else {
                                jlast = j;
                            }
                            jcur = jnext;
                        }
                    } else {
                        let mut marked = false;
                        let mut jlast = i;
                        let mut jcur = nxt;
                        while jcur != V::NONE {
                            let j = jcur.to_usize();
                            let jnext = unsafe { link.get_unchecked(j).next };
                            let cj = unsafe { *core.get_unchecked(j) };
                            if cj.len == ci.len && cj.elen == elen_i {
                                if !marked {
                                    if wflg > wflg_limit {
                                        reset_weights(&mut core, &mut wflg);
                                    }
                                    for q in pi..(pi + len_i) {
                                        unsafe {
                                            core.get_unchecked_mut(
                                                (*iw.get_unchecked(q)).to_usize(),
                                            )
                                            .w = wflg;
                                        }
                                    }
                                    marked = true;
                                }
                                let pj = cj.pe as usize;
                                let mut eq = true;
                                for q in pj..(pj + len_i) {
                                    if unsafe {
                                        core.get_unchecked((*iw.get_unchecked(q)).to_usize()).w
                                    } != wflg
                                    {
                                        eq = false;
                                        break;
                                    }
                                }
                                if eq {
                                    unsafe {
                                        let nvi = (-*nv.get_unchecked(i)) as u32;
                                        let nvj = (-*nv.get_unchecked(j)) as u32;
                                        let cjm = core.get_unchecked_mut(j);
                                        cjm.pe = flip(i);
                                        cjm.len = L::ZERO;
                                        cjm.elen = L::ZERO;
                                        *nv.get_unchecked_mut(i) += *nv.get_unchecked(j);
                                        *nv.get_unchecked_mut(j) = 0;
                                        let cim = core.get_unchecked_mut(i);
                                        cim.degree = cim
                                            .degree
                                            .saturating_sub(nvj)
                                            .min(cj.degree.saturating_sub(nvi));
                                        link.get_unchecked_mut(jlast).next = jnext;
                                    }
                                    merged_this_step = true;
                                    any_merged = true;
                                } else {
                                    jlast = j;
                                }
                            } else {
                                jlast = j;
                            }
                            jcur = jnext;
                        }
                        if marked {
                            wflg += 1;
                        }
                    }
                    cur = unsafe { link.get_unchecked(i).next };
                }
            }
            dup_buckets.clear();
        }

        // ---------------------------------------------------------------------
        // Phase 6: Finalize element `me` and re-insert surviving L_me into buckets
        // ---------------------------------------------------------------------
        if !merged_this_step {
            for p in pme1..pme2 {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                unsafe {
                    let nvi = (-*nv.get_unchecked(i)) as u32;
                    *nv.get_unchecked_mut(i) = nvi as i32;
                    let ci = core.get_unchecked_mut(i);
                    let d = ci.degree.min(n_rem - nvi);
                    ci.degree = d;
                    let d_idx = d as usize;
                    push_bucket(iv, i, d_idx, &mut head, &mut link);
                    if d_idx < mindeg {
                        mindeg = d_idx;
                    }
                }
            }
            unsafe {
                core.get_unchecked_mut(me).w = 1;
            }
        } else {
            let mut dst = pme1;
            for p in pme1..pme2 {
                let iv = unsafe { *iw.get_unchecked(p) };
                let i = iv.to_usize();
                let nv_neg = unsafe { *nv.get_unchecked(i) };
                if nv_neg == 0 {
                    continue;
                }
                let nvi = (-nv_neg) as u32;
                unsafe {
                    *nv.get_unchecked_mut(i) = nvi as i32;
                    *iw.get_unchecked_mut(dst) = iv;
                    dst += 1;
                    let ci = core.get_unchecked_mut(i);
                    let d = ci.degree.saturating_sub(mass_elim_nv).min(n_rem - nvi);
                    ci.degree = d;
                    let d_idx = d as usize;
                    push_bucket(iv, i, d_idx, &mut head, &mut link);
                    if d_idx < mindeg {
                        mindeg = d_idx;
                    }
                }
            }
            if alloc_pfree && pme2 == pfree {
                pfree = dst;
            }
            let fl = dst - pme1;
            unsafe {
                let cm = core.get_unchecked_mut(me);
                cm.len = L::from_usize(fl);
                if fl == 0 {
                    cm.pe = EMPTY_PE;
                    cm.w = 0;
                } else {
                    cm.w = 1;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Phase 7: Path-compress merged variables & postorder assembly tree
    //    Reuses L2-hot `iw[0..2n]` as `(child_head, child_next)` and `head` as
    //    `merged_head` (zero extra n-allocations!).
    // -------------------------------------------------------------------------
    // The lists have expired. Postorder uses usize offsets and can
    // require more than the clipped spare space for more than 2^30 vertices.
    if iw.len() < 2 * n {
        iw.resize(2 * n, V::NONE);
    }
    let (child_head, rest) = iw.split_at_mut(n);
    let child_next = &mut rest[..n];
    child_head.fill(V::NONE);

    let merged_head = &mut head;
    if any_merged {
        merged_head.fill(V::NONE);
        for j in 0..n {
            if nv[j] == 0 && core[j].pe != EMPTY_PE {
                let mut p = unflip(core[j].pe);
                while nv[p] == 0 {
                    p = unflip(core[p].pe);
                }
                let mut x = j;
                while x != p {
                    let nx = unflip(core[x].pe);
                    core[x].pe = flip(p);
                    x = nx;
                }
                link[j].next = merged_head[p];
                merged_head[p] = V::from_usize(j);
            }
        }
    }

    let mut roots: Vec<usize> = Vec::new();
    for &uv in elim_order.iter().rev() {
        let u = uv.to_usize();
        let p = unsafe { core.get_unchecked(u).pe };
        if p == EMPTY_PE {
            roots.push(u);
        } else {
            let mut parent = unflip(p);
            if unsafe { *nv.get_unchecked(parent) } == 0 {
                parent = unflip(unsafe { core.get_unchecked(parent).pe });
            }
            unsafe {
                *child_next.get_unchecked_mut(u) = *child_head.get_unchecked(parent);
                *child_head.get_unchecked_mut(parent) = uv;
            }
        }
    }
    roots.reverse();

    let mut perm = Vec::with_capacity(n);
    let mut stack: Vec<usize> = Vec::with_capacity(64);
    for root in roots {
        stack.push(root);
        while let Some(&u) = stack.last() {
            let c = unsafe { *child_head.get_unchecked(u) };
            if c != V::NONE {
                unsafe {
                    *child_head.get_unchecked_mut(u) = *child_next.get_unchecked(c.to_usize());
                }
                stack.push(c.to_usize());
            } else {
                stack.pop();
                perm.push(u);
                if any_merged {
                    let mut m = unsafe { *merged_head.get_unchecked(u) };
                    while m != V::NONE {
                        perm.push(m.to_usize());
                        m = unsafe { link.get_unchecked(m.to_usize()).next };
                    }
                }
            }
        }
    }

    if !dense_nodes.is_empty() {
        dense_nodes.sort_unstable();
        perm.extend(dense_nodes.into_iter().map(|(_, v)| v));
    }

    debug_assert_eq!(perm.len(), n);
    Some(perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_clips_only_spare_capacity() {
        let limit = i32::MAX as usize;
        assert_eq!(initial_iw_len(10, 7), 93);
        assert_eq!(initial_iw_len(limit - 2, 8), limit);
        assert_eq!(iw_capacity(limit, usize::MAX), limit);
        assert!(std::panic::catch_unwind(|| initial_iw_len(limit + 1, 8)).is_err());
        let mut iw = vec![1u32; 4];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            grow_iw(&mut iw, limit + 1, 8)
        }));
        assert!(result.is_err());
        assert_eq!(iw, [1; 4]);
    }

    /// Build full symmetric CSC adjacency without diagonal from undirected edge list.
    fn build_adj(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        for i in 0..n {
            adj[i].sort_unstable();
            adj[i].dedup();
            row_idx.extend_from_slice(&adj[i]);
            col_ptr[i + 1] = row_idx.len();
        }
        (col_ptr, row_idx)
    }

    /// Build a 2D `nx x ny` 5-point grid graph.
    fn build_grid_2d(nx: usize, ny: usize) -> (usize, Vec<usize>, Vec<usize>) {
        let n = nx * ny;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                if x + 1 < nx {
                    edges.push((u, u + 1));
                }
                if y + 1 < ny {
                    edges.push((u, u + nx));
                }
            }
        }
        let (col_ptr, row_idx) = build_adj(n, &edges);
        (n, col_ptr, row_idx)
    }

    /// Verify `perm` is a valid bijection on `0..n`.
    fn assert_bijection(n: usize, perm: &[usize]) {
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &v in perm {
            assert!(v < n, "out of bounds index {v} for n={n}");
            assert!(!seen[v], "duplicate index {v}");
            seen[v] = true;
        }
    }

    /// Compute exact symbolic Cholesky lower-triangle `nnz(L)` (including diagonal)
    /// for ordering `perm[new] = old` via elimination tree + exact column counts.
    fn symbolic_nnz_l(n: usize, col_ptr: &[usize], row_idx: &[usize], perm: &[usize]) -> usize {
        if n == 0 {
            return 0;
        }
        let mut inv = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv[old_i] = new_i;
        }

        let mut upper = vec![Vec::new(); n];
        for old_c in 0..n {
            let c = inv[old_c];
            for &old_r in &row_idx[col_ptr[old_c]..col_ptr[old_c + 1]] {
                let r = inv[old_r];
                if r < c {
                    upper[c].push(r);
                }
            }
        }

        let mut parent = vec![usize::MAX; n];
        let mut ancestor = vec![usize::MAX; n];
        for k in 0..n {
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && r != k {
                    let next_r = ancestor[r];
                    ancestor[r] = k;
                    if next_r == usize::MAX {
                        parent[r] = k;
                        break;
                    }
                    r = next_r;
                }
            }
        }

        let mut mark = vec![usize::MAX; n];
        let mut nnz_l = n;
        for k in 0..n {
            mark[k] = k;
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && mark[r] != k {
                    mark[r] = k;
                    nnz_l += 1;
                    r = parent[r];
                }
            }
        }
        nnz_l
    }

    #[test]
    fn test_empty_and_singleton() {
        assert_eq!(compute_amd(0, &[0], &[]), Vec::<usize>::new());
        assert_eq!(compute_amd(1, &[0, 0], &[]), vec![0]);
    }

    #[test]
    fn test_isolated_and_disconnected_components() {
        let n = 15;
        let edges = vec![
            (1, 2),
            (2, 3),
            (3, 4),
            (5, 6),
            (5, 8),
            (5, 9),
            (6, 8),
            (6, 9),
            (8, 9),
            (10, 11),
            (10, 12),
            (10, 13),
        ];
        let (col_ptr, row_idx) = build_adj(n, &edges);
        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);

        let mut inv = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv[old_i] = new_i;
        }
        let leaves_before_center = [11usize, 12, 13]
            .iter()
            .filter(|&&leaf| inv[leaf] < inv[10])
            .count();
        assert!(
            leaves_before_center >= 2,
            "expected at least 2 leaves eliminated before star center, got {leaves_before_center}"
        );

        let nnz_l = symbolic_nnz_l(n, &col_ptr, &row_idx, &perm);
        assert_eq!(nnz_l, n + edges.len());
    }

    #[test]
    fn test_complete_graph_supervariables() {
        let n = 40;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        let (col_ptr, row_idx) = build_adj(n, &edges);
        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
        assert_eq!(
            symbolic_nnz_l(n, &col_ptr, &row_idx, &perm),
            n * (n + 1) / 2
        );
    }

    #[test]
    fn test_grid_2d_fill_much_lower_than_natural() {
        let (n, col_ptr, row_idx) = build_grid_2d(35, 35);
        let natural: Vec<usize> = (0..n).collect();
        let amd_perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &amd_perm);

        let nnz_nat = symbolic_nnz_l(n, &col_ptr, &row_idx, &natural);
        let nnz_amd = symbolic_nnz_l(n, &col_ptr, &row_idx, &amd_perm);
        assert!(
            nnz_amd * 2 < nnz_nat,
            "expected AMD fill ({nnz_amd}) to be < 50% of natural fill ({nnz_nat})"
        );
    }

    #[test]
    fn test_kkt_arrow_and_dense_rows() {
        let n = 500;
        let n_dense_rows = 5;
        let mut edges = Vec::new();
        for d in 0..n_dense_rows {
            for v in n_dense_rows..n {
                edges.push((d, v));
            }
        }
        for v in n_dense_rows..(n - 1) {
            edges.push((v, v + 1));
        }

        let (col_ptr, row_idx) = build_adj(n, &edges);
        let natural: Vec<usize> = (0..n).collect();
        let amd_perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &amd_perm);

        let tail = &amd_perm[(n - n_dense_rows)..n];
        for d in 0..n_dense_rows {
            assert!(tail.contains(&d), "expected dense row {d} in tail {tail:?}");
        }

        let nnz_nat = symbolic_nnz_l(n, &col_ptr, &row_idx, &natural);
        let nnz_amd = symbolic_nnz_l(n, &col_ptr, &row_idx, &amd_perm);
        assert!(
            nnz_amd * 20 < nnz_nat,
            "expected AMD fill ({nnz_amd}) << natural fill ({nnz_nat}) on KKT dense-row graph"
        );
    }

    #[test]
    fn test_p99_hybrid_graded_bbd_below_sqrt_cap() {
        // Graded BBD graph mimicking c-64: n = 4000 (10*sqrt(n) = 632),
        // 15 border rows with degree 120..200 (well below 632!), while 99% of vertices have deg <= 6.
        // P99Hybrid sets thr = max(32, floor(3.5 * 6)) = 32, stripping all 15 border rows.
        let n = 4000;
        let n_border = 15;
        let mut edges = Vec::new();
        for b in 0..n_border {
            let span = 120 + b * 5;
            let base = n_border + b * 200;
            for k in 0..span {
                let target = base + (k % (n - base));
                edges.push((b, target));
            }
        }
        for v in n_border..(n - 1) {
            edges.push((v, v + 1));
        }

        let (col_ptr, row_idx) = build_adj(n, &edges);
        let (thr, max_len) = compute_p99_dense_threshold_from_col_ptr(n, &col_ptr);
        assert!(thr <= 40, "expected P99Hybrid threshold <= 40, got {thr}");
        assert!(max_len >= 120);

        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
        let tail = &perm[(n - n_border)..n];
        for b in 0..n_border {
            assert!(
                tail.contains(&b),
                "expected graded BBD border row {b} in tail {tail:?}"
            );
        }
    }

    #[test]
    fn test_p99_hybrid_zero_false_positives_on_regular_mesh() {
        // Regular 3D-like mesh where most nodes have deg ~40 and a few boundary/hub nodes have deg 90.
        // max/p99 = 90/40 = 2.25 < 3.5 => threshold must exceed max_deg (zero stripped).
        let n = 1000;
        let mut col_ptr = Vec::with_capacity(n + 1);
        col_ptr.push(0);
        for j in 0..n {
            let d = if j < 5 { 90 } else { 40 };
            col_ptr.push(col_ptr[j] + d);
        }
        let (thr, max_len) = compute_p99_dense_threshold_from_col_ptr(n, &col_ptr);
        assert_eq!(max_len, 90);
        assert!(
            thr >= max_len,
            "expected zero false positives (thr={thr} >= max_len={max_len})"
        );
    }

    #[test]
    fn test_dirty_input_with_duplicates_and_diagonals() {
        let n = 6;
        let col_ptr = vec![0, 4, 8, 12, 16, 20, 23];
        let row_idx = vec![
            0, 1, 1, 2, // col 0
            0, 1, 2, 0, // col 1
            0, 1, 3, 2, // col 2
            2, 3, 4, 4, // col 3
            3, 5, 4, 3, // col 4
            4, 5, 4, // col 5
        ];
        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
    }

    #[test]
    fn test_garbage_collection_stress_and_large_grid() {
        let (n, col_ptr, row_idx) = build_grid_2d(100, 100);
        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);

        let natural: Vec<usize> = (0..n).collect();
        let nnz_nat = symbolic_nnz_l(n, &col_ptr, &row_idx, &natural);
        let nnz_amd = symbolic_nnz_l(n, &col_ptr, &row_idx, &perm);
        assert!(
            nnz_amd * 4 < nnz_nat,
            "expected AMD fill ({nnz_amd}) < 25% of natural fill ({nnz_nat}) on 100x100 grid"
        );
    }

    #[test]
    fn test_u32_tier_above_u16_max() {
        // Exercise the V = u32, L = u16 path (n = 66,000 > u16::MAX) on a banded ring graph.
        let n = 66_000;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(2 * n);
        col_ptr.push(0);
        for i in 0..n {
            if i > 0 {
                row_idx.push(i - 1);
            }
            if i + 1 < n {
                row_idx.push(i + 1);
            }
            col_ptr.push(row_idx.len());
        }
        let perm = compute_amd(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
    }

    #[test]
    #[should_panic(expected = "col_ptr length")]
    fn test_compute_amd_rejects_wrong_col_ptr_len() {
        let _ = compute_amd(3, &[0, 0, 0], &[]);
    }

    #[test]
    #[should_panic(expected = "col_ptr[0]")]
    fn test_compute_amd_rejects_nonzero_col_ptr_start() {
        let _ = compute_amd(2, &[1, 1, 1], &[0]);
    }

    #[test]
    #[should_panic(expected = "non-monotonic col_ptr")]
    fn test_compute_amd_rejects_non_monotonic_col_ptr() {
        let _ = compute_amd(3, &[0, 2, 1, 2], &[1, 2]);
    }

    #[test]
    #[should_panic(expected = "col_ptr[n]")]
    fn test_compute_amd_rejects_short_row_idx() {
        let _ = compute_amd(2, &[0, 1, 3], &[1, 0]);
    }
}
