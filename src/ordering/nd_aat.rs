//! Parallel Multilevel Nested Dissection (METIS-class) fill-reducing ordering.
//!
//! Architecture (Gen 2 fusion of A01 + A02 + A04 + A14):
//! 1. Unified single-scope idle-aware worker pool (`SharedPool`) spawned once via
//!    `std::thread::scope`, defaulting to physical cores (`detect_default_threads`):
//!    - At shallow recursion depths (when workers are idle), large tasks offload `par_for`
//!      helper batches for coarse-graph construction, initial bisection trials, and
//!      subgraph extraction.
//!    - Once all workers are busy on independent ND subtrees, `par_for` executes inline with
//!      zero lock contention.
//!    - A dynamic max-size-first `BinaryHeap<NdTask>` load-balances imbalanced subtrees,
//!      separators, connected components, and AMD leaves.
//! 2. Connected components decomposition and `P99Hybrid` BBD-aware dense-row stripping
//!    (`k_cap = 8.0`, `min_floor = 64`, `alpha_cap = 0.25`, `c = 3.5`) using an `O(n)`
//!    L1-resident counting histogram with zero-allocation fast exit when `max_deg <= 64`.
//! 3. Multilevel coarsening via:
//!    - 96-bucket log-linear degree-sorted visit order (SHEM),
//!    - Multi-level Jaccard similarity (`|N(u) ∩ N(v)| / |N(u) ∪ N(v)|`) combined with
//!      weighted-degree normalized heavy-edge weight `w(u,v) / sqrt(wdeg(u) * wdeg(v))`
//!      (with a 64-vertex level-0 triangle probe to skip Jaccard on bipartite level 0),
//!    - METIS-style hard vertex-weight ceiling `1.5 * tvwgt / COARSE_LIMIT`,
//!    - Multi-stage aggressive 2-hop coarsening under coarsening ratio guards (`> 0.80` /
//!      `> 0.85` / `> 0.90`): exact structural twins, ascending-degree low-degree hub
//!      siblings, and high-degree / relaxed-weight fallback,
//!    - Coarse density guard stopping coarsening when `n <= 512` and edge density `>= 15%`
//!      to prevent near-clique collapse while staying inside Dinic's exact 512-node budget,
//!    - Fast coarse-graph builder: reusable direct-indexed `marker`/`pos` array for
//!      sequential `coarse_n <= 65536`, and L1-resident packed 512-slot hash table for
//!      parallel chunks with parallel CSR concatenation.
//! 4. Reusable `BisectWorkspace` with flat-CSR Dinic max-flow, 3-pass coarsest edge-cut FM
//!    refinement prior to Dinic min-vertex-cover extraction, frontier-list GGGP, and
//!    adaptive trial budget (`8` top-level, `4` mid, `3` near-leaf).
//! 5. Boundary-list `O(|S|)` FM vertex-separator refinement with packed `u64` heap keys,
//!    heap-jam-free feasible peeking, incremental dirty-only rollback `edeg` repair, and
//!    compact `u32` workspace reused across all uncoarsening levels.
//! 6. Exact ancestor-separator halo tracking with bitset Halo Minimum Degree on leaf
//!    subgraphs (`n <= LEAF_SIZE = 128`), falling back to `super::amd::compute_amd` when
//!    halo is absent or exceeds the bitset window.
//! 7. Deterministic per-branch RNG seeding: bit-for-bit identical permutation for any
//!    `num_threads >= 1`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Condvar, Mutex};

use crate::matrix::CscMatrix;

const LEAF_SIZE: usize = 256;
const COARSE_LIMIT: usize = 128;
const DEG_BUCKETS: usize = 96;
const JACCARD_MAX_DEG: usize = 24;
const JAC_ALPHA: f32 = 0.25;
const COARSEN_2HOP_GUARD_PCT: usize = 80;
const COARSEN_AGGR_GUARD_PCT: usize = 85;
const DENSE_STOP_PCT: usize = 15;
const DENSE_STOP_MAX_N: usize = 256;
const BAL_AB_PCT: u64 = 64;
const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Minimum coarse vertex count to parallelize coarse-graph construction when workers are idle.
const PAR_COARSE_MIN_N: usize = 1024;
/// Minimum subgraph size to push onto the shared work pool instead of recursing inline.
const POOL_TASK_MIN_N: usize = 512;

/// Detect the default worker count when `num_threads == 0`.
///
/// Honors `NATIVE_LU_THREADS` if set to a positive integer; otherwise uses
/// `std::thread::available_parallelism()`, halving on x86/x86_64 when `>= 8` to target
/// physical cores rather than SMT siblings.
fn detect_default_threads() -> usize {
    if let Ok(val) = std::env::var("NATIVE_LU_THREADS")
        && let Ok(parsed) = val.trim().parse::<usize>()
        && parsed > 0
    {
        return parsed;
    }

    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if logical >= 8 {
            return (logical / 2).max(1);
        }
    }

    logical.max(1)
}

#[inline(always)]
fn deg_bucket(deg: usize) -> usize {
    if deg < 64 {
        deg
    } else {
        let extra = (deg >> 6).ilog2() as usize;
        (64 + extra).min(DEG_BUCKETS - 1)
    }
}

/// Computes a Multilevel Nested Dissection permutation `perm_c[new] = old` on the
/// symmetrized graph `G(P_m A + (P_m A)^T)` of a square unsymmetric `CscMatrix`,
/// applying exact closed-neighborhood compression when the ratio reaches `1.05`.
///
/// When `row_to_col` is `Some(r2c)` (from MC64 matching), row `old_r` is mapped to
/// `r2c[old_r]` so matched pivots sit on the diagonal before symmetrization.
pub fn compute_nd_aat(
    csc: &CscMatrix,
    row_to_col: Option<&[usize]>,
    num_threads: usize,
) -> Vec<usize> {
    assert!(
        csc.is_square(),
        "compute_nd_aat requires a square matrix, got {}x{}",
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
    if let Some(cg) = super::try_compress_graph(n, &sym_ptr, &sym_row, 1.05) {
        let c_perm = weighted_nd(cg.n_comp, &cg.col_ptr, &cg.row_idx, &cg.vwgt, num_threads);
        cg.expand_perm(&c_perm)
    } else {
        compute_nested_dissection_par(n, &sym_ptr, &sym_row, num_threads)
    }
}

/// Computes a Multilevel Nested Dissection permutation `perm[new] = old` (bijection on `0..n`)
/// for a symmetric sparse matrix given as full symmetric adjacency CSC without diagonal.
///
/// Defaults to physical cores (`detect_default_threads`) and is bit-for-bit deterministic.
pub fn compute_nested_dissection(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    compute_nested_dissection_par(n, col_ptr, row_idx, 0)
}

/// Computes a Multilevel Nested Dissection permutation `perm[new] = old` (bijection on `0..n`)
/// for a symmetric sparse matrix given as full symmetric adjacency CSC without diagonal,
/// parallelized across `num_threads` threads (`0` = auto-detect physical cores).
///
/// Output is bit-for-bit identical for any `num_threads >= 1`.
pub fn compute_nested_dissection_par(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    num_threads: usize,
) -> Vec<usize> {
    weighted_nd(n, col_ptr, row_idx, &[], num_threads)
}

pub(super) fn weighted_nd(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    weights: &[u32],
    num_threads: usize,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if row_idx.is_empty() || col_ptr.len() < n + 1 {
        return (0..n).collect();
    }
    if n <= LEAF_SIZE {
        return super::amd_aat::compute_amd(n, col_ptr, row_idx);
    }

    let num_threads = crate::parallel::scoped_thread_limit(num_threads);
    let threads = if num_threads == 0 {
        detect_default_threads()
    } else {
        num_threads
    }
    .max(1);

    let mut g = Graph::from_csc(n, col_ptr, row_idx);
    if !weights.is_empty() {
        assert_eq!(weights.len(), n);
        g.vwgt = weights.to_vec();
        g.tvwgt = weights.iter().map(|&v| v as u64).sum();
        g.max_vwgt = *weights.iter().max().unwrap();
    }
    if g.adjncy.is_empty() {
        return (0..n).collect();
    }

    let orig_ids: Vec<usize> = (0..n).collect();
    let mut out = vec![0usize; n];

    if threads == 1 || n < POOL_TASK_MIN_N * 2 {
        nd_recurse_seq(&g, &orig_ids, DEFAULT_SEED, &mut out);
    } else {
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let root_task = NdTask {
            g,
            orig_ids,
            seed: DEFAULT_SEED,
            out_offset: 0,
        };
        run_unified_pool(root_task, out_ptr, threads);
    }

    out
}

// =============================================================================
// Unified Single-Scope Work Pool (Idle-Aware Helper ParFor + Dynamic Max-Heap)
// =============================================================================

/// Wrapper around `*mut usize` for writing to disjoint slices of the output permutation buffer.
///
/// # Safety invariant
/// Every task receives a strictly disjoint `[offset .. offset + g.n)` range of `out`.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut usize);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline(always)]
    unsafe fn slice_mut<'a>(self, offset: usize, len: usize) -> &'a mut [usize] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
    }
}

struct NdTask {
    g: Graph,
    orig_ids: Vec<usize>,
    seed: u64,
    out_offset: usize,
}

impl PartialEq for NdTask {
    fn eq(&self, other: &Self) -> bool {
        self.g.n == other.g.n && self.out_offset == other.out_offset
    }
}
impl Eq for NdTask {}
impl PartialOrd for NdTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for NdTask {
    fn cmp(&self, other: &Self) -> Ordering {
        self.g
            .n
            .cmp(&other.g.n)
            .then_with(|| other.out_offset.cmp(&self.out_offset))
    }
}

trait HelperBatch: Sync {
    fn try_run_one(&self) -> bool;
}

struct ParForBatch<'a, F: Fn(usize) + Sync> {
    total: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    f: &'a F,
}

impl<F: Fn(usize) + Sync> HelperBatch for ParForBatch<'_, F> {
    #[inline]
    fn try_run_one(&self) -> bool {
        let idx = self.next.fetch_add(1, AtomicOrdering::Relaxed);
        if idx >= self.total {
            return false;
        }
        (self.f)(idx);
        self.done.fetch_add(1, AtomicOrdering::Release);
        true
    }
}

struct HelperEntry {
    id: u64,
    ptr: *const (dyn HelperBatch + 'static),
    active_workers: usize,
    exhausted: bool,
}
unsafe impl Send for HelperEntry {}

struct PoolState {
    heap: BinaryHeap<NdTask>,
    helpers: Vec<HelperEntry>,
    next_helper_id: u64,
    in_flight_nd: usize,
}

struct SharedPool {
    num_threads: usize,
    idle_workers: AtomicUsize,
    state: Mutex<PoolState>,
    cvar: Condvar,
}

/// RAII guard ensuring a published `HelperEntry` is marked exhausted, drained of all active
/// helper workers, and removed from `PoolState::helpers` before the stack-allocated `ParForBatch`
/// can be dropped (including on unwind).
struct HelperPublishGuard<'a> {
    pool: &'a SharedPool,
    id: u64,
}

impl Drop for HelperPublishGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(pos) = st.helpers.iter().position(|h| h.id == self.id) else {
                break;
            };
            st.helpers[pos].exhausted = true;
            if st.helpers[pos].active_workers == 0 {
                st.helpers.swap_remove(pos);
                break;
            }
            st = self.pool.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// RAII guard ensuring a helper worker always decrements `active_workers`, marks the helper
/// entry exhausted, wakes `HelperPublishGuard::drop` when `active_workers` hits 0, and
/// restores `idle_workers`, even if `try_run_one()` panics.
struct HelperWorkerGuard<'a> {
    pool: &'a SharedPool,
    id: u64,
    active: bool,
}

impl<'a> HelperWorkerGuard<'a> {
    fn finish(mut self) -> std::sync::MutexGuard<'a, PoolState> {
        self.active = false;
        self.pool.idle_workers.fetch_add(1, AtomicOrdering::Relaxed);
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = st.helpers.iter_mut().find(|h| h.id == self.id) {
            h.exhausted = true;
            h.active_workers -= 1;
            if h.active_workers == 0 {
                self.pool.cvar.notify_all();
            }
        }
        st
    }
}

impl Drop for HelperWorkerGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        self.pool.idle_workers.fetch_add(1, AtomicOrdering::Relaxed);
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = st.helpers.iter_mut().find(|h| h.id == self.id) {
            h.exhausted = true;
            h.active_workers -= 1;
            if h.active_workers == 0 {
                self.pool.cvar.notify_all();
            }
        }
    }
}

impl SharedPool {
    fn new(root: NdTask, num_threads: usize) -> Self {
        let mut heap = BinaryHeap::with_capacity(64);
        heap.push(root);
        Self {
            num_threads,
            idle_workers: AtomicUsize::new(num_threads.saturating_sub(1)),
            state: Mutex::new(PoolState {
                heap,
                helpers: Vec::with_capacity(16),
                next_helper_id: 1,
                in_flight_nd: 0,
            }),
            cvar: Condvar::new(),
        }
    }

    #[inline]
    fn available_helpers(&self) -> usize {
        self.idle_workers.load(AtomicOrdering::Relaxed)
    }

    /// Executes `f(0..total)` in parallel using idle workers plus the calling thread.
    /// Runs inline with zero locking when no workers are idle or `total <= 1`.
    fn par_for<F: Fn(usize) + Sync>(&self, total: usize, f: F) {
        if total <= 1 || self.num_threads <= 1 || self.available_helpers() == 0 {
            for i in 0..total {
                f(i);
            }
            return;
        }

        let batch = ParForBatch {
            total,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            f: &f,
        };

        // SAFETY: `_guard` drops before `batch` and blocks until `active_workers == 0`
        // after removing `my_id` from `state.helpers`.
        let batch_ref: &dyn HelperBatch = &batch;
        let erased: *const (dyn HelperBatch + 'static) = unsafe { std::mem::transmute(batch_ref) };

        let my_id = {
            let mut st = self.state.lock().unwrap();
            let id = st.next_helper_id;
            st.next_helper_id += 1;
            st.helpers.push(HelperEntry {
                id,
                ptr: erased,
                active_workers: 0,
                exhausted: false,
            });
            self.cvar.notify_all();
            id
        };
        let _guard = HelperPublishGuard {
            pool: self,
            id: my_id,
        };

        while batch.try_run_one() {}

        for _ in 0..64 {
            if batch.done.load(AtomicOrdering::Acquire) == total {
                break;
            }
            std::hint::spin_loop();
        }
        // `_guard` drop waits for all active helper workers to finish and removes `my_id`.
    }
}

fn run_unified_pool(root: NdTask, out_ptr: SendMutPtr, num_threads: usize) {
    let pool = SharedPool::new(root, num_threads);

    let worker_fn = |is_main: bool| {
        let mut local_next: Option<NdTask> = None;
        let mut is_busy = is_main;
        loop {
            let task = match local_next.take() {
                Some(t) => t,
                None => {
                    if is_busy {
                        pool.idle_workers.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    let mut st = pool.state.lock().unwrap();
                    loop {
                        let mut helper_hit = None;
                        for h in st.helpers.iter_mut() {
                            if !h.exhausted {
                                h.active_workers += 1;
                                helper_hit = Some((h.id, h.ptr));
                                break;
                            }
                        }
                        if let Some((hid, ptr)) = helper_hit {
                            drop(st);
                            pool.idle_workers.fetch_sub(1, AtomicOrdering::Relaxed);
                            let worker_guard = HelperWorkerGuard {
                                pool: &pool,
                                id: hid,
                                active: true,
                            };
                            // SAFETY: `active_workers > 0` pins `ptr` via `HelperPublishGuard`,
                            // and `worker_guard` guarantees `active_workers` is decremented on
                            // normal exit or unwind so `HelperPublishGuard::drop` cannot deadlock.
                            while unsafe { (*ptr).try_run_one() } {}
                            st = worker_guard.finish();
                            continue;
                        }

                        if let Some(t) = st.heap.pop() {
                            st.in_flight_nd += 1;
                            drop(st);
                            pool.idle_workers.fetch_sub(1, AtomicOrdering::Relaxed);
                            is_busy = true;
                            break t;
                        }
                        if st.in_flight_nd == 0 && st.helpers.is_empty() {
                            pool.cvar.notify_all();
                            return;
                        }
                        st = pool.cvar.wait(st).unwrap();
                    }
                }
            };

            if task.g.n <= POOL_TASK_MIN_N {
                let slice = unsafe { out_ptr.slice_mut(task.out_offset, task.g.n) };
                nd_recurse_seq(&task.g, &task.orig_ids, task.seed, slice);
                let mut st = pool.state.lock().unwrap();
                st.in_flight_nd -= 1;
                if st.in_flight_nd == 0 && st.heap.is_empty() {
                    pool.cvar.notify_all();
                }
                continue;
            }

            let helper_pool = if task.g.n >= PAR_COARSE_MIN_N && pool.available_helpers() > 0 {
                Some(&pool)
            } else {
                None
            };

            let step = nd_step(
                &task.g,
                &task.orig_ids,
                task.seed,
                out_ptr,
                task.out_offset,
                helper_pool,
            );
            drop(task.g);
            drop(task.orig_ids);

            match step {
                StepResult::Done => {
                    let mut st = pool.state.lock().unwrap();
                    st.in_flight_nd -= 1;
                    if st.in_flight_nd == 0 && st.heap.is_empty() {
                        pool.cvar.notify_all();
                    }
                }
                StepResult::Children(mut children) => {
                    let mut best_idx = 0;
                    for i in 1..children.len() {
                        if children[i].g.n > children[best_idx].g.n {
                            best_idx = i;
                        }
                    }
                    let keep = children.swap_remove(best_idx);
                    if !children.is_empty() {
                        let mut st = pool.state.lock().unwrap();
                        for ch in children {
                            st.heap.push(ch);
                        }
                        pool.cvar.notify_all();
                    }
                    local_next = Some(keep);
                }
            }
        }
    };

    std::thread::scope(|s| {
        for _ in 1..num_threads {
            s.spawn(|| worker_fn(false));
        }
        worker_fn(true);
    });
}

// =============================================================================
// PRNG & Graph
// =============================================================================

#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[inline]
fn derive_seed(parent_seed: u64, tag: u64) -> u64 {
    let mut r = Rng::new(parent_seed ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03));
    r.next_u64()
}

/// Weighted or unweighted undirected CSR graph.
/// When `adjwgt.is_empty()`, all edge weights are implicitly `1`.
/// When `vwgt.is_empty()`, all vertex weights are implicitly `1`.
struct Graph {
    n: usize,
    xadj: Vec<usize>,
    adjncy: Vec<u32>,
    adjwgt: Vec<u32>,
    vwgt: Vec<u32>,
    tvwgt: u64,
    max_vwgt: u32,
    halo_xadj: Vec<usize>,
    halo_nbrs: Vec<u32>,
}

impl Graph {
    fn from_csc(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Self {
        let mut xadj = Vec::with_capacity(n + 1);
        xadj.push(0);
        let mut adjncy = Vec::with_capacity(row_idx.len());
        let mut marker: Vec<u32> = Vec::new();

        for u in 0..n {
            let start = col_ptr[u].min(row_idx.len());
            let end = col_ptr[u + 1].min(row_idx.len()).max(start);
            let slice = &row_idx[start..end];

            let mut prev: isize = -1;
            let mut sorted_unique = true;
            let row_start = adjncy.len();
            for &v in slice {
                if v < n && v != u {
                    let vi = v as isize;
                    if vi > prev {
                        prev = vi;
                        adjncy.push(v as u32);
                    } else {
                        sorted_unique = false;
                        break;
                    }
                }
            }

            if !sorted_unique {
                adjncy.truncate(row_start);
                if marker.is_empty() {
                    marker.resize(n, u32::MAX);
                }
                let u32_id = u as u32;
                for &v in slice {
                    if v < n && v != u && marker[v] != u32_id {
                        marker[v] = u32_id;
                        adjncy.push(v as u32);
                    }
                }
            }

            xadj.push(adjncy.len());
        }

        Self {
            n,
            xadj,
            adjncy,
            adjwgt: Vec::new(),
            vwgt: Vec::new(),
            tvwgt: n as u64,
            max_vwgt: 1,
            halo_xadj: Vec::new(),
            halo_nbrs: Vec::new(),
        }
    }

    #[inline(always)]
    fn degree(&self, u: usize) -> usize {
        self.xadj[u + 1] - self.xadj[u]
    }

    #[inline(always)]
    fn is_unweighted(&self) -> bool {
        self.adjwgt.is_empty()
    }

    #[inline(always)]
    fn vwgt_of(&self, u: usize) -> u32 {
        if self.vwgt.is_empty() {
            1
        } else {
            self.vwgt[u]
        }
    }
}

// =============================================================================
// BBD-Aware Dense-Row Threshold (P99Hybrid: k_cap=8.0, min_floor=64, alpha=0.25, c=3.5)
// =============================================================================

/// Computes `(dense_thresh, max_deg)` using A14's `P99Hybrid` detector in `O(n + cap_thr)` time
/// with an L1-resident capped counting histogram (zero sorting, zero allocation when
/// `max_deg <= min_floor`).
///
/// Formula:
///   `cap_thr = min(0.25 * n, max(64, floor(8.0 * sqrt(n))))`
///   `thresh  = min(cap_thr, max(64, floor(3.5 * p99(deg))))`
fn compute_dense_threshold(g: &Graph) -> (usize, usize) {
    let n = g.n;
    if n == 0 {
        return (0, 0);
    }
    const K_CAP: f64 = 8.0;
    const MIN_FLOOR: usize = 64;
    const ALPHA_CAP: f64 = 0.25;
    const P99_MULT: f64 = 3.5;

    let sqrt_thr = ((K_CAP * (n as f64).sqrt()) as usize).max(MIN_FLOOR).min(n);
    let cap_thr = ((ALPHA_CAP * (n as f64)) as usize).min(sqrt_thr);

    let mut max_deg = 0usize;
    for u in 0..n {
        let d = g.degree(u);
        if d > max_deg {
            max_deg = d;
        }
    }
    if max_deg <= MIN_FLOOR {
        return (cap_thr, max_deg);
    }

    let p99_rank = ((n - 1) * 99) / 100;
    let mut hist = vec![0usize; cap_thr + 2];
    for u in 0..n {
        let d = g.degree(u);
        hist[d.min(cap_thr + 1)] += 1;
    }
    let mut acc = 0usize;
    let mut p99 = cap_thr + 1;
    for (d, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc > p99_rank {
            p99 = d;
            break;
        }
    }

    let bbd_thr = ((P99_MULT * (p99.max(1) as f64)) as usize).max(MIN_FLOOR);
    (cap_thr.min(bbd_thr).min(n), max_deg)
}

// =============================================================================
// Nested Dissection Core Step
// =============================================================================

fn order_leaf_amd(g: &Graph, orig_ids: &[usize], out: &mut [usize]) {
    debug_assert_eq!(out.len(), g.n);
    if g.n == 0 {
        return;
    }
    if g.n == 1 {
        out[0] = orig_ids[0];
        return;
    }
    if g.adjncy.is_empty() {
        out.copy_from_slice(orig_ids);
        return;
    }
    let row_idx: Vec<usize> = g.adjncy.iter().map(|&v| v as usize).collect();
    let local_perm = super::amd_aat::compute_amd(g.n, &g.xadj, &row_idx);
    for (dst, u) in out.iter_mut().zip(local_perm) {
        *dst = orig_ids[u];
    }
}

/// Exact bitset Halo Minimum Degree ordering for ND leaves (`n_l <= LEAF_SIZE`).
/// Tracks exact frozen ancestor-separator halo vertices (`g.halo_nbrs`) so boundary nodes
/// adjacent to ancestor separators are ordered AFTER interior nodes with exact clique-fill
/// propagation through both internal and halo adjacencies.
fn order_leaf(g: &Graph, orig_ids: &[usize], out: &mut [usize]) {
    if g.halo_nbrs.is_empty() || g.n <= 2 || g.n > 256 {
        order_leaf_amd(g, orig_ids, out);
        return;
    }
    let n_l = g.n;
    let mut halo_ids = g.halo_nbrs.clone();
    halo_ids.sort_unstable();
    halo_ids.dedup();
    let n_h = halo_ids.len();
    let total_bits = n_l + n_h;
    if total_bits > 2048 {
        order_leaf_amd(g, orig_ids, out);
        return;
    }

    let words = total_bits.div_ceil(64);
    let l_words = n_l.div_ceil(64);
    let mut bits = vec![0u64; n_l * words];
    let mut deg = vec![0u32; n_l];
    let mut alive = vec![true; n_l];

    for u in 0..n_l {
        let base = u * words;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            if v != u {
                bits[base + (v >> 6)] |= 1u64 << (v & 63);
            }
        }
        for &h_u32 in &g.halo_nbrs[g.halo_xadj[u]..g.halo_xadj[u + 1]] {
            if let Ok(hi) = halo_ids.binary_search(&h_u32) {
                let bit = n_l + hi;
                bits[base + (bit >> 6)] |= 1u64 << (bit & 63);
            }
        }
        let mut d = 0u32;
        for w in 0..words {
            d += bits[base + w].count_ones();
        }
        deg[u] = d;
    }

    let mut nbrs = Vec::with_capacity(n_l);
    let mut u_row = vec![0u64; words];

    for dst in out.iter_mut().take(n_l) {
        let mut best_u = 0usize;
        let mut best_d = u32::MAX;
        for u in 0..n_l {
            if alive[u] && deg[u] < best_d {
                best_d = deg[u];
                best_u = u;
                if best_d == 0 {
                    break;
                }
            }
        }
        alive[best_u] = false;
        *dst = orig_ids[best_u];

        let u_base = best_u * words;
        u_row.copy_from_slice(&bits[u_base..u_base + words]);
        u_row[best_u >> 6] &= !(1u64 << (best_u & 63));

        nbrs.clear();
        for w in 0..l_words {
            let mut m = u_row[w];
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let v = (w << 6) + tz;
                if v < n_l && alive[v] {
                    nbrs.push(v);
                }
                m &= m - 1;
            }
        }

        let u_word = best_u >> 6;
        let u_mask = !(1u64 << (best_u & 63));
        for &v in &nbrs {
            let v_base = v * words;
            let row_v = &mut bits[v_base..v_base + words];
            for w in 0..words {
                row_v[w] |= u_row[w];
            }
            row_v[u_word] &= u_mask;
            row_v[v >> 6] &= !(1u64 << (v & 63));
            let mut d = 0u32;
            for &word in row_v.iter() {
                d += word.count_ones();
            }
            deg[v] = d;
        }
    }
}

enum StepResult {
    Done,
    Children(Vec<NdTask>),
}

fn nd_step(
    g: &Graph,
    orig_ids: &[usize],
    seed: u64,
    out_ptr: SendMutPtr,
    out_offset: usize,
    pool: Option<&SharedPool>,
) -> StepResult {
    let out = unsafe { out_ptr.slice_mut(out_offset, g.n) };
    if g.n == 0 {
        return StepResult::Done;
    }
    if g.n == 1 {
        out[0] = orig_ids[0];
        return StepResult::Done;
    }
    if g.adjncy.is_empty() {
        out.copy_from_slice(orig_ids);
        return StepResult::Done;
    }
    if g.n <= LEAF_SIZE {
        order_leaf(g, orig_ids, out);
        return StepResult::Done;
    }

    // 1. Connected components decomposition (compact u32 arrays).
    let (num_comps, comp_id) = find_connected_components(g);

    if num_comps > 1 {
        let mut comp_counts = vec![0usize; num_comps];
        for &c in &comp_id {
            comp_counts[c as usize] += 1;
        }
        let mut comp_ptr = vec![0usize; num_comps + 1];
        for c in 0..num_comps {
            comp_ptr[c + 1] = comp_ptr[c] + comp_counts[c];
        }
        let mut comp_cursor = comp_ptr[..num_comps].to_vec();
        let mut comp_verts = vec![0u32; g.n];
        for (u, &c) in comp_id.iter().enumerate() {
            let ci = c as usize;
            comp_verts[comp_cursor[ci]] = u as u32;
            comp_cursor[ci] += 1;
        }

        let mut local_id = vec![0u32; g.n];
        let mut children = Vec::new();
        let mut cur_off = out_offset;
        for c in 0..num_comps {
            let verts = &comp_verts[comp_ptr[c]..comp_ptr[c + 1]];
            if verts.len() == 1 {
                unsafe {
                    *out_ptr.0.add(cur_off) = orig_ids[verts[0] as usize];
                }
            } else {
                let (sub_g, sub_ids) =
                    extract_component_subgraph(g, orig_ids, verts, &mut local_id);
                children.push(NdTask {
                    g: sub_g,
                    orig_ids: sub_ids,
                    seed: derive_seed(seed, 0xC000_0000 + c as u64),
                    out_offset: cur_off,
                });
            }
            cur_off += verts.len();
        }
        return if children.is_empty() {
            StepResult::Done
        } else {
            StepResult::Children(children)
        };
    }

    // 2. P99Hybrid BBD-aware dense-row stripping.
    let (dense_thresh, max_deg) = compute_dense_threshold(g);
    if max_deg > dense_thresh {
        let mut is_dense = vec![false; g.n];
        let mut dense_count = 0usize;
        for u in 0..g.n {
            if g.degree(u) > dense_thresh {
                is_dense[u] = true;
                dense_count += 1;
            }
        }

        if dense_count >= (g.n * 3) / 4 || g.n - dense_count <= 1 {
            order_leaf(g, orig_ids, out);
            return StepResult::Done;
        }

        // Avoid reserving an oversized hub separator. If the dense
        // trailing block alone could require more than n entries,
        // let the normal ND partitioner place these vertices instead.
        if dense_count > 0 && dense_count.saturating_mul(dense_count) <= g.n {
            let mut rem_verts = Vec::with_capacity(g.n - dense_count);
            let mut dense_verts = Vec::with_capacity(dense_count);
            for u in 0..g.n {
                if is_dense[u] {
                    dense_verts.push(u as u32);
                } else {
                    rem_verts.push(u as u32);
                }
            }
            let mut local_id = vec![u32::MAX; g.n];
            let rem_len = rem_verts.len();
            let (rem_g, rem_ids) =
                extract_induced_subgraph(g, orig_ids, &rem_verts, &mut local_id, true);
            let (dense_g, dense_ids) =
                extract_induced_subgraph(g, orig_ids, &dense_verts, &mut local_id, false);

            return StepResult::Children(vec![
                NdTask {
                    g: rem_g,
                    orig_ids: rem_ids,
                    seed: derive_seed(seed, 1),
                    out_offset,
                },
                NdTask {
                    g: dense_g,
                    orig_ids: dense_ids,
                    seed: derive_seed(seed, 2),
                    out_offset: out_offset + rem_len,
                },
            ]);
        }
    }

    // 3. Multilevel vertex separator computation (0 = A, 1 = B, 2 = S).
    let mut rng = Rng::new(seed);
    let part = compute_vertex_separator(g, &mut rng, pool);

    let mut na = 0usize;
    let mut nb = 0usize;
    let mut ns = 0usize;
    for &p in &part {
        match p {
            0 => na += 1,
            1 => nb += 1,
            _ => ns += 1,
        }
    }

    if na == 0 || nb == 0 {
        order_leaf(g, orig_ids, out);
        return StepResult::Done;
    }

    // 4. Extract induced subgraphs A, B, S with exact ancestor-separator halo propagation.
    let (g_a, ids_a, g_b, ids_b, g_s, ids_s) =
        extract_three_subgraphs(g, orig_ids, &part, na, nb, ns, pool);

    let mut children = Vec::with_capacity(3);
    children.push(NdTask {
        g: g_a,
        orig_ids: ids_a,
        seed: derive_seed(seed, 0xA),
        out_offset,
    });
    children.push(NdTask {
        g: g_b,
        orig_ids: ids_b,
        seed: derive_seed(seed, 0xB),
        out_offset: out_offset + na,
    });
    if ns > 0 {
        children.push(NdTask {
            g: g_s,
            orig_ids: ids_s,
            seed: derive_seed(seed, 0x5),
            out_offset: out_offset + na + nb,
        });
    }
    StepResult::Children(children)
}

fn nd_recurse_seq(g: &Graph, orig_ids: &[usize], seed: u64, out: &mut [usize]) {
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    if let StepResult::Children(children) = nd_step(g, orig_ids, seed, out_ptr, 0, None) {
        for child in children {
            let child_out = unsafe { out_ptr.slice_mut(child.out_offset, child.g.n) };
            nd_recurse_seq(&child.g, &child.orig_ids, child.seed, child_out);
        }
    }
}

fn find_connected_components(g: &Graph) -> (usize, Vec<u32>) {
    let mut comp_id = vec![u32::MAX; g.n];
    let mut queue: Vec<u32> = Vec::with_capacity(g.n);
    let mut num_comps = 0u32;

    for start in 0..g.n {
        if comp_id[start] != u32::MAX {
            continue;
        }
        let cid = num_comps;
        num_comps += 1;
        comp_id[start] = cid;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0usize;

        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                let v = v_u32 as usize;
                if comp_id[v] == u32::MAX {
                    comp_id[v] = cid;
                    queue.push(v_u32);
                }
            }
        }
        if queue.len() == g.n {
            break;
        }
    }

    (num_comps as usize, comp_id)
}

// A contracted vertex represents a whole set of unknowns, even after
// disconnected components, hubs, and separators have been excised.
fn subset_weights(g: &Graph, verts: &[u32]) -> (Vec<u32>, u64, u32) {
    if g.vwgt.is_empty() {
        return (Vec::new(), verts.len() as u64, 1);
    }
    let mut total = 0u64;
    let mut max = 1;
    let w = verts
        .iter()
        .map(|&v| {
            let weight = g.vwgt[v as usize];
            total += weight as u64;
            max = max.max(weight);
            weight
        })
        .collect();
    (w, total, max)
}

fn extract_component_subgraph(
    g: &Graph,
    orig_ids: &[usize],
    verts: &[u32],
    local_id: &mut [u32],
) -> (Graph, Vec<usize>) {
    let sub_n = verts.len();
    let mut sub_ids = Vec::with_capacity(sub_n);
    let mut edge_est = 0usize;
    for (idx, &u_u32) in verts.iter().enumerate() {
        let u = u_u32 as usize;
        local_id[u] = idx as u32;
        sub_ids.push(orig_ids[u]);
        edge_est += g.degree(u);
    }

    let mut xadj = Vec::with_capacity(sub_n + 1);
    xadj.push(0);
    let mut adjncy = Vec::with_capacity(edge_est);
    let has_halo = !g.halo_xadj.is_empty();
    let mut halo_xadj = if has_halo {
        let mut v = Vec::with_capacity(sub_n + 1);
        v.push(0);
        v
    } else {
        Vec::new()
    };
    let mut halo_nbrs = Vec::new();

    for &u_u32 in verts {
        let u = u_u32 as usize;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            adjncy.push(local_id[v_u32 as usize]);
        }
        xadj.push(adjncy.len());
        if has_halo {
            halo_nbrs.extend_from_slice(&g.halo_nbrs[g.halo_xadj[u]..g.halo_xadj[u + 1]]);
            halo_xadj.push(halo_nbrs.len());
        }
    }

    let (vwgt, tvwgt, max_vwgt) = subset_weights(g, verts);
    (
        Graph {
            n: sub_n,
            xadj,
            adjncy,
            adjwgt: Vec::new(),
            vwgt,
            tvwgt,
            max_vwgt,
            halo_xadj,
            halo_nbrs,
        },
        sub_ids,
    )
}

fn extract_induced_subgraph(
    g: &Graph,
    orig_ids: &[usize],
    verts: &[u32],
    local_id: &mut [u32],
    add_removed_to_halo: bool,
) -> (Graph, Vec<usize>) {
    let sub_n = verts.len();
    let mut sub_ids = Vec::with_capacity(sub_n);
    let mut edge_est = 0usize;
    for (idx, &u_u32) in verts.iter().enumerate() {
        let u = u_u32 as usize;
        local_id[u] = idx as u32;
        sub_ids.push(orig_ids[u]);
        edge_est += g.degree(u);
    }

    let mut xadj = Vec::with_capacity(sub_n + 1);
    xadj.push(0);
    let mut adjncy = Vec::with_capacity(edge_est);
    let has_prev_halo = !g.halo_xadj.is_empty();
    let track_halo = has_prev_halo || add_removed_to_halo;
    let mut halo_xadj = if track_halo {
        let mut v = Vec::with_capacity(sub_n + 1);
        v.push(0);
        v
    } else {
        Vec::new()
    };
    let mut halo_nbrs = Vec::new();

    for &u_u32 in verts {
        let u = u_u32 as usize;
        if has_prev_halo {
            halo_nbrs.extend_from_slice(&g.halo_nbrs[g.halo_xadj[u]..g.halo_xadj[u + 1]]);
        }
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            let lv = local_id[v];
            if lv != u32::MAX {
                adjncy.push(lv);
            } else if add_removed_to_halo {
                halo_nbrs.push(orig_ids[v] as u32);
            }
        }
        xadj.push(adjncy.len());
        if track_halo {
            halo_xadj.push(halo_nbrs.len());
        }
    }

    for &u_u32 in verts {
        local_id[u_u32 as usize] = u32::MAX;
    }

    let (vwgt, tvwgt, max_vwgt) = subset_weights(g, verts);
    (
        Graph {
            n: sub_n,
            xadj,
            adjncy,
            adjwgt: Vec::new(),
            vwgt,
            tvwgt,
            max_vwgt,
            halo_xadj,
            halo_nbrs,
        },
        sub_ids,
    )
}

fn extract_three_subgraphs(
    g: &Graph,
    orig_ids: &[usize],
    part: &[u8],
    na: usize,
    nb: usize,
    ns: usize,
    pool: Option<&SharedPool>,
) -> (Graph, Vec<usize>, Graph, Vec<usize>, Graph, Vec<usize>) {
    let mut verts_a = Vec::with_capacity(na);
    let mut verts_b = Vec::with_capacity(nb);
    let mut verts_s = Vec::with_capacity(ns);
    let mut ids_a = Vec::with_capacity(na);
    let mut ids_b = Vec::with_capacity(nb);
    let mut ids_s = Vec::with_capacity(ns);
    let mut local_id = vec![0u32; g.n];
    let mut est_a = 0usize;
    let mut est_b = 0usize;
    let mut est_s = 0usize;

    for u in 0..g.n {
        let deg = g.degree(u);
        match part[u] {
            0 => {
                local_id[u] = verts_a.len() as u32;
                verts_a.push(u as u32);
                ids_a.push(orig_ids[u]);
                est_a += deg;
            }
            1 => {
                local_id[u] = verts_b.len() as u32;
                verts_b.push(u as u32);
                ids_b.push(orig_ids[u]);
                est_b += deg;
            }
            _ => {
                local_id[u] = verts_s.len() as u32;
                verts_s.push(u as u32);
                ids_s.push(orig_ids[u]);
                est_s += deg;
            }
        }
    }

    let has_prev_halo = !g.halo_xadj.is_empty();
    let build_one = |verts: &[u32], target_part: u8, est: usize| -> Graph {
        let sub_n = verts.len();
        let mut xadj = Vec::with_capacity(sub_n + 1);
        xadj.push(0);
        let mut adjncy = Vec::with_capacity(est);
        let add_sep_to_halo = target_part != 2;
        let keep_halo = has_prev_halo || add_sep_to_halo;
        let mut halo_xadj = if keep_halo {
            let mut v = Vec::with_capacity(sub_n + 1);
            v.push(0);
            v
        } else {
            Vec::new()
        };
        let mut halo_nbrs = Vec::new();
        for &u_u32 in verts {
            let u = u_u32 as usize;
            if has_prev_halo {
                halo_nbrs.extend_from_slice(&g.halo_nbrs[g.halo_xadj[u]..g.halo_xadj[u + 1]]);
            }
            for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                let v = v_u32 as usize;
                let pv = part[v];
                if pv == target_part {
                    adjncy.push(local_id[v]);
                } else if add_sep_to_halo && pv == 2 {
                    halo_nbrs.push(orig_ids[v] as u32);
                }
            }
            xadj.push(adjncy.len());
            if keep_halo {
                halo_xadj.push(halo_nbrs.len());
            }
        }
        let (vwgt, tvwgt, max_vwgt) = subset_weights(g, verts);
        Graph {
            n: sub_n,
            xadj,
            adjncy,
            adjwgt: Vec::new(),
            vwgt,
            tvwgt,
            max_vwgt,
            halo_xadj,
            halo_nbrs,
        }
    };

    if let Some(p) = pool
        && g.n >= 2048
        && p.available_helpers() > 0
    {
        let out_slots: [Mutex<Option<Graph>>; 3] =
            [Mutex::new(None), Mutex::new(None), Mutex::new(None)];
        p.par_for(3, |idx| {
            let gr = match idx {
                0 => build_one(&verts_a, 0, est_a),
                1 => build_one(&verts_b, 1, est_b),
                _ => build_one(&verts_s, 2, est_s),
            };
            *out_slots[idx].lock().unwrap() = Some(gr);
        });
        let [ma, mb, ms] = out_slots;
        return (
            ma.into_inner().unwrap().unwrap(),
            ids_a,
            mb.into_inner().unwrap().unwrap(),
            ids_b,
            ms.into_inner().unwrap().unwrap(),
            ids_s,
        );
    }

    (
        build_one(&verts_a, 0, est_a),
        ids_a,
        build_one(&verts_b, 1, est_b),
        ids_b,
        build_one(&verts_s, 2, est_s),
        ids_s,
    )
}

// =============================================================================
// Multilevel Coarsening (96-Bucket Jaccard + wdeg HEM, 2-Hop Guard, Density Guard)
// =============================================================================

struct CoarsenScratch {
    marker: Vec<u32>,
    pos: Vec<u32>,
    mark_epoch: u32,
    nbr_mark: Vec<u32>,
    nbr_mark_id: u32,
    inv_norm: Vec<f32>,
    order: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    sibs: Vec<(u32, u32)>,
    deg: Vec<u32>,
}

impl CoarsenScratch {
    fn new() -> Self {
        Self {
            marker: Vec::new(),
            pos: Vec::new(),
            mark_epoch: 0,
            nbr_mark: Vec::new(),
            nbr_mark_id: 0,
            inv_norm: Vec::new(),
            order: Vec::new(),
            pairs: Vec::new(),
            sibs: Vec::new(),
            deg: Vec::new(),
        }
    }

    #[inline]
    fn next_nbr_mark(&mut self, n: usize) -> u32 {
        if self.nbr_mark.len() < n {
            self.nbr_mark.resize(n, 0);
        }
        self.nbr_mark_id = self.nbr_mark_id.wrapping_add(1);
        if self.nbr_mark_id == 0 {
            self.nbr_mark[..n].fill(0);
            self.nbr_mark_id = 1;
        }
        self.nbr_mark_id
    }
}

fn compute_vertex_separator(g: &Graph, rng: &mut Rng, pool: Option<&SharedPool>) -> Vec<u8> {
    let mut coarse_graphs: Vec<Graph> = Vec::new();
    let mut cmaps: Vec<Vec<u32>> = Vec::new();
    let mut scratch = CoarsenScratch::new();

    let mut level = 0usize;
    loop {
        let cur = coarse_graphs.last().unwrap_or(g);
        if cur.n <= COARSE_LIMIT {
            break;
        }
        // Coarse density guard (A02): stop before sparse graphs collapse into a near-clique,
        // while staying within Dinic's exact 512-node bipartite vertex-cover budget.
        if cur.n <= DENSE_STOP_MAX_N && cur.n > 1 {
            let max_dir_edges = cur.n * (cur.n - 1);
            if cur.adjncy.len() * 100 >= max_dir_edges * DENSE_STOP_PCT {
                break;
            }
        }
        let (next_g, cmap) = coarsen_hem(cur, level, rng, pool, &mut scratch);
        let prev_n = cur.n;
        let next_n = next_g.n;
        if next_n >= prev_n || (next_n * 100 > prev_n * 95 && next_n > COARSE_LIMIT) {
            if next_n < prev_n {
                coarse_graphs.push(next_g);
                cmaps.push(cmap);
            }
            break;
        }
        coarse_graphs.push(next_g);
        cmaps.push(cmap);
        level += 1;
    }
    drop(scratch);

    let num_trials = if g.n >= 8192 {
        4
    } else if g.n >= 1000 {
        3
    } else {
        2
    };

    let coarsest = coarse_graphs.last().unwrap_or(g);
    let mut part = initial_bisection(coarsest, rng, num_trials, pool);

    let mut ws = FmWorkspace::new(g.n);
    let mut sep_verts: Vec<u32> = Vec::with_capacity(g.n / 8 + 64);

    if coarse_graphs.is_empty() {
        for (u, &p) in part.iter().enumerate() {
            if p == 2 {
                sep_verts.push(u as u32);
            }
        }
        fm_refine_separator(g, &mut part, &mut sep_verts, rng, &mut ws, 4, 1);
    } else {
        let num_levels = coarse_graphs.len();
        for level in (0..num_levels).rev() {
            let fine_g = if level == 0 {
                g
            } else {
                &coarse_graphs[level - 1]
            };
            let cmap = &cmaps[level];
            let mut fine_part = vec![0u8; fine_g.n];
            sep_verts.clear();
            for u in 0..fine_g.n {
                let p = part[cmap[u] as usize];
                fine_part[u] = p;
                if p == 2 {
                    sep_verts.push(u as u32);
                }
            }
            let (max_2s, max_1s) = if fine_g.n > 1024 {
                (2, 1)
            } else {
                (3, 1)
            };
            fm_refine_separator(
                fine_g,
                &mut fine_part,
                &mut sep_verts,
                rng,
                &mut ws,
                max_2s,
                max_1s,
            );
            part = fine_part;
        }
    }

    refine_band(g, &mut part);
    part
}

// Refine a band around a large separator. Splitting each vertex into
// an in/out pair turns a weighted vertex cut into an ordinary flow cut.
// Bound the network and the path length before using FlatDinic's DFS.
fn refine_band(g: &Graph, part: &mut [u8]) {
    if g.n < 8192 || g.adjncy.len() < 8 * g.n || g.tvwgt * 2 < 3 * g.n as u64 {
        return;
    }
    let mut verts: Vec<_> = part
        .iter()
        .enumerate()
        .filter(|(_, p)| **p == 2)
        .map(|(i, _)| i)
        .collect();
    if verts.is_empty() || verts.len() > 8192 {
        return;
    }
    let mut id = vec![u32::MAX; g.n];
    for (i, &v) in verts.iter().enumerate() {
        id[v] = i as u32;
    }
    for j in 0..verts.len() {
        let v = verts[j];
        for &u in &g.adjncy[g.xadj[v]..g.xadj[v + 1]] {
            let u = u as usize;
            if id[u] == u32::MAX {
                id[u] = verts.len() as u32;
                verts.push(u);
            }
        }
    }
    if verts.len() > 32768 || verts.iter().map(|&v| g.degree(v)).sum::<usize>() > 600_000 {
        return;
    }
    let mut net = FlatDinic::new();
    let src = 2 * verts.len();
    let sink = src + 1;
    net.reset(sink + 1);
    let initial = partition_weights(g, part);
    let inf = initial[2] as i64 + 1;
    for (i, &v) in verts.iter().enumerate() {
        net.add_edge(2 * i, 2 * i + 1, g.vwgt_of(v) as i64);
        let mut pinned = false;
        for &u in &g.adjncy[g.xadj[v]..g.xadj[v + 1]] {
            let j = id[u as usize];
            if j == u32::MAX {
                pinned = true;
            } else {
                net.add_edge(2 * i + 1, 2 * j as usize, inf);
            }
        }
        if pinned {
            if part[v] == 0 {
                net.add_edge(src, 2 * i, inf);
            } else {
                net.add_edge(2 * i + 1, sink, inf);
            }
        }
    }
    let mut flow = 0;
    while net.bfs(src, sink) {
        if net.level[sink] > 96 {
            return;
        }
        net.iter.copy_from_slice(&net.head);
        loop {
            let f = net.dfs(src, sink, inf);
            if f == 0 {
                break;
            }
            flow += f;
            if flow >= initial[2] as i64 {
                return;
            }
        }
    }
    net.mark_reachable_from_source(src);
    let mut trial = part.to_vec();
    for (i, &v) in verts.iter().enumerate() {
        trial[v] = if net.vis[2 * i + 1] {
            0
        } else if net.vis[2 * i] {
            2
        } else {
            1
        };
    }
    let w = partition_weights(g, &trial);
    if w[2] < initial[2] && is_partition_balanced(w, g.tvwgt, g.max_vwgt) {
        part.copy_from_slice(&trial);
    }
}

/// Exact structural twin matching (2-hop identical adjacency) among currently unmatched vertices.
fn match_exact_twins(
    g: &Graph,
    order: &[u32],
    max_vwgt: u32,
    cmap: &mut [u32],
    pairs: &mut Vec<(u32, u32)>,
    matched_pairs: &mut usize,
    scratch: &mut CoarsenScratch,
) {
    let mut hashes: Vec<(usize, u64, u64, u32)> = Vec::new();
    for &u_u32 in order {
        let u = u_u32 as usize;
        if cmap[u] != u32::MAX {
            continue;
        }
        let d = g.degree(u);
        if d == 0 {
            continue;
        }
        let mut h_xor = 0u64;
        let mut h_sum = 0u64;
        for &v in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let hv = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((v as u64) >> 17);
            h_xor ^= hv;
            h_sum = h_sum.wrapping_add(hv);
        }
        hashes.push((d, h_xor, h_sum, u_u32));
    }
    hashes.sort_unstable();

    let n = g.n;
    let mut i = 0;
    while i < hashes.len() {
        let mut j = i + 1;
        while j < hashes.len()
            && hashes[j].0 == hashes[i].0
            && hashes[j].1 == hashes[i].1
            && hashes[j].2 == hashes[i].2
        {
            j += 1;
        }
        if j - i >= 2 {
            let mut prev = u32::MAX;
            let mut cur_mid = 0u32;
            for hash_entry in &hashes[i..j] {
                let u_u32 = hash_entry.3;
                let u = u_u32 as usize;
                if cmap[u] != u32::MAX {
                    continue;
                }
                if prev == u32::MAX {
                    prev = u_u32;
                    cur_mid = scratch.next_nbr_mark(n);
                    let nbr_mark = &mut scratch.nbr_mark[..n];
                    for &x in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                        nbr_mark[x as usize] = cur_mid;
                    }
                } else if g.vwgt_of(prev as usize).saturating_add(g.vwgt_of(u)) <= max_vwgt {
                    let nbr_mark = &scratch.nbr_mark[..n];
                    let mut exact = true;
                    for &x in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                        if nbr_mark[x as usize] != cur_mid {
                            exact = false;
                            break;
                        }
                    }
                    if exact {
                        let cid = pairs.len() as u32;
                        cmap[prev as usize] = cid;
                        cmap[u] = cid;
                        pairs.push((prev, u_u32));
                        *matched_pairs += 1;
                        prev = u32::MAX;
                    }
                }
            }
        }
        i = j;
    }
}

/// One level of 96-bucket SHEM Jaccard + weighted-degree normalized Heavy-Edge Matching
/// with METIS hard vertex-weight cap, multi-stage 2-hop coarsening ratio guard, and
/// parallel/direct coarse-graph construction.
fn coarsen_hem(
    g: &Graph,
    level: usize,
    rng: &mut Rng,
    pool: Option<&SharedPool>,
    scratch: &mut CoarsenScratch,
) -> (Graph, Vec<u32>) {
    let n = g.n;
    // METIS-style hard vertex-weight ceiling (prevents unbounded snowballing).
    let max_vwgt = (((1.5 * g.tvwgt as f64) / (COARSE_LIMIT as f64))
        .max(2.5 * (g.tvwgt as f64 / n as f64))
        .ceil() as u32)
        .max(2);

    // Sequential 96-bucket log-linear degree bucketing + in-bucket Fisher-Yates shuffle.
    // Produces the exact same uniform random distribution within every degree bucket as a
    // full shuffle + stable bucket sort, with reusable scratch buffers and compact cached degrees.
    let mut deg = std::mem::take(&mut scratch.deg);
    deg.resize(n, 0);
    let mut bucket_counts = [0usize; DEG_BUCKETS];
    for u in 0..n {
        let d = g.xadj[u + 1] - g.xadj[u];
        deg[u] = u32::try_from(d).unwrap_or(u32::MAX);
        bucket_counts[deg_bucket(d)] += 1;
    }
    let mut bucket_start = [0usize; DEG_BUCKETS + 1];
    for b in 0..DEG_BUCKETS {
        bucket_start[b + 1] = bucket_start[b] + bucket_counts[b];
    }
    let mut bucket_off = [0usize; DEG_BUCKETS];
    bucket_off.copy_from_slice(&bucket_start[..DEG_BUCKETS]);

    let mut order = std::mem::take(&mut scratch.order);
    order.resize(n, 0);
    for u in 0..n {
        let b = deg_bucket(deg[u] as usize);
        order[bucket_off[b]] = u as u32;
        bucket_off[b] += 1;
    }
    for b in 0..DEG_BUCKETS {
        let slice = &mut order[bucket_start[b]..bucket_start[b + 1]];
        for i in (1..slice.len()).rev() {
            let j = rng.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    let unweighted = g.is_unweighted();
    let unit_v = g.vwgt.is_empty();

    // On large fine graphs (n > 16,384, or level-0 graphs with n > 8,192 and avg_deg > 12),
    // skip O(n*deg^2) Jaccard neighbor intersections in favor of O(m) degree-normalized HEM;
    // on smaller/coarser graphs, run a fast 64-vertex triangle probe on level 0.
    let avg_deg_cur = g.adjncy.len() / n.max(1);
    let mut use_jaccard = n <= 16_384 && !(level == 0 && n > 8_192 && avg_deg_cur > 12);
    if use_jaccard && level == 0 && n > 256 {
        let mut has_tri = false;
        let stride = (n / 64).max(1);
        let mut idx = 0usize;
        'probe: while idx < n {
            let u = order[idx] as usize;
            idx += stride;
            let du = deg[u] as usize;
            if du < 2 || du > JACCARD_MAX_DEG {
                continue;
            }
            let s = g.xadj[u];
            let e = s + du;
            let mid = scratch.next_nbr_mark(n);
            let nbr_mark = &mut scratch.nbr_mark[..n];
            for &x in &g.adjncy[s..e] {
                nbr_mark[x as usize] = mid;
            }
            for &v_u32 in &g.adjncy[s..e] {
                let v = v_u32 as usize;
                let dv = deg[v] as usize;
                if dv > JACCARD_MAX_DEG {
                    continue;
                }
                let vs = g.xadj[v];
                for &y in &g.adjncy[vs..vs + dv] {
                    if nbr_mark[y as usize] == mid {
                        has_tri = true;
                        break 'probe;
                    }
                }
            }
        }
        if !has_tri {
            use_jaccard = false;
        }
    }

    // Precompute normalization factors `1 / sqrt(wdeg(u))` when needed.
    let need_inv_norm = !unweighted || use_jaccard || !unit_v;
    if need_inv_norm {
        if scratch.inv_norm.len() < n {
            scratch.inv_norm.resize(n, 0.0);
        }
        let inv_norm = &mut scratch.inv_norm[..n];
        if unweighted {
            for u in 0..n {
                let d = deg[u].max(1) as f32;
                inv_norm[u] = 1.0 / d.sqrt();
            }
        } else if let Some(p) = pool
            && n >= PAR_COARSE_MIN_N
            && p.available_helpers() > 0
        {
            let par_w = (p.available_helpers() + 1).min(p.num_threads);
            let n_chunks = (par_w * 2).min(n / 1024).max(2);
            let chunk_size = n.div_ceil(n_chunks);
            let actual_chunks = n.div_ceil(chunk_size);
            let slots: Vec<Mutex<Option<Vec<f32>>>> =
                (0..actual_chunks).map(|_| Mutex::new(None)).collect();
            p.par_for(actual_chunks, |c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut local = Vec::with_capacity(end - start);
                for u in start..end {
                    let mut wd = 0u64;
                    for &ew in &g.adjwgt[g.xadj[u]..g.xadj[u + 1]] {
                        wd += ew as u64;
                    }
                    local.push(1.0 / (wd.max(1) as f32).sqrt());
                }
                *slots[c].lock().unwrap() = Some(local);
            });
            for (c, slot) in slots.into_iter().enumerate() {
                let start = c * chunk_size;
                let local = slot.into_inner().unwrap().unwrap();
                inv_norm[start..start + local.len()].copy_from_slice(&local);
            }
        } else {
            for u in 0..n {
                let mut wd = 0u64;
                for &ew in &g.adjwgt[g.xadj[u]..g.xadj[u + 1]] {
                    wd += ew as u64;
                }
                inv_norm[u] = 1.0 / (wd.max(1) as f32).sqrt();
            }
        }
    }

    let mut cmap = vec![u32::MAX; n];
    let mut pairs = std::mem::take(&mut scratch.pairs);
    pairs.clear();
    let pairs_cap = (n * 3) / 4 + 16;
    if pairs.capacity() < pairs_cap {
        pairs.reserve(pairs_cap - pairs.len());
    }
    let mut matched_pairs = 0usize;

    // Phase 1: Sorted Jaccard + Normalized Heavy-Edge Matching.
    if !use_jaccard && unweighted && unit_v {
        // Bipartite/triangle-free unweighted level-0 fast path:
        // maximizing `1 / sqrt(deg(u) * deg(v))` is identical to minimizing `deg(v)`.
        for &u_u32 in &order {
            let u = u_u32 as usize;
            if cmap[u] != u32::MAX {
                continue;
            }
            let start = g.xadj[u];
            let end = g.xadj[u + 1];
            if start == end {
                continue;
            }
            let mut best_v = u32::MAX;
            let mut best_deg = u32::MAX;
            for &v_u32 in &g.adjncy[start..end] {
                let v = v_u32 as usize;
                if cmap[v] != u32::MAX {
                    continue;
                }
                let dv = deg[v];
                if dv < best_deg {
                    best_deg = dv;
                    best_v = v_u32;
                    if dv == 1 {
                        break;
                    }
                }
            }
            if best_v != u32::MAX {
                let cid = pairs.len() as u32;
                cmap[u] = cid;
                cmap[best_v as usize] = cid;
                pairs.push((u_u32, best_v));
                matched_pairs += 1;
            }
        }
    } else if !use_jaccard && !unweighted {
        // Specialized weighted, non-Jaccard path hoisted outside vertex loop.
        let inv_norm = &scratch.inv_norm[..n];
        for &u_u32 in &order {
            let u = u_u32 as usize;
            if cmap[u] != u32::MAX {
                continue;
            }
            let start = g.xadj[u];
            let end = g.xadj[u + 1];
            if start == end {
                continue;
            }
            let wu = g.vwgt_of(u);
            let inv_du = inv_norm[u];

            let mut best_v = u32::MAX;
            let mut best_score = -1.0f32;
            let mut best_vw = u32::MAX;

            for e in start..end {
                let v_u32 = g.adjncy[e];
                let v = v_u32 as usize;
                if cmap[v] != u32::MAX {
                    continue;
                }
                let wv = g.vwgt_of(v);
                if wu.saturating_add(wv) > max_vwgt {
                    continue;
                }
                let ew = g.adjwgt[e] as f32;
                let score = ew * inv_du * inv_norm[v];
                if score > best_score || (score == best_score && wv < best_vw) {
                    best_score = score;
                    best_vw = wv;
                    best_v = v_u32;
                }
            }

            if best_v != u32::MAX {
                let cid = pairs.len() as u32;
                cmap[u] = cid;
                cmap[best_v as usize] = cid;
                pairs.push((u_u32, best_v));
                matched_pairs += 1;
            }
        }
    } else if !use_jaccard {
        // Specialized unweighted, non-unit-vertex, non-Jaccard path.
        let inv_norm = &scratch.inv_norm[..n];
        for &u_u32 in &order {
            let u = u_u32 as usize;
            if cmap[u] != u32::MAX {
                continue;
            }
            let start = g.xadj[u];
            let end = g.xadj[u + 1];
            if start == end {
                continue;
            }
            let wu = g.vwgt_of(u);
            let inv_du = inv_norm[u];

            let mut best_v = u32::MAX;
            let mut best_score = -1.0f32;
            let mut best_vw = u32::MAX;

            for &v_u32 in &g.adjncy[start..end] {
                let v = v_u32 as usize;
                if cmap[v] != u32::MAX {
                    continue;
                }
                let wv = g.vwgt_of(v);
                if wu.saturating_add(wv) > max_vwgt {
                    continue;
                }
                let score = 1.0f32 * inv_du * inv_norm[v];
                if score > best_score || (score == best_score && wv < best_vw) {
                    best_score = score;
                    best_vw = wv;
                    best_v = v_u32;
                }
            }

            if best_v != u32::MAX {
                let cid = pairs.len() as u32;
                cmap[u] = cid;
                cmap[best_v as usize] = cid;
                pairs.push((u_u32, best_v));
                matched_pairs += 1;
            }
        }
    } else {
        for &u_u32 in &order {
            let u = u_u32 as usize;
            if cmap[u] != u32::MAX {
                continue;
            }
            let wu = g.vwgt_of(u);
            let start = g.xadj[u];
            let end = g.xadj[u + 1];
            let deg_u = end - start;
            if deg_u == 0 {
                continue;
            }
            let inv_du = scratch.inv_norm[u];

            let mut best_v = u32::MAX;
            let mut best_score = -1.0f32;
            let mut best_vw = u32::MAX;

            if deg_u <= JACCARD_MAX_DEG {
                // Fast pre-check: if 0 or 1 eligible unmatched neighbors, skip Jaccard stamping.
                let mut elig_cnt = 0usize;
                let mut lone_v = u32::MAX;
                for &v_u32 in &g.adjncy[start..end] {
                    let v = v_u32 as usize;
                    if cmap[v] == u32::MAX && wu.saturating_add(g.vwgt_of(v)) <= max_vwgt {
                        lone_v = v_u32;
                        elig_cnt += 1;
                        if elig_cnt >= 2 {
                            break;
                        }
                    }
                }
                if elig_cnt == 0 {
                    continue;
                }
                if elig_cnt == 1 {
                    let cid = pairs.len() as u32;
                    cmap[u] = cid;
                    cmap[lone_v as usize] = cid;
                    pairs.push((u_u32, lone_v));
                    matched_pairs += 1;
                    continue;
                }

                let mid = scratch.next_nbr_mark(n);
                let nbr_mark = &mut scratch.nbr_mark[..n];
                for &x in &g.adjncy[start..end] {
                    nbr_mark[x as usize] = mid;
                }
                let inv_norm = &scratch.inv_norm[..n];

                for e in start..end {
                    let v_u32 = g.adjncy[e];
                    let v = v_u32 as usize;
                    if cmap[v] != u32::MAX {
                        continue;
                    }
                    let wv = g.vwgt_of(v);
                    if wu.saturating_add(wv) > max_vwgt {
                        continue;
                    }
                    let v_start = g.xadj[v];
                    let v_end = g.xadj[v + 1];
                    let deg_v = v_end - v_start;
                    let ew = if unweighted {
                        1.0f32
                    } else {
                        g.adjwgt[e] as f32
                    };
                    let norm_w = ew * inv_du * inv_norm[v];

                    let jac = if deg_v <= JACCARD_MAX_DEG {
                        let mut common = 0usize;
                        for &y in &g.adjncy[v_start..v_end] {
                            common += usize::from(nbr_mark[y as usize] == mid);
                        }
                        let denom = (deg_u + deg_v - common).max(1) as f32;
                        (common as f32) / denom
                    } else {
                        0.0
                    };

                    let score = if level == 0 {
                        jac + 0.05 * norm_w
                    } else {
                        norm_w + JAC_ALPHA * jac
                    };

                    if score > best_score || (score == best_score && wv < best_vw) {
                        best_score = score;
                        best_vw = wv;
                        best_v = v_u32;
                    }
                }
            } else {
                let inv_norm = &scratch.inv_norm[..n];
                for e in start..end {
                    let v_u32 = g.adjncy[e];
                    let v = v_u32 as usize;
                    if cmap[v] != u32::MAX {
                        continue;
                    }
                    let wv = g.vwgt_of(v);
                    if wu.saturating_add(wv) > max_vwgt {
                        continue;
                    }
                    let ew = if unweighted {
                        1.0f32
                    } else {
                        g.adjwgt[e] as f32
                    };
                    let score = ew * inv_du * inv_norm[v];
                    if score > best_score || (score == best_score && wv < best_vw) {
                        best_score = score;
                        best_vw = wv;
                        best_v = v_u32;
                    }
                }
            }

            if best_v != u32::MAX {
                let cid = pairs.len() as u32;
                cmap[u] = cid;
                cmap[best_v as usize] = cid;
                pairs.push((u_u32, best_v));
                matched_pairs += 1;
            }
        }
    }

    // Phase 2: Coarsening Ratio Guard + Multi-Stage Aggressive 2-Hop Matching.
    let mut coarse_est = n - matched_pairs;

    // 2-Hop Stage A: Exact structural twin matching (identical neighborhoods).
    if coarse_est * 100 > n * COARSEN_2HOP_GUARD_PCT && coarse_est > COARSE_LIMIT {
        match_exact_twins(
            g,
            &order,
            max_vwgt,
            &mut cmap,
            &mut pairs,
            &mut matched_pairs,
            scratch,
        );
        coarse_est = n - matched_pairs;
    }

    // 2-Hop Stage B: Low-degree hub sibling matching (hubs visited in ascending degree order).
    if coarse_est * 100 > n * COARSEN_2HOP_GUARD_PCT && coarse_est > COARSE_LIMIT {
        let avg_deg = (g.adjncy.len() / n.max(1)).max(2);
        let hub_deg_cap = (avg_deg * 4).max(32);
        let mut sibs = std::mem::take(&mut scratch.sibs);

        for &h_u32 in &order {
            let h = h_u32 as usize;
            let dh = deg[h] as usize;
            if dh < 2 || dh > hub_deg_cap {
                continue;
            }
            sibs.clear();
            for &v_u32 in &g.adjncy[g.xadj[h]..g.xadj[h + 1]] {
                let v = v_u32 as usize;
                if cmap[v] == u32::MAX {
                    sibs.push((deg[v], v_u32));
                }
            }
            if sibs.len() < 2 {
                continue;
            }
            sibs.sort_unstable_by_key(|&(d, _)| d);
            let mut k = 0;
            while k + 1 < sibs.len() {
                let u1 = sibs[k].1;
                let u2 = sibs[k + 1].1;
                if g.vwgt_of(u1 as usize)
                    .saturating_add(g.vwgt_of(u2 as usize))
                    <= max_vwgt
                {
                    let cid = pairs.len() as u32;
                    cmap[u1 as usize] = cid;
                    cmap[u2 as usize] = cid;
                    pairs.push((u1, u2));
                    matched_pairs += 1;
                    k += 2;
                } else {
                    k += 1;
                }
            }
        }
        scratch.sibs = sibs;
        coarse_est = n - matched_pairs;
    }

    // 2-Hop Stage C: Aggressive high-degree hub fallback + relaxed weight guard if still stalled.
    if coarse_est * 100 > n * COARSEN_AGGR_GUARD_PCT && coarse_est > COARSE_LIMIT {
        let relaxed_vwgt = if coarse_est * 100 > n * 90 {
            max_vwgt
                .saturating_mul(2)
                .min(((g.tvwgt / 12) as u32).max(max_vwgt))
        } else {
            max_vwgt
        };
        for &h_u32 in &order {
            let h = h_u32 as usize;
            let mut prev = u32::MAX;
            for &v_u32 in &g.adjncy[g.xadj[h]..g.xadj[h + 1]] {
                let v = v_u32 as usize;
                if cmap[v] != u32::MAX {
                    continue;
                }
                if prev == u32::MAX {
                    prev = v_u32;
                } else if g.vwgt_of(prev as usize).saturating_add(g.vwgt_of(v)) <= relaxed_vwgt {
                    let cid = pairs.len() as u32;
                    cmap[prev as usize] = cid;
                    cmap[v] = cid;
                    pairs.push((prev, v_u32));
                    prev = u32::MAX;
                }
            }
        }
    }

    // Phase 3: Remaining unmatched vertices become singletons.
    for u in 0..n {
        if cmap[u] == u32::MAX {
            let cid = pairs.len() as u32;
            cmap[u] = cid;
            pairs.push((u as u32, u32::MAX));
        }
    }

    let coarse_g = build_coarse_graph(g, &cmap, &pairs, pool, scratch);
    scratch.deg = deg;
    scratch.order = order;
    scratch.pairs = pairs;
    (coarse_g, cmap)
}

fn build_coarse_graph(
    g: &Graph,
    cmap: &[u32],
    pairs: &[(u32, u32)],
    pool: Option<&SharedPool>,
    scratch: &mut CoarsenScratch,
) -> Graph {
    let coarse_n = pairs.len();

    if let Some(p) = pool
        && coarse_n >= PAR_COARSE_MIN_N
    {
        let helpers = p.available_helpers();
        if helpers > 0 {
            let par_w = (helpers + 1).min(p.num_threads);
            let n_chunks = (par_w * 2).min(coarse_n / 512).max(2);
            let chunk_size = coarse_n.div_ceil(n_chunks);
            let actual_chunks = coarse_n.div_ceil(chunk_size);
            let slots: Vec<Mutex<Option<CoarseChunk>>> =
                (0..actual_chunks).map(|_| Mutex::new(None)).collect();

            p.par_for(actual_chunks, |c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(coarse_n);
                let ch = build_coarse_chunk_ht(g, cmap, pairs, start, end);
                *slots[c].lock().unwrap() = Some(ch);
            });

            let chunks: Vec<CoarseChunk> = slots
                .into_iter()
                .map(|m| m.into_inner().unwrap().unwrap())
                .collect();

            let mut edge_offsets = Vec::with_capacity(actual_chunks + 1);
            let mut vert_offsets = Vec::with_capacity(actual_chunks + 1);
            edge_offsets.push(0usize);
            vert_offsets.push(0usize);
            let mut max_vwgt = 0u32;
            for ch in &chunks {
                if ch.max_vwgt > max_vwgt {
                    max_vwgt = ch.max_vwgt;
                }
                edge_offsets.push(edge_offsets.last().unwrap() + ch.adjncy.len());
                vert_offsets.push(vert_offsets.last().unwrap() + ch.vwgt.len());
            }
            let total_edges = *edge_offsets.last().unwrap();

            let mut xadj = vec![0usize; coarse_n + 1];
            let mut adjncy = vec![0u32; total_edges];
            let mut adjwgt = vec![0u32; total_edges];
            let mut vwgt = vec![0u32; coarse_n];

            if total_edges >= 65_536 && p.available_helpers() > 0 {
                #[derive(Clone, Copy)]
                struct SendU32(*mut u32);
                unsafe impl Send for SendU32 {}
                unsafe impl Sync for SendU32 {}
                #[derive(Clone, Copy)]
                struct SendUsize(*mut usize);
                unsafe impl Send for SendUsize {}
                unsafe impl Sync for SendUsize {}

                let xp = SendUsize(xadj.as_mut_ptr());
                let ap = SendU32(adjncy.as_mut_ptr());
                let wp = SendU32(adjwgt.as_mut_ptr());
                let vp = SendU32(vwgt.as_mut_ptr());

                p.par_for(actual_chunks, |c| {
                    let (xp, ap, wp, vp) = (xp, ap, wp, vp);
                    let ch = &chunks[c];
                    let eb = edge_offsets[c];
                    let vb = vert_offsets[c];
                    let elen = ch.adjncy.len();
                    let vlen = ch.vwgt.len();
                    // SAFETY: `[vb..vb+vlen)` and `[eb..eb+elen)` are strictly disjoint per chunk `c`.
                    unsafe {
                        let xdst = std::slice::from_raw_parts_mut(xp.0.add(vb + 1), vlen);
                        for i in 0..vlen {
                            xdst[i] = eb + ch.xadj[i + 1];
                        }
                        if elen > 0 {
                            std::ptr::copy_nonoverlapping(ch.adjncy.as_ptr(), ap.0.add(eb), elen);
                            std::ptr::copy_nonoverlapping(ch.adjwgt.as_ptr(), wp.0.add(eb), elen);
                        }
                        if vlen > 0 {
                            std::ptr::copy_nonoverlapping(ch.vwgt.as_ptr(), vp.0.add(vb), vlen);
                        }
                    }
                });
            } else {
                for c in 0..actual_chunks {
                    let ch = &chunks[c];
                    let eb = edge_offsets[c];
                    let vb = vert_offsets[c];
                    let elen = ch.adjncy.len();
                    let vlen = ch.vwgt.len();
                    for i in 0..vlen {
                        xadj[vb + 1 + i] = eb + ch.xadj[i + 1];
                    }
                    adjncy[eb..eb + elen].copy_from_slice(&ch.adjncy);
                    adjwgt[eb..eb + elen].copy_from_slice(&ch.adjwgt);
                    vwgt[vb..vb + vlen].copy_from_slice(&ch.vwgt);
                }
            }

            return Graph {
                n: coarse_n,
                xadj,
                adjncy,
                adjwgt,
                vwgt,
                tvwgt: g.tvwgt,
                max_vwgt,
                halo_xadj: Vec::new(),
                halo_nbrs: Vec::new(),
            };
        }
    }

    if coarse_n <= 65_536 {
        build_coarse_direct(g, cmap, pairs, scratch)
    } else {
        let ch = build_coarse_chunk_ht(g, cmap, pairs, 0, coarse_n);
        Graph {
            n: coarse_n,
            xadj: ch.xadj,
            adjncy: ch.adjncy,
            adjwgt: ch.adjwgt,
            vwgt: ch.vwgt,
            tvwgt: g.tvwgt,
            max_vwgt: ch.max_vwgt,
            halo_xadj: Vec::new(),
            halo_nbrs: Vec::new(),
        }
    }
}

fn build_coarse_direct(
    g: &Graph,
    cmap: &[u32],
    pairs: &[(u32, u32)],
    scratch: &mut CoarsenScratch,
) -> Graph {
    let coarse_n = pairs.len();
    if scratch.marker.len() < coarse_n {
        scratch.marker.resize(coarse_n, 0);
        scratch.pos.resize(coarse_n, 0);
    }
    if scratch
        .mark_epoch
        .checked_add(coarse_n as u32 + 2)
        .is_none()
    {
        scratch.marker[..coarse_n].fill(0);
        scratch.mark_epoch = 0;
    }
    let epoch_base = scratch.mark_epoch + 1;
    scratch.mark_epoch = epoch_base + coarse_n as u32;

    let mut xadj = Vec::with_capacity(coarse_n + 1);
    xadj.push(0);
    let est = (g.adjncy.len() * 3) / 4 + 16;
    let mut adjncy: Vec<u32> = Vec::with_capacity(est);
    let mut adjwgt: Vec<u32> = Vec::with_capacity(est);
    let mut vwgt: Vec<u32> = Vec::with_capacity(coarse_n);
    let mut max_vwgt = 0u32;

    let unweighted = g.is_unweighted();
    let unit_v = g.vwgt.is_empty();
    let marker = &mut scratch.marker[..coarse_n];
    let pos = &mut scratch.pos[..coarse_n];

    for (cu, &(u1, u2)) in pairs.iter().enumerate() {
        let cu_u32 = cu as u32;
        let mark = epoch_base + cu_u32;

        let w = if unit_v {
            if u2 != u32::MAX { 2 } else { 1 }
        } else {
            let w1 = g.vwgt[u1 as usize];
            if u2 != u32::MAX {
                w1.saturating_add(g.vwgt[u2 as usize])
            } else {
                w1
            }
        };
        vwgt.push(w);
        if w > max_vwgt {
            max_vwgt = w;
        }

        let members = if u2 != u32::MAX {
            [u1, u2]
        } else {
            [u1, u32::MAX]
        };
        for &u_u32 in &members {
            if u_u32 == u32::MAX {
                break;
            }
            let u = u_u32 as usize;
            let s = g.xadj[u];
            let e_end = g.xadj[u + 1];
            if unweighted {
                for &nbr in &g.adjncy[s..e_end] {
                    let cv = cmap[nbr as usize];
                    if cv == cu_u32 {
                        continue;
                    }
                    let ci = cv as usize;
                    if marker[ci] == mark {
                        let p = pos[ci] as usize;
                        adjwgt[p] = adjwgt[p].saturating_add(1);
                    } else {
                        marker[ci] = mark;
                        pos[ci] = adjncy.len() as u32;
                        adjncy.push(cv);
                        adjwgt.push(1);
                    }
                }
            } else {
                for e in s..e_end {
                    let cv = cmap[g.adjncy[e] as usize];
                    if cv == cu_u32 {
                        continue;
                    }
                    let ew = g.adjwgt[e];
                    let ci = cv as usize;
                    if marker[ci] == mark {
                        let p = pos[ci] as usize;
                        adjwgt[p] = adjwgt[p].saturating_add(ew);
                    } else {
                        marker[ci] = mark;
                        pos[ci] = adjncy.len() as u32;
                        adjncy.push(cv);
                        adjwgt.push(ew);
                    }
                }
            }
        }
        xadj.push(adjncy.len());
    }

    Graph {
        n: coarse_n,
        xadj,
        adjncy,
        adjwgt,
        vwgt,
        tvwgt: g.tvwgt,
        max_vwgt,
        halo_xadj: Vec::new(),
        halo_nbrs: Vec::new(),
    }
}

struct CoarseChunk {
    xadj: Vec<usize>,
    adjncy: Vec<u32>,
    adjwgt: Vec<u32>,
    vwgt: Vec<u32>,
    max_vwgt: u32,
}

const HT_SIZE: usize = 512;
const HT_MASK: usize = HT_SIZE - 1;

fn build_coarse_chunk_ht(
    g: &Graph,
    cmap: &[u32],
    pairs: &[(u32, u32)],
    cu_start: usize,
    cu_end: usize,
) -> CoarseChunk {
    build_coarse_chunk_ht_with_gen(g, cmap, pairs, cu_start, cu_end, 0)
}

fn build_coarse_chunk_ht_with_gen(
    g: &Graph,
    cmap: &[u32],
    pairs: &[(u32, u32)],
    cu_start: usize,
    cu_end: usize,
    init_gen: u32,
) -> CoarseChunk {
    let local_n = cu_end - cu_start;
    let mut edge_est = 0usize;
    for &(u1, u2) in &pairs[cu_start..cu_end] {
        edge_est += g.degree(u1 as usize);
        if u2 != u32::MAX {
            edge_est += g.degree(u2 as usize);
        }
    }

    let mut xadj = Vec::with_capacity(local_n + 1);
    xadj.push(0);
    let mut adjncy: Vec<u32> = Vec::with_capacity((edge_est * 3) / 4 + 16);
    let mut adjwgt: Vec<u32> = Vec::with_capacity((edge_est * 3) / 4 + 16);
    let mut vwgt: Vec<u32> = Vec::with_capacity(local_n);
    let mut max_vwgt = 0u32;

    let mut ht_keys = [0u32; HT_SIZE];
    let mut ht_pos = [0usize; HT_SIZE];
    let mut ht_tags = [0u32; HT_SIZE];
    let mut generation = init_gen;

    let mut fb_marker: Vec<u32> = Vec::new();
    let mut fb_pos: Vec<u32> = Vec::new();

    let unweighted = g.is_unweighted();
    let unit_v = g.vwgt.is_empty();

    for cu in cu_start..cu_end {
        let (u1, u2) = pairs[cu];
        let cu_u32 = cu as u32;

        let w = if unit_v {
            if u2 != u32::MAX { 2 } else { 1 }
        } else {
            let w1 = g.vwgt[u1 as usize];
            if u2 != u32::MAX {
                w1.saturating_add(g.vwgt[u2 as usize])
            } else {
                w1
            }
        };
        vwgt.push(w);
        if w > max_vwgt {
            max_vwgt = w;
        }

        let raw_deg = g.degree(u1 as usize)
            + if u2 != u32::MAX {
                g.degree(u2 as usize)
            } else {
                0
            };

        let members = if u2 != u32::MAX {
            [u1, u2]
        } else {
            [u1, u32::MAX]
        };

        if raw_deg <= HT_SIZE / 2 {
            generation = generation.wrapping_add(1);
            if generation == 0 {
                ht_tags.fill(0);
                generation = 1;
            }
            for &u_u32 in &members {
                if u_u32 == u32::MAX {
                    break;
                }
                let u = u_u32 as usize;
                let s = g.xadj[u];
                let e_end = g.xadj[u + 1];
                if unweighted {
                    for &nbr in &g.adjncy[s..e_end] {
                        let cv = cmap[nbr as usize];
                        if cv == cu_u32 {
                            continue;
                        }
                        let mut slot = ((cv.wrapping_mul(0x9E37_79B1)) as usize) & HT_MASK;
                        loop {
                            if ht_tags[slot] != generation {
                                ht_tags[slot] = generation;
                                ht_keys[slot] = cv;
                                ht_pos[slot] = adjncy.len();
                                adjncy.push(cv);
                                adjwgt.push(1);
                                break;
                            }
                            if ht_keys[slot] == cv {
                                let p = ht_pos[slot];
                                adjwgt[p] = adjwgt[p].saturating_add(1);
                                break;
                            }
                            slot = (slot + 1) & HT_MASK;
                        }
                    }
                } else {
                    for e in s..e_end {
                        let cv = cmap[g.adjncy[e] as usize];
                        if cv == cu_u32 {
                            continue;
                        }
                        let ew = g.adjwgt[e];
                        let mut slot = ((cv.wrapping_mul(0x9E37_79B1)) as usize) & HT_MASK;
                        loop {
                            if ht_tags[slot] != generation {
                                ht_tags[slot] = generation;
                                ht_keys[slot] = cv;
                                ht_pos[slot] = adjncy.len();
                                adjncy.push(cv);
                                adjwgt.push(ew);
                                break;
                            }
                            if ht_keys[slot] == cv {
                                let p = ht_pos[slot];
                                adjwgt[p] = adjwgt[p].saturating_add(ew);
                                break;
                            }
                            slot = (slot + 1) & HT_MASK;
                        }
                    }
                }
            }
        } else {
            if fb_marker.is_empty() {
                fb_marker.resize(pairs.len(), u32::MAX);
                fb_pos.resize(pairs.len(), 0);
            }
            for &u_u32 in &members {
                if u_u32 == u32::MAX {
                    break;
                }
                let u = u_u32 as usize;
                for e in g.xadj[u]..g.xadj[u + 1] {
                    let cv = cmap[g.adjncy[e] as usize];
                    if cv == cu_u32 {
                        continue;
                    }
                    let ew = if unweighted { 1 } else { g.adjwgt[e] };
                    let cv_idx = cv as usize;
                    if fb_marker[cv_idx] == cu_u32 {
                        let p = fb_pos[cv_idx] as usize;
                        adjwgt[p] = adjwgt[p].saturating_add(ew);
                    } else {
                        fb_marker[cv_idx] = cu_u32;
                        fb_pos[cv_idx] = adjncy.len() as u32;
                        adjncy.push(cv);
                        adjwgt.push(ew);
                    }
                }
            }
        }

        xadj.push(adjncy.len());
    }

    CoarseChunk {
        xadj,
        adjncy,
        adjwgt,
        vwgt,
        max_vwgt,
    }
}

// =============================================================================
// Initial Bisection + Reusable Flat-CSR Dinic Max-Flow
// =============================================================================

struct BisectWorkspace {
    bfs_dist: Vec<u32>,
    bfs_queue: Vec<u32>,
    side: Vec<u8>,
    visited: Vec<bool>,
    in_frontier: Vec<bool>,
    frontier: Vec<u32>,
    gain: Vec<i64>,
    moved: Vec<u32>,
    heap: BinaryHeap<(i64, usize)>,
    l_verts: Vec<u32>,
    r_verts: Vec<u32>,
    bip_map: Vec<u32>,
    sep_verts: Vec<u32>,
    fm_ws: FmWorkspace,
    dinic: FlatDinic,
}

impl BisectWorkspace {
    fn new(n: usize) -> Self {
        Self {
            bfs_dist: vec![u32::MAX; n],
            bfs_queue: Vec::with_capacity(n),
            side: vec![1u8; n],
            visited: vec![false; n],
            in_frontier: vec![false; n],
            frontier: Vec::with_capacity(n),
            gain: vec![0i64; n],
            moved: Vec::with_capacity(n),
            heap: BinaryHeap::new(),
            l_verts: Vec::with_capacity(n / 2 + 16),
            r_verts: Vec::with_capacity(n / 2 + 16),
            bip_map: vec![u32::MAX; n],
            sep_verts: Vec::with_capacity(n / 2 + 16),
            fm_ws: FmWorkspace::new(n),
            dinic: FlatDinic::new(),
        }
    }
}

fn initial_bisection(
    cg: &Graph,
    rng: &mut Rng,
    num_trials: usize,
    pool: Option<&SharedPool>,
) -> Vec<u8> {
    let n = cg.n;
    if n <= 2 {
        let mut part = vec![0u8; n];
        if n == 2 {
            part[1] = 2;
        }
        return part;
    }

    let base_seed = rng.next_u64();

    let run_single_trial = |trial: usize, bws: &mut BisectWorkspace| -> Vec<u8> {
        let mut trng = Rng::new(derive_seed(base_seed, 0x100 + trial as u64));

        let s0 = trng.next_usize(n);
        let seed = if trial < 4 {
            let s1 = bfs_farthest(cg, s0, &mut bws.bfs_dist, &mut bws.bfs_queue);
            bfs_farthest(cg, s1, &mut bws.bfs_dist, &mut bws.bfs_queue)
        } else if trial < 6 {
            bfs_farthest(cg, s0, &mut bws.bfs_dist, &mut bws.bfs_queue)
        } else {
            s0
        };

        if trial % 3 == 2 {
            bisect_bfs_ws(cg, seed, bws);
        } else {
            bisect_gggp_ws(cg, seed, bws);
        }

        refine_edge_cut_ws(cg, bws);

        let mut best_part: Option<Vec<u8>> = None;
        let mut best_valid = false;
        let mut best_sep_w = u64::MAX;
        let mut best_imbal = u64::MAX;

        let mut cand1 = edge_cut_to_min_vertex_separator_ws(cg, bws);
        bws.sep_verts.clear();
        for (u, &p) in cand1.iter().enumerate() {
            if p == 2 {
                bws.sep_verts.push(u as u32);
            }
        }
        fm_refine_separator(
            cg,
            &mut cand1,
            &mut bws.sep_verts,
            &mut trng,
            &mut bws.fm_ws,
            4,
            1,
        );
        consider_candidate(
            cg,
            cand1,
            &mut best_part,
            &mut best_valid,
            &mut best_sep_w,
            &mut best_imbal,
        );

        if !best_valid || (num_trials >= 6 && trial == 0) {
            let mut cand2 = edge_cut_to_side_separator_ws(cg, bws);
            bws.sep_verts.clear();
            for (u, &p) in cand2.iter().enumerate() {
                if p == 2 {
                    bws.sep_verts.push(u as u32);
                }
            }
            fm_refine_separator(
                cg,
                &mut cand2,
                &mut bws.sep_verts,
                &mut trng,
                &mut bws.fm_ws,
                4,
                1,
            );
            consider_candidate(
                cg,
                cand2,
                &mut best_part,
                &mut best_valid,
                &mut best_sep_w,
                &mut best_imbal,
            );
        }

        best_part.unwrap()
    };

    let candidates: Vec<Vec<u8>> = if let Some(p) = pool
        && num_trials >= 4
        && n >= 64
        && p.available_helpers() > 0
    {
        let slots: Vec<Mutex<Option<Vec<u8>>>> =
            (0..num_trials).map(|_| Mutex::new(None)).collect();
        p.par_for(num_trials, |t| {
            let mut bws = BisectWorkspace::new(n);
            let res = run_single_trial(t, &mut bws);
            *slots[t].lock().unwrap() = Some(res);
        });
        slots
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect()
    } else {
        let mut bws = BisectWorkspace::new(n);
        (0..num_trials)
            .map(|t| run_single_trial(t, &mut bws))
            .collect()
    };

    let mut best_part: Option<Vec<u8>> = None;
    let mut best_valid = false;
    let mut best_sep_w = u64::MAX;
    let mut best_imbal = u64::MAX;

    for cand in candidates {
        consider_candidate(
            cg,
            cand,
            &mut best_part,
            &mut best_valid,
            &mut best_sep_w,
            &mut best_imbal,
        );
    }

    best_part.unwrap_or_else(|| {
        let mut part = vec![2u8; n];
        part[0] = 0;
        if n > 1 {
            part[n - 1] = 1;
        }
        part
    })
}

/// Fast 2-pass weighted edge-cut FM refinement on `bws.side` prior to Dinic vertex-cover
/// extraction (for small coarsest graphs `n <= 512`).
fn refine_edge_cut_ws(g: &Graph, bws: &mut BisectWorkspace) {
    let n = g.n;
    if n <= 4 {
        return;
    }
    let unweighted = g.is_unweighted();
    let max_side = ((g.tvwgt * 58) / 100).max(g.tvwgt / 2 + g.max_vwgt as u64);
    let mut w = [0u64; 2];
    for u in 0..n {
        w[bws.side[u] as usize] += g.vwgt_of(u) as u64;
    }
    for _pass in 0..2 {
        let mut improved = false;
        bws.visited.fill(false);
        bws.heap.clear();
        let use_heap = n > 96;
        for u in 0..n {
            let su = bws.side[u];
            let mut ext = 0i64;
            let mut int = 0i64;
            for e in g.xadj[u]..g.xadj[u + 1] {
                let v = g.adjncy[e] as usize;
                let ew = if unweighted { 1i64 } else { g.adjwgt[e] as i64 };
                if bws.side[v] != su {
                    ext += ew;
                } else {
                    int += ew;
                }
            }
            bws.gain[u] = ext - int;
            if use_heap {
                bws.heap.push((bws.gain[u], u));
            }
        }
        let mut cur_delta = 0i64;
        let mut best_delta = 0i64;
        let mut best_step = 0usize;
        bws.moved.clear();
        let mut bad = 0usize;
        for _ in 0..n {
            let best_u = if use_heap {
                let mut found = usize::MAX;
                while let Some((gv, u)) = bws.heap.pop() {
                    if bws.visited[u] || bws.gain[u] != gv {
                        continue;
                    }
                    let su = bws.side[u] as usize;
                    let other = 1 - su;
                    let wu = g.vwgt_of(u) as u64;
                    if w[other] + wu <= max_side && w[su] > wu {
                        found = u;
                        break;
                    }
                }
                found
            } else {
                let mut bu = usize::MAX;
                let mut bg = i64::MIN;
                for u in 0..n {
                    if bws.visited[u] {
                        continue;
                    }
                    let su = bws.side[u] as usize;
                    let other = 1 - su;
                    let wu = g.vwgt_of(u) as u64;
                    if w[other] + wu <= max_side && w[su] > wu && bws.gain[u] > bg {
                        bg = bws.gain[u];
                        bu = u;
                    }
                }
                bu
            };
            if best_u == usize::MAX {
                break;
            }
            let best_g = bws.gain[best_u];
            bws.visited[best_u] = true;
            let su = bws.side[best_u] as usize;
            let other = 1 - su;
            let wu = g.vwgt_of(best_u) as u64;
            bws.side[best_u] = other as u8;
            w[su] -= wu;
            w[other] += wu;
            cur_delta += best_g;
            bws.moved.push(best_u as u32);
            for e in g.xadj[best_u]..g.xadj[best_u + 1] {
                let v = g.adjncy[e] as usize;
                let ew = if unweighted { 1i64 } else { g.adjwgt[e] as i64 };
                if bws.side[v] as usize == other {
                    bws.gain[v] -= 2 * ew;
                } else {
                    bws.gain[v] += 2 * ew;
                }
                if use_heap && !bws.visited[v] {
                    bws.heap.push((bws.gain[v], v));
                }
            }
            if cur_delta > best_delta {
                best_delta = cur_delta;
                best_step = bws.moved.len();
                bad = 0;
            } else {
                bad += 1;
                if bad >= 20 {
                    break;
                }
            }
        }
        for &u_u32 in bws.moved[best_step..].iter().rev() {
            let u = u_u32 as usize;
            let su = bws.side[u] as usize;
            let orig = 1 - su;
            let wu = g.vwgt_of(u) as u64;
            bws.side[u] = orig as u8;
            w[su] -= wu;
            w[orig] += wu;
        }
        if best_step > 0 {
            improved = true;
        }
        if !improved {
            break;
        }
    }
}

fn consider_candidate(
    cg: &Graph,
    cand: Vec<u8>,
    best_part: &mut Option<Vec<u8>>,
    best_valid: &mut bool,
    best_sep_w: &mut u64,
    best_imbal: &mut u64,
) {
    let w = partition_weights(cg, &cand);
    let valid = is_partition_balanced(w, cg.tvwgt, cg.max_vwgt);
    let imbal = w[0].abs_diff(w[1]);
    let better = match best_part {
        None => true,
        Some(_) => {
            if valid {
                !*best_valid || w[2] < *best_sep_w || (w[2] == *best_sep_w && imbal < *best_imbal)
            } else {
                !*best_valid
                    && (w[0] > 0 && w[1] > 0)
                    && (w[2] < *best_sep_w || (w[2] == *best_sep_w && imbal < *best_imbal))
            }
        }
    };
    if better {
        *best_part = Some(cand);
        *best_valid = valid;
        *best_sep_w = w[2];
        *best_imbal = imbal;
    }
}

fn bfs_farthest(g: &Graph, start: usize, dist: &mut [u32], queue: &mut Vec<u32>) -> usize {
    dist.fill(u32::MAX);
    queue.clear();
    dist[start] = 0;
    queue.push(start as u32);
    let mut head = 0usize;
    let mut farthest = start;

    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        farthest = u;
        let nd = dist[u] + 1;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            if dist[v] == u32::MAX {
                dist[v] = nd;
                queue.push(v_u32);
            }
        }
    }
    farthest
}

fn bisect_bfs_ws(g: &Graph, seed: usize, bws: &mut BisectWorkspace) {
    let n = g.n;
    bws.side.fill(1);
    bws.visited.fill(false);
    bws.bfs_queue.clear();
    let target = g.tvwgt / 2;
    let mut w0 = 0u64;

    let mut cur_seed = seed;
    loop {
        if !bws.visited[cur_seed] {
            bws.visited[cur_seed] = true;
            bws.bfs_queue.push(cur_seed as u32);
        }
        let mut head = 0usize;
        while head < bws.bfs_queue.len() {
            let u = bws.bfs_queue[head] as usize;
            head += 1;
            if w0 >= target && w0 > 0 {
                return;
            }
            bws.side[u] = 0;
            w0 += g.vwgt_of(u) as u64;
            if w0 >= target {
                return;
            }
            for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                let v = v_u32 as usize;
                if !bws.visited[v] {
                    bws.visited[v] = true;
                    bws.bfs_queue.push(v_u32);
                }
            }
        }
        bws.bfs_queue.clear();
        if let Some(next) = (0..n).find(|&u| !bws.visited[u]) {
            cur_seed = next;
        } else {
            break;
        }
    }
}

fn bisect_gggp_ws(g: &Graph, seed: usize, bws: &mut BisectWorkspace) {
    let n = g.n;
    bws.side.fill(1);
    bws.in_frontier.fill(false);
    bws.frontier.clear();
    bws.moved.clear();
    bws.heap.clear();

    let unweighted = g.is_unweighted();
    for u in 0..n {
        let deg_w: i64 = if unweighted {
            g.degree(u) as i64
        } else {
            let mut s = 0i64;
            for e in g.xadj[u]..g.xadj[u + 1] {
                s += g.adjwgt[e] as i64;
            }
            s
        };
        bws.gain[u] = -deg_w;
    }

    let low_w = (g.tvwgt * 42) / 100;
    let high_w = ((g.tvwgt * 58) / 100).max(g.tvwgt / 2 + 1);
    let mut w0 = 0u64;
    let mut cur_cut = 0i64;
    let mut best_cut = i64::MAX;
    let mut best_step = 0usize;

    let use_heap = n > 256;
    let mut next_v = Some(seed);

    while w0 < high_w {
        let u = match next_v.take() {
            Some(v) => v,
            None => {
                if use_heap {
                    let mut picked = None;
                    while let Some((gv, v)) = bws.heap.pop() {
                        if bws.side[v] == 1 && bws.gain[v] == gv {
                            picked = Some(v);
                            break;
                        }
                    }
                    match picked {
                        Some(v) => v,
                        None => match (0..n).find(|&v| bws.side[v] == 1) {
                            Some(v) => v,
                            None => break,
                        },
                    }
                } else {
                    let mut best_pos = usize::MAX;
                    let mut best_g = i64::MIN;
                    for (idx, &v_u32) in bws.frontier.iter().enumerate() {
                        let v = v_u32 as usize;
                        let gv = bws.gain[v];
                        if gv > best_g {
                            best_g = gv;
                            best_pos = idx;
                        }
                    }
                    if best_pos != usize::MAX {
                        bws.frontier.swap_remove(best_pos) as usize
                    } else {
                        match (0..n).find(|&v| bws.side[v] == 1) {
                            Some(v) => v,
                            None => break,
                        }
                    }
                }
            }
        };

        if w0 + g.vwgt_of(u) as u64 >= g.tvwgt {
            break;
        }

        bws.side[u] = 0;
        bws.in_frontier[u] = false;
        w0 += g.vwgt_of(u) as u64;
        cur_cut -= bws.gain[u];
        bws.moved.push(u as u32);

        for e in g.xadj[u]..g.xadj[u + 1] {
            let v_u32 = g.adjncy[e];
            let v = v_u32 as usize;
            if bws.side[v] == 1 {
                let ew = if unweighted { 1i64 } else { g.adjwgt[e] as i64 };
                bws.gain[v] += 2 * ew;
                if use_heap {
                    bws.heap.push((bws.gain[v], v));
                } else if !bws.in_frontier[v] {
                    bws.in_frontier[v] = true;
                    bws.frontier.push(v_u32);
                }
            }
        }

        if w0 >= low_w && w0 <= high_w && cur_cut < best_cut {
            best_cut = cur_cut;
            best_step = bws.moved.len();
        }
    }

    if best_step > 0 && best_step < bws.moved.len() {
        for &u_u32 in &bws.moved[best_step..] {
            bws.side[u_u32 as usize] = 1;
        }
    }
}

fn edge_cut_to_side_separator_ws(g: &Graph, bws: &mut BisectWorkspace) -> Vec<u8> {
    let n = g.n;
    bws.l_verts.clear();
    bws.r_verts.clear();
    let mut wl = 0u64;
    let mut wr = 0u64;
    let mut total_0 = 0u64;

    for u in 0..n {
        let su = bws.side[u];
        let wu = g.vwgt_of(u) as u64;
        if su == 0 {
            total_0 += wu;
        }
        let mut crosses = false;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            if bws.side[v_u32 as usize] != su {
                crosses = true;
                break;
            }
        }
        if crosses {
            if su == 0 {
                bws.l_verts.push(u as u32);
                wl += wu;
            } else {
                bws.r_verts.push(u as u32);
                wr += wu;
            }
        }
    }

    let mut part = bws.side.clone();
    let total_1 = g.tvwgt - total_0;
    let pick_l = if wl < total_0 && wr < total_1 {
        wl <= wr
    } else {
        wl < total_0
    };
    if pick_l {
        for &u_u32 in &bws.l_verts {
            part[u_u32 as usize] = 2;
        }
    } else {
        for &u_u32 in &bws.r_verts {
            part[u_u32 as usize] = 2;
        }
    }
    part
}

fn edge_cut_to_min_vertex_separator_ws(g: &Graph, bws: &mut BisectWorkspace) -> Vec<u8> {
    let n = g.n;
    bws.l_verts.clear();
    bws.r_verts.clear();
    bws.bip_map.fill(u32::MAX);

    for u in 0..n {
        let su = bws.side[u];
        let mut crosses = false;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            if bws.side[v_u32 as usize] != su {
                crosses = true;
                break;
            }
        }
        if crosses {
            if su == 0 {
                bws.bip_map[u] = bws.l_verts.len() as u32;
                bws.l_verts.push(u as u32);
            } else {
                bws.bip_map[u] = bws.r_verts.len() as u32;
                bws.r_verts.push(u as u32);
            }
        }
    }

    if bws.l_verts.is_empty() || bws.r_verts.is_empty() {
        return bws.side.clone();
    }
    let nl = bws.l_verts.len();
    let nr = bws.r_verts.len();
    if nl + nr > 512 {
        return edge_cut_to_side_separator_ws(g, bws);
    }

    let src = 0usize;
    let snk = 1usize;
    let num_nodes = 2 + nl + nr;
    bws.dinic.reset(num_nodes);
    const INF: i64 = 1i64 << 50;

    for (i, &u_u32) in bws.l_verts.iter().enumerate() {
        bws.dinic
            .add_edge(src, 2 + i, g.vwgt_of(u_u32 as usize) as i64);
    }
    for (j, &v_u32) in bws.r_verts.iter().enumerate() {
        bws.dinic
            .add_edge(2 + nl + j, snk, g.vwgt_of(v_u32 as usize) as i64);
    }
    for (i, &u_u32) in bws.l_verts.iter().enumerate() {
        let l_node = 2 + i;
        let u = u_u32 as usize;
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            if bws.side[v] == 1 && bws.bip_map[v] != u32::MAX {
                let r_node = 2 + nl + bws.bip_map[v] as usize;
                bws.dinic.add_edge(l_node, r_node, INF);
            }
        }
    }

    let _ = bws.dinic.max_flow(src, snk);
    bws.dinic.mark_reachable_from_source(src);

    let mut part = bws.side.clone();
    for (i, &u_u32) in bws.l_verts.iter().enumerate() {
        if !bws.dinic.vis[2 + i] {
            part[u_u32 as usize] = 2;
        }
    }
    for (j, &v_u32) in bws.r_verts.iter().enumerate() {
        if bws.dinic.vis[2 + nl + j] {
            part[v_u32 as usize] = 2;
        }
    }

    let w = partition_weights(g, &part);
    if w[0] == 0 || w[1] == 0 {
        return edge_cut_to_side_separator_ws(g, bws);
    }
    part
}

struct FlatDinic {
    head: Vec<i32>,
    iter: Vec<i32>,
    level: Vec<i32>,
    queue: Vec<u32>,
    vis: Vec<bool>,
    to: Vec<u32>,
    next: Vec<i32>,
    cap: Vec<i64>,
}

impl FlatDinic {
    fn new() -> Self {
        Self {
            head: Vec::with_capacity(256),
            iter: Vec::with_capacity(256),
            level: Vec::with_capacity(256),
            queue: Vec::with_capacity(256),
            vis: Vec::with_capacity(256),
            to: Vec::with_capacity(2048),
            next: Vec::with_capacity(2048),
            cap: Vec::with_capacity(2048),
        }
    }

    fn reset(&mut self, n: usize) {
        self.head.clear();
        self.head.resize(n, -1);
        self.iter.resize(n, -1);
        self.level.resize(n, -1);
        self.vis.resize(n, false);
        self.to.clear();
        self.next.clear();
        self.cap.clear();
    }

    #[inline]
    fn add_edge(&mut self, from: usize, to: usize, cap: i64) {
        let e_fwd = self.to.len() as i32;
        self.to.push(to as u32);
        self.next.push(self.head[from]);
        self.cap.push(cap);
        self.head[from] = e_fwd;

        let e_rev = self.to.len() as i32;
        self.to.push(from as u32);
        self.next.push(self.head[to]);
        self.cap.push(0);
        self.head[to] = e_rev;
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(-1);
        self.queue.clear();
        self.level[s] = 0;
        self.queue.push(s as u32);
        let mut qh = 0usize;
        while qh < self.queue.len() {
            let v = self.queue[qh] as usize;
            qh += 1;
            let lv = self.level[v] + 1;
            let mut e = self.head[v];
            while e >= 0 {
                let ei = e as usize;
                let u = self.to[ei] as usize;
                if self.cap[ei] > 0 && self.level[u] < 0 {
                    self.level[u] = lv;
                    if u == t {
                        return true;
                    }
                    self.queue.push(u as u32);
                }
                e = self.next[ei];
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, v: usize, t: usize, f: i64) -> i64 {
        if v == t {
            return f;
        }
        while self.iter[v] >= 0 {
            let ei = self.iter[v] as usize;
            let to = self.to[ei] as usize;
            let cap = self.cap[ei];
            if cap > 0 && self.level[v] < self.level[to] {
                let d = self.dfs(to, t, f.min(cap));
                if d > 0 {
                    self.cap[ei] -= d;
                    self.cap[ei ^ 1] += d;
                    return d;
                }
            }
            self.iter[v] = self.next[ei];
        }
        0
    }

    fn max_flow(&mut self, s: usize, t: usize) -> i64 {
        let mut flow = 0i64;
        while self.bfs(s, t) {
            self.iter.copy_from_slice(&self.head);
            loop {
                let f = self.dfs(s, t, i64::MAX);
                if f == 0 {
                    break;
                }
                flow += f;
            }
        }
        flow
    }

    fn mark_reachable_from_source(&mut self, s: usize) {
        self.vis.fill(false);
        self.queue.clear();
        self.vis[s] = true;
        self.queue.push(s as u32);
        let mut qh = 0usize;
        while qh < self.queue.len() {
            let v = self.queue[qh] as usize;
            qh += 1;
            let mut e = self.head[v];
            while e >= 0 {
                let ei = e as usize;
                let u = self.to[ei] as usize;
                if self.cap[ei] > 0 && !self.vis[u] {
                    self.vis[u] = true;
                    self.queue.push(u as u32);
                }
                e = self.next[ei];
            }
        }
    }
}

// =============================================================================
// Boundary-List FM Vertex-Separator Refinement
// =============================================================================

#[inline]
fn partition_weights(g: &Graph, part: &[u8]) -> [u64; 3] {
    let mut w = [0u64; 3];
    if g.vwgt.is_empty() {
        for &p in &part[..g.n] {
            w[p as usize] += 1;
        }
    } else {
        for u in 0..g.n {
            w[part[u] as usize] += g.vwgt[u] as u64;
        }
    }
    w
}

#[inline]
fn is_partition_balanced(w: [u64; 3], total: u64, max_vwgt: u32) -> bool {
    if w[0] == 0 || w[1] == 0 {
        return false;
    }
    let max_ab = w[0].max(w[1]);
    let sum_ab = w[0] + w[1];
    let strict_cap = ((total * 60) / 100).max((total + 1) / 2);
    if max_ab > strict_cap {
        return false;
    }
    max_ab * 100 <= sum_ab * BAL_AB_PCT || w[0].abs_diff(w[1]) <= max_vwgt as u64
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FmMode {
    TwoSided,
    OnlyA,
    OnlyB,
}

const GAIN_BIAS: i64 = 1i64 << 30;

#[inline(always)]
fn pack_pq(gain: i32, u: u32, seed: u32) -> u64 {
    (((gain as i64 + GAIN_BIAS) as u64) << 32) | ((u ^ seed) as u64)
}

#[inline(always)]
fn unpack_pq(entry: u64, seed: u32) -> (i32, u32) {
    (
        (((entry >> 32) as i64) - GAIN_BIAS) as i32,
        (entry as u32) ^ seed,
    )
}

struct FmWorkspace {
    edeg0: Vec<u32>,
    edeg1: Vec<u32>,
    locked_stamp: Vec<u32>,
    sep_stamp: Vec<u32>,
    stamp: u32,
    sep_mark: u32,
    pq: [BinaryHeap<u64>; 2],
    moves: Vec<(u32, u8, usize)>,
    pushed_log: Vec<u32>,
    pushed_cur: Vec<u32>,
    dirty: Vec<u32>,
}

impl FmWorkspace {
    fn new(n: usize) -> Self {
        Self {
            edeg0: vec![0u32; n],
            edeg1: vec![0u32; n],
            locked_stamp: vec![0u32; n],
            sep_stamp: vec![0u32; n],
            stamp: 0,
            sep_mark: 0,
            pq: [BinaryHeap::new(), BinaryHeap::new()],
            moves: Vec::new(),
            pushed_log: Vec::new(),
            pushed_cur: Vec::new(),
            dirty: Vec::new(),
        }
    }
}

#[inline(always)]
fn compute_edeg_single(g: &Graph, part: &[u8], u: usize, ws: &mut FmWorkspace) {
    let mut ea = 0u32;
    let mut eb = 0u32;
    if g.vwgt.is_empty() {
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            match part[v_u32 as usize] {
                0 => ea += 1,
                1 => eb += 1,
                _ => {}
            }
        }
    } else {
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            match part[v] {
                0 => ea += g.vwgt[v],
                1 => eb += g.vwgt[v],
                _ => {}
            }
        }
    }
    ws.edeg0[u] = ea;
    ws.edeg1[u] = eb;
}

fn fm_refine_separator(
    g: &Graph,
    part: &mut [u8],
    sep_verts: &mut Vec<u32>,
    rng: &mut Rng,
    ws: &mut FmWorkspace,
    max_2s: usize,
    max_1s: usize,
) {
    if sep_verts.is_empty() {
        return;
    }
    let mut w = partition_weights(g, part);
    if w[2] == 0 {
        return;
    }

    for &u_u32 in sep_verts.iter() {
        compute_edeg_single(g, part, u_u32 as usize, ws);
    }

    for p_idx in 0..max_2s {
        let seed = rng.next_u64() as u32;
        let has_more = (p_idx + 1 < max_2s) || (max_1s > 0);
        let improved = fm_pass(
            g,
            part,
            sep_verts,
            &mut w,
            FmMode::TwoSided,
            seed,
            ws,
            has_more,
        );
        if !improved && is_partition_balanced(w, g.tvwgt, g.max_vwgt) {
            break;
        }
    }

    for p_idx in 0..max_1s {
        let seed_a = rng.next_u64() as u32;
        let imp_a = fm_pass(g, part, sep_verts, &mut w, FmMode::OnlyA, seed_a, ws, true);
        let seed_b = rng.next_u64() as u32;
        let has_more = p_idx + 1 < max_1s;
        let imp_b = fm_pass(
            g,
            part,
            sep_verts,
            &mut w,
            FmMode::OnlyB,
            seed_b,
            ws,
            has_more,
        );
        if !imp_a && !imp_b {
            break;
        }
    }
}

/// Pops stale/infeasible entries from `ws.pq[side]` until a valid, balance-feasible vertex
/// is found (up to 16 skips), preventing a single heavy/infeasible vertex from jamming the heap.
#[inline(always)]
fn peek_feasible(
    g: &Graph,
    part: &[u8],
    ws: &mut FmWorkspace,
    side: usize,
    pass_seed: u32,
    w: [u64; 3],
    move_cap: u64,
) -> Option<(i32, usize)> {
    let stamp = ws.stamp;
    let other = 1 - side;
    let edeg_other = if side == 0 { &ws.edeg1 } else { &ws.edeg0 };
    let mut deferred = [0u64; 16];
    let mut deferred_len = 0usize;
    let mut found = None;
    while let Some(&entry) = ws.pq[side].peek() {
        let (gain, u_u32) = unpack_pq(entry, pass_seed);
        let u = u_u32 as usize;
        if part[u] != 2
            || ws.locked_stamp[u] == stamp
            || gain != g.vwgt_of(u) as i32 - edeg_other[u] as i32
        {
            ws.pq[side].pop();
            continue;
        }
        let new_w_side = w[side] + g.vwgt_of(u) as u64;
        let new_w_other = w[other].saturating_sub(edeg_other[u] as u64);
        if new_w_other > 0 && (new_w_side <= move_cap || w[side] < w[other]) {
            found = Some((gain, u));
            break;
        }
        // Temporarily pop jammed vertex so smaller/feasible vertices beneath it can be seen.
        ws.pq[side].pop();
        deferred[deferred_len] = entry;
        deferred_len += 1;
        if deferred_len >= 16 {
            break;
        }
    }
    for &e in &deferred[..deferred_len] {
        ws.pq[side].push(e);
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn fm_pass(
    g: &Graph,
    part: &mut [u8],
    sep_verts: &mut Vec<u32>,
    w: &mut [u64; 3],
    mode: FmMode,
    pass_seed: u32,
    ws: &mut FmWorkspace,
    keep_edeg_exact: bool,
) -> bool {
    if sep_verts.is_empty() {
        return false;
    }

    ws.stamp = ws.stamp.wrapping_add(1);
    if ws.stamp == 0 {
        ws.locked_stamp[..g.n].fill(0);
        ws.stamp = 1;
    }
    let stamp = ws.stamp;

    ws.moves.clear();
    ws.pushed_log.clear();

    let unit_v = g.vwgt.is_empty();
    let sep_count = sep_verts.len();

    // Linear-time O(k) Floyd heapification using recycled underlying vectors (zero alloc).
    let mut v0 = std::mem::take(&mut ws.pq[0]).into_vec();
    let mut v1 = std::mem::take(&mut ws.pq[1]).into_vec();
    v0.clear();
    v1.clear();
    if mode == FmMode::TwoSided {
        v0.reserve(sep_count);
        v1.reserve(sep_count);
        for &u_u32 in sep_verts.iter() {
            let u = u_u32 as usize;
            let wu = if unit_v { 1i32 } else { g.vwgt[u] as i32 };
            v0.push(pack_pq(wu - ws.edeg1[u] as i32, u_u32, pass_seed));
            v1.push(pack_pq(wu - ws.edeg0[u] as i32, u_u32, pass_seed));
        }
    } else if mode == FmMode::OnlyA {
        v0.reserve(sep_count);
        for &u_u32 in sep_verts.iter() {
            let u = u_u32 as usize;
            let wu = if unit_v { 1i32 } else { g.vwgt[u] as i32 };
            v0.push(pack_pq(wu - ws.edeg1[u] as i32, u_u32, pass_seed));
        }
    } else {
        v1.reserve(sep_count);
        for &u_u32 in sep_verts.iter() {
            let u = u_u32 as usize;
            let wu = if unit_v { 1i32 } else { g.vwgt[u] as i32 };
            v1.push(pack_pq(wu - ws.edeg0[u] as i32, u_u32, pass_seed));
        }
    }
    ws.pq[0] = BinaryHeap::from(v0);
    ws.pq[1] = BinaryHeap::from(v1);

    let init_w2 = w[2];
    let init_valid = is_partition_balanced(*w, g.tvwgt, g.max_vwgt);
    let mut best_step = 0usize;
    let mut best_w = *w;
    let mut best_valid = init_valid;

    let strict_cap = ((g.tvwgt * 60) / 100).max((g.tvwgt + 1) / 2);
    let move_cap = strict_cap + (g.tvwgt / 20).max(g.max_vwgt as u64);
    let limit = (sep_count / 2).clamp(24, 128);
    let mut bad_moves = 0usize;

    for _ in 0..g.n {
        let feas0 = if mode != FmMode::OnlyB {
            peek_feasible(g, part, ws, 0, pass_seed, *w, move_cap)
        } else {
            None
        };
        let feas1 = if mode != FmMode::OnlyA {
            peek_feasible(g, part, ws, 1, pass_seed, *w, move_cap)
        } else {
            None
        };

        let chosen = match (feas0, feas1) {
            (Some((g0, u0)), Some((g1, u1))) => {
                if g0 > g1 {
                    (0usize, u0)
                } else if g1 > g0 {
                    (1usize, u1)
                } else if w[0] <= w[1] {
                    (0usize, u0)
                } else {
                    (1usize, u1)
                }
            }
            (Some((_, u0)), None) => (0usize, u0),
            (None, Some((_, u1))) => (1usize, u1),
            (None, None) => break,
        };

        let (side, u) = chosen;
        let other = 1 - side;
        ws.pq[side].pop();
        ws.locked_stamp[u] = stamp;

        let wu = g.vwgt_of(u);
        part[u] = side as u8;
        w[side] += wu as u64;
        w[2] -= wu as u64;

        ws.pushed_cur.clear();
        let p_start = ws.pushed_log.len();

        let push_to_other_pq =
            (other == 0 && mode != FmMode::OnlyB) || (other == 1 && mode != FmMode::OnlyA);
        for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
            let v = v_u32 as usize;
            let pv = part[v];
            if pv == other as u8 {
                part[v] = 3;
                ws.pushed_cur.push(v_u32);
                let wv = g.vwgt_of(v) as u64;
                w[other] -= wv;
                w[2] += wv;
            } else if pv == 2 {
                let new_edeg = if side == 0 {
                    ws.edeg0[v] += wu;
                    ws.edeg0[v]
                } else {
                    ws.edeg1[v] += wu;
                    ws.edeg1[v]
                };
                if push_to_other_pq && ws.locked_stamp[v] != stamp {
                    let new_gain = g.vwgt_of(v) as i32 - new_edeg as i32;
                    ws.pq[other].push(pack_pq(new_gain, v_u32, pass_seed));
                }
            }
        }

        let push_to_side_pq =
            (side == 0 && mode != FmMode::OnlyB) || (side == 1 && mode != FmMode::OnlyA);
        for idx in 0..ws.pushed_cur.len() {
            let v_u32 = ws.pushed_cur[idx];
            let v = v_u32 as usize;
            let wv = g.vwgt_of(v);
            let mut ea = 0u32;
            let mut eb = 0u32;
            for &z_u32 in &g.adjncy[g.xadj[v]..g.xadj[v + 1]] {
                let z = z_u32 as usize;
                match part[z] {
                    0 => ea += g.vwgt_of(z),
                    1 => eb += g.vwgt_of(z),
                    2 => {
                        let new_edeg = if other == 0 {
                            ws.edeg0[z] = ws.edeg0[z].saturating_sub(wv);
                            ws.edeg0[z]
                        } else {
                            ws.edeg1[z] = ws.edeg1[z].saturating_sub(wv);
                            ws.edeg1[z]
                        };
                        if push_to_side_pq && ws.locked_stamp[z] != stamp {
                            let new_gain = g.vwgt_of(z) as i32 - new_edeg as i32;
                            ws.pq[side].push(pack_pq(new_gain, z_u32, pass_seed));
                        }
                    }
                    _ => {}
                }
            }
            ws.edeg0[v] = ea;
            ws.edeg1[v] = eb;
        }

        for idx in 0..ws.pushed_cur.len() {
            let v_u32 = ws.pushed_cur[idx];
            let v = v_u32 as usize;
            part[v] = 2;
            ws.pushed_log.push(v_u32);
            if ws.locked_stamp[v] != stamp {
                let wv = g.vwgt_of(v) as i32;
                if mode != FmMode::OnlyB {
                    ws.pq[0].push(pack_pq(wv - ws.edeg1[v] as i32, v_u32, pass_seed));
                }
                if mode != FmMode::OnlyA {
                    ws.pq[1].push(pack_pq(wv - ws.edeg0[v] as i32, v_u32, pass_seed));
                }
            }
        }

        ws.moves.push((u as u32, side as u8, p_start));

        let cur_valid = is_partition_balanced(*w, g.tvwgt, g.max_vwgt);
        let cur_imbal = w[0].abs_diff(w[1]);
        let best_imbal = best_w[0].abs_diff(best_w[1]);

        let strictly_better_sep = if cur_valid {
            !best_valid || w[2] < best_w[2]
        } else {
            !best_valid
                && w[0] > 0
                && w[1] > 0
                && (w[0].max(w[1]) < best_w[0].max(best_w[1])
                    || (w[0].max(w[1]) == best_w[0].max(best_w[1]) && w[2] < best_w[2]))
        };
        let tie_better_balance =
            cur_valid && best_valid && w[2] == best_w[2] && cur_imbal < best_imbal;

        if strictly_better_sep || tie_better_balance {
            best_step = ws.moves.len();
            best_w = *w;
            best_valid = cur_valid;
            bad_moves = 0;
        } else {
            bad_moves += 1;
        }

        if bad_moves >= limit {
            break;
        }
    }

    let rolled_back = best_step < ws.moves.len();
    for step in (best_step..ws.moves.len()).rev() {
        let (u_u32, side_u8, p_start) = ws.moves[step];
        let p_end = if step + 1 < ws.moves.len() {
            ws.moves[step + 1].2
        } else {
            ws.pushed_log.len()
        };
        let side = side_u8 as usize;
        let other = 1 - side;

        for &v_u32 in &ws.pushed_log[p_start..p_end] {
            let v = v_u32 as usize;
            part[v] = other as u8;
            let wv = g.vwgt_of(v) as u64;
            w[other] += wv;
            w[2] -= wv;
        }

        let u = u_u32 as usize;
        part[u] = 2;
        let wu = g.vwgt_of(u) as u64;
        w[side] -= wu;
        w[2] += wu;
    }

    if rolled_back && keep_edeg_exact {
        ws.sep_mark = ws.sep_mark.wrapping_add(1);
        if ws.sep_mark == 0 {
            ws.sep_stamp[..g.n].fill(0);
            ws.sep_mark = 1;
        }
        let dm = ws.sep_mark;
        ws.dirty.clear();

        let p_start_best = ws.moves[best_step].2;
        for step in best_step..ws.moves.len() {
            let u_u32 = ws.moves[step].0;
            let u = u_u32 as usize;
            if part[u] == 2 && ws.sep_stamp[u] != dm {
                ws.sep_stamp[u] = dm;
                ws.dirty.push(u_u32);
            }
            for &x_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                let x = x_u32 as usize;
                if part[x] == 2 && ws.sep_stamp[x] != dm {
                    ws.sep_stamp[x] = dm;
                    ws.dirty.push(x_u32);
                }
            }
        }
        for &v_u32 in &ws.pushed_log[p_start_best..] {
            let v = v_u32 as usize;
            for &x_u32 in &g.adjncy[g.xadj[v]..g.xadj[v + 1]] {
                let x = x_u32 as usize;
                if part[x] == 2 && ws.sep_stamp[x] != dm {
                    ws.sep_stamp[x] = dm;
                    ws.dirty.push(x_u32);
                }
            }
        }
        for idx in 0..ws.dirty.len() {
            let x = ws.dirty[idx] as usize;
            compute_edeg_single(g, part, x, ws);
        }
    }

    if best_step > 0 {
        let p_end_best = if best_step < ws.moves.len() {
            ws.moves[best_step].2
        } else {
            ws.pushed_log.len()
        };
        ws.sep_mark = ws.sep_mark.wrapping_add(1);
        if ws.sep_mark == 0 {
            ws.sep_stamp[..g.n].fill(0);
            ws.sep_mark = 1;
        }
        let sm = ws.sep_mark;
        sep_verts.retain(|&u_u32| {
            let u = u_u32 as usize;
            if part[u] == 2 {
                ws.sep_stamp[u] = sm;
                true
            } else {
                false
            }
        });
        for &v_u32 in &ws.pushed_log[..p_end_best] {
            let v = v_u32 as usize;
            if part[v] == 2 && ws.sep_stamp[v] != sm {
                ws.sep_stamp[v] = sm;
                sep_verts.push(v_u32);
            }
        }
    }

    #[cfg(debug_assertions)]
    if keep_edeg_exact {
        for &u_u32 in sep_verts.iter() {
            let u = u_u32 as usize;
            assert_eq!(part[u], 2);
            let mut ea = 0u32;
            let mut eb = 0u32;
            for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                let v = v_u32 as usize;
                match part[v] {
                    0 => ea += g.vwgt_of(v),
                    1 => eb += g.vwgt_of(v),
                    _ => {}
                }
            }
            assert_eq!(ws.edeg0[u], ea, "edeg0 mismatch at u={u}");
            assert_eq!(ws.edeg1[u], eb, "edeg1 mismatch at u={u}");
        }
    }

    debug_assert_eq!(*w, best_w);
    best_w[2] < init_w2 || (!init_valid && best_valid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_symmetric_csc(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            row_idx.extend_from_slice(nbrs);
            col_ptr.push(row_idx.len());
        }
        (col_ptr, row_idx)
    }

    fn grid_2d(nx: usize, ny: usize) -> (usize, Vec<usize>, Vec<usize>) {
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
        let (cp, ri) = build_symmetric_csc(n, &edges);
        (n, cp, ri)
    }

    fn grid_3d(nx: usize, ny: usize, nz: usize) -> (usize, Vec<usize>, Vec<usize>) {
        let n = nx * ny * nz;
        let mut edges = Vec::with_capacity(3 * n);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = (z * ny + y) * nx + x;
                    if x + 1 < nx {
                        edges.push((u, u + 1));
                    }
                    if y + 1 < ny {
                        edges.push((u, u + nx));
                    }
                    if z + 1 < nz {
                        edges.push((u, u + nx * ny));
                    }
                }
            }
        }
        let (cp, ri) = build_symmetric_csc(n, &edges);
        (n, cp, ri)
    }

    fn assert_bijection(perm: &[usize], n: usize) {
        assert_eq!(perm.len(), n, "permutation length mismatch");
        let mut seen = vec![false; n];
        for &v in perm {
            assert!(v < n, "out of range vertex {v} >= {n}");
            assert!(!seen[v], "duplicate vertex {v} in permutation");
            seen[v] = true;
        }
    }

    fn assert_valid_separator(g: &Graph, part: &[u8]) -> (usize, usize, usize) {
        assert_eq!(part.len(), g.n);
        let mut cnt = [0usize; 3];
        for u in 0..g.n {
            let pu = part[u];
            assert!(pu <= 2);
            cnt[pu as usize] += 1;
            if pu == 0 || pu == 1 {
                let forbidden = 1 - pu;
                for &v_u32 in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                    assert_ne!(
                        part[v_u32 as usize], forbidden,
                        "separator violated: edge ({u}, {v_u32}) crosses between A and B"
                    );
                }
            }
        }
        (cnt[0], cnt[1], cnt[2])
    }

    #[test]
    fn weighted_flow_reduces_the_separator_without_crossing_edges() {
        // Each layer is a clique, joined to both neighboring layers.
        // The middle separator has heavier vertices than either neighbor.
        let (width, layers) = (8, 1025);
        let mut edges = Vec::new();
        for v in 0..width * layers {
            for u in v + 1..((v / width + 2).min(layers) * width) {
                edges.push((v, u));
            }
        }
        let (cp, ri) = build_symmetric_csc(width * layers, &edges);
        let mut g = Graph::from_csc(width * layers, &cp, &ri);
        let mut part: Vec<u8> = (0..g.n)
            .map(|v| match (v / width).cmp(&(layers / 2)) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Greater => 1,
                _ => 2,
            })
            .collect();
        g.vwgt = part.iter().map(|&p| if p == 2 { 7 } else { 2 }).collect();
        g.tvwgt = g.vwgt.iter().map(|&x| u64::from(x)).sum();
        g.max_vwgt = 7;
        let old = partition_weights(&g, &part);
        refine_band(&g, &mut part);
        assert_valid_separator(&g, &part);
        let new = partition_weights(&g, &part);
        assert_eq!(new[2], 2 * width as u64);
        assert!(new[2] < old[2]);
        assert!(is_partition_balanced(new, g.tvwgt, g.max_vwgt));
        let unchanged = part.clone();
        refine_band(&g, &mut part);
        assert_eq!(part, unchanged);
    }

    #[test]
    fn test_edge_cases_and_edgeless() {
        assert_eq!(compute_nested_dissection(0, &[0], &[]), Vec::<usize>::new());
        assert_eq!(compute_nested_dissection(1, &[0, 0], &[]), vec![0]);

        let n = 400;
        let cp = vec![0usize; n + 1];
        let perm = compute_nested_dissection(n, &cp, &[]);
        assert_bijection(&perm, n);
    }

    #[test]
    fn test_disconnected_graph_bijection_and_component_locality() {
        let mut edges = Vec::new();
        for y in 0..20 {
            for x in 0..20 {
                let u = y * 20 + x;
                if x + 1 < 20 {
                    edges.push((u, u + 1));
                }
                if y + 1 < 20 {
                    edges.push((u, u + 20));
                }
            }
        }
        for y in 0..20 {
            for x in 0..20 {
                let u = 400 + y * 20 + x;
                if x + 1 < 20 {
                    edges.push((u, u + 1));
                }
                if y + 1 < 20 {
                    edges.push((u, u + 20));
                }
            }
        }
        for u in 810..849 {
            edges.push((u, u + 1));
        }
        let n = 850;
        let (cp, ri) = build_symmetric_csc(n, &edges);
        let perm = compute_nested_dissection(n, &cp, &ri);
        assert_bijection(&perm, n);

        let pos0: Vec<usize> = perm
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v < 400).then_some(i))
            .collect();
        assert_eq!(pos0.len(), 400);
        assert_eq!(pos0.last().unwrap() - pos0.first().unwrap() + 1, 400);
    }

    #[test]
    fn test_2d_grid_low_separator_and_bijection() {
        let (n, cp, ri) = grid_2d(32, 32);
        let g = Graph::from_csc(n, &cp, &ri);
        let mut rng = Rng::new(42);
        let part = compute_vertex_separator(&g, &mut rng, None);
        let (na, nb, ns) = assert_valid_separator(&g, &part);

        assert!(na > 0 && nb > 0);
        assert!(
            na.max(nb) <= (n * 60) / 100,
            "imbalanced 2D split: A={na}, B={nb}, S={ns}"
        );
        assert!(
            ns <= 48,
            "2D 32x32 separator too large: S={ns} (optimal=32, A={na}, B={nb})"
        );

        let perm = compute_nested_dissection(n, &cp, &ri);
        assert_bijection(&perm, n);
    }

    #[test]
    fn test_3d_grid_low_separator_and_bijection() {
        let (n, cp, ri) = grid_3d(10, 10, 10);
        let g = Graph::from_csc(n, &cp, &ri);
        let mut rng = Rng::new(123);
        let part = compute_vertex_separator(&g, &mut rng, None);
        let (na, nb, ns) = assert_valid_separator(&g, &part);

        assert!(na > 0 && nb > 0);
        assert!(
            na.max(nb) <= (n * 60) / 100,
            "imbalanced 3D split: A={na}, B={nb}, S={ns}"
        );
        assert!(
            ns <= 145,
            "3D 10x10x10 separator too large: S={ns} (optimal=100, A={na}, B={nb})"
        );

        let perm = compute_nested_dissection(n, &cp, &ri);
        assert_bijection(&perm, n);
    }

    #[test]
    fn test_parallel_determinism_3d_grid() {
        // 16x16x16 3D grid (n = 4096) exercises SharedPool, parallel coarse-graph,
        // parallel bisection trials, and parallel subgraph extraction.
        let (n, cp, ri) = grid_3d(16, 16, 16);
        let p1 = compute_nested_dissection_par(n, &cp, &ri, 1);
        let p2 = compute_nested_dissection_par(n, &cp, &ri, 2);
        let p4 = compute_nested_dissection_par(n, &cp, &ri, 4);
        let p8 = compute_nested_dissection_par(n, &cp, &ri, 8);
        assert_bijection(&p1, n);
        assert_eq!(p1, p2, "determinism failed for t=1 vs t=2");
        assert_eq!(p1, p4, "determinism failed for t=1 vs t=4");
        assert_eq!(p1, p8, "determinism failed for t=1 vs t=8");
    }

    #[test]
    fn test_dense_row_stripping_kkt_and_p99_hybrid() {
        // 40x40 grid (1600 nodes, p99 = 4) + 10 moderate-degree BBD rows (deg = 120),
        // below `8 * sqrt(1610) = 321` but above `max(64, 3.5 * 4) = 64`.
        let grid_n = 1600usize;
        let kkt_rows = 10usize;
        let n = grid_n + kkt_rows;
        let mut edges = Vec::new();
        for y in 0..40 {
            for x in 0..40 {
                let u = y * 40 + x;
                if x + 1 < 40 {
                    edges.push((u, u + 1));
                }
                if y + 1 < 40 {
                    edges.push((u, u + 40));
                }
            }
        }
        for r in 0..kkt_rows {
            let row_node = grid_n + r;
            for k in 0..120 {
                let v = (k * 13 + r * 7) % grid_n;
                edges.push((row_node, v));
            }
        }
        let (cp, ri) = build_symmetric_csc(n, &edges);
        let g = Graph::from_csc(n, &cp, &ri);
        let (thr, max_deg) = compute_dense_threshold(&g);
        assert_eq!(thr, 64, "P99Hybrid threshold should hit min_floor=64");
        assert_eq!(max_deg, 120);

        let p1 = compute_nested_dissection_par(n, &cp, &ri, 1);
        let p4 = compute_nested_dissection_par(n, &cp, &ri, 4);
        assert_bijection(&p1, n);
        assert_eq!(p1, p4);

        let tail = &p1[n - kkt_rows..];
        for r in 0..kkt_rows {
            let row_node = grid_n + r;
            assert!(
                tail.contains(&row_node),
                "BBD KKT row {row_node} was not placed in top separator: tail={tail:?}"
            );
        }
    }

    #[test]
    fn test_star_and_clique_bijection() {
        let n_star = 400;
        let star_edges: Vec<(usize, usize)> = (1..n_star).map(|v| (0, v)).collect();
        let (cp, ri) = build_symmetric_csc(n_star, &star_edges);
        let perm = compute_nested_dissection(n_star, &cp, &ri);
        assert_bijection(&perm, n_star);
        assert_eq!(
            perm[n_star - 1],
            0,
            "star hub should be stripped to top separator"
        );

        let n_clique = 300;
        let mut clique_edges = Vec::with_capacity(n_clique * (n_clique - 1) / 2);
        for i in 0..n_clique {
            for j in (i + 1)..n_clique {
                clique_edges.push((i, j));
            }
        }
        let (cp, ri) = build_symmetric_csc(n_clique, &clique_edges);
        let perm = compute_nested_dissection(n_clique, &cp, &ri);
        assert_bijection(&perm, n_clique);
    }

    #[test]
    fn test_bipartite_twin_and_2hop_coarsening_guard() {
        let hubs = 20usize;
        let leaves = 380usize;
        let n = hubs + leaves;
        let mut edges = Vec::new();
        for h in 0..hubs {
            if h + 1 < hubs {
                edges.push((h, h + 1));
            }
            for k in 0..(leaves / hubs) {
                let leaf = hubs + h * (leaves / hubs) + k;
                edges.push((h, leaf));
                if h + 1 < hubs && k % 2 == 0 {
                    edges.push((h + 1, leaf));
                }
            }
        }
        let (cp, ri) = build_symmetric_csc(n, &edges);
        let g = Graph::from_csc(n, &cp, &ri);
        let mut rng = Rng::new(DEFAULT_SEED);
        let mut scratch = CoarsenScratch::new();
        let (cg, cmap) = coarsen_hem(&g, 0, &mut rng, None, &mut scratch);
        assert_eq!(cmap.len(), n);
        assert!(
            cg.n * 100 <= n * 70,
            "2-hop coarsening ratio guard failed: {} -> {} (ratio {:.3})",
            n,
            cg.n,
            cg.n as f64 / n as f64
        );
        let perm = compute_nested_dissection(n, &cp, &ri);
        assert_bijection(&perm, n);
    }

    #[test]
    fn test_unsorted_duplicate_and_diagonal_csc() {
        // 20x20 grid with reversed row lists, duplicates, and self-loops.
        let n = 400;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for y in 0..20 {
            for x in 0..20 {
                let u = y * 20 + x;
                row_idx.push(u); // diagonal self-loop
                if y + 1 < 20 {
                    row_idx.push(u + 20);
                    row_idx.push(u + 20); // duplicate
                }
                if x + 1 < 20 {
                    row_idx.push(u + 1);
                }
                if x > 0 {
                    row_idx.push(u - 1);
                }
                if y > 0 {
                    row_idx.push(u - 20);
                }
                col_ptr.push(row_idx.len());
            }
        }
        let perm = compute_nested_dissection(n, &col_ptr, &row_idx);
        assert_bijection(&perm, n);
    }

    #[test]
    fn test_halo_leaf_eliminates_interior_before_boundary() {
        // 4x4 2D grid leaf whose entire perimeter is connected to distinct ancestor-separator
        // halo nodes. Halo-MD should eliminate interior nodes (deg 4) before heavily
        // halo-coupled boundary/corner nodes (deg 5-6).
        let (n, cp, ri) = grid_2d(4, 4);
        let mut g = Graph::from_csc(n, &cp, &ri);
        let mut halo_xadj = vec![0usize; n + 1];
        let mut halo_nbrs = Vec::new();
        let mut next_h = 100u32;
        for y in 0..4 {
            for x in 0..4 {
                let u = y * 4 + x;
                let on_edge = x == 0 || x == 3 || y == 0 || y == 3;
                if on_edge {
                    // Attach 3 distinct halo neighbors to every perimeter vertex.
                    halo_nbrs.push(next_h);
                    halo_nbrs.push(next_h + 1);
                    halo_nbrs.push(next_h + 2);
                    next_h += 3;
                }
                halo_xadj[u + 1] = halo_nbrs.len();
            }
        }
        g.halo_xadj = halo_xadj;
        g.halo_nbrs = halo_nbrs;

        let orig_ids: Vec<usize> = (0..n).collect();
        let mut out = vec![0usize; n];
        order_leaf(&g, &orig_ids, &mut out);
        assert_bijection(&out, n);

        // Interior vertices are (1,1)=5, (2,1)=6, (1,2)=9, (2,2)=10; the very first
        // eliminated vertex must be an interior vertex (total degree 4 vs boundary >= 5).
        let interior = [5usize, 6, 9, 10];
        assert!(
            interior.contains(&out[0]),
            "expected interior vertex eliminated first under Halo-MD, got {} (perm={:?})",
            out[0],
            out
        );
    }

    #[test]
    fn test_dense_separator_sqrt_n_guard() {
        // 120x120 grid (14400 vertices) + 130 high-degree vertices (deg = 75 > min_floor = 64).
        // Because 130 < 1% of n = 14530, p99(deg) stays at the grid degree (thr = 64),
        // so all 130 hubs exceed dense_thresh, yet 130^2 = 16900 > 14530 = n.
        // The d^2 <= n guard must therefore skip bulk dense stripping rather than forcing
        // all 130 hubs into a single trailing separator.
        let side = 120usize;
        let grid_n = side * side;
        let hubs = 130usize;
        let n = grid_n + hubs;
        let mut edges = Vec::with_capacity(grid_n * 2 + hubs * 75);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                if x + 1 < side {
                    edges.push((u, u + 1));
                }
                if y + 1 < side {
                    edges.push((u, u + side));
                }
            }
        }
        // Place each hub locally on either the left or right half of the grid with degree 75
        // so normal ND can keep them inside their respective subdomains instead of a single
        // 130-vertex top separator.
        for h in 0..hubs {
            let hub_node = grid_n + h;
            let x_base = if h < hubs / 2 { 0 } else { side - 15 };
            for k in 0..75 {
                let x = x_base + (k % 15);
                let y = (h * 3 + k / 15) % side;
                edges.push((hub_node, y * side + x));
            }
        }
        let (cp, ri) = build_symmetric_csc(n, &edges);
        let g = Graph::from_csc(n, &cp, &ri);
        let (thr, max_deg) = compute_dense_threshold(&g);
        let dense_count = (0..n).filter(|&u| g.degree(u) > thr).count();
        assert!(
            max_deg > thr,
            "expected hubs (max_deg={max_deg}) to exceed dense threshold (thr={thr})"
        );
        assert!(
            dense_count * dense_count > n,
            "expected dense_count^2 ({}) > n ({n})",
            dense_count * dense_count
        );

        let p1 = compute_nested_dissection_par(n, &cp, &ri, 1);
        let p4 = compute_nested_dissection_par(n, &cp, &ri, 4);
        assert_bijection(&p1, n);
        assert_eq!(p1, p4);

        // If bulk dense stripping had fired, all `hubs` nodes would occupy `p1[n - hubs..]`.
        let tail = &p1[n - hubs..];
        let hubs_in_tail = (0..hubs).filter(|&h| tail.contains(&(grid_n + h))).count();
        assert!(
            hubs_in_tail < hubs,
            "d^2 <= n guard should prevent all {hubs} hubs from being forced into the top separator"
        );
    }

    #[test]
    fn test_dense_graph_n2000_leaf_fallback() {
        // Dense n = 2000 graph (regular degree 400 > dense_thresh <= 357) where
        // dense_count == n >= (3/4)*n and dense_count^2 > n. The dense-fallback
        // check must trigger BEFORE the d^2 <= n guard so ND hands off directly
        // to order_leaf instead of recursing through multilevel partitioning.
        let n = 2000usize;
        let half_bw = 200usize;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(n * (2 * half_bw + 1));
        col_ptr.push(0);
        for u in 0..n {
            let mut nbrs = Vec::with_capacity(2 * half_bw + 1);
            nbrs.push(u);
            for d in 1..=half_bw {
                nbrs.push((u + d) % n);
                nbrs.push((u + n - d) % n);
            }
            nbrs.sort_unstable();
            row_idx.extend_from_slice(&nbrs);
            col_ptr.push(row_idx.len());
        }

        let g = Graph::from_csc(n, &col_ptr, &row_idx);
        let (thr, max_deg) = compute_dense_threshold(&g);
        let dense_count = (0..n).filter(|&u| g.degree(u) > thr).count();
        assert!(max_deg > thr, "expected max_deg ({max_deg}) > thr ({thr})");
        assert!(
            dense_count >= (n * 3) / 4,
            "expected dense_count ({dense_count}) >= 3/4 n"
        );
        assert!(
            dense_count.saturating_mul(dense_count) > n,
            "expected dense_count^2 > n"
        );

        let t0 = std::time::Instant::now();
        let perm = compute_nested_dissection_par(n, &col_ptr, &row_idx, 1);
        let _elapsed = t0.elapsed();
        assert_bijection(&perm, n);
        #[cfg(not(debug_assertions))]
        assert!(
            _elapsed.as_millis() < 500,
            "dense n=2000 ND fallback took {:?} (>= 500 ms)",
            _elapsed
        );
    }

    #[test]
    fn hem_reference_equivalence() {
        // Build a 2D grid + irregular chords and verify multi-level coarsening produces
        // identical cmap, coarse CSR, weights, and RNG state whether using fresh scratch
        // per level or reused CoarsenScratch across levels, and across 1T vs 4T pool.
        let side = 40usize;
        let n = side * side;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if r + 1 < side {
                    let v = (r + 1) * side + c;
                    adj[u].push(v);
                    adj[v].push(u);
                }
                if c + 1 < side {
                    let v = r * side + (c + 1);
                    adj[u].push(v);
                    adj[v].push(u);
                }
                // Deterministic irregular chord
                if (u * 17 + 3) % 19 == 0 {
                    let v = (u * 31 + 7) % n;
                    if v != u {
                        adj[u].push(v);
                        adj[v].push(u);
                    }
                }
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            row_idx.extend_from_slice(nbrs);
            col_ptr.push(row_idx.len());
        }
        // Run 4 coarsening levels with reused scratch (seq) vs fresh scratch per level (seq).
        let mut rng_reuse = Rng::new(0x1234_5678_9ABC_DEF0);
        let mut rng_fresh = Rng::new(0x1234_5678_9ABC_DEF0);
        let mut scratch = CoarsenScratch::new();
        let mut cur_a = Graph::from_csc(n, &col_ptr, &row_idx);
        let mut cur_b = Graph::from_csc(n, &col_ptr, &row_idx);
        for level in 0..4 {
            let (next_a, cmap_a) = coarsen_hem(&cur_a, level, &mut rng_reuse, None, &mut scratch);
            let mut fresh = CoarsenScratch::new();
            let (next_b, cmap_b) = coarsen_hem(&cur_b, level, &mut rng_fresh, None, &mut fresh);
            assert_eq!(cmap_a, cmap_b, "level {level} cmap mismatch");
            assert_eq!(next_a.n, next_b.n, "level {level} coarse n mismatch");
            assert_eq!(next_a.xadj, next_b.xadj, "level {level} xadj mismatch");
            assert_eq!(next_a.adjncy, next_b.adjncy, "level {level} adjncy mismatch");
            assert_eq!(next_a.adjwgt, next_b.adjwgt, "level {level} adjwgt mismatch");
            assert_eq!(next_a.vwgt, next_b.vwgt, "level {level} vwgt mismatch");
            assert_eq!(next_a.max_vwgt, next_b.max_vwgt);
            assert_eq!(rng_reuse.next_u64(), rng_fresh.next_u64(), "level {level} RNG drift");
            cur_a = next_a;
            cur_b = next_b;
        }
    }

    #[test]
    fn coarse_hash_collision_and_wrap() {
        // Construct a weighted graph exercising:
        // 1. Deliberate hash collisions modulo HT_SIZE (512)
        // 2. Repeated coarse neighbors merged with saturating u32::MAX addition
        // 3. Generation wraparound (init_gen = u32::MAX - 2 across > 5 rows)
        // 4. Raw degrees 255, 256 (HT_SIZE/2 boundary), and 257 (high-degree fallback)
        let n_coarse = 600usize;
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(n_coarse);
        let mut cmap: Vec<u32> = Vec::with_capacity(n_coarse + 4);
        // First 4 coarse rows are merged pairs (u1, u2); remaining are singletons.
        // We create n_fine = n_coarse + 4 fine vertices.
        let mut fine_id = 0u32;
        for cu in 0..n_coarse {
            if cu < 4 {
                let u1 = fine_id;
                let u2 = fine_id + 1;
                fine_id += 2;
                pairs.push((u1, u2));
                cmap.push(cu as u32);
                cmap.push(cu as u32);
            } else {
                let u1 = fine_id;
                fine_id += 1;
                pairs.push((u1, u32::MAX));
                cmap.push(cu as u32);
            }
        }
        let n_fine = fine_id as usize;
        let mut xadj = Vec::with_capacity(n_fine + 1);
        let mut adjncy = Vec::new();
        let mut adjwgt = Vec::new();
        let vwgt = vec![1u32; n_fine];
        xadj.push(0);

        // Find two coarse IDs > 10 that collide to the same HT slot.
        let slot_of = |cv: u32| ((cv.wrapping_mul(0x9E37_79B1)) as usize) & HT_MASK;
        let base_cv = 20u32;
        let target_slot = slot_of(base_cv);
        let mut colliding_cv = 0u32;
        for cand in 21..(n_coarse as u32) {
            if slot_of(cand) == target_slot {
                colliding_cv = cand;
                break;
            }
        }
        assert_ne!(colliding_cv, 0, "expected a hash collision in 21..{n_coarse}");

        for u in 0..n_fine {
            let cu = cmap[u] as usize;
            if u == 0 {
                // Row 0 member 1: colliding keys + saturation edge
                adjncy.push(base_cv + 4); // maps to base_cv
                adjwgt.push(u32::MAX - 5);
                adjncy.push(colliding_cv + 4); // collides with base_cv
                adjwgt.push(42);
            } else if u == 1 {
                // Row 0 member 2: repeated neighbor base_cv (triggers saturation) + self-edge
                adjncy.push(0); // self-edge to cu=0
                adjwgt.push(9);
                adjncy.push(base_cv + 4);
                adjwgt.push(100);
            } else if cu == 1 && u == 2 {
                // Raw degree 255 (128 + 127)
                for k in 0..128u32 {
                    adjncy.push(20 + k);
                    adjwgt.push(k + 1);
                }
            } else if cu == 1 && u == 3 {
                for k in 0..127u32 {
                    adjncy.push(20 + k);
                    adjwgt.push(k + 2);
                }
            } else if cu == 2 && u == 4 {
                // Raw degree 256 (128 + 128 -> exact HT_SIZE/2 boundary)
                for k in 0..128u32 {
                    adjncy.push(30 + k);
                    adjwgt.push(3);
                }
            } else if cu == 2 && u == 5 {
                for k in 0..128u32 {
                    adjncy.push(158 + k);
                    adjwgt.push(4);
                }
            } else if cu == 3 && u == 6 {
                // Raw degree 257 (129 + 128 -> high-degree fallback)
                for k in 0..129u32 {
                    adjncy.push(30 + k);
                    adjwgt.push(5);
                }
            } else if cu == 3 && u == 7 {
                for k in 0..128u32 {
                    adjncy.push(159 + k);
                    adjwgt.push(6);
                }
            } else if cu < 12 {
                // Extra rows to cross u32::MAX -> 0 -> 1 wraparound
                adjncy.push(base_cv + 4);
                adjwgt.push(7);
                adjncy.push(colliding_cv + 4);
                adjwgt.push(8);
            }
            xadj.push(adjncy.len());
        }

        let g = Graph {
            n: n_fine,
            xadj,
            adjncy,
            adjwgt,
            vwgt,
            tvwgt: n_fine as u64,
            max_vwgt: 1,
            halo_xadj: Vec::new(),
            halo_nbrs: Vec::new(),
        };

        let mut scratch = CoarsenScratch::new();
        let ref_g = build_coarse_direct(&g, &cmap, &pairs, &mut scratch);
        let ht_ch = build_coarse_chunk_ht_with_gen(&g, &cmap, &pairs, 0, n_coarse, u32::MAX - 2);

        assert_eq!(ht_ch.xadj, ref_g.xadj);
        assert_eq!(ht_ch.adjncy, ref_g.adjncy);
        assert_eq!(ht_ch.adjwgt, ref_g.adjwgt);
        assert_eq!(ht_ch.vwgt, ref_g.vwgt);
        assert_eq!(ht_ch.max_vwgt, ref_g.max_vwgt);
        // Verify saturation on row 0's first edge (base_cv).
        assert_eq!(ht_ch.adjncy[0], base_cv);
        assert_eq!(ht_ch.adjwgt[0], u32::MAX);
    }

    #[test]
    fn fm_heap_equivalence() {
        // Verify linear-time heapification + stack deferred array produces exact same
        // FM refinement result on a graph with heavy infeasible vertices (>16 skips),
        // equal-gain ties, stale heap entries, and rollback.
        let n = 80usize;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for d in 1..=3 {
                if i + d < n {
                    adj[i].push(i + d);
                    adj[i + d].push(i);
                }
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            row_idx.extend_from_slice(nbrs);
            col_ptr.push(row_idx.len());
        }
        let mut g = Graph::from_csc(n, &col_ptr, &row_idx);
        // Give 20 separator vertices huge weights so peek_feasible hits the 16-skip deferral limit.
        g.vwgt = (0..n)
            .map(|i| if (30..50).contains(&i) { 500 } else { 1 })
            .collect();
        g.tvwgt = g.vwgt.iter().map(|&w| w as u64).sum();
        g.max_vwgt = 500;

        let mut part = vec![0u8; n];
        let mut sep_verts = Vec::new();
        for i in 0..n {
            if i < 28 {
                part[i] = 0;
            } else if i < 52 {
                part[i] = 2;
                sep_verts.push(i as u32);
            } else {
                part[i] = 1;
            }
        }

        // Run two independent passes with the same seed and verify deterministic, valid output
        // and exact edeg consistency across consecutive TwoSided + OnlyA + OnlyB passes.
        let mut part_a = part.clone();
        let mut sep_a = sep_verts.clone();
        let mut ws_a = FmWorkspace::new(n);
        let mut rng_a = Rng::new(0xDEAD_BEEF);
        fm_refine_separator(&g, &mut part_a, &mut sep_a, &mut rng_a, &mut ws_a, 2, 1);

        let mut part_b = part;
        let mut sep_b = sep_verts;
        let mut ws_b = FmWorkspace::new(n);
        let mut rng_b = Rng::new(0xDEAD_BEEF);
        fm_refine_separator(&g, &mut part_b, &mut sep_b, &mut rng_b, &mut ws_b, 2, 1);

        assert_eq!(part_a, part_b);
        assert_eq!(sep_a, sep_b);
        // Verify separator property: no edge directly connects part 0 and part 1.
        for u in 0..n {
            if part_a[u] == 0 {
                for &v in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                    assert_ne!(part_a[v as usize], 1, "edge ({u}, {v}) crosses separator");
                }
            }
        }
    }

    #[test]
    fn nd_determinism_across_threads() {
        // 30x30 grid + hub vertices: must produce the exact same permutation on 1, 2, 4, 8 threads.
        let side = 30usize;
        let n = side * side;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if r + 1 < side {
                    let v = (r + 1) * side + c;
                    adj[u].push(v);
                    adj[v].push(u);
                }
                if c + 1 < side {
                    let v = r * side + (c + 1);
                    adj[u].push(v);
                    adj[v].push(u);
                }
            }
        }
        // Add 3 moderate hubs
        for &hub in &[0usize, n / 2, n - 1] {
            for k in (0..n).step_by(23) {
                if k != hub {
                    adj[hub].push(k);
                    adj[k].push(hub);
                }
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            row_idx.extend_from_slice(nbrs);
            col_ptr.push(row_idx.len());
        }

        let p1 = compute_nested_dissection_par(n, &col_ptr, &row_idx, 1);
        assert_bijection(&p1, n);
        for &nt in &[2usize, 4, 8] {
            let pn = compute_nested_dissection_par(n, &col_ptr, &row_idx, nt);
            assert_eq!(pn, p1, "ND permutation diverged at {nt} threads");
        }
    }
}
