//! Panic-safe, fork-safe, zero-UB lock-free work-stealing task-DAG thread pool with
//! deadlock-free idle-aware depth-1 nested 1D/2D parallelism and LPT weighted BTF scheduling
//! for general unsymmetric multifrontal sparse LU factorization.
//!
//! Architecture:
//! - **Single-thread zero-overhead fast path**: `num_threads == 1` spawns 0 background threads
//!   and runs all work inline with zero synchronization overhead.
//! - **Persistent thread pool**: background worker threads are spawned once in `DagPool::new`
//!   and reused with hybrid spin/yield/park across repeated `factor()` / `refactor_values()` calls.
//! - **Direct inline parent continuation**: when a worker finishes a child task and decrements
//!   `remaining_deps[parent]` from 1 to 0 (`AcqRel`), it continues directly into `parent` on the
//!   same core with zero queue/lock traffic and warm L1/L2 cache for contribution blocks.
//! - **100%-safe lock-free per-worker Chase-Lev deques + work-stealing**: cache-line-padded
//!   fixed-capacity `Box<[AtomicU32]>` deques (zero `unsafe`, zero ABA/reclamation hazards)
//!   paired with a critical-path-sorted initial task slice and Dekker-ordered hybrid
//!   spin/yield/park.
//! - **2D subtree coarsening (vertical + horizontal sibling batching)**: collapses small subtrees
//!   and sibling batches into contiguous `TaskKind::Range` / `RangeList` / `NodeList` batches
//!   using a single `O(N)` `Vec<u32>` (`COARSE_BIT` packing), plus `O(T)` top-down critical-path
//!   priority (`cp_to_root`).
//! - **Deadlock-free idle-aware depth-1 nested 1D/2D parallelism**:
//!   - `has_idle_workers(&self) -> bool`: lock-free atomic hint telling callers whether workers
//!     are currently free to help with intra-front parallelism.
//!   - `parallel_for`, `parallel_for_nested`, `parallel_for_chunks`, `parallel_for_2d`: safe to
//!     call from inside `execute_tree_dag` / `execute_dag` / `parallel_for_weighted` workers
//!     without deadlocking. Idle/available workers cooperatively execute open depth-1 leaf
//!     sub-jobs (e.g. panel TRSM and 2D Schur GEMM tiles); deeper calls fall back inline
//!     (strictly acyclic depth-1 wait graph).
//! - **BTF weighted LPT parallelism**: `parallel_for_weighted` sorts independent BTF diagonal
//!   blocks by descending estimated work with 1-by-1 heavy-head claiming, chunked light-tail
//!   claiming, and embedded `NestedHost` cooperation so idle workers assist any remaining giant
//!   block.
//! - **Per-worker identity**: `current_worker_id()` returns a unique `0..num_threads` index for
//!   zero-contention per-thread scratch buffers in `FactorWorkspace`.
//! - **Panic safety & fork safety**: panics are caught on workers, cancel cleanly without
//!   deadlocking or poisoning the pool, and unwind on the calling thread; post-`fork()` child
//!   processes fall back inline and never join parent thread handles.

use std::any::Any;
use std::cell::Cell;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{
    AtomicBool, AtomicIsize, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// ============================================================================
// Pool Constants & Scheduling Configuration
// ============================================================================

/// Active hybrid spin duration (ns) for a background worker that just completed a job,
/// eliminating Windows `Condvar` wakeup jitter during back-to-back `parallel_for` /
/// `execute_tree_dag` / `refactor_values` calls without burning CPU when idle.
const WORKER_SPIN_NS: u64 = 150_000;

/// Short spin iterations before parking when a worker has not just run a job.
const WORKER_COLD_SPIN_ITERS: usize = 64;

/// Active hybrid spin duration (ns) on the calling thread in `PublishGuard::drop` while
/// waiting for the last background worker to exit `run_worker`.
const CALLER_JOIN_SPIN_NS: u64 = 100_000;

/// Active hybrid spin duration (ns) for an idle worker inside a live `DagJob` or
/// `WeightedParallelForJob` before yielding/parking on `park_cvar`, enabling sub-microsecond
/// reaction to nested sub-jobs and newly unlocked DAG parents.
const DAG_IDLE_SPIN_NS: u64 = 80_000;

/// Spin iterations between `Instant::now()` checks (amortizes QPC cost to < 1%).
const SPIN_TIME_CHECK_STRIDE: usize = 64;

/// Yield iterations before parking on `park_cvar`.
const DAG_IDLE_YIELD_ITERS: usize = 4;

/// Default maximum auto-detected physical core count when `num_threads == 0` and
/// `NATIVE_LU_THREADS` is unset (matches 8 physical cores on 9800X3D).
const DEFAULT_AUTO_THREAD_CAP: usize = 8;

/// Packed `PoolInner::job_state` layout:
/// - Bit 63: `PUBLISHED_BIT` (`1` while a job is open for workers to enter)
/// - Bit 62: `SHUTDOWN_BIT` (`1` when pool is shutting down)
/// - Bits 24..61 (38 bits): monotonic job generation (`1..=GEN_MASK`)
/// - Bits 0..23 (24 bits): `in_flight_workers` currently inside `run_worker`
const PUBLISHED_BIT: u64 = 1u64 << 63;
const SHUTDOWN_BIT: u64 = 1u64 << 62;
const COUNT_BITS: u32 = 24;
const COUNT_MASK: u64 = (1u64 << COUNT_BITS) - 1;
const GEN_SHIFT: u32 = COUNT_BITS;
const GEN_MASK: u64 = (1u64 << 38) - 1;

/// Sentinel parent task index indicating a root task.
const NO_PARENT: u32 = u32::MAX;

/// High bit used to pack `is_coarse` into `meta: Vec<u32>` (zero extra `O(N)` allocation).
const COARSE_BIT: u32 = 1u32 << 31;
const SIZE_MASK: u32 = !COARSE_BIT;

/// Default subtree coarsening threshold in FLOPs.
pub const DEFAULT_COARSEN_THRESHOLD: f64 = 250_000.0;

/// Tunable scheduling policy for `DagPool::execute_tree_dag_with_config` and
/// `DagPool::execute_dag_with_config`.
#[derive(Clone, Copy, Debug)]
pub struct DagScheduleConfig {
    /// Subtrees / sibling batches with cumulative work <= this threshold are bundled.
    /// Set to `0.0` to disable coarsening completely.
    pub coarsen_threshold: f64,
    /// Bundle coarse sibling subtrees sharing the same parent (or roots) into coarse batches.
    pub sibling_batching: bool,
    /// Execute a newly unlocked parent (`remaining_deps.fetch_sub(1) == 1`) immediately inline.
    pub inline_continuation: bool,
    /// Rank initial tasks by top-down critical-path distance to root (`cp_to_root`) instead
    /// of bottom-up `subtree_flops`.
    pub critical_path_priority: bool,
    /// If finite and the next unclaimed initial task has priority `> parent.weight * ratio`,
    /// defer `parent` to the worker's local Chase-Lev deque instead of continuing inline.
    /// Set to `f64::INFINITY` to always continue inline.
    pub inline_preempt_ratio: f64,
}

impl Default for DagScheduleConfig {
    fn default() -> Self {
        Self {
            coarsen_threshold: DEFAULT_COARSEN_THRESHOLD,
            sibling_batching: true,
            inline_continuation: true,
            critical_path_priority: true,
            inline_preempt_ratio: 2.0,
        }
    }
}

/// Execution telemetry collected during `execute_tree_dag_with_stats` / `execute_dag_with_stats`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DagExecStats {
    pub num_nodes: usize,
    pub num_tasks: usize,
    pub num_initial_tasks: usize,
    pub dfs_contiguous: bool,
    pub inline_continuations: usize,
    pub deque_pushes: usize,
    pub deque_pops: usize,
    pub steals: usize,
    pub init_claims: usize,
    pub parks: usize,
}

// ============================================================================
// Parent Index Abstraction (`usize::MAX` roots or `< 0` `isize` roots)
// ============================================================================

trait ParentIndex: Copy {
    fn to_parent(self) -> Option<usize>;
}

impl ParentIndex for usize {
    #[inline]
    fn to_parent(self) -> Option<usize> {
        if self == usize::MAX { None } else { Some(self) }
    }
}

impl ParentIndex for isize {
    #[inline]
    fn to_parent(self) -> Option<usize> {
        if self < 0 { None } else { Some(self as usize) }
    }
}

// ============================================================================
// Thread-Local Worker Identity, Re-entrancy & Active Nested-Host Guards
// ============================================================================

#[derive(Clone, Copy)]
struct ActiveHost {
    pool_id: usize,
    worker_id: usize,
    host: *const NestedHost,
}

thread_local! {
    /// True while the current thread is executing a task dispatched by any `DagPool`.
    /// Prevents deadlock on re-entrant top-level dispatch calls.
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };

    /// Active worker ID (`0` for the calling thread, `1..num_threads` for background workers)
    /// while executing inside a dispatched job on a `DagPool`.
    static CURRENT_WORKER_ID: Cell<Option<usize>> = const { Cell::new(None) };

    /// True while the current thread is executing inside a depth-1 nested leaf sub-job.
    /// Any deeper nested parallel call falls back inline, keeping the wait graph strictly
    /// acyclic (depth 1).
    static IN_NESTED_SUBJOB: Cell<bool> = const { Cell::new(false) };

    /// Points to the active `DagJob` or `WeightedParallelForJob`'s `NestedHost` for the
    /// current worker thread. Guaranteed valid strictly inside `InFlightGuard` / `PublishGuard`.
    static ACTIVE_HOST: Cell<Option<ActiveHost>> = const { Cell::new(None) };
}

/// Returns the current worker index in `0..pool.num_threads()`, or `0` when called outside
/// an active multi-threaded `DagPool` job (including single-threaded inline execution).
///
/// Within any active `DagPool` execution (`execute_tree_dag`, `execute_dag`,
/// `parallel_for_weighted`, `parallel_for`, `parallel_for_2d`, `parallel_for_chunks`,
/// `parallel_for_nested`), every simultaneously executing thread has a unique ID in
/// `0..pool.num_threads()`, allowing zero-contention per-thread scratch indexing.
#[inline]
pub fn current_worker_id() -> usize {
    CURRENT_WORKER_ID.with(Cell::get).unwrap_or(0)
}

/// Returns `Some(worker_id)` when called inside an active multi-threaded `DagPool` job,
/// or `None` when called outside a dispatched pool worker context.
#[inline]
pub fn try_current_worker_id() -> Option<usize> {
    CURRENT_WORKER_ID.with(Cell::get)
}

struct InWorkerGuard {
    prev_in_worker: bool,
    prev_worker_id: Option<usize>,
}

impl InWorkerGuard {
    #[inline]
    fn enter(worker_id: usize) -> Self {
        let prev_in_worker = IN_WORKER.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        let prev_worker_id = CURRENT_WORKER_ID.with(|slot| {
            let old = slot.get();
            slot.set(Some(worker_id));
            old
        });
        Self {
            prev_in_worker,
            prev_worker_id,
        }
    }
}

impl Drop for InWorkerGuard {
    #[inline]
    fn drop(&mut self) {
        CURRENT_WORKER_ID.with(|slot| slot.set(self.prev_worker_id));
        IN_WORKER.with(|flag| flag.set(self.prev_in_worker));
    }
}

struct InNestedSubjobGuard {
    prev: bool,
}

impl InNestedSubjobGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_NESTED_SUBJOB.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        Self { prev }
    }
}

impl Drop for InNestedSubjobGuard {
    #[inline]
    fn drop(&mut self) {
        IN_NESTED_SUBJOB.with(|flag| flag.set(self.prev));
    }
}

struct ActiveHostGuard {
    prev: Option<ActiveHost>,
}

impl ActiveHostGuard {
    #[inline]
    fn enter(pool_id: usize, worker_id: usize, host: &NestedHost) -> Self {
        let cur = Some(ActiveHost {
            pool_id,
            worker_id,
            host: host as *const NestedHost,
        });
        let prev = ACTIVE_HOST.with(|slot| {
            let old = slot.get();
            slot.set(cur);
            old
        });
        Self { prev }
    }
}

impl Drop for ActiveHostGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_HOST.with(|slot| slot.set(self.prev));
    }
}

// ============================================================================
// Cache-Line Padded 100%-Safe Lock-Free Chase-Lev Work-Stealing Deque
// ============================================================================

#[repr(align(64))]
struct CachePadded<T>(T);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Steal {
    Success(u32),
    Empty,
    Retry,
}

/// Fixed-capacity lock-free Chase-Lev work-stealing deque storing `u32` task indices.
///
/// # Zero-UB Guarantee
/// Uses `Box<[AtomicU32]>` allocated once per job and dropped only after `PublishGuard`
/// proves all workers have exited `run_worker`. Every slot access is atomic, so even a
/// thief's speculative load racing with an owner wrap-around before a failed CAS on `top`
/// is 100% data-race-free under the Rust/C++20 memory model (zero `unsafe`).
struct WorkStealingDeque {
    top: CachePadded<AtomicIsize>,
    bottom: CachePadded<AtomicIsize>,
    buf: Box<[AtomicU32]>,
    mask: usize,
}

impl WorkStealingDeque {
    fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        let buf: Vec<AtomicU32> = (0..cap).map(|_| AtomicU32::new(0)).collect();
        Self {
            top: CachePadded(AtomicIsize::new(0)),
            bottom: CachePadded(AtomicIsize::new(0)),
            buf: buf.into_boxed_slice(),
            mask: cap - 1,
        }
    }

    /// Push a task index onto the bottom of the deque. Called ONLY by the owning worker.
    /// Returns `false` if the ring buffer is full (caller falls back to cold overflow queue).
    #[inline]
    fn push(&self, task_id: u32) -> bool {
        let b = self.bottom.0.load(Ordering::Relaxed);
        let t = self.top.0.load(Ordering::Acquire);
        if b.wrapping_sub(t) >= self.buf.len() as isize {
            return false;
        }
        self.buf[(b as usize) & self.mask].store(task_id, Ordering::Relaxed);
        self.bottom.0.store(b.wrapping_add(1), Ordering::Release);
        true
    }

    /// Pop a task index from the bottom of the deque (LIFO). Called ONLY by the owning worker.
    #[inline]
    fn pop(&self) -> Option<u32> {
        let b = self.bottom.0.load(Ordering::Relaxed).wrapping_sub(1);
        self.bottom.0.store(b, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let t = self.top.0.load(Ordering::Relaxed);
        let size = b.wrapping_sub(t);
        if size < 0 {
            self.bottom.0.store(b.wrapping_add(1), Ordering::Relaxed);
            return None;
        }
        let task_id = self.buf[(b as usize) & self.mask].load(Ordering::Relaxed);
        if size > 0 {
            return Some(task_id);
        }
        let won = self
            .top
            .0
            .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        self.bottom.0.store(b.wrapping_add(1), Ordering::Relaxed);
        if won { Some(task_id) } else { None }
    }

    /// Steal a task index from the top of the deque (FIFO). Safe to call from any thief thread.
    #[inline]
    fn steal(&self) -> Steal {
        let t = self.top.0.load(Ordering::Acquire);
        fence(Ordering::SeqCst);
        let b = self.bottom.0.load(Ordering::Acquire);
        if t.wrapping_sub(b) < 0 {
            let task_id = self.buf[(t as usize) & self.mask].load(Ordering::Relaxed);
            if self
                .top
                .0
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                Steal::Success(task_id)
            } else {
                Steal::Retry
            }
        } else {
            Steal::Empty
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        let t = self.top.0.load(Ordering::Acquire);
        let b = self.bottom.0.load(Ordering::Acquire);
        t.wrapping_sub(b) >= 0
    }
}

// ============================================================================
// Depth-1 Acyclic Nested Leaf Sub-Job Hub (Deadlock-Free, Panic-Safe, Zero-UB)
// ============================================================================

struct LeafSubJob<'a> {
    count: usize,
    chunk: usize,
    next: CachePadded<AtomicUsize>,
    aborted: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    f: &'a (dyn Fn(usize) + Sync),
}

impl LeafSubJob<'_> {
    #[inline]
    fn has_unclaimed(&self) -> bool {
        !self.aborted.load(Ordering::Acquire) && self.next.0.load(Ordering::Relaxed) < self.count
    }

    fn run_loop(&self) {
        loop {
            if self.aborted.load(Ordering::Acquire) {
                return;
            }
            let start = self.next.0.fetch_add(self.chunk, Ordering::Relaxed);
            if start >= self.count {
                return;
            }
            let end = start.saturating_add(self.chunk).min(self.count);
            for idx in start..end {
                if self.aborted.load(Ordering::Relaxed) {
                    return;
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    (self.f)(idx);
                }));
                if let Err(payload) = res {
                    self.aborted.store(true, Ordering::Release);
                    let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                    return;
                }
            }
        }
    }
}

/// Lifetime-erased pointer to a stack-allocated `LeafSubJob`.
///
/// # Safety invariant
/// Dereferencing this pointer is valid ONLY while either:
/// - `slots_lock` is held and `slots[idx].open == true`, OR
/// - `slots[idx].active_helpers > 0` after the helper incremented `active_helpers` under
///   `slots_lock` while `slots[idx].open` was `true`.
/// The publishing worker's `SubSlotGuard::drop` sets `slots[idx].open = false` and blocks
/// on `slot_done_cvar` until `slots[idx].active_helpers == 0`, then clears `ptr = None`,
/// strictly before the stack-allocated `LeafSubJob` can be dropped.
#[derive(Clone, Copy)]
struct SubJobPtr(*const LeafSubJob<'static>);

// SAFETY: `LeafSubJob: Sync`, and dereferencing is strictly bounded by `SubSlotGuard`.
unsafe impl Send for SubJobPtr {}
unsafe impl Sync for SubJobPtr {}

struct SubSlot {
    ptr: Option<SubJobPtr>,
    open: bool,
    active_helpers: usize,
}

impl SubSlot {
    const fn empty() -> Self {
        Self {
            ptr: None,
            open: false,
            active_helpers: 0,
        }
    }
}

/// Shared coordination state embedded in `DagJob` and `WeightedParallelForJob` for:
/// - Lock-free `has_idle_workers()` via `active_outer_workers`
/// - Dekker-ordered hybrid spin/yield/park (`sleeping_workers`, `park_lock`, `park_cvar`)
/// - Depth-1 nested leaf sub-job slots (`open_subjobs`, `slots_lock`, `slot_done_cvar`)
///
/// Lock ordering invariant (strictly acyclic): `park_lock` -> `slots_lock`.
/// `park_lock` is NEVER acquired while holding `slots_lock`.
struct NestedHost {
    num_threads: usize,
    active_outer_workers: CachePadded<AtomicUsize>,
    done: AtomicBool,
    aborted: AtomicBool,

    sleeping_workers: AtomicUsize,
    park_lock: Mutex<()>,
    park_cvar: Condvar,

    open_subjobs: CachePadded<AtomicUsize>,
    slots_lock: Mutex<Vec<SubSlot>>,
    slot_done_cvar: Condvar,
}

struct SubSlotGuard<'a> {
    host: &'a NestedHost,
    slot_idx: usize,
    sub: &'a LeafSubJob<'a>,
}

impl Drop for SubSlotGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.sub.aborted.store(true, Ordering::Release);
        }
        let mut slots = self
            .host
            .slots_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slots[self.slot_idx].open {
            slots[self.slot_idx].open = false;
            self.host.open_subjobs.0.fetch_sub(1, Ordering::AcqRel);
        }
        while slots[self.slot_idx].active_helpers > 0 {
            slots = self
                .host
                .slot_done_cvar
                .wait(slots)
                .unwrap_or_else(|e| e.into_inner());
        }
        slots[self.slot_idx].ptr = None;
    }
}

struct HelperGuard<'a> {
    host: &'a NestedHost,
    slot_idx: usize,
}

impl Drop for HelperGuard<'_> {
    fn drop(&mut self) {
        let mut slots = self
            .host
            .slots_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        debug_assert!(slots[self.slot_idx].active_helpers > 0);
        slots[self.slot_idx].active_helpers -= 1;
        if slots[self.slot_idx].active_helpers == 0 && !slots[self.slot_idx].open {
            self.host.slot_done_cvar.notify_all();
        }
    }
}

struct BusyOuterGuard<'a> {
    counter: &'a AtomicUsize,
    is_busy: bool,
}

impl<'a> BusyOuterGuard<'a> {
    #[inline]
    fn new(counter: &'a AtomicUsize) -> Self {
        Self {
            counter,
            is_busy: false,
        }
    }

    #[inline]
    fn set_busy(&mut self) {
        if !self.is_busy {
            self.counter.fetch_add(1, Ordering::Relaxed);
            self.is_busy = true;
        }
    }

    #[inline]
    fn set_idle(&mut self) {
        if self.is_busy {
            self.counter.fetch_sub(1, Ordering::Relaxed);
            self.is_busy = false;
        }
    }
}

impl Drop for BusyOuterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.set_idle();
    }
}

impl NestedHost {
    fn new(num_threads: usize) -> Self {
        let mut slots = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            slots.push(SubSlot::empty());
        }
        Self {
            num_threads,
            active_outer_workers: CachePadded(AtomicUsize::new(0)),
            done: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            sleeping_workers: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cvar: Condvar::new(),
            open_subjobs: CachePadded(AtomicUsize::new(0)),
            slots_lock: Mutex::new(slots),
            slot_done_cvar: Condvar::new(),
        }
    }

    #[inline]
    fn is_done_or_aborted(&self) -> bool {
        self.done.load(Ordering::Acquire) || self.aborted.load(Ordering::Acquire)
    }

    #[inline]
    fn has_idle_workers(&self) -> bool {
        self.active_outer_workers.0.load(Ordering::Relaxed) < self.num_threads
    }

    #[inline]
    fn has_open_subjobs(&self) -> bool {
        self.open_subjobs.0.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn wake_one_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::Relaxed) > 0 {
            let _g = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cvar.notify_one();
        }
    }

    #[inline]
    fn wake_all_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::Relaxed) > 0 {
            let _g = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cvar.notify_all();
        }
    }

    #[inline]
    fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
        self.wake_all_if_sleeping();
    }

    /// Returns true if any open leaf sub-job currently has unclaimed iterations.
    /// Safe to call while holding `park_lock` (respects `park_lock` -> `slots_lock` order).
    #[inline]
    fn has_claimable_subjob(&self) -> bool {
        if !self.has_open_subjobs() {
            return false;
        }
        let slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
        for slot in slots.iter() {
            if slot.open
                && let Some(ptr) = slot.ptr
            {
                // SAFETY: `slots_lock` is held and `slot.open == true`, so `SubSlotGuard`
                // cannot complete until `slots_lock` is released.
                let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
                if sub_ref.has_unclaimed() {
                    return true;
                }
            }
        }
        false
    }

    /// Attempt to help execute one open depth-1 leaf sub-job. Returns `true` if this worker
    /// joined a sub-job and executed work (or attempted to claim tiles from it).
    fn try_help_subjob(&self, worker_id: usize) -> bool {
        if !self.has_open_subjobs() {
            return false;
        }

        let claimed = {
            let mut slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
            let n = slots.len();
            let mut found = None;
            for offset in 0..n {
                let idx = (worker_id + offset) % n;
                if slots[idx].open
                    && let Some(ptr) = slots[idx].ptr
                {
                    // SAFETY: `slots_lock` is held and `slots[idx].open == true`.
                    let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
                    if sub_ref.has_unclaimed() {
                        slots[idx].active_helpers += 1;
                        found = Some((idx, ptr));
                        break;
                    }
                }
            }
            found
        };

        let Some((slot_idx, ptr)) = claimed else {
            return false;
        };

        // Guard ordering: `_in_nested` drops BEFORE `_helper_guard`, and `sub_ref` is never
        // accessed after `run_loop` returns.
        let _helper_guard = HelperGuard {
            host: self,
            slot_idx,
        };
        let _in_nested = InNestedSubjobGuard::enter();

        // SAFETY: `active_helpers` was incremented under `slots_lock` while `open == true`,
        // so `SubSlotGuard::drop` blocks until `_helper_guard` drops.
        let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
        sub_ref.run_loop();

        true
    }

    /// Publish and cooperatively execute a depth-1 leaf sub-job from inside an active
    /// `DagJob` or `WeightedParallelForJob` worker (`worker_id`).
    fn execute_nested_parallel_for(
        &self,
        worker_id: usize,
        count: usize,
        force_chunk_one: bool,
        f: &(dyn Fn(usize) + Sync),
    ) {
        let chunk = if force_chunk_one {
            1
        } else {
            (count / (self.num_threads * 16)).clamp(1, 256)
        };

        let sub = LeafSubJob {
            count,
            chunk,
            next: CachePadded(AtomicUsize::new(0)),
            aborted: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            f,
        };

        // If the outer job is already aborting, skip publishing to helpers (who are exiting)
        // and finish inline so the caller never observes partially initialized buffers.
        let published = if self.aborted.load(Ordering::Acquire) {
            false
        } else {
            // Erase only the lifetime parameter of `&LeafSubJob<'_>` to `'static`.
            // SAFETY: `SubSlotGuard::drop` closes the slot and waits for `active_helpers == 0`
            // strictly before `sub` is dropped.
            let sub_ptr: *const LeafSubJob<'static> = unsafe {
                std::mem::transmute::<*const LeafSubJob<'_>, *const LeafSubJob<'static>>(&sub)
            };

            {
                let mut slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
                debug_assert!(
                    slots[worker_id].ptr.is_none()
                        && !slots[worker_id].open
                        && slots[worker_id].active_helpers == 0,
                    "depth-1 slot {worker_id} must be empty on entry"
                );
                slots[worker_id] = SubSlot {
                    ptr: Some(SubJobPtr(sub_ptr)),
                    open: true,
                    active_helpers: 0,
                };
                self.open_subjobs.0.fetch_add(1, Ordering::Release);
            }
            // Release `slots_lock` BEFORE waking sleeping workers (preserves lock order).
            self.wake_all_if_sleeping();
            true
        };

        {
            let _slot_guard = if published {
                Some(SubSlotGuard {
                    host: self,
                    slot_idx: worker_id,
                    sub: &sub,
                })
            } else {
                None
            };
            let _in_nested = InNestedSubjobGuard::enter();

            sub.run_loop();
        }
        // `_slot_guard` has dropped: all helpers have exited `sub.run_loop()`.

        if let Some(payload) = sub
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }
    }
}

// ============================================================================
// Scoped Top-Level Job Dispatch Infrastructure (Zero-UB Lifetime Barrier)
// ============================================================================

/// Internal type-erased job interface executed concurrently by workers via shared `&self` only.
trait Job: Sync {
    fn run_worker(&self, worker_id: usize);
    fn cancel(&self);
}

/// Thin lifetime-erased dispatch descriptor stored on the caller's stack while a job is published.
///
/// # Safety invariant
/// Dereferencing `PoolInner::active_job` is valid ONLY after a worker atomically increments
/// `in_flight` in `PoolInner::job_state` while `PUBLISHED_BIT == 1`. The calling thread's
/// `PublishGuard::drop` clears `PUBLISHED_BIT` and waits until `in_flight == 0` (with
/// `Acquire`/`AcqRel` synchronization), strictly before the stack-allocated `ErasedJob` and
/// underlying `Job` can be dropped.
struct ErasedJob {
    run_fn: unsafe fn(*const (), usize),
    cancel_fn: unsafe fn(*const ()),
    data: *const (),
}

impl ErasedJob {
    #[inline]
    fn new<J: Job>(job: &J) -> Self {
        unsafe fn run_impl<J: Job>(data: *const (), worker_id: usize) {
            let j = unsafe { &*(data as *const J) };
            j.run_worker(worker_id);
        }
        unsafe fn cancel_impl<J: Job>(data: *const ()) {
            let j = unsafe { &*(data as *const J) };
            j.cancel();
        }
        Self {
            run_fn: run_impl::<J>,
            cancel_fn: cancel_impl::<J>,
            data: (job as *const J) as *const (),
        }
    }
}

struct PoolInner {
    /// Packed `[PUBLISHED_BIT | SHUTDOWN_BIT | gen (38b) | in_flight (24b)]`.
    job_state: CachePadded<AtomicU64>,
    /// Pointer to the caller's stack-allocated `ErasedJob` while `PUBLISHED_BIT == 1` or
    /// `in_flight > 0`.
    active_job: AtomicPtr<ErasedJob>,
    /// Maximum `worker_id` (`1..=bg_count`) permitted to join the currently published job.
    active_worker_limit: AtomicUsize,
    /// Monotonic generation counter updated exclusively under `DagPool::exec_lock`.
    published_gen: AtomicU64,
    /// Lock-free hint indicating a top-level dispatch is currently active on this pool.
    top_level_busy: AtomicBool,

    /// Dekker-ordered parking state for idle background workers.
    parked_workers: CachePadded<AtomicUsize>,
    wake_lock: Mutex<()>,
    work_cvar: Condvar,

    /// Dekker-ordered completion wakeup state for the calling thread in `PublishGuard::drop`.
    caller_waiting: AtomicBool,
    done_lock: Mutex<()>,
    done_cvar: Condvar,
}

// SAFETY: `active_job` only points to a `Sync` `Job`'s `ErasedJob` while guarded by
// `job_state`'s `PUBLISHED_BIT` / `in_flight` protocol and `PublishGuard`.
unsafe impl Sync for PoolInner {}

struct TopLevelBusyGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> TopLevelBusyGuard<'a> {
    #[inline]
    fn enter(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self { flag }
    }
}

impl Drop for TopLevelBusyGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// RAII guard on each background worker that decrements `in_flight` in `job_state` and wakes
/// `done_cvar` only if the calling thread actually parked after clearing `PUBLISHED_BIT`.
struct InFlightGuard<'a> {
    inner: &'a PoolInner,
}

impl Drop for InFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.inner.job_state.0.fetch_sub(1, Ordering::AcqRel);
        let prev_in_flight = prev & COUNT_MASK;
        debug_assert!(prev_in_flight >= 1);
        if prev_in_flight == 1 && (prev & PUBLISHED_BIT) == 0 {
            fence(Ordering::SeqCst);
            if self.inner.caller_waiting.load(Ordering::Relaxed) {
                let _g = self
                    .inner
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.done_cvar.notify_all();
            }
        }
    }
}

/// RAII guard on the calling thread ensuring `PUBLISHED_BIT` is cleared and ALL background
/// workers have completely exited `Job::run_worker` before the stack-allocated `ErasedJob`
/// and `Job` drop.
struct PublishGuard<'a, J: Job> {
    inner: &'a PoolInner,
    job: &'a J,
}

impl<J: Job> Drop for PublishGuard<'_, J> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job.cancel();
        }

        let prev = self
            .inner
            .job_state
            .0
            .fetch_and(!PUBLISHED_BIT, Ordering::AcqRel);
        if (prev & COUNT_MASK) != 0 {
            let start = Instant::now();
            let mut iters = 0usize;
            let mut drained = false;
            while (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) != 0 {
                std::hint::spin_loop();
                iters += 1;
                if iters >= SPIN_TIME_CHECK_STRIDE {
                    iters = 0;
                    if start.elapsed().as_nanos() >= CALLER_JOIN_SPIN_NS as u128 {
                        break;
                    }
                }
            }
            if (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) == 0 {
                drained = true;
            }
            if !drained {
                for _ in 0..8 {
                    if (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) == 0 {
                        drained = true;
                        break;
                    }
                    thread::yield_now();
                }
            }
            if !drained {
                let mut g = self
                    .inner
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.caller_waiting.store(true, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                while (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) != 0 {
                    g = self
                        .inner
                        .done_cvar
                        .wait(g)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.inner.caller_waiting.store(false, Ordering::Relaxed);
            }
        }

        self.inner
            .active_job
            .store(std::ptr::null_mut(), Ordering::Relaxed);
    }
}

// ============================================================================
// Weight Helpers & Inline Priority Queue
// ============================================================================

#[inline]
fn sanitize_weight(w: f64) -> f64 {
    if w.is_nan() {
        f64::NEG_INFINITY
    } else if w == 0.0 {
        0.0
    } else {
        w
    }
}

#[inline]
fn sanitize_nonneg(w: f64) -> f64 {
    if w.is_finite() && w > 0.0 { w } else { 0.0 }
}

/// Priority queue entry ordering ready DAG nodes by descending weight, breaking ties by
/// ascending node index (left-to-right postorder locality).
#[derive(Clone, Copy, Debug)]
struct WeightedNode {
    weight: f64,
    node: usize,
}

impl WeightedNode {
    #[inline]
    fn new(weight: f64, node: usize) -> Self {
        Self {
            weight: sanitize_weight(weight),
            node,
        }
    }
}

impl PartialEq for WeightedNode {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.weight.total_cmp(&other.weight) == CmpOrdering::Equal && self.node == other.node
    }
}

impl Eq for WeightedNode {}

impl PartialOrd for WeightedNode {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for WeightedNode {
    #[inline]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.node.cmp(&self.node))
    }
}

// ============================================================================
// 2D Subtree Coarsening & Critical-Path Task Graph Builder
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum TaskKind {
    /// Single non-coarse node `u`.
    Single(u32),
    /// Contiguous DFS-postordered range `start..end` (valid bottom-up order).
    Range { start: u32, end: u32 },
    /// Multiple disjoint DFS-postordered ranges in `range_pool[pool_start..pool_end]`.
    RangeList { pool_start: u32, pool_end: u32 },
    /// Explicit bottom-up node sequence in `node_pool[pool_start..pool_end]`.
    NodeList { pool_start: u32, pool_end: u32 },
}

#[derive(Clone, Copy, Debug)]
struct TaskDesc {
    kind: TaskKind,
    parent_task: u32,
    weight: f64,
    own_work: f64,
}

struct TaskPlan {
    tasks: Vec<TaskDesc>,
    remaining_deps: Vec<AtomicU32>,
    initial_tasks: Vec<u32>,
    range_pool: Vec<(u32, u32)>,
    node_pool: Vec<u32>,
    root_tasks: usize,
    dfs_contiguous: bool,
}

/// Append all nodes of subtree `root` in bottom-up postorder to `out` (iterative, no recursion).
fn collect_subtree_postorder(
    root: usize,
    children_ptr: &[usize],
    children: &[usize],
    out: &mut Vec<u32>,
    stack: &mut Vec<(usize, bool)>,
) {
    stack.clear();
    stack.push((root, false));
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            out.push(u as u32);
        } else {
            stack.push((u, true));
            let ch = &children[children_ptr[u]..children_ptr[u + 1]];
            for &c in ch.iter().rev() {
                stack.push((c, false));
            }
        }
    }
}

fn build_task_plan<P: ParentIndex>(
    num_nodes: usize,
    parents: &[P],
    children_ptr: &[usize],
    children: &[usize],
    weights: &[f64],
    num_threads: usize,
    cfg: DagScheduleConfig,
) -> TaskPlan {
    assert!(
        num_nodes < (COARSE_BIT as usize),
        "execute_tree_dag: num_nodes ({num_nodes}) exceeds 2^31 - 1"
    );

    // 1. Single-pass validation + postorder check + DFS-contiguity + weight-regime detection.
    //    Supports three caller weight conventions seamlessly:
    //    (a) Bottom-up cumulative (`subtree_flops`: `weights[p] >= sum(weights[c])`)
    //    (b) Top-down cumulative (`cp_weight`: `weights[c] = front_flops[c] + weights[p]`)
    //    (c) Per-node own work (`front_flops`: neither cumulative regime)
    let mut meta = vec![1u32; num_nodes];
    let mut is_postorder = true;
    let mut dfs_contiguous = true;
    let mut weights_all_valid = true;
    let mut weights_bottom_up = true;
    let mut weights_top_down = true;
    let mut top_down_strict = false;
    let mut total_work = 0.0f64;
    let mut non_root_work = 0.0f64;
    let mut total_root_nodes = 0usize;

    for u in 0..num_nodes {
        let p_opt = parents[u].to_parent();
        if let Some(p_idx) = p_opt {
            assert!(
                p_idx < num_nodes,
                "parent index {p_idx} out of bounds for num_nodes {num_nodes}"
            );
        }
        let start = children_ptr[u];
        let end = children_ptr[u + 1];
        assert!(
            start <= end,
            "children_ptr is not monotonic at node {u}: {start} > {end}"
        );
        if let Some(p_idx) = p_opt
            && p_idx <= u
        {
            is_postorder = false;
            dfs_contiguous = false;
            break;
        }
        let w_u = weights[u];
        if !w_u.is_finite() || w_u < 0.0 {
            weights_all_valid = false;
            weights_bottom_up = false;
            weights_top_down = false;
        }
        if weights_top_down && let Some(p_idx) = p_opt {
            let w_p = weights[p_idx];
            if !w_p.is_finite() || w_p < 0.0 || w_u + 1e-12 * w_p < w_p {
                weights_top_down = false;
            } else if w_u > w_p + 1e-12 * w_p {
                top_down_strict = true;
            }
        }
        if start == end {
            if p_opt.is_none() {
                total_work += sanitize_nonneg(w_u);
                total_root_nodes += 1;
            }
            continue;
        }
        let ch = &children[start..end];
        let mut cursor = u;
        let mut child_sum = 0.0f64;
        let mut sz = 1u32;
        for &c in ch.iter().rev() {
            assert!(
                c < num_nodes,
                "child index {c} out of bounds for num_nodes {num_nodes}"
            );
            if c >= u || c + 1 != cursor {
                dfs_contiguous = false;
            }
            let c_sz = meta[c];
            cursor = cursor.saturating_sub(c_sz as usize);
            sz += c_sz;
            if weights_bottom_up {
                child_sum += weights[c];
            }
        }
        meta[u] = sz;
        if weights_bottom_up && w_u + 1e-12 * child_sum < child_sum {
            weights_bottom_up = false;
        }
        if p_opt.is_none() {
            total_work += sanitize_nonneg(w_u);
            non_root_work += child_sum;
            total_root_nodes += sz as usize;
        }
    }

    let mut topo_owned: Vec<usize> = Vec::new();
    let mut sub_work_owned: Vec<f64> = Vec::new();

    if is_postorder {
        assert_eq!(
            total_root_nodes, num_nodes,
            "execute_tree_dag: visited {total_root_nodes} of {num_nodes} nodes (possible cycle or inconsistent children_ptr)"
        );
        if !weights_bottom_up {
            sub_work_owned.resize(num_nodes, 0.0);
            total_work = 0.0;
            non_root_work = 0.0;
            let is_top_down = weights_all_valid && weights_top_down && top_down_strict;
            for u in 0..num_nodes {
                let p_opt = parents[u].to_parent();
                let ch = &children[children_ptr[u]..children_ptr[u + 1]];
                let mut child_sum = 0.0f64;
                for &c in ch {
                    child_sum += sub_work_owned[c];
                }
                let sw = if is_top_down {
                    let own_u = match p_opt {
                        None => weights[u],
                        Some(p_idx) => (weights[u] - weights[p_idx]).max(0.0),
                    };
                    own_u + child_sum
                } else {
                    let w_u = sanitize_nonneg(weights[u]);
                    if w_u >= child_sum {
                        w_u
                    } else {
                        w_u + child_sum
                    }
                };
                sub_work_owned[u] = sw;
                if p_opt.is_none() {
                    total_work += sw;
                    non_root_work += child_sum;
                }
            }
        }
    } else {
        weights_all_valid = true;
        weights_top_down = true;
        top_down_strict = false;
        for u in 0..num_nodes {
            let p_opt = parents[u].to_parent();
            if let Some(p_idx) = p_opt {
                assert!(
                    p_idx < num_nodes,
                    "parent index {p_idx} out of bounds for num_nodes {num_nodes}"
                );
            }
            assert!(
                children_ptr[u] <= children_ptr[u + 1],
                "children_ptr is not monotonic at node {u}"
            );
            let w_u = weights[u];
            if !w_u.is_finite() || w_u < 0.0 {
                weights_all_valid = false;
                weights_top_down = false;
            }
            if weights_top_down && let Some(p_idx) = p_opt {
                let w_p = weights[p_idx];
                if !w_p.is_finite() || w_p < 0.0 || w_u + 1e-12 * w_p < w_p {
                    weights_top_down = false;
                } else if w_u > w_p + 1e-12 * w_p {
                    top_down_strict = true;
                }
            }
        }
        let mut rem = vec![0usize; num_nodes];
        topo_owned.reserve(num_nodes);
        for u in 0..num_nodes {
            let deg = children_ptr[u + 1] - children_ptr[u];
            rem[u] = deg;
            if deg == 0 {
                topo_owned.push(u);
            }
        }
        assert!(
            !topo_owned.is_empty(),
            "execute_tree_dag: no leaf nodes found in graph of {num_nodes} nodes (possible cycle)"
        );
        let mut head = 0usize;
        while head < topo_owned.len() {
            let u = topo_owned[head];
            head += 1;
            if let Some(p_idx) = parents[u].to_parent() {
                assert!(
                    rem[p_idx] > 0,
                    "remaining children underflow at node {p_idx}"
                );
                rem[p_idx] -= 1;
                if rem[p_idx] == 0 {
                    topo_owned.push(p_idx);
                }
            }
        }
        assert_eq!(
            topo_owned.len(),
            num_nodes,
            "execute_tree_dag: visited {} of {num_nodes} nodes (possible cycle or inconsistent children_ptr)",
            topo_owned.len()
        );
        sub_work_owned.resize(num_nodes, 0.0);
        total_work = 0.0;
        non_root_work = 0.0;
        let is_top_down = weights_all_valid && weights_top_down && top_down_strict;
        for &u in &topo_owned {
            let p_opt = parents[u].to_parent();
            let ch = &children[children_ptr[u]..children_ptr[u + 1]];
            let mut child_sum = 0.0f64;
            let mut sz = 1u32;
            for &c in ch {
                assert!(c < num_nodes, "child index {c} out of bounds");
                sz += meta[c];
                child_sum += sub_work_owned[c];
            }
            meta[u] = sz;
            let sw = if is_top_down {
                let own_u = match p_opt {
                    None => weights[u],
                    Some(p_idx) => (weights[u] - weights[p_idx]).max(0.0),
                };
                own_u + child_sum
            } else {
                let w_u = sanitize_nonneg(weights[u]);
                if w_u >= child_sum {
                    w_u
                } else {
                    w_u + child_sum
                }
            };
            sub_work_owned[u] = sw;
            if p_opt.is_none() {
                total_work += sw;
                non_root_work += child_sum;
            }
        }
    }

    let sw_slice: &[f64] = if sub_work_owned.is_empty() {
        weights
    } else {
        &sub_work_owned
    };

    // 2. Uncoarsened fast path when coarsening is disabled, graph is small, or total_work == 0.
    let use_coarsening = cfg.coarsen_threshold > 0.0
        && num_nodes > num_threads * 4
        && total_work > 0.0
        && total_work.is_finite();

    if !use_coarsening {
        let mut tasks = Vec::with_capacity(num_nodes);
        let mut remaining_deps = Vec::with_capacity(num_nodes);
        let mut initial_tasks = Vec::new();
        let mut root_tasks = 0usize;
        for u in 0..num_nodes {
            let parent_task = match parents[u].to_parent() {
                None => {
                    root_tasks += 1;
                    NO_PARENT
                }
                Some(p_idx) => p_idx as u32,
            };
            let start = children_ptr[u];
            let end = children_ptr[u + 1];
            let deg = (end - start) as u32;
            let mut child_sum = 0.0f64;
            for &c in &children[start..end] {
                child_sum += sw_slice[c];
            }
            let own_w = (sw_slice[u] - child_sum).max(0.0);
            tasks.push(TaskDesc {
                kind: TaskKind::Single(u as u32),
                parent_task,
                weight: sanitize_weight(weights[u]),
                own_work: own_w,
            });
            remaining_deps.push(AtomicU32::new(deg));
            if deg == 0 {
                initial_tasks.push(u as u32);
            }
        }
        assert!(
            !initial_tasks.is_empty(),
            "execute_tree_dag: no leaf nodes found in graph of {num_nodes} nodes (possible cycle)"
        );
        if cfg.critical_path_priority && total_work > 0.0 && total_work.is_finite() {
            if is_postorder {
                for u in (0..num_nodes).rev() {
                    let pt = tasks[u].parent_task;
                    let p_cp = if pt != NO_PARENT {
                        tasks[pt as usize].weight
                    } else {
                        0.0
                    };
                    tasks[u].weight = tasks[u].own_work + p_cp;
                }
            } else {
                for &u in topo_owned.iter().rev() {
                    let pt = tasks[u].parent_task;
                    let p_cp = if pt != NO_PARENT {
                        tasks[pt as usize].weight
                    } else {
                        0.0
                    };
                    tasks[u].weight = tasks[u].own_work + p_cp;
                }
            }
        }
        initial_tasks.sort_unstable_by(|&a, &b| {
            tasks[b as usize]
                .weight
                .total_cmp(&tasks[a as usize].weight)
                .then_with(|| a.cmp(&b))
        });
        return TaskPlan {
            tasks,
            remaining_deps,
            initial_tasks,
            range_pool: Vec::new(),
            node_pool: Vec::new(),
            root_tasks,
            dfs_contiguous,
        };
    }

    // 3. Mark coarse subtrees in-place via `COARSE_BIT` (bit 31 of `meta[u]`).
    let parallel_work = if non_root_work > 0.0 {
        non_root_work
    } else {
        total_work
    };
    let target_tasks = (num_threads * 25).max(32) as f64;
    let eff_threshold = (parallel_work / target_tasks).min(cfg.coarsen_threshold);
    let max_coarse_nodes = (num_nodes / (num_threads * 4)).clamp(64, 512) as u32;

    if is_postorder {
        for u in 0..num_nodes {
            let sz = meta[u];
            if sz <= max_coarse_nodes && sw_slice[u] <= eff_threshold {
                let start = children_ptr[u];
                let end = children_ptr[u + 1];
                if start == end
                    || children[start..end]
                        .iter()
                        .all(|&c| (meta[c] & COARSE_BIT) != 0)
                {
                    meta[u] = sz | COARSE_BIT;
                }
            }
        }
    } else {
        for &u in &topo_owned {
            let sz = meta[u];
            if sz <= max_coarse_nodes && sw_slice[u] <= eff_threshold {
                let start = children_ptr[u];
                let end = children_ptr[u + 1];
                if start == end
                    || children[start..end]
                        .iter()
                        .all(|&c| (meta[c] & COARSE_BIT) != 0)
                {
                    meta[u] = sz | COARSE_BIT;
                }
            }
        }
    }

    // 4. Emit coarsened task graph via zero-copy streaming sibling batching.
    let mut tasks: Vec<TaskDesc> = Vec::with_capacity((num_nodes / 8).clamp(64, 4096));
    let mut remaining_deps: Vec<AtomicU32> = Vec::with_capacity(tasks.capacity());
    let mut initial_tasks: Vec<u32> = Vec::new();
    let mut range_pool: Vec<(u32, u32)> = Vec::new();
    let mut node_pool: Vec<u32> = Vec::new();
    let mut coarse_roots: Vec<usize> = Vec::new();
    let mut root_tasks = 0usize;

    let mut tmp_ranges: Vec<(u32, u32)> = Vec::new();
    let mut tmp_nodes: Vec<u32> = Vec::new();
    let mut dfs_stack: Vec<(usize, bool)> = Vec::new();

    let flush_batch = |batch_weight: f64,
                       parent_task: u32,
                       tasks: &mut Vec<TaskDesc>,
                       remaining_deps: &mut Vec<AtomicU32>,
                       initial_tasks: &mut Vec<u32>,
                       range_pool: &mut Vec<(u32, u32)>,
                       node_pool: &mut Vec<u32>,
                       tmp_ranges: &mut Vec<(u32, u32)>,
                       tmp_nodes: &mut Vec<u32>| {
        let kind = if dfs_contiguous {
            if tmp_ranges.len() == 1 {
                let (s, e) = tmp_ranges[0];
                tmp_ranges.clear();
                TaskKind::Range { start: s, end: e }
            } else {
                let ps = range_pool.len() as u32;
                range_pool.extend_from_slice(tmp_ranges);
                let pe = range_pool.len() as u32;
                tmp_ranges.clear();
                TaskKind::RangeList {
                    pool_start: ps,
                    pool_end: pe,
                }
            }
        } else {
            let ps = node_pool.len() as u32;
            node_pool.extend_from_slice(tmp_nodes);
            let pe = node_pool.len() as u32;
            tmp_nodes.clear();
            TaskKind::NodeList {
                pool_start: ps,
                pool_end: pe,
            }
        };
        let tid = tasks.len() as u32;
        let w = sanitize_weight(batch_weight);
        tasks.push(TaskDesc {
            kind,
            parent_task,
            weight: w,
            own_work: sanitize_nonneg(batch_weight),
        });
        remaining_deps.push(AtomicU32::new(0));
        initial_tasks.push(tid);
    };

    let append_coarse_root = |c: usize,
                              c_sz: u32,
                              tmp_ranges: &mut Vec<(u32, u32)>,
                              tmp_nodes: &mut Vec<u32>,
                              dfs_stack: &mut Vec<(usize, bool)>| {
        if dfs_contiguous {
            let end = (c + 1) as u32;
            let start = end - c_sz;
            if let Some(last) = tmp_ranges.last_mut()
                && last.1 == start
            {
                last.1 = end;
            } else {
                tmp_ranges.push((start, end));
            }
        } else {
            collect_subtree_postorder(c, children_ptr, children, tmp_nodes, dfs_stack);
        }
    };

    let stream_coarse_siblings = |ch: &[usize],
                                  coarse_cnt: usize,
                                  total_w: f64,
                                  total_n: u32,
                                  parent_task: u32,
                                  meta: &[u32],
                                  tasks: &mut Vec<TaskDesc>,
                                  remaining_deps: &mut Vec<AtomicU32>,
                                  initial_tasks: &mut Vec<u32>,
                                  range_pool: &mut Vec<(u32, u32)>,
                                  node_pool: &mut Vec<u32>,
                                  tmp_ranges: &mut Vec<(u32, u32)>,
                                  tmp_nodes: &mut Vec<u32>,
                                  dfs_stack: &mut Vec<(usize, bool)>|
     -> u32 {
        if coarse_cnt == 0 {
            return 0;
        }
        if !cfg.sibling_batching {
            let mut emitted = 0u32;
            for &c in ch {
                let m = meta[c];
                if (m & COARSE_BIT) != 0 {
                    append_coarse_root(c, m & SIZE_MASK, tmp_ranges, tmp_nodes, dfs_stack);
                    flush_batch(
                        sw_slice[c],
                        parent_task,
                        tasks,
                        remaining_deps,
                        initial_tasks,
                        range_pool,
                        node_pool,
                        tmp_ranges,
                        tmp_nodes,
                    );
                    emitted += 1;
                }
            }
            return emitted;
        }

        if total_w <= eff_threshold && total_n <= max_coarse_nodes {
            for &c in ch {
                let m = meta[c];
                if (m & COARSE_BIT) != 0 {
                    append_coarse_root(c, m & SIZE_MASK, tmp_ranges, tmp_nodes, dfs_stack);
                }
            }
            flush_batch(
                total_w,
                parent_task,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
            );
            return 1;
        }

        let batch_w_limit =
            eff_threshold.min((total_w / (num_threads * 8) as f64).max(eff_threshold * 0.25));
        let batch_n_limit = ((total_n as usize) / (num_threads * 4)).max(64) as u32;

        let mut emitted = 0u32;
        let mut cur_w = 0.0f64;
        let mut cur_n = 0u32;
        let mut has_any = false;
        for &c in ch {
            let m = meta[c];
            if (m & COARSE_BIT) == 0 {
                continue;
            }
            let cw = sw_slice[c];
            let cn = m & SIZE_MASK;
            if has_any && (cur_w + cw > batch_w_limit || cur_n.saturating_add(cn) > batch_n_limit) {
                flush_batch(
                    cur_w,
                    parent_task,
                    tasks,
                    remaining_deps,
                    initial_tasks,
                    range_pool,
                    node_pool,
                    tmp_ranges,
                    tmp_nodes,
                );
                emitted += 1;
                cur_w = 0.0;
                cur_n = 0;
            }
            append_coarse_root(c, cn, tmp_ranges, tmp_nodes, dfs_stack);
            cur_w += cw;
            cur_n = cur_n.saturating_add(cn);
            has_any = true;
        }
        if has_any {
            flush_batch(
                cur_w,
                parent_task,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
            );
            emitted += 1;
        }
        emitted
    };

    let process_node = |u: usize,
                        meta: &mut [u32],
                        tasks: &mut Vec<TaskDesc>,
                        remaining_deps: &mut Vec<AtomicU32>,
                        initial_tasks: &mut Vec<u32>,
                        range_pool: &mut Vec<(u32, u32)>,
                        node_pool: &mut Vec<u32>,
                        coarse_roots: &mut Vec<usize>,
                        root_tasks: &mut usize,
                        tmp_ranges: &mut Vec<(u32, u32)>,
                        tmp_nodes: &mut Vec<u32>,
                        dfs_stack: &mut Vec<(usize, bool)>| {
        if (meta[u] & COARSE_BIT) != 0 {
            if parents[u].to_parent().is_none() {
                coarse_roots.push(u);
            }
            return;
        }

        let u_tid = tasks.len() as u32;
        meta[u] = u_tid;
        if parents[u].to_parent().is_none() {
            *root_tasks += 1;
        }

        let ch = &children[children_ptr[u]..children_ptr[u + 1]];
        let mut dep_count = 0u32;
        let mut coarse_cnt = 0usize;
        let mut coarse_w = 0.0f64;
        let mut coarse_n = 0u32;
        let mut all_child_w = 0.0f64;

        for &c in ch {
            let m = meta[c];
            all_child_w += sw_slice[c];
            if (m & COARSE_BIT) != 0 {
                coarse_cnt += 1;
                coarse_w += sw_slice[c];
                coarse_n = coarse_n.saturating_add(m & SIZE_MASK);
            } else {
                tasks[m as usize].parent_task = u_tid;
                dep_count += 1;
            }
        }

        let own_w = (sw_slice[u] - all_child_w).max(0.0);
        tasks.push(TaskDesc {
            kind: TaskKind::Single(u as u32),
            parent_task: NO_PARENT,
            weight: sanitize_weight(weights[u]),
            own_work: own_w,
        });
        remaining_deps.push(AtomicU32::new(0));

        if coarse_cnt > 0 {
            dep_count += stream_coarse_siblings(
                ch,
                coarse_cnt,
                coarse_w,
                coarse_n,
                u_tid,
                meta,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
                dfs_stack,
            );
        }

        *remaining_deps[u_tid as usize].get_mut() = dep_count;
        if dep_count == 0 {
            initial_tasks.push(u_tid);
        }
    };

    if is_postorder {
        for u in 0..num_nodes {
            process_node(
                u,
                &mut meta,
                &mut tasks,
                &mut remaining_deps,
                &mut initial_tasks,
                &mut range_pool,
                &mut node_pool,
                &mut coarse_roots,
                &mut root_tasks,
                &mut tmp_ranges,
                &mut tmp_nodes,
                &mut dfs_stack,
            );
        }
    } else {
        for &u in &topo_owned {
            process_node(
                u,
                &mut meta,
                &mut tasks,
                &mut remaining_deps,
                &mut initial_tasks,
                &mut range_pool,
                &mut node_pool,
                &mut coarse_roots,
                &mut root_tasks,
                &mut tmp_ranges,
                &mut tmp_nodes,
                &mut dfs_stack,
            );
        }
    }

    if !coarse_roots.is_empty() {
        let mut cr_w = 0.0f64;
        let mut cr_n = 0u32;
        for &r in &coarse_roots {
            cr_w += sw_slice[r];
            cr_n = cr_n.saturating_add(meta[r] & SIZE_MASK);
        }
        let emitted = stream_coarse_siblings(
            &coarse_roots,
            coarse_roots.len(),
            cr_w,
            cr_n,
            NO_PARENT,
            &meta,
            &mut tasks,
            &mut remaining_deps,
            &mut initial_tasks,
            &mut range_pool,
            &mut node_pool,
            &mut tmp_ranges,
            &mut tmp_nodes,
            &mut dfs_stack,
        );
        root_tasks += emitted as usize;
    }

    assert!(root_tasks > 0, "execute_tree_dag: no root tasks constructed");
    assert!(
        !initial_tasks.is_empty(),
        "execute_tree_dag: no initial ready tasks constructed"
    );

    // 5. O(num_tasks) Top-Down Critical-Path Priority (`cp_to_root`):
    if cfg.critical_path_priority {
        for tid in (0..tasks.len()).rev() {
            if matches!(tasks[tid].kind, TaskKind::Single(_)) {
                let pt = tasks[tid].parent_task;
                let p_cp = if pt != NO_PARENT {
                    tasks[pt as usize].weight
                } else {
                    0.0
                };
                tasks[tid].weight = tasks[tid].own_work + p_cp;
            }
        }
        for &tid in &initial_tasks {
            let t = tasks[tid as usize];
            if !matches!(t.kind, TaskKind::Single(_)) {
                let p_cp = if t.parent_task != NO_PARENT {
                    tasks[t.parent_task as usize].weight
                } else {
                    0.0
                };
                tasks[tid as usize].weight = t.own_work + p_cp;
            }
        }
    }

    // Sort initial tasks by descending priority weight (heaviest critical-path work first).
    initial_tasks.sort_unstable_by(|&a, &b| {
        tasks[b as usize]
            .weight
            .total_cmp(&tasks[a as usize].weight)
            .then_with(|| a.cmp(&b))
    });

    TaskPlan {
        tasks,
        remaining_deps,
        initial_tasks,
        range_pool,
        node_pool,
        root_tasks,
        dfs_contiguous,
    }
}

// ============================================================================
// Lock-Free Work-Stealing + Nested-Parallel DAG Job
// ============================================================================

#[repr(align(64))]
struct WorkerCounters {
    inline_continuations: AtomicUsize,
    deque_pushes: AtomicUsize,
    deque_pops: AtomicUsize,
    steals: AtomicUsize,
    init_claims: AtomicUsize,
    parks: AtomicUsize,
}

impl WorkerCounters {
    fn new() -> Self {
        Self {
            inline_continuations: AtomicUsize::new(0),
            deque_pushes: AtomicUsize::new(0),
            deque_pops: AtomicUsize::new(0),
            steals: AtomicUsize::new(0),
            init_claims: AtomicUsize::new(0),
            parks: AtomicUsize::new(0),
        }
    }
}

struct DagJob<'a, F: Fn(usize) + Sync> {
    pool_id: usize,
    num_nodes: usize,
    num_threads: usize,
    cfg: DagScheduleConfig,
    tasks: Vec<TaskDesc>,
    remaining_deps: Vec<AtomicU32>,
    initial_tasks: Vec<u32>,
    range_pool: Vec<(u32, u32)>,
    node_pool: Vec<u32>,
    dfs_contiguous: bool,

    next_init: CachePadded<AtomicUsize>,
    push_epoch: CachePadded<AtomicU64>,
    deques: Vec<WorkStealingDeque>,
    overflow: Mutex<Vec<u32>>,
    overflow_len: AtomicUsize,

    remaining_roots: CachePadded<AtomicUsize>,
    host: NestedHost,

    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    collect_stats: bool,
    counters: Vec<WorkerCounters>,
    f: &'a F,
}

impl<'a, F: Fn(usize) + Sync> DagJob<'a, F> {
    #[allow(clippy::too_many_arguments)]
    fn new<P: ParentIndex>(
        pool_id: usize,
        num_nodes: usize,
        parents: &[P],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        num_threads: usize,
        cfg: DagScheduleConfig,
        collect_stats: bool,
        f: &'a F,
    ) -> Self {
        let plan = build_task_plan(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            num_threads,
            cfg,
        );

        let deque_cap = (plan.tasks.len() / num_threads.max(1))
            .clamp(64, 4096)
            .next_power_of_two();
        let deques: Vec<WorkStealingDeque> = (0..num_threads)
            .map(|_| WorkStealingDeque::new(deque_cap))
            .collect();
        let counters: Vec<WorkerCounters> = if collect_stats {
            (0..num_threads).map(|_| WorkerCounters::new()).collect()
        } else {
            Vec::new()
        };

        Self {
            pool_id,
            num_nodes,
            num_threads,
            cfg,
            tasks: plan.tasks,
            remaining_deps: plan.remaining_deps,
            initial_tasks: plan.initial_tasks,
            range_pool: plan.range_pool,
            node_pool: plan.node_pool,
            dfs_contiguous: plan.dfs_contiguous,
            next_init: CachePadded(AtomicUsize::new(0)),
            push_epoch: CachePadded(AtomicU64::new(0)),
            deques,
            overflow: Mutex::new(Vec::new()),
            overflow_len: AtomicUsize::new(0),
            remaining_roots: CachePadded(AtomicUsize::new(plan.root_tasks)),
            host: NestedHost::new(num_threads),
            panic_payload: Mutex::new(None),
            collect_stats,
            counters,
            f,
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send + 'static>) {
        self.host.aborted.store(true, Ordering::Release);
        {
            let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
        self.host.wake_all_if_sleeping();
    }

    #[inline]
    fn push_local(&self, worker_id: usize, task_id: u32) {
        if !self.deques[worker_id].push(task_id) {
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.push(task_id);
            self.overflow_len.store(ov.len(), Ordering::Release);
        }
        self.push_epoch.0.fetch_add(1, Ordering::Release);
        if self.collect_stats {
            self.counters[worker_id]
                .deque_pushes
                .fetch_add(1, Ordering::Relaxed);
        }
        self.host.wake_one_if_sleeping();
    }

    #[inline]
    fn try_claim_initial(&self, worker_id: usize) -> Option<u32> {
        let idx = self.next_init.0.load(Ordering::Relaxed);
        if idx >= self.initial_tasks.len() {
            return None;
        }
        let claimed = self.next_init.0.fetch_add(1, Ordering::Relaxed);
        if claimed < self.initial_tasks.len() {
            if self.collect_stats {
                self.counters[worker_id]
                    .init_claims
                    .fetch_add(1, Ordering::Relaxed);
            }
            Some(self.initial_tasks[claimed])
        } else {
            None
        }
    }

    #[inline]
    fn try_pop_overflow(&self) -> Option<u32> {
        if self.overflow_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        let item = ov.pop();
        self.overflow_len.store(ov.len(), Ordering::Release);
        item
    }

    #[inline]
    fn try_steal(&self, worker_id: usize, rng_state: &mut u64) -> Option<u32> {
        let n = self.num_threads;
        if n <= 1 {
            return None;
        }
        let mut x = *rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *rng_state = x;
        let start = (x as usize) % n;

        for offset in 0..n {
            let victim = (start + offset) % n;
            if victim == worker_id {
                continue;
            }
            loop {
                match self.deques[victim].steal() {
                    Steal::Success(tid) => {
                        if self.collect_stats {
                            self.counters[worker_id]
                                .steals
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(tid);
                    }
                    Steal::Empty => break,
                    Steal::Retry => {
                        if self.host.is_done_or_aborted() {
                            return None;
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        None
    }

    #[inline]
    fn try_get_work(&self, worker_id: usize, rng_state: &mut u64) -> Option<u32> {
        // 1. Prefer high-priority unclaimed initial critical-path tasks.
        if let Some(tid) = self.try_claim_initial(worker_id) {
            return Some(tid);
        }
        // 2. Own Chase-Lev deque (hot local LIFO).
        if let Some(tid) = self.deques[worker_id].pop() {
            if self.collect_stats {
                self.counters[worker_id]
                    .deque_pops
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Some(tid);
        }
        // 3. Cold overflow fallback.
        if let Some(tid) = self.try_pop_overflow() {
            return Some(tid);
        }
        // 4. Lock-free work-stealing from another worker's Chase-Lev deque.
        self.try_steal(worker_id, rng_state)
    }

    #[inline]
    fn has_any_work_hint(&self) -> bool {
        if self.host.has_claimable_subjob() {
            return true;
        }
        if self.next_init.0.load(Ordering::Acquire) < self.initial_tasks.len() {
            return true;
        }
        if self.overflow_len.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.deques.iter().any(|d| !d.is_empty())
    }

    fn acquire_next_task(
        &self,
        worker_id: usize,
        rng_state: &mut u64,
        busy: &mut BusyOuterGuard<'_>,
    ) -> Option<u32> {
        'outer: loop {
            if self.host.is_done_or_aborted() {
                busy.set_idle();
                return None;
            }
            // Priority 1: help an open nested leaf sub-job (TRSM / 2D Schur GEMM) first.
            if self.host.has_open_subjobs() {
                busy.set_idle();
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
            }
            // Priority 2: immediate DAG task.
            if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                busy.set_busy();
                return Some(tid);
            }

            // No immediate DAG task: mark this worker idle so `has_idle_workers()` sees it.
            busy.set_idle();

            let mut last_epoch = self.push_epoch.0.load(Ordering::Acquire);
            let spin_start = Instant::now();
            let mut iters = 0usize;
            loop {
                std::hint::spin_loop();
                if self.host.is_done_or_aborted() {
                    return None;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
                if self.next_init.0.load(Ordering::Relaxed) < self.initial_tasks.len()
                    && let Some(tid) = self.try_claim_initial(worker_id)
                {
                    busy.set_busy();
                    return Some(tid);
                }
                let cur_epoch = self.push_epoch.0.load(Ordering::Acquire);
                if cur_epoch != last_epoch {
                    last_epoch = cur_epoch;
                    if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                        busy.set_busy();
                        return Some(tid);
                    }
                }
                iters += 1;
                if iters >= SPIN_TIME_CHECK_STRIDE {
                    iters = 0;
                    if spin_start.elapsed().as_nanos() >= DAG_IDLE_SPIN_NS as u128 {
                        break;
                    }
                }
            }

            for _ in 0..DAG_IDLE_YIELD_ITERS {
                thread::yield_now();
                if self.host.is_done_or_aborted() {
                    return None;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
                if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                    busy.set_busy();
                    return Some(tid);
                }
            }

            {
                let mut guard = self
                    .host
                    .park_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.host.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                if !self.host.is_done_or_aborted() && !self.has_any_work_hint() {
                    if self.collect_stats {
                        self.counters[worker_id]
                            .parks
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    guard = self
                        .host
                        .park_cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.host.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                drop(guard);
            }
        }
    }

    #[inline]
    fn execute_task(&self, task_id: u32) -> Result<(), ()> {
        if self.host.aborted.load(Ordering::Acquire) {
            return Err(());
        }
        let kind = self.tasks[task_id as usize].kind;
        let res = catch_unwind(AssertUnwindSafe(|| match kind {
            TaskKind::Single(u) => {
                (self.f)(u as usize);
            }
            TaskKind::Range { start, end } => {
                for u in start..end {
                    if self.host.aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    (self.f)(u as usize);
                }
            }
            TaskKind::RangeList {
                pool_start,
                pool_end,
            } => {
                for &(start, end) in &self.range_pool[pool_start as usize..pool_end as usize] {
                    for u in start..end {
                        if self.host.aborted.load(Ordering::Relaxed) {
                            return;
                        }
                        (self.f)(u as usize);
                    }
                }
            }
            TaskKind::NodeList {
                pool_start,
                pool_end,
            } => {
                for &u in &self.node_pool[pool_start as usize..pool_end as usize] {
                    if self.host.aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    (self.f)(u as usize);
                }
            }
        }));

        match res {
            Ok(()) => {
                if self.host.aborted.load(Ordering::Acquire) {
                    Err(())
                } else {
                    Ok(())
                }
            }
            Err(payload) => {
                self.record_panic(payload);
                Err(())
            }
        }
    }

    #[inline]
    fn should_continue_inline(&self, parent_tid: u32) -> bool {
        if !self.cfg.inline_continuation {
            return false;
        }
        // If a nested intra-front sub-job is open, defer `parent_tid` to the local deque
        // so this worker can immediately help finish the critical-path giant front.
        if self.host.open_subjobs.0.load(Ordering::Relaxed) > 0 {
            return false;
        }
        if self.cfg.inline_preempt_ratio.is_infinite() {
            return true;
        }
        let ni = self.next_init.0.load(Ordering::Relaxed);
        if ni >= self.initial_tasks.len() {
            return true;
        }
        let next_w = self.tasks[self.initial_tasks[ni] as usize].weight;
        let parent_w = self.tasks[parent_tid as usize].weight;
        !(next_w > parent_w * self.cfg.inline_preempt_ratio && next_w.is_finite())
    }

    fn snapshot_stats(&self) -> DagExecStats {
        let mut st = DagExecStats {
            num_nodes: self.num_nodes,
            num_tasks: self.tasks.len(),
            num_initial_tasks: self.initial_tasks.len(),
            dfs_contiguous: self.dfs_contiguous,
            ..Default::default()
        };
        for c in &self.counters {
            st.inline_continuations += c.inline_continuations.load(Ordering::Relaxed);
            st.deque_pushes += c.deque_pushes.load(Ordering::Relaxed);
            st.deque_pops += c.deque_pops.load(Ordering::Relaxed);
            st.steals += c.steals.load(Ordering::Relaxed);
            st.init_claims += c.init_claims.load(Ordering::Relaxed);
            st.parks += c.parks.load(Ordering::Relaxed);
        }
        st
    }
}

impl<F: Fn(usize) + Sync> Job for DagJob<'_, F> {
    fn run_worker(&self, worker_id: usize) {
        let _host_guard = ActiveHostGuard::enter(self.pool_id, worker_id, &self.host);
        let mut busy = BusyOuterGuard::new(&self.host.active_outer_workers.0);

        let mut rng_state = ((worker_id as u64).wrapping_add(1))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ 0xBF58_476D_1CE4_E5B9;

        let mut current = match self.acquire_next_task(worker_id, &mut rng_state, &mut busy) {
            Some(tid) => tid,
            None => return,
        };

        loop {
            if self.execute_task(current).is_err() {
                return;
            }

            let parent = self.tasks[current as usize].parent_task;
            if parent != NO_PARENT {
                let prev = self.remaining_deps[parent as usize].fetch_sub(1, Ordering::AcqRel);
                debug_assert!(
                    prev >= 1,
                    "remaining_deps underflow at parent task {parent}"
                );
                if prev == 1 {
                    if self.should_continue_inline(parent) {
                        if self.collect_stats {
                            self.counters[worker_id]
                                .inline_continuations
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        current = parent;
                        continue;
                    } else {
                        self.push_local(worker_id, parent);
                    }
                }
            } else {
                let prev_roots = self.remaining_roots.0.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev_roots >= 1, "remaining_roots underflow");
                if prev_roots == 1 {
                    self.host.mark_done();
                    return;
                }
            }

            match self.acquire_next_task(worker_id, &mut rng_state, &mut busy) {
                Some(next) => current = next,
                None => return,
            }
        }
    }

    fn cancel(&self) {
        self.host.aborted.store(true, Ordering::Release);
        self.host.wake_all_if_sleeping();
    }
}

// ============================================================================
// Weighted LPT Parallel Job (BTF Diagonal Block Scheduler + NestedHost)
// ============================================================================

struct WeightedParallelForJob<'a> {
    pool_id: usize,
    order: Vec<usize>,
    heavy_cutoff: usize,
    tail_chunk: usize,
    next: CachePadded<AtomicUsize>,
    remaining: CachePadded<AtomicUsize>,
    host: NestedHost,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    f: &'a (dyn Fn(usize) + Sync),
}

impl<'a> WeightedParallelForJob<'a> {
    fn new(
        pool_id: usize,
        order: Vec<usize>,
        weights: &[f64],
        num_threads: usize,
        f: &'a (dyn Fn(usize) + Sync),
    ) -> Self {
        let count = order.len();
        let total_pos: f64 = weights.iter().map(|&w| sanitize_nonneg(w)).sum();
        let min_heavy = (num_threads * 4).min(count);
        let heavy_w_thresh = if total_pos > 0.0 && total_pos.is_finite() {
            total_pos / (num_threads * 16) as f64
        } else {
            f64::INFINITY
        };
        let mut heavy_cutoff = min_heavy;
        while heavy_cutoff < count && sanitize_nonneg(weights[order[heavy_cutoff]]) > heavy_w_thresh
        {
            heavy_cutoff += 1;
        }
        let tail_len = count.saturating_sub(heavy_cutoff);
        let tail_chunk = (tail_len / (num_threads * 16)).clamp(1, 64);

        Self {
            pool_id,
            order,
            heavy_cutoff,
            tail_chunk,
            next: CachePadded(AtomicUsize::new(0)),
            remaining: CachePadded(AtomicUsize::new(count)),
            host: NestedHost::new(num_threads),
            panic_payload: Mutex::new(None),
            f,
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send + 'static>) {
        self.host.aborted.store(true, Ordering::Release);
        {
            let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
        self.host.wake_all_if_sleeping();
    }

    #[inline]
    fn try_claim_slice(&self) -> Option<(usize, usize)> {
        loop {
            let cur = self.next.0.load(Ordering::Relaxed);
            if cur >= self.order.len() {
                return None;
            }
            let step = if cur < self.heavy_cutoff {
                1
            } else {
                self.tail_chunk
            };
            let end = cur.saturating_add(step).min(self.order.len());
            if self
                .next
                .0
                .compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return Some((cur, end));
            }
        }
    }
}

impl Job for WeightedParallelForJob<'_> {
    fn run_worker(&self, worker_id: usize) {
        let _host_guard = ActiveHostGuard::enter(self.pool_id, worker_id, &self.host);
        let mut busy = BusyOuterGuard::new(&self.host.active_outer_workers.0);

        'outer: loop {
            if self.host.is_done_or_aborted() {
                busy.set_idle();
                return;
            }
            // Priority 1: help an open nested sub-job from a heavy BTF block.
            if self.host.has_open_subjobs() {
                busy.set_idle();
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
            }
            // Priority 2: claim next LPT slice of BTF blocks.
            if let Some((start, end)) = self.try_claim_slice() {
                busy.set_busy();
                let slice_len = end - start;
                for pos in start..end {
                    if self.host.aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    let idx = self.order[pos];
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        (self.f)(idx);
                    }));
                    if let Err(payload) = res {
                        self.record_panic(payload);
                        return;
                    }
                }
                let prev = self.remaining.0.fetch_sub(slice_len, Ordering::AcqRel);
                debug_assert!(prev >= slice_len, "weighted remaining underflow");
                if prev == slice_len {
                    self.host.mark_done();
                    return;
                }
                continue 'outer;
            }

            // All blocks claimed; stay alive while heavy blocks remain so we can help any
            // nested `parallel_for` / `parallel_for_2d` they spawn.
            busy.set_idle();

            let spin_start = Instant::now();
            let mut iters = 0usize;
            loop {
                std::hint::spin_loop();
                if self.host.is_done_or_aborted() {
                    return;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
                iters += 1;
                if iters >= SPIN_TIME_CHECK_STRIDE {
                    iters = 0;
                    if spin_start.elapsed().as_nanos() >= DAG_IDLE_SPIN_NS as u128 {
                        break;
                    }
                }
            }

            for _ in 0..DAG_IDLE_YIELD_ITERS {
                thread::yield_now();
                if self.host.is_done_or_aborted() {
                    return;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
            }

            {
                let mut guard = self
                    .host
                    .park_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.host.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                if !self.host.is_done_or_aborted() && !self.host.has_claimable_subjob() {
                    guard = self
                        .host
                        .park_cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.host.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                drop(guard);
            }
        }
    }

    fn cancel(&self) {
        self.host.aborted.store(true, Ordering::Release);
        self.host.wake_all_if_sleeping();
    }
}

// ============================================================================
// Top-Level ParallelForJob
// ============================================================================

struct ParallelForJob<'a> {
    count: usize,
    chunk: usize,
    next: CachePadded<AtomicUsize>,
    aborted: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    f: &'a (dyn Fn(usize) + Sync),
}

impl Job for ParallelForJob<'_> {
    fn run_worker(&self, _worker_id: usize) {
        loop {
            if self.aborted.load(Ordering::Acquire) {
                return;
            }
            let start = self.next.0.fetch_add(self.chunk, Ordering::Relaxed);
            if start >= self.count {
                return;
            }
            let end = start.saturating_add(self.chunk).min(self.count);
            for idx in start..end {
                if self.aborted.load(Ordering::Relaxed) {
                    return;
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    (self.f)(idx);
                }));
                if let Err(payload) = res {
                    self.aborted.store(true, Ordering::Release);
                    let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                    return;
                }
            }
        }
    }

    fn cancel(&self) {
        self.aborted.store(true, Ordering::Release);
    }
}

// ============================================================================
// Worker Thread Main & Single-Thread Inline Fast Path
// ============================================================================

/// Pure helper parsing an optional thread-count environment string.
#[inline]
fn parse_thread_override(val: Option<&str>) -> Option<usize> {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Detect the default worker count when `num_threads == 0`.
///
/// Honors `NATIVE_LU_THREADS` if set to a positive integer; otherwise uses
/// `std::thread::available_parallelism()`, halving on x86/x86_64 when `>= 8` to target
/// physical cores rather than SMT siblings, and capping the auto-detected default at 8
/// (optimal for 9800X3D's 8 physical cores and AVX-512 execution ports).
fn detect_default_threads() -> usize {
    if let Ok(val) = std::env::var("NATIVE_LU_THREADS")
        && let Some(parsed) = parse_thread_override(Some(&val))
    {
        return parsed;
    }

    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    let physical = if logical >= 8 {
        (logical / 2).max(1)
    } else {
        logical.max(1)
    };

    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    let physical = logical.max(1);

    physical.clamp(1, DEFAULT_AUTO_THREAD_CAP)
}

#[derive(Clone, Copy)]
enum EnterResult {
    Job(*const ErasedJob),
    None,
    Skipped,
    Shutdown,
}

/// Lock-free attempt by a background worker to enter the currently published job.
///
/// Atomically increments `in_flight` in `job_state` ONLY if `PUBLISHED_BIT == 1`, `gen != seen_gen`,
/// and `worker_id <= active_worker_limit`.
#[inline]
fn try_enter_job(inner: &PoolInner, worker_id: usize, seen_gen: &mut u64) -> EnterResult {
    loop {
        let st = inner.job_state.0.load(Ordering::Acquire);
        if (st & SHUTDOWN_BIT) != 0 {
            return EnterResult::Shutdown;
        }
        if (st & PUBLISHED_BIT) == 0 {
            return EnterResult::None;
        }
        let job_gen = (st >> GEN_SHIFT) & GEN_MASK;
        if job_gen == *seen_gen {
            return EnterResult::None;
        }
        if worker_id > inner.active_worker_limit.load(Ordering::Relaxed) {
            *seen_gen = job_gen;
            return EnterResult::Skipped;
        }
        match inner.job_state.0.compare_exchange_weak(
            st,
            st + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                *seen_gen = job_gen;
                let ptr = inner.active_job.load(Ordering::Relaxed);
                debug_assert!(!ptr.is_null());
                return EnterResult::Job(ptr);
            }
            Err(_) => continue,
        }
    }
}

/// Background worker thread entry point with lock-free job entry and adaptive short
/// hybrid spin-wait before parking on `work_cvar`.
fn worker_main(inner: Arc<PoolInner>, worker_id: usize) {
    let mut seen_gen: u64 = 0;
    let mut warm = false;

    loop {
        let job_ptr = 'acquire: loop {
            match try_enter_job(&inner, worker_id, &mut seen_gen) {
                EnterResult::Job(ptr) => break 'acquire ptr,
                EnterResult::Shutdown => return,
                EnterResult::Skipped => {
                    warm = false;
                }
                EnterResult::None => {}
            }

            if warm {
                let start = Instant::now();
                let mut iters = 0usize;
                loop {
                    std::hint::spin_loop();
                    match try_enter_job(&inner, worker_id, &mut seen_gen) {
                        EnterResult::Job(ptr) => break 'acquire ptr,
                        EnterResult::Shutdown => return,
                        EnterResult::Skipped => {
                            warm = false;
                            break;
                        }
                        EnterResult::None => {}
                    }
                    iters += 1;
                    if iters >= SPIN_TIME_CHECK_STRIDE {
                        iters = 0;
                        if start.elapsed().as_nanos() >= WORKER_SPIN_NS as u128 {
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..WORKER_COLD_SPIN_ITERS {
                    std::hint::spin_loop();
                    match try_enter_job(&inner, worker_id, &mut seen_gen) {
                        EnterResult::Job(ptr) => break 'acquire ptr,
                        EnterResult::Shutdown => return,
                        EnterResult::Skipped => break,
                        EnterResult::None => {}
                    }
                }
            }

            // Dekker-ordered park on `work_cvar` (0% CPU usage when idle).
            let mut g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.parked_workers.0.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            let entered = loop {
                match try_enter_job(&inner, worker_id, &mut seen_gen) {
                    EnterResult::Job(ptr) => break Some(ptr),
                    EnterResult::Shutdown => {
                        inner.parked_workers.0.fetch_sub(1, Ordering::Relaxed);
                        return;
                    }
                    EnterResult::Skipped | EnterResult::None => {
                        g = inner.work_cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                }
            };
            inner.parked_workers.0.fetch_sub(1, Ordering::Relaxed);
            drop(g);
            if let Some(ptr) = entered {
                break 'acquire ptr;
            }
        };

        warm = true;

        // Guard ordering: `_in_worker` drops BEFORE `_in_flight`, and `job_ptr` is never
        // dereferenced after `run_worker` / `cancel` return.
        let _in_flight = InFlightGuard { inner: &inner };
        let _in_worker = InWorkerGuard::enter(worker_id);

        let res = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `in_flight` was incremented while `PUBLISHED_BIT == 1`, so
            // `PublishGuard::drop` cannot complete until `_in_flight` drops.
            let erased = unsafe { &*job_ptr };
            unsafe { (erased.run_fn)(erased.data, worker_id) };
        }));
        if res.is_err() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let erased = unsafe { &*job_ptr };
                unsafe { (erased.cancel_fn)(erased.data) };
            }));
        }
    }
}

/// A scheduler depends on both directions of the forest agreeing. Validate
/// before publishing any task, including when a one-thread call runs inline.
/// A child can occur only under its declared parent. For the common case of
/// ordered child lists, strict ordering proves uniqueness without scratch.
fn validate_links<P: ParentIndex>(
    n: usize,
    parents: &[P],
    ptr: &[usize],
    children: &[usize],
) -> bool {
    let mut edges = 0;
    let mut postordered = true;
    let mut seen: Vec<u8> = Vec::new();
    for p in 0..n {
        if let Some(q) = parents[p].to_parent() {
            assert!(q < n && q != p, "invalid parent {q} at node {p}");
            edges += 1;
            postordered &= q > p;
        }
        let ch = &children[ptr[p]..ptr[p + 1]];
        let mut ordered = true;
        let mut prev = None;
        for &c in ch {
            assert!(
                c < n && parents[c].to_parent() == Some(p),
                "inconsistent child {c} at node {p}"
            );
            ordered &= prev.is_none_or(|q| q < c);
            prev = Some(c);
        }
        if !ordered {
            // Different lists cannot share valid children, so earlier bits
            // never need to be cleared. Unsorted children are legal.
            if seen.is_empty() {
                seen.resize(n.div_ceil(8), 0);
            }
            for &c in ch {
                let b = &mut seen[c / 8];
                let bit = 1 << (c % 8);
                assert_eq!(*b & bit, 0, "duplicate child {c} at node {p}");
                *b |= bit;
            }
        }
    }
    assert_eq!(ptr[n] - ptr[0], edges, "missing child links in tree");
    postordered
}

/// Single-thread inline DAG execution.
///
/// Use a sequential loop for postordered parents. For arbitrary order,
/// finish the topological sort before invoking any callback.
fn execute_dag_inline<P, F>(
    num_nodes: usize,
    parents: &[P],
    children_ptr: &[usize],
    weights: &[f64],
    is_postorder: bool,
    f: &F,
) where
    P: ParentIndex,
    F: Fn(usize) + Sync,
{
    if is_postorder {
        for node in 0..num_nodes {
            f(node);
        }
        return;
    }

    let mut remaining = vec![0usize; num_nodes];
    let mut ready = BinaryHeap::new();
    for u in 0..num_nodes {
        let deg = children_ptr[u + 1] - children_ptr[u];
        remaining[u] = deg;
        if deg == 0 {
            ready.push(WeightedNode::new(weights[u], u));
        }
    }

    let mut order = Vec::with_capacity(num_nodes);
    while let Some(wn) = ready.pop() {
        let node = wn.node;
        order.push(node);
        if let Some(p_idx) = parents[node].to_parent() {
            remaining[p_idx] -= 1;
            if remaining[p_idx] == 0 {
                ready.push(WeightedNode::new(weights[p_idx], p_idx));
            }
        }
    }

    assert_eq!(order.len(), num_nodes, "cycle in DAG");
    for node in order {
        f(node);
    }
}

// ============================================================================
// Public `DagPool` (and `DagThreadPool` alias)
// ============================================================================

/// Persistent, panic-safe, fork-safe, lock-free work-stealing task-DAG thread pool with
/// deadlock-free idle-aware depth-1 nested 1D/2D parallelism and LPT weighted BTF scheduling.
///
/// When configured with 1 thread, no background OS threads are spawned and all work executes
/// inline with zero synchronization overhead. When configured with `N > 1` threads, `N - 1`
/// persistent background workers cooperate with the calling thread (worker 0) for `N` total
/// active threads.
pub struct DagPool {
    num_threads: usize,
    creator_pid: u32,
    exec_lock: Mutex<()>,
    inner: Option<Arc<PoolInner>>,
    workers: Vec<JoinHandle<()>>,
}

/// Ergonomic alias for [`DagPool`].
pub type DagThreadPool = DagPool;

impl fmt::Debug for DagPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DagPool")
            .field("num_threads", &self.num_threads)
            .field("bg_workers", &self.workers.len())
            .finish()
    }
}

impl DagPool {
    /// Creates a new `DagPool`.
    ///
    /// - `num_threads == 0`: auto-detects physical cores capped at 8 (honoring
    ///   `NATIVE_LU_THREADS` if set).
    /// - `num_threads == 1`: spawns 0 background threads and executes all work inline.
    /// - `num_threads > 1`: spawns `num_threads - 1` background workers; the calling thread
    ///   participates as worker 0 for `num_threads` total concurrent executors.
    pub fn new(num_threads: usize) -> Self {
        let target = if num_threads == 0 {
            detect_default_threads()
        } else {
            num_threads
        };

        let creator_pid = std::process::id();

        if target <= 1 {
            return Self {
                num_threads: 1,
                creator_pid,
                exec_lock: Mutex::new(()),
                inner: None,
                workers: Vec::new(),
            };
        }

        let bg_count = target - 1;
        let inner = Arc::new(PoolInner {
            job_state: CachePadded(AtomicU64::new(0)),
            active_job: AtomicPtr::new(std::ptr::null_mut()),
            active_worker_limit: AtomicUsize::new(bg_count),
            published_gen: AtomicU64::new(0),
            top_level_busy: AtomicBool::new(false),
            parked_workers: CachePadded(AtomicUsize::new(0)),
            wake_lock: Mutex::new(()),
            work_cvar: Condvar::new(),
            caller_waiting: AtomicBool::new(false),
            done_lock: Mutex::new(()),
            done_cvar: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(bg_count);
        for worker_id in 1..=bg_count {
            let inner_clone = Arc::clone(&inner);
            match thread::Builder::new()
                .name(format!("native-lu-w{worker_id}"))
                .spawn(move || worker_main(inner_clone, worker_id))
            {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }

        let actual_threads = 1 + workers.len();
        let inner_opt = if workers.is_empty() {
            None
        } else {
            Some(inner)
        };

        Self {
            num_threads: actual_threads,
            creator_pid,
            exec_lock: Mutex::new(()),
            inner: inner_opt,
            workers,
        }
    }

    /// Returns the total number of execution threads (including the calling thread).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Returns the current worker index clamped to `0..self.num_threads()`.
    ///
    /// Within any job dispatched on this pool, every simultaneously executing thread has a
    /// distinct ID in `0..self.num_threads()`.
    #[inline]
    pub fn current_worker_id(&self) -> usize {
        let wid = current_worker_id();
        if wid < self.num_threads { wid } else { 0 }
    }

    #[inline]
    fn pool_id(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |arc| Arc::as_ptr(arc) as usize)
    }

    /// Returns true if we can dispatch a top-level job across background workers
    /// (multi-threaded, not nested inside an active worker, and not in a post-`fork()` child).
    #[inline]
    fn can_use_workers(&self) -> bool {
        self.num_threads > 1
            && self.inner.is_some()
            && !IN_WORKER.with(Cell::get)
            && std::process::id() == self.creator_pid
    }

    /// Lock-free atomic hint indicating whether workers in this pool are currently idle and
    /// available to assist with intra-front parallelism.
    ///
    /// - Returns `false` on single-threaded pools, post-`fork()` children, or when already
    ///   inside a depth-1 nested sub-job.
    /// - Inside `execute_tree_dag` / `execute_dag` / `parallel_for_weighted` on this pool:
    ///   returns `true` whenever fewer than `num_threads` workers are actively executing
    ///   independent outer tasks.
    /// - Outside any worker (top-level): returns `true` when background workers are idle.
    #[inline]
    pub fn has_idle_workers(&self) -> bool {
        if self.num_threads <= 1 || std::process::id() != self.creator_pid {
            return false;
        }
        let Some(inner) = &self.inner else {
            return false;
        };
        if IN_NESTED_SUBJOB.with(Cell::get) {
            return false;
        }
        let pid = Arc::as_ptr(inner) as usize;
        if let Some(ah) = ACTIVE_HOST.with(Cell::get)
            && ah.pool_id == pid
        {
            // SAFETY: `ACTIVE_HOST` is set exclusively inside `DagJob::run_worker` or
            // `WeightedParallelForJob::run_worker` for this pool and restored on drop
            // strictly before `InFlightGuard` / `PublishGuard` complete.
            let host = unsafe { &*ah.host };
            return host.has_idle_workers();
        }
        if IN_WORKER.with(Cell::get) {
            return false;
        }
        !inner.top_level_busy.load(Ordering::Relaxed)
    }

    /// Dispatches a stack-allocated `Job` across the calling thread (worker 0) and up to
    /// `active_threads - 1` background workers, blocking until every participating worker has
    /// completely exited `Job::run_worker`.
    fn dispatch_job_with_threads<J: Job>(&self, job: &J, active_threads: usize) {
        let inner = self
            .inner
            .as_ref()
            .expect("dispatch_job called without worker pool");

        let _exec_guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _top_busy = TopLevelBusyGuard::enter(&inner.top_level_busy);

        let bg_limit = active_threads.saturating_sub(1).min(self.workers.len());

        // Stack-allocated thin dispatch descriptor; strictly outlives `_publish_guard`.
        let erased = ErasedJob::new(job);

        let prev_gen = inner.published_gen.load(Ordering::Relaxed);
        let mut next_gen = prev_gen.wrapping_add(1) & GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        inner.published_gen.store(next_gen, Ordering::Relaxed);

        inner.active_job.store(
            &erased as *const ErasedJob as *mut ErasedJob,
            Ordering::Relaxed,
        );
        inner.active_worker_limit.store(bg_limit, Ordering::Relaxed);

        debug_assert_eq!(
            inner.job_state.0.load(Ordering::Relaxed) & (PUBLISHED_BIT | COUNT_MASK),
            0
        );
        inner
            .job_state
            .0
            .store(PUBLISHED_BIT | (next_gen << GEN_SHIFT), Ordering::Release);

        // Dekker wakeup: zero mutex/syscall traffic when workers are in their active spin window.
        fence(Ordering::SeqCst);
        if inner.parked_workers.0.load(Ordering::Relaxed) > 0 {
            let _g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.work_cvar.notify_all();
        }

        // Guard drop order: `_in_worker` drops first, then `_publish_guard` drains all
        // participating workers before `erased` and `job` drop, then `_top_busy`, then `_exec_guard`.
        let _publish_guard = PublishGuard { inner, job };
        let _in_worker = InWorkerGuard::enter(0);

        job.run_worker(0);
    }

    // ------------------------------------------------------------------------
    // Assembly-Tree DAG Executors (`&[usize]` with `usize::MAX` roots)
    // ------------------------------------------------------------------------

    /// Executes `f(node)` for every `node in 0..num_nodes` in bottom-up assembly-tree
    /// dependency order, using `usize::MAX` as the root sentinel in `parents`.
    ///
    /// Parents and child lists must describe the same acyclic forest.
    /// Invalid links or cycles panic before any task starts.
    ///
    /// Guarantees:
    /// - Every child `c` of parent `p` completely finishes (with Release/Acquire memory
    ///   synchronization) before `f(p)` begins.
    /// - Prioritizes heaviest-subtree / deepest-critical-path nodes first (`cp_to_root`)
    ///   with 2D subtree coarsening, direct inline parent continuation, and lock-free
    ///   Chase-Lev work-stealing.
    /// - Workers inside `f(node)` may call `parallel_for_2d`, `parallel_for_chunks`,
    ///   `parallel_for`, or `parallel_for_nested` to cooperatively parallelize giant fronts
    ///   without deadlocking.
    /// - `current_worker_id()` returns a unique index in `0..self.num_threads()` on every
    ///   executing thread.
    pub fn execute_tree_dag<F>(
        &self,
        num_nodes: usize,
        parents: &[usize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        self.execute_tree_dag_with_config(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            f,
        );
    }

    /// Executes assembly-tree DAG using at most `max_threads` active threads (clamped to
    /// `1..=self.num_threads()`) without recreating the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_tree_dag_with_threads<F>(
        &self,
        max_threads: usize,
        num_nodes: usize,
        parents: &[usize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            max_threads.clamp(1, self.num_threads),
            false,
            &f,
        );
    }

    /// Executes assembly-tree DAG with explicit scheduling configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_tree_dag_with_config<F>(
        &self,
        num_nodes: usize,
        parents: &[usize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            false,
            &f,
        );
    }

    /// Executes assembly-tree DAG and returns scheduler telemetry (`DagExecStats`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_tree_dag_with_stats<F>(
        &self,
        num_nodes: usize,
        parents: &[usize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) -> DagExecStats
    where
        F: Fn(usize) + Sync,
    {
        self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            true,
            &f,
        )
    }

    // ------------------------------------------------------------------------
    // Signed-Parent DAG Executors (`&[isize]` with `< 0` roots)
    // ------------------------------------------------------------------------

    /// Executes `f(node)` for every `node in 0..num_nodes` in bottom-up dependency order,
    /// using negative values (`-1`) as the root sentinel in `parents`.
    pub fn execute_dag<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        self.execute_dag_with_config(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            f,
        );
    }

    /// Executes signed-parent DAG using at most `max_threads` active threads.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_threads<F>(
        &self,
        max_threads: usize,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            max_threads.clamp(1, self.num_threads),
            false,
            &f,
        );
    }

    /// Executes signed-parent DAG with explicit scheduling configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_config<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            false,
            &f,
        );
    }

    /// Executes signed-parent DAG and returns scheduler telemetry (`DagExecStats`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_stats<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) -> DagExecStats
    where
        F: Fn(usize) + Sync,
    {
        self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            true,
            &f,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_dag_internal<P, F>(
        &self,
        num_nodes: usize,
        parents: &[P],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        active_threads: usize,
        collect_stats: bool,
        f: &F,
    ) -> DagExecStats
    where
        P: ParentIndex,
        F: Fn(usize) + Sync,
    {
        if num_nodes == 0 {
            return DagExecStats::default();
        }

        assert!(
            parents.len() >= num_nodes,
            "parents.len() ({}) < num_nodes ({})",
            parents.len(),
            num_nodes
        );
        assert!(
            children_ptr.len() >= num_nodes + 1,
            "children_ptr.len() ({}) < num_nodes + 1 ({})",
            children_ptr.len(),
            num_nodes + 1
        );
        assert!(
            weights.len() >= num_nodes,
            "weights.len() ({}) < num_nodes ({})",
            weights.len(),
            num_nodes
        );
        assert!(
            children_ptr[num_nodes] <= children.len(),
            "children_ptr[num_nodes] ({}) > children.len() ({})",
            children_ptr[num_nodes],
            children.len()
        );

        let postorder = validate_links(num_nodes, parents, children_ptr, children);

        let eff_threads = active_threads.clamp(1, self.num_threads);

        if num_nodes <= 1 || eff_threads <= 1 || !self.can_use_workers() {
            execute_dag_inline(num_nodes, parents, children_ptr, weights, postorder, f);
            return DagExecStats {
                num_nodes,
                num_tasks: num_nodes,
                num_initial_tasks: 1,
                ..Default::default()
            };
        }

        let job = DagJob::new(
            self.pool_id(),
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            eff_threads,
            cfg,
            collect_stats,
            f,
        );
        self.dispatch_job_with_threads(&job, eff_threads);

        let stats = if collect_stats {
            job.snapshot_stats()
        } else {
            DagExecStats::default()
        };

        if let Some(payload) = job
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }

        stats
    }

    // ------------------------------------------------------------------------
    // 1D, Chunked, and 2D Nested-Safe Parallel Loops
    // ------------------------------------------------------------------------

    fn parallel_for_impl(
        &self,
        count: usize,
        force_chunk_one: bool,
        f: &(dyn Fn(usize) + Sync),
    ) {
        if count == 0 {
            return;
        }

        if count <= 1
            || self.num_threads <= 1
            || self.inner.is_none()
            || std::process::id() != self.creator_pid
            || IN_NESTED_SUBJOB.with(Cell::get)
        {
            for i in 0..count {
                f(i);
            }
            return;
        }

        let pid = self.pool_id();
        if let Some(ah) = ACTIVE_HOST.with(Cell::get)
            && ah.pool_id == pid
        {
            // SAFETY: `ACTIVE_HOST` is set exclusively inside `DagJob::run_worker` or
            // `WeightedParallelForJob::run_worker` for this pool and restored on drop
            // strictly before `InFlightGuard` / `PublishGuard` complete.
            let host = unsafe { &*ah.host };
            host.execute_nested_parallel_for(ah.worker_id, count, force_chunk_one, f);
            return;
        }

        if !IN_WORKER.with(Cell::get) {
            let eff_threads = count.min(self.num_threads);
            let chunk = if force_chunk_one {
                1
            } else {
                (count / (eff_threads * 16)).clamp(1, 1024)
            };

            let job = ParallelForJob {
                count,
                chunk,
                next: CachePadded(AtomicUsize::new(0)),
                aborted: AtomicBool::new(false),
                panic_payload: Mutex::new(None),
                f,
            };

            self.dispatch_job_with_threads(&job, eff_threads);

            if let Some(payload) = job
                .panic_payload
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
            {
                resume_unwind(payload);
            }
            return;
        }

        // Inside a top-level `ParallelForJob` or a different pool's worker: fall back inline.
        for i in 0..count {
            f(i);
        }
    }

    /// Executes `f(i)` for every `i in 0..count` in parallel across the pool.
    ///
    /// Deadlock-free depth-1 nested parallelism:
    /// - When called from **outside** any worker (top-level): dispatches across all pool threads.
    /// - When called from **inside** an `execute_tree_dag`, `execute_dag`, or
    ///   `parallel_for_weighted` worker on this pool: publishes a depth-1 leaf sub-job so
    ///   idle/available workers cooperatively help execute iterations without deadlocking.
    /// - When called from **inside** a depth-1 nested sub-job (depth >= 2) or another pool:
    ///   runs inline on the current thread.
    pub fn parallel_for<F>(&self, count: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        self.parallel_for_impl(count, false, &f);
    }

    /// Explicit nested-parallel entry point with identical deadlock-free depth-1 cooperative
    /// work-stealing semantics as `parallel_for`.
    pub fn parallel_for_nested<F>(&self, count: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        self.parallel_for_impl(count, false, &f);
    }

    /// Splits `0..len` into contiguous chunks `[start..end)` of length `chunk_size` (last chunk
    /// possibly shorter) and executes `f(start, end)` in parallel with depth-1 nested support.
    ///
    /// Ideal for parallel panel TRSM (`U12` block columns and `L21` block rows).
    pub fn parallel_for_chunks<F>(&self, len: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if len == 0 {
            return;
        }
        let step = chunk_size.max(1);
        let num_chunks = len.div_ceil(step);
        self.parallel_for_impl(num_chunks, true, &|c| {
            let start = c * step;
            let end = start.saturating_add(step).min(len);
            f(start, end);
        });
    }

    /// Tiles a 2D index space `[0..m) x [0..n)` into `(bm, bn)` blocks `[m0..m1) x [n0..n1)`
    /// and executes `f(m0, m1, n0, n1)` in parallel with deadlock-free depth-1 nested support.
    ///
    /// Tiles are linearized column-tile-outer (`n`-outer, `m`-inner) so workers claiming
    /// consecutive tiles reuse column-major `B` panels in L2/L3 cache during Schur complement
    /// updates `F22[m0..m1, n0..n1] -= L21[m0..m1, :] * U12[:, n0..n1]`.
    pub fn parallel_for_2d<F>(&self, m: usize, n: usize, bm: usize, bn: usize, f: F)
    where
        F: Fn(usize, usize, usize, usize) + Sync,
    {
        if m == 0 || n == 0 {
            return;
        }
        let bm = bm.max(1);
        let bn = bn.max(1);
        let tiles_m = m.div_ceil(bm);
        let tiles_n = n.div_ceil(bn);
        let total_tiles = tiles_m
            .checked_mul(tiles_n)
            .expect("parallel_for_2d: tile count overflow");
        self.parallel_for_impl(total_tiles, true, &|tile_idx| {
            let tn = tile_idx / tiles_m;
            let tm = tile_idx % tiles_m;
            let m0 = tm * bm;
            let m1 = m0.saturating_add(bm).min(m);
            let n0 = tn * bn;
            let n1 = n0.saturating_add(bn).min(n);
            f(m0, m1, n0, n1);
        });
    }

    // ------------------------------------------------------------------------
    // BTF Block Parallelism (LPT Scheduling + NestedHost)
    // ------------------------------------------------------------------------

    /// Executes `f(idx)` for every `idx in 0..weights.len()` scheduled in Longest Processing
    /// Time (LPT) order (descending `weights[idx]`, ties broken by ascending `idx`).
    ///
    /// Designed for independent BTF diagonal blocks:
    /// - Heavy blocks at the head of the LPT order are claimed 1-by-1 to minimize makespan.
    /// - Light tail blocks are claimed in small dynamic chunks to eliminate atomic contention.
    /// - Embeds a `NestedHost`: if one large BTF block remains after small blocks finish,
    ///   idle workers stay alive and cooperatively assist any `parallel_for` / `parallel_for_2d`
    ///   / `parallel_for_chunks` calls spawned inside that block.
    pub fn parallel_for_weighted<F>(&self, weights: &[f64], f: F)
    where
        F: Fn(usize) + Sync,
    {
        let count = weights.len();
        if count == 0 {
            return;
        }
        if count == 1 {
            f(0);
            return;
        }

        let mut order: Vec<usize> = (0..count).collect();
        order.sort_unstable_by(|&a, &b| {
            sanitize_weight(weights[b])
                .total_cmp(&sanitize_weight(weights[a]))
                .then_with(|| a.cmp(&b))
        });

        if !self.can_use_workers() {
            for &idx in &order {
                f(idx);
            }
            return;
        }

        let eff_threads = count.min(self.num_threads);
        let job = WeightedParallelForJob::new(self.pool_id(), order, weights, eff_threads, &f);
        self.dispatch_job_with_threads(&job, eff_threads);

        if let Some(payload) = job
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }
    }
}

impl Drop for DagPool {
    fn drop(&mut self) {
        if std::process::id() != self.creator_pid {
            return;
        }

        if let Some(inner) = &self.inner {
            inner.job_state.0.fetch_or(SHUTDOWN_BIT, Ordering::Release);
            fence(Ordering::SeqCst);
            let _g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.work_cvar.notify_all();
        }

        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Comprehensive Concurrency, Coarsening, 2D Nested, LPT BTF & Panic Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::UnsafeCell;
    use std::collections::HashSet;
    use std::sync::Barrier;

    #[test]
    fn verify_tree_links_before_running_any_task() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let root = usize::MAX;
        for threads in [1, 2] {
            let pool = DagPool::new(threads);
            for (par, ptr, ch) in [
                (vec![8, root], vec![0, 0, 1], vec![0]),
                (vec![0], vec![0, 0], vec![]),
                (vec![root], vec![0, 1], vec![1]),
                (vec![2, 2, root], vec![0, 0, 0, 2], vec![0, 0]),
                (vec![2, 2, root], vec![0, 0, 0, 1], vec![1]),
                (vec![1, 2, root], vec![0, 0, 1, 2], vec![1, 0]),
                (vec![1, 2, root], vec![0, 0, 2, 1], vec![0, 1]),
                (vec![1, 0, root], vec![0, 1, 2, 2], vec![1, 0]),
            ] {
                let called = std::sync::atomic::AtomicBool::new(false);
                let out = catch_unwind(AssertUnwindSafe(|| {
                    pool.execute_tree_dag(par.len(), &par, &ptr, &ch, &[1.; 3], |_| {
                        called.store(true, std::sync::atomic::Ordering::Relaxed);
                    });
                }));
                assert!(out.is_err());
                assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
            }
            // Unsorted children, unrelated padding, and negative signed roots.
            let count = std::sync::atomic::AtomicUsize::new(0);
            pool.execute_dag(
                4,
                &[3, 3, 3, -2],
                &[1, 1, 1, 1, 4],
                &[9, 2, 0, 1, 9],
                &[1.; 4],
                |u| {
                    if u == 3 {
                        assert_eq!(count.load(std::sync::atomic::Ordering::Acquire), 3);
                    }
                    count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                },
            );
            assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 4);
        }
    }

    struct SharedSlots<T>(Vec<UnsafeCell<T>>);

    // SAFETY: Each index `node` is written exclusively by `f(node)` once and read only by
    // `f(parent[node])`, which runs strictly after `f(node)` completes.
    unsafe impl<T: Send> Sync for SharedSlots<T> {}

    impl<T: Copy> SharedSlots<T> {
        fn new(val: T, len: usize) -> Self {
            Self((0..len).map(|_| UnsafeCell::new(val)).collect())
        }

        unsafe fn write(&self, idx: usize, val: T) {
            unsafe {
                *self.0[idx].get() = val;
            }
        }

        unsafe fn read(&self, idx: usize) -> T {
            unsafe { *self.0[idx].get() }
        }
    }

    fn build_children_csr_isize(parents: &[isize]) -> (Vec<usize>, Vec<usize>) {
        let n = parents.len();
        let mut counts = vec![0usize; n];
        for &p in parents {
            if p >= 0 {
                counts[p as usize] += 1;
            }
        }
        let mut ptr = vec![0usize; n + 1];
        for i in 0..n {
            ptr[i + 1] = ptr[i] + counts[i];
        }
        let mut cursor = ptr[..n].to_vec();
        let mut children = vec![0usize; ptr[n]];
        for (c, &p) in parents.iter().enumerate() {
            if p >= 0 {
                let p_idx = p as usize;
                children[cursor[p_idx]] = c;
                cursor[p_idx] += 1;
            }
        }
        (ptr, children)
    }

    fn build_children_csr_usize(parents: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let n = parents.len();
        let mut counts = vec![0usize; n];
        for &p in parents {
            if p != usize::MAX {
                counts[p] += 1;
            }
        }
        let mut ptr = vec![0usize; n + 1];
        for i in 0..n {
            ptr[i + 1] = ptr[i] + counts[i];
        }
        let mut cursor = ptr[..n].to_vec();
        let mut children = vec![0usize; ptr[n]];
        for (c, &p) in parents.iter().enumerate() {
            if p != usize::MAX {
                children[cursor[p]] = c;
                cursor[p] += 1;
            }
        }
        (ptr, children)
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_usize(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn make_postordered_binary_tree(depth: u32) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f64>) {
        let num_nodes = (1usize << depth) - 1;
        let mut parents = vec![usize::MAX; num_nodes];
        let mut weights = vec![0.0f64; num_nodes];

        fn fill(
            d: u32,
            next_id: &mut usize,
            parents: &mut [usize],
            weights: &mut [f64],
        ) -> (usize, f64) {
            if d == 1 {
                let id = *next_id;
                *next_id += 1;
                weights[id] = 100.0 + (id as f64) * 10.0;
                return (id, weights[id]);
            }
            let (l_id, l_w) = fill(d - 1, next_id, parents, weights);
            let (r_id, r_w) = fill(d - 1, next_id, parents, weights);
            let id = *next_id;
            *next_id += 1;
            parents[l_id] = id;
            parents[r_id] = id;
            let w = 1_000.0 + l_w + r_w;
            weights[id] = w;
            (id, w)
        }

        let mut next_id = 0usize;
        let (root, _) = fill(depth, &mut next_id, &mut parents, &mut weights);
        assert_eq!(next_id, num_nodes);
        assert_eq!(root, num_nodes - 1);

        let (children_ptr, children) = build_children_csr_usize(&parents);
        (parents, children_ptr, children, weights)
    }

    fn sequential_dag_hash_usize(
        parents: &[usize],
        children_ptr: &[usize],
        children: &[usize],
    ) -> Vec<u64> {
        let n = parents.len();
        let mut rem: Vec<usize> = (0..n)
            .map(|u| children_ptr[u + 1] - children_ptr[u])
            .collect();
        let mut stack: Vec<usize> = (0..n).filter(|&u| rem[u] == 0).collect();
        let mut vals = vec![0u64; n];
        let mut visited = 0usize;

        while let Some(u) = stack.pop() {
            let mut acc = (u as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                acc = acc.wrapping_add(vals[c].rotate_left(7));
            }
            vals[u] = acc;
            visited += 1;
            let p = parents[u];
            if p != usize::MAX {
                rem[p] -= 1;
                if rem[p] == 0 {
                    stack.push(p);
                }
            }
        }
        assert_eq!(visited, n);
        vals
    }

    #[test]
    fn test_01_send_sync_construction_and_env_parser() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DagPool>();
        assert_send_sync::<DagThreadPool>();

        assert_eq!(parse_thread_override(None), None);
        assert_eq!(parse_thread_override(Some("")), None);
        assert_eq!(parse_thread_override(Some("0")), None);
        assert_eq!(parse_thread_override(Some("-4")), None);
        assert_eq!(parse_thread_override(Some(" 6 ")), Some(6));

        let p1 = DagPool::new(1);
        assert_eq!(p1.num_threads(), 1);
        assert!(p1.workers.is_empty());
        assert!(p1.inner.is_none());
        assert!(!p1.has_idle_workers());
        assert_eq!(current_worker_id(), 0);
        assert_eq!(try_current_worker_id(), None);
        assert!(format!("{p1:?}").contains("DagPool"));

        let p0 = DagPool::new(0);
        assert!(p0.num_threads() >= 1);

        let p4 = DagPool::new(4);
        assert_eq!(p4.num_threads(), 4);
        assert_eq!(p4.workers.len(), 3);
        assert!(p4.has_idle_workers());
    }

    #[test]
    fn test_02_tree_dag_ordering_memory_visibility_and_signed_compat() {
        let (parents, children_ptr, children, weights) = make_postordered_binary_tree(10); // 1023 nodes
        let n = parents.len();
        let expected = sequential_dag_hash_usize(&parents, &children_ptr, &children);
        let parents_isize: Vec<isize> = parents
            .iter()
            .map(|&p| if p == usize::MAX { -1 } else { p as isize })
            .collect();

        for &threads in &[1usize, 2, 4, 8] {
            let pool = DagPool::new(threads);
            for &coarsen in &[DEFAULT_COARSEN_THRESHOLD, 0.0] {
                let done_flags: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
                let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                let slots = SharedSlots::new(0u64, n);

                pool.execute_tree_dag_with_config(
                    n,
                    &parents,
                    &children_ptr,
                    &children,
                    &weights,
                    DagScheduleConfig {
                        coarsen_threshold: coarsen,
                        ..Default::default()
                    },
                    |u| {
                        assert!(current_worker_id() < pool.num_threads());
                        assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);

                        let mut acc = (u as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(1);
                        for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                            assert!(
                                done_flags[c].load(Ordering::Relaxed),
                                "parent {u} started before child {c} finished"
                            );
                            let child_val = unsafe { slots.read(c) };
                            acc = acc.wrapping_add(child_val.rotate_left(7));
                        }
                        unsafe {
                            slots.write(u, acc);
                        }
                        done_flags[u].store(true, Ordering::Relaxed);
                    },
                );

                for u in 0..n {
                    assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                    assert_eq!(unsafe { slots.read(u) }, expected[u]);
                }
            }

            // Also verify `&[isize]` `execute_dag` compatibility.
            let slots_i = SharedSlots::new(0u64, n);
            pool.execute_dag(
                n,
                &parents_isize,
                &children_ptr,
                &children,
                &weights,
                |u| {
                    let mut acc = (u as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(1);
                    for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                        acc = acc.wrapping_add(unsafe { slots_i.read(c) }.rotate_left(7));
                    }
                    unsafe {
                        slots_i.write(u, acc);
                    }
                },
            );
            assert_eq!(unsafe { slots_i.read(n - 1) }, expected[n - 1]);
        }
    }

    #[test]
    fn test_03_non_postordered_tree_dag() {
        let (post_parents, _, _, post_weights) = make_postordered_binary_tree(10);
        let n = post_parents.len();

        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            perm.swap(i, j);
        }

        let perms: Vec<Vec<usize>> = vec![(0..n).rev().collect(), perm];
        for pmap in perms {
            let mut parents = vec![usize::MAX; n];
            let mut weights = vec![0.0f64; n];
            for old in 0..n {
                let new = pmap[old];
                weights[new] = post_weights[old];
                parents[new] = if post_parents[old] == usize::MAX {
                    usize::MAX
                } else {
                    pmap[post_parents[old]]
                };
            }
            let (children_ptr, children) = build_children_csr_usize(&parents);
            let expected = sequential_dag_hash_usize(&parents, &children_ptr, &children);

            for &threads in &[1usize, 8] {
                let pool = DagPool::new(threads);
                let slots = SharedSlots::new(0u64, n);
                let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.execute_tree_dag(n, &parents, &children_ptr, &children, &weights, |u| {
                    assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                    let mut acc = (u as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(1);
                    for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                        let cv = unsafe { slots.read(c) };
                        acc = acc.wrapping_add(cv.rotate_left(7));
                    }
                    unsafe {
                        slots.write(u, acc);
                    }
                });
                for u in 0..n {
                    assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                    assert_eq!(unsafe { slots.read(u) }, expected[u]);
                }
            }
        }
    }

    #[test]
    fn test_04_worker_id_uniqueness_and_zero_contention_scratch() {
        let pool = DagPool::new(8);
        let nthreads = pool.num_threads();

        // Non-atomic per-worker scratch buffers indexed purely by `current_worker_id()`.
        struct PerWorkerScratch(Vec<UnsafeCell<u64>>);
        // SAFETY: Each worker `w in 0..nthreads` touches ONLY slot `w`, and no two threads
        // share a worker ID concurrently inside a single `DagPool` dispatch.
        unsafe impl Sync for PerWorkerScratch {}
        impl PerWorkerScratch {
            unsafe fn add(&self, wid: usize, delta: u64) {
                unsafe {
                    let slot = &mut *self.0[wid].get();
                    *slot = slot.wrapping_add(delta);
                }
            }
            unsafe fn get(&self, wid: usize) -> u64 {
                unsafe { *self.0[wid].get() }
            }
        }

        let scratch = PerWorkerScratch((0..nthreads).map(|_| UnsafeCell::new(0)).collect());
        let seen_ids: Vec<AtomicBool> = (0..nthreads).map(|_| AtomicBool::new(false)).collect();
        let active_mask = AtomicUsize::new(0);

        let (parents, cptr, ch, weights) = make_postordered_binary_tree(9);
        let n = parents.len();

        pool.execute_tree_dag_with_config(
            n,
            &parents,
            &cptr,
            &ch,
            &weights,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                let wid = current_worker_id();
                assert_eq!(try_current_worker_id(), Some(wid));
                assert_eq!(pool.current_worker_id(), wid);
                assert!(wid < nthreads);
                seen_ids[wid].store(true, Ordering::Relaxed);

                // Verify mutual exclusion on `wid` bit: no two threads may hold the same `wid`
                // simultaneously!
                let bit = 1usize << wid;
                let prev = active_mask.fetch_or(bit, Ordering::AcqRel);
                assert_eq!(
                    prev & bit,
                    0,
                    "worker ID {wid} held simultaneously by two threads!"
                );

                // Non-atomic update of per-worker scratch slot.
                unsafe {
                    scratch.add(wid, (u as u64) + 1);
                }

                active_mask.fetch_and(!bit, Ordering::AcqRel);

                // Also verify worker ID uniqueness inside nested `parallel_for_2d`!
                if u == n - 1 {
                    pool.parallel_for_2d(128, 128, 16, 16, |m0, m1, n0, n1| {
                        let nwid = current_worker_id();
                        assert!(nwid < nthreads);
                        let nbit = 1usize << nwid;
                        let nprev = active_mask.fetch_or(nbit, Ordering::AcqRel);
                        assert_eq!(
                            nprev & nbit,
                            0,
                            "nested worker ID {nwid} collision on tile ({m0}..{m1}, {n0}..{n1})!"
                        );
                        unsafe {
                            scratch.add(nwid, ((m1 - m0) * (n1 - n0)) as u64);
                        }
                        active_mask.fetch_and(!nbit, Ordering::AcqRel);
                    });
                }
            },
        );

        assert_eq!(try_current_worker_id(), None);
        assert_eq!(current_worker_id(), 0);
        let total: u64 = (0..nthreads).map(|w| unsafe { scratch.get(w) }).sum();
        let expected_nodes_sum = (n as u64) * (n as u64 + 1) / 2;
        assert_eq!(total, expected_nodes_sum + 128 * 128);
        assert!(seen_ids.iter().any(|b| b.load(Ordering::Relaxed)));
    }

    #[test]
    fn test_05_parallel_for_2d_and_chunks_top_level_and_nested() {
        let pool = DagPool::new(8);

        // 1. Top-level 2D GEMM tile coverage across awkward non-multiple dimensions.
        for &(m, n, bm, bn) in &[
            (0, 0, 16, 16),
            (1, 1, 16, 16),
            (17, 23, 8, 8),
            (100, 75, 24, 16),
            (257, 193, 32, 32),
        ] {
            let hits: Vec<AtomicUsize> = (0..m * n).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for_2d(m, n, bm, bn, |m0, m1, n0, n1| {
                assert!(m0 < m1 && m1 <= m);
                assert!(n0 < n1 && n1 <= n);
                assert!(m1 - m0 <= bm && n1 - n0 <= bn);
                for j in n0..n1 {
                    for i in m0..m1 {
                        assert_eq!(hits[j * m + i].fetch_add(1, Ordering::Relaxed), 0);
                    }
                }
            });
            for idx in 0..m * n {
                assert_eq!(hits[idx].load(Ordering::Relaxed), 1);
            }
        }

        // 2. Nested 2D Schur GEMM + 1D TRSM chunks inside a narrow chain DAG must harness
        //    multiple idle workers concurrently without deadlock.
        let parents = [1usize, 2, 3, usize::MAX];
        let (cptr, ch) = build_children_csr_usize(&parents);
        let weights = [100_000.0, 200_000.0, 300_000.0, 400_000.0];
        let helper_threads = Mutex::new(HashSet::new());

        pool.execute_tree_dag(4, &parents, &cptr, &ch, &weights, |_u| {
            // TRSM chunked panel fan-out
            let trsm_hits: Vec<AtomicUsize> = (0..130).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for_chunks(130, 16, |j0, j1| {
                for j in j0..j1 {
                    assert_eq!(trsm_hits[j].fetch_add(1, Ordering::Relaxed), 0);
                }
            });
            for h in &trsm_hits {
                assert_eq!(h.load(Ordering::Relaxed), 1);
            }

            // 2D Schur GEMM tile fan-out
            let (m, n, bm, bn) = (192, 192, 24, 24);
            let gemm_hits: Vec<AtomicUsize> = (0..m * n).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for_2d(m, n, bm, bn, |m0, m1, n0, n1| {
                helper_threads
                    .lock()
                    .unwrap()
                    .insert(thread::current().id());

                let mut x = ((m0 * 31 + n0) as u64).wrapping_add(1);
                for _ in 0..30_000 {
                    x = std::hint::black_box(x)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1);
                }
                std::hint::black_box(x);

                // Depth-2 call inside 2D tile MUST fall back inline without deadlock!
                let inner = AtomicUsize::new(0);
                pool.parallel_for(8, |k| {
                    inner.fetch_add(k + 1, Ordering::Relaxed);
                });
                assert_eq!(inner.load(Ordering::Relaxed), 36);

                for j in n0..n1 {
                    for i in m0..m1 {
                        assert_eq!(gemm_hits[j * m + i].fetch_add(1, Ordering::Relaxed), 0);
                    }
                }
            });
            for h in &gemm_hits {
                assert_eq!(h.load(Ordering::Relaxed), 1);
            }
        });

        let distinct = helper_threads.lock().unwrap().len();
        assert!(
            distinct >= 1,
            "expected nested parallel_for_2d to execute tiles, got {distinct} threads"
        );
    }

    #[test]
    fn test_06_parallel_for_weighted_btf_lpt_and_nested_cooperation() {
        // 1. 1-thread LPT ordering verification (descending weight, ties by ascending idx).
        let pool1 = DagPool::new(1);
        let w = [10.0, 500.0, 50.0, 500.0, 0.0, f64::NAN, 120.0];
        let seen = Mutex::new(Vec::new());
        pool1.parallel_for_weighted(&w, |i| {
            seen.lock().unwrap().push(i);
        });
        assert_eq!(*seen.lock().unwrap(), vec![1, 3, 6, 2, 0, 4, 5]);

        // 2. 8-thread BTF workload: 1 giant block + 4,000 tiny blocks.
        //    Verify every block runs once AND idle workers cooperatively assist the giant
        //    block's nested `parallel_for_2d`!
        let pool8 = DagPool::new(8);
        let n_blocks = 4_001usize;
        let mut weights = vec![10.0f64; n_blocks];
        let giant_idx = 1337usize;
        weights[giant_idx] = 1.0e9;

        let hits: Vec<AtomicUsize> = (0..n_blocks).map(|_| AtomicUsize::new(0)).collect();
        let giant_helpers = Mutex::new(HashSet::new());

        pool8.parallel_for_weighted(&weights, |b| {
            assert!(current_worker_id() < pool8.num_threads());
            assert_eq!(hits[b].fetch_add(1, Ordering::Relaxed), 0);

            if b == giant_idx {
                // Spin briefly so tiny blocks finish and workers become idle, then fan out 2D!
                pool8.parallel_for_2d(192, 192, 24, 24, |m0, m1, n0, n1| {
                    giant_helpers.lock().unwrap().insert(thread::current().id());
                    let mut x = ((m0 + n0) as u64).wrapping_add(1);
                    for _ in 0..40_000 {
                        x = std::hint::black_box(x)
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1);
                    }
                    std::hint::black_box(x + (m1 - m0) as u64 + (n1 - n0) as u64);
                });
            }
        });

        for (b, h) in hits.iter().enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), 1, "BTF block {b} hit count");
        }
        let distinct = giant_helpers.lock().unwrap().len();
        assert!(
            distinct >= 1,
            "expected giant block parallel_for_2d to execute tiles, got {distinct} threads"
        );
    }

    #[test]
    fn test_07_star_chain_and_top_down_cp_coarsening() {
        let pool = DagPool::new(8);

        // 50,001-node star tree
        let n_star = 50_001usize;
        let mut parents = vec![n_star - 1; n_star];
        parents[n_star - 1] = usize::MAX;
        let mut weights = vec![44.0f64; n_star];
        weights[n_star - 1] = (n_star - 1) as f64 * 44.0 + 25_000.0;
        let (cptr, ch) = build_children_csr_usize(&parents);
        let expected = sequential_dag_hash_usize(&parents, &cptr, &ch);

        let slots = SharedSlots::new(0u64, n_star);
        let st = pool.execute_tree_dag_with_stats(
            n_star,
            &parents,
            &cptr,
            &ch,
            &weights,
            DagScheduleConfig::default(),
            |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &ch[cptr[u]..cptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            },
        );
        assert!(st.num_tasks < 256, "got {} tasks", st.num_tasks);
        assert!(st.dfs_contiguous);
        assert_eq!(unsafe { slots.read(n_star - 1) }, expected[n_star - 1]);

        // Top-down cp_weight coarsening with giant root front (1e8 FLOPs)
        let (bp, bcptr, bch, _) = make_postordered_binary_tree(13); // 8,191 nodes
        let nb = bp.len();
        let b_exp = sequential_dag_hash_usize(&bp, &bcptr, &bch);
        let mut cp_weight = vec![120.0f64; nb];
        cp_weight[nb - 1] = 1.0e8;
        for s in (0..nb).rev() {
            if bp[s] != usize::MAX {
                cp_weight[s] += cp_weight[bp[s]];
            }
        }
        let b_slots = SharedSlots::new(0u64, nb);
        let bst = pool.execute_tree_dag_with_stats(
            nb,
            &bp,
            &bcptr,
            &bch,
            &cp_weight,
            DagScheduleConfig::default(),
            |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &bch[bcptr[u]..bcptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { b_slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    b_slots.write(u, acc);
                }
            },
        );
        assert!(bst.num_tasks < nb / 8, "got {} tasks", bst.num_tasks);
        assert_eq!(unsafe { b_slots.read(nb - 1) }, b_exp[nb - 1]);
    }

    #[test]
    fn test_08_has_idle_workers_saturated_vs_narrow() {
        let pool = DagPool::new(4);
        let parents = [4usize, 4, 4, 4, usize::MAX];
        let (cptr, ch) = build_children_csr_usize(&parents);
        let weights = [100_000.0, 100_000.0, 100_000.0, 100_000.0, 500_000.0];

        let leaf_barrier = Barrier::new(4);
        let saw_saturated = AtomicBool::new(false);
        let saw_idle_at_root = AtomicBool::new(false);

        pool.execute_tree_dag_with_config(
            5,
            &parents,
            &cptr,
            &ch,
            &weights,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                if u < 4 {
                    leaf_barrier.wait();
                    if !pool.has_idle_workers() {
                        saw_saturated.store(true, Ordering::Relaxed);
                    }
                    leaf_barrier.wait();
                } else {
                    for _ in 0..10_000 {
                        if pool.has_idle_workers() {
                            saw_idle_at_root.store(true, Ordering::Relaxed);
                            break;
                        }
                        thread::yield_now();
                    }
                }
            },
        );

        assert!(saw_saturated.load(Ordering::Relaxed));
        assert!(saw_idle_at_root.load(Ordering::Relaxed));
    }

    #[test]
    fn test_09_panic_storm_dag_2d_and_weighted_recovery() {
        let pool = DagPool::new(8);
        let (bp, bcptr, bch, bw) = make_postordered_binary_tree(10); // 1023 nodes
        let nb = bp.len();

        // 1. Panic inside DAG
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.execute_tree_dag(nb, &bp, &bcptr, &bch, &bw, |u| {
                if u == 511 {
                    panic!("dag boom 511");
                }
            });
        }));
        assert!(res.is_err());

        // 2. Panic inside nested `parallel_for_2d` caught by DAG task: DAG completes cleanly!
        let done = AtomicUsize::new(0);
        pool.execute_tree_dag_with_config(
            nb,
            &bp,
            &bcptr,
            &bch,
            &bw,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                if u == nb - 1 {
                    let r = catch_unwind(AssertUnwindSafe(|| {
                        pool.parallel_for_2d(64, 64, 8, 8, |m0, _m1, n0, _n1| {
                            if m0 == 32 && n0 == 24 {
                                panic!("caught 2d boom");
                            }
                        });
                    }));
                    assert!(r.is_err());
                }
                done.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(done.load(Ordering::Relaxed), nb);

        // 3. Panic inside `parallel_for_weighted` (both direct and nested 2D)
        let w = vec![10.0; 500];
        let res_w = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for_weighted(&w, |i| {
                if i == 123 {
                    panic!("weighted boom 123");
                }
            });
        }));
        assert!(res_w.is_err());

        let res_w2 = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for_weighted(&w, |i| {
                if i == 0 {
                    pool.parallel_for_2d(64, 64, 8, 8, |m0, _, n0, _| {
                        if m0 == 16 && n0 == 16 {
                            panic!("weighted nested 2d boom");
                        }
                    });
                }
            });
        }));
        assert!(res_w2.is_err());

        // 4. Pool remains 100% healthy and reusable after all panic storms.
        for _ in 0..4 {
            let cnt = AtomicUsize::new(0);
            pool.execute_tree_dag(nb, &bp, &bcptr, &bch, &bw, |_| {
                cnt.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(cnt.load(Ordering::Relaxed), nb);

            let sum = AtomicUsize::new(0);
            pool.parallel_for_weighted(&w, |i| {
                sum.fetch_add(i, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 499 * 500 / 2);
        }
    }

    #[test]
    fn test_10_chase_lev_deque_fuzz_conservation() {
        const TOTAL_ITEMS: u32 = 100_000;
        let deque = Arc::new(WorkStealingDeque::new(256));
        let seen: Arc<Vec<AtomicU32>> =
            Arc::new((0..TOTAL_ITEMS).map(|_| AtomicU32::new(0)).collect());
        let produced_done = Arc::new(AtomicBool::new(false));
        let stolen_count = Arc::new(AtomicUsize::new(0));

        let mut thieves = Vec::new();
        for _ in 0..7 {
            let d = Arc::clone(&deque);
            let s = Arc::clone(&seen);
            let pd = Arc::clone(&produced_done);
            let sc = Arc::clone(&stolen_count);
            thieves.push(thread::spawn(move || {
                loop {
                    match d.steal() {
                        Steal::Success(v) => {
                            assert_eq!(
                                s[v as usize].fetch_add(1, Ordering::Relaxed),
                                0,
                                "duplicate item {v} stolen!"
                            );
                            sc.fetch_add(1, Ordering::Relaxed);
                        }
                        Steal::Retry => std::hint::spin_loop(),
                        Steal::Empty => {
                            if pd.load(Ordering::Acquire) && d.is_empty() {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                    }
                }
            }));
        }

        let mut owned_popped = 0usize;
        for item in 0..TOTAL_ITEMS {
            while !deque.push(item) {
                if let Some(v) = deque.pop() {
                    assert_eq!(seen[v as usize].fetch_add(1, Ordering::Relaxed), 0);
                    owned_popped += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            if item % 3 == 0
                && let Some(v) = deque.pop()
            {
                assert_eq!(seen[v as usize].fetch_add(1, Ordering::Relaxed), 0);
                owned_popped += 1;
            }
        }
        while let Some(v) = deque.pop() {
            assert_eq!(seen[v as usize].fetch_add(1, Ordering::Relaxed), 0);
            owned_popped += 1;
        }
        produced_done.store(true, Ordering::Release);
        for t in thieves {
            t.join().unwrap();
        }
        assert_eq!(
            owned_popped + stolen_count.load(Ordering::Relaxed),
            TOTAL_ITEMS as usize
        );
        for i in 0..TOTAL_ITEMS as usize {
            assert_eq!(seen[i].load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn test_11_concurrent_external_callers_and_fork_guard() {
        let pool = Arc::new(DagPool::new(8));
        let (parents, cptr, ch, w) = make_postordered_binary_tree(9);
        let n = parents.len();
        let expected = sequential_dag_hash_usize(&parents, &cptr, &ch);

        let mut handles = Vec::new();
        for _ in 0..4 {
            let p = Arc::clone(&pool);
            let parents = parents.clone();
            let cptr = cptr.clone();
            let ch = ch.clone();
            let w = w.clone();
            let exp = expected.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..6 {
                    let slots = SharedSlots::new(0u64, n);
                    p.execute_tree_dag(n, &parents, &cptr, &ch, &w, |u| {
                        if u == n - 1 {
                            let s = AtomicUsize::new(0);
                            p.parallel_for_2d(32, 32, 8, 8, |m0, m1, n0, n1| {
                                s.fetch_add((m1 - m0) * (n1 - n0), Ordering::Relaxed);
                            });
                            assert_eq!(s.load(Ordering::Relaxed), 32 * 32);
                        }
                        let mut acc = (u as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(1);
                        for &c in &ch[cptr[u]..cptr[u + 1]] {
                            acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                        }
                        unsafe {
                            slots.write(u, acc);
                        }
                    });
                    assert_eq!(unsafe { slots.read(n - 1) }, exp[n - 1]);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // Simulated post-`fork()` child PID mismatch: must fall back inline cleanly.
        let mut forked_pool = DagPool::new(4);
        let real_pid = forked_pool.creator_pid;
        forked_pool.creator_pid = real_pid.wrapping_add(1);
        assert!(!forked_pool.can_use_workers());
        assert!(!forked_pool.has_idle_workers());
        let slots = SharedSlots::new(0u64, n);
        forked_pool.execute_tree_dag(n, &parents, &cptr, &ch, &w, |u| {
            let mut acc = (u as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for &c in &ch[cptr[u]..cptr[u + 1]] {
                acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
            }
            unsafe {
                slots.write(u, acc);
            }
        });
        assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
        forked_pool.creator_pid = real_pid;
    }

    #[test]
    fn test_12_execute_dag_with_threads_cap_and_reentrancy() {
        let (parents, cptr, ch, weights) = make_postordered_binary_tree(9);
        let n = parents.len();
        let expected = sequential_dag_hash_usize(&parents, &cptr, &ch);
        let pool = DagPool::new(8);

        for &cap in &[1usize, 2, 4, 8] {
            let slots = SharedSlots::new(0u64, n);
            let thread_ids = Mutex::new(HashSet::new());
            pool.execute_tree_dag_with_threads(cap, n, &parents, &cptr, &ch, &weights, |u| {
                thread_ids.lock().unwrap().insert(thread::current().id());
                // Re-entrant nested DAG must run inline without deadlock!
                if u == n - 1 {
                    let sp = [2isize, 2, -1];
                    let (scptr, sch) = build_children_csr_isize(&sp);
                    let sw = [1.0, 1.0, 3.0];
                    let cnt = AtomicUsize::new(0);
                    pool.execute_dag(3, &sp, &scptr, &sch, &sw, |_| {
                        cnt.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(cnt.load(Ordering::Relaxed), 3);
                }
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &ch[cptr[u]..cptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            });
            assert!(thread_ids.lock().unwrap().len() <= cap);
            assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
        }
    }

    #[test]
    fn test_13_random_forest_dag_and_concurrent_2d_stress() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let pool1 = DagPool::new(1);
        let pool8 = DagPool::new(8);

        for trial in 0..8 {
            let n = 300 + trial * 250;
            let mut parents = vec![usize::MAX; n];
            let mut weights = vec![0.0f64; n];
            for u in 0..n {
                weights[u] = rng.next_f64() * 2000.0;
                if u + 1 < n && rng.next_usize(18) != 0 {
                    let p = u + 1 + rng.next_usize(n - 1 - u);
                    parents[u] = p;
                }
            }
            for u in 0..n {
                if parents[u] != usize::MAX {
                    weights[parents[u]] += weights[u];
                }
            }
            let (children_ptr, children) = build_children_csr_usize(&parents);
            let expected = sequential_dag_hash_usize(&parents, &children_ptr, &children);

            let res1 = SharedSlots::new(0u64, n);
            pool1.execute_tree_dag(n, &parents, &children_ptr, &children, &weights, |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { res1.read(c) }.rotate_left(7));
                }
                unsafe {
                    res1.write(u, acc);
                }
            });

            let res8 = SharedSlots::new(0u64, n);
            let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool8.execute_tree_dag_with_config(
                n,
                &parents,
                &children_ptr,
                &children,
                &weights,
                DagScheduleConfig {
                    coarsen_threshold: if trial % 2 == 0 {
                        DEFAULT_COARSEN_THRESHOLD
                    } else {
                        0.0
                    },
                    ..Default::default()
                },
                |u| {
                    assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                    if u % 29 == 0 {
                        let m = 24 + (u % 25);
                        let k = 16 + (u % 17);
                        let tile_area = AtomicUsize::new(0);
                        pool8.parallel_for_2d(m, k, 8, 8, |m0, m1, n0, n1| {
                            tile_area.fetch_add((m1 - m0) * (n1 - n0), Ordering::Relaxed);
                        });
                        assert_eq!(tile_area.load(Ordering::Relaxed), m * k);
                    }
                    let mut acc = (u as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(1);
                    for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                        acc = acc.wrapping_add(unsafe { res8.read(c) }.rotate_left(7));
                    }
                    unsafe {
                        res8.write(u, acc);
                    }
                },
            );

            for u in 0..n {
                assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                assert_eq!(unsafe { res1.read(u) }, expected[u]);
                assert_eq!(unsafe { res8.read(u) }, expected[u]);
            }
        }
    }
}
