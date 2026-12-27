//! Reusable 64-byte aligned frontal buffers, contribution-block recycling pools,
//! lock-free disjoint-slot containers, and zero-allocation `FactorWorkspace` for
//! unsymmetric multifrontal LU (`PAQ = LU`) and repeated `refactor_values()`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::matrix::CscMatrix;
use crate::numeric::multifrontal::{FrontLuData, LuFactors};
use crate::parallel::DagPool;
use crate::types::LuError;

// ============================================================================
// Memory Budget & Pool Tuning Constants
// ============================================================================

/// Default hard upper limit on any single frontal matrix (`ld * n_f * 8` bytes): 4 GiB.
pub const DEFAULT_MAX_FRONT_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Minimum rectangular contribution-block element count (512 KiB) eligible for shared
/// `CbBufferPool` recycling.
pub(crate) const CB_POOL_MIN_ELEMS: usize = 65_536;

/// Maximum rectangular contribution-block element count (512 MiB) cached in `CbBufferPool`.
pub(crate) const CB_POOL_MAX_ELEMS: usize = 64 * 1024 * 1024;

/// Maximum small CB buffer size (128 KiB) recycled in per-thread `FrontWorkspace::cb_freelist`.
pub(crate) const TLS_CB_FREELIST_MAX_BYTES: usize = 128 * 1024;

/// Maximum cached small CB buffers per thread.
pub(crate) const TLS_CB_FREELIST_CAP: usize = 8;

/// Number of consecutive small fronts before shrinking an oversized per-thread front buffer.
pub(crate) const SHRINK_COOLDOWN_FRONTS: usize = 12;

/// Maximum total bytes retained across `factor()` calls in global CB / large-front caches.
/// Keeps RSS strictly bounded while eliminating Windows `VirtualFree` TLB shootdowns and
/// demand-zero page faults across repeated `refactor_values()` calls.
pub(crate) const GLOBAL_CB_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const CALLER_ROOT_RETAIN_MAX_BYTES: usize = 64 * 1024 * 1024;

// ============================================================================
// 64-Byte Aligned Fallible Front Buffer
// ============================================================================

/// 64-byte aligned, fallible, reusable dense frontal matrix slab for AVX-512 kernels.
///
/// Reusing pre-faulted allocations eliminates Windows `VirtualAlloc` demand-zero page faults
/// and `VirtualFree` cross-core TLB shootdowns, while enforcing `max_front_bytes` and returning
/// `LuError::AllocationFailed` instead of aborting.
pub struct AlignedFrontBuffer {
    ptr: NonNull<f64>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedFrontBuffer` uniquely owns its heap allocation of `f64`.
unsafe impl Send for AlignedFrontBuffer {}
unsafe impl Sync for AlignedFrontBuffer {}

impl Default for AlignedFrontBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AlignedFrontBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedFrontBuffer")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .finish()
    }
}

impl AlignedFrontBuffer {
    /// Cache-line and AVX-512 ZMM alignment (64 bytes = 8 `f64`s).
    pub const ALIGN: usize = 64;

    /// Construct an empty buffer with zero allocation.
    #[inline]
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.cap.saturating_mul(size_of::<f64>())
    }

    /// Ensure capacity for at least `needed` initialized `f64` elements, enforcing
    /// `max_front_bytes` and returning `LuError::AllocationFailed` on budget breach or OOM.
    pub fn try_ensure_len(&mut self, needed: usize, max_front_bytes: usize) -> Result<(), LuError> {
        let req_bytes = needed.checked_mul(size_of::<f64>()).ok_or_else(|| {
            LuError::AllocationFailed(format!(
                "frontal buffer byte count overflow for {needed} f64 elements"
            ))
        })?;
        if req_bytes > max_front_bytes {
            return Err(LuError::AllocationFailed(format!(
                "front memory budget exceeded: {:.2} MiB > limit {:.2} MiB",
                (req_bytes as f64) / (1024.0 * 1024.0),
                (max_front_bytes as f64) / (1024.0 * 1024.0),
            )));
        }

        if needed > self.cap {
            let max_elems = max_front_bytes / size_of::<f64>();
            let grown = self
                .cap
                .saturating_add(self.cap / 2)
                .max(needed)
                .min(max_elems);
            let mut new_cap = (grown.saturating_add(7)) & !7;
            if new_cap > max_elems || new_cap < needed {
                new_cap = needed.saturating_add(7) & !7;
                if new_cap > max_elems {
                    new_cap = needed;
                }
            }
            let alloc_bytes = new_cap.checked_mul(size_of::<f64>()).ok_or_else(|| {
                LuError::AllocationFailed("frontal buffer layout size overflow".into())
            })?;
            let layout = Layout::from_size_align(alloc_bytes, Self::ALIGN).map_err(|e| {
                LuError::AllocationFailed(format!("invalid frontal buffer layout: {e}"))
            })?;
            // SAFETY: `alloc_bytes > 0` (since `needed > self.cap >= 0`) and `Self::ALIGN == 64`.
            let raw = unsafe { alloc_zeroed(layout) as *mut f64 };
            let Some(new_ptr) = NonNull::new(raw) else {
                return Err(LuError::AllocationFailed(format!(
                    "allocator OOM requesting {:.2} MiB for frontal matrix",
                    (alloc_bytes as f64) / (1024.0 * 1024.0)
                )));
            };

            if self.cap > 0 {
                let old_layout = Layout::from_size_align(self.cap * size_of::<f64>(), Self::ALIGN)
                    .expect("previous AlignedFrontBuffer layout valid");
                // SAFETY: `self.ptr` was allocated with `old_layout`.
                unsafe {
                    dealloc(self.ptr.as_ptr() as *mut u8, old_layout);
                }
            }
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        self.len = needed;
        Ok(())
    }

    /// Release the backing slab if its capacity exceeds `max_elems`.
    pub fn shrink_to(&mut self, max_elems: usize) {
        if self.cap <= max_elems {
            return;
        }
        if self.cap > 0 {
            let old_layout = Layout::from_size_align(self.cap * size_of::<f64>(), Self::ALIGN)
                .expect("AlignedFrontBuffer shrink layout valid");
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, old_layout);
            }
        }
        self.ptr = NonNull::dangling();
        self.len = 0;
        self.cap = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `0..self.len` is valid and initialized (zero-initialized on allocation).
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `0..self.len` is valid, initialized, and uniquely borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedFrontBuffer {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Layout::from_size_align(self.cap * size_of::<f64>(), Self::ALIGN)
                .expect("AlignedFrontBuffer drop layout valid");
            // SAFETY: `self.ptr` was allocated with `layout`.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

// ============================================================================
// Safe Disjoint-Slot Container & Raw Pointer Wrappers
// ============================================================================

/// Disjoint-index parallel vector wrapper allowing zero-allocation ownership transfer
/// into and out of parallel DAG execution without per-supernode mutexes.
pub(crate) struct DisjointVec<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: `DisjointVec<T>` uniquely owns its backing `Vec<T>`; callers guarantee
// strictly disjoint per-index access and DAG happens-before synchronization.
unsafe impl<T: Send> Send for DisjointVec<T> {}
unsafe impl<T: Send> Sync for DisjointVec<T> {}

impl<T> DisjointVec<T> {
    #[inline]
    pub(crate) fn from_vec(mut vec: Vec<T>) -> Self {
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        std::mem::forget(vec);
        Self { ptr, len, cap }
    }

    /// Mutable reference to disjoint slot `idx`.
    ///
    /// # Safety
    /// Caller guarantees `idx < self.len` and exclusive access to slot `idx`.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slot_mut(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        unsafe { &mut *self.ptr.add(idx) }
    }

    /// Write `val` to disjoint slot `idx`.
    ///
    /// # Safety
    /// Caller guarantees `idx < self.len` and exclusive access to slot `idx`.
    #[inline(always)]
    pub(crate) unsafe fn write(&self, idx: usize, val: T) {
        debug_assert!(idx < self.len);
        unsafe {
            *self.ptr.add(idx) = val;
        }
    }

    /// Take the value out of disjoint slot `idx`, replacing it with `T::default()`.
    ///
    /// # Safety
    /// Caller guarantees `idx < self.len` and exclusive access strictly after any write.
    #[inline(always)]
    pub(crate) unsafe fn take(&self, idx: usize) -> T
    where
        T: Default,
    {
        debug_assert!(idx < self.len);
        unsafe { std::mem::take(&mut *self.ptr.add(idx)) }
    }

    /// Reconstruct the owned `Vec<T>` after all parallel work has joined (O(1), zero alloc).
    #[inline]
    pub(crate) fn into_vec(self) -> Vec<T> {
        let ptr = self.ptr;
        let len = self.len;
        let cap = self.cap;
        std::mem::forget(self);
        // SAFETY: `(ptr, len, cap)` came from `from_vec` and `self` is forgotten.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T> Drop for DisjointVec<T> {
    fn drop(&mut self) {
        // SAFETY: Panic-safe reclamation if `into_vec` was not called.
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SyncMutPtr(pub(crate) *mut f64);

// SAFETY: Callers guarantee strictly disjoint ranges per parallel task.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl SyncMutPtr {
    #[inline(always)]
    pub(crate) fn as_ptr(self) -> *mut f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SyncConstPtr(pub(crate) *const f64);

// SAFETY: Read-only pointer valid across synchronous parallel execution.
unsafe impl Send for SyncConstPtr {}
unsafe impl Sync for SyncConstPtr {}

impl SyncConstPtr {
    #[inline(always)]
    pub(crate) fn as_ptr(self) -> *const f64 {
        self.0
    }
}

// ============================================================================
// Contribution-Block & Large-Front Recycling Pools
// ============================================================================

static GLOBAL_CB_POOL: Mutex<Vec<Vec<f64>>> = Mutex::new(Vec::new());
static GLOBAL_LARGE_FRONT_POOL: Mutex<Vec<AlignedFrontBuffer>> = Mutex::new(Vec::new());

/// Thread-safe recycling pool for dense rectangular contribution blocks (`>= 512 KiB`).
pub(crate) struct CbBufferPool {
    buffers: Mutex<Vec<Vec<f64>>>,
    max_cached: usize,
}

impl CbBufferPool {
    pub(crate) fn new(max_cached: usize) -> Self {
        let mut seeded = {
            let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        };
        if seeded.capacity() < max_cached {
            seeded.reserve(max_cached - seeded.len());
        }
        Self {
            buffers: Mutex::new(seeded),
            max_cached,
        }
    }

    pub(crate) fn return_to_global(self) {
        let local = self.buffers.into_inner().unwrap_or_else(|e| e.into_inner());
        if local.is_empty() {
            return;
        }
        let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global
            .iter()
            .map(|v| v.capacity().saturating_mul(size_of::<f64>()))
            .sum();
        for mut buf in local {
            let bytes = buf.capacity().saturating_mul(size_of::<f64>());
            if global.len() < self.max_cached
                && bytes <= GLOBAL_CB_CACHE_MAX_BYTES
                && total_bytes.saturating_add(bytes) <= GLOBAL_CB_CACHE_MAX_BYTES
            {
                buf.clear();
                total_bytes += bytes;
                global.push(buf);
            }
        }
    }

    pub(crate) fn try_acquire_with_capacity(&self, req_len: usize) -> Result<Vec<f64>, LuError> {
        if req_len >= CB_POOL_MIN_ELEMS {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let mut best_idx = None;
            let mut best_cap = usize::MAX;
            let max_ok = req_len.saturating_mul(5) / 2;
            for (i, v) in pool.iter().enumerate() {
                let cap = v.capacity();
                if cap >= req_len && cap <= max_ok && cap < best_cap {
                    best_cap = cap;
                    best_idx = Some(i);
                }
            }
            if let Some(i) = best_idx {
                let mut v = pool.swap_remove(i);
                v.clear();
                return Ok(v);
            }
        }

        let mut v = Vec::new();
        v.try_reserve_exact(req_len).map_err(|_| {
            LuError::AllocationFailed(format!(
                "allocator OOM for contribution block ({:.2} MiB)",
                (req_len as f64 * 8.0) / (1024.0 * 1024.0)
            ))
        })?;
        Ok(v)
    }

    pub(crate) fn release(&self, mut buf: Vec<f64>) {
        let cap = buf.capacity();
        if cap >= CB_POOL_MIN_ELEMS && cap <= CB_POOL_MAX_ELEMS {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_cached {
                buf.clear();
                pool.push(buf);
            }
        }
    }
}

/// Thread-safe recycling pool of `AlignedFrontBuffer`s for single-child `DirectDense` handoff.
pub(crate) struct LargeFrontPool {
    buffers: Mutex<Vec<AlignedFrontBuffer>>,
    max_cached: usize,
}

impl LargeFrontPool {
    pub(crate) fn new(max_cached: usize) -> Self {
        let mut seeded = {
            let mut global = GLOBAL_LARGE_FRONT_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        };
        if seeded.capacity() < max_cached {
            seeded.reserve(max_cached - seeded.len());
        }
        Self {
            buffers: Mutex::new(seeded),
            max_cached,
        }
    }

    pub(crate) fn return_to_global(self) {
        let local = self.buffers.into_inner().unwrap_or_else(|e| e.into_inner());
        if local.is_empty() {
            return;
        }
        let mut global = GLOBAL_LARGE_FRONT_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global.iter().map(|b| b.capacity_bytes()).sum();
        for buf in local {
            let bytes = buf.capacity_bytes();
            if global.len() < self.max_cached
                && bytes <= GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES
                && total_bytes.saturating_add(bytes) <= GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES
            {
                total_bytes += bytes;
                global.push(buf);
            }
        }
    }

    pub(crate) fn acquire_best_fit(&self, min_elems: usize) -> Option<AlignedFrontBuffer> {
        let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let mut best_idx = None;
        let mut best_cap = usize::MAX;
        let max_ok = min_elems.saturating_mul(3);
        for (i, b) in pool.iter().enumerate() {
            let cap = b.capacity();
            if cap >= min_elems && cap <= max_ok && cap < best_cap {
                best_cap = cap;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| pool.swap_remove(i))
    }

    pub(crate) fn release(&self, buf: AlignedFrontBuffer) {
        if buf.capacity_bytes() >= 1024 * 1024 {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_cached {
                pool.push(buf);
            }
        }
    }
}

// ============================================================================
// Child Contribution Block Handoff & Per-Thread FrontWorkspace
// ============================================================================

/// Representation of a child's unsymmetric rectangular Schur complement handed to its parent.
#[derive(Debug)]
pub(crate) enum ChildHandoff {
    /// Dense column-major `m_cb x n_cb` contribution block (stride `m_cb`).
    Packed {
        /// Delayed global postorder row indices (length `num_delayed`; empty on fast path).
        delayed_rows: Vec<usize>,
        /// Delayed global postorder col indices (length `num_delayed`; empty on fast path).
        delayed_cols: Vec<usize>,
        /// Dense column-major values (`len == m_cb * n_cb`).
        data: Vec<f64>,
        m_cb: usize,
        n_cb: usize,
        num_delayed: usize,
    },
    /// Zero-pack / zero-copy direct handoff of child's `AlignedFrontBuffer` to its unique parent.
    /// Emitted only when `num_delayed == 0` and parent has 1 child.
    DirectDense {
        buf: AlignedFrontBuffer,
        ld: usize,
        /// Linear element offset `(r0 + c0 * ld)` of `(0, 0)` of the `m_cb x n_cb` block inside `buf`.
        offset: usize,
        m_cb: usize,
        n_cb: usize,
    },
}

/// Per-thread reusable scratch arena eliminating hot-loop heap allocations.
pub(crate) struct FrontWorkspace {
    pub(crate) front: AlignedFrontBuffer,
    pub(crate) child_delayed_offsets: Vec<usize>,
    pub(crate) map_buf: Vec<usize>,
    pub(crate) piv_buf: Vec<usize>,
    pub(crate) child_blocks: Vec<(usize, ChildHandoff)>,
    pub(crate) cb_freelist: Vec<Vec<f64>>,
    pub(crate) soft_retain_bytes: usize,
    pub(crate) oversized_idle_fronts: usize,
    pub(crate) last_front_bytes: usize,
}

impl Default for FrontWorkspace {
    fn default() -> Self {
        Self::new(8 * 1024 * 1024)
    }
}

impl FrontWorkspace {
    pub(crate) fn new(soft_retain_bytes: usize) -> Self {
        Self {
            front: AlignedFrontBuffer::new(),
            child_delayed_offsets: Vec::new(),
            map_buf: Vec::new(),
            piv_buf: Vec::new(),
            child_blocks: Vec::new(),
            cb_freelist: Vec::with_capacity(TLS_CB_FREELIST_CAP),
            soft_retain_bytes,
            oversized_idle_fronts: 0,
            last_front_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn configure(&mut self, soft_retain_bytes: usize) {
        self.soft_retain_bytes = soft_retain_bytes;
    }

    /// Ensure `self.front` has capacity for `ld * n_f` elements within `max_front_bytes`.
    pub(crate) fn prepare_front(
        &mut self,
        ld: usize,
        n_f: usize,
        max_front_bytes: usize,
        large_front_pool: &LargeFrontPool,
    ) -> Result<(), LuError> {
        let front_elems = ld.checked_mul(n_f).ok_or_else(|| {
            LuError::AllocationFailed(format!("front dims {ld}x{n_f} overflow usize"))
        })?;
        let front_bytes = front_elems.checked_mul(size_of::<f64>()).ok_or_else(|| {
            LuError::AllocationFailed(format!("front dims {ld}x{n_f} byte count overflows"))
        })?;
        if front_bytes > max_front_bytes {
            return Err(LuError::AllocationFailed(format!(
                "front memory budget exceeded: {ld}x{n_f} requires {:.2} MiB > limit {:.2} MiB",
                (front_bytes as f64) / (1024.0 * 1024.0),
                (max_front_bytes as f64) / (1024.0 * 1024.0),
            )));
        }

        self.last_front_bytes = front_bytes;
        if front_bytes > self.soft_retain_bytes {
            self.oversized_idle_fronts = 0;
        }

        if self.front.capacity() < front_elems && front_bytes >= 1024 * 1024 {
            if let Some(pooled) = large_front_pool.acquire_best_fit(front_elems) {
                let old = std::mem::replace(&mut self.front, pooled);
                large_front_pool.release(old);
            }
        }

        self.front.try_ensure_len(front_elems, max_front_bytes)
    }

    #[inline]
    pub(crate) fn acquire_cb_buf(
        &mut self,
        needed: usize,
        cb_pool: &CbBufferPool,
    ) -> Result<Vec<f64>, LuError> {
        if needed < CB_POOL_MIN_ELEMS {
            if let Some(pos) = self
                .cb_freelist
                .iter()
                .enumerate()
                .filter(|(_, v)| {
                    v.capacity() >= needed && v.capacity() <= needed.saturating_mul(4).max(256)
                })
                .min_by_key(|(_, v)| v.capacity())
                .map(|(idx, _)| idx)
            {
                let mut buf = self.cb_freelist.swap_remove(pos);
                buf.clear();
                return Ok(buf);
            }
        }
        cb_pool.try_acquire_with_capacity(needed)
    }

    #[inline]
    pub(crate) fn recycle_cb_buf(&mut self, mut buf: Vec<f64>, cb_pool: &CbBufferPool) {
        let cap = buf.capacity();
        if cap == 0 {
            return;
        }
        if cap >= CB_POOL_MIN_ELEMS {
            cb_pool.release(buf);
        } else if cap * size_of::<f64>() <= TLS_CB_FREELIST_MAX_BYTES
            && self.cb_freelist.len() < TLS_CB_FREELIST_CAP
        {
            buf.clear();
            self.cb_freelist.push(buf);
        }
    }

    #[inline]
    pub(crate) fn trim_to_cap(&mut self, cap_bytes: usize) {
        let cap_elems = cap_bytes / size_of::<f64>();
        if self.front.capacity() > cap_elems {
            self.front.shrink_to(cap_elems);
            self.oversized_idle_fronts = 0;
        }
    }

    #[inline]
    pub(crate) fn release_and_trim(&mut self) {
        let soft_elems = self.soft_retain_bytes / size_of::<f64>();
        if self.front.capacity() > soft_elems {
            if self.last_front_bytes <= self.soft_retain_bytes {
                self.oversized_idle_fronts += 1;
            }
            if self.oversized_idle_fronts >= SHRINK_COOLDOWN_FRONTS {
                self.front.shrink_to(soft_elems);
                self.oversized_idle_fronts = 0;
            }
        }
    }
}

thread_local! {
    pub(crate) static TLS_FRONT_WS: RefCell<FrontWorkspace> = RefCell::new(FrontWorkspace::default());
}

/// Shared cross-thread abort guard so OOM or singularity in any worker cancels remaining
/// DAG nodes cleanly without panicking or deadlocking.
pub(crate) struct AbortGuard {
    aborted: AtomicBool,
    first_error: Mutex<Option<LuError>>,
}

impl AbortGuard {
    pub(crate) fn new() -> Self {
        Self {
            aborted: AtomicBool::new(false),
            first_error: Mutex::new(None),
        }
    }

    #[inline]
    pub(crate) fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    pub(crate) fn record_error(&self, err: LuError) {
        self.aborted.store(true, Ordering::Release);
        let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    pub(crate) fn take_error(&self) -> Option<LuError> {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

/// Per-supernode statistics aggregated lock-free after DAG completion.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LocalFrontStats {
    pub(crate) factored: bool,
    pub(crate) nnz_l: usize,
    pub(crate) nnz_u: usize,
    pub(crate) m_f: usize,
    pub(crate) n_f: usize,
    pub(crate) k_elim: usize,
    pub(crate) delayed_pivots: usize,
    pub(crate) tiny_pivots: usize,
    pub(crate) flops: f64,
}

// ============================================================================
// Cached O(nnz) Unsymmetric Scatter Map (Zero Binary Search During Refactor)
// ============================================================================

/// Precomputed partition of original matrix nonzeros into per-supernode lower+diag
/// (`F11 + F21`, indexed by postordered column) and strictly upper-right (`F12`, indexed
/// by postordered row) scatter maps.
///
/// Built once per `(pattern, SymbolicLu)` and reused across `refactor_values()` with
/// zero heap allocations and zero binary searches!
#[derive(Clone, Debug, Default)]
pub struct UnsymPermMap {
    pub n: usize,
    pub nnz_a: usize,
    /// Postorder column pointers (`len == n + 1`) for entries `new_r >= col_start(sn(new_c))`.
    pub lower_col_ptr: Vec<usize>,
    /// Base local row offset inside supernode `sn(new_c)` (`< base_k` for `F11`, `>= base_k` for `F21`).
    pub lower_local_row: Vec<u32>,
    /// Postorder row index `new_r` (for fused scaling `perm_row_scale[new_r] * perm_col_scale[new_c]`).
    pub lower_new_row: Vec<u32>,
    /// Index into original `A.values`.
    pub lower_val_map: Vec<usize>,

    /// Postorder row pointers (`len == n + 1`) for entries `new_c >= col_end(sn(new_r))` (`F12`).
    pub upper_row_ptr: Vec<usize>,
    /// Base local col offset inside supernode `sn(new_r)` (always `>= base_k`).
    pub upper_local_col: Vec<u32>,
    /// Postorder col index `new_c` (for fused scaling).
    pub upper_new_col: Vec<u32>,
    /// Index into original `A.values`.
    pub upper_val_map: Vec<usize>,
}

#[derive(Clone, Copy)]
struct SyncMutU32(*mut u32);
unsafe impl Send for SyncMutU32 {}
unsafe impl Sync for SyncMutU32 {}
impl SyncMutU32 {
    #[inline(always)]
    fn as_ptr(self) -> *mut u32 {
        self.0
    }
}

thread_local! {
    /// Reusable per-thread `u32` marker table (`u32::MAX` invariant between supernodes)
    /// eliminating all binary searches in `UnsymPermMap::build` / `build_par`.
    static TLS_POS_MAP: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

impl UnsymPermMap {
    /// Build the exact two-part scatter map for `B[new_r, new_c] = A[perm_r[new_r], perm_c[new_c]]`
    /// sequentially with O(1) supernode marker lookups (zero binary searches).
    pub fn build(
        mat: &CscMatrix,
        perm_r: &[usize],
        perm_c: &[usize],
        snode_col_ptr: &[usize],
        snode_row_ptr: &[usize],
        snode_row_idx: &[usize],
    ) -> Result<Self, LuError> {
        Self::build_impl(
            mat,
            perm_r,
            perm_c,
            snode_col_ptr,
            snode_row_ptr,
            snode_row_idx,
            None,
        )
    }

    /// Parallel variant of [`UnsymPermMap::build`] using `pool` across supernodes for large
    /// matrices (`nnz >= 64_000`), with O(1) supernode marker lookups and zero binary searches.
    pub fn build_par(
        mat: &CscMatrix,
        perm_r: &[usize],
        perm_c: &[usize],
        snode_col_ptr: &[usize],
        snode_row_ptr: &[usize],
        snode_row_idx: &[usize],
        pool: &DagPool,
    ) -> Result<Self, LuError> {
        let p = if pool.num_threads() > 1 && mat.nnz() >= 64_000 {
            Some(pool)
        } else {
            None
        };
        Self::build_impl(
            mat,
            perm_r,
            perm_c,
            snode_col_ptr,
            snode_row_ptr,
            snode_row_idx,
            p,
        )
    }

    fn build_impl(
        mat: &CscMatrix,
        perm_r: &[usize],
        perm_c: &[usize],
        snode_col_ptr: &[usize],
        snode_row_ptr: &[usize],
        snode_row_idx: &[usize],
        pool: Option<&DagPool>,
    ) -> Result<Self, LuError> {
        let n = mat.n_cols;
        let nnz = mat.nnz();
        let num_sn = snode_col_ptr.len().saturating_sub(1);
        if perm_r.len() != n || perm_c.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "UnsymPermMap::build: perm_r={}, perm_c={}, expected n={n}",
                perm_r.len(),
                perm_c.len()
            )));
        }

        // Invert permutations into compact u32 tables.
        let mut inv_perm_r = vec![u32::MAX; n];
        let mut inv_perm_c = vec![u32::MAX; n];
        for new_i in 0..n {
            let or = perm_r[new_i];
            let oc = perm_c[new_i];
            if or >= n || oc >= n {
                return Err(LuError::InvalidOption("permutation index out of bounds".into()));
            }
            inv_perm_r[or] = new_i as u32;
            inv_perm_c[oc] = new_i as u32;
        }

        // Map each postorder index -> col_start of its owning supernode (eliminates extra indirection).
        let mut col_start_of = vec![0u32; n];
        for s in 0..num_sn {
            let cs = snode_col_ptr[s] as u32;
            for c in snode_col_ptr[s]..snode_col_ptr[s + 1] {
                col_start_of[c] = cs;
            }
        }

        // Pass 1: count entries per lower column (`new_c`) and upper row (`new_r`).
        let mut lower_counts = vec![0u32; n];
        let mut upper_counts = vec![0u32; n];
        let col_ptr = &mat.col_ptr;
        let row_idx = &mat.row_idx;
        for old_c in 0..n {
            let new_c = inv_perm_c[old_c] as usize;
            let col_start_c = col_start_of[new_c];
            let mut lc = 0u32;
            for k in col_ptr[old_c]..col_ptr[old_c + 1] {
                let new_r = unsafe { *inv_perm_r.get_unchecked(*row_idx.get_unchecked(k)) };
                if new_r >= col_start_c {
                    lc += 1;
                } else {
                    unsafe {
                        *upper_counts.get_unchecked_mut(new_r as usize) += 1;
                    }
                }
            }
            lower_counts[new_c] = lc;
        }

        let mut lower_col_ptr = vec![0usize; n + 1];
        let mut upper_row_ptr = vec![0usize; n + 1];
        for i in 0..n {
            lower_col_ptr[i + 1] = lower_col_ptr[i] + lower_counts[i] as usize;
            upper_row_ptr[i + 1] = upper_row_ptr[i] + upper_counts[i] as usize;
        }
        let nnz_low = lower_col_ptr[n];
        let nnz_up = upper_row_ptr[n];
        debug_assert_eq!(nnz_low + nnz_up, nnz);

        let mut lower_new_row = vec![0u32; nnz_low];
        let mut lower_val_map = vec![0usize; nnz_low];
        let mut upper_new_col = vec![0u32; nnz_up];
        let mut upper_val_map = vec![0usize; nnz_up];

        // Pass 2: scatter `(new_r, k)` into lower columns and `(new_c, k)` into upper rows (zero binary search!).
        let mut up_cur = upper_row_ptr[..n].to_vec();
        for old_c in 0..n {
            let new_c = inv_perm_c[old_c] as usize;
            let col_start_c = col_start_of[new_c];
            let mut ldst = lower_col_ptr[new_c];
            for k in col_ptr[old_c]..col_ptr[old_c + 1] {
                let new_r = unsafe { *inv_perm_r.get_unchecked(*row_idx.get_unchecked(k)) };
                if new_r >= col_start_c {
                    unsafe {
                        *lower_new_row.get_unchecked_mut(ldst) = new_r;
                        *lower_val_map.get_unchecked_mut(ldst) = k;
                    }
                    ldst += 1;
                } else {
                    let nr = new_r as usize;
                    let udst = unsafe { *up_cur.get_unchecked(nr) };
                    unsafe {
                        *upper_new_col.get_unchecked_mut(udst) = new_c as u32;
                        *upper_val_map.get_unchecked_mut(udst) = k;
                        *up_cur.get_unchecked_mut(nr) = udst + 1;
                    }
                }
            }
        }

        // Pass 3: resolve exact base local offsets per supernode in O(1) per entry using
        // thread-local marker arrays (parallel across supernode chunks when large).
        let mut lower_local_row = vec![0u32; nnz_low];
        let mut upper_local_col = vec![0u32; nnz_up];

        let resolve_sn_range = |s0: usize,
                                s1: usize,
                                low_lr_ptr: *mut u32,
                                up_lc_ptr: *mut u32|
         -> Result<(), LuError> {
            TLS_POS_MAP.with(|cell| {
                let mut pos = cell.borrow_mut();
                if pos.len() < n {
                    pos.resize(n, u32::MAX);
                }
                for s in s0..s1 {
                    let col_start = snode_col_ptr[s];
                    let col_end = snode_col_ptr[s + 1];
                    let base_k = col_end - col_start;
                    let upd = &snode_row_idx[snode_row_ptr[s]..snode_row_ptr[s + 1]];

                    for (idx, &u) in upd.iter().enumerate() {
                        unsafe {
                            *pos.get_unchecked_mut(u) = (base_k + idx) as u32;
                        }
                    }

                    let low_s = lower_col_ptr[col_start];
                    let low_e = lower_col_ptr[col_end];
                    for p in low_s..low_e {
                        let nr = unsafe { *lower_new_row.get_unchecked(p) as usize };
                        let lr = if nr < col_end {
                            (nr - col_start) as u32
                        } else {
                            let v = unsafe { *pos.get_unchecked(nr) };
                            if v == u32::MAX {
                                for &u in upd {
                                    pos[u] = u32::MAX;
                                }
                                return Err(LuError::InvalidMatrix(format!(
                                    "symbolic pattern of snode {s} missing lower row {nr}"
                                )));
                            }
                            v
                        };
                        unsafe {
                            *low_lr_ptr.add(p) = lr;
                        }
                    }

                    let up_s = upper_row_ptr[col_start];
                    let up_e = upper_row_ptr[col_end];
                    for p in up_s..up_e {
                        let nc = unsafe { *upper_new_col.get_unchecked(p) as usize };
                        let lc = unsafe { *pos.get_unchecked(nc) };
                        if lc == u32::MAX {
                            for &u in upd {
                                pos[u] = u32::MAX;
                            }
                            return Err(LuError::InvalidMatrix(format!(
                                "symbolic pattern of snode {s} missing upper col {nc}"
                            )));
                        }
                        unsafe {
                            *up_lc_ptr.add(p) = lc;
                        }
                    }

                    for &u in upd {
                        unsafe {
                            *pos.get_unchecked_mut(u) = u32::MAX;
                        }
                    }
                }
                Ok(())
            })
        };

        if let Some(p) = pool.filter(|_| num_sn >= 32) {
            let n_chunks = (p.num_threads() * 4).clamp(1, num_sn);
            let sn_per = num_sn.div_ceil(n_chunks);
            let actual = num_sn.div_ceil(sn_per);
            let low_p = SyncMutU32(lower_local_row.as_mut_ptr());
            let up_p = SyncMutU32(upper_local_col.as_mut_ptr());
            let first_err: Mutex<Option<LuError>> = Mutex::new(None);
            let aborted = AtomicBool::new(false);

            p.parallel_for(actual, |ci| {
                if aborted.load(Ordering::Acquire) {
                    return;
                }
                let s0 = ci * sn_per;
                let s1 = (s0 + sn_per).min(num_sn);
                if let Err(e) = resolve_sn_range(s0, s1, low_p.as_ptr(), up_p.as_ptr()) {
                    aborted.store(true, Ordering::Release);
                    let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                }
            });

            if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(err);
            }
        } else {
            resolve_sn_range(
                0,
                num_sn,
                lower_local_row.as_mut_ptr(),
                upper_local_col.as_mut_ptr(),
            )?;
        }

        Ok(Self {
            n,
            nnz_a: nnz,
            lower_col_ptr,
            lower_local_row,
            lower_new_row,
            lower_val_map,
            upper_row_ptr,
            upper_local_col,
            upper_new_col,
            upper_val_map,
        })
    }
}

// ============================================================================
// Public Reusable FactorWorkspace (Zero-Alloc refactor_values() Fast Path)
// ============================================================================

/// Persistent reusable workspace for unsymmetric multifrontal factorization and
/// zero-allocation `refactor_values()` calls.
///
/// Holds precomputed `UnsymPermMap`, recycled `FrontLuData` buffers, scaled permuted
/// value slabs, and DAG scratch vectors so steady-state refactorizations perform zero
/// OS `malloc`/`free` calls.
#[derive(Debug, Default)]
pub struct FactorWorkspace {
    /// Cached `O(nnz)` scatter map built once during analysis / first factorization.
    pub(crate) perm_map: Option<UnsymPermMap>,
    /// Recycled per-supernode factor buffers from prior `LuFactors`.
    pub(crate) fronts: Vec<FrontLuData>,
    /// Recycled scaled lower+diag values (`len == nnz_low`).
    pub(crate) lower_vals: Vec<f64>,
    /// Recycled scaled strictly upper-right values (`len == nnz_up`).
    pub(crate) upper_vals: Vec<f64>,
    /// Permuted row scaling `perm_row_scale[new_r] = row_scale[perm_r[new_r]]`.
    pub(crate) perm_row_scale: Vec<f64>,
    /// Permuted col scaling `perm_col_scale[new_c] = col_scale[perm_c[new_c]]`.
    pub(crate) perm_col_scale: Vec<f64>,
    /// Recycled child handoff slots (`len == num_sn`, always all `None` between calls).
    pub(crate) contribs: Vec<Option<ChildHandoff>>,
    /// Recycled per-supernode stats slots (`len == num_sn`).
    pub(crate) stats_slots: Vec<LocalFrontStats>,
    /// Recycled deferred-root flags (`len == num_sn`).
    pub(crate) is_deferred_root: Vec<bool>,
    /// Recycled deferred-root id list.
    pub(crate) deferred_roots: Vec<usize>,
    /// Maximum allowed single-front memory budget in bytes.
    pub max_front_bytes: usize,
}

impl FactorWorkspace {
    /// Create a fresh workspace with the default 4 GiB per-front safety budget.
    pub fn new() -> Self {
        Self {
            max_front_bytes: DEFAULT_MAX_FRONT_BYTES,
            ..Self::default()
        }
    }

    /// Create a workspace with an explicit per-front memory cap in bytes.
    pub fn with_max_front_bytes(max_front_bytes: usize) -> Self {
        Self {
            max_front_bytes,
            ..Self::default()
        }
    }

    /// Stash a previous `LuFactors`'s front allocations back into the workspace so the next
    /// `refactor_values()` call reuses every `Vec` capacity with zero heap allocations.
    #[inline]
    pub fn stash_factors(&mut self, prev: LuFactors) {
        self.fronts = prev.fronts;
    }

    /// Returns `true` if a cached `UnsymPermMap` is already prepared for fast refactorization.
    #[inline]
    pub fn has_perm_map(&self) -> bool {
        self.perm_map.is_some()
    }

    /// Invalidate the cached scatter map (call if sparsity pattern or ordering changes).
    #[inline]
    pub fn invalidate_perm_map(&mut self) {
        self.perm_map = None;
    }

    /// Release all cached buffers back to the OS allocator.
    pub fn clear(&mut self) {
        self.perm_map = None;
        self.fronts.clear();
        self.fronts.shrink_to_fit();
        self.lower_vals.clear();
        self.lower_vals.shrink_to_fit();
        self.upper_vals.clear();
        self.upper_vals.shrink_to_fit();
        self.perm_row_scale.clear();
        self.perm_row_scale.shrink_to_fit();
        self.perm_col_scale.clear();
        self.perm_col_scale.shrink_to_fit();
        self.contribs.clear();
        self.contribs.shrink_to_fit();
        self.stats_slots.clear();
        self.stats_slots.shrink_to_fit();
        self.is_deferred_root.clear();
        self.is_deferred_root.shrink_to_fit();
        self.deferred_roots.clear();
        self.deferred_roots.shrink_to_fit();
    }

    #[inline]
    pub(crate) fn effective_max_front_bytes(&self) -> usize {
        if self.max_front_bytes == 0 {
            DEFAULT_MAX_FRONT_BYTES
        } else {
            self.max_front_bytes
        }
    }
}
