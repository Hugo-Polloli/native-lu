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

/// Maximum small CB buffer size (128 KiB) recycled in per-thread `FrontWorkspace::cb_freelist`.
pub(crate) const TLS_CB_FREELIST_MAX_BYTES: usize = 128 * 1024;

/// Minimum rectangular contribution-block element count (128 KiB = 16,384 `f64`s) eligible for
/// shared `CbBufferPool` recycling, derived directly from `TLS_CB_FREELIST_MAX_BYTES` to close
/// the 128 KiB-512 KiB recycling gap.
pub(crate) const CB_POOL_MIN_ELEMS: usize = TLS_CB_FREELIST_MAX_BYTES / size_of::<f64>();

/// Maximum rectangular contribution-block element count (512 MiB) cached in `CbBufferPool`.
pub(crate) const CB_POOL_MAX_ELEMS: usize = ACTIVE_CB_POOL_MAX_BYTES / size_of::<f64>();

/// Maximum aggregate bytes retained in active per-factorization pools.
pub(crate) const ACTIVE_CB_POOL_MAX_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const ACTIVE_LARGE_FRONT_POOL_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Maximum cached small CB buffers per thread.
pub(crate) const TLS_CB_FREELIST_CAP: usize = 8;

/// Number of consecutive small fronts before releasing an oversized per-thread front buffer
/// into `LargeFrontPool`.
pub(crate) const SHRINK_COOLDOWN_FRONTS: usize = 12;

/// Maximum total bytes retained across `factor()` calls in global CB / large-front caches.
/// Keeps RSS strictly bounded while eliminating Windows `VirtualFree` TLB shootdowns and
/// demand-zero page faults across repeated `refactor_values()` calls.
pub(crate) const GLOBAL_CB_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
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
        self.try_ensure_len_with_status(needed, max_front_bytes)
            .map(|_| ())
    }

    /// Internal variant returning `Ok(true)` iff a fresh `alloc_zeroed` slab was allocated
    /// (guaranteeing all `0..needed` elements are already zero without UB), and `Ok(false)` when
    /// reusing existing capacity (including pooled buffers or growth within capacity).
    pub(crate) fn try_ensure_len_with_status(
        &mut self,
        needed: usize,
        max_front_bytes: usize,
    ) -> Result<bool, LuError> {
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

        let mut freshly_allocated = false;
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
            freshly_allocated = true;
        }
        self.len = needed;
        Ok(freshly_allocated)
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

/// Insert `item` (with capacity `item_bytes`) into `buffers` subject to `max_cached` slots and
/// `max_bytes` aggregate capacity. If the pool is full, evicts the smallest strictly-smaller
/// cached buffers only when doing so makes room for `item`.
fn insert_with_eviction<T>(
    buffers: &mut Vec<T>,
    total_bytes: &mut usize,
    item: T,
    item_bytes: usize,
    max_cached: usize,
    max_bytes: usize,
    bytes_of: impl Fn(&T) -> usize,
) -> bool {
    if max_cached == 0 || item_bytes == 0 || item_bytes > max_bytes {
        return false;
    }
    if buffers.len() < max_cached && total_bytes.saturating_add(item_bytes) <= max_bytes {
        *total_bytes += item_bytes;
        buffers.push(item);
        return true;
    }

    // Collect strictly smaller buffers sorted ascending by capacity bytes.
    let mut smaller: Vec<(usize, usize)> = buffers
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let b_bytes = bytes_of(b);
            (b_bytes < item_bytes).then_some((i, b_bytes))
        })
        .collect();
    if smaller.is_empty() {
        return false;
    }
    smaller.sort_unstable_by_key(|&(_, b_bytes)| b_bytes);

    let mut sim_len = buffers.len();
    let mut sim_bytes = *total_bytes;
    let mut evict_count = 0usize;
    for &(_, b_bytes) in &smaller {
        if sim_len < max_cached && sim_bytes.saturating_add(item_bytes) <= max_bytes {
            break;
        }
        sim_len -= 1;
        sim_bytes = sim_bytes.saturating_sub(b_bytes);
        evict_count += 1;
    }
    if sim_len >= max_cached || sim_bytes.saturating_add(item_bytes) > max_bytes {
        return false;
    }

    // Remove evicted indices in descending order so `swap_remove` never invalidates earlier ones.
    let mut evict_indices: Vec<usize> = smaller[..evict_count].iter().map(|&(i, _)| i).collect();
    evict_indices.sort_unstable_by(|a, b| b.cmp(a));
    for idx in evict_indices {
        let removed = buffers.swap_remove(idx);
        *total_bytes = total_bytes.saturating_sub(bytes_of(&removed));
    }
    *total_bytes += item_bytes;
    buffers.push(item);
    true
}

struct CbPoolState {
    buffers: Vec<Vec<f64>>,
    total_bytes: usize,
}

/// Thread-safe recycling pool for dense rectangular contribution blocks (`>= 128 KiB`).
pub(crate) struct CbBufferPool {
    state: Mutex<CbPoolState>,
    max_cached: usize,
    max_bytes: usize,
}

impl CbBufferPool {
    pub(crate) fn new(max_cached: usize) -> Self {
        Self::with_limits(max_cached, ACTIVE_CB_POOL_MAX_BYTES)
    }

    pub(crate) fn with_limits(max_cached: usize, max_bytes: usize) -> Self {
        let mut seeded = {
            let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        };
        let mut buffers = Vec::with_capacity(max_cached);
        let mut total_bytes = 0usize;
        // Prefer retaining the largest buffers if global cache exceeded active limits.
        seeded.sort_unstable_by_key(|v| std::cmp::Reverse(v.capacity()));
        for mut buf in seeded {
            let bytes = buf.capacity().saturating_mul(size_of::<f64>());
            buf.clear();
            let _ = insert_with_eviction(
                &mut buffers,
                &mut total_bytes,
                buf,
                bytes,
                max_cached,
                max_bytes,
                |v| v.capacity().saturating_mul(size_of::<f64>()),
            );
        }
        Self {
            state: Mutex::new(CbPoolState {
                buffers,
                total_bytes,
            }),
            max_cached,
            max_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn new_empty_with_limits(max_cached: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CbPoolState {
                buffers: Vec::with_capacity(max_cached),
                total_bytes: 0,
            }),
            max_cached,
            max_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_stats(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.buffers.len(), state.total_bytes)
    }

    pub(crate) fn return_to_global(self) {
        let mut local = self
            .state
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .buffers;
        if local.is_empty() {
            return;
        }
        local.sort_unstable_by_key(|v| std::cmp::Reverse(v.capacity()));
        let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global
            .iter()
            .map(|v| v.capacity().saturating_mul(size_of::<f64>()))
            .sum();
        for mut buf in local {
            let bytes = buf.capacity().saturating_mul(size_of::<f64>());
            if bytes <= GLOBAL_CB_CACHE_MAX_BYTES {
                buf.clear();
                let _ = insert_with_eviction(
                    &mut global,
                    &mut total_bytes,
                    buf,
                    bytes,
                    self.max_cached,
                    GLOBAL_CB_CACHE_MAX_BYTES,
                    |v| v.capacity().saturating_mul(size_of::<f64>()),
                );
            }
        }
    }

    pub(crate) fn try_acquire_with_capacity(&self, req_len: usize) -> Result<Vec<f64>, LuError> {
        if req_len >= CB_POOL_MIN_ELEMS {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut best_idx = None;
            let mut best_cap = usize::MAX;
            let max_ok = req_len.saturating_mul(5) / 2;
            for (i, v) in state.buffers.iter().enumerate() {
                let cap = v.capacity();
                if cap >= req_len && cap <= max_ok && cap < best_cap {
                    best_cap = cap;
                    best_idx = Some(i);
                }
            }
            if let Some(i) = best_idx {
                let mut v = state.buffers.swap_remove(i);
                let bytes = v.capacity().saturating_mul(size_of::<f64>());
                state.total_bytes = state.total_bytes.saturating_sub(bytes);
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
        let bytes = cap.saturating_mul(size_of::<f64>());
        if cap >= CB_POOL_MIN_ELEMS && cap <= CB_POOL_MAX_ELEMS && bytes <= self.max_bytes {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            buf.clear();
            let state = &mut *state;
            let _ = insert_with_eviction(
                &mut state.buffers,
                &mut state.total_bytes,
                buf,
                bytes,
                self.max_cached,
                self.max_bytes,
                |v| v.capacity().saturating_mul(size_of::<f64>()),
            );
        }
    }
}

struct LargeFrontPoolState {
    buffers: Vec<AlignedFrontBuffer>,
    total_bytes: usize,
}

/// Thread-safe recycling pool of `AlignedFrontBuffer`s for single-child `DirectDense` handoff
/// and oversized TLS front recycling.
pub(crate) struct LargeFrontPool {
    state: Mutex<LargeFrontPoolState>,
    max_cached: usize,
    max_bytes: usize,
}

impl LargeFrontPool {
    pub(crate) fn new(max_cached: usize) -> Self {
        Self::with_limits(max_cached, ACTIVE_LARGE_FRONT_POOL_MAX_BYTES)
    }

    pub(crate) fn with_limits(max_cached: usize, max_bytes: usize) -> Self {
        let mut seeded = {
            let mut global = GLOBAL_LARGE_FRONT_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        };
        let mut buffers = Vec::with_capacity(max_cached);
        let mut total_bytes = 0usize;
        seeded.sort_unstable_by_key(|b| std::cmp::Reverse(b.capacity_bytes()));
        for buf in seeded {
            let bytes = buf.capacity_bytes();
            let _ = insert_with_eviction(
                &mut buffers,
                &mut total_bytes,
                buf,
                bytes,
                max_cached,
                max_bytes,
                |b| b.capacity_bytes(),
            );
        }
        Self {
            state: Mutex::new(LargeFrontPoolState {
                buffers,
                total_bytes,
            }),
            max_cached,
            max_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn new_empty_with_limits(max_cached: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(LargeFrontPoolState {
                buffers: Vec::with_capacity(max_cached),
                total_bytes: 0,
            }),
            max_cached,
            max_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_stats(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.buffers.len(), state.total_bytes)
    }

    pub(crate) fn return_to_global(self) {
        let mut local = self
            .state
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .buffers;
        if local.is_empty() {
            return;
        }
        local.sort_unstable_by_key(|b| std::cmp::Reverse(b.capacity_bytes()));
        let mut global = GLOBAL_LARGE_FRONT_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global.iter().map(|b| b.capacity_bytes()).sum();
        for buf in local {
            let bytes = buf.capacity_bytes();
            if bytes <= GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES {
                let _ = insert_with_eviction(
                    &mut global,
                    &mut total_bytes,
                    buf,
                    bytes,
                    self.max_cached,
                    GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES,
                    |b| b.capacity_bytes(),
                );
            }
        }
    }

    pub(crate) fn acquire_best_fit(&self, min_elems: usize) -> Option<AlignedFrontBuffer> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut best_idx = None;
        let mut best_cap = usize::MAX;
        let max_ok = min_elems.saturating_mul(3);
        for (i, b) in state.buffers.iter().enumerate() {
            let cap = b.capacity();
            if cap >= min_elems && cap <= max_ok && cap < best_cap {
                best_cap = cap;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| {
            let buf = state.buffers.swap_remove(i);
            state.total_bytes = state.total_bytes.saturating_sub(buf.capacity_bytes());
            buf
        })
    }

    pub(crate) fn release(&self, buf: AlignedFrontBuffer) {
        let bytes = buf.capacity_bytes();
        if bytes >= 1024 * 1024 && bytes <= self.max_bytes {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let state = &mut *state;
            let _ = insert_with_eviction(
                &mut state.buffers,
                &mut state.total_bytes,
                buf,
                bytes,
                self.max_cached,
                self.max_bytes,
                |b| b.capacity_bytes(),
            );
        }
    }
}

// ============================================================================
// Child Contribution Block Handoff & Per-Thread FrontWorkspace
// ============================================================================

/// A child may pass the trailing part of its dense slab to the parent.
/// Delayed row and column identities are independent of that layout.
#[derive(Debug)]
pub(crate) struct ChildHandoff {
    pub subtree_peak: f64,
    pub update_bound: f64,
    pub delayed_rows: Vec<usize>,
    pub delayed_cols: Vec<usize>,
    pub dim: usize,
    pub data: ContributionData,
}

impl ChildHandoff {
    pub fn view(&self) -> (&[f64], usize) {
        match &self.data {
            ContributionData::Packed(v) => (v, self.dim),
            ContributionData::Direct { buf, ld, offset } => (&buf.as_slice()[*offset..], *ld),
        }
    }
}

#[derive(Debug)]
pub(crate) enum ContributionData {
    Packed(Vec<f64>),
    Direct {
        buf: AlignedFrontBuffer,
        ld: usize,
        offset: usize,
    },
}

/// Per-thread reusable scratch arena eliminating hot-loop heap allocations.
pub(crate) struct FrontWorkspace {
    pub(crate) front: AlignedFrontBuffer,
    pub(crate) child_delayed_offsets: Vec<usize>,
    pub(crate) map_buf: Vec<usize>,
    pub(crate) piv_buf: Vec<usize>,
    pub(crate) child_blocks: Vec<(usize, ChildHandoff)>,
    pub(crate) assembly_lo: Vec<f64>,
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
            assembly_lo: Vec::new(),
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
    /// Returns `Ok(true)` iff `self.front` was freshly allocated via `alloc_zeroed` (already zeroed),
    /// and `Ok(false)` if an existing TLS or pooled buffer was reused (must be zeroed before assembly).
    pub(crate) fn prepare_front(
        &mut self,
        ld: usize,
        n_f: usize,
        max_front_bytes: usize,
        large_front_pool: &LargeFrontPool,
    ) -> Result<bool, LuError> {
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

        self.front
            .try_ensure_len_with_status(front_elems, max_front_bytes)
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
    pub(crate) fn trim_to_cap(&mut self, cap_bytes: usize, large_front_pool: &LargeFrontPool) {
        if self.front.capacity_bytes() > cap_bytes {
            let old = std::mem::take(&mut self.front);
            large_front_pool.release(old);
            self.oversized_idle_fronts = 0;
        }
    }

    #[inline]
    pub(crate) fn release_and_trim(&mut self, large_front_pool: &LargeFrontPool) {
        if self.front.capacity_bytes() > self.soft_retain_bytes {
            if self.last_front_bytes <= self.soft_retain_bytes {
                self.oversized_idle_fronts += 1;
            }
            if self.oversized_idle_fronts >= SHRINK_COOLDOWN_FRONTS {
                let old = std::mem::take(&mut self.front);
                large_front_pool.release(old);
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

        // The public constructors accept slices from outside the solver.
        // Establish disjoint supernode intervals before sharing any output.
        if n >= u32::MAX as usize
            || mat.n_rows != n
            || mat.col_ptr.len() != n + 1
            || mat.col_ptr.first() != Some(&0)
            || mat.col_ptr.last() != Some(&nnz)
            || mat.col_ptr.windows(2).any(|p| p[0] > p[1])
            || mat.row_idx.len() != nnz
            || mat.row_idx.iter().any(|&r| r >= n)
            || snode_col_ptr.first() != Some(&0)
            || snode_col_ptr.last() != Some(&n)
            || snode_col_ptr.windows(2).any(|p| p[0] >= p[1])
            || snode_row_ptr.len() != num_sn + 1
            || snode_row_ptr.first() != Some(&0)
            || snode_row_ptr.last() != Some(&snode_row_idx.len())
            || snode_row_ptr
                .windows(2)
                .zip(&snode_col_ptr[1..])
                .any(|(p, &end)| p[0] > p[1] || p[1] - p[0] > n - end)
            || snode_row_idx.iter().any(|&i| i >= n)
        {
            return Err(LuError::InvalidMatrix(
                "invalid matrix or supernode scatter pattern".into(),
            ));
        }
        // For larger matrices strict column ordering bounds the number
        // of entries per row and per column by n, even with 64-bit nnz.
        if nnz > u32::MAX as usize {
            mat.validate()?;
        }
        let mut inv_perm_r = vec![u32::MAX; n];
        let mut seen = vec![false; n];
        for i in 0..n {
            let r = perm_r[i];
            let c = perm_c[i];
            if r >= n || c >= n || inv_perm_r[r] != u32::MAX || seen[c] {
                return Err(LuError::InvalidOption(
                    "scatter permutation is not a bijection".into(),
                ));
            }
            inv_perm_r[r] = i as u32;
            seen[c] = true;
        }
        drop(seen);
        let mut col_start_of = vec![0u32; n];
        for p in snode_col_ptr.windows(2) {
            col_start_of[p[0]..p[1]].fill(p[0] as u32);
        }

        // Partition by postordered columns. Each lane owns its lower
        // columns outright and counts its contribution to each upper row.
        // Cap temporary row counters at 32 MiB for parallel execution.
        let lanes = pool
            .map_or(1, |p| p.num_threads())
            .min(8)
            .min(nnz / 96_000)
            .min(8_388_608 / n.max(1))
            .max(1);
        let chunk = n.div_ceil(lanes).max(1);
        let parts: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|start| Mutex::new((vec![0u32; chunk.min(n - start)], vec![0u32; n])))
            .collect();
        let run = |f: &(dyn Fn(usize) + Sync)| {
            if let Some(p) = pool.filter(|_| parts.len() > 1) {
                p.parallel_for(parts.len(), f);
            } else if !parts.is_empty() {
                f(0);
            }
        };
        run(&|lane| {
            let mut part = parts[lane].lock().unwrap();
            let (low, up) = &mut *part;
            for (j, lc) in low.iter_mut().enumerate() {
                let c = lane * chunk + j;
                let old = perm_c[c];
                let start = col_start_of[c];
                for &r in &mat.row_idx[mat.col_ptr[old]..mat.col_ptr[old + 1]] {
                    let i = inv_perm_r[r];
                    if i >= start {
                        *lc += 1;
                    } else {
                        up[i as usize] += 1;
                    }
                }
            }
        });
        let mut lower_col_ptr = Vec::with_capacity(n + 1);
        lower_col_ptr.push(0usize);
        let mut upper_row_ptr = vec![0usize; n + 1];
        for part in &parts {
            let mut guard = part.lock().unwrap();
            let (low, up) = &mut *guard;
            for &d in low.iter() {
                lower_col_ptr.push(lower_col_ptr.last().unwrap() + d as usize);
            }
            // Replace counts by exclusive prefixes within each upper row.
            for (before, count) in upper_row_ptr[1..].iter_mut().zip(up) {
                let next = *before + *count as usize;
                *count = *before as u32;
                *before = next;
            }
        }
        for i in 0..n {
            upper_row_ptr[i + 1] += upper_row_ptr[i];
        }
        let nnz_low = lower_col_ptr[n];
        let nnz_up = upper_row_ptr[n];
        debug_assert_eq!(nnz_low + nnz_up, nnz);
        let low_r = DisjointVec::from_vec(vec![0u32; nnz_low]);
        let low_map = DisjointVec::from_vec(vec![0usize; nnz_low]);
        let up_c = DisjointVec::from_vec(vec![0u32; nnz_up]);
        let up_map = DisjointVec::from_vec(vec![0usize; nnz_up]);
        run(&|lane| {
            let mut guard = parts[lane].lock().unwrap();
            let (low, up) = &mut *guard;
            for c in lane * chunk..lane * chunk + low.len() {
                let old = perm_c[c];
                let start = col_start_of[c];
                let mut dst = lower_col_ptr[c];
                for k in mat.col_ptr[old]..mat.col_ptr[old + 1] {
                    let i = inv_perm_r[mat.row_idx[k]];
                    if i >= start {
                        // SAFETY: the same predicate counted exactly this
                        // column's interval. Only its owning lane writes it.
                        unsafe {
                            low_r.write(dst, i);
                            low_map.write(dst, k);
                        }
                        dst += 1;
                    } else {
                        let nr = i as usize;
                        let pos = upper_row_ptr[nr] + up[nr] as usize;
                        up[nr] += 1;
                        // SAFETY: the lane's row prefix reserves exactly
                        // these slots. The count and write passes traverse
                        // identical columns and use an immutable row map.
                        unsafe {
                            up_c.write(pos, c as u32);
                            up_map.write(pos, k);
                        }
                    }
                }
            }
        });
        drop(parts);
        let lower_new_row = low_r.into_vec();
        let lower_val_map = low_map.into_vec();
        let upper_new_col = up_c.into_vec();
        let upper_val_map = up_map.into_vec();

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
    // The public values-only entry point also binds the two permutations.
    pub(super) value_order: Option<(Vec<usize>, Vec<usize>)>,
    pub(super) block_plan: super::validate::BlockPlan,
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
        self.value_order = None;
        self.perm_map = None;
    }

    /// Release all cached buffers back to the OS allocator.
    pub fn clear(&mut self) {
        self.invalidate_perm_map();
        self.block_plan = super::validate::BlockPlan::default();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;
    use crate::numeric::multifrontal::{hybrid_analyze, hybrid_factor, hybrid_refactor_values};
    use crate::types::{BtfMode, LuOptions};

    #[test]
    fn parallel_scatter_partitions_each_input_once() {
        let n = 1024;
        let width = 16;
        let rows: Vec<usize> = (0..n)
            .flat_map(|j| (0..n).filter(move |&i| (i + j) % 4 == 0))
            .collect();
        let a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: (0..=n).map(|j| j * (n / 4)).collect(),
            values: vec![1.; rows.len()],
            row_idx: rows,
        };
        let pr: Vec<_> = (0..n).map(|i| (31 * i + 9) % n).collect();
        let pc: Vec<_> = (0..n).map(|i| (17 * i + 5) % n).collect();
        let sc: Vec<_> = (0..=n).step_by(width).collect();
        let mut sr = vec![0];
        let mut si = vec![];
        for &end in &sc[1..] {
            si.extend(end..n);
            sr.push(si.len());
        }
        let pool = DagPool::new(2);
        let seq = UnsymPermMap::build(&a, &pr, &pc, &sc, &sr, &si).unwrap();
        let map = UnsymPermMap::build_par(&a, &pr, &pc, &sc, &sr, &si, &pool).unwrap();
        assert_eq!(map.lower_val_map, seq.lower_val_map);
        assert_eq!(map.upper_val_map, seq.upper_val_map);
        let mut seen = vec![false; a.nnz()];
        let mut verify = |r: usize, c: usize, k: usize| {
            assert_eq!(a.row_idx[k], pr[r]);
            assert!((a.col_ptr[pc[c]]..a.col_ptr[pc[c] + 1]).contains(&k));
            assert!(!std::mem::replace(&mut seen[k], true));
        };
        for j in 0..n {
            for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
                let r = map.lower_new_row[p] as usize;
                assert_eq!(r, j / width * width + map.lower_local_row[p] as usize);
                verify(r, j, map.lower_val_map[p]);
            }
            for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
                let c = map.upper_new_col[p] as usize;
                assert_eq!(c, j / width * width + map.upper_local_col[p] as usize);
                verify(j, c, map.upper_val_map[p]);
            }
        }
        assert!(seen.iter().all(|&b| b));
        let mut bad = pr.clone();
        bad[1] = bad[0];
        assert!(UnsymPermMap::build_par(&a, &bad, &pc, &sc, &sr, &si, &pool).is_err());
        let mut bad = sc.clone();
        bad[3] = 0;
        assert!(UnsymPermMap::build_par(&a, &pr, &pc, &bad, &sr, &si, &pool).is_err());
        si[0] = n;
        assert!(UnsymPermMap::build_par(&a, &pr, &pc, &sc, &sr, &si, &pool).is_err());
    }

    #[test]
    fn cb_reuse_at_boundary_sizes() {
        assert_eq!(CB_POOL_MIN_ELEMS, 16_384);
        let cb_pool = CbBufferPool::new_empty_with_limits(24, ACTIVE_CB_POOL_MAX_BYTES);
        let mut fws = FrontWorkspace::new(8 * 1024 * 1024);

        // 16,383 -> TLS freelist (below CB_POOL_MIN_ELEMS).
        let buf_small = fws.acquire_cb_buf(16_383, &cb_pool).unwrap();
        let ptr_small = buf_small.as_ptr();
        let cap_small = buf_small.capacity();
        fws.recycle_cb_buf(buf_small, &cb_pool);
        assert_eq!(cb_pool.cached_stats().0, 0);
        let buf_small2 = fws.acquire_cb_buf(16_383, &cb_pool).unwrap();
        assert_eq!(buf_small2.as_ptr(), ptr_small);
        assert_eq!(buf_small2.capacity(), cap_small);

        // 16,384 / 16,385 / 32,768 / 65,536 -> CbBufferPool (zero gap!).
        for &sz in &[16_384usize, 16_385, 32_768, 65_536] {
            let buf = fws.acquire_cb_buf(sz, &cb_pool).unwrap();
            let ptr = buf.as_ptr();
            let cap = buf.capacity();
            fws.recycle_cb_buf(buf, &cb_pool);
            assert_eq!(cb_pool.cached_stats().0, 1, "size {sz} must enter CbBufferPool");
            let reused = fws.acquire_cb_buf(sz, &cb_pool).unwrap();
            assert_eq!(reused.as_ptr(), ptr, "size {sz} must reuse exact allocation");
            assert_eq!(reused.capacity(), cap);
            assert_eq!(cb_pool.cached_stats().0, 0);
        }
    }

    #[test]
    fn dirty_nan_pooled_front_cleared_and_fresh_status_exact() {
        let lfp = LargeFrontPool::new_empty_with_limits(4, ACTIVE_LARGE_FRONT_POOL_MAX_BYTES);
        let mut fws = FrontWorkspace::new(1024 * 1024);
        let ld = 512usize;
        let n_f = 512usize; // 512 * 512 * 8 = 2 MiB >= 1 MiB

        // 1. Fresh allocation returns `true` and is already zeroed via `alloc_zeroed`.
        let fresh1 = fws
            .prepare_front(ld, n_f, DEFAULT_MAX_FRONT_BYTES, &lfp)
            .unwrap();
        assert!(fresh1, "first allocation must report fresh=true");
        assert!(fws.front.as_slice().iter().all(|&v| v == 0.0));

        // 2. Dirty with NaN and release via `trim_to_cap` -> enters LargeFrontPool (not deallocated).
        fws.front.as_mut_slice().fill(f64::NAN);
        let ptr_before = fws.front.as_slice().as_ptr();
        fws.trim_to_cap(1024 * 1024, &lfp);
        assert_eq!(fws.front.capacity(), 0);
        assert_eq!(lfp.cached_stats().0, 1);

        // 3. Re-acquire pooled NaN-filled front -> must report `fresh == false`!
        let fresh2 = fws
            .prepare_front(ld, n_f, DEFAULT_MAX_FRONT_BYTES, &lfp)
            .unwrap();
        assert!(!fresh2, "pooled buffer must report fresh=false so assembly zeroes it");
        assert_eq!(fws.front.as_slice().as_ptr(), ptr_before);
        assert!(fws.front.as_slice()[0].is_nan());
        fws.front.as_mut_slice().fill(0.0);
        assert!(fws.front.as_slice().iter().all(|&v| v == 0.0));

        // 4. Shrink len then grow within existing capacity -> must report `fresh == false`.
        let fresh3 = fws
            .prepare_front(256, 256, DEFAULT_MAX_FRONT_BYTES, &lfp)
            .unwrap();
        assert!(!fresh3);
        let fresh4 = fws
            .prepare_front(ld, n_f, DEFAULT_MAX_FRONT_BYTES, &lfp)
            .unwrap();
        assert!(!fresh4, "growth within existing capacity must report fresh=false");
    }

    #[test]
    fn pool_eviction_and_byte_budget_enforcement() {
        // CB pool: max 3 slots, 1 MiB byte budget.
        let cb_pool = CbBufferPool::new_empty_with_limits(3, 1024 * 1024);
        let make_vec = |elems: usize| -> Vec<f64> {
            let mut v = Vec::new();
            v.reserve_exact(elems);
            v
        };
        // Insert 3 buffers of 32K elems (256 KiB each) = 768 KiB total.
        for _ in 0..3 {
            cb_pool.release(make_vec(32_768));
        }
        assert_eq!(cb_pool.cached_stats(), (3, 768 * 1024));

        // Insert a 64K elem (512 KiB) buffer: evicting one 256 KiB buffer leaves
        // 2 * 256 KiB + 512 KiB = 1024 KiB (3 slots, exact byte budget).
        cb_pool.release(make_vec(65_536));
        assert_eq!(cb_pool.cached_stats(), (3, 1024 * 1024));

        // Insert a 96K elem (768 KiB) buffer: must evict both 256 KiB buffers and the 512 KiB
        // buffer (all strictly smaller) to stay within the 1 MiB aggregate budget.
        cb_pool.release(make_vec(98_304));
        assert_eq!(cb_pool.cached_stats(), (1, 768 * 1024));

        // Buffer exceeding max_bytes (2 MiB > 1 MiB) must be rejected without evicting existing.
        cb_pool.release(make_vec(262_144));
        assert_eq!(cb_pool.cached_stats(), (1, 768 * 1024));

        // LargeFrontPool: max 2 slots, 4 MiB byte budget.
        let lfp = LargeFrontPool::new_empty_with_limits(2, 4 * 1024 * 1024);
        let make_front = |elems: usize| -> AlignedFrontBuffer {
            let mut b = AlignedFrontBuffer::new();
            b.try_ensure_len(elems, DEFAULT_MAX_FRONT_BYTES).unwrap();
            b
        };
        // Two 1.5 MiB fronts = 3 MiB total.
        lfp.release(make_front(196_608));
        lfp.release(make_front(196_608));
        assert_eq!(lfp.cached_stats(), (2, 3 * 1024 * 1024));

        // Releasing a 3 MiB front evicts both 1.5 MiB fronts (3 MiB <= 4 MiB).
        lfp.release(make_front(393_216));
        assert_eq!(lfp.cached_stats(), (1, 3 * 1024 * 1024));

        // Releasing a 2 MiB front when 3 MiB is cached cannot evict larger 3 MiB -> rejected.
        lfp.release(make_front(262_144));
        assert_eq!(lfp.cached_stats(), (1, 3 * 1024 * 1024));
    }

    #[test]
    fn repeated_refactors_with_singular_failure_and_recovery() {
        let n = 48usize;
        let mut t = TripletMatrix::new(n, n);
        for i in 0..n {
            t.push(i, i, 5.0 + (i as f64) * 0.1);
            if i + 1 < n {
                t.push(i + 1, i, -1.0);
                t.push(i, i + 1, -0.8);
            }
            if i + 4 < n {
                t.push(i + 4, i, 0.25);
                t.push(i, i + 4, -0.2);
            }
        }
        let mat = t.to_csc().unwrap();
        let opts = LuOptions {
            btf: BtfMode::Off,
            ..LuOptions::default()
        };
        let pool = DagPool::new(2);
        let analysis = hybrid_analyze(&mat, &opts, &pool).unwrap();
        let mut factors = hybrid_factor(&mat, &analysis, &opts, &pool).unwrap();

        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();

        // Refactor 1: valid perturbed values.
        let vals_ok1: Vec<f64> = mat.values.iter().map(|&v| v * 1.15).collect();
        hybrid_refactor_values(&vals_ok1, &analysis, &mut factors, &opts, &pool).unwrap();

        // Refactor 2: singular mutation (zero out column 10).
        let mut vals_sing = vals_ok1.clone();
        for v in &mut vals_sing[mat.col_ptr[10]..mat.col_ptr[11]] {
            *v = 0.0;
        }
        let err = hybrid_refactor_values(&vals_sing, &analysis, &mut factors, &opts, &pool);
        assert!(err.is_err(), "singular refactor must return Err");

        // Refactor 3: recovery with valid values must succeed with exact residual.
        let vals_ok2: Vec<f64> = mat.values.iter().map(|&v| v * 0.85).collect();
        hybrid_refactor_values(&vals_ok2, &analysis, &mut factors, &opts, &pool).unwrap();
        let mut mat2 = mat.clone();
        mat2.values = vals_ok2;
        let mut x = vec![0.0_f64; n];
        factors.solve_once_into(&rhs, &mut x).unwrap();
        let mut max_res = 0.0_f64;
        let mut ax = vec![0.0_f64; n];
        for j in 0..n {
            for k in mat2.col_ptr[j]..mat2.col_ptr[j + 1] {
                ax[mat2.row_idx[k]] += mat2.values[k] * x[j];
            }
        }
        for i in 0..n {
            max_res = max_res.max((ax[i] - rhs[i]).abs());
        }
        assert!(max_res < 1e-11, "recovery residual too large: {max_res:e}");
    }
}
