pub mod dag_pool;

/// Paths using scoped OS threads run serially inside the DAG. A nested
/// task may borrow idle DAG workers but cannot start an independent team.
pub(crate) fn scoped_thread_limit(requested: usize) -> usize {
    if try_current_worker_id().is_some() {
        1
    } else {
        requested
    }
}

#[cfg(test)]
#[test]
fn nested_scoped_work_is_serial() {
    assert_eq!(scoped_thread_limit(3), 3);
    DagPool::new(2).parallel_for(4, |_| {
        assert_eq!(scoped_thread_limit(3), 1);
    });
    assert_eq!(scoped_thread_limit(3), 3);
}

/// Split a unique slice before publishing tasks. These locks are uncontended,
/// one per disjoint piece. The scheduler may execute a nested task inline.
pub(crate) fn for_chunks_mut<T: Send>(
    pool: &DagPool,
    values: &mut [T],
    size: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    assert!(size != 0, "chunk size must be positive");
    if values.len() <= size || pool.num_threads() == 1 {
        for (j, chunk) in values.chunks_mut(size).enumerate() {
            f(j * size, chunk);
        }
        return;
    }
    let chunks: Vec<_> = values.chunks_mut(size).map(std::sync::Mutex::new).collect();
    pool.parallel_for_nested(chunks.len(), |j| {
        f(j * size, &mut chunks[j].lock().unwrap());
    });
}

pub use dag_pool::{
    DEFAULT_COARSEN_THRESHOLD, DagExecStats, DagPool, DagScheduleConfig, DagThreadPool,
    current_worker_id, try_current_worker_id,
};
