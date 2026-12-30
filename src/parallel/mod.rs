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

/// Endpoints of the same proportional partition even when the product
/// does not fit in a machine word. Worker ranges must never overlap.
#[inline]
pub(crate) fn split_range(i: usize, total: usize, parts: usize) -> (usize, usize) {
    assert!(i < parts);
    let at = |j: usize| match j.checked_mul(total) {
        Some(product) => product / parts,
        None => ((j as u128 * total as u128) / parts as u128) as usize,
    };
    (at(i), at(i + 1))
}

#[cfg(test)]
#[test]
fn proportional_partitions_cover_the_entire_range() {
    for n in [0, 1, 7, usize::MAX / 2 + 3, usize::MAX] {
        for p in [1, 3, 7, 16] {
            let mut end = 0;
            for i in 0..p {
                let (a, b) = split_range(i, n, p);
                assert_eq!(a, end);
                assert!(b >= a);
                assert_eq!(b, ((i as u128 + 1) * n as u128 / p as u128) as usize);
                end = b;
            }
            assert_eq!(end, n);
        }
    }
    assert_eq!(
        split_range(usize::MAX - 1, usize::MAX, usize::MAX),
        (usize::MAX - 1, usize::MAX)
    );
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
