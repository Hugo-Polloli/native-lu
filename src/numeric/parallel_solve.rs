//! Workspace for the independently scheduled parts of a triangular solve.
//! The low-level Rust API exposes editable fronts and schedules. A valid
//! schedule gives each task exclusive access to its pivot entries. Memory
//! safety must still hold if a caller changes a row, column or partition.
use super::multifrontal::SolveSchedule;
use crate::LuError;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

// Only the scheduler determines the worker index. Hold a guard across
// one complete task so scratch cannot alias even on a nested invocation.
#[derive(Clone, Debug, Default)]
pub(super) struct Buffers<T> {
    pub a: Vec<T>,
    pub b: Vec<T>,
    pub acc: Vec<T>,
}

#[derive(Debug, Default)]
pub(super) struct Scratch<T>(Vec<Mutex<Buffers<T>>>);

impl<T: Clone> Clone for Scratch<T> {
    fn clone(&self) -> Self {
        Self(
            (0..self.0.len())
                .map(|i| Mutex::new(self.worker(i).clone()))
                .collect(),
        )
    }
}

impl<T> Scratch<T> {
    pub fn worker(&self, tid: usize) -> MutexGuard<'_, Buffers<T>> {
        self.0[tid].lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn capacity(&self) -> usize {
        (0..self.0.len())
            .map(|i| {
                let x = self.worker(i);
                x.a.capacity() + x.b.capacity() + x.acc.capacity()
            })
            .sum()
    }
    pub fn local(&mut self, tid: usize) -> &mut Buffers<T> {
        self.0[tid].get_mut().unwrap_or_else(|e| e.into_inner())
    }
}

impl<T: Copy + Default> Scratch<T> {
    pub fn prepare(&mut self, threads: usize, rows: usize, front: usize) {
        if self.0.len() < threads {
            self.0.resize_with(threads, Default::default);
        }
        for i in 0..threads {
            let b = self.local(i);
            if b.a.len() < front {
                b.a.resize(front, T::default());
                b.b.resize(front, T::default());
            }
            if b.acc.len() < rows {
                b.acc.resize(rows, T::default());
            }
        }
    }
    pub fn clear(&mut self, threads: usize, count: usize) {
        for i in 0..threads {
            self.local(i).acc[..count].fill(T::default());
        }
    }
}

// Bounds checks use the actual slice sizes. Relaxed loads and stores
// avoid undefined races even for overlapping ranges in a malformed
// external schedule. They do not replace reductions: a valid schedule
// still has a single writer per entry, and the pool joins between phases.
pub(super) struct Values<'a, T>(&'a [T]);

macro_rules! values {
    ($f:ty,$a:ty,$convert:ident) => {
        impl<'a> Values<'a, $a> {
            pub fn $convert(v: &'a mut [$f]) -> Self {
                // SAFETY: all bit patterns are valid in both types.
                // This exclusive borrow lasts throughout the atomic
                // view. Check alignment and extent before using it.
                let n = v.len();
                let (head, words, tail) = unsafe { v.align_to_mut::<$a>() };
                assert!(head.is_empty() && tail.is_empty() && words.len() == n);
                Self(words)
            }
            #[inline]
            pub fn read(&self, i: usize) -> $f {
                <$f>::from_bits(self.0[i].load(Relaxed))
            }
            #[inline]
            pub fn write(&self, i: usize, v: $f) {
                self.0[i].store(v.to_bits(), Relaxed);
            }
            #[inline]
            pub fn add(&self, i: usize, v: $f) {
                self.write(i, self.read(i) + v);
            }
        }
    };
}
values!(f64, AtomicU64, double);
values!(f32, AtomicU32, single);

impl SolveSchedule {
    pub(super) fn check_shape(&self, n: usize, fronts: usize) -> Result<(), LuError> {
        if self.leaf_ranges.len() != self.leaf_weights.len()
            || self.top_levels.len() != self.top_level_weights.len()
            || self.top_levels.len() != self.p_row_prefix.len()
            || self.p_orig_row.len() > n
            || self.top_nodes.iter().any(|&id| id >= fronts)
            || self.p_orig_row.iter().any(|&r| r >= n)
            || (!self.leaf_ranges.is_empty() || !self.top_levels.is_empty())
                && self.p_row_id.len() != n
            || self
                .leaf_ranges
                .iter()
                .any(|&(first, end)| first > end || end > fronts)
            || self.leaf_ranges.windows(2).any(|p| p[0].1 > p[1].0)
            || self
                .top_levels
                .iter()
                .zip(&self.top_level_weights)
                .any(|(ids, w)| ids.len() != w.len() || ids.iter().any(|&id| id >= fronts))
            || self
                .p_row_prefix
                .iter()
                .any(|&count| count > self.p_orig_row.len())
        {
            return Err(LuError::InvalidMatrix(
                "inconsistent parallel solve schedule".into(),
            ));
        }
        Ok(())
    }
}
