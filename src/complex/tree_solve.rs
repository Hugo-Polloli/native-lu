//! Two-level complex solves. A group owns a set of independent subtrees.
//! Its local vector contains a private copy of the separator, followed by
//! the group's pivots. Reduce each separator in a fixed order so that no
//! workers scatter to a shared floating-point location.
use super::{DagPool, Front, Mutex, Z};
use crate::numeric::multifrontal::{FrontMeta, build_solve_schedule};
use std::ops::Range;

impl FrontMeta for Front {
    fn k_elim(&self) -> usize {
        self.k
    }
    fn m_f(&self) -> usize {
        self.rows.len()
    }
    fn n_f(&self) -> usize {
        self.cols.len()
    }
    fn front_rows(&self) -> &[usize] {
        &self.rows
    }
    fn front_cols(&self) -> &[usize] {
        &self.cols
    }
}

#[derive(Default)]
struct Group {
    ranges: Vec<Range<usize>>,
    pivots: usize,
    weight: f64,
    scratch: usize,
}

pub(in crate::complex) struct TreeSolve {
    groups: Vec<Group>,
    top: Vec<usize>,
    rows: Vec<usize>,
    cols: Vec<usize>,
    row_local: Vec<u32>,
    col_local: Vec<u32>,
}

impl TreeSolve {
    pub(super) fn build(
        n: usize,
        fronts: &[Front],
        parent: &[usize],
        nt: usize,
    ) -> Option<Box<Self>> {
        if nt <= 1 || n > u32::MAX as usize {
            return None;
        }
        let sched = std::sync::Arc::try_unwrap(build_solve_schedule(n, fronts, parent)?).ok()?;
        let sep = sched.p_orig_row.len();
        // Bound the replication of the two separator vectors to 96 MiB.
        let limit = (96 * 1024 * 1024 / (2 * size_of::<Z>())) / sep.max(1);
        let count = (2 * nt).min(limit).min(sched.leaf_ranges.len());
        if count < 2 {
            return None;
        }
        let mut row_local = sched.p_row_id;
        let mut col_local = sched.p_col_id;
        let mut groups: Vec<_> = (0..count).map(|_| Group::default()).collect();
        let mut ids: Vec<_> = (0..sched.leaf_ranges.len()).collect();
        ids.sort_by(|&a, &b| sched.leaf_weights[b].total_cmp(&sched.leaf_weights[a]));
        for id in ids {
            let g = groups
                .iter_mut()
                .min_by(|a, b| a.weight.total_cmp(&b.weight))
                .unwrap();
            let (lo, hi) = sched.leaf_ranges[id];
            g.ranges.push(lo..hi);
            g.weight += sched.leaf_weights[id];
            for f in &fronts[lo..hi] {
                g.scratch = g.scratch.max(f.rows.len().max(f.cols.len()));
                for j in 0..f.k {
                    let i = (sep + g.pivots) as u32;
                    row_local[f.rows[j]] = i;
                    col_local[f.cols[j]] = i;
                    g.pivots += 1;
                }
            }
        }
        Some(Box::new(Self {
            groups,
            top: sched.top_nodes,
            rows: sched.p_orig_row,
            cols: sched.p_orig_col,
            row_local,
            col_local,
        }))
    }

    pub(super) fn solve(
        &self,
        fronts: &[Front],
        y: &mut [Z],
        x: &mut [Z],
        scratch: &mut [Z],
        t: bool,
        pool: &DagPool,
    ) {
        self.solve_rows(fronts, y, x, scratch, t, pool, Front::step);
    }

    pub(super) fn fits<V>(&self) -> bool {
        self.rows.len().saturating_mul(self.groups.len())
            <= 96 * 1024 * 1024 / (2 * size_of::<V>().max(1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_rows<V: Copy + Default + Send + Sync + std::ops::AddAssign>(
        &self,
        fronts: &[Front],
        y: &mut [V],
        x: &mut [V],
        scratch: &mut [V],
        t: bool,
        pool: &DagPool,
        step: impl Fn(
            &Front,
            &mut [V],
            &mut [V],
            &mut [V],
            bool,
            bool,
            Option<(&[u32], &[u32])>,
            Option<&DagPool>,
        ) + Sync,
    ) {
        let (src, dst, rs, cs) = if t {
            (&self.cols, &self.rows, &self.col_local, &self.row_local)
        } else {
            (&self.rows, &self.cols, &self.row_local, &self.col_local)
        };
        let maps = Some((rs.as_slice(), cs.as_slice()));
        let mut results: Vec<_> = self.groups.iter().map(|_| Mutex::new(Vec::new())).collect();
        pool.parallel_for_nested(self.groups.len(), |i| {
            let g = &self.groups[i];
            let mut local = Vec::with_capacity(src.len() + g.pivots);
            local.resize(src.len(), V::default());
            let mut tmp = vec![V::default(); g.scratch];
            // Head indices are numbered in the same order as the gather.
            for range in &g.ranges {
                for f in &fronts[range.clone()] {
                    let idx = if t { &f.cols } else { &f.rows };
                    local.extend(idx[..f.k].iter().map(|&r| y[r]));
                }
            }
            for range in &g.ranges {
                for f in &fronts[range.clone()] {
                    step(f, &mut local, &mut [], &mut tmp, t, true, maps, None);
                }
            }
            *results[i].lock().unwrap() = local;
        });
        for result in &mut results {
            for (&r, &v) in src.iter().zip(result.get_mut().unwrap().iter()) {
                y[r] += v;
            }
        }
        for &s in &self.top {
            step(&fronts[s], y, x, scratch, t, true, None, Some(pool));
        }
        for &s in self.top.iter().rev() {
            step(&fronts[s], y, x, scratch, t, false, None, Some(pool));
        }
        pool.parallel_for_nested(self.groups.len(), |i| {
            let g = &self.groups[i];
            let mut local_y = results[i].lock().unwrap();
            let mut local_x = Vec::with_capacity(dst.len() + g.pivots);
            local_x.extend(dst.iter().map(|&c| x[c]));
            local_x.resize(dst.len() + g.pivots, V::default());
            let mut tmp = vec![V::default(); g.scratch];
            for range in &g.ranges {
                for f in fronts[range.clone()].iter().rev() {
                    step(
                        f,
                        &mut local_y,
                        &mut local_x,
                        &mut tmp,
                        t,
                        false,
                        maps,
                        None,
                    );
                }
            }
            *local_y = local_x;
        });
        for (g, result) in self.groups.iter().zip(&mut results) {
            let mut values = result.get_mut().unwrap()[dst.len()..].iter();
            for range in &g.ranges {
                for f in &fronts[range.clone()] {
                    let idx = if t { &f.rows } else { &f.cols };
                    for &c in &idx[..f.k] {
                        x[c] = *values.next().unwrap();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_subtrees_agree_with_serial_for_both_pivot_maps() {
        let n = 4 * 256 + 64;
        let pool = DagPool::new(2);
        let mut fronts = Vec::new();
        for leaf in 0..5usize {
            // Leaf zero delays variable 255 to the row-pivoted root.
            let k = match leaf {
                0 => 255,
                4 => 65,
                _ => 256,
            };
            let rows: Vec<_> = if leaf < 4 {
                (leaf * 256..leaf * 256 + 256).chain(1024..n).collect()
            } else {
                std::iter::once(255).chain(1024..n).collect()
            };
            let mut cols = rows.clone();
            let symmetric = leaf == 1 || leaf == 3;
            if !symmetric {
                cols[..k].rotate_left(7);
            }
            let m = rows.len();
            let value = |j: usize| Z::new(0.001 * (j as f64).sin(), -0.0007 * (j as f64).cos());
            let mut l: Vec<_> = (0..m * k).map(value).collect();
            for j in 0..k {
                l[j * (m + 1)] = Z::new(2., 0.4);
            }
            let u = if symmetric {
                vec![]
            } else {
                (0..k * (m - k)).map(value).collect()
            };
            fronts.push(Front {
                rows,
                cols,
                k,
                real: false,
                upper: if symmetric {
                    super::super::Upper::Transpose
                } else {
                    super::super::Upper::Stored
                },
                saved: super::super::Saved::complex(l, u),
            });
        }
        let tree = TreeSolve::build(n, &fronts, &[4, 4, 4, 4, usize::MAX], 2).unwrap();
        for trans in [false, true] {
            let mut y: Vec<_> = (0..n).map(|p| Z::new((p as f64).sin(), 1.2)).collect();
            let mut rhs = y.clone();
            let mut x = vec![Z::ZERO; n];
            let mut expected = x.clone();
            let mut tmp = vec![Z::ZERO; 320];
            for f in &fronts {
                f.step(&mut rhs, &mut expected, &mut tmp, trans, true, None, None);
            }
            for f in fronts.iter().rev() {
                f.step(&mut rhs, &mut expected, &mut tmp, trans, false, None, None);
            }
            tree.solve(&fronts, &mut y, &mut x, &mut tmp, trans, &pool);
            fn batched<const W: usize>(
                trans: bool,
                fronts: &[Front],
                tree: &TreeSolve,
                pool: &DagPool,
                expected: &[Z],
            ) {
                use crate::kernel::z::rhs::Row;
                let n = expected.len();
                let weight = |j: usize| Z::new(1. + 0.1 * j as f64, 0.2 * (j as f64).cos());
                let mut y: Vec<Row<W>> = (0..n)
                    .map(|p| {
                        Row(std::array::from_fn(|j| {
                            Z::new((p as f64).sin(), 1.2) * weight(j)
                        }))
                    })
                    .collect();
                let mut x = vec![Row::default(); n];
                let mut tmp = vec![Row::default(); 320];
                assert!(tree.fits::<Row<W>>());
                tree.solve_rows(
                    fronts,
                    &mut y,
                    &mut x,
                    &mut tmp,
                    trans,
                    pool,
                    Front::step::<Row<W>>,
                );
                for (p, row) in x.into_iter().enumerate() {
                    for (j, got) in row.0.into_iter().enumerate() {
                        assert!(
                            (got - expected[p] * weight(j)).norm() < 3e-13,
                            "{trans} {W} {p} {j}"
                        );
                    }
                }
            }
            batched::<4>(trans, &fronts, &tree, &pool, &expected);
            batched::<8>(trans, &fronts, &tree, &pool, &expected);
            for (p, (got, want)) in x.iter().zip(&expected).enumerate() {
                assert!(
                    (*got - *want).norm() < 1e-13,
                    "{trans} {p} {got:?} {want:?}"
                );
            }
        }
    }
}
