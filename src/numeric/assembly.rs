//! Accurate extend-add for many siblings sharing the same front.
//!
//! On an arrowhead, thousands of individually well-scaled contributions
//! may meet at one pivot. Left-to-right summation can manufacture a pivot
//! larger than the rank threshold even in double precision. Keep a second
//! word for each touched row, and round once per destination entry. Each
//! worker needs one column of scratch for large fronts. Small real fronts
//! reuse a bounded slab instead of constructing inverse column maps.
use crate::parallel::{DagPool, for_chunks_mut};
use std::borrow::Cow;
use std::ops::{Add, Sub};

pub(crate) const MANY: usize = 8;

pub(crate) const SMALL: usize = 12;

/// Narrow separators often carry only two or three children. A pair
/// of opposing large updates can erase the original diagonal even there.
/// Use fixed scratch below SMALL and avoid building any inverse maps.
#[inline]
pub(crate) fn compensated(children: usize, n: usize, pivot_tol: f64) -> bool {
    children >= MANY || children >= 2 && (n <= SMALL || pivot_tol < 1e-4)
}

// Growth on either side of the diagonal can swallow a small original
// entry when a sibling cancels it. Only the stored triangle is valid
// for a symmetric update. Delayed columns precede the symbolic ones.
pub(crate) fn update_growth<T: Copy>(
    data: &[T],
    stride: usize,
    delayed: &[usize],
    ids: &[usize],
    lower: bool,
    magnitude: impl Fn(T) -> f64,
    scale: impl Fn(usize) -> f64,
) -> bool {
    let n = ids.len() + delayed.len();
    let least = if lower {
        delayed
            .iter()
            .chain(ids)
            .map(|&c| scale(c))
            .fold(f64::INFINITY, f64::min)
    } else {
        f64::INFINITY
    };
    delayed.iter().chain(ids).enumerate().any(|(j, &c)| {
        let start = if lower { j } else { 0 };
        let col = &data[j * stride + start..j * stride + n];
        let peak = col
            .iter()
            .map(|&v| magnitude(v).to_bits())
            .max()
            .unwrap_or(0);
        let limit = scale(c);
        let big = f64::from_bits(peak) * f64::EPSILON.sqrt();
        big > limit
            || (big > least
                && col.iter().enumerate().any(|(p, &z)| {
                    let i = j + p;
                    let r = if i < delayed.len() {
                        delayed[i]
                    } else {
                        ids[i - delayed.len()]
                    };
                    magnitude(z) * f64::EPSILON.sqrt() > scale(r)
                }))
    })
}

// Recreate the input pattern from its two halves. Only the original
// value indices assign rows. This works identically on a value-only
// refactor, even when the CSC is a diagonal block of a larger system.
#[cold]
pub(crate) fn split_plan(
    sym: &crate::symbolic::SymbolicLu,
    map: &super::workspace::UnsymPermMap,
    pr: &[usize],
    pc: &[usize],
    opts: &crate::LuOptions,
    pool: &DagPool,
) -> Result<
    Option<(
        crate::symbolic::SymbolicLu,
        super::workspace::UnsymPermMap,
        crate::LuOptions,
    )>,
    crate::LuError,
> {
    use super::workspace::UnsymPermMap;
    use crate::{CscMatrix, types::MatchingResult};
    let n = sym.n;
    let nz = map.lower_val_map.len() + map.upper_val_map.len();
    let mut ptr = vec![0usize; n + 1];
    let mut idx = vec![0usize; nz];
    let mut matching = MatchingResult::identity(n);
    for j in 0..n {
        matching.col_to_row[pc[j]] = pr[j];
        matching.row_to_col[pr[j]] = pc[j];
        for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
            ptr[pc[j] + 1] += 1;
            idx[map.lower_val_map[p]] = pr[map.lower_new_row[p] as usize];
        }
        for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
            ptr[pc[map.upper_new_col[p] as usize] + 1] += 1;
            idx[map.upper_val_map[p]] = pr[j];
        }
    }
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let pattern = CscMatrix::new(n, n, ptr, idx, vec![1.; nz])?;
    let mut retry = opts.clone();
    retry.supernode_relax = 1;
    retry.num_threads = pool.num_threads();
    let plan = crate::symbolic::analyze_symbolic(&pattern, Some(&matching), pc, &retry)?;
    // Preserve the matching, ordering, scaling and pivot thresholds. Only
    // change grouping if the old postorder is still the exact postorder.
    if plan.num_supernodes <= sym.num_supernodes || plan.postorder_perm != pc {
        return Ok(None);
    }
    let scatter = UnsymPermMap::build_par(
        &pattern,
        pr,
        pc,
        &plan.snode_col_ptr,
        &plan.snode_row_ptr,
        &plan.snode_row_idx,
        pool,
    )?;
    Ok(Some((plan, scatter, retry)))
}

#[inline]
fn add_term<W>(hi: &mut W, lo: &mut W, x: W)
where
    W: Copy + Add<Output = W> + Sub<Output = W>,
{
    // TwoSum on each real component. Accumulate the discarded
    // low words in double precision as well.
    let s = *hi + x;
    let r = s - *hi;
    *lo = *lo + ((*hi - (s - r)) + (x - r));
    *hi = s;
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn small<'a, T, W>(
    dst: &mut [T],
    ld: usize,
    n: usize,
    blocks: impl Iterator<Item = Block<'a, T>>,
    lower: bool,
    reflect: impl Fn(T) -> T,
    widen: impl Fn(T) -> W,
    round: impl Fn(W) -> T,
) where
    T: Copy + 'a,
    W: Copy + Add<Output = W> + Sub<Output = W> + Default,
{
    let mut hi = [W::default(); SMALL * SMALL];
    let mut lo = [W::default(); SMALL * SMALL];
    for c in 0..n {
        for r in (if lower { c } else { 0 })..n {
            hi[c * n + r] = widen(dst[c * ld + r]);
        }
    }
    for Block { ids, data, stride } in blocks {
        for (c, &col) in ids.iter().enumerate() {
            for (i, &row) in ids.iter().enumerate() {
                if lower && row < col {
                    continue;
                }
                let v = if lower && i < c {
                    reflect(data[i * stride + c])
                } else {
                    data[c * stride + i]
                };
                let k = col * n + row;
                add_term(&mut hi[k], &mut lo[k], widen(v));
            }
        }
    }
    for c in 0..n {
        for r in (if lower { c } else { 0 })..n {
            dst[c * ld + r] = round(hi[c * n + r] + lo[c * n + r]);
        }
    }
}

pub(crate) struct Block<'a, T> {
    ids: Cow<'a, [usize]>,
    data: &'a [T],
    stride: usize,
}

impl<'a, T> Block<'a, T> {
    // Delayed pivots occupy separate intervals after the parent's own
    // columns, before its symbolic update. The original source stride
    // includes any padding and the factored leading panel.
    pub(crate) fn new(
        rel: &'a [usize],
        data: &'a [T],
        stride: usize,
        own: usize,
        extra: usize,
        offset: usize,
        delayed: usize,
    ) -> Self {
        let ids = if extra == 0 {
            debug_assert_eq!(delayed, 0);
            Cow::Borrowed(rel)
        } else {
            Cow::Owned(
                (offset..offset + delayed)
                    .chain(rel.iter().map(|&i| if i < own { i } else { i + extra }))
                    .collect(),
            )
        };
        Self { ids, data, stride }
    }
}

// Real FP64 updates can use the destination itself for the high word.
// Reuse a small slab for short joins. At large separators retain just
// one column per worker and split work by destination column.
pub(super) fn accumulate_real<'a>(
    dst: &mut [f64],
    ld: usize,
    n: usize,
    blocks: impl Iterator<Item = Block<'a, f64>>,
    pool: Option<&DagPool>,
    scratch: &mut Vec<f64>,
    own: usize,
) {
    if n <= 256 {
        scratch.resize(n * n, 0.);
        for Block { ids, data, stride } in blocks {
            for (j, &c) in ids.iter().enumerate() {
                let hi = &mut dst[c * ld..c * ld + n];
                let lo = &mut scratch[c * n..(c + 1) * n];
                for (&r, &v) in ids.iter().zip(&data[j * stride..j * stride + ids.len()]) {
                    add_term(&mut hi[r], &mut lo[r], v);
                }
            }
        }
        for (hi, lo) in dst.chunks_mut(ld).zip(scratch.chunks_exact_mut(n)) {
            for (a, b) in hi.iter_mut().zip(lo) {
                *a += *b;
                *b = 0.;
            }
        }
        return;
    }

    // Initialize the trailing block one column at a time, keeping that
    // column hot while siblings contribute in their original order.
    use super::multifrontal::{MapSeg, RelMapPlan};
    let blocks: Vec<_> = blocks.collect();
    let mut offsets = vec![0usize; n + 1];
    let mut runs = Vec::with_capacity(blocks.len());
    for block in &blocks {
        let ids = &block.ids;
        for &c in ids.iter() {
            offsets[c + 1] += 1;
        }
        let plan = RelMapPlan::build(ids);
        runs.push(if plan.all_contiguous && !ids.is_empty() {
            vec![MapSeg::Contiguous {
                src_start: 0,
                dst_start: ids[0],
                len: ids.len(),
            }]
        } else {
            plan.segments().to_vec()
        });
    }
    for j in 0..n {
        offsets[j + 1] += offsets[j];
    }
    let mut incoming = vec![(0, 0); offsets[n]];
    for (b, block) in blocks.iter().enumerate().rev() {
        for (j, &c) in block.ids.iter().enumerate() {
            offsets[c + 1] -= 1;
            incoming[offsets[c + 1]] = (b, j);
        }
    }
    offsets.rotate_left(1);
    offsets[n] = incoming.len();
    columns(dst, ld, n, pool, |off, part| {
        let mut lo = vec![0.; n];
        for (j, target) in part.chunks_mut(ld).enumerate() {
            let col = off / ld + j;
            if col >= own {
                target[own..n].fill(0.);
            }
            let sources = &incoming[offsets[col]..offsets[col + 1]];
            let track = sources.len() > 1;
            for &(b, c) in sources {
                let Block { ids, data, stride } = &blocks[b];
                let src = &data[c * stride..c * stride + ids.len()];
                for &seg in &runs[b] {
                    match seg {
                        MapSeg::Contiguous {
                            src_start,
                            dst_start,
                            len,
                        } => {
                            let input = &src[src_start..src_start + len];
                            let out = &mut target[dst_start..dst_start + len];
                            if track {
                                let loss = &mut lo[dst_start..dst_start + len];
                                for ((a, b), &v) in out.iter_mut().zip(loss).zip(input) {
                                    add_term(a, b, v);
                                }
                            } else {
                                for (a, &v) in out.iter_mut().zip(input) {
                                    *a += v;
                                }
                            }
                        }
                        MapSeg::Gapped { src_start, len } => {
                            let rows = &ids[src_start..src_start + len];
                            let input = &src[src_start..src_start + len];
                            if track {
                                for (&row, &v) in rows.iter().zip(input) {
                                    add_term(&mut target[row], &mut lo[row], v);
                                }
                            } else {
                                for (&row, &v) in rows.iter().zip(input) {
                                    target[row] += v;
                                }
                            }
                        }
                    }
                }
            }
            if track {
                for (a, b) in target.iter_mut().zip(&mut lo) {
                    *a += *b;
                    *b = 0.;
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate<'a, T, W>(
    dst: &mut [T],
    ld: usize,
    n: usize,
    blocks: impl Iterator<Item = Block<'a, T>>,
    pool: Option<&DagPool>,
    lower: bool,
    reflect: impl Fn(T) -> T + Sync,
    widen: impl Fn(T) -> W + Sync,
    round: impl Fn(W) -> T + Sync,
) where
    T: Copy + Send + Sync + 'a,
    W: Copy + Add<Output = W> + Sub<Output = W> + Default,
{
    if n <= SMALL {
        return small(dst, ld, n, blocks, lower, reflect, widen, round);
    }
    let blocks: Vec<_> = blocks.collect();
    // Invert the column maps without duplicating any numerical data.
    // Preserve the tree's order even if the children finished out of order.
    let mut incoming = vec![vec![]; n];
    for (b, block) in blocks.iter().enumerate() {
        for (j, &c) in block.ids.iter().enumerate() {
            incoming[c].push((b, j));
        }
    }
    let add = |off: usize, part: &mut [T]| {
        let mut sums = vec![None; n];
        let mut touched = Vec::new();
        for (j, target) in part.chunks_mut(ld).enumerate() {
            let col = off / ld + j;
            for &(b, c) in &incoming[col] {
                let Block { ids, data, stride } = &blocks[b];
                for (i, &row) in ids.iter().enumerate() {
                    if lower && row < col {
                        continue;
                    }
                    // Sorting a delayed column into the lower triangle
                    // can put it on the opposite side of the source diagonal.
                    let value = if lower && i < c {
                        reflect(data[i * stride + c])
                    } else {
                        data[c * stride + i]
                    };
                    let (hi, lo) = sums[row].get_or_insert_with(|| {
                        touched.push(row);
                        (widen(target[row]), W::default())
                    });
                    add_term(hi, lo, widen(value));
                }
            }
            for row in touched.drain(..) {
                let (hi, lo) = sums[row].take().unwrap();
                target[row] = round(hi + lo);
            }
        }
    };
    columns(dst, ld, n, pool, add);
}

fn columns<T: Send>(
    dst: &mut [T],
    ld: usize,
    n: usize,
    pool: Option<&DagPool>,
    add: impl Fn(usize, &mut [T]) + Sync,
) {
    let active = &mut dst[..(n - 1) * ld + n];
    if let Some(pool) = pool.filter(|p| p.num_threads() > 1 && n >= 128) {
        let width = n.div_ceil(pool.num_threads() * 2).max(16);
        for_chunks_mut(pool, active, width * ld, add);
    } else {
        add(0, active);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn merge<'a, T, W>(
    dst: &mut [T],
    ld: usize,
    n: usize,
    blocks: impl Iterator<Item = Block<'a, T>>,
    pool: Option<&DagPool>,
    lower: bool,
    reflect: impl Fn(T) -> T + Sync,
    widen: impl Fn(T) -> W + Sync,
    round: impl Fn(W) -> T + Sync,
) where
    T: Copy + Send + Sync + 'a,
    W: Copy + Add<Output = W> + Sub<Output = W> + Default,
{
    // The pair of types identifies all supported cases. Real updates
    // use f64 and complex updates use Complex128 for accumulation.
    if size_of::<T>() == size_of::<W>() {
        accumulate(dst, ld, n, blocks, pool, lower, reflect, widen, round);
        return;
    }
    let blocks: Vec<_> = blocks.collect();
    if n <= SMALL || blocks.len() >= MANY || !blocks.iter().all(|block| block.ids.is_sorted()) {
        accumulate(
            dst,
            ld,
            n,
            blocks.into_iter(),
            pool,
            lower,
            reflect,
            widen,
            round,
        );
        return;
    }

    // Merge up to seven sorted column maps in order. With only a few
    // siblings, binary64 has ample headroom over the binary32 inputs.
    // The scratch column is private, including on nested worker tasks.
    let add = |off: usize, part: &mut [T]| {
        let start = off / ld;
        let mut next = [0usize; MANY];
        for (p, b) in next.iter_mut().zip(&blocks) {
            *p = b.ids.partition_point(|&c| c < start);
        }
        let mut work = vec![W::default(); n];
        for (j, target) in part.chunks_mut(ld).enumerate() {
            let col = start + j;
            let begin = if lower { col } else { 0 };
            let mut active = false;
            for (p, block) in next.iter_mut().zip(&blocks) {
                let Block { ids, data, stride } = block;
                if ids.get(*p) != Some(&col) {
                    continue;
                }
                if !active {
                    for (dst, &x) in work[begin..].iter_mut().zip(&target[begin..n]) {
                        *dst = widen(x);
                    }
                    active = true;
                }
                let c = *p;
                *p += 1;
                let lo = if lower { c } else { 0 };
                let source = &data[c * stride + lo..c * stride + ids.len()];
                for (&row, &value) in ids[lo..].iter().zip(source) {
                    work[row] = work[row] + widen(value);
                }
            }
            if active {
                for (y, &x) in target[begin..n].iter_mut().zip(&work[begin..]) {
                    *y = round(x);
                }
            }
        }
    };
    columns(dst, ld, n, pool, add);
}

/// Peaks of the working columns in single precision. A Schur column can
/// cross arbitrarily many fronts or be delayed before its owner pivots it.
/// Index by the symbolic column, not by the temporary slot in a front.
/// Siblings can update the same column concurrently. The DAG joins them
/// before elimination, so only an atomic maximum (no publication) is needed.
pub(crate) struct Growth(Vec<std::sync::atomic::AtomicU32>);

impl Growth {
    pub(crate) fn new(n: usize) -> Self {
        Self(
            (0..n)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
        )
    }

    /// Check the assembled pivots and remember the outgoing column scales.
    /// The diagonal is D in implicit storage and U otherwise. L entries
    /// are multipliers, not matrix entries, so never compare them directly
    /// to a pivot. The unsigned order of nonnegative f32 values allows a
    /// vectorized maximum and also catches nonfinite inputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn weak<T: Copy>(
        &self,
        front: &[T],
        ld: usize,
        cols: &[usize],
        k: usize,
        lower: bool,
        l_scale: f64,
        magnitude: impl Fn(T) -> f32,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        const TOL: f64 = 16. * f32::EPSILON as f64;
        if self.0.is_empty() {
            return false;
        }
        let n = cols.len();
        // For general panels track the largest multiplier in the whole
        // column and in its tail separately. Symmetric storage needs just
        // one bound per row for the implicit upper half.
        let len = if lower { n } else { 2 * k };
        let mut inline = [0u32; 64];
        let mut scratch;
        let work = if len <= inline.len() {
            &mut inline[..len]
        } else {
            scratch = vec![0u32; len];
            &mut scratch[..]
        };
        let largest = |values: &[T]| {
            values
                .iter()
                .map(|&v| magnitude(v).to_bits())
                .max()
                .unwrap_or(0)
        };
        let value = |bits| f64::from(f32::from_bits(bits));
        let mut widest = 0.0f64;
        let mut largest_l = 0.0f64;
        for (j, &col) in cols.iter().enumerate() {
            let a = &front[j * ld..j * ld + n];
            let pivot = magnitude(a[j]);
            if !pivot.is_finite() || (j < k && !pivot.is_normal()) {
                return true;
            }
            let history = &self.0[col];
            let mut peak = 0;
            if lower {
                peak = work[j];
                if j < k {
                    // U(j,i) = D(j) * L(i,j), possibly conjugated.
                    // Within the panel only the update of diagonal i
                    // matters. In the outgoing Schur block any row can
                    // become a pivot after a delay or row interchange.
                    let tail = value(largest(&a[k..]));
                    for (i, (dst, &v)) in work.iter_mut().zip(a).enumerate().skip(j + 1) {
                        let l = f64::from(magnitude(v));
                        let u = f64::from(pivot) * l;
                        let term = u * (if i < k { l } else { tail }) / l_scale;
                        *dst = (*dst).max((term as f32).to_bits());
                    }
                } else {
                    for (dst, &v) in work[j..].iter_mut().zip(&a[j..]) {
                        let bits = magnitude(v).to_bits();
                        peak = peak.max(bits);
                        *dst = (*dst).max(bits);
                    }
                }
            } else if j < k {
                let tail = largest(&a[k..]);
                let multipliers = tail.max(largest(&a[j + 1..k]));
                work[j] = tail;
                work[k + j] = multipliers;
                // The pivot row might have swapped with a row containing
                // a cancelled multiplier. Measure the span of the whole
                // active column, in the same units as the Schur block.
                let diag = f64::from(pivot) * l_scale;
                let active = f64::from(pivot) * value(multipliers).max(l_scale);
                let u = value(largest(&a[..j]));
                if !u.is_finite() || !active.is_finite() {
                    return true;
                }
                let history = value(history.load(Relaxed));
                let span = if widest * u >= 32. * diag {
                    a[..j]
                        .iter()
                        .zip(&work[k..k + j])
                        .map(|(&v, &w)| f64::from(magnitude(v)) * value(w))
                        .fold(history, f64::max)
                } else {
                    history
                };
                if span * TOL >= active || history * largest_l * TOL >= active * l_scale {
                    return true;
                }
                // A cancelled multiplier can appear to be exactly zero.
                // Carry the pre-cancellation scale across the division
                // only when another column can still depend on it.
                if j + 1 < n && span >= 32. * active {
                    let uncertainty = (span / f64::from(pivot)) as f32;
                    if !uncertainty.is_finite() {
                        return true;
                    }
                    work[j] = tail.max(uncertainty.to_bits());
                    work[k + j] = multipliers.max(uncertainty.to_bits());
                }
                // Cancellation in U(j, :) is amplified by L(:, j) in
                // the trailing update. Charge just one additional step
                // using actual multipliers rather than a recursive bound.
                if j + 1 < n && value(multipliers) > 8. * l_scale {
                    for i in 0..j {
                        let ratio = f64::from(magnitude(front[i * ld + j])) / l_scale;
                        let trailing = (ratio * value(tail)) as f32;
                        let whole = (ratio * value(multipliers)) as f32;
                        if !whole.is_finite() {
                            return true;
                        }
                        work[i] = work[i].max(trailing.to_bits());
                        work[k + i] = work[k + i].max(whole.to_bits());
                        widest = widest.max(f64::from(whole));
                    }
                }
                // If U(i,j) is large enough, the diagonal can be
                // determined by a multiplier that rounded to zero.
                // Recheck the terms that formed that specific L(j,i).
                if u * l_scale * TOL * 8. >= diag {
                    for i in 1..j {
                        let weight = f64::from(magnitude(a[i]));
                        if weight == 0. {
                            continue;
                        }
                        let denom = f64::from(magnitude(front[i * ld + i]));
                        for p in 0..i {
                            let lp = f64::from(magnitude(front[p * ld + j]));
                            let up = f64::from(magnitude(front[i * ld + p]));
                            if lp * up * weight * TOL >= diag * denom {
                                return true;
                            }
                        }
                    }
                }
                if widest * u * TOL >= diag {
                    for (i, &v) in a[..j].iter().enumerate() {
                        let l = f64::from(magnitude(front[i * ld + j]));
                        let term = l * f64::from(magnitude(v));
                        if !term.is_finite() || diag <= TOL * term {
                            return true;
                        }
                    }
                }
                largest_l = largest_l.max(value(multipliers));
                widest = widest.max(value(work[k + j]));
            } else {
                // Stored L and U carry opposite powers of two. Their
                // product has the same units as the outgoing block. Its
                // size can be completely hidden after cancellation.
                peak = largest(&a[k..]);
                if largest_l > 8. * l_scale
                    && value(history.load(Relaxed)) * TOL >= value(largest(&a[..k])) * l_scale
                {
                    peak = peak.max(
                        ((value(history.load(Relaxed)) * largest_l / l_scale) as f32).to_bits(),
                    );
                }
                for (&l, &u) in work.iter().zip(&a[..k]) {
                    let term = value(l) * f64::from(magnitude(u));
                    peak = peak.max((term as f32).to_bits());
                }
            }
            if peak >= f32::INFINITY.to_bits() {
                return true;
            }
            if j < k {
                let diag = f64::from(pivot) * l_scale;
                if diag <= TOL * value(peak.max(history.load(Relaxed))) {
                    return true;
                }
            } else if peak > history.load(Relaxed) {
                history.fetch_max(peak, Relaxed);
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::C64 as Z;

    #[test]
    fn large_upper_is_harmless_until_a_multiplier_uses_it() {
        for s in [1., (1u64 << 44) as f64] {
            let u = (1. / s) as f32;
            let large = (500. * s) as f32;
            let g = Growth::new(3);
            // No update to the second row, even though U(0,1) is large.
            assert!(!g.weak(&[u, 0., 1e8 * u, u], 2, &[0, 1], 2, false, s, f32::abs));
            // Opposite large terms in L21 U12 leave only roundoff at
            // the next pivot. Neither the stored U nor the tail alone
            // reveals the true cancellation scale.
            let a = [u, 0., large, 0., u, -large, u, u, 6e-5];
            assert!(!g.weak(&a, 3, &[0, 1, 2], 2, false, s, f32::abs));
            assert!(g.weak(&[6e-5 * u], 1, &[2], 1, false, s, f32::abs));
        }
    }

    #[test]
    fn real_sibling_sums_preserve_cancellation_across_the_scratch_cutoff() {
        let pool = DagPool::new(2);
        let mut scratch = vec![];
        for n in [256, 257, 12] {
            let ld = n + 3;
            let mut dst = vec![0.5; ld * n];
            let terms = [2f64.powi(58), 1., -2f64.powi(58)];
            let ids = [0, n - 4];
            let data = terms.map(|t| [t, t, t, f64::NAN, t, t, t, f64::NAN, t, t, t]);
            // Each delayed column has a single owner. The two original
            // columns receive all three terms. Padding must stay untouched.
            let blocks = data
                .iter()
                .enumerate()
                .map(|(i, a)| Block::new(&ids, a, 4, 1, 3, i + 1, 1));
            accumulate_real(&mut dst, ld, n, blocks, Some(&pool), &mut scratch, n);
            for c in [0, n - 1] {
                for r in [0, n - 1] {
                    assert_eq!(dst[c * ld + r], 1.5);
                }
                for (j, t) in terms.iter().enumerate() {
                    assert_eq!(dst[(j + 1) * ld + c], 0.5 + t);
                    assert_eq!(dst[c * ld + j + 1], 0.5 + t);
                }
                assert_eq!(dst[c * ld + n], 0.5);
            }
        }
    }

    #[test]
    fn padded_children_cross_delayed_columns_and_parallel_tiles() {
        const N: usize = 131;
        const LD: usize = N + 5;
        let pool = DagPool::new(2);
        let rel = [0, 1, 61, 122];
        let terms = [1i64 << 58, 1, -(1i64 << 58), 0, 3, 0, 0, 0];
        let poison = Z::new(f64::NAN, f64::NAN);
        let untouched = Z::new(13., -7.);
        for lower in [true, false] {
            let mut input = vec![vec![poison; 5 * 9]; terms.len()];
            let mut dst = vec![untouched; LD * N];
            let mut exact = vec![(13i128, -7i128); LD * N];
            for (b, (&term, child)) in terms.iter().zip(&mut input).enumerate() {
                // A delayed pivot at source position 0 moves behind
                // the parent's own column. Off-diagonals between the two
                // must be conjugated when only the lower half is stored.
                let ids = [b + 1, 0, 9, 69, 130];
                for (j, &c) in ids.iter().enumerate() {
                    for (i, &r) in ids.iter().enumerate() {
                        if lower && i < j {
                            continue;
                        }
                        let re = term as i128 * (i + 1) as i128;
                        let im = term as i128 * (i as i128 - j as i128);
                        child[j * 9 + i] = Z::new(re as f64, im as f64);
                        let (k, dy) = if lower && r < c {
                            (r * LD + c, -im)
                        } else {
                            (c * LD + r, im)
                        };
                        exact[k].0 += re;
                        exact[k].1 += dy;
                    }
                }
            }
            let blocks = input
                .iter()
                .enumerate()
                .map(|(b, child)| Block::new(&rel, child, 9, 1, terms.len(), b + 1, 1));
            accumulate(
                &mut dst,
                LD,
                N,
                blocks,
                Some(&pool),
                lower,
                Z::conj,
                |v| v,
                |v| v,
            );
            for (k, (&actual, (re, im))) in dst.iter().zip(exact).enumerate() {
                assert_eq!(
                    actual,
                    Z::new(re as f64, im as f64),
                    "entry {k} lower={lower}"
                );
            }
        }
    }
}
