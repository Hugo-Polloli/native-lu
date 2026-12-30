//! Symmetrize a sparse matched pattern by keeping unchanged
//! entries in the original CSC columns and merging only edits.
use super::CscMatrix;

// Cursor sweep of the original triangles. Every pair of mirrored
// entries whose two row labels are fixed already appears in the
// output. Only missing mirrors and endpoints of relabelled arcs
// require extra storage. The changed rows need not be sorted first.
pub(super) fn matched(a: &CscMatrix, map: &[usize]) -> Option<(Vec<usize>, Vec<usize>, usize)> {
    let n = a.n_cols;
    // Prefer the two-transpose builder for dense rows,
    // highly directed structure or a broad matching.
    if n < 4096
        || a.nnz() > n.saturating_mul(8)
        || map
            .iter()
            .enumerate()
            .filter(|(i, r)| *i != **r)
            .take(n / 64 + 1)
            .count()
            > n / 64
    {
        return None;
    }
    let cap = a.nnz() / 4;
    if n >= u32::MAX as usize || a.row_idx.len() >= u32::MAX as usize {
        return None;
    }
    let ptr = &a.col_ptr;
    let row = &a.row_idx;
    let mut next = ptr[..n].iter().map(|&x| x as u32).collect::<Vec<_>>();
    let mut edges = Vec::<(u32, u32)>::new();
    let mut diagonal = 0;
    let mut visit = |i: usize, j: usize, paired: bool| {
        let v = map[i];
        if v == j {
            diagonal += 1;
        } else if v != i {
            // The input arc is no longer in its original row.
            edges.push((j as u32, v as u32));
            edges.push((v as u32, j as u32));
        } else if !paired || map[j] != j {
            // Keep the original arc, repair only its reverse.
            edges.push((i as u32, j as u32));
        }
        (edges.len() <= cap).then_some(())
    };
    // Sweep columns in increasing order. A lower entry (i,j)
    // consumes (j,i) if present, after flushing all earlier
    // unpaired entries in column i. Once j has been swept,
    // next[j] locates its original diagonal or insertion point.
    for j in 0..n {
        let mut p = next[j] as usize;
        let end = ptr[j + 1];
        while p < end && row[p] < j {
            visit(row[p], j, false)?;
            p += 1;
        }
        next[j] = p as u32;
        if p < end && row[p] == j {
            visit(j, j, true)?;
            p += 1;
        }
        for &i in &row[p..end] {
            let mut q = next[i] as usize;
            while q < ptr[i + 1] && row[q] < j {
                visit(row[q], i, false)?;
                q += 1;
            }
            if q < ptr[i + 1] && row[q] == j {
                if map[i] != i || map[j] != j {
                    visit(i, j, true)?;
                    visit(j, i, true)?;
                }
                q += 1;
            } else {
                visit(i, j, false)?;
            }
            next[i] = q as u32;
        }
    }
    let off = row.len() - diagonal;
    let mut cp = Vec::with_capacity(n + 1);
    let mut ri = Vec::with_capacity(off + edges.len());
    cp.push(0);
    // Sort only missing arcs. Use two linear transposes unless
    // the set is small enough for a bounded comparison sort.
    if edges.len() <= 4096 {
        edges.sort_unstable();
    } else {
        let mut tmp = vec![(0u32, 0u32); edges.len()];
        let mut counts = vec![0u32; n];
        for swap in [true, false] {
            let key = |a: (u32, u32)| if swap { a.1 as usize } else { a.0 as usize };
            for &v in &edges {
                counts[key(v)] += 1;
            }
            let mut last = 0;
            for x in &mut counts {
                let t = *x;
                *x = last;
                last += t;
            }
            for &v in &edges {
                let pos = &mut counts[key(v)];
                tmp[*pos as usize] = v;
                *pos += 1;
            }
            std::mem::swap(&mut tmp, &mut edges);
            counts.fill(0);
        }
    }
    edges.dedup();
    let mut t = 0usize;
    for j in 0..n {
        let lo = ptr[j];
        let hi = ptr[j + 1];
        // A column without new arcs cannot have lost a row,
        // unless that row moved to its diagonal. A fixed j rules
        // this out because the row matching is a permutation.
        if (t == edges.len() || edges[t].0 != j as u32) && map[j] == j {
            let pivot = next[j] as usize;
            let skip = (pivot < hi && row[pivot] == j) as usize;
            ri.extend_from_slice(&row[lo..pivot]);
            ri.extend_from_slice(&row[pivot + skip..hi]);
        } else {
            for &r in &row[lo..hi] {
                if map[r] != r || r == j {
                    continue;
                }
                while t < edges.len() && edges[t].0 == j as u32 && (edges[t].1 as usize) < r {
                    let x = edges[t].1 as usize;
                    ri.push(x);
                    t += 1;
                }
                if t < edges.len() && edges[t] == (j as u32, r as u32) {
                    t += 1;
                }
                ri.push(r);
            }
            while t < edges.len() && edges[t].0 == j as u32 {
                ri.push(edges[t].1 as usize);
                t += 1;
            }
        }
        cp.push(ri.len());
    }
    Some((cp, ri, off))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    #[test]
    fn moved_rows_cross_diagonals_gaps_and_hubs() {
        // Exercise both the bounded comparison sort and the linear
        // bucket passes. Some moved arcs land on absent diagonals.
        for (n, gaps) in [(4099usize, 97), (16_385, 4)] {
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                if j % 11 != 0 {
                    t.push(j, j, 1.);
                }
                for d in [1, 3] {
                    let i = (j + d) % n;
                    t.push(i, j, 1.);
                    if d == 1 || j % gaps != 0 {
                        t.push(j, i, 1.);
                    }
                }
                if j > 4 && j < n - 4 {
                    t.push(0, j, 1.);
                    t.push(j, 0, 1.);
                }
            }
            let a = t.to_csc().unwrap();
            let mut m: Vec<_> = (0..n).collect();
            for j in (9..n - 3).step_by(256) {
                m[j..j + 3].rotate_left(1);
            }
            m.swap(1, 2);
            let (ptr, idx, off) = matched(&a, &m).expect("sparse edits");
            let (cp, ri) = a.build_permuted_aat_pattern(&m);
            assert_eq!(ptr, cp);
            assert_eq!(idx, ri);
            let expected: usize = (0..n)
                .map(|j| {
                    a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]]
                        .iter()
                        .filter(|&&i| m[i] != j)
                        .count()
                })
                .sum();
            assert_eq!(off, expected);
        }
    }

    #[test]
    fn directed_pattern_exceeds_the_edit_budget() {
        let n = 4096;
        let mut t = TripletMatrix::new(n, n);
        let mut m: Vec<_> = (0..n).collect();
        m.swap(1, 2);
        for j in 0..n {
            t.push((j + 1) % n, j, 1.);
        }
        let a = t.to_csc().unwrap();
        assert!(matched(&a, &m).is_none());
        let (p, r, _) = super::super::build_sym_pattern_fast(&a, Some(&m));
        assert_eq!((p, r), a.build_permuted_aat_pattern(&m));
    }
}
