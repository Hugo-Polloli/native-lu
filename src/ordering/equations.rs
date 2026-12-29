//! Recover small groups of equations from the original sparsity pattern.
//! These are ordering hints only. Removal of stored zeros, BTF, and row
//! matching can give the members different sets of active neighbors.
use super::CompressedGraph;
use crate::matrix::CscMatrix;

/// Column groups on the original (unmatched, unpermuted) matrix.
pub(crate) fn groups(a: &CscMatrix) -> Option<Vec<usize>> {
    let n = a.n_cols;
    if n < 8000 || a.nnz() / n < 8 {
        return None;
    }
    let column = |j: usize| &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]];
    let mut group: Vec<_> = (0..n).collect();

    // Node-major storage. Only merge complete, bounded runs of identical
    // columns. Repeated empty columns are not evidence of physical nodes.
    let mut vertices = 0;
    let mut start = 0;
    while start < n {
        let pattern = column(start);
        let mut end = start + 1;
        while end < n && column(end) == pattern {
            end += 1;
        }
        if pattern.len() >= 3 && (2..=8).contains(&(end - start)) {
            group[start..end].fill(start);
            vertices += end - start;
        }
        start = end;
    }
    if vertices * 10 >= n * 9 {
        return Some(group);
    }

    // Field-major storage. Look for an off-diagonal stride linking
    // three consecutive fields. Verify all three pairwise links for
    // each group. A short stencil edge must not join unrelated nodes.
    let mut freq = vec![0u32; 2 * n / 3 + 1];
    let lo = n / 4;
    for j in 0..n {
        for &i in column(j) {
            if let Some(d) = i.checked_sub(j)
                && (lo..freq.len()).contains(&d)
            {
                freq[d] += 1;
            }
        }
    }
    let stride = (lo..=n / 3).max_by_key(|&d| u64::from(freq[d]) + 2 * u64::from(freq[2 * d]))?;
    if (freq[stride] as usize) * 2 < n {
        return None;
    }
    for (i, k) in group.iter_mut().enumerate() {
        *k = i;
    }
    let mut triples = 0;
    for i in 0..n - 2 * stride {
        let j = i + stride;
        let k = j + stride;
        if group[i] == i
            && group[j] == j
            && group[k] == k
            && column(i).binary_search(&j).is_ok()
            && column(i).binary_search(&k).is_ok()
            && column(j).binary_search(&k).is_ok()
        {
            group[j] = i;
            group[k] = i;
            triples += 1;
        }
    }
    (triples * 4 >= n).then_some(group)
}

/// Coalesce labels on the active matched graph. Union all neighbors
/// of each member, including those absent from the first member.
pub(crate) fn graph(ptr: &[usize], idx: &[usize], labels: &[usize]) -> Option<CompressedGraph> {
    let n = ptr.len() - 1;
    let mut orig_to_comp = vec![0; n];
    let mut ids = vec![usize::MAX; labels.iter().max().copied().unwrap_or(0) + 1];
    let mut vwgt = vec![];
    for (i, &j) in labels.iter().enumerate() {
        if ids[j] == usize::MAX {
            ids[j] = vwgt.len();
            vwgt.push(0u32);
        }
        let u = ids[j];
        orig_to_comp[i] = u;
        vwgt[u] += 1;
    }
    let count = vwgt.len();
    if count * 2 > n || count < 2 {
        return None;
    }
    let mut comp_ptr = vec![0; count + 1];
    for i in 0..count {
        comp_ptr[i + 1] = comp_ptr[i] + vwgt[i] as usize;
    }
    let mut comp_members = vec![0; n];
    let mut cursor = comp_ptr.clone();
    for (i, &u) in orig_to_comp.iter().enumerate() {
        comp_members[cursor[u]] = i;
        cursor[u] += 1;
    }
    let mut col_ptr = Vec::with_capacity(count + 1);
    let mut row_idx = Vec::with_capacity(idx.len() / 2);
    let mut marks = vec![usize::MAX; count];
    col_ptr.push(0);
    for i in 0..count {
        marks[i] = i;
        for &v in &comp_members[comp_ptr[i]..comp_ptr[i + 1]] {
            for &w in &idx[ptr[v]..ptr[v + 1]] {
                let j = orig_to_comp[w];
                if marks[j] != i {
                    marks[j] = i;
                    row_idx.push(j);
                }
            }
        }
        row_idx[col_ptr[i]..].sort_unstable();
        col_ptr.push(row_idx.len());
    }
    // A useful grouping reduces both the dimension and the mean degree.
    // Keep the original graph when the grouped neighborhoods are dissimilar.
    if (row_idx.len() as u128) * (n as u128) * 5 > (idx.len() as u128) * (count as u128) * 3 {
        return None;
    }
    Some(CompressedGraph {
        n_orig: n,
        n_comp: count,
        col_ptr,
        row_idx,
        vwgt,
        orig_to_comp,
        comp_ptr,
        comp_members,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    #[test]
    fn recognize_both_equation_layouts_without_a_matrix_name() {
        let sites = 2700;
        let n = 3 * sites;
        for major in [false, true] {
            let at = |s: usize, k: usize| if major { k * sites + s } else { s * 3 + k };
            let mut t = TripletMatrix::with_capacity(n, n, 9 * n);
            for s in 0..sites {
                for u in [(s + sites - 1) % sites, s, (s + 1) % sites] {
                    for i in 0..3 {
                        for j in 0..3 {
                            t.push(at(s, i), at(u, j), 1.);
                        }
                    }
                }
            }
            let a = t.to_csc().unwrap();
            let labels = groups(&a).unwrap();
            for s in 0..sites {
                assert_eq!(labels[at(s, 0)], labels[at(s, 1)]);
                assert_eq!(labels[at(s, 0)], labels[at(s, 2)]);
                assert_ne!(labels[at(s, 0)], labels[at((s + 1) % sites, 0)]);
            }
        }
    }

    #[test]
    fn aggregate_union_includes_other_members_and_rejects_bad_groups() {
        // Uneven groups, non-local labels and a single edge 2--8 that
        // does not touch the representative of either group.
        let labels = [35, 35, 35, 20, 20, 20, 20, 4, 4, 4, 17, 17];
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        for (i, &a) in labels.iter().enumerate() {
            for (j, &b) in labels.iter().enumerate() {
                if i != j
                    && (a == b || a == 20 || b == 20 || (i == 2 && j == 8) || (i == 8 && j == 2))
                {
                    idx.push(j);
                }
            }
            ptr.push(idx.len());
        }
        let g = graph(&ptr, &idx, &labels).unwrap();
        assert_eq!(g.vwgt, [3, 4, 3, 2]);
        assert_eq!(g.col_ptr, [0, 2, 5, 7, 8]);
        assert_eq!(g.row_idx, [1, 2, 0, 2, 3, 0, 1, 1]);
        assert_eq!(
            g.expand_perm(&[2, 0, 3, 1]),
            [7, 8, 9, 0, 1, 2, 10, 11, 3, 4, 5, 6]
        );
        let singleton: Vec<_> = (0..labels.len()).collect();
        assert!(graph(&ptr, &idx, &singleton).is_none());
    }
}
