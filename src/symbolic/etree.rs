//! Elimination tree (`sym_etree` and column `col_etree`), stack-safe DFS postordering,
//! exact Gilbert-Ng-Peyton (1994) symmetric-envelope column counts, and unsymmetric LU
//! FLOP estimation.
//!
//! All parent arrays in this module use [`NO_PARENT`] (`usize::MAX`) to denote tree roots.

use crate::matrix::CscMatrix;

/// Sentinel parent value denoting a root node in elimination and supernode forests.
pub const NO_PARENT: usize = usize::MAX;

/// Iterative path-compressing disjoint-set `find` over compact `u32` indices.
#[inline]
fn dsu_find_u32(parent: &mut [u32], mut x: u32) -> u32 {
    let mut r = x;
    while parent[r as usize] != r {
        r = parent[r as usize];
    }
    while parent[x as usize] != r {
        let next = parent[x as usize];
        parent[x as usize] = r;
        x = next;
    }
    r
}

/// Exact dense unsymmetric LU factorization FLOP count for a square symmetric-pattern front
/// of dimension `m` with `k` eliminated columns (`k <= m`):
///
/// - `k x k` panel LU: `(2/3) k^3`
/// - `L21 = F21 U11^{-1}` (`(m - k) x k` TRSM): `k^2 (m - k)`
/// - `U12 = L11^{-1} F12` (`k x (m - k)` TRSM): `k^2 (m - k)`
/// - `F22 -= L21 * U12` (`(m - k) x (m - k)` GEMM, inner dim `k`): `2 k (m - k)^2`
///
/// Total: `2 k m^2 - 2 k^2 m + (2/3) k^3`.
#[inline]
pub fn lu_front_flops(k: usize, m: usize) -> f64 {
    debug_assert!(k <= m, "lu_front_flops: k={k} > m={m}");
    let kf = k as f64;
    let mf = m as f64;
    2.0 * kf * mf * mf - 2.0 * kf * kf * mf + (2.0 / 3.0) * kf * kf * kf
}

/// Estimate total unsymmetric LU factorization FLOPs directly from per-column symmetric-envelope
/// counts `col_counts` (including diagonal): `sum_j (2 (c_j - 1)^2 + 2 (c_j - 1))`.
///
/// Note that `lu_front_flops(1, c)` equals `2 c^2 - 2 c + 2/3`; summing column-by-column gives
/// an accurate pre-amalgamation FLOP estimate matching exact unamalgamated LU work.
pub fn estimate_lu_flops(col_counts: &[usize]) -> f64 {
    let mut total = 0.0f64;
    for &c in col_counts {
        if c > 1 {
            let u = (c - 1) as f64;
            // Rank-1 outer product update 2*u^2 + panel scaling/trsv 2*u.
            total += 2.0 * u * u + 2.0 * u;
        }
    }
    total
}

/// Compute the elimination forest of the symmetric graph `G(A + A^T)` from a CSC pattern
/// `(n, col_ptr, row_idx)`.
///
/// Works on lower-triangular, upper-triangular, full symmetric, or general unsymmetric CSC
/// inputs by symmetrizing every off-diagonal edge `(i, j)` to `lo = min(i, j)`, `hi = max(i, j)`.
/// Uses Davis's path-compressing elimination tree algorithm in `O(nnz * alpha(n))` time.
///
/// Returns `parent` of length `n` with [`NO_PARENT`] for roots.
pub fn build_sym_etree(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        col_ptr.len() >= n + 1,
        "col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );
    assert!(
        n < u32::MAX as usize,
        "matrix dimension {n} exceeds u32::MAX - 1"
    );

    // Bucket strictly-upper symmetric edges: for each off-diagonal (i, j), store lo = min(i, j)
    // in row bucket hi = max(i, j). Duplicates are harmless because the path-compressing
    // early exit (`next == ku`) terminates in O(1) on repeats.
    let mut row_counts = vec![0u32; n];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            debug_assert!(i < n, "row index {i} out of bounds for n = {n}");
            if i > j {
                row_counts[i] += 1;
            } else if i < j {
                row_counts[j] += 1;
            }
        }
    }

    let mut row_ptr = vec![0usize; n + 1];
    let mut cur = vec![0usize; n];
    let mut acc = 0usize;
    for i in 0..n {
        row_ptr[i] = acc;
        cur[i] = acc;
        acc += row_counts[i] as usize;
    }
    row_ptr[n] = acc;

    let mut row_cols = vec![0u32; acc];
    for j in 0..n {
        let ju = j as u32;
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i > j {
                let dst = cur[i];
                cur[i] = dst + 1;
                row_cols[dst] = ju;
            } else if i < j {
                let dst = cur[j];
                cur[j] = dst + 1;
                row_cols[dst] = i as u32;
            }
        }
    }

    etree_from_upper_buckets(n, &row_ptr, &row_cols)
}

/// Minimum `nnz` before the bucket construction fans out to scoped threads (avoiding OS thread
/// creation storms on small/medium matrices where serial bucketing finishes in < 2 ms).
const PAR_BUCKET_MIN_NNZ: usize = 1_500_000;

/// Resolve a requested thread count (`0` = automatic, capped at 8) for symbolic analysis.
pub(crate) fn resolve_threads(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8)
    } else {
        requested.min(16)
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut u32);
// SAFETY: every thread writes to a disjoint index range derived from per-thread prefix cursors.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// CSR-like buckets of the off-diagonal undirected edges `{lo, hi}` (`lo < hi`) of the permuted
/// symmetrized graph, produced by [`bucket_sym_edges`].
pub(crate) struct EdgeBuckets {
    /// Bucket pointers (length `n + 1`).
    pub ptr: Vec<usize>,
    /// Concatenated bucket contents (duplicates preserved, per-bucket order = column order of `A`).
    pub vals: Vec<u32>,
    /// Number of directed off-diagonal entries of the permuted `A` (before deduplication).
    pub off_diag_directed: usize,
}

/// Bucket every off-diagonal entry `(ni, nj)` of the permuted matrix (`ni = row_map[old_i]`,
/// `nj = col_map[old_j]`) into `bucket = hi` storing `lo` (`by_hi = true`, used by the elimination
/// tree) or `bucket = lo` storing `hi` (`by_hi = false`, used for the lower-triangular pattern).
///
/// Counting and scattering run over `nnz`-balanced column chunks on scoped threads. Each thread
/// owns a private cursor array initialised from the per-thread prefix sums, so writes are disjoint
/// and the result is bit-for-bit identical to the serial order for any thread count.
pub(crate) fn bucket_sym_edges(
    mat: &CscMatrix,
    col_map: &[u32],
    row_map: &[u32],
    by_hi: bool,
    threads: usize,
) -> EdgeBuckets {
    bucket_sym_edges_with_min_nnz(mat, col_map, row_map, by_hi, threads, PAR_BUCKET_MIN_NNZ)
}

fn bucket_sym_edges_with_min_nnz(
    mat: &CscMatrix,
    col_map: &[u32],
    row_map: &[u32],
    by_hi: bool,
    threads: usize,
    par_min_nnz: usize,
) -> EdgeBuckets {
    let n = mat.n_cols;
    let nnz = mat.nnz();
    let t = if nnz >= par_min_nnz {
        crate::parallel::scoped_thread_limit(threads).clamp(1, 16)
    } else {
        1
    };

    // nnz-balanced column chunk boundaries.
    let mut bounds = vec![0usize; t + 1];
    for k in 1..t {
        let target = k * nnz / t;
        bounds[k] = mat.col_ptr.partition_point(|&p| p < target).min(n);
    }
    bounds[t] = n;
    for k in 1..=t {
        bounds[k] = bounds[k].max(bounds[k - 1]);
    }

    let col_ptr = &mat.col_ptr;
    let row_idx = &mat.row_idx;
    let bucket_of = move |ni: u32, nj: u32| -> (usize, u32) {
        let (lo, hi) = if ni > nj { (nj, ni) } else { (ni, nj) };
        if by_hi {
            (hi as usize, lo)
        } else {
            (lo as usize, hi)
        }
    };

    // Pass 1: per-thread bucket counts.
    let mut counts: Vec<Vec<u32>> = (0..t).map(|_| vec![0u32; n]).collect();
    let mut off_per_thread = vec![0usize; t];
    let count_chunk = |c0: usize, c1: usize, cnt: &mut [u32]| -> usize {
        let mut off = 0usize;
        for old_j in c0..c1 {
            let nj = col_map[old_j];
            for &old_i in &row_idx[col_ptr[old_j]..col_ptr[old_j + 1]] {
                let ni = row_map[old_i];
                if ni != nj {
                    off += 1;
                    cnt[bucket_of(ni, nj).0] += 1;
                }
            }
        }
        off
    };
    if t == 1 {
        off_per_thread[0] = count_chunk(0, n, &mut counts[0]);
    } else {
        let count_chunk = &count_chunk;
        let bounds = &bounds;
        std::thread::scope(|s| {
            for ((k, cnt), off) in counts.iter_mut().enumerate().zip(off_per_thread.iter_mut()) {
                s.spawn(move || {
                    *off = count_chunk(bounds[k], bounds[k + 1], cnt);
                });
            }
        });
    }
    let off_diag_directed: usize = off_per_thread.iter().sum();

    // Prefix sums and conversion of per-thread counts into per-thread write cursors.
    let mut ptr = vec![0usize; n + 1];
    let mut acc = 0usize;
    for b in 0..n {
        ptr[b] = acc;
        let mut running = acc;
        for cnt in counts.iter_mut() {
            let c = cnt[b] as usize;
            cnt[b] = running as u32;
            running += c;
        }
        acc = running;
    }
    ptr[n] = acc;
    assert!(
        acc <= u32::MAX as usize,
        "symmetrized pattern has {acc} edges, exceeding u32 cursor range"
    );

    // Pass 2: disjoint parallel scatter.
    let mut vals = vec![0u32; acc];
    let out = SendPtr(vals.as_mut_ptr());
    let scatter_chunk = move |c0: usize, c1: usize, cur: &mut [u32]| {
        let out = out;
        for old_j in c0..c1 {
            let nj = col_map[old_j];
            for &old_i in &row_idx[col_ptr[old_j]..col_ptr[old_j + 1]] {
                let ni = row_map[old_i];
                if ni != nj {
                    let (b, v) = bucket_of(ni, nj);
                    let dst = cur[b] as usize;
                    cur[b] = (dst + 1) as u32;
                    // SAFETY: `dst` lies in this thread's private slice of bucket `b`.
                    unsafe { *out.0.add(dst) = v };
                }
            }
        }
    };
    if t == 1 {
        scatter_chunk(0, n, &mut counts[0]);
    } else {
        let scatter_chunk = &scatter_chunk;
        let bounds = &bounds;
        std::thread::scope(|s| {
            for (k, cur) in counts.iter_mut().enumerate() {
                s.spawn(move || scatter_chunk(bounds[k], bounds[k + 1], cur));
            }
        });
    }

    EdgeBuckets {
        ptr,
        vals,
        off_diag_directed,
    }
}

/// Build compact `u32` column and row maps for a permuted symmetrized graph.
/// `col_map[old_c] = inv_perm[old_c]`, `row_map[old_r] = inv_perm[row_to_col[old_r]]`
/// (or `col_map` itself when there is no matching or the matching is the identity).
pub(crate) fn permuted_maps(
    row_to_col: Option<&[usize]>,
    inv_perm: &[usize],
) -> (Vec<u32>, Option<Vec<u32>>) {
    let col_map: Vec<u32> = inv_perm.iter().map(|&x| x as u32).collect();
    let row_map = row_to_col.and_then(|r2c| {
        if r2c.iter().enumerate().all(|(i, &mr)| i == mr) {
            None
        } else {
            Some(r2c.iter().map(|&mr| inv_perm[mr] as u32).collect())
        }
    });
    (col_map, row_map)
}

/// Compute the elimination forest of `G(Q^T (P_m A + (P_m A)^T) Q)` directly from unpermuted
/// `CscMatrix` `mat`, optional matching `row_to_col` (`(P_m A)[row_to_col[old_r], j] = A[old_r, j]`),
/// and ordering inverse permutation `inv_perm` (`inv_perm[matched_idx] = ordered_idx`),
/// without allocating a permuted matrix.
///
/// Runs in `O(nnz * alpha(n))` time and returns `parent` of length `n` with [`NO_PARENT`] for roots.
pub fn build_sym_etree_permuted(
    mat: &CscMatrix,
    row_to_col: Option<&[usize]>,
    inv_perm: &[usize],
) -> Vec<usize> {
    build_sym_etree_permuted_par(mat, row_to_col, inv_perm, 1)
}

/// Multi-threaded variant of [`build_sym_etree_permuted`] (`threads` as in `LuOptions::num_threads`,
/// `0` = automatic). The result is identical for every thread count.
pub fn build_sym_etree_permuted_par(
    mat: &CscMatrix,
    row_to_col: Option<&[usize]>,
    inv_perm: &[usize],
    threads: usize,
) -> Vec<usize> {
    assert!(
        mat.is_square(),
        "build_sym_etree_permuted requires a square matrix, got {}x{}",
        mat.n_rows,
        mat.n_cols
    );
    let n = mat.n_cols;
    if n == 0 {
        return Vec::new();
    }
    assert_eq!(inv_perm.len(), n);
    if let Some(r2c) = row_to_col {
        assert_eq!(r2c.len(), n);
    }
    assert!(
        n < u32::MAX as usize,
        "matrix dimension {n} exceeds u32::MAX - 1"
    );

    let (col_map, row_map_owned) = permuted_maps(row_to_col, inv_perm);
    let row_map: &[u32] = row_map_owned.as_deref().unwrap_or(&col_map);
    let buckets = bucket_sym_edges(mat, &col_map, row_map, true, resolve_threads(threads));
    etree_from_upper_buckets(n, &buckets.ptr, &buckets.vals)
}

/// Core Davis path-compressing elimination tree over row buckets `row_cols[row_ptr[k]..row_ptr[k+1]]`
/// containing entries `j < k`.
#[inline]
fn etree_from_upper_buckets(n: usize, row_ptr: &[usize], row_cols: &[u32]) -> Vec<usize> {
    let mut parent = vec![NO_PARENT; n];
    let mut ancestor = vec![u32::MAX; n];

    for k in 0..n {
        let ku = k as u32;
        for &j in &row_cols[row_ptr[k]..row_ptr[k + 1]] {
            let mut i = j;
            loop {
                let iu = i as usize;
                let next = ancestor[iu];
                if next == ku {
                    break;
                }
                ancestor[iu] = ku;
                if next == u32::MAX {
                    parent[iu] = k;
                    break;
                }
                i = next;
            }
        }
    }

    parent
}

/// Compute the exact column elimination tree (`col_etree` of `A^T A`, Gilbert-Ng-Peyton 1994)
/// directly from CSC `(n_rows, n_cols, col_ptr, row_idx)` WITHOUT forming `A^T A`.
///
/// Runs in `O(nnz(A) * alpha(n_cols))` time and `O(n_rows + n_cols)` memory.
/// Returns `parent` of length `n_cols` with [`NO_PARENT`] for roots.
pub fn build_col_etree(
    n_rows: usize,
    n_cols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Vec<usize> {
    if n_cols == 0 {
        return Vec::new();
    }
    assert!(
        col_ptr.len() >= n_cols + 1,
        "col_ptr length {} < n_cols + 1 ({})",
        col_ptr.len(),
        n_cols + 1
    );
    assert!(
        n_cols < u32::MAX as usize,
        "n_cols = {n_cols} exceeds u32::MAX - 1"
    );

    let mut parent = vec![NO_PARENT; n_cols];
    let mut ancestor = vec![u32::MAX; n_cols];
    // `prev[r]` stores the most recent column index `j < k` that had a nonzero in row `r`.
    let mut prev = vec![u32::MAX; n_rows];

    for k in 0..n_cols {
        let ku = k as u32;
        for &r in &row_idx[col_ptr[k]..col_ptr[k + 1]] {
            debug_assert!(r < n_rows, "row index {r} out of bounds for n_rows={n_rows}");
            let mut i = prev[r];
            prev[r] = ku;
            if i == u32::MAX {
                continue;
            }
            while i < ku {
                let iu = i as usize;
                let next = ancestor[iu];
                if next == ku {
                    break;
                }
                ancestor[iu] = ku;
                if next == u32::MAX {
                    parent[iu] = k;
                    break;
                }
                i = next;
            }
        }
    }

    parent
}

/// Compute the exact column elimination tree of `A * Q` (where column `k` of `A * Q` is
/// column `col_perm[k]` of `A`) directly without permuting `A`.
pub fn build_col_etree_permuted(mat: &CscMatrix, col_perm: &[usize]) -> Vec<usize> {
    let n_rows = mat.n_rows;
    let n_cols = mat.n_cols;
    if n_cols == 0 {
        return Vec::new();
    }
    assert_eq!(col_perm.len(), n_cols);
    assert!(
        n_cols < u32::MAX as usize,
        "n_cols = {n_cols} exceeds u32::MAX - 1"
    );

    let mut parent = vec![NO_PARENT; n_cols];
    let mut ancestor = vec![u32::MAX; n_cols];
    let mut prev = vec![u32::MAX; n_rows];

    for (k, &old_c) in col_perm.iter().enumerate() {
        let ku = k as u32;
        for &r in &mat.row_idx[mat.col_ptr[old_c]..mat.col_ptr[old_c + 1]] {
            let mut i = prev[r];
            prev[r] = ku;
            if i == u32::MAX {
                continue;
            }
            while i < ku {
                let iu = i as usize;
                let next = ancestor[iu];
                if next == ku {
                    break;
                }
                ancestor[iu] = ku;
                if next == u32::MAX {
                    parent[iu] = k;
                    break;
                }
                i = next;
            }
        }
    }

    parent
}

/// Non-recursive DFS postordering of an elimination forest (`NO_PARENT` for roots).
///
/// Children of each node are visited in ascending order of subtree size (smallest child first,
/// largest child last, tie-broken by ascending node index). Placing the heaviest separator-spine
/// child immediately before its parent enables zero-fill contiguous supernode amalgamation while
/// keeping small contribution blocks below large subtrees on the frontal stack.
///
/// Returns `(post, inv_post)` where `post[new] = old` and `inv_post[old] = new`.
pub fn postorder_etree(parent: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let n = parent.len();
    let mut size = vec![1usize; n];
    let mut post = vec![0; n];
    let mut inv_post = vec![0; n];
    if parent.iter().enumerate().all(|(v, &p)| p > v) {
        // Standard elimination tree. Children precede their parent.
        for (v, &p) in parent.iter().enumerate() {
            if p != NO_PARENT {
                size[p] += size[v];
            }
        }
    } else {
        // Arbitrarily numbered forest. Reuse the two output arrays as
        // pending child counts and a queue of completed subtrees.
        for &p in parent {
            if p != NO_PARENT {
                post[p] += 1;
            }
        }
        let mut tail = 0;
        for (v, &count) in post.iter().enumerate() {
            if count == 0 {
                inv_post[tail] = v;
                tail += 1;
            }
        }
        for i in 0..n {
            assert!(i < tail, "parent array contains a cycle");
            let v = inv_post[i];
            let p = parent[v];
            if p != NO_PARENT {
                size[p] += size[v];
                post[p] -= 1;
                if post[p] == 0 {
                    inv_post[tail] = p;
                    tail += 1;
                }
            }
        }
    }

    // Every subtree occupies a contiguous interval ending at its root.
    // Roots retain input order. Link the other vertices into size buckets
    // in reverse vertex order. A non-root subtree has at most n-1 nodes.
    let mut heads = vec![NO_PARENT; n];
    let mut end = 0;
    let mut largest = 0;
    for (v, &p) in parent.iter().enumerate() {
        let len = size[v];
        if p == NO_PARENT {
            end += len;
            inv_post[v] = end - 1;
            size[v] = end - 1;
        } else {
            post[v] = heads[len];
            heads[len] = v;
            largest = largest.max(len);
        }
    }
    debug_assert_eq!(end, n);

    // Every parent is strictly larger than its children, hence its
    // position is already known. Replace size by the exclusive end of
    // its unassigned interval. Filling from right to left places siblings
    // in ascending (subtree size, vertex) order without lists or sorting.
    for len in (1..=largest).rev() {
        let mut v = heads[len];
        while v != NO_PARENT {
            let p = parent[v];
            let pos = size[p] - 1;
            size[p] -= len;
            size[v] = pos;
            inv_post[v] = pos;
            v = post[v];
        }
    }
    for (v, &i) in inv_post.iter().enumerate() {
        post[i] = v;
    }
    (post, inv_post)
}

/// Exact Gilbert-Ng-Peyton (1994) symmetric-envelope column counts (including the diagonal entry
/// in every column), accelerated with Davis's directed postorder DSU in compact 32-bit arrays.
///
/// Inputs `col_ptr` and `row_idx` must represent the lower triangle (or full symmetric pattern;
/// entries with `i <= j` are skipped) of the symmetrized graph `G(A + A^T)` in the same vertex
/// numbering as `parent` (`NO_PARENT` for roots), and `post[k] = j` is a postordering of `parent`.
///
/// Returns `col_counts` of length `n` indexed by the same vertex numbering as `parent`.
pub fn col_counts_sym(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    parent: &[usize],
    post: &[usize],
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        col_ptr.len() >= n + 1,
        "col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );
    assert_eq!(parent.len(), n);
    assert_eq!(post.len(), n);
    assert!(
        n < i32::MAX as usize,
        "n = {n} exceeds supported i32 index range"
    );

    const UNSET: u32 = u32::MAX;
    let mut first = vec![UNSET; n];
    let mut delta = vec![0i32; n];

    // Identify elimination tree leaves and compute `first[j]` = minimum postorder index in subtree(j).
    for (k, &j) in post.iter().enumerate() {
        let ku = k as u32;
        if first[j] == UNSET {
            delta[j] = 1;
        }
        let mut r = j;
        while r != NO_PARENT && first[r] == UNSET {
            first[r] = ku;
            r = parent[r];
        }
    }

    for &p in parent {
        if p != NO_PARENT {
            delta[p] -= 1;
        }
    }

    // Davis's directed postorder DSU for exact LCA(prevleaf[i], j) in O(nnz * alpha(n)).
    let mut dsu_parent: Vec<u32> = (0..n as u32).collect();
    let mut maxfirst = vec![-1i32; n];
    let mut prevleaf = vec![UNSET; n];

    for (k, &j) in post.iter().enumerate() {
        let ju = j as u32;
        let ki = k as i32;
        let j_first = first[j] as i32;
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            debug_assert!(i < n, "row index {i} out of bounds for n = {n}");
            if i <= j {
                continue;
            }
            if j_first > maxfirst[i] {
                delta[j] += 1;
                maxfirst[i] = ki;
                let prev = prevleaf[i];
                if prev != UNSET {
                    let lca = dsu_find_u32(&mut dsu_parent, prev) as usize;
                    delta[lca] -= 1;
                }
                prevleaf[i] = ju;
            }
        }

        let p = parent[j];
        if p != NO_PARENT {
            dsu_parent[j] = p as u32;
        }
    }

    // Accumulate delta bottom-up in postorder.
    for &j in post {
        let p = parent[j];
        if p != NO_PARENT {
            delta[p] += delta[j];
        }
    }

    delta
        .into_iter()
        .map(|c| {
            debug_assert!(c >= 1, "column count must be >= 1, got {c}");
            c as usize
        })
        .collect()
}

/// Compact `u32` row-index variant of [`col_counts_sym`] used internally by [`crate::symbolic::analyze_symbolic`]
/// to halve memory bandwidth when scanning strictly-lower postordered adjacency lists.
pub(crate) fn col_counts_sym_u32(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[u32],
    parent: &[usize],
    post: &[usize],
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    assert!(col_ptr.len() >= n + 1);
    assert_eq!(parent.len(), n);
    assert_eq!(post.len(), n);
    assert!(n < i32::MAX as usize);

    const UNSET: u32 = u32::MAX;
    let mut first = vec![UNSET; n];
    let mut delta = vec![0i32; n];

    for (k, &j) in post.iter().enumerate() {
        let ku = k as u32;
        if first[j] == UNSET {
            delta[j] = 1;
        }
        let mut r = j;
        while r != NO_PARENT && first[r] == UNSET {
            first[r] = ku;
            r = parent[r];
        }
    }

    for &p in parent {
        if p != NO_PARENT {
            delta[p] -= 1;
        }
    }

    let mut dsu_parent: Vec<u32> = (0..n as u32).collect();
    let mut maxfirst = vec![-1i32; n];
    let mut prevleaf = vec![UNSET; n];

    for (k, &j) in post.iter().enumerate() {
        let ju = j as u32;
        let ki = k as i32;
        let j_first = first[j] as i32;
        for &iu32 in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            let i = iu32 as usize;
            debug_assert!(i < n);
            if i <= j {
                continue;
            }
            if j_first > maxfirst[i] {
                delta[j] += 1;
                maxfirst[i] = ki;
                let prev = prevleaf[i];
                if prev != UNSET {
                    let lca = dsu_find_u32(&mut dsu_parent, prev) as usize;
                    delta[lca] -= 1;
                }
                prevleaf[i] = ju;
            }
        }

        let p = parent[j];
        if p != NO_PARENT {
            dsu_parent[j] = p as u32;
        }
    }

    for &j in post {
        let p = parent[j];
        if p != NO_PARENT {
            delta[p] += delta[j];
        }
    }

    delta
        .into_iter()
        .map(|c| {
            debug_assert!(c >= 1, "column count must be >= 1, got {c}");
            c as usize
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    /// Build lower-triangular CSC pattern from undirected edges (plus diagonal).
    fn lower_csc_from_edges(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut cols: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        for &(u, v) in edges {
            let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
            cols[lo].push(hi);
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for mut c in cols {
            c.sort_unstable();
            c.dedup();
            row_idx.extend_from_slice(&c);
            col_ptr.push(row_idx.len());
        }
        (col_ptr, row_idx)
    }

    /// Dense symbolic Cholesky oracle returning exact `(parent, col_counts)`.
    fn dense_sym_oracle(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let mut l = vec![vec![false; n]; n];
        for j in 0..n {
            l[j][j] = true;
            for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
                if i >= j {
                    l[i][j] = true;
                } else {
                    l[j][i] = true;
                }
            }
        }
        for k in 0..n {
            let mut rows = Vec::new();
            for i in (k + 1)..n {
                if l[i][k] {
                    rows.push(i);
                }
            }
            for idx1 in 0..rows.len() {
                let c = rows[idx1];
                for &r in &rows[(idx1 + 1)..] {
                    l[r][c] = true;
                }
            }
        }
        let mut parent = vec![NO_PARENT; n];
        let mut counts = vec![0usize; n];
        for j in 0..n {
            let mut cnt = 0;
            for i in j..n {
                if l[i][j] {
                    cnt += 1;
                    if i > j && parent[j] == NO_PARENT {
                        parent[j] = i;
                    }
                }
            }
            counts[j] = cnt;
        }
        (parent, counts)
    }

    #[test]
    fn test_sym_etree_and_col_counts_match_dense_oracle() {
        // Pseudo-random sparse graphs + 5x5 2D grid + arrow graph.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        for &n in &[1usize, 2, 7, 16, 35, 64] {
            let mut edges = Vec::new();
            let num_edges = n * 2;
            for _ in 0..num_edges {
                let u = (next_u64() as usize) % n;
                let v = (next_u64() as usize) % n;
                if u != v {
                    edges.push((u, v));
                }
            }
            let (col_ptr, row_idx) = lower_csc_from_edges(n, &edges);
            let (exp_parent, exp_counts) = dense_sym_oracle(n, &col_ptr, &row_idx);

            let got_parent = build_sym_etree(n, &col_ptr, &row_idx);
            assert_eq!(got_parent, exp_parent, "etree mismatch for n={n}");

            let (post, inv_post) = postorder_etree(&got_parent);
            assert_eq!(post.len(), n);
            for (k, &u) in post.iter().enumerate() {
                assert_eq!(inv_post[u], k);
            }
            let got_counts = col_counts_sym(n, &col_ptr, &row_idx, &got_parent, &post);
            assert_eq!(got_counts, exp_counts, "col_counts mismatch for n={n}");
        }
    }

    #[test]
    fn test_col_etree_matches_explicit_ata_etree() {
        // Test rectangular and square unsymmetric matrices against explicit A^T A sym_etree.
        let mut seed = 0xdead_beef_cafe_1234u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };

        for &(m, n) in &[(10usize, 10usize), (25, 18), (15, 22), (40, 40)] {
            let mut trip = TripletMatrix::new(m, n);
            for c in 0..n {
                let deg = 1 + ((next_u64() as usize) % 4);
                for _ in 0..deg {
                    let r = (next_u64() as usize) % m;
                    trip.push(r, c, 1.0);
                }
            }
            let a = trip.to_csc().unwrap();
            let got = build_col_etree(m, n, &a.col_ptr, &a.row_idx);

            // Explicitly form pattern of A^T A.
            let mut ata_edges = Vec::new();
            for r in 0..m {
                let mut cols_in_row = Vec::new();
                for c in 0..n {
                    if a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]]
                        .binary_search(&r)
                        .is_ok()
                    {
                        cols_in_row.push(c);
                    }
                }
                for i in 0..cols_in_row.len() {
                    for j in (i + 1)..cols_in_row.len() {
                        ata_edges.push((cols_in_row[i], cols_in_row[j]));
                    }
                }
            }
            let (ata_ptr, ata_row) = lower_csc_from_edges(n, &ata_edges);
            let exp = build_sym_etree(n, &ata_ptr, &ata_row);
            assert_eq!(got, exp, "col_etree mismatch for {m}x{n}");

            // Also verify build_col_etree_permuted with a non-trivial column permutation.
            let perm: Vec<usize> = (0..n).rev().collect();
            let got_perm = build_col_etree_permuted(&a, &perm);
            let id_r: Vec<usize> = (0..m).collect();
            let ap = a.permute(&id_r, &perm).unwrap();
            let exp_perm = build_col_etree(m, n, &ap.col_ptr, &ap.row_idx);
            assert_eq!(got_perm, exp_perm, "col_etree_permuted mismatch for {m}x{n}");
        }
    }

    #[test]
    fn test_sym_etree_permuted_matches_explicit_permuted_aat() {
        let n = 16;
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            // Shifted cycle + extra unsymmetric entries.
            trip.push((j + 1) % n, j, 2.0);
            trip.push((j + 3) % n, j, -0.5);
            trip.push((j * 5 + 2) % n, j, 0.25);
        }
        let a = trip.to_csc().unwrap();

        // Matching shifts row (j+1)%n back to diagonal j: col_to_row[j] = (j+1)%n.
        let col_to_row: Vec<usize> = (0..n).map(|j| (j + 1) % n).collect();
        let mut row_to_col = vec![0usize; n];
        for (j, &r) in col_to_row.iter().enumerate() {
            row_to_col[r] = j;
        }
        // Arbitrary permutation Q.
        let ord_perm: Vec<usize> = (0..n).map(|k| (k * 7 + 3) % n).collect();
        let mut inv_perm = vec![0usize; n];
        for (k, &old) in ord_perm.iter().enumerate() {
            inv_perm[old] = k;
        }

        let got = build_sym_etree_permuted(&a, Some(&row_to_col), &inv_perm);

        // Explicit: perm_r[k] = col_to_row[ord_perm[k]], perm_c[k] = ord_perm[k].
        let perm_r: Vec<usize> = ord_perm.iter().map(|&c| col_to_row[c]).collect();
        let b = a.permute(&perm_r, &ord_perm).unwrap();
        let (aat_ptr, aat_row) = b.build_aat_pattern();
        let exp = build_sym_etree(n, &aat_ptr, &aat_row);
        assert_eq!(got, exp);
    }

    #[test]
    fn test_parallel_bucketing_matches_serial_on_large_matrix() {
        // n = 40_000 with ~10 entries per column (400k nnz) crosses PAR_BUCKET_MIN_NNZ.
        let n = 40_000usize;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            trip.push(j, j, 2.0);
            for _ in 0..9 {
                trip.push(next() % n, j, 1.0);
            }
        }
        let a = trip.to_csc().unwrap();
        assert!(a.nnz() >= 250_000);

        let ord: Vec<usize> = (0..n).map(|k| (k * 7919 + 13) % n).collect();
        let mut inv = vec![0usize; n];
        for (k, &o) in ord.iter().enumerate() {
            inv[o] = k;
        }
        let r2c: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();

        let serial = build_sym_etree_permuted_par(&a, Some(&r2c), &inv, 1);
        for t in [2usize, 5, 8] {
            let par = build_sym_etree_permuted_par(&a, Some(&r2c), &inv, t);
            assert_eq!(par, serial, "etree differs for {t} threads");
        }

        let (col_map, row_map) = permuted_maps(Some(&r2c), &inv);
        let row_map = row_map.unwrap();
        for by_hi in [true, false] {
            let s = bucket_sym_edges_with_min_nnz(&a, &col_map, &row_map, by_hi, 1, 0);
            let p = bucket_sym_edges_with_min_nnz(&a, &col_map, &row_map, by_hi, 8, 0);
            assert_eq!(s.ptr, p.ptr);
            assert_eq!(s.vals, p.vals);
            assert_eq!(s.off_diag_directed, p.off_diag_directed);
        }
    }

    #[test]
    fn bucket_postorder_matches_sorted_dfs_for_arbitrary_labels() {
        fn visit(parent: &[usize], v: usize) -> Vec<usize> {
            let mut children: Vec<_> = (0..parent.len())
                .filter(|&u| parent[u] == v)
                .map(|u| visit(parent, u))
                .collect();
            children.sort_unstable_by_key(|path| (path.len(), *path.last().unwrap()));
            let mut result: Vec<_> = children.into_iter().flatten().collect();
            result.push(v);
            result
        }
        let mut rng = 43_u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) as usize
        };
        for n in 0..96 {
            let mut labels: Vec<_> = (0..n).collect();
            for run in 0..5 {
                if run != 0 {
                    for i in 1..n {
                        labels.swap(i, next() % (i + 1));
                    }
                }
                let mut parent = vec![NO_PARENT; n];
                for i in 0..n {
                    if i + 1 < n && next() % 9 != 0 {
                        parent[labels[i]] = labels[i + 1 + next() % (n - i - 1)];
                    }
                }
                let want: Vec<_> = (0..n)
                    .filter(|&v| parent[v] == NO_PARENT)
                    .flat_map(|v| visit(&parent, v))
                    .collect();
                let (post, inv) = postorder_etree(&parent);
                assert_eq!(post, want);
                for (i, &v) in post.iter().enumerate() {
                    assert_eq!(inv[v], i);
                }
            }
        }
    }

    #[test]
    fn test_postorder_deep_chain_stack_safe() {
        let n = 50_000;
        let mut parent = vec![NO_PARENT; n];
        for i in 0..(n - 1) {
            parent[i] = i + 1;
        }
        let (post, inv_post) = postorder_etree(&parent);
        assert_eq!(post.len(), n);
        for i in 0..n {
            assert_eq!(post[i], i);
            assert_eq!(inv_post[i], i);
        }
    }

    #[test]
    fn test_lu_front_flops_formulas() {
        // Dense k x k front: (2/3) k^3.
        let f_dense = lu_front_flops(12, 12);
        assert!((f_dense - (2.0 / 3.0) * 1728.0).abs() < 1e-10);
        // k = 4, m = 10: 2/3*64 + 2*16*6 + 2*4*36 = 42.666... + 192 + 288 = 522.666...
        let f_rect = lu_front_flops(4, 10);
        let expected = (2.0 / 3.0) * 64.0 + 2.0 * 16.0 * 6.0 + 2.0 * 4.0 * 36.0;
        assert!((f_rect - expected).abs() < 1e-10);
    }
}
