//! Dulmage-Mendelsohn / Tarjan Block Triangular Form (BTF) decomposition and fast block extraction.
//!
//! Given a square sparse matrix `A` and a maximum-cardinality transversal `P_m` (from MC64 or the
//! built-in iterative Hopcroft-Karp fallback), this module finds a symmetric permutation `Q` of the
//! matched matrix `M = P_m * A` via iterative (stack-safe) Tarjan Strongly Connected Components so
//! that `A_btf = Q * (P_m * A) * Q^T` is strictly **block upper triangular**:
//!
//! - `A_btf[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]`
//! - Every stored entry strictly below the diagonal blocks is identically absent.
//! - Every matched pivot lands on the main diagonal of `A_btf`.
//! - Every diagonal block `B_k` is irreducible (a single strongly connected component).

use std::ops::Range;

use crate::matrix::CscMatrix;
use crate::types::{BtfDecomposition, BtfMode, LuError, MatchingResult};

const UNMATCHED: usize = usize::MAX;

/// Default small-block dimension threshold matching `LuOptions::default().btf_small_block_limit`.
pub const DEFAULT_SMALL_BLOCK_LIMIT: usize = 64;

/// Summary of block-size classes in a BTF decomposition.
///
/// Invariant: `singletons + small_blocks + large_blocks == num_blocks`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BtfBlockStats {
    /// Total number of diagonal blocks.
    pub num_blocks: usize,
    /// Exact count of `1x1` singleton blocks.
    pub singletons: usize,
    /// Exact count of non-singleton small blocks (`2 <= dim <= small_block_limit`).
    pub small_blocks: usize,
    /// Exact count of large irreducible blocks (`dim > small_block_limit`).
    pub large_blocks: usize,
    /// Maximum diagonal block dimension (`0` if `n == 0`).
    pub max_block_size: usize,
    /// Small-block upper dimension limit used to classify `small_blocks` vs `large_blocks`.
    pub small_block_limit: usize,
}

/// Extracted diagonal block `k` of a BTF decomposition.
#[derive(Clone, Debug, PartialEq)]
pub enum BtfBlock {
    /// `1x1` singleton block stored inline with zero heap allocations.
    Singleton {
        /// Zero-based block index (`0..num_blocks`).
        block_id: usize,
        /// Row/column coordinate in BTF-permuted space (`block_offsets[block_id]`).
        btf_index: usize,
        /// Diagonal entry value (`0.0` if structurally missing).
        value: f64,
        /// Index into `A.values`, or `None` if structurally missing.
        val_idx: Option<usize>,
    },
    /// Irreducible diagonal block (`dim >= 2`) stored as a compact `dim x dim` `CscMatrix`.
    Block {
        /// Zero-based block index (`0..num_blocks`).
        block_id: usize,
        /// Starting index in BTF-permuted space (`block_offsets[block_id]`).
        btf_offset: usize,
        /// Compact `dim x dim` diagonal block in local coordinates `0..dim`.
        matrix: CscMatrix,
        /// Maps each nonzero `p` in `matrix.values` directly back to its index in `A.values`.
        val_map: Vec<usize>,
    },
}

impl BtfBlock {
    /// Zero-based block index (`0..num_blocks`).
    #[inline]
    pub fn block_id(&self) -> usize {
        match *self {
            BtfBlock::Singleton { block_id, .. } | BtfBlock::Block { block_id, .. } => block_id,
        }
    }

    /// Starting coordinate of this block in BTF-permuted space.
    #[inline]
    pub fn btf_offset(&self) -> usize {
        match *self {
            BtfBlock::Singleton { btf_index, .. } => btf_index,
            BtfBlock::Block { btf_offset, .. } => btf_offset,
        }
    }

    /// Block dimension (`1` for singletons, `>= 2` for `BtfBlock::Block`).
    #[inline]
    pub fn dim(&self) -> usize {
        match self {
            BtfBlock::Singleton { .. } => 1,
            BtfBlock::Block { matrix, .. } => matrix.n_cols,
        }
    }

    /// Number of stored entries inside this diagonal block.
    #[inline]
    pub fn nnz(&self) -> usize {
        match self {
            BtfBlock::Singleton { val_idx, .. } => usize::from(val_idx.is_some()),
            BtfBlock::Block { matrix, .. } => matrix.nnz(),
        }
    }

    /// Returns `true` if this is a `1x1` singleton block.
    #[inline]
    pub fn is_singleton(&self) -> bool {
        matches!(self, BtfBlock::Singleton { .. })
    }

    /// Materialize this diagonal block as `(CscMatrix, val_map)`.
    ///
    /// For non-singletons this clones the existing `CscMatrix` and `val_map`; for singletons it
    /// constructs a compact `1x1` `CscMatrix`.
    pub fn to_csc(&self) -> (CscMatrix, Vec<usize>) {
        match self {
            BtfBlock::Singleton { value, val_idx, .. } => match *val_idx {
                Some(idx) => (
                    CscMatrix {
                        n_rows: 1,
                        n_cols: 1,
                        col_ptr: vec![0, 1],
                        row_idx: vec![0],
                        values: vec![*value],
                    },
                    vec![idx],
                ),
                None => (
                    CscMatrix {
                        n_rows: 1,
                        n_cols: 1,
                        col_ptr: vec![0, 0],
                        row_idx: Vec::new(),
                        values: Vec::new(),
                    },
                    Vec::new(),
                ),
            },
            BtfBlock::Block {
                matrix, val_map, ..
            } => (matrix.clone(), val_map.clone()),
        }
    }
}

/// Extracted BTF diagonal blocks and flat off-diagonal upper-triangular CSC structure.
///
/// Off-diagonal upper-triangular entries are stored in CSC indexed by BTF column `c_btf in 0..n`.
/// Because columns of block `k` are contiguous (`block_offsets[k]..block_offsets[k + 1]`),
/// all off-diagonal entries for block-column `k` lie contiguously at
/// `upper_col_ptr[block_offsets[k]]..upper_col_ptr[block_offsets[k + 1]]`, enabling single-pass,
/// cache-friendly block back-substitution `b_upper -= A_{upper, k} * x_k` and transpose updates
/// without allocating off-diagonal submatrices.
#[derive(Clone, Debug)]
pub struct BtfExtractedBlocks {
    /// Order of the full matrix.
    pub n: usize,
    /// Block boundaries of length `num_blocks + 1` (`[start, end)` per block).
    pub block_offsets: Vec<usize>,
    /// Row permutation (`perm_r[r_btf] = old_row`).
    pub perm_r: Vec<usize>,
    /// Column permutation (`perm_c[c_btf] = old_col`).
    pub perm_c: Vec<usize>,
    /// Extracted diagonal blocks in topological block order `0..num_blocks`.
    pub blocks: Vec<BtfBlock>,
    /// Exact count of `1x1` singleton blocks.
    pub num_singletons: usize,
    /// Exact count of non-singleton small blocks (`2 <= dim <= small_block_limit`).
    pub num_small_blocks: usize,
    /// Exact count of large irreducible blocks (`dim > small_block_limit`).
    pub num_large_blocks: usize,
    /// Small-block threshold used to classify `num_small_blocks` vs `num_large_blocks`.
    pub small_block_limit: usize,
    /// Maximum diagonal block dimension.
    pub max_block_size: usize,
    /// Total stored entries across all diagonal blocks.
    pub nnz_diag_blocks: usize,
    /// Total stored entries strictly above the diagonal blocks.
    pub nnz_upper: usize,
    /// Column pointers of length `n + 1` into `upper_row_idx`/`upper_val`/`upper_val_map`,
    /// indexed by BTF column `c_btf`.
    pub upper_col_ptr: Vec<usize>,
    /// BTF row indices strictly above the diagonal block (`r_btf < block_start(c_btf)`),
    /// sorted ascending within each column `c_btf`.
    pub upper_row_idx: Vec<usize>,
    /// Off-diagonal upper-triangular numerical values.
    pub upper_val: Vec<f64>,
    /// Maps each off-diagonal upper entry `p` directly back to its index in `A.values`.
    pub upper_val_map: Vec<usize>,
}

impl BtfExtractedBlocks {
    /// Total number of diagonal blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Block-size summary statistics.
    #[inline]
    pub fn block_stats(&self) -> BtfBlockStats {
        BtfBlockStats {
            num_blocks: self.blocks.len(),
            singletons: self.num_singletons,
            small_blocks: self.num_small_blocks,
            large_blocks: self.num_large_blocks,
            max_block_size: self.max_block_size,
            small_block_limit: self.small_block_limit,
        }
    }

    /// BTF column/row range `[start, end)` spanned by diagonal block `block_id`.
    #[inline]
    pub fn block_range(&self, block_id: usize) -> Range<usize> {
        self.block_offsets[block_id]..self.block_offsets[block_id + 1]
    }

    /// Entry range in `upper_row_idx` / `upper_val` / `upper_val_map` belonging to block-column
    /// `block_id`.
    #[inline]
    pub fn upper_block_entry_range(&self, block_id: usize) -> Range<usize> {
        let start = self.block_offsets[block_id];
        let end = self.block_offsets[block_id + 1];
        self.upper_col_ptr[start]..self.upper_col_ptr[end]
    }

    /// Single-pass block back-substitution update:
    /// `rhs_btf[0..block_start] -= A_{upper, block_id} * x_block`.
    ///
    /// `x_block` has length `block_offsets[block_id + 1] - block_offsets[block_id]`, and
    /// `rhs_btf` has length `self.n` (indexed in BTF row coordinates).
    #[inline]
    pub fn back_sub_upper(&self, block_id: usize, x_block: &[f64], rhs_btf: &mut [f64]) {
        let start = self.block_offsets[block_id];
        let end = self.block_offsets[block_id + 1];
        debug_assert_eq!(x_block.len(), end - start);
        debug_assert_eq!(rhs_btf.len(), self.n);

        for local_c in 0..(end - start) {
            let xc = x_block[local_c];
            if xc == 0.0 {
                continue;
            }
            let c_btf = start + local_c;
            let p_start = self.upper_col_ptr[c_btf];
            let p_end = self.upper_col_ptr[c_btf + 1];
            for p in p_start..p_end {
                let r_btf = self.upper_row_idx[p];
                rhs_btf[r_btf] -= self.upper_val[p] * xc;
            }
        }
    }

    /// Single-pass transpose block forward-substitution update:
    /// `rhs_block -= A_{upper, block_id}^T * y_btf[0..block_start]`.
    ///
    /// Used when solving `A^T x = b` in forward block order `block_id = 0..num_blocks`.
    #[inline]
    pub fn forward_sub_upper_t(&self, block_id: usize, y_btf: &[f64], rhs_block: &mut [f64]) {
        let start = self.block_offsets[block_id];
        let end = self.block_offsets[block_id + 1];
        debug_assert_eq!(rhs_block.len(), end - start);
        debug_assert_eq!(y_btf.len(), self.n);

        for local_c in 0..(end - start) {
            let c_btf = start + local_c;
            let p_start = self.upper_col_ptr[c_btf];
            let p_end = self.upper_col_ptr[c_btf + 1];
            if p_start == p_end {
                continue;
            }
            let mut acc = 0.0f64;
            for p in p_start..p_end {
                acc += self.upper_val[p] * y_btf[self.upper_row_idx[p]];
            }
            rhs_block[local_c] -= acc;
        }
    }

    /// Update all diagonal block values and off-diagonal upper values in `O(nnz)` with zero
    /// allocations from a new `a_values` slice matching the original `A` sparsity pattern.
    pub fn refresh_values(&mut self, a_values: &[f64]) -> Result<(), LuError> {
        let expected_nnz = self.nnz_diag_blocks + self.nnz_upper;
        if a_values.len() != expected_nnz {
            return Err(LuError::DimensionMismatch(format!(
                "refresh_values length mismatch: got {}, expected {}",
                a_values.len(),
                expected_nnz
            )));
        }

        for block in &mut self.blocks {
            match block {
                BtfBlock::Singleton { value, val_idx, .. } => {
                    if let Some(idx) = *val_idx {
                        *value = a_values[idx];
                    } else {
                        *value = 0.0;
                    }
                }
                BtfBlock::Block {
                    matrix, val_map, ..
                } => {
                    for (dst, &src) in matrix.values.iter_mut().zip(val_map.iter()) {
                        *dst = a_values[src];
                    }
                }
            }
        }

        for (dst, &src) in self.upper_val.iter_mut().zip(self.upper_val_map.iter()) {
            *dst = a_values[src];
        }

        Ok(())
    }

    /// Update all diagonal block values and off-diagonal upper values in `O(nnz)` with zero
    /// allocations, applying diagonal equilibration `row_scale[i] * a_values[k] * col_scale[j]`
    /// where `row_scale` and `col_scale` are indexed in original matrix coordinates `0..n`.
    pub fn refresh_values_scaled(
        &mut self,
        a_values: &[f64],
        row_scale: &[f64],
        col_scale: &[f64],
    ) -> Result<(), LuError> {
        let expected_nnz = self.nnz_diag_blocks + self.nnz_upper;
        if a_values.len() != expected_nnz {
            return Err(LuError::DimensionMismatch(format!(
                "refresh_values_scaled nnz mismatch: got {}, expected {}",
                a_values.len(),
                expected_nnz
            )));
        }
        if row_scale.len() != self.n || col_scale.len() != self.n {
            return Err(LuError::DimensionMismatch(format!(
                "refresh_values_scaled scale length mismatch: row_scale={}, col_scale={}, n={}",
                row_scale.len(),
                col_scale.len(),
                self.n
            )));
        }

        let perm_r = &self.perm_r;
        let perm_c = &self.perm_c;

        for block in &mut self.blocks {
            match block {
                BtfBlock::Singleton {
                    btf_index,
                    value,
                    val_idx,
                    ..
                } => {
                    if let Some(idx) = *val_idx {
                        let dr = row_scale[perm_r[*btf_index]];
                        let dc = col_scale[perm_c[*btf_index]];
                        *value = dr * a_values[idx] * dc;
                    } else {
                        *value = 0.0;
                    }
                }
                BtfBlock::Block {
                    btf_offset,
                    matrix,
                    val_map,
                    ..
                } => {
                    let dim = matrix.n_cols;
                    let base = *btf_offset;
                    for local_c in 0..dim {
                        let dc = col_scale[perm_c[base + local_c]];
                        let p_start = matrix.col_ptr[local_c];
                        let p_end = matrix.col_ptr[local_c + 1];
                        for p in p_start..p_end {
                            let dr = row_scale[perm_r[base + matrix.row_idx[p]]];
                            matrix.values[p] = dr * a_values[val_map[p]] * dc;
                        }
                    }
                }
            }
        }

        for c_btf in 0..self.n {
            let dc = col_scale[perm_c[c_btf]];
            let p_start = self.upper_col_ptr[c_btf];
            let p_end = self.upper_col_ptr[c_btf + 1];
            for p in p_start..p_end {
                let dr = row_scale[perm_r[self.upper_row_idx[p]]];
                self.upper_val[p] = dr * a_values[self.upper_val_map[p]] * dc;
            }
        }

        Ok(())
    }
}

/// Compute an unweighted maximum-cardinality bipartite matching (maximum transversal) for a square
/// sparse matrix `a` using a fast diagonal-preserving greedy warm-start followed by iterative
/// (stack-safe) Hopcroft-Karp augmenting paths.
///
/// Only entries with `values[k] != 0.0` are treated as eligible pivot edges so explicit zeros in
/// the CSC pattern are avoided whenever a true nonzero transversal exists.
///
/// If the matrix is structurally singular (`structural_rank < n`), unmatched rows and columns are
/// paired deterministically in ascending order so `col_to_row` and `row_to_col` are always valid
/// inverse bijections on `0..n`.
pub fn max_cardinality_matching(a: &CscMatrix) -> Result<MatchingResult, LuError> {
    Ok(materialize(match_or_identity(a)?, a.n_cols))
}

// BTF needs only the transversal. Defer the two unit scale arrays until
// the caller actually keeps a split or requests the numerical matching.
struct Transversal {
    col_to_row: Vec<usize>,
    row_to_col: Vec<usize>,
    structural_rank: usize,
}

impl Transversal {
    fn maps(&self) -> (&[usize], &[usize]) {
        (&self.col_to_row, &self.row_to_col)
    }
}

fn materialize(matching: Option<Transversal>, n: usize) -> MatchingResult {
    match matching {
        Some(m) => MatchingResult {
            col_to_row: m.col_to_row,
            row_to_col: m.row_to_col,
            structural_rank: m.structural_rank,
            row_scale: vec![1.; n],
            col_scale: vec![1.; n],
        },
        None => MatchingResult::identity(n),
    }
}

fn match_or_identity(a: &CscMatrix) -> Result<Option<Transversal>, LuError> {
    if !a.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "max_cardinality_matching requires a square matrix, got {}x{}",
            a.n_rows, a.n_cols
        )));
    }
    let n = a.n_cols;
    let col_ptr = &a.col_ptr;
    let row_idx = &a.row_idx;
    let values = &a.values;
    let has_pivot = |j: usize| {
        let start = col_ptr[j];
        row_idx[start..col_ptr[j + 1]]
            .binary_search(&j)
            .is_ok_and(|p| values[start + p] != 0.)
    };
    // A nonzero diagonal is already a perfect matching. Keep that case
    // implicit so a discarded Auto probe needs no permutation or scales.
    let Some(first) = (0..n).find(|&j| !has_pivot(j)) else {
        return Ok(None);
    };
    let mut col_match = vec![UNMATCHED; n];
    let mut row_match = vec![UNMATCHED; n];
    let mut rank = 0usize;
    for j in 0..n {
        if j < first || (j != first && has_pivot(j)) {
            col_match[j] = j;
            row_match[j] = j;
            rank += 1;
        }
    }

    if rank < n {
        // Phase 0b: Greedy match remaining columns to their first unmatched nonzero row.
        for j in 0..n {
            if col_match[j] != UNMATCHED {
                continue;
            }
            for k in col_ptr[j]..col_ptr[j + 1] {
                if values[k] == 0.0 {
                    continue;
                }
                let r = row_idx[k];
                if row_match[r] == UNMATCHED {
                    col_match[j] = r;
                    row_match[r] = j;
                    rank += 1;
                    break;
                }
            }
        }
    }

    if rank < n {
        // Phase 0c: 1-step cheap lookahead (Duff's trick) augments length-3 paths in O(nnz).
        let mut col_scan = col_ptr[..n].to_vec();
        for j in 0..n {
            if col_match[j] != UNMATCHED {
                continue;
            }
            'outer: for k in col_ptr[j]..col_ptr[j + 1] {
                if values[k] == 0.0 {
                    continue;
                }
                let r = row_idx[k];
                let j2 = row_match[r];
                if j2 == UNMATCHED {
                    col_match[j] = r;
                    row_match[r] = j;
                    rank += 1;
                    break;
                }
                let end2 = col_ptr[j2 + 1];
                while col_scan[j2] < end2 {
                    let k2 = col_scan[j2];
                    col_scan[j2] = k2 + 1;
                    if values[k2] == 0.0 {
                        continue;
                    }
                    let r2 = row_idx[k2];
                    if row_match[r2] == UNMATCHED {
                        col_match[j2] = r2;
                        row_match[r2] = j2;
                        col_match[j] = r;
                        row_match[r] = j;
                        rank += 1;
                        break 'outer;
                    }
                }
            }
        }
    }

    if rank < n {
        // Phase 1: Exact iterative Hopcroft-Karp (BFS layering + iterative current-arc DFS).
        let mut dist = vec![usize::MAX; n];
        let mut queue = Vec::with_capacity(n);
        let mut cur_arc = vec![0usize; n];
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut unmatched_cols: Vec<usize> = (0..n).filter(|&j| col_match[j] == UNMATCHED).collect();

        loop {
            dist.fill(usize::MAX);
            queue.clear();

            for &j in &unmatched_cols {
                dist[j] = 0;
                queue.push(j);
            }

            let mut found_aug_dist = usize::MAX;
            let mut q_head = 0usize;
            while q_head < queue.len() {
                let u = queue[q_head];
                q_head += 1;
                let du = dist[u];
                if du >= found_aug_dist {
                    continue;
                }
                let next_d = du + 1;
                for k in col_ptr[u]..col_ptr[u + 1] {
                    if values[k] == 0.0 {
                        continue;
                    }
                    let r = row_idx[k];
                    let v = row_match[r];
                    if v == UNMATCHED {
                        if next_d < found_aug_dist {
                            found_aug_dist = next_d;
                        }
                    } else if dist[v] == usize::MAX {
                        dist[v] = next_d;
                        queue.push(v);
                    }
                }
            }

            if found_aug_dist == usize::MAX {
                break;
            }

            // Reset current-arc pointers for all visited columns in this BFS phase.
            for &u in &queue {
                cur_arc[u] = col_ptr[u];
            }

            let mut phase_augmented = 0usize;
            for &start_col in &unmatched_cols {
                if col_match[start_col] != UNMATCHED {
                    continue;
                }
                dfs_stack.clear();
                dfs_stack.push((start_col, UNMATCHED));

                while let Some(&(u, _)) = dfs_stack.last() {
                    let end = col_ptr[u + 1];
                    let du = dist[u];
                    let next_d = du + 1;
                    let mut pushed = false;
                    let mut augmented = false;

                    while cur_arc[u] < end {
                        let k = cur_arc[u];
                        cur_arc[u] = k + 1;
                        if values[k] == 0.0 {
                            continue;
                        }
                        let r = row_idx[k];
                        let v = row_match[r];
                        if v == UNMATCHED {
                            // Augment along the entire path currently on dfs_stack.
                            if let Some(top) = dfs_stack.last_mut() {
                                top.1 = r;
                            }
                            for &(c, matched_r) in &dfs_stack {
                                col_match[c] = matched_r;
                                row_match[matched_r] = c;
                                dist[c] = usize::MAX;
                            }
                            dfs_stack.clear();
                            rank += 1;
                            phase_augmented += 1;
                            augmented = true;
                            break;
                        } else if next_d < found_aug_dist && dist[v] == next_d {
                            if let Some(top) = dfs_stack.last_mut() {
                                top.1 = r;
                            }
                            dfs_stack.push((v, UNMATCHED));
                            pushed = true;
                            break;
                        }
                    }

                    if !pushed && !augmented {
                        dist[u] = usize::MAX;
                        dfs_stack.pop();
                    }
                }
            }

            if phase_augmented == 0 || rank == n {
                break;
            }

            unmatched_cols.retain(|&j| col_match[j] == UNMATCHED);
        }
    }

    // Complete unmatched rows/cols deterministically into valid inverse bijections.
    if rank < n {
        let mut free_row = 0usize;
        for j in 0..n {
            if col_match[j] == UNMATCHED {
                while row_match[free_row] != UNMATCHED {
                    free_row += 1;
                }
                col_match[j] = free_row;
                row_match[free_row] = j;
                free_row += 1;
            }
        }
    }

    Ok(Some(Transversal {
        col_to_row: col_match,
        row_to_col: row_match,
        structural_rank: rank,
    }))
}

/// Validate that `matching` provides valid inverse bijections `col_to_row` and `row_to_col` of
/// length `n`.
fn validate_matching(matching: &MatchingResult, n: usize) -> Result<(), LuError> {
    if matching.col_to_row.len() != n || matching.row_to_col.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "matching length mismatch: col_to_row={}, row_to_col={}, expected {n}",
            matching.col_to_row.len(),
            matching.row_to_col.len()
        )));
    }
    for j in 0..n {
        let r = matching.col_to_row[j];
        if r >= n || matching.row_to_col[r] != j {
            return Err(LuError::InvalidMatrix(format!(
                "matching is not a valid inverse bijection at col {j} -> row {r}"
            )));
        }
    }
    Ok(())
}

/// Compute the Block Triangular Form (Dulmage-Mendelsohn fine decomposition via iterative Tarjan
/// Strongly Connected Components) of a square sparse matrix `a`.
///
/// - If `matching` is `Some(m)`, uses `m.col_to_row` / `m.row_to_col` (`P_m * A`).
/// - If `matching` is `None`, computes an unweighted maximum-cardinality matching via
///   [`max_cardinality_matching`] first.
///
/// The resulting `BtfDecomposition` uses `perm[new] = old` so that
/// `A_btf[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]` is strictly **block upper triangular**:
/// every stored entry of `a` (including explicit zeros) maps to `block(r_new) <= block(c_new)`.
///
/// Completely iterative (non-recursive) and stack-safe for `n = 1,000,000+`.
pub fn btf_decompose(
    a: &CscMatrix,
    matching: Option<&MatchingResult>,
) -> Result<BtfDecomposition, LuError> {
    if !a.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "btf_decompose requires a square matrix, got {}x{}",
            a.n_rows, a.n_cols
        )));
    }
    let n = a.n_cols;
    if n == 0 {
        return Ok(BtfDecomposition::trivial(0));
    }

    if let Some(existing) = matching {
        return Ok(matched_split(a, existing, BtfMode::Force)?.unwrap());
    }
    let fallback = match_or_identity(a)?;
    Ok(components(a, fallback.as_ref().map(Transversal::maps), false).unwrap())
}

pub(crate) fn matched_split(
    a: &CscMatrix,
    matching: &MatchingResult,
    mode: BtfMode,
) -> Result<Option<BtfDecomposition>, LuError> {
    if mode == BtfMode::Off || a.n_cols == 0 {
        return Ok(None);
    }
    validate_matching(matching, a.n_cols)?;
    let maps = (&matching.col_to_row[..], &matching.row_to_col[..]);
    Ok(components(a, Some(maps), mode == BtfMode::Auto))
}

/// Structural first pass used by the hybrid driver. On a nonempty
/// Auto probe, a missing result certifies full structural rank and a
/// split rejected by the policy.
pub(crate) fn structural_split(
    a: &CscMatrix,
    mode: BtfMode,
) -> Result<Option<(MatchingResult, BtfDecomposition)>, LuError> {
    let n = a.n_cols;
    if mode == BtfMode::Off || n == 0 {
        return Ok(None);
    }
    let matching = match_or_identity(a)?;
    if let Some(m) = &matching
        && m.structural_rank != n
    {
        return Err(LuError::StructurallySingular {
            rank: m.structural_rank,
            n,
        });
    }
    let maps = matching.as_ref().map(Transversal::maps);
    let split = components(a, maps, mode == BtfMode::Auto);
    Ok(split.map(|btf| (materialize(matching, n), btf)))
}

fn components(
    a: &CscMatrix,
    maps: Option<(&[usize], &[usize])>,
    automatic: bool,
) -> Option<BtfDecomposition> {
    // All stack positions plus the two sentinels must fit. Keep the
    // public usize path for very large matrices.
    if a.n_cols < u32::MAX as usize {
        traverse(a, maps, automatic, |x| x as u32, |x| x as usize)
    } else {
        traverse(a, maps, automatic, |x| x, |x| x)
    }
}

// Edges go from each CSC column to the matched column of the stored row.
// This orientation emits sinks first, giving block upper triangular form
// without transposing the matrix. Explicit stored zeros are edges too.
fn traverse<I: Copy + Eq>(
    a: &CscMatrix,
    maps: Option<(&[usize], &[usize])>,
    automatic: bool,
    pack: impl Fn(usize) -> I,
    unpack: impl Fn(I) -> usize,
) -> Option<BtfDecomposition> {
    let n = a.n_cols;
    let row_to_col = maps.map(|(_, inv)| inv);
    let emitted = pack(n);
    let unvisited = pack(n + 1);
    let mut position = vec![unvisited; n];
    let mut active = Vec::with_capacity(n);
    let mut ancestors = Vec::with_capacity(n.min(4096));
    let mut q = if automatic {
        Vec::new()
    } else {
        Vec::with_capacity(n)
    };
    let mut block_offsets = vec![0];
    let mut singletons = 0;
    let mut max_block_size = 0;

    // Stack positions give the same order as discovery numbers on the
    // active vertices. Only a suffix is ever removed, and completed
    // vertices have a sentinel larger than any active index. Thus an
    // edge into an emitted component cannot lower the current lowlink.
    for start in 0..n {
        if position[start] != unvisited {
            continue;
        }
        let mut u = start;
        let mut next = a.col_ptr[u];
        let mut low = active.len();
        position[u] = pack(low);
        active.push(u);
        'visit: loop {
            let end = a.col_ptr[u + 1];
            while next < end {
                let row = a.row_idx[next];
                next += 1;
                let v = row_to_col.map_or(row, |inv| inv[row]);
                let p = position[v];
                if p == unvisited {
                    ancestors.push((pack(u), next, pack(low)));
                    u = v;
                    next = a.col_ptr[u];
                    low = active.len();
                    position[u] = pack(low);
                    active.push(u);
                    continue 'visit;
                }
                low = low.min(unpack(p));
            }

            if low == unpack(position[u]) {
                let size = active.len() - low;
                // Even if all remaining vertices are singletons, a
                // component covering at least 95% rules out both Auto
                // criteria. Skip the permutation and any unvisited roots.
                if automatic && n - size <= n / 20 {
                    return None;
                }
                for &v in &active[low..] {
                    position[v] = emitted;
                }
                q.extend_from_slice(&active[low..]);
                active.truncate(low);
                block_offsets.push(q.len());
                singletons += usize::from(size == 1);
                max_block_size = max_block_size.max(size);
            }
            let Some((parent, cursor, parent_low)) = ancestors.pop() else {
                break;
            };
            u = unpack(parent);
            next = cursor;
            low = low.min(unpack(parent_low));
        }
    }

    debug_assert_eq!(q.len(), n);
    debug_assert!(active.is_empty());
    let num_blocks = block_offsets.len() - 1;
    if automatic && !useful_split(n, num_blocks, max_block_size, singletons) {
        return None;
    }
    let perm_r = match maps {
        Some((to_row, _)) => q.iter().map(|&j| to_row[j]).collect(),
        None => q.clone(),
    };
    Some(BtfDecomposition {
        num_blocks,
        block_offsets,
        perm_r,
        perm_c: q,
        singletons,
        max_block_size,
    })
}

/// Convenience wrapper for [`btf_decompose`] when a `MatchingResult` is already available.
#[inline]
pub fn btf_decompose_with_matching(
    a: &CscMatrix,
    matching: &MatchingResult,
) -> Result<BtfDecomposition, LuError> {
    btf_decompose(a, Some(matching))
}

/// Fast `O(1)` heuristic deciding whether BTF block extraction and block-triangular factorization
/// should be enabled over factoring the matrix as a single block.
///
/// - Single irreducible blocks (`num_blocks <= 1`, e.g., connected PDE grids) return `false` so
///   callers take the zero-copy bypass path.
/// - Reducible matrices (circuits, DAGs, chemical process networks) where
///   `max_block_size < 0.85 * n` or `singletons > 0.05 * n` return `true`.
#[inline]
pub fn should_use_btf(btf: &BtfDecomposition) -> bool {
    useful_split(
        btf.perm_c.len(),
        btf.num_blocks,
        btf.max_block_size,
        btf.singletons,
    )
}

fn useful_split(n: usize, num_blocks: usize, max_block_size: usize, singletons: usize) -> bool {
    if n == 0 || num_blocks <= 1 {
        return false;
    }
    let nf = n as f64;
    (max_block_size as f64) < 0.85 * nf || (singletons as f64) > 0.05 * nf
}

/// Policy-aware BTF dispatch decision respecting [`BtfMode`].
#[inline]
pub fn should_use_btf_for_mode(btf: &BtfDecomposition, mode: BtfMode) -> bool {
    match mode {
        BtfMode::Off => false,
        BtfMode::Force => btf.num_blocks > 0,
        BtfMode::Auto => should_use_btf(btf),
    }
}

/// Compute exact counts of `1x1` singletons, small blocks (`2 <= dim <= small_block_limit`),
/// and large irreducible blocks (`dim > small_block_limit`).
pub fn btf_block_stats(btf: &BtfDecomposition, small_block_limit: usize) -> BtfBlockStats {
    let mut singletons = 0usize;
    let mut small_blocks = 0usize;
    let mut large_blocks = 0usize;
    let mut max_block_size = 0usize;

    for b in 0..btf.num_blocks {
        let dim = btf.block_offsets[b + 1] - btf.block_offsets[b];
        if dim > max_block_size {
            max_block_size = dim;
        }
        if dim == 1 {
            singletons += 1;
        } else if dim <= small_block_limit {
            small_blocks += 1;
        } else {
            large_blocks += 1;
        }
    }

    BtfBlockStats {
        num_blocks: btf.num_blocks,
        singletons,
        small_blocks,
        large_blocks,
        max_block_size,
        small_block_limit,
    }
}

/// Validate `btf` dimensions, `block_offsets`, and bijections `perm_r` / `perm_c`, returning
/// `inv_perm_r` (`inv_perm_r[old_row] = r_btf`).
fn validate_btf_and_invert_rows(
    n: usize,
    btf: &BtfDecomposition,
) -> Result<Vec<usize>, LuError> {
    if btf.perm_r.len() != n || btf.perm_c.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "BTF permutation length mismatch: perm_r={}, perm_c={}, n={n}",
            btf.perm_r.len(),
            btf.perm_c.len()
        )));
    }
    if btf.block_offsets.len() != btf.num_blocks + 1 {
        return Err(LuError::InvalidMatrix(format!(
            "BTF block_offsets.len() = {} != num_blocks + 1 ({})",
            btf.block_offsets.len(),
            btf.num_blocks + 1
        )));
    }
    if btf.block_offsets[0] != 0 || btf.block_offsets[btf.num_blocks] != n {
        return Err(LuError::InvalidMatrix(format!(
            "BTF block_offsets must start at 0 and end at {n}, got [{}, .., {}]",
            btf.block_offsets[0], btf.block_offsets[btf.num_blocks]
        )));
    }
    for b in 0..btf.num_blocks {
        if btf.block_offsets[b] >= btf.block_offsets[b + 1] {
            return Err(LuError::InvalidMatrix(format!(
                "BTF block {b} has non-positive size: [{}..{})",
                btf.block_offsets[b],
                btf.block_offsets[b + 1]
            )));
        }
    }

    let mut inv_perm_r = vec![usize::MAX; n];
    for (r_btf, &old_r) in btf.perm_r.iter().enumerate() {
        if old_r >= n || inv_perm_r[old_r] != usize::MAX {
            return Err(LuError::InvalidMatrix(
                "BTF perm_r is not a valid bijection".into(),
            ));
        }
        inv_perm_r[old_r] = r_btf;
    }

    let mut seen_c = vec![false; n];
    for &old_c in &btf.perm_c {
        if old_c >= n || seen_c[old_c] {
            return Err(LuError::InvalidMatrix(
                "BTF perm_c is not a valid bijection".into(),
            ));
        }
        seen_c[old_c] = true;
    }

    Ok(inv_perm_r)
}

/// Extract all diagonal blocks (`BtfBlock::Singleton` / `BtfBlock::Block`) and the flat
/// off-diagonal upper-triangular CSC structure in a single `O(n + nnz)` pass using the default
/// small-block limit (`64`).
#[inline]
pub fn extract_btf_blocks(
    a: &CscMatrix,
    btf: &BtfDecomposition,
) -> Result<BtfExtractedBlocks, LuError> {
    extract_btf_blocks_with_limit(a, btf, DEFAULT_SMALL_BLOCK_LIMIT)
}

/// Extract all diagonal blocks and off-diagonal upper-triangular entries with a caller-specified
/// `small_block_limit`.
pub fn extract_btf_blocks_with_limit(
    a: &CscMatrix,
    btf: &BtfDecomposition,
    small_block_limit: usize,
) -> Result<BtfExtractedBlocks, LuError> {
    extract_btf_blocks_impl(a, btf, None, small_block_limit)
}

/// Extract all diagonal blocks and off-diagonal upper-triangular entries while applying diagonal
/// scaling `row_scale[i] * A[i, j] * col_scale[j]` in the same single `O(n + nnz)` pass.
pub fn extract_btf_blocks_scaled(
    a: &CscMatrix,
    btf: &BtfDecomposition,
    row_scale: &[f64],
    col_scale: &[f64],
    small_block_limit: usize,
) -> Result<BtfExtractedBlocks, LuError> {
    let n = a.n_cols;
    if row_scale.len() != n || col_scale.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "extract_btf_blocks_scaled scale length mismatch: row_scale={}, col_scale={}, n={n}",
            row_scale.len(),
            col_scale.len()
        )));
    }
    extract_btf_blocks_impl(a, btf, Some((row_scale, col_scale)), small_block_limit)
}

fn extract_btf_blocks_impl(
    a: &CscMatrix,
    btf: &BtfDecomposition,
    scales: Option<(&[f64], &[f64])>,
    small_block_limit: usize,
) -> Result<BtfExtractedBlocks, LuError> {
    if !a.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "extract_btf_blocks requires a square matrix, got {}x{}",
            a.n_rows, a.n_cols
        )));
    }
    let n = a.n_cols;
    let inv_perm_r = validate_btf_and_invert_rows(n, btf)?;

    if n == 0 {
        return Ok(BtfExtractedBlocks {
            n: 0,
            block_offsets: vec![0],
            perm_r: Vec::new(),
            perm_c: Vec::new(),
            blocks: Vec::new(),
            num_singletons: 0,
            num_small_blocks: 0,
            num_large_blocks: 0,
            small_block_limit,
            max_block_size: 0,
            nnz_diag_blocks: 0,
            nnz_upper: 0,
            upper_col_ptr: vec![0],
            upper_row_idx: Vec::new(),
            upper_val: Vec::new(),
            upper_val_map: Vec::new(),
        });
    }

    let mut blocks = Vec::with_capacity(btf.num_blocks);
    let mut upper_col_ptr = vec![0usize; n + 1];
    let mut upper_row_idx = Vec::new();
    let mut upper_val = Vec::new();
    let mut upper_val_map = Vec::new();

    let mut diag_buf: Vec<(usize, usize)> = Vec::new();
    let mut upper_buf: Vec<(usize, usize)> = Vec::new();

    let mut num_singletons = 0usize;
    let mut num_small_blocks = 0usize;
    let mut num_large_blocks = 0usize;
    let mut max_block_size = 0usize;
    let mut nnz_diag_blocks = 0usize;

    for b in 0..btf.num_blocks {
        let start = btf.block_offsets[b];
        let end = btf.block_offsets[b + 1];
        let dim = end - start;
        if dim > max_block_size {
            max_block_size = dim;
        }

        if dim == 1 {
            num_singletons += 1;
            let c_btf = start;
            let old_c = btf.perm_c[c_btf];
            let dc = scales.map_or(1.0, |(_, cs)| cs[old_c]);

            upper_buf.clear();
            let mut diag_val = 0.0;
            let mut diag_val_idx = None;

            let mut upper_sorted = true;
            let mut prev_upper = 0usize;
            for k in a.col_ptr[old_c]..a.col_ptr[old_c + 1] {
                let old_r = a.row_idx[k];
                let r_btf = inv_perm_r[old_r];
                if r_btf == start {
                    let dr = scales.map_or(1.0, |(rs, _)| rs[old_r]);
                    diag_val = dr * a.values[k] * dc;
                    diag_val_idx = Some(k);
                    nnz_diag_blocks += 1;
                } else if r_btf < start {
                    if !upper_buf.is_empty() && r_btf < prev_upper {
                        upper_sorted = false;
                    }
                    prev_upper = r_btf;
                    upper_buf.push((r_btf, k));
                } else {
                    return Err(LuError::InvalidMatrix(format!(
                        "BTF invariant violated: entry at BTF ({r_btf}, {c_btf}) falls below singleton block {b} [{start}..{end})"
                    )));
                }
            }

            if !upper_sorted {
                upper_buf.sort_unstable_by_key(|&(r, _)| r);
            }
            for &(r_btf, k) in &upper_buf {
                let dr = scales.map_or(1.0, |(rs, _)| rs[a.row_idx[k]]);
                upper_row_idx.push(r_btf);
                upper_val.push(dr * a.values[k] * dc);
                upper_val_map.push(k);
            }
            upper_col_ptr[c_btf + 1] = upper_row_idx.len();

            blocks.push(BtfBlock::Singleton {
                block_id: b,
                btf_index: start,
                value: diag_val,
                val_idx: diag_val_idx,
            });
        } else {
            if dim <= small_block_limit {
                num_small_blocks += 1;
            } else {
                num_large_blocks += 1;
            }

            let mut block_col_nnz = 0usize;
            for c_btf in start..end {
                let old_c = btf.perm_c[c_btf];
                block_col_nnz += a.col_ptr[old_c + 1] - a.col_ptr[old_c];
            }
            let cap = block_col_nnz.min(dim.saturating_mul(dim));

            let mut b_col_ptr = vec![0usize; dim + 1];
            let mut b_row_idx = Vec::with_capacity(cap);
            let mut b_values = Vec::with_capacity(cap);
            let mut b_val_map = Vec::with_capacity(cap);

            for local_c in 0..dim {
                let c_btf = start + local_c;
                let old_c = btf.perm_c[c_btf];
                let dc = scales.map_or(1.0, |(_, cs)| cs[old_c]);

                diag_buf.clear();
                upper_buf.clear();
                let mut diag_sorted = true;
                let mut prev_diag = 0usize;
                let mut upper_sorted = true;
                let mut prev_upper = 0usize;

                for k in a.col_ptr[old_c]..a.col_ptr[old_c + 1] {
                    let old_r = a.row_idx[k];
                    let r_btf = inv_perm_r[old_r];
                    if r_btf >= start && r_btf < end {
                        let local_r = r_btf - start;
                        if !diag_buf.is_empty() && local_r < prev_diag {
                            diag_sorted = false;
                        }
                        prev_diag = local_r;
                        diag_buf.push((local_r, k));
                    } else if r_btf < start {
                        if !upper_buf.is_empty() && r_btf < prev_upper {
                            upper_sorted = false;
                        }
                        prev_upper = r_btf;
                        upper_buf.push((r_btf, k));
                    } else {
                        return Err(LuError::InvalidMatrix(format!(
                            "BTF invariant violated: entry at BTF ({r_btf}, {c_btf}) falls below block {b} [{start}..{end})"
                        )));
                    }
                }

                if !diag_sorted {
                    diag_buf.sort_unstable_by_key(|&(r, _)| r);
                }
                for &(local_r, k) in &diag_buf {
                    let dr = scales.map_or(1.0, |(rs, _)| rs[a.row_idx[k]]);
                    b_row_idx.push(local_r);
                    b_values.push(dr * a.values[k] * dc);
                    b_val_map.push(k);
                }
                b_col_ptr[local_c + 1] = b_row_idx.len();

                if !upper_sorted {
                    upper_buf.sort_unstable_by_key(|&(r, _)| r);
                }
                for &(r_btf, k) in &upper_buf {
                    let dr = scales.map_or(1.0, |(rs, _)| rs[a.row_idx[k]]);
                    upper_row_idx.push(r_btf);
                    upper_val.push(dr * a.values[k] * dc);
                    upper_val_map.push(k);
                }
                upper_col_ptr[c_btf + 1] = upper_row_idx.len();
            }

            nnz_diag_blocks += b_values.len();
            let matrix = CscMatrix {
                n_rows: dim,
                n_cols: dim,
                col_ptr: b_col_ptr,
                row_idx: b_row_idx,
                values: b_values,
            };
            blocks.push(BtfBlock::Block {
                block_id: b,
                btf_offset: start,
                matrix,
                val_map: b_val_map,
            });
        }
    }

    let nnz_upper = upper_val.len();
    debug_assert_eq!(nnz_diag_blocks + nnz_upper, a.nnz());

    Ok(BtfExtractedBlocks {
        n,
        block_offsets: btf.block_offsets.clone(),
        perm_r: btf.perm_r.clone(),
        perm_c: btf.perm_c.clone(),
        blocks,
        num_singletons,
        num_small_blocks,
        num_large_blocks,
        small_block_limit,
        max_block_size,
        nnz_diag_blocks,
        nnz_upper,
        upper_col_ptr,
        upper_row_idx,
        upper_val,
        upper_val_map,
    })
}

/// Fast `O(n + nnz)` verifier checking that `btf` permutes `a` into strict block upper triangular
/// form with zero entries below the diagonal blocks.
pub fn verify_btf_upper_triangular(
    a: &CscMatrix,
    btf: &BtfDecomposition,
) -> Result<(), LuError> {
    if !a.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "verify_btf_upper_triangular requires a square matrix, got {}x{}",
            a.n_rows, a.n_cols
        )));
    }
    let n = a.n_cols;
    let inv_perm_r = validate_btf_and_invert_rows(n, btf)?;

    for b in 0..btf.num_blocks {
        let start = btf.block_offsets[b];
        let end = btf.block_offsets[b + 1];
        for c_btf in start..end {
            let old_c = btf.perm_c[c_btf];
            for &old_r in &a.row_idx[a.col_ptr[old_c]..a.col_ptr[old_c + 1]] {
                let r_btf = inv_perm_r[old_r];
                if r_btf >= end {
                    return Err(LuError::InvalidMatrix(format!(
                        "entry below diagonal block {b} [{start}..{end}): BTF ({r_btf}, {c_btf}) from original ({old_r}, {old_c})"
                    )));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    fn reconstruct_from_extracted(ext: &BtfExtractedBlocks) -> CscMatrix {
        let mut trip = TripletMatrix::new(ext.n, ext.n);
        for block in &ext.blocks {
            match block {
                BtfBlock::Singleton {
                    btf_index,
                    value,
                    val_idx,
                    ..
                } => {
                    if val_idx.is_some() {
                        trip.push(*btf_index, *btf_index, *value);
                    }
                }
                BtfBlock::Block {
                    btf_offset, matrix, ..
                } => {
                    for lc in 0..matrix.n_cols {
                        for p in matrix.col_ptr[lc]..matrix.col_ptr[lc + 1] {
                            trip.push(*btf_offset + matrix.row_idx[p], *btf_offset + lc, matrix.values[p]);
                        }
                    }
                }
            }
        }
        for c_btf in 0..ext.n {
            for p in ext.upper_col_ptr[c_btf]..ext.upper_col_ptr[c_btf + 1] {
                trip.push(ext.upper_row_idx[p], c_btf, ext.upper_val[p]);
            }
        }
        trip.to_csc().unwrap()
    }

    #[test]
    fn split_matches_reachability_after_row_matching() {
        // Every possible set of off-diagonal edges on four vertices.
        // Shift the pivot rows to cover the implicit identity and an
        // actual permutation. Stored zeros count as edges but not pivots.
        let n = 4;
        for shift in [0, 1] {
            for mask in 0..(1 << (n * (n - 1))) {
                let mut t = TripletMatrix::new(n, n);
                let mut bit = 1;
                for j in 0..n {
                    for i in 0..n {
                        if i == j {
                            t.push((i + shift) % n, j, 2.);
                        } else {
                            if mask & bit != 0 {
                                t.push((i + shift) % n, j, if (i + j) % 2 == 0 { 0. } else { 1. });
                            }
                            bit <<= 1;
                        }
                    }
                }
                let a = t.to_csc().unwrap();
                let (m, split) = structural_split(&a, BtfMode::Force).unwrap().unwrap();
                verify_btf_upper_triangular(&a, &split).unwrap();
                let mut reach = [[false; 4]; 4];
                for j in 0..n {
                    for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                        reach[j][m.row_to_col[a.row_idx[k]]] = true;
                    }
                }
                for k in 0..n {
                    for i in 0..n {
                        for j in 0..n {
                            reach[i][j] |= reach[i][k] && reach[k][j];
                        }
                    }
                }
                let mut block = [0; 4];
                for (id, pair) in split.block_offsets.windows(2).enumerate() {
                    for &j in &split.perm_c[pair[0]..pair[1]] {
                        block[j] = id;
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(block[i] == block[j], reach[i][j] && reach[j][i]);
                    }
                }
                let auto = structural_split(&a, BtfMode::Auto).unwrap();
                let numeric = matched_split(&a, &m, BtfMode::Auto).unwrap();
                assert_eq!(numeric.as_ref(), auto.as_ref().map(|(_, btf)| btf));
                assert_eq!(auto.is_some(), should_use_btf(&split));
                if let Some((_, used)) = auto {
                    assert_eq!(used.perm_r, split.perm_r);
                    assert_eq!(used.perm_c, split.perm_c);
                    assert_eq!(used.block_offsets, split.block_offsets);
                }
            }
        }
    }

    #[test]
    fn dominant_component_keeps_the_singleton_threshold() {
        let n = 20;
        for giant in [18, 19, 20] {
            let mut t = TripletMatrix::new(n, n);
            for j in 0..n {
                t.push(j, j, 1.);
                if j < giant {
                    t.push((j + 1) % giant, j, 1.);
                }
            }
            let a = t.to_csc().unwrap();
            let btf = btf_decompose(&a, None).unwrap();
            assert_eq!(btf.singletons, n - giant);
            let split = structural_split(&a, BtfMode::Auto).unwrap();
            assert_eq!(split.is_some(), giant == 18);
        }
        // The entire stored graph is one SCC. A nonzero transversal
        // must still exist before the structural probe can be skipped.
        let a = CscMatrix::from_triplets(2, 2, &[0, 1, 0, 1], &[0, 0, 1, 1], &[1., 0., 1., 0.])
            .unwrap();
        assert!(matches!(
            structural_split(&a, BtfMode::Auto),
            Err(LuError::StructurallySingular { rank: 1, n: 2 })
        ));
    }

    #[test]
    fn test_empty_and_singleton_matrices() {
        let empty = CscMatrix::new(0, 0, vec![0], vec![], vec![]).unwrap();
        let btf0 = btf_decompose(&empty, None).unwrap();
        assert!(structural_split(&empty, BtfMode::Force).unwrap().is_none());
        assert_eq!(btf0.num_blocks, 0);
        assert_eq!(btf0.block_offsets, vec![0]);
        assert!(!should_use_btf(&btf0));
        let ext0 = extract_btf_blocks(&empty, &btf0).unwrap();
        assert_eq!(ext0.num_blocks(), 0);

        let one = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![42.0]).unwrap();
        let btf1 = btf_decompose(&one, None).unwrap();
        assert!(structural_split(&one, BtfMode::Off).unwrap().is_none());
        assert_eq!(btf1.num_blocks, 1);
        assert_eq!(btf1.singletons, 1);
        assert_eq!(btf1.max_block_size, 1);
        assert!(!should_use_btf(&btf1));
        assert!(should_use_btf_for_mode(&btf1, BtfMode::Force));
        let ext1 = extract_btf_blocks(&one, &btf1).unwrap();
        assert_eq!(ext1.nnz_diag_blocks, 1);
        assert_eq!(ext1.nnz_upper, 0);
        assert_eq!(reconstruct_from_extracted(&ext1), one);
    }

    #[test]
    fn test_zero_diagonal_permutation_and_lower_triangular() {
        // 5x5 shifted lower triangular matrix with zero diagonal:
        // rows permuted by cyclic shift (i + 1) % 5.
        let n = 5;
        let mut t = TripletMatrix::new(n, n);
        for c in 0..n {
            for r in c..n {
                let shifted_r = (r + 2) % n;
                t.push(shifted_r, c, (r * 10 + c + 1) as f64);
            }
        }
        let a = t.to_csc().unwrap();

        let m = max_cardinality_matching(&a).unwrap();
        assert_eq!(m.structural_rank, n);

        let btf = btf_decompose(&a, Some(&m)).unwrap();
        assert_eq!(btf.num_blocks, n);
        assert_eq!(btf.singletons, n);
        assert_eq!(btf.max_block_size, 1);
        assert!(should_use_btf(&btf));

        verify_btf_upper_triangular(&a, &btf).unwrap();
        let permuted = a.permute(&btf.perm_r, &btf.perm_c).unwrap();
        let ext = extract_btf_blocks(&a, &btf).unwrap();
        assert_eq!(ext.nnz_diag_blocks + ext.nnz_upper, a.nnz());
        assert_eq!(reconstruct_from_extracted(&ext), permuted);
    }

    #[test]
    fn test_circuit_dag_with_sccs_backsub_and_refactor() {
        // Build a 12x12 reducible matrix with:
        // - 3 singletons
        // - 1 SCC of size 4 (cycle + chords)
        // - 1 SCC of size 5 (cycle + chords)
        // coupled by upper/lower DAG edges, then scramble rows and cols with arbitrary permutations!
        let n = 12;
        let mut t = TripletMatrix::new(n, n);

        // Block A: singleton {0}
        t.push(0, 0, 2.0);

        // Block B: 4x4 irreducible {1,2,3,4}
        for i in 1..=4 {
            t.push(i, i, 5.0 + i as f64);
            let next = if i < 4 { i + 1 } else { 1 };
            t.push(next, i, -1.5);
        }
        t.push(1, 3, 0.7);

        // Block C: singleton {5}
        t.push(5, 5, 3.5);

        // Block D: 5x5 irreducible {6,7,8,9,10}
        for i in 6..=10 {
            t.push(i, i, 8.0 + (i - 6) as f64);
            let next = if i < 10 { i + 1 } else { 6 };
            t.push(next, i, -0.8);
        }
        t.push(7, 9, 1.2);

        // Block E: singleton {11}
        t.push(11, 11, 4.0);

        // Add DAG couplings strictly from later blocks to earlier blocks (upper in canonical order),
        // then scramble!
        t.push(0, 2, 0.9);
        t.push(0, 11, -0.4);
        t.push(2, 5, 1.1);
        t.push(4, 8, -2.3);
        t.push(5, 7, 0.6);
        t.push(5, 11, 1.7);
        t.push(9, 11, -0.5);

        let canonical = t.to_csc().unwrap();
        let scramble_r = [7, 0, 11, 3, 5, 9, 1, 10, 4, 2, 8, 6];
        let scramble_c = [4, 11, 0, 8, 2, 6, 1, 9, 5, 10, 3, 7];
        let a = canonical.permute(&scramble_r, &scramble_c).unwrap();

        let btf = btf_decompose(&a, None).unwrap();
        verify_btf_upper_triangular(&a, &btf).unwrap();
        assert_eq!(btf.num_blocks, 5);
        assert_eq!(btf.singletons, 3);
        assert_eq!(btf.max_block_size, 5);
        assert!(should_use_btf(&btf));

        let stats = btf_block_stats(&btf, 4);
        assert_eq!(stats.singletons, 3);
        assert_eq!(stats.small_blocks, 1); // size 4
        assert_eq!(stats.large_blocks, 1); // size 5
        assert_eq!(
            stats.singletons + stats.small_blocks + stats.large_blocks,
            stats.num_blocks
        );

        let mut ext = extract_btf_blocks_with_limit(&a, &btf, 4).unwrap();
        assert_eq!(ext.nnz_diag_blocks + ext.nnz_upper, a.nnz());
        let a_btf = a.permute(&btf.perm_r, &btf.perm_c).unwrap();
        assert_eq!(reconstruct_from_extracted(&ext), a_btf);

        // Verify back_sub_upper and forward_sub_upper_t match full upper SpMV / SpMV^T.
        let x_btf: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.25).collect();
        let mut rhs = vec![0.0; n];
        for b in 0..ext.num_blocks() {
            let r = ext.block_range(b);
            ext.back_sub_upper(b, &x_btf[r.clone()], &mut rhs);
        }
        // Compute exact upper-only product U_off * x_btf from a_btf.
        let mut expected_neg = vec![0.0; n];
        for b in 0..btf.num_blocks {
            let start = btf.block_offsets[b];
            let end = btf.block_offsets[b + 1];
            for c in start..end {
                for k in a_btf.col_ptr[c]..a_btf.col_ptr[c + 1] {
                    let r = a_btf.row_idx[k];
                    if r < start {
                        expected_neg[r] -= a_btf.values[k] * x_btf[c];
                    }
                }
            }
        }
        for i in 0..n {
            assert!((rhs[i] - expected_neg[i]).abs() < 1e-13);
        }

        // Transpose check: rhs_t[c] -= sum_{r < start(c)} a_btf[r, c] * y[r].
        let y_btf: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
        let mut rhs_t = vec![0.0; n];
        for b in 0..ext.num_blocks() {
            let r = ext.block_range(b);
            ext.forward_sub_upper_t(b, &y_btf, &mut rhs_t[r]);
        }
        let mut expected_t = vec![0.0; n];
        for b in 0..btf.num_blocks {
            let start = btf.block_offsets[b];
            let end = btf.block_offsets[b + 1];
            for c in start..end {
                for k in a_btf.col_ptr[c]..a_btf.col_ptr[c + 1] {
                    let r = a_btf.row_idx[k];
                    if r < start {
                        expected_t[c] -= a_btf.values[k] * y_btf[r];
                    }
                }
            }
        }
        for i in 0..n {
            assert!((rhs_t[i] - expected_t[i]).abs() < 1e-13);
        }

        // Test zero-alloc refresh_values and refresh_values_scaled!
        let new_vals: Vec<f64> = a
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| v * 1.7 + (k as f64) * 0.01)
            .collect();
        ext.refresh_values(&new_vals).unwrap();
        let mut a_mut = a.clone();
        a_mut.values = new_vals.clone();
        let a_mut_btf = a_mut.permute(&btf.perm_r, &btf.perm_c).unwrap();
        assert_eq!(reconstruct_from_extracted(&ext), a_mut_btf);

        let rs: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * i as f64).collect();
        let cs: Vec<f64> = (0..n).map(|j| 2.0 - 0.05 * j as f64).collect();
        ext.refresh_values_scaled(&new_vals, &rs, &cs).unwrap();
        let ext_scaled = extract_btf_blocks_scaled(&a_mut, &btf, &rs, &cs, 4).unwrap();
        assert_eq!(
            reconstruct_from_extracted(&ext),
            reconstruct_from_extracted(&ext_scaled)
        );
    }

    #[test]
    fn test_structurally_singular_and_explicit_zeros() {
        // 4x4 matrix with empty column 3 -> structural_rank == 3 < 4.
        let mut t = TripletMatrix::new(4, 4);
        t.push(0, 0, 0.0); // explicit zero on diagonal
        t.push(1, 0, 2.0);
        t.push(0, 1, 3.0);
        t.push(2, 2, 4.0);
        t.push(3, 2, 1.0);
        let a = t.to_csc().unwrap();

        let m = max_cardinality_matching(&a).unwrap();
        assert_eq!(m.structural_rank, 3);
        assert!(!m.is_full_rank());
        // Matching must avoid the explicit zero at (0, 0) and match (1, 0), (0, 1).
        assert_eq!(m.col_to_row[0], 1);
        assert_eq!(m.col_to_row[1], 0);

        let btf = btf_decompose(&a, Some(&m)).unwrap();
        verify_btf_upper_triangular(&a, &btf).unwrap();
        let ext = extract_btf_blocks(&a, &btf).unwrap();
        // Every stored entry (including the explicit zero!) is preserved 1-to-1.
        assert_eq!(ext.nnz_diag_blocks + ext.nnz_upper, a.nnz());
        let a_btf = a.permute(&btf.perm_r, &btf.perm_c).unwrap();
        assert_eq!(reconstruct_from_extracted(&ext), a_btf);
    }

    #[test]
    fn test_single_irreducible_grid_bypasses_btf() {
        // 10x10 2D 5-point grid (strongly connected -> 1 block).
        let side = 10;
        let n = side * side;
        let mut t = TripletMatrix::new(n, n);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                t.push(u, u, 4.0);
                if x > 0 {
                    t.push(u, u - 1, -1.0);
                }
                if x + 1 < side {
                    t.push(u, u + 1, -1.0);
                }
                if y > 0 {
                    t.push(u, u - side, -1.0);
                }
                if y + 1 < side {
                    t.push(u, u + side, -1.0);
                }
            }
        }
        let a = t.to_csc().unwrap();
        let btf = btf_decompose(&a, None).unwrap();
        assert_eq!(btf.num_blocks, 1);
        assert_eq!(btf.max_block_size, n);
        assert_eq!(btf.singletons, 0);
        assert!(!should_use_btf(&btf));
        assert!(!should_use_btf_for_mode(&btf, BtfMode::Auto));
        assert!(!should_use_btf_for_mode(&btf, BtfMode::Off));
        assert!(should_use_btf_for_mode(&btf, BtfMode::Force));
    }

    #[test]
    fn test_stack_safe_deep_chain_and_cycle_100k() {
        // Long chain/cycle of 100,000 vertices that would blow the default 1-2 MiB Rust stack
        // under any recursive Tarjan or Hopcroft-Karp implementation!
        let n = 100_000usize;

        // 1. Deep lower-triangular chain (tests depth-n Tarjan DFS + Hopcroft-Karp on shifted chain).
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(2 * n);
        let mut values = Vec::with_capacity(2 * n);
        col_ptr.push(0);
        for j in 0..n {
            // Shifted diagonal (j+1)%n + sub-edge j -> forces full augmenting path if needed
            // and depth-n traversal.
            let r1 = j;
            if j + 1 < n {
                row_idx.push(r1);
                values.push(2.0);
                row_idx.push(j + 1);
                values.push(-1.0);
            } else {
                row_idx.push(r1);
                values.push(2.0);
            }
            col_ptr.push(row_idx.len());
        }
        let chain = CscMatrix::new(n, n, col_ptr, row_idx, values).unwrap();
        let btf_chain = btf_decompose(&chain, None).unwrap();
        assert_eq!(btf_chain.num_blocks, n);
        assert_eq!(btf_chain.singletons, n);
        verify_btf_upper_triangular(&chain, &btf_chain).unwrap();

        // 2. Single 100,000-node cycle (single SCC, depth-n Tarjan stack).
        let mut c_ptr = Vec::with_capacity(n + 1);
        let mut r_idx = Vec::with_capacity(2 * n);
        let mut vals = Vec::with_capacity(2 * n);
        c_ptr.push(0);
        for j in 0..n {
            let next = (j + 1) % n;
            if j < next {
                r_idx.push(j);
                vals.push(2.0);
                r_idx.push(next);
                vals.push(-1.0);
            } else {
                r_idx.push(next);
                vals.push(-1.0);
                r_idx.push(j);
                vals.push(2.0);
            }
            c_ptr.push(r_idx.len());
        }
        let cycle = CscMatrix::new(n, n, c_ptr, r_idx, vals).unwrap();
        let btf_cycle = btf_decompose(&cycle, None).unwrap();
        assert_eq!(btf_cycle.num_blocks, 1);
        assert_eq!(btf_cycle.max_block_size, n);
        verify_btf_upper_triangular(&cycle, &btf_cycle).unwrap();
    }

    #[test]
    fn test_hopcroft_karp_long_augmenting_path() {
        // Bipartite path graph of length 200 where greedy matching misses the augmenting chain
        // and Hopcroft-Karp must find a full rank-200 matching with zero diagonal entries.
        let n = 200usize;
        let mut t = TripletMatrix::new(n, n);
        for j in 0..n {
            // Matching edge: ((j + 1) % n, j)
            t.push((j + 1) % n, j, 1.0);
            if j + 2 < n {
                t.push(j + 2, j, 2.0);
            }
        }
        let a = t.to_csc().unwrap();
        let m = max_cardinality_matching(&a).unwrap();
        assert_eq!(m.structural_rank, n);
        for j in 0..n {
            let r = m.col_to_row[j];
            assert_eq!(m.row_to_col[r], j);
            let slice = &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]];
            assert!(slice.binary_search(&r).is_ok());
        }
        let btf = btf_decompose(&a, Some(&m)).unwrap();
        verify_btf_upper_triangular(&a, &btf).unwrap();
    }
}
