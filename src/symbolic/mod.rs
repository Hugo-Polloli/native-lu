//! Unsymmetric symbolic analysis for `PAQ = LU`:
//! - Direct permuted elimination tree on `G(P_m A Q + (P_m A Q)^T)` and exact column elimination
//!   tree (`col_etree` of `A^T A` without forming `A^T A`).
//! - Stack-safe DFS postordering.
//! - Exact Gilbert-Ng-Peyton (1994) symmetric-envelope column counts and LU FLOP estimation.
//! - Fundamental + relaxed supernode amalgamation and precomputed [`AssemblyMap`].
//! - Automatic asymmetric fill-blowup detection (`use_unsym_gp_fallback`) so the numeric engine
//!   can switch to Gilbert-Peierls when `A + A^T` explodes on highly asymmetric sparse matrices.

pub mod etree;
pub mod supernode;

pub use etree::{
    NO_PARENT, build_col_etree, build_col_etree_permuted, build_sym_etree,
    build_sym_etree_permuted, build_sym_etree_permuted_par, col_counts_sym, estimate_lu_flops,
    lu_front_flops, postorder_etree,
};
pub use supernode::{
    AssemblyMap, SupernodeTree, SymbolicLu, build_supernodes, build_symbolic_lu,
    should_use_unsym_gp_fallback,
};

use std::sync::OnceLock;
use std::time::Instant;

use crate::matrix::CscMatrix;
use crate::symbolic::etree::{
    EdgeBuckets, bucket_sym_edges, col_counts_sym_u32, permuted_maps, resolve_threads,
};
use crate::symbolic::supernode::build_symbolic_lu_u32;
use crate::types::{LuError, LuOptions, MatchingResult};

static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();

/// `true` when the `NATIVE_LU_PROFILE` environment variable is set (any value). Shared by every
/// pipeline stage so that one switch prints the whole analyze breakdown to stderr.
#[inline]
pub fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var_os("NATIVE_LU_PROFILE").is_some())
}

/// Print one `[native-lu profile] <stage>: a=1.23ms b=4.56ms ...` line to stderr when
/// `NATIVE_LU_PROFILE` is set. Other pods call this around mc64, btf, ordering, perm-map phases
/// so all `analyze` phases appear in the same format.
pub fn profile_log(stage: &str, parts: &[(&str, f64)]) {
    if !profile_enabled() {
        return;
    }
    let mut line = format!("[native-lu profile] {stage}:");
    for (name, ms) in parts {
        line.push_str(&format!(" {name}={ms:.2}ms"));
    }
    eprintln!("{line}");
}

/// Lap timer recording `(name, ms)` pairs only when profiling is enabled (zero cost otherwise).
struct Laps {
    on: bool,
    t: Instant,
    parts: Vec<(&'static str, f64)>,
}

impl Laps {
    fn new() -> Self {
        Self {
            on: profile_enabled(),
            t: Instant::now(),
            parts: Vec::new(),
        }
    }
    #[inline]
    fn lap(&mut self, name: &'static str) {
        if self.on {
            let now = Instant::now();
            self.parts.push((name, (now - self.t).as_secs_f64() * 1e3));
            self.t = now;
        }
    }
    fn emit(&self, stage: &str) {
        if self.on {
            let total: f64 = self.parts.iter().map(|p| p.1).sum();
            let mut parts = self.parts.clone();
            parts.push(("total", total));
            profile_log(stage, &parts);
        }
    }
}

/// Threshold on raw symmetric-envelope `L` nonzeros (~150M, i.e. ~300M total `L + U` > 2.4 GB)
/// above which we skip materializing `snode_row_idx` to prevent OOM before falling back
/// to Gilbert-Peierls.
const OOM_GUARD_RAW_NNZ: usize = 150_000_000;

/// Validate that `perm` is a bijection on `0..n`, returning `(inv_perm, is_identity)`.
fn invert_permutation(perm: &[usize], n: usize, name: &str) -> Result<(Vec<usize>, bool), LuError> {
    if perm.len() != n {
        return Err(LuError::DimensionMismatch(format!(
            "{name}.len() = {} != n ({n})",
            perm.len()
        )));
    }
    let mut inv = vec![usize::MAX; n];
    let mut is_id = true;
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        if old_idx >= n {
            return Err(LuError::InvalidMatrix(format!(
                "{name}[{new_idx}] = {old_idx} out of bounds for n = {n}"
            )));
        }
        if inv[old_idx] != usize::MAX {
            return Err(LuError::InvalidMatrix(format!(
                "duplicate index {old_idx} in {name}"
            )));
        }
        if old_idx != new_idx {
            is_id = false;
        }
        inv[old_idx] = new_idx;
    }
    Ok((inv, is_id))
}

/// Build the strictly-lower (without diagonal) deduplicated CSC pattern of
/// `Q_post^T (P_m A + (P_m A)^T) Q_post` in compact `u32` directly from `mat`, optional
/// `row_to_col`, and `inv_postorder_perm`, using O(nnz) in-place timestamp-marker deduplication
/// (zero per-column sorting!), while computing the exact `pattern_symmetry` of `P_m A`.
///
/// Returns `(lower_col_ptr, lower_row_u32, marker, pattern_symmetry)`.
fn build_postordered_lower_aat_u32_and_symmetry(
    mat: &CscMatrix,
    row_to_col: Option<&[usize]>,
    inv_postorder_perm: &[usize],
    threads: usize,
) -> (Vec<usize>, Vec<u32>, Vec<u32>, f64) {
    let n = mat.n_cols;
    if n == 0 {
        return (vec![0], Vec::new(), Vec::new(), 1.0);
    }

    let (col_map, row_map_owned) = permuted_maps(row_to_col, inv_postorder_perm);
    let row_map: &[u32] = row_map_owned.as_deref().unwrap_or(&col_map);

    // Passes 1 and 2: bucket `hi = max(ni, nj)` into column `lo = min(ni, nj)` (parallel,
    // deterministic).
    let EdgeBuckets {
        ptr: raw_ptr,
        vals: mut raw_rows,
        off_diag_directed,
    } = bucket_sym_edges(mat, &col_map, row_map, false, resolve_threads(threads));

    // Pass 3: O(nnz) in-place timestamp-marker deduplication directly inside `raw_rows` (no
    // sorting). The marker is handed back to the caller for reuse as scratch.
    let mut marker = vec![0u32; n];
    let mut lower_col_ptr = vec![0usize; n + 1];
    let mut write = 0usize;
    for j in 0..n {
        let mark = (j + 1) as u32;
        let start = raw_ptr[j];
        let end = raw_ptr[j + 1];
        for idx in start..end {
            let r = raw_rows[idx];
            let ru = r as usize;
            if marker[ru] != mark {
                marker[ru] = mark;
                raw_rows[write] = r;
                write += 1;
            }
        }
        lower_col_ptr[j + 1] = write;
    }
    raw_rows.truncate(write);

    let unique_undirected = write;
    let pattern_symmetry = if off_diag_directed == 0 {
        1.0
    } else {
        // Every symmetric pair {(u, v), (v, u)} contributes 2 to off_diag_directed and 1 to
        // unique_undirected; every asymmetric edge contributes 1 to both.
        let matched_directed =
            2usize.saturating_mul(off_diag_directed.saturating_sub(unique_undirected));
        (matched_directed as f64 / off_diag_directed as f64).clamp(0.0, 1.0)
    };

    (lower_col_ptr, raw_rows, marker, pattern_symmetry)
}

/// Run full unsymmetric symbolic analysis on square matrix `mat` given optional bipartite
/// matching `matching` (`P_m`), fill-reducing ordering `ord_perm` (`ord_perm[new] = old`),
/// and solver options `opts`.
///
/// Pipeline:
/// 1. Direct permuted elimination tree of `Q^T (P_m A + (P_m A)^T) Q` (`O(nnz * alpha(n))`).
/// 2. Stack-safe DFS postordering (`post`, `inv_post`) and O(n) permutation composition
///    `postorder_perm[k] = ord_perm[post[k]]`.
/// 3. Single-pass postordered lower-triangular pattern of `P_m A + (P_m A)^T` + exact
///    `pattern_symmetry` of `P_m A`.
/// 4. Exact Gilbert-Ng-Peyton `col_counts_sym`.
/// 5. Fundamental + relaxed supernode amalgamation (`opts.supernode_relax`), front update
///    structure (`snode_row_ptr`, `snode_row_idx`), precomputed [`AssemblyMap`], FLOP/NNZ
///    estimates, and `use_unsym_gp_fallback` classification (with `col_etree_parent` populated
///    when fallback is flagged).
pub fn analyze_symbolic(
    mat: &CscMatrix,
    matching: Option<&MatchingResult>,
    ord_perm: &[usize],
    opts: &LuOptions,
) -> Result<SymbolicLu, LuError> {
    opts.validate()?;
    analyze_symbolic_impl(
        mat,
        matching,
        Some(ord_perm),
        opts.supernode_relax,
        opts.num_threads,
    )
}

/// Variant of [`analyze_symbolic`] accepting an optional ordering (`None` = identity ordering)
/// and explicit `supernode_relax` threshold (`>= 1`).
pub fn analyze_symbolic_with_relax(
    mat: &CscMatrix,
    matching: Option<&MatchingResult>,
    ord_perm: Option<&[usize]>,
    supernode_relax: usize,
) -> Result<SymbolicLu, LuError> {
    analyze_symbolic_impl(mat, matching, ord_perm, supernode_relax, 0)
}

fn analyze_symbolic_impl(
    mat: &CscMatrix,
    matching: Option<&MatchingResult>,
    ord_perm: Option<&[usize]>,
    supernode_relax: usize,
    threads: usize,
) -> Result<SymbolicLu, LuError> {
    if !mat.is_square() {
        return Err(LuError::DimensionMismatch(format!(
            "analyze_symbolic requires a square matrix, got {}x{}",
            mat.n_rows, mat.n_cols
        )));
    }
    if supernode_relax == 0 {
        return Err(LuError::InvalidOption(
            "supernode_relax must be >= 1".into(),
        ));
    }

    let n = mat.n_cols;
    if n == 0 {
        let tree = build_supernodes(0, &[], &[], supernode_relax);
        return Ok(build_symbolic_lu(0, 0, 1.0, vec![], vec![], tree, &[0], &[]));
    }

    let row_to_col: Option<&[usize]> = if let Some(m) = matching {
        if m.row_to_col.len() != n || m.col_to_row.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "matching lengths ({}, {}) != n ({n})",
                m.row_to_col.len(),
                m.col_to_row.len()
            )));
        }
        let (_, is_id) = invert_permutation(&m.row_to_col, n, "matching.row_to_col")?;
        if is_id {
            None
        } else {
            Some(m.row_to_col.as_slice())
        }
    } else {
        None
    };

    let identity_perm: Vec<usize>;
    let ord_p: &[usize] = if let Some(p) = ord_perm {
        p
    } else {
        identity_perm = (0..n).collect();
        &identity_perm
    };
    let (ord_inv_perm, _) = invert_permutation(ord_p, n, "ord_perm")?;
    let mut laps = Laps::new();
    laps.lap("validate");

    // 1. Direct permuted elimination tree on Q^T (P_m A + (P_m A)^T) Q.
    let ord_parent = build_sym_etree_permuted_par(mat, row_to_col, &ord_inv_perm, threads);
    laps.lap("etree");

    // 2. Postorder the elimination tree and compose combined permutation in O(n).
    let (post, inv_post) = postorder_etree(&ord_parent);
    let mut postorder_perm = vec![0usize; n];
    let mut inv_postorder_perm = vec![0usize; n];
    let mut post_parent = vec![NO_PARENT; n];
    for k in 0..n {
        let ord_u = post[k];
        let old = ord_p[ord_u];
        postorder_perm[k] = old;
        inv_postorder_perm[old] = k;
        let p = ord_parent[ord_u];
        if p != NO_PARENT {
            post_parent[k] = inv_post[p];
        }
    }
    laps.lap("postorder");

    // 3. Build postordered lower-triangular pattern of P_m A + (P_m A)^T in compact u32
    //    (zero per-column sorting) and exact pattern symmetry.
    let (lower_col_ptr, lower_row_u32, marker, pattern_symmetry) =
        build_postordered_lower_aat_u32_and_symmetry(
            mat,
            row_to_col,
            &inv_postorder_perm,
            threads,
        );
    laps.lap("lower_pattern");

    // 4. Exact Gilbert-Ng-Peyton symmetric-envelope column counts over compact u32 rows.
    let id_post: Vec<usize> = (0..n).collect();
    let col_counts =
        col_counts_sym_u32(n, &lower_col_ptr, &lower_row_u32, &post_parent, &id_post);
    laps.lap("col_counts");

    // Guard against catastrophic OOM on huge matrices whose symmetric envelope exceeds ~300M
    // entries (~2.4 GB FP64) before materializing `snode_row_idx`.
    let raw_nnz_l: usize = col_counts.iter().fold(0usize, |acc, &c| acc.saturating_add(c));
    let nnz_a = mat.nnz();
    if pattern_symmetry < 0.35 && raw_nnz_l > OOM_GUARD_RAW_NNZ {
        let est_flops = estimate_lu_flops(&col_counts);
        let max_front_dim = col_counts.iter().copied().max().unwrap_or(0);
        let col_etree = build_col_etree_permuted(mat, &postorder_perm);
        return Ok(SymbolicLu {
            n,
            num_supernodes: 0,
            snode_col_ptr: vec![0],
            col_to_snode: Vec::new(),
            snode_parent: Vec::new(),
            snode_children_ptr: vec![0],
            snode_children: Vec::new(),
            snode_row_ptr: vec![0],
            snode_row_idx: Vec::new(),
            postorder_perm,
            inv_postorder_perm,
            est_nnz_l: raw_nnz_l,
            est_nnz_u: raw_nnz_l,
            est_flops,
            max_front_dim,
            pattern_symmetry,
            assembly_map: AssemblyMap {
                child_rel_ptr: vec![0],
                child_rel_idx: Vec::new(),
            },
            subtree_flops: Vec::new(),
            cp_weight: Vec::new(),
            use_unsym_gp_fallback: true,
            col_etree_parent: Some(col_etree),
        });
    }

    // 5. Supernode detection, relaxed amalgamation, front update lists, and AssemblyMap.
    let tree = build_supernodes(n, &post_parent, &col_counts, supernode_relax);
    laps.lap("supernodes");
    let mut sym = build_symbolic_lu_u32(
        n,
        nnz_a,
        pattern_symmetry,
        postorder_perm,
        inv_postorder_perm,
        tree,
        &lower_col_ptr,
        &lower_row_u32,
        Some(marker),
    );

    laps.lap("fronts_assembly_map");
    if sym.use_unsym_gp_fallback {
        sym.col_etree_parent = Some(build_col_etree_permuted(mat, &sym.postorder_perm));
        laps.lap("col_etree");
    }
    laps.emit("symbolic");

    Ok(sym)
}

/// Run symbolic analysis directly from a pre-built symmetric adjacency pattern
/// `(n, sym_col_ptr, sym_row_idx)` (such as `CscMatrix::build_aat_pattern()`).
pub fn analyze_from_sym_pattern(
    n: usize,
    sym_col_ptr: &[usize],
    sym_row_idx: &[usize],
    supernode_relax: usize,
) -> Result<SymbolicLu, LuError> {
    if sym_col_ptr.len() != n + 1 {
        return Err(LuError::DimensionMismatch(format!(
            "sym_col_ptr.len() = {} != n + 1 ({})",
            sym_col_ptr.len(),
            n + 1
        )));
    }
    if supernode_relax == 0 {
        return Err(LuError::InvalidOption(
            "supernode_relax must be >= 1".into(),
        ));
    }
    if n == 0 {
        let tree = build_supernodes(0, &[], &[], supernode_relax);
        return Ok(build_symbolic_lu(0, 0, 1.0, vec![], vec![], tree, &[0], &[]));
    }

    let parent = build_sym_etree(n, sym_col_ptr, sym_row_idx);
    let (post, inv_post) = postorder_etree(&parent);
    let mut post_parent = vec![NO_PARENT; n];
    for k in 0..n {
        let p = parent[post[k]];
        if p != NO_PARENT {
            post_parent[k] = inv_post[p];
        }
    }

    // Build postordered strictly-lower deduplicated CSC pattern.
    let mut counts = vec![0usize; n];
    for old_j in 0..n {
        let nj = inv_post[old_j];
        for &old_i in &sym_row_idx[sym_col_ptr[old_j]..sym_col_ptr[old_j + 1]] {
            let ni = inv_post[old_i];
            if ni != nj {
                counts[ni.min(nj)] += 1;
            }
        }
    }
    let mut raw_ptr = vec![0usize; n + 1];
    for j in 0..n {
        raw_ptr[j + 1] = raw_ptr[j] + counts[j];
    }
    let mut raw_rows = vec![0usize; raw_ptr[n]];
    let mut cur = raw_ptr[..n].to_vec();
    for old_j in 0..n {
        let nj = inv_post[old_j];
        for &old_i in &sym_row_idx[sym_col_ptr[old_j]..sym_col_ptr[old_j + 1]] {
            let ni = inv_post[old_i];
            if ni != nj {
                let (lo, hi) = if ni > nj { (nj, ni) } else { (ni, nj) };
                let dst = cur[lo];
                cur[lo] = dst + 1;
                raw_rows[dst] = hi;
            }
        }
    }
    let mut lower_col_ptr = vec![0usize; n + 1];
    let mut lower_row_idx = Vec::with_capacity(raw_rows.len());
    for j in 0..n {
        let slice = &mut raw_rows[raw_ptr[j]..raw_ptr[j + 1]];
        if slice.len() > 1 {
            slice.sort_unstable();
        }
        let mut prev = usize::MAX;
        for &r in slice.iter() {
            if r != prev {
                lower_row_idx.push(r);
                prev = r;
            }
        }
        lower_col_ptr[j + 1] = lower_row_idx.len();
    }

    let id_post: Vec<usize> = (0..n).collect();
    let col_counts = col_counts_sym(n, &lower_col_ptr, &lower_row_idx, &post_parent, &id_post);
    let tree = build_supernodes(n, &post_parent, &col_counts, supernode_relax);
    let nnz_a = n + 2 * lower_row_idx.len();

    Ok(build_symbolic_lu(
        n,
        nnz_a,
        1.0,
        post,
        inv_post,
        tree,
        &lower_col_ptr,
        &lower_row_idx,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TripletMatrix;

    #[test]
    fn test_analyze_symbolic_matched_zero_diagonal_restores_symmetry() {
        // 5-point 8x8 grid with rows cyclically shifted by +1 (zero diagonal before matching,
        // 100% symmetric pattern after matching P_m!).
        let nx = 8usize;
        let ny = 8usize;
        let n = nx * ny;
        let mut trip = TripletMatrix::new(n, n);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                let r_diag = (u + 1) % n;
                trip.push(r_diag, u, 4.0);
                if x + 1 < nx {
                    trip.push((u + 2) % n, u, -1.0);
                    trip.push(r_diag, u + 1, -0.8);
                }
                if y + 1 < ny {
                    trip.push((u + nx + 1) % n, u, -1.0);
                    trip.push(r_diag, u + nx, -1.2);
                }
            }
        }
        let a = trip.to_csc().unwrap();
        // Raw matrix has very low symmetry because of row shift.
        assert!(a.pattern_symmetry() < 0.25);

        let col_to_row: Vec<usize> = (0..n).map(|j| (j + 1) % n).collect();
        let mut row_to_col = vec![0usize; n];
        for (j, &r) in col_to_row.iter().enumerate() {
            row_to_col[r] = j;
        }
        let matching = MatchingResult {
            col_to_row,
            row_to_col,
            structural_rank: n,
            row_scale: vec![1.0; n],
            col_scale: vec![1.0; n],
        };
        let ord_perm: Vec<usize> = (0..n).collect();
        let opts = LuOptions::default();

        let sym = analyze_symbolic(&a, Some(&matching), &ord_perm, &opts).unwrap();
        assert!((sym.pattern_symmetry - 1.0).abs() < 1e-12);
        assert!(!sym.use_unsym_gp_fallback);
        assert_eq!(sym.n, n);
        assert!(sym.num_supernodes > 0);
        assert!(sym.est_nnz_l >= n);
        assert_eq!(sym.est_nnz_l, sym.est_nnz_u);
        assert!(sym.est_flops > 0.0);
    }

    #[test]
    fn test_asymmetric_blowup_triggers_unsym_gp_fallback() {
        // Construct a sparse highly asymmetric matrix (pattern_symmetry == 0.0):
        // Diagonal + column 0 has entries in all rows (dense first column), and row n-1 has
        // entries in all columns -> wait: in A + A^T, vertex 0 connects to EVERY other vertex!
        // In natural ordering, eliminating 0 creates a complete (n-1)x(n-1) dense clique!
        // Real nnz(A) = 2*n - 1, while symmetric-envelope L + U has ~n^2 entries -> ratio ~ n/2!
        let n = 200usize;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..n {
            trip.push(i, i, 2.0);
        }
        // Dense first column (strictly lower: (i, 0) for i = 1..n) -> pattern_symmetry = 0.0!
        // Actual LU of this lower-triangular matrix has ZERO fill (nnz(L)=2n-1, nnz(U)=n),
        // whereas symmetric-envelope A + A^T turns col 0 into a dense clique of ~n^2 entries!
        for i in 1..n {
            trip.push(i, 0, 1.0);
        }
        let a = trip.to_csc().unwrap();
        let ord_perm: Vec<usize> = (0..n).collect();
        let opts = LuOptions::default();

        let sym = analyze_symbolic(&a, None, &ord_perm, &opts).unwrap();
        assert!(
            sym.pattern_symmetry < 1e-12,
            "expected pattern_symmetry == 0, got {}",
            sym.pattern_symmetry
        );
        assert!(
            sym.use_unsym_gp_fallback,
            "expected use_unsym_gp_fallback=true (est_nnz_l={}, nnz_a={})",
            sym.est_nnz_l,
            a.nnz()
        );
        assert!(
            sym.col_etree_parent.is_some(),
            "col_etree_parent must be populated on GP fallback"
        );
        assert_eq!(sym.col_etree_parent.as_ref().unwrap().len(), n);

        // Medium/large asymmetric dense-ish Jacobian (avg_deg >= 5, e.g. g7jac100) must NOT
        // fall back to scalar GP-LU unless est_nnz_lu risks OOM (> 250M).
        assert!(!should_use_unsym_gp_fallback(
            29_610, 384_636, 0.035, 8_102_143, 8_102_143
        ));
        assert!(should_use_unsym_gp_fallback(
            200_000, 1_000_000, 0.05, 130_000_000, 130_000_000
        ));
    }

    #[test]
    fn test_analyze_from_sym_pattern_and_validation() {
        let mut trip = TripletMatrix::new(5, 5);
        for i in 0..5 {
            trip.push(i, i, 2.0);
            if i + 1 < 5 {
                trip.push(i + 1, i, -1.0);
                trip.push(i, i + 1, -1.0);
            }
        }
        let a = trip.to_csc().unwrap();
        let (sp, sr) = a.build_aat_pattern();
        let sym = analyze_from_sym_pattern(5, &sp, &sr, 16).unwrap();
        assert_eq!(sym.n, 5);
        assert_eq!(sym.num_supernodes, 1); // Small 5-node tridiagonal amalgamates cleanly.
        assert_eq!(sym.max_front_dim, 5);

        // Invalid permutation length should return DimensionMismatch.
        let err = analyze_symbolic(&a, None, &[0, 1, 2], &LuOptions::default()).unwrap_err();
        assert!(matches!(err, LuError::DimensionMismatch(_)));
    }

    #[test]
    fn test_3d_grid_disconnected_and_singleton_matrices() {
        // 1x1 singleton matrix.
        let one = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![5.0]).unwrap();
        let sym1 = analyze_symbolic(&one, None, &[0], &LuOptions::default()).unwrap();
        assert_eq!(sym1.n, 1);
        assert_eq!(sym1.num_supernodes, 1);
        assert_eq!(sym1.est_nnz_l, 1);
        assert_eq!(sym1.est_nnz_u, 1);
        assert_eq!(sym1.max_front_dim, 1);
        assert!(!sym1.use_unsym_gp_fallback);
        assert!(sym1.is_root(0));

        // Disconnected 2-component unsymmetric matrix (two 4x4 blocks).
        let mut trip = TripletMatrix::new(8, 8);
        for b in [0usize, 4] {
            for i in 0..4 {
                trip.push(b + i, b + i, 3.0);
                if i + 1 < 4 {
                    trip.push(b + i + 1, b + i, -1.0);
                    trip.push(b + i, b + i + 1, -0.5);
                }
            }
        }
        let disc = trip.to_csc().unwrap();
        let ord: Vec<usize> = (0..8).collect();
        let sym_d = analyze_symbolic(&disc, None, &ord, &LuOptions::default()).unwrap();
        let num_roots = (0..sym_d.num_supernodes)
            .filter(|&s| sym_d.is_root(s))
            .count();
        assert_eq!(num_roots, 2, "disconnected 2-block matrix must have 2 roots");
        assert!((sym_d.pattern_symmetry - 1.0).abs() < 1e-12);

        // 6x6x6 3D convection-diffusion (n = 216, 7-point unsymmetric stencil with high pattern symmetry).
        let (nx, ny, nz) = (6usize, 6usize, 6usize);
        let n3 = nx * ny * nz;
        let mut t3 = TripletMatrix::new(n3, n3);
        let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = idx(x, y, z);
                    t3.push(u, u, 6.0);
                    if x + 1 < nx {
                        let v = idx(x + 1, y, z);
                        t3.push(u, v, -1.5);
                        t3.push(v, u, -0.5);
                    }
                    if y + 1 < ny {
                        let v = idx(x, y + 1, z);
                        t3.push(u, v, -1.2);
                        t3.push(v, u, -0.8);
                    }
                    if z + 1 < nz {
                        let v = idx(x, y, z + 1);
                        t3.push(u, v, -1.1);
                        t3.push(v, u, -0.9);
                    }
                }
            }
        }
        let a3 = t3.to_csc().unwrap();
        let ord3: Vec<usize> = (0..n3).collect();
        let sym_fund = analyze_symbolic_with_relax(&a3, None, Some(&ord3), 1).unwrap();
        let sym_rel16 = analyze_symbolic_with_relax(&a3, None, Some(&ord3), 16).unwrap();
        let sym_rel32 = analyze_symbolic_with_relax(&a3, None, Some(&ord3), 32).unwrap();

        assert!(!sym_rel16.use_unsym_gp_fallback);
        assert!(
            sym_rel16.num_supernodes <= sym_fund.num_supernodes,
            "relaxed supernodes ({}) must be <= fundamental ({})",
            sym_rel16.num_supernodes,
            sym_fund.num_supernodes
        );
        assert!(
            sym_rel32.num_supernodes <= sym_rel16.num_supernodes,
            "relax=32 ({}) should have <= supernodes than relax=16 ({})",
            sym_rel32.num_supernodes,
            sym_rel16.num_supernodes
        );
        assert!(sym_rel16.est_nnz_l >= sym_fund.est_nnz_l);
    }
}
