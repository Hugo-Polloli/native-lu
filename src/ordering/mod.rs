//! Fill-reducing unsymmetric matrix orderings (`COLAMD`, `AMD` on `A + A^T`, parallel
//! Multilevel Nested Dissection on `A + A^T`, `Natural`, and `Auto`), BTF decomposition,
//! exact identical-adjacency graph compression, and fast `O(nnz * alpha(n))` fill estimation.

pub mod amd_aat;
pub mod btf;
pub mod colamd;
pub mod nd_aat;

use crate::matrix::CscMatrix;
use crate::types::OrderingStrategy;

const EMPTY_U32: u32 = u32::MAX;

/// Minimum compression ratio (`n_orig / n_comp`) required to run AMD on the compressed graph.
const COMPRESS_MIN_RATIO_AMD: f64 = 1.20;

/// Minimum compression ratio (`n_orig / n_comp`) required to run Nested Dissection on the
/// compressed graph.
const COMPRESS_MIN_RATIO_ND: f64 = 1.05;

/// Result of fill-reducing column ordering for general unsymmetric `PAQ = LU`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderingResult {
    /// Column permutation `perm_c[new_col] = old_col` (validated bijection on `0..n_cols`).
    pub perm_c: Vec<usize>,
    /// Inverse column permutation `inv_perm_c[old_col] = new_col`.
    pub inv_perm_c: Vec<usize>,
    /// Concrete ordering strategy executed (never `OrderingStrategy::Auto`).
    pub strategy_used: OrderingStrategy,
}

/// Compute a fill-reducing column ordering `(perm_c, inv_perm_c, strategy_used)` for `csc`
/// using `strategy` and `num_threads` worker threads (`0` = automatic physical-core count).
pub fn compute_ordering(
    csc: &CscMatrix,
    strategy: OrderingStrategy,
    num_threads: usize,
) -> OrderingResult {
    compute_ordering_with_matching(csc, None, strategy, num_threads)
}

/// Compute a fill-reducing column ordering for `csc`, optionally taking MC64 matching row
/// permutation `row_to_col` (`(P_m A)[row_to_col[old_r], j] = A[old_r, j]`) so that
/// symmetric-pattern orderings (`AmdAat`, `NestedDissection`, and `Auto` when symmetric-like)
/// operate on the zero-free-diagonal graph `G(P_m A + (P_m A)^T)`.
///
/// Note: `Colamd` is invariant to row permutation `P_m` because `(P_m A)^T (P_m A) = A^T A`.
pub fn compute_ordering_with_matching(
    csc: &CscMatrix,
    row_to_col: Option<&[usize]>,
    strategy: OrderingStrategy,
    num_threads: usize,
) -> OrderingResult {
    let n = csc.n_cols;
    if n == 0 {
        return OrderingResult {
            perm_c: Vec::new(),
            inv_perm_c: Vec::new(),
            strategy_used: OrderingStrategy::Natural,
        };
    }
    if n == 1 {
        return OrderingResult {
            perm_c: vec![0],
            inv_perm_c: vec![0],
            strategy_used: OrderingStrategy::Natural,
        };
    }
    if csc.nnz() == 0 {
        let id: Vec<usize> = (0..n).collect();
        return OrderingResult {
            perm_c: id.clone(),
            inv_perm_c: id,
            strategy_used: OrderingStrategy::Natural,
        };
    }

    // Rectangular matrices always use COLAMD (unless Natural was explicitly requested).
    if !csc.is_square() {
        return match strategy {
            OrderingStrategy::Natural => {
                let id: Vec<usize> = (0..n).collect();
                OrderingResult {
                    perm_c: id.clone(),
                    inv_perm_c: id,
                    strategy_used: OrderingStrategy::Natural,
                }
            }
            _ => {
                let perm_c = colamd::compute_colamd_csc(csc);
                let inv_perm_c = invert_and_validate_perm(n, &perm_c);
                OrderingResult {
                    perm_c,
                    inv_perm_c,
                    strategy_used: OrderingStrategy::Colamd,
                }
            }
        };
    }

    let (perm_c, strategy_used) = match strategy {
        OrderingStrategy::Natural => ((0..n).collect(), OrderingStrategy::Natural),
        OrderingStrategy::Colamd => (colamd::compute_colamd_csc(csc), OrderingStrategy::Colamd),
        OrderingStrategy::AmdAat => {
            let (sym_ptr, sym_row, _) = build_sym_pattern_fast(csc, row_to_col);
            (run_amd_compressed(n, &sym_ptr, &sym_row), OrderingStrategy::AmdAat)
        }
        OrderingStrategy::NestedDissection => {
            let (sym_ptr, sym_row, _) = build_sym_pattern_fast(csc, row_to_col);
            (
                run_nd_compressed(n, &sym_ptr, &sym_row, num_threads),
                OrderingStrategy::NestedDissection,
            )
        }
        OrderingStrategy::Auto => {
            let (sym_ptr, sym_row, off_diag_a) = build_sym_pattern_fast(csc, row_to_col);
            let nnz_sym = sym_row.len();
            // Exact pattern symmetry of P_m A in O(1) from |A_off| and |A_off U A_off^T|:
            // every matched symmetric pair contributes 2 to off_diag_a and 2 to nnz_sym;
            // every unmatched asymmetric edge contributes 1 to off_diag_a and 2 to nnz_sym.
            let pattern_sym = if off_diag_a == 0 {
                1.0
            } else {
                let matched_edges = (2 * off_diag_a).saturating_sub(nnz_sym);
                (matched_edges as f64 / off_diag_a as f64).clamp(0.0, 1.0)
            };
            let avg_deg_sym = nnz_sym as f64 / n as f64;
            let mut max_deg_sym = 0usize;
            for j in 0..n {
                let d = sym_ptr[j + 1] - sym_ptr[j];
                if d > max_deg_sym {
                    max_deg_sym = d;
                }
            }
            let avg_deg_a = csc.nnz() as f64 / n as f64;
            let is_regular_mesh =
                max_deg_sym <= 24 && (max_deg_sym as f64) <= 4.0 * avg_deg_sym.max(1.0);
            let is_hub_irregular = max_deg_sym > 128
                && (max_deg_sym as f64) > 10.0 * avg_deg_sym.max(1.0)
                && avg_deg_a < 8.5;

            // When MC64 matching `row_to_col` is provided, matched pivots sit on the diagonal
            // and multifrontal LU factors G(P_m A Q + (P_m A Q)^T): AMD/ND on A+A^T beat COLAMD
            // by 2x-7x in FLOPs on moderate/high-degree asymmetric matrices (e.g. sinc12, g7jac100,
            // bayer04). Only choose COLAMD on unmatched highly asymmetric matrices or small,
            // ultra-sparse directed graphs that route to scalar Gilbert-Peierls LU.
            let use_colamd_direct = match row_to_col {
                None => pattern_sym < 0.30,
                Some(_) => pattern_sym < 0.15 && avg_deg_sym < 10.0 && n < 4_000,
            };

            if use_colamd_direct {
                (colamd::compute_colamd_csc(csc), OrderingStrategy::Colamd)
            } else if (n >= 8_000
                && (8.0..=128.0).contains(&avg_deg_sym)
                && !(is_hub_irregular && avg_deg_sym <= 12.0))
                || (n >= 4_000 && (18.0..=128.0).contains(&avg_deg_sym))
                || (n >= 8_000 && (3.5..8.0).contains(&avg_deg_sym) && is_regular_mesh)
            {
                // Large 2D/3D CFD, TCAD, chemical, electromagnetics, and structural meshes:
                // parallel Multilevel Nested Dissection minimizes fill and maximizes top-level
                // supernode parallelism. Regular low-degree stencils (e.g. 5-point/7-point
                // tmt_unsym, chem_master1) have no identical twins and skip graph compression.
                let perm = if max_deg_sym <= 8 {
                    nd_aat::compute_nested_dissection_par(n, &sym_ptr, &sym_row, num_threads)
                } else {
                    run_nd_compressed(n, &sym_ptr, &sym_row, num_threads)
                };
                (perm, OrderingStrategy::NestedDissection)
            } else if n >= 8_000
                && ((2.5..8.0).contains(&avg_deg_sym)
                    || (is_hub_irregular && (8.0..=12.0).contains(&avg_deg_sym)))
            {
                // Irregular / hub-bearing large sparse graphs (circuits/power/chem networks like
                // dc1, trans4, scircuit, bayer01, hvdc1, circuit_4, rajat29): probe fast AMD first;
                // keep AMD whenever storage and work stay compact (`nnz_l <= 40 * n` and
                // `work <= 5e10`), avoiding expensive ND on hub graphs while escalating to ND if
                // fill or elimination work explodes.
                let perm_amd = run_amd_compressed(n, &sym_ptr, &sym_row);
                let cost_amd = estimate_sym_cost(n, &sym_ptr, &sym_row, &perm_amd);
                if cost_amd.nnz_l <= 40 * n && cost_amd.work <= 50_000_000_000 {
                    (perm_amd, OrderingStrategy::AmdAat)
                } else {
                    let perm_nd = run_nd_compressed(n, &sym_ptr, &sym_row, num_threads);
                    let cost_nd = estimate_sym_cost(n, &sym_ptr, &sym_row, &perm_nd);
                    if (cost_nd.nnz_l <= cost_amd.nnz_l && cost_nd.work <= cost_amd.work)
                        || cost_nd.work.saturating_mul(10) < cost_amd.work.saturating_mul(8)
                    {
                        (perm_nd, OrderingStrategy::NestedDissection)
                    } else {
                        (perm_amd, OrderingStrategy::AmdAat)
                    }
                }
            } else if (256..4_000).contains(&n) && pattern_sym < 0.75 && avg_deg_sym < 16.0 {
                // Medium sparse transition band: fast dual-probe comparing AMD-on-(A+A^T) vs
                // COLAMD using exact O(nnz * alpha(n)) symbolic fill count.
                let perm_amd = run_amd_compressed(n, &sym_ptr, &sym_row);
                let perm_col = colamd::compute_colamd_csc(csc);
                let fill_amd = estimate_sym_fill_nnz(n, &sym_ptr, &sym_row, &perm_amd);
                let fill_col = estimate_sym_fill_nnz(n, &sym_ptr, &sym_row, &perm_col);
                if fill_col * 100 < fill_amd * 98 {
                    (perm_col, OrderingStrategy::Colamd)
                } else {
                    (perm_amd, OrderingStrategy::AmdAat)
                }
            } else {
                // Small/medium symmetric-like, very sparse tree-like, or ultra-dense graphs.
                (
                    run_amd_compressed(n, &sym_ptr, &sym_row),
                    OrderingStrategy::AmdAat,
                )
            }
        }
    };

    let inv_perm_c = invert_and_validate_perm(n, &perm_c);
    OrderingResult {
        perm_c,
        inv_perm_c,
        strategy_used,
    }
}

/// Compute a fill-reducing ordering directly from a pre-built symmetric adjacency graph
/// `(sym_col_ptr, sym_row_idx)` (without diagonal).
pub fn compute_ordering_sym(
    n: usize,
    sym_col_ptr: &[usize],
    sym_row_idx: &[usize],
    strategy: OrderingStrategy,
    num_threads: usize,
) -> OrderingResult {
    if n == 0 {
        return OrderingResult {
            perm_c: Vec::new(),
            inv_perm_c: Vec::new(),
            strategy_used: OrderingStrategy::Natural,
        };
    }
    if n == 1 {
        return OrderingResult {
            perm_c: vec![0],
            inv_perm_c: vec![0],
            strategy_used: OrderingStrategy::Natural,
        };
    }

    let (perm_c, strategy_used) = match strategy {
        OrderingStrategy::Natural => ((0..n).collect(), OrderingStrategy::Natural),
        OrderingStrategy::Colamd => (
            colamd::compute_colamd(n, n, sym_col_ptr, sym_row_idx),
            OrderingStrategy::Colamd,
        ),
        OrderingStrategy::AmdAat => (
            run_amd_compressed(n, sym_col_ptr, sym_row_idx),
            OrderingStrategy::AmdAat,
        ),
        OrderingStrategy::NestedDissection => (
            run_nd_compressed(n, sym_col_ptr, sym_row_idx, num_threads),
            OrderingStrategy::NestedDissection,
        ),
        OrderingStrategy::Auto => {
            let avg_deg = sym_row_idx.len() as f64 / n as f64;
            let use_nd = if n < 4_000 {
                false
            } else if n < 8_000 {
                (18.0..=128.0).contains(&avg_deg)
            } else {
                (2.5..=128.0).contains(&avg_deg)
            };
            if use_nd {
                (
                    run_nd_compressed(n, sym_col_ptr, sym_row_idx, num_threads),
                    OrderingStrategy::NestedDissection,
                )
            } else {
                (
                    run_amd_compressed(n, sym_col_ptr, sym_row_idx),
                    OrderingStrategy::AmdAat,
                )
            }
        }
    };

    let inv_perm_c = invert_and_validate_perm(n, &perm_c);
    OrderingResult {
        perm_c,
        inv_perm_c,
        strategy_used,
    }
}

/// Cursor-sweep structural symmetry check. When `A` has a symmetric pattern, returns
/// `(col_ptr, row_idx, off_diag_nnz)` of `A` with diagonal removed (already sorted/unique);
/// otherwise `None` after an early exit on the first mismatch.
fn try_symmetric_identity_pattern(csc: &CscMatrix) -> Option<(Vec<usize>, Vec<usize>, usize)> {
    let n = csc.n_cols;
    let cp = &csc.col_ptr;
    let ri = &csc.row_idx;
    // `cursor[r]` = next unconsumed absolute position in column `r`.
    let mut cursor: Vec<usize> = cp[..n].to_vec();
    for j in 0..n {
        for &r in &ri[cp[j]..cp[j + 1]] {
            if r == j {
                continue;
            }
            let mut c = cursor[r];
            let end = cp[r + 1];
            if c < end && ri[c] == r {
                c += 1;
            }
            if c >= end || ri[c] != j {
                return None;
            }
            cursor[r] = c + 1;
        }
    }
    // Every column must be fully consumed (excluding its diagonal entry).
    let mut total_diag = 0usize;
    for r in 0..n {
        let end = cp[r + 1];
        let mut c = cursor[r];
        if c < end && ri[c] == r {
            c += 1;
        }
        if c != end {
            return None;
        }
        if csc.row_idx[cp[r]..end].binary_search(&r).is_ok() {
            total_diag += 1;
        }
    }
    let off_diag = ri.len() - total_diag;
    let mut sym_ptr = vec![0usize; n + 1];
    let mut sym_row = Vec::with_capacity(off_diag);
    for j in 0..n {
        let col = &ri[cp[j]..cp[j + 1]];
        match col.binary_search(&j) {
            Ok(p) => {
                sym_row.extend_from_slice(&col[..p]);
                sym_row.extend_from_slice(&col[p + 1..]);
            }
            Err(_) => sym_row.extend_from_slice(col),
        }
        sym_ptr[j + 1] = sym_row.len();
    }
    Some((sym_ptr, sym_row, off_diag))
}

/// Strictly `O(n + nnz)` zero-sort builder for the sorted, deduplicated symmetric adjacency
/// graph `G(P_m A + (P_m A)^T)` (without diagonal), also returning `off_diag_a` (the number of
/// off-diagonal nonzeros in `P_m A`).
///
/// Uses an identity fast path when `row_to_col` is `None` or the identity map, and a compact
/// `u32` double-transpose + two-pointer merge otherwise (zero `sort_unstable` calls!).
pub(crate) fn build_sym_pattern_fast(
    csc: &CscMatrix,
    row_to_col: Option<&[usize]>,
) -> (Vec<usize>, Vec<usize>, usize) {
    let n = csc.n_cols;
    if n == 0 {
        return (vec![0], Vec::new(), 0);
    }

    let is_identity = match row_to_col {
        None => true,
        Some(r2c) => {
            assert_eq!(r2c.len(), n);
            r2c.iter().enumerate().all(|(i, &r)| i == r)
        }
    };

    if is_identity {
        // Structurally symmetric fast path (CFD/TCAD/FEM): a single cursor-sweep verifies
        // `A == A^T` pattern without writing a transpose, then `G = A \ diag` is a plain copy.
        if let Some(res) = try_symmetric_identity_pattern(csc) {
            return res;
        }

        // `csc.row_idx` is already strictly sorted per column: build `A^T` off-diagonal in u32
        // (naturally sorted by ascending column `j`) and linear-merge `A` + `A^T`.
        let mut t_counts = vec![0u32; n];
        let mut off_diag_a = 0usize;
        for j in 0..n {
            for &r in &csc.row_idx[csc.col_ptr[j]..csc.col_ptr[j + 1]] {
                if r != j {
                    t_counts[r] += 1;
                    off_diag_a += 1;
                }
            }
        }
        let mut t_ptr = vec![0usize; n + 1];
        for i in 0..n {
            t_ptr[i + 1] = t_ptr[i] + t_counts[i] as usize;
        }
        let mut t_row = vec![0u32; off_diag_a];
        let mut cursor = t_ptr[..n].to_vec();
        for j in 0..n {
            let j32 = j as u32;
            for &r in &csc.row_idx[csc.col_ptr[j]..csc.col_ptr[j + 1]] {
                if r != j {
                    let dst = cursor[r];
                    t_row[dst] = j32;
                    cursor[r] = dst + 1;
                }
            }
        }

        let mut sym_ptr = vec![0usize; n + 1];
        let mut sym_row = Vec::with_capacity(off_diag_a.saturating_add(off_diag_a / 4));
        for j in 0..n {
            let a_col = &csc.row_idx[csc.col_ptr[j]..csc.col_ptr[j + 1]];
            let t_col = &t_row[t_ptr[j]..t_ptr[j + 1]];
            let mut ia = 0usize;
            let mut it = 0usize;
            while ia < a_col.len() && it < t_col.len() {
                let ra = a_col[ia];
                if ra == j {
                    ia += 1;
                    continue;
                }
                let rt = t_col[it] as usize;
                if ra < rt {
                    sym_row.push(ra);
                    ia += 1;
                } else if rt < ra {
                    sym_row.push(rt);
                    it += 1;
                } else {
                    sym_row.push(ra);
                    ia += 1;
                    it += 1;
                }
            }
            while ia < a_col.len() {
                let ra = a_col[ia];
                if ra != j {
                    sym_row.push(ra);
                }
                ia += 1;
            }
            while it < t_col.len() {
                sym_row.push(t_col[it] as usize);
                it += 1;
            }
            sym_ptr[j + 1] = sym_row.len();
        }
        return (sym_ptr, sym_row, off_diag_a);
    }

    // Non-identity `P_m`: two linear u32 bucket transposes produce both `B_T` and `B`
    // strictly sorted per column in O(n + nnz) with zero sorting, then linear-merge.
    let r2c = row_to_col.expect("checked above");
    let mut bt_counts = vec![0u32; n];
    let mut b_counts = vec![0u32; n];
    let mut off_diag_a = 0usize;
    for j in 0..n {
        let mut col_off = 0u32;
        for &old_r in &csc.row_idx[csc.col_ptr[j]..csc.col_ptr[j + 1]] {
            let r = r2c[old_r];
            if r != j {
                bt_counts[r] += 1;
                col_off += 1;
            }
        }
        b_counts[j] = col_off;
        off_diag_a += col_off as usize;
    }

    let mut bt_ptr = vec![0usize; n + 1];
    let mut b_ptr = vec![0usize; n + 1];
    for i in 0..n {
        bt_ptr[i + 1] = bt_ptr[i] + bt_counts[i] as usize;
        b_ptr[i + 1] = b_ptr[i] + b_counts[i] as usize;
    }

    // Pass 1: build `B_T` (col `r` holds sorted `j` because `j` iterates `0..n`).
    let mut bt_row = vec![0u32; off_diag_a];
    let mut cursor = bt_ptr[..n].to_vec();
    for j in 0..n {
        let j32 = j as u32;
        for &old_r in &csc.row_idx[csc.col_ptr[j]..csc.col_ptr[j + 1]] {
            let r = r2c[old_r];
            if r != j {
                let dst = cursor[r];
                bt_row[dst] = j32;
                cursor[r] = dst + 1;
            }
        }
    }

    // Pass 2: transpose `B_T` into `B` (col `j` holds sorted `r` because `r` iterates `0..n`).
    let mut b_row = vec![0u32; off_diag_a];
    cursor.copy_from_slice(&b_ptr[..n]);
    for r in 0..n {
        let r32 = r as u32;
        for &j32 in &bt_row[bt_ptr[r]..bt_ptr[r + 1]] {
            let j = j32 as usize;
            let dst = cursor[j];
            b_row[dst] = r32;
            cursor[j] = dst + 1;
        }
    }

    // Pass 3: linear sorted merge of `B` and `B_T`.
    let mut sym_ptr = vec![0usize; n + 1];
    let mut sym_row = Vec::with_capacity(off_diag_a.saturating_add(off_diag_a / 2));
    for j in 0..n {
        let bc = &b_row[b_ptr[j]..b_ptr[j + 1]];
        let btc = &bt_row[bt_ptr[j]..bt_ptr[j + 1]];
        let mut ib = 0usize;
        let mut it = 0usize;
        while ib < bc.len() && it < btc.len() {
            let rb = bc[ib];
            let rt = btc[it];
            if rb < rt {
                sym_row.push(rb as usize);
                ib += 1;
            } else if rt < rb {
                sym_row.push(rt as usize);
                it += 1;
            } else {
                sym_row.push(rb as usize);
                ib += 1;
                it += 1;
            }
        }
        while ib < bc.len() {
            sym_row.push(bc[ib] as usize);
            ib += 1;
        }
        while it < btc.len() {
            sym_row.push(btc[it] as usize);
            it += 1;
        }
        sym_ptr[j + 1] = sym_row.len();
    }

    (sym_ptr, sym_row, off_diag_a)
}

fn run_amd_compressed(n: usize, sym_ptr: &[usize], sym_row: &[usize]) -> Vec<usize> {
    if let Some(cg) = try_compress_graph(n, sym_ptr, sym_row, COMPRESS_MIN_RATIO_AMD) {
        let c_perm = amd_aat::compute_amd(cg.n_comp, &cg.col_ptr, &cg.row_idx);
        cg.expand_perm(&c_perm)
    } else {
        amd_aat::compute_amd(n, sym_ptr, sym_row)
    }
}

fn run_nd_compressed(
    n: usize,
    sym_ptr: &[usize],
    sym_row: &[usize],
    num_threads: usize,
) -> Vec<usize> {
    if let Some(cg) = try_compress_graph(n, sym_ptr, sym_row, COMPRESS_MIN_RATIO_ND) {
        let c_perm = nd_aat::compute_nested_dissection_par(
            cg.n_comp,
            &cg.col_ptr,
            &cg.row_idx,
            num_threads,
        );
        cg.expand_perm(&c_perm)
    } else {
        nd_aat::compute_nested_dissection_par(n, sym_ptr, sym_row, num_threads)
    }
}

/// Validates that `perm` is a bijection on `0..n` and returns its inverse `inv_perm`
/// satisfying `inv_perm[perm[k]] == k` for all `k in 0..n`.
pub fn invert_and_validate_perm(n: usize, perm: &[usize]) -> Vec<usize> {
    assert_eq!(
        perm.len(),
        n,
        "ordering permutation length {} != matrix dimension {}",
        perm.len(),
        n
    );

    let mut inv_perm = vec![usize::MAX; n];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        assert!(
            old_idx < n,
            "ordering permutation entry perm[{new_idx}] = {old_idx} out of bounds for n = {n}"
        );
        assert_eq!(
            inv_perm[old_idx],
            usize::MAX,
            "ordering permutation is not a bijection: duplicate index {old_idx}"
        );
        inv_perm[old_idx] = new_idx;
    }

    inv_perm
}

// =============================================================================
// Fast Exact O(nnz * alpha(n)) Symbolic Fill Estimator (Gilbert-Ng-Peyton 1994)
// =============================================================================

#[inline(always)]
fn uf_find(ancestor: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while ancestor[root] != root {
        root = ancestor[root];
    }
    while ancestor[x] != root {
        let nxt = ancestor[x];
        ancestor[x] = root;
        x = nxt;
    }
    root
}

/// Internal symmetric Cholesky cost summary returned by [`estimate_sym_cost`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SymCost {
    /// Exact lower-triangle nonzero count `nnz(L)` (including diagonal).
    pub nnz_l: usize,
    /// Symmetric elimination-work proxy `sum_j (c_j + 1)^2` in widened `u128`.
    pub work: u128,
    /// Maximum column count `max_j (c_j + 1)` (including diagonal).
    pub max_col: usize,
}

/// Computes the exact symbolic Cholesky lower-triangle nonzero count `nnz(L)` (including
/// diagonal) of `P^T G P` in `O(nnz * alpha(n))` time (strictly independent of fill!) using
/// the Gilbert-Ng-Peyton (1994) skeleton-graph column-count algorithm.
pub fn estimate_sym_fill_nnz(
    n: usize,
    sym_col_ptr: &[usize],
    sym_row_idx: &[usize],
    perm: &[usize],
) -> usize {
    estimate_sym_cost(n, sym_col_ptr, sym_row_idx, perm).nnz_l
}

/// Computes `(nnz_l, work, max_col)` from the Gilbert-Ng-Peyton (1994) column-count pass.
pub(crate) fn estimate_sym_cost(
    n: usize,
    sym_col_ptr: &[usize],
    sym_row_idx: &[usize],
    perm: &[usize],
) -> SymCost {
    if n == 0 {
        return SymCost {
            nnz_l: 0,
            work: 0,
            max_col: 0,
        };
    }
    if n == 1 {
        return SymCost {
            nnz_l: 1,
            work: 1,
            max_col: 1,
        };
    }
    let mut inv = vec![0usize; n];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv[old_i] = new_i;
    }

    // Build permuted lower-triangle adjacency (column u stores rows v > u) in O(nnz).
    let mut col_cnt = vec![0usize; n];
    for old_u in 0..n {
        let u = inv[old_u];
        for &old_v in &sym_row_idx[sym_col_ptr[old_u]..sym_col_ptr[old_u + 1]] {
            let v = inv[old_v];
            if v > u {
                col_cnt[u] += 1;
            }
        }
    }
    let mut lo_ptr = vec![0usize; n + 1];
    for u in 0..n {
        lo_ptr[u + 1] = lo_ptr[u] + col_cnt[u];
    }
    let mut lo_row = vec![0usize; lo_ptr[n]];
    let mut cursor = lo_ptr[..n].to_vec();
    for old_u in 0..n {
        let u = inv[old_u];
        for &old_v in &sym_row_idx[sym_col_ptr[old_u]..sym_col_ptr[old_u + 1]] {
            let v = inv[old_v];
            if v > u {
                let p = cursor[u];
                lo_row[p] = v;
                cursor[u] = p + 1;
            }
        }
    }

    // Build upper-triangle CSC (column k stores rows i < k) to compute etree in O(nnz * alpha(n)).
    let mut up_cnt = vec![0usize; n];
    for u in 0..n {
        for &v in &lo_row[lo_ptr[u]..lo_ptr[u + 1]] {
            up_cnt[v] += 1;
        }
    }
    let mut up_ptr = vec![0usize; n + 1];
    for v in 0..n {
        up_ptr[v + 1] = up_ptr[v] + up_cnt[v];
    }
    let mut up_row = vec![0usize; up_ptr[n]];
    cursor.copy_from_slice(&up_ptr[..n]);
    for u in 0..n {
        for &v in &lo_row[lo_ptr[u]..lo_ptr[u + 1]] {
            let p = cursor[v];
            up_row[p] = u;
            cursor[v] = p + 1;
        }
    }

    // Step 1: Elimination tree with path compression.
    let mut parent = vec![usize::MAX; n];
    let mut ancestor = vec![usize::MAX; n];
    for k in 0..n {
        for &i in &up_row[up_ptr[k]..up_ptr[k + 1]] {
            let mut r = i;
            while r != usize::MAX && r != k {
                let nxt = ancestor[r];
                ancestor[r] = k;
                if nxt == usize::MAX {
                    parent[r] = k;
                    break;
                }
                r = nxt;
            }
        }
    }

    // Step 2: Iterative DFS postordering of the elimination tree.
    let mut child_head = vec![usize::MAX; n];
    let mut child_next = vec![usize::MAX; n];
    let mut roots = Vec::new();
    for u in (0..n).rev() {
        let p = parent[u];
        if p == usize::MAX {
            roots.push(u);
        } else {
            child_next[u] = child_head[p];
            child_head[p] = u;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(64);
    for root in roots {
        stack.push(root);
        while let Some(&u) = stack.last() {
            let c = child_head[u];
            if c != usize::MAX {
                child_head[u] = child_next[c];
                stack.push(c);
            } else {
                stack.pop();
                post.push(u);
            }
        }
    }
    debug_assert_eq!(post.len(), n);

    // Step 3: Compute `first[u]` (smallest postorder index in subtree(u)).
    let mut first = vec![usize::MAX; n];
    for (k, &u) in post.iter().enumerate() {
        let mut r = u;
        while r != usize::MAX && first[r] == usize::MAX {
            first[r] = k;
            r = parent[r];
        }
    }

    // Step 4: Gilbert-Ng-Peyton skeleton graph & disjoint-set LCA column counts.
    // `delta[x]` accumulates the strict lower-triangle column-count difference:
    // for each row `i` and each skeleton leaf `u` of row subtree `T_r(i)` (`u < i`):
    //   - first leaf of row `i`: `delta[u] += 1; delta[i] -= 1;`
    //   - subsequent leaf of row `i`: `delta[u] += 1; delta[LCA(prev, u)] -= 1;`
    // Propagating `delta` bottom-up gives exact strict lower-triangle column counts.
    let mut delta = vec![0isize; n];
    let mut uf_anc: Vec<usize> = (0..n).collect();
    let mut prev_leaf = vec![usize::MAX; n];
    let mut last_k = vec![usize::MAX; n];

    for (k, &u) in post.iter().enumerate() {
        // Iterate over lower-triangle row neighbors `i > u` of column `u`.
        for &i in &lo_row[lo_ptr[u]..lo_ptr[u + 1]] {
            // `u` is a leaf of row subtree `T_r(i)` iff no previously seen leaf of `i`
            // lies inside `subtree(u)` (whose postorder interval is `[first[u]..=k]`).
            let lk = last_k[i];
            if lk == usize::MAX || first[u] > lk {
                last_k[i] = k;
                let prev = prev_leaf[i];
                prev_leaf[i] = u;
                if prev == usize::MAX {
                    delta[u] += 1;
                    delta[i] -= 1;
                } else {
                    let q = uf_find(&mut uf_anc, prev);
                    delta[u] += 1;
                    delta[q] -= 1;
                }
            }
        }
        let p = parent[u];
        if p != usize::MAX {
            uf_anc[u] = p;
        }
    }

    // Propagate strict lower-triangle column counts up the elimination tree in postorder.
    let mut colcount = delta;
    for &u in &post {
        let p = parent[u];
        if p != usize::MAX {
            colcount[p] += colcount[u];
        }
    }

    let mut nnz_l = n; // include diagonal
    let mut work = 0u128;
    let mut max_col = 0usize;
    for &cc in &colcount {
        debug_assert!(cc >= 0, "invalid strict lower column count {cc}");
        let c = cc as usize;
        nnz_l += c;
        let col_tot = c + 1;
        work += (col_tot as u128) * (col_tot as u128);
        if col_tot > max_col {
            max_col = col_tot;
        }
    }
    SymCost {
        nnz_l,
        work,
        max_col,
    }
}

// =============================================================================
// Exact Closed-Neighborhood Graph Compression (O(n + nnz))
// =============================================================================

/// Fast bijective 64-bit integer mixer (SplitMix64 finalizer).
#[inline(always)]
fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Lossless vertex-weighted compressed graph and expansion map.
#[derive(Clone, Debug)]
pub struct CompressedGraph {
    /// Number of vertices in the original graph.
    pub n_orig: usize,
    /// Number of supervertices in the compressed graph (`n_comp <= n_orig`).
    pub n_comp: usize,
    /// Compressed symmetric adjacency CSC/CSR column pointers (length `n_comp + 1`),
    /// with no self-loops and no duplicate edges.
    pub col_ptr: Vec<usize>,
    /// Compressed symmetric adjacency neighbor indices (length `col_ptr[n_comp]`).
    pub row_idx: Vec<usize>,
    /// Vertex weight of each supervertex (`vwgt[c] == members(c).len() >= 1`).
    pub vwgt: Vec<u32>,
    /// Map from original vertex `u in 0..n_orig` to compressed supervertex `c in 0..n_comp`.
    pub orig_to_comp: Vec<usize>,
    /// CSR offsets into `comp_members` (length `n_comp + 1`).
    pub comp_ptr: Vec<usize>,
    /// Original vertex IDs grouped by supervertex, strictly ascending within each group.
    pub comp_members: Vec<usize>,
}

impl CompressedGraph {
    /// Vertex compression ratio `n_orig / n_comp` (`1.0` when `n_orig == 0`).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.n_comp == 0 {
            1.0
        } else {
            self.n_orig as f64 / self.n_comp as f64
        }
    }

    /// Number of directed off-diagonal edges in the compressed graph (`col_ptr[n_comp]`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Original vertex IDs represented by compressed supervertex `c`.
    #[inline]
    pub fn members(&self, c: usize) -> &[usize] {
        &self.comp_members[self.comp_ptr[c]..self.comp_ptr[c + 1]]
    }

    /// Expands a permutation `comp_perm` (`comp_perm[new_c] = old_c`) on `0..n_comp`
    /// into a full permutation `perm` (`perm[new] = old`) on `0..n_orig`.
    pub fn expand_perm(&self, comp_perm: &[usize]) -> Vec<usize> {
        assert_eq!(
            comp_perm.len(),
            self.n_comp,
            "expand_perm: comp_perm length {} != n_comp {}",
            comp_perm.len(),
            self.n_comp
        );
        let mut perm = Vec::with_capacity(self.n_orig);
        for &c in comp_perm {
            debug_assert!(c < self.n_comp, "expand_perm: invalid compressed id {c}");
            perm.extend_from_slice(self.members(c));
        }
        debug_assert_eq!(perm.len(), self.n_orig);
        perm
    }
}

/// Compresses a symmetric graph given as full symmetric adjacency CSC `(col_ptr, row_idx)`
/// by merging all vertices with identical closed neighborhoods `N[u] = N[v]`.
pub fn compress_graph(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> CompressedGraph {
    compress_graph_inner(n, col_ptr, row_idx, 0.0).expect("min_ratio=0.0 always returns Some")
}

/// Attempts exact identical-adjacency compression on full symmetric CSC `(col_ptr, row_idx)`,
/// aborting early before building the compressed adjacency lists if the achieved compression
/// ratio `n / n_comp` is strictly below `min_ratio`.
pub fn try_compress_graph(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
) -> Option<CompressedGraph> {
    compress_graph_inner(n, col_ptr, row_idx, min_ratio)
}

fn compress_graph_inner(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
) -> Option<CompressedGraph> {
    assert!(
        col_ptr.len() >= n + 1,
        "compress_graph: col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );

    if n == 0 {
        return Some(CompressedGraph {
            n_orig: 0,
            n_comp: 0,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            vwgt: Vec::new(),
            orig_to_comp: Vec::new(),
            comp_ptr: vec![0],
            comp_members: Vec::new(),
        });
    }

    if n == 1 {
        if min_ratio > 1.0 {
            return None;
        }
        return Some(CompressedGraph {
            n_orig: 1,
            n_comp: 1,
            col_ptr: vec![0, 0],
            row_idx: Vec::new(),
            vwgt: vec![1],
            orig_to_comp: vec![0],
            comp_ptr: vec![0, 1],
            comp_members: vec![0],
        });
    }

    // Pass 1: Order-independent closed-neighborhood hash and degree.
    let mut hashes = vec![0u64; n];
    let mut deg = vec![0u32; n];

    for u in 0..n {
        let mut h = mix64(u as u64);
        let mut d = 0u32;
        for &v in &row_idx[col_ptr[u]..col_ptr[u + 1]] {
            if v != u {
                h = h.wrapping_add(mix64(v as u64));
                d += 1;
            }
        }
        hashes[u] = h;
        deg[u] = d;
    }

    // Pass 2: Power-of-two hash table (load factor <= 0.5), tracking multi-occupant buckets.
    let table_size = (n.saturating_mul(2)).next_power_of_two().max(4);
    let mask = table_size - 1;
    let mut head = vec![EMPTY_U32; table_size];
    let mut next = vec![EMPTY_U32; n];
    let mut multi_buckets: Vec<u32> = Vec::with_capacity(n / 4);

    for u in (0..n).rev() {
        let b = (hashes[u] as usize) & mask;
        let prev_head = head[b];
        if prev_head != EMPTY_U32 && next[prev_head as usize] == EMPTY_U32 {
            multi_buckets.push(b as u32);
        }
        next[u] = prev_head;
        head[b] = u as u32;
    }

    // Pass 3: Exact adjacency verification inside each multi-occupant bucket.
    let mut parent_rep: Vec<u32> = (0..n as u32).collect();
    let mut marker = vec![0u32; n];
    let mut stamp = 0u32;
    let mut num_merged = 0usize;

    for &b_u32 in &multi_buckets {
        let mut cur = head[b_u32 as usize];
        while cur != EMPTY_U32 {
            let rep = cur as usize;
            let nxt = next[rep];
            if nxt == EMPTY_U32 {
                break;
            }

            let h_rep = hashes[rep];
            let d_rep = deg[rep];

            let mut has_candidate = false;
            let mut probe = nxt;
            while probe != EMPTY_U32 {
                let v = probe as usize;
                if hashes[v] == h_rep && deg[v] == d_rep {
                    has_candidate = true;
                    break;
                }
                probe = next[v];
            }

            if !has_candidate {
                cur = nxt;
                continue;
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                marker.fill(0);
                stamp = 1;
            }
            marker[rep] = stamp;
            let mut distinct_rep = 1u32;
            for &w in &row_idx[col_ptr[rep]..col_ptr[rep + 1]] {
                if marker[w] != stamp {
                    marker[w] = stamp;
                    distinct_rep += 1;
                }
            }
            let rep_has_dups = distinct_rep != d_rep + 1;

            let mut prev = rep;
            let mut v_cur = nxt;
            while v_cur != EMPTY_U32 {
                let v = v_cur as usize;
                let v_next = next[v];

                let mut matched = false;
                if hashes[v] == h_rep && deg[v] == d_rep && marker[v] == stamp && !rep_has_dups {
                    let mut all_in = true;
                    for &w in &row_idx[col_ptr[v]..col_ptr[v + 1]] {
                        if marker[w] != stamp {
                            all_in = false;
                            break;
                        }
                    }
                    matched = all_in;
                }

                if matched {
                    parent_rep[v] = rep as u32;
                    num_merged += 1;
                    next[prev] = v_next;
                } else {
                    prev = v;
                }
                v_cur = v_next;
            }

            cur = next[rep];
        }
    }

    let n_comp = n - num_merged;

    if min_ratio > 0.0 && (n as f64) < (n_comp as f64) * min_ratio {
        return None;
    }

    // Pass 4: Assign compressed IDs `0..n_comp`, weights `vwgt`, and expansion CSR.
    let mut orig_to_comp = vec![0usize; n];
    let mut orig_to_comp_u32 = vec![0u32; n];
    let mut rep_of_comp = Vec::with_capacity(n_comp);
    let mut vwgt = vec![0u32; n_comp];

    let mut next_cid = 0usize;
    for u in 0..n {
        let r = parent_rep[u] as usize;
        if r == u {
            orig_to_comp[u] = next_cid;
            orig_to_comp_u32[u] = next_cid as u32;
            rep_of_comp.push(u);
            vwgt[next_cid] = 1;
            next_cid += 1;
        } else {
            let cid = orig_to_comp[r];
            orig_to_comp[u] = cid;
            orig_to_comp_u32[u] = cid as u32;
            vwgt[cid] += 1;
        }
    }

    let mut comp_ptr = vec![0usize; n_comp + 1];
    for c in 0..n_comp {
        comp_ptr[c + 1] = comp_ptr[c] + vwgt[c] as usize;
    }
    let mut comp_cursor = comp_ptr[..n_comp].to_vec();
    let mut comp_members = vec![0usize; n];
    for u in 0..n {
        let c = orig_to_comp[u];
        let pos = comp_cursor[c];
        comp_members[pos] = u;
        comp_cursor[c] = pos + 1;
    }

    // Pass 5: Build compressed adjacency CSC scanning ONLY each supervertex's representative.
    if num_merged == 0 {
        let mut c_col_ptr = Vec::with_capacity(n + 1);
        c_col_ptr.push(0);
        let mut c_row_idx = Vec::with_capacity(row_idx.len());
        for u in 0..n {
            for &v in &row_idx[col_ptr[u]..col_ptr[u + 1]] {
                if v != u {
                    c_row_idx.push(v);
                }
            }
            c_col_ptr.push(c_row_idx.len());
        }
        return Some(CompressedGraph {
            n_orig: n,
            n_comp,
            col_ptr: c_col_ptr,
            row_idx: c_row_idx,
            vwgt,
            orig_to_comp,
            comp_ptr,
            comp_members,
        });
    }

    let mut c_col_ptr = vec![0usize; n_comp + 1];
    let ratio = (n as f64) / (n_comp as f64);
    let est_c_nnz = ((row_idx.len() as f64) / (ratio * ratio) * 1.25) as usize + n_comp;
    let mut c_row_idx = Vec::with_capacity(est_c_nnz.min(row_idx.len()));

    for c in 0..n_comp {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            marker[..n_comp].fill(0);
            stamp = 1;
        }
        marker[c] = stamp;

        let col_start = c_row_idx.len();
        let rep = rep_of_comp[c];
        for &v in &row_idx[col_ptr[rep]..col_ptr[rep + 1]] {
            let cv = orig_to_comp_u32[v] as usize;
            if marker[cv] != stamp {
                marker[cv] = stamp;
                c_row_idx.push(cv);
            }
        }
        c_row_idx[col_start..].sort_unstable();
        c_col_ptr[c + 1] = c_row_idx.len();
    }

    Some(CompressedGraph {
        n_orig: n,
        n_comp,
        col_ptr: c_col_ptr,
        row_idx: c_row_idx,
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

    fn build_conv_diff_2d(nx: usize, ny: usize) -> CscMatrix {
        let n = nx * ny;
        let mut t = TripletMatrix::with_capacity(n, n, 6 * n);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                t.push(u, u, 4.0);
                if x + 1 < nx {
                    t.push(u, u + 1, -0.5);
                    t.push(u + 1, u, -1.5);
                }
                if y + 1 < ny {
                    t.push(u, u + nx, -0.5);
                    t.push(u + nx, u, -1.5);
                }
            }
        }
        t.to_csc().unwrap()
    }

    fn build_highly_asymmetric_dag_ring(n: usize) -> CscMatrix {
        let mut t = TripletMatrix::with_capacity(n, n, 4 * n);
        for j in 0..n {
            t.push(j, j, 2.0);
            t.push((j + 1) % n, j, -1.0);
            t.push((j + 7) % n, j, 0.3);
            if j % 11 == 0 {
                t.push((j + 29) % n, j, -0.2);
            }
        }
        t.to_csc().unwrap()
    }

    fn naive_symbolic_nnz_l(n: usize, col_ptr: &[usize], row_idx: &[usize], perm: &[usize]) -> usize {
        let mut inv = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv[old_i] = new_i;
        }
        let mut upper = vec![Vec::new(); n];
        for old_c in 0..n {
            let c = inv[old_c];
            for &old_r in &row_idx[col_ptr[old_c]..col_ptr[old_c + 1]] {
                let r = inv[old_r];
                if r < c {
                    upper[c].push(r);
                }
            }
        }
        let mut parent = vec![usize::MAX; n];
        let mut ancestor = vec![usize::MAX; n];
        for k in 0..n {
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && r != k {
                    let nxt = ancestor[r];
                    ancestor[r] = k;
                    if nxt == usize::MAX {
                        parent[r] = k;
                        break;
                    }
                    r = nxt;
                }
            }
        }
        let mut mark = vec![usize::MAX; n];
        let mut nnz_l = n;
        for k in 0..n {
            mark[k] = k;
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && mark[r] != k {
                    mark[r] = k;
                    nnz_l += 1;
                    r = parent[r];
                }
            }
        }
        nnz_l
    }

    #[test]
    fn test_sym_pattern_fast_matches_reference_builder() {
        // Symmetric pattern (hits the cursor-sweep fast path), asymmetric pattern, and a
        // non-identity MC64-style row permutation must all match `CscMatrix` reference builders.
        let sym = build_conv_diff_2d(18, 18);
        let asym = build_highly_asymmetric_dag_ring(300);
        for mat in [&sym, &asym] {
            let (cp, ri, off) = build_sym_pattern_fast(mat, None);
            let (rcp, rri) = mat.build_aat_pattern();
            assert_eq!((&cp, &ri), (&rcp, &rri));
            let expect_off = (0..mat.n_cols)
                .map(|j| {
                    mat.row_idx[mat.col_ptr[j]..mat.col_ptr[j + 1]]
                        .iter()
                        .filter(|&&r| r != j)
                        .count()
                })
                .sum::<usize>();
            assert_eq!(off, expect_off);

            let n = mat.n_cols;
            let r2c: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
            // 7 is coprime with both 324 and 300, so `r2c` is a bijection.
            let (cp2, ri2, _) = build_sym_pattern_fast(mat, Some(&r2c));
            let (rcp2, rri2) = mat.build_permuted_aat_pattern(&r2c);
            assert_eq!((&cp2, &ri2), (&rcp2, &rri2));
        }
    }

    #[test]
    fn test_gnp_fill_estimator_matches_naive_exactly() {
        let mat = build_conv_diff_2d(20, 20);
        let (sp, sr) = mat.build_aat_pattern();
        let n = mat.n_cols;

        for strategy in [
            OrderingStrategy::Natural,
            OrderingStrategy::Colamd,
            OrderingStrategy::AmdAat,
            OrderingStrategy::NestedDissection,
        ] {
            let res = compute_ordering(&mat, strategy, 2);
            let fast = estimate_sym_fill_nnz(n, &sp, &sr, &res.perm_c);
            let exact = naive_symbolic_nnz_l(n, &sp, &sr, &res.perm_c);
            assert_eq!(fast, exact, "GNP fill mismatch for strategy {strategy:?}");
        }
    }

    #[test]
    fn test_all_strategies_valid_bijection_and_auto_dispatch() {
        let grid = build_conv_diff_2d(25, 25);
        for strategy in [
            OrderingStrategy::Auto,
            OrderingStrategy::Colamd,
            OrderingStrategy::AmdAat,
            OrderingStrategy::NestedDissection,
            OrderingStrategy::Natural,
        ] {
            let res = compute_ordering(&grid, strategy, 2);
            assert_eq!(res.perm_c.len(), grid.n_cols);
            assert_eq!(res.inv_perm_c.len(), grid.n_cols);
            assert_ne!(res.strategy_used, OrderingStrategy::Auto);
            for (new_i, &old_i) in res.perm_c.iter().enumerate() {
                assert_eq!(res.inv_perm_c[old_i], new_i);
            }
        }

        // Highly asymmetric matrix -> Auto selects COLAMD.
        let asym = build_highly_asymmetric_dag_ring(400);
        let res_asym = compute_ordering(&asym, OrderingStrategy::Auto, 2);
        assert_eq!(res_asym.strategy_used, OrderingStrategy::Colamd);

        // Symmetric-like 25x25 grid -> Auto selects AmdAat (n = 625 < 4000).
        let res_grid = compute_ordering(&grid, OrderingStrategy::Auto, 2);
        assert_eq!(res_grid.strategy_used, OrderingStrategy::AmdAat);
    }

    #[test]
    fn test_ordering_with_matching_permutation() {
        // Shifted permutation matrix + grid coupling (zero diagonal before matching).
        let base = build_conv_diff_2d(16, 16);
        let n = base.n_cols;
        let shift = 5;
        let perm_r: Vec<usize> = (0..n).map(|i| (i + shift) % n).collect();
        let id: Vec<usize> = (0..n).collect();
        let shifted = base.permute(&perm_r, &id).unwrap();
        // row_to_col maps old row in `shifted` back to original row in `base` so matched diagonal is restored.
        let mut row_to_col = vec![0usize; n];
        for (new_r, &old_r) in perm_r.iter().enumerate() {
            row_to_col[new_r] = old_r;
        }
        let res = compute_ordering_with_matching(
            &shifted,
            Some(&row_to_col),
            OrderingStrategy::AmdAat,
            1,
        );
        assert_eq!(res.perm_c.len(), n);
        assert_eq!(res.strategy_used, OrderingStrategy::AmdAat);
    }

    #[test]
    fn test_large_grid_auto_selects_nested_dissection() {
        // 20x20x20 3D 7-point convection-diffusion grid (n = 8000, avg_deg ~ 5.7, high fill):
        // Auto detects high fill under AMD and selects NestedDissection.
        let (nx, ny, nz) = (20usize, 20usize, 20usize);
        let n = nx * ny * nz;
        let mut t = TripletMatrix::with_capacity(n, n, 7 * n);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = (z * ny + y) * nx + x;
                    t.push(u, u, 6.0);
                    if x + 1 < nx {
                        t.push(u, u + 1, -0.5);
                        t.push(u + 1, u, -1.5);
                    }
                    if y + 1 < ny {
                        t.push(u, u + nx, -0.5);
                        t.push(u + nx, u, -1.5);
                    }
                    if z + 1 < nz {
                        t.push(u, u + nx * ny, -0.5);
                        t.push(u + nx * ny, u, -1.5);
                    }
                }
            }
        }
        let grid3d = t.to_csc().unwrap();
        let res = compute_ordering(&grid3d, OrderingStrategy::Auto, 4);
        assert_eq!(res.strategy_used, OrderingStrategy::NestedDissection);
        assert_eq!(res.perm_c.len(), n);
    }

    #[test]
    fn sym_cost_matches_naive() {
        // Verify exact column counts, squared work, and max_col against dense symbolic Cholesky
        // on small randomized graphs and permutations.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for &n in &[1usize, 2, 8, 25, 48] {
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
            for i in 0..n {
                for j in (i + 1)..n {
                    if (next_u64() % 100) < 18 {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
            }
            let mut col_ptr = Vec::with_capacity(n + 1);
            let mut row_idx = Vec::new();
            col_ptr.push(0);
            for nbrs in &mut adj {
                nbrs.sort_unstable();
                nbrs.dedup();
                row_idx.extend_from_slice(nbrs);
                col_ptr.push(row_idx.len());
            }

            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }

            // Naive dense symbolic Cholesky on P^T G P.
            let mut mat = vec![vec![false; n]; n];
            for new_c in 0..n {
                mat[new_c][new_c] = true;
                let old_c = perm[new_c];
                for &old_r in &row_idx[col_ptr[old_c]..col_ptr[old_c + 1]] {
                    let new_r = perm.iter().position(|&x| x == old_r).unwrap();
                    mat[new_r][new_c] = true;
                    mat[new_c][new_r] = true;
                }
            }
            for k in 0..n {
                let lower: Vec<usize> = ((k + 1)..n).filter(|&r| mat[r][k]).collect();
                for &i in &lower {
                    for &j in &lower {
                        mat[i][j] = true;
                    }
                }
            }
            let mut exp_nnz = 0usize;
            let mut exp_work = 0u128;
            let mut exp_max = 0usize;
            for c in 0..n {
                let cnt = (c..n).filter(|&r| mat[r][c]).count();
                exp_nnz += cnt;
                exp_work += (cnt as u128) * (cnt as u128);
                if cnt > exp_max {
                    exp_max = cnt;
                }
            }

            let got = estimate_sym_cost(n, &col_ptr, &row_idx, &perm);
            assert_eq!(got.nnz_l, exp_nnz, "nnz_l mismatch for n={n}");
            assert_eq!(got.work, exp_work, "work mismatch for n={n}");
            assert_eq!(got.max_col, exp_max, "max_col mismatch for n={n}");
        }
    }

    #[test]
    fn auto_matched_hub_and_mesh() {
        // 1. Explicit strategies are always honored.
        let grid = build_conv_diff_2d(20, 20);
        for strat in [
            OrderingStrategy::Natural,
            OrderingStrategy::Colamd,
            OrderingStrategy::AmdAat,
            OrderingStrategy::NestedDissection,
        ] {
            let res = compute_ordering(&grid, strat, 2);
            assert_eq!(res.strategy_used, strat);
            assert_eq!(res.perm_c.len(), grid.n_cols);
        }

        // 2. Hub-bearing sparse circuit-like graph (n=8200, avg_deg_a ~ 7.5 < 8.5,
        //    avg_deg_sym > 8.0 via asymmetric edges, huge hubs, compact AMD fill) selects
        //    AmdAat under Auto and produces a valid bijection.
        let n = 8200usize;
        let mut t = TripletMatrix::with_capacity(n, n, 8 * n);
        for i in 0..n {
            t.push(i, i, 10.0);
            // Local chain + asymmetric edges so avg_deg_a ~ 7.2 while avg_deg_sym ~ 9.2
            for d in 1..=3 {
                if i + d < n {
                    t.push(i, i + d, -0.2);
                    if d <= 2 {
                        t.push(i + d, i, -0.3);
                    }
                }
            }
            if i + 5 < n {
                t.push(i, i + 5, -0.1);
            }
            // Global power/ground hub rows/cols (degree ~ 800)
            if i % 10 == 0 && i > 1 {
                t.push(0, i, 0.05);
                t.push(i, 1, 0.05);
            }
        }
        let hub_mat = t.to_csc().unwrap();
        let id_match: Vec<usize> = (0..n).collect();
        let res = compute_ordering_with_matching(&hub_mat, Some(&id_match), OrderingStrategy::Auto, 2);
        assert_eq!(res.strategy_used, OrderingStrategy::AmdAat);
        let mut seen = vec![false; n];
        for &p in &res.perm_c {
            assert!(!seen[p], "duplicate in perm_c");
            seen[p] = true;
        }
    }
}
