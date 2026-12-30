//! Fill-reducing unsymmetric matrix orderings (`COLAMD`, `AMD` on `A + A^T`, parallel
//! Multilevel Nested Dissection on `A + A^T`, `Natural`, and `Auto`), BTF decomposition,
//! exact identical-adjacency graph compression, and fast `O(nnz * alpha(n))` fill estimation.

pub mod amd_aat;
pub mod btf;
pub mod colamd;
pub(crate) mod equations;
mod grid;
pub mod nd_aat;
mod prefix;
mod repair;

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
    compute_ordering_for_analysis(
        csc,
        row_to_col,
        strategy,
        num_threads,
        None,
        None,
        &mut None,
    )
}

/// Preserve an exact fill probe if it supplied the selected permutation.
/// Callers may finish the symbolic analysis directly from the same graph.
pub(crate) fn compute_ordering_for_analysis(
    csc: &CscMatrix,
    row_to_col: Option<&[usize]>,
    strategy: OrderingStrategy,
    num_threads: usize,
    equation_groups: Option<&[usize]>,
    pool: Option<&crate::parallel::DagPool>,
    envelope: &mut Option<crate::symbolic::SymbolicEnvelope>,
) -> OrderingResult {
    *envelope = None;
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

    if matches!(
        strategy,
        OrderingStrategy::Auto | OrderingStrategy::NestedDissection
    ) && row_to_col.is_none_or(|m| m.iter().enumerate().all(|(i, &r)| i == r))
        && let Some(perm_c) = grid::dissection(csc)
    {
        return OrderingResult {
            inv_perm_c: invert_and_validate_perm(n, &perm_c),
            perm_c,
            strategy_used: OrderingStrategy::NestedDissection,
        };
    }

    let (perm_c, strategy_used) = match strategy {
        OrderingStrategy::Natural => ((0..n).collect(), OrderingStrategy::Natural),
        OrderingStrategy::Colamd => (colamd::compute_colamd_csc(csc), OrderingStrategy::Colamd),
        OrderingStrategy::AmdAat => {
            let (sym_ptr, sym_row, _) = build_sym_pattern_fast(csc, row_to_col);
            (
                run_amd_compressed(n, &sym_ptr, &sym_row),
                OrderingStrategy::AmdAat,
            )
        }
        OrderingStrategy::NestedDissection => {
            let (sym_ptr, sym_row, _) = build_sym_pattern_fast(csc, row_to_col);
            (
                run_nd_compressed(n, &sym_ptr, &sym_row, num_threads),
                OrderingStrategy::NestedDissection,
            )
        }
        OrderingStrategy::Auto => {
            // These bounds select the mesh branch below even including
            // the diagonal, and rule out the high-degree prefix. Its ND
            // and elimination-tree builders ignore self edges. Exact
            // twins can compare the original closed columns directly.
            let borrow = pool.is_some()
                && equation_groups.is_none()
                && n >= 8000
                && (9.0..=129.).contains(&(csc.nnz() as f64 / n as f64))
                && csc.col_ptr.windows(2).all(|p| p[1] - p[0] <= n / 8);
            let pattern = symmetric_pattern(csc, row_to_col, borrow);
            let (sym_ptr, sym_row, off_diag_a, diag) = match &pattern {
                SymmetricPattern::Open(cp, ri, off) => (cp, ri, *off, 0),
                SymmetricPattern::Closed(a) => (&a.col_ptr, &a.row_idx, a.nnz() - n, 1),
            };
            let nnz_sym = sym_row.len() - diag * n;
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
                let d = sym_ptr[j + 1] - sym_ptr[j] - diag;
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

            let prefix_choice =
                if n >= 32_768 && max_deg_sym >= 128 && (2.5..8.).contains(&avg_deg_sym) {
                    // A partial rail leaves many small local components.
                    // A nearly universal vertex also participates in every
                    // clique, making the higher limit less useful there.
                    let cap = if (n / 8..n - n / 8).contains(&max_deg_sym) {
                        12
                    } else {
                        6
                    };
                    Some((cap, OrderingStrategy::AmdAat))
                } else if n >= 32_768 && max_deg_sym >= n / 8 && (8.0..=16.).contains(&avg_deg_sym)
                {
                    Some((8, OrderingStrategy::NestedDissection))
                } else {
                    None
                };

            if use_colamd_direct {
                (colamd::compute_colamd_csc(csc), OrderingStrategy::Colamd)
            } else if let Some((limit, method)) = prefix_choice
                && let Some((p, plan)) = prefix::try_order(
                    sym_ptr,
                    sym_row,
                    limit,
                    num_threads,
                    method,
                    pattern_sym,
                    pool,
                )
            {
                *envelope = Some(plan);
                (p, method)
            } else if (n >= 8_000
                && (8.0..=128.0).contains(&avg_deg_sym)
                && !(is_hub_irregular && avg_deg_sym <= 12.0))
                || (n >= 4_000
                    && equation_groups.is_some()
                    && (18.0..=128.0).contains(&avg_deg_sym))
                || (n >= 8_000 && (3.5..8.0).contains(&avg_deg_sym) && is_regular_mesh)
            {
                // Large 2D/3D CFD, TCAD, chemical, electromagnetics, and structural meshes:
                // parallel Multilevel Nested Dissection minimizes fill and maximizes top-level
                // supernode parallelism. Regular low-degree stencils (e.g. 5-point/7-point
                // tmt_unsym, chem_master1) have no identical twins and skip graph compression.
                let equations =
                    equation_groups.and_then(|labels| equations::graph(sym_ptr, sym_row, labels));
                let exact = equations.is_none();
                let graph = equations.or_else(|| {
                    (max_deg_sym > 8)
                        .then(|| {
                            compress_graph_inner(
                                n,
                                sym_ptr,
                                sym_row,
                                COMPRESS_MIN_RATIO_ND,
                                pool,
                                diag != 0,
                            )
                        })
                        .flatten()
                });
                if let Some(cg) = graph {
                    // Probe AMD on a small low-degree quotient. A broad
                    // separator can still make a 3D mesh expensive even
                    // when the mean degree resembles a planar circuit.
                    let amd = (cg.n_comp <= 24_000
                        && 2 * cg.n_comp <= n
                        && cg.row_idx.len() <= 7 * cg.n_comp)
                        .then(|| amd_aat::compute_amd(cg.n_comp, &cg.col_ptr, &cg.row_idx))
                        .filter(|p| {
                            let cost = estimate_sym_cost(cg.n_comp, &cg.col_ptr, &cg.row_idx, p);
                            cost.max_col.saturating_mul(cost.max_col)
                                <= (if equation_groups.is_some() { 24 } else { 16 }) * cg.n_comp
                        });
                    let (order, method) = if let Some(p) = amd {
                        (p, OrderingStrategy::AmdAat)
                    } else {
                        let p = nd_aat::weighted_nd(
                            cg.n_comp,
                            &cg.col_ptr,
                            &cg.row_idx,
                            &cg.vwgt,
                            num_threads,
                        );
                        (p, OrderingStrategy::NestedDissection)
                    };
                    let perm = cg.expand_perm(&order);
                    if pool.is_some() {
                        // Equation groups need not be structural twins.
                        *envelope = Some(if exact {
                            crate::symbolic::SymbolicEnvelope::from_twins(
                                &cg,
                                &order,
                                &perm,
                                pattern_sym,
                            )
                        } else {
                            crate::symbolic::SymbolicEnvelope::from_graph(
                                sym_ptr,
                                sym_row,
                                &perm,
                                pattern_sym,
                            )
                        });
                    }
                    (perm, method)
                } else if n >= 32768
                    && max_deg_sym >= 128
                    && pattern_sym < 2. / 3.
                    && (8.0..=24.).contains(&avg_deg_sym)
                    && let Some((p, plan)) = prefix::try_order(
                        sym_ptr,
                        sym_row,
                        32,
                        num_threads,
                        OrderingStrategy::NestedDissection,
                        pattern_sym,
                        pool,
                    )
                {
                    *envelope = Some(plan);
                    (p, OrderingStrategy::NestedDissection)
                } else {
                    let perm =
                        nd_aat::compute_nested_dissection_par(n, sym_ptr, sym_row, num_threads);
                    if pool.is_some() {
                        *envelope = Some(crate::symbolic::SymbolicEnvelope::from_graph(
                            sym_ptr,
                            sym_row,
                            &perm,
                            pattern_sym,
                        ));
                    }
                    (perm, OrderingStrategy::NestedDissection)
                }
            } else if ((4_000..8_000).contains(&n) && (18.0..=128.0).contains(&avg_deg_sym))
                || (n >= 8_000
                    && ((2.5..8.0).contains(&avg_deg_sym)
                        || (is_hub_irregular && (8.0..=12.0).contains(&avg_deg_sym))))
            {
                // Medium, high-degree graphs can have wide separators
                // with expensive sibling joins. Compare symbolic fill and
                // work before committing to nested dissection.
                // Irregular / hub-bearing large sparse graphs (circuits/power/chem networks like
                // dc1, trans4, scircuit, bayer01, hvdc1, circuit_4, rajat29): probe fast AMD first;
                // keep AMD whenever storage and work stay compact (`nnz_l <= 40 * n` and
                // `work <= 5e10`), avoiding expensive ND on hub graphs while escalating to ND if
                // fill or elimination work explodes.
                let perm_amd = run_amd_compressed(n, sym_ptr, sym_row);
                let amd = crate::symbolic::SymbolicEnvelope::from_graph(
                    sym_ptr,
                    sym_row,
                    &perm_amd,
                    pattern_sym,
                );
                let cost_amd = amd.cost();
                if cost_amd.nnz_l <= 40 * n && cost_amd.work <= 50_000_000_000 {
                    *envelope = Some(amd);
                    (perm_amd, OrderingStrategy::AmdAat)
                } else {
                    let perm_nd = run_nd_compressed(n, sym_ptr, sym_row, num_threads);
                    let nd = crate::symbolic::SymbolicEnvelope::from_graph(
                        sym_ptr,
                        sym_row,
                        &perm_nd,
                        pattern_sym,
                    );
                    let cost_nd = nd.cost();
                    if (cost_nd.nnz_l <= cost_amd.nnz_l && cost_nd.work <= cost_amd.work)
                        || cost_nd.work.saturating_mul(10) < cost_amd.work.saturating_mul(8)
                    {
                        *envelope = Some(nd);
                        (perm_nd, OrderingStrategy::NestedDissection)
                    } else {
                        *envelope = Some(amd);
                        (perm_amd, OrderingStrategy::AmdAat)
                    }
                }
            } else if (256..4_000).contains(&n) && pattern_sym < 0.75 && avg_deg_sym < 16.0 {
                // Medium sparse transition band: fast dual-probe comparing AMD-on-(A+A^T) vs
                // COLAMD using exact O(nnz * alpha(n)) symbolic fill count.
                let perm_amd = run_amd_compressed(n, sym_ptr, sym_row);
                let perm_col = colamd::compute_colamd_csc(csc);
                let fill_amd = estimate_sym_fill_nnz(n, sym_ptr, sym_row, &perm_amd);
                let fill_col = estimate_sym_fill_nnz(n, sym_ptr, sym_row, &perm_col);
                if fill_col * 100 < fill_amd * 98 {
                    (perm_col, OrderingStrategy::Colamd)
                } else {
                    (perm_amd, OrderingStrategy::AmdAat)
                }
            } else {
                // Small/medium symmetric-like, very sparse tree-like, or ultra-dense graphs.
                (
                    run_amd_compressed(n, sym_ptr, sym_row),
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

enum SymmetricPattern<'a> {
    /// A sorted, full closed neighborhood per column, including the diagonal.
    Closed(&'a CscMatrix),
    /// An off-diagonal symmetric pattern and the off-diagonal nnz of P_m A.
    Open(Vec<usize>, Vec<usize>, usize),
}

// At step j, every preceding column has consumed its matching entries in
// the upper half of column j. The next entry must be diagonal or below.
// Only the lower half needs to advance the other columns' cursors.
fn try_symmetric_identity_pattern(csc: &CscMatrix, borrow: bool) -> Option<SymmetricPattern<'_>> {
    let n = csc.n_cols;
    let (ptr, row) = (&csc.col_ptr, &csc.row_idx);
    let mut next = ptr[..n].to_vec();
    let mut diagonal = 0;
    for j in 0..n {
        let p = next[j];
        let end = ptr[j + 1];
        if p < end && row[p] < j {
            return None;
        }
        let present = usize::from(p < end && row[p] == j);
        diagonal += present;
        for &i in &row[p + present..end] {
            let at = next[i];
            if at >= ptr[i + 1] || row[at] != j {
                return None;
            }
            next[i] = at + 1;
        }
    }
    if borrow && diagonal == n {
        return Some(SymmetricPattern::Closed(csc));
    }
    let off = row.len() - diagonal;
    let mut cp = Vec::with_capacity(n + 1);
    let mut ri = Vec::with_capacity(off);
    cp.push(0);
    for j in 0..n {
        let p = next[j];
        let start = p + usize::from(p < ptr[j + 1] && row[p] == j);
        ri.extend_from_slice(&row[ptr[j]..p]);
        ri.extend_from_slice(&row[start..ptr[j + 1]]);
        cp.push(ri.len());
    }
    Some(SymmetricPattern::Open(cp, ri, off))
}

/// Build the sorted, deduplicated adjacency of `P_m A + (P_m A)^T`
/// without diagonals in O(n + nnz). Also return the off-diagonal
/// entry count of `P_m A` before symmetrization.
pub(crate) fn build_sym_pattern_fast(
    csc: &CscMatrix,
    row_to_col: Option<&[usize]>,
) -> (Vec<usize>, Vec<usize>, usize) {
    let SymmetricPattern::Open(cp, ri, off) = symmetric_pattern(csc, row_to_col, false) else {
        unreachable!()
    };
    (cp, ri, off)
}

fn symmetric_pattern<'a>(
    csc: &'a CscMatrix,
    row_to_col: Option<&[usize]>,
    borrow: bool,
) -> SymmetricPattern<'a> {
    let n = csc.n_cols;
    if n == 0 {
        return SymmetricPattern::Open(vec![0], Vec::new(), 0);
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
        if let Some(res) = try_symmetric_identity_pattern(csc, borrow) {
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
        return SymmetricPattern::Open(sym_ptr, sym_row, off_diag_a);
    }

    // Non-identity `P_m`: two linear u32 bucket transposes produce both `B_T` and `B`
    // strictly sorted per column in O(n + nnz) with zero sorting, then linear-merge.
    let r2c = row_to_col.expect("checked above");
    if let Some((cp, ri, off)) = repair::matched(csc, r2c) {
        return SymmetricPattern::Open(cp, ri, off);
    }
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

    SymmetricPattern::Open(sym_ptr, sym_row, off_diag_a)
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
        let c_perm =
            nd_aat::weighted_nd(cg.n_comp, &cg.col_ptr, &cg.row_idx, &cg.vwgt, num_threads);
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
    assert_eq!(perm.len(), n);
    crate::symbolic::SymbolicEnvelope::from_graph(sym_col_ptr, sym_row_idx, perm, 1.).cost()
}

// =============================================================================
// Exact Closed-Neighborhood Graph Compression (O(n + nnz))
// =============================================================================

// A commutative fingerprint of a closed neighborhood. Squaring spreads
// consecutive vertex IDs without making equality depend on adjacency order.
#[inline]
fn twin_key(u: usize) -> u64 {
    let v = u as u64;
    v.wrapping_mul(v.wrapping_add(1))
}

// The graph built from a matched CSC is simple, loop-free, and sorted.
// Preserve the public helper's arbitrary-order input by normalizing only
// when needed. A loop represents the vertex already included in N[u].
fn canonical_twin_pattern(
    n: usize,
    ptr: &[usize],
    idx: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    if (0..n).all(|u| {
        let ns = &idx[ptr[u]..ptr[u + 1]];
        ns.windows(2).all(|w| w[0] < w[1]) && !ns.contains(&u)
    }) {
        return None;
    }
    let mut cp = Vec::with_capacity(n + 1);
    let mut row = Vec::with_capacity(idx.len());
    cp.push(0);
    for u in 0..n {
        let start = row.len();
        row.extend(idx[ptr[u]..ptr[u + 1]].iter().copied().filter(|&v| v != u));
        row[start..].sort_unstable();
        let mut end = start;
        for i in start..row.len() {
            if end == start || row[end - 1] != row[i] {
                row[end] = row[i];
                end += 1;
            }
        }
        row.truncate(end);
        cp.push(end);
    }
    Some((cp, row))
}

fn fill_chunks<T: Send>(
    pool: Option<&crate::parallel::DagPool>,
    dst: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if let Some(p) = pool.filter(|p| p.num_threads() > 1 && dst.len() > chunk) {
        crate::parallel::for_chunks_mut(p, dst, chunk, f);
    } else {
        f(0, dst);
    }
}

// Equal closed neighborhoods imply adjacency. All members see the
// smallest representative, so each choice is independent of every other
// one. The fingerprint is only a filter. In the sorted columns, skipping
// each other's ID leaves three spans that must be identical.
fn twin_representatives<const CLOSED: bool>(
    n: usize,
    ptr: &[usize],
    row: &[usize],
    pool: Option<&crate::parallel::DagPool>,
) -> Vec<usize> {
    let neighbors = |u: usize| &row[ptr[u]..ptr[u + 1]];
    let mut hash = vec![0u64; n];
    fill_chunks(pool, &mut hash, 8192, |off, chunk| {
        for (i, key) in chunk.iter_mut().enumerate() {
            let u = off + i;
            *key = neighbors(u)
                .iter()
                .fold(if CLOSED { 0 } else { twin_key(u) }, |h, &v| {
                    h.wrapping_add(twin_key(v))
                });
        }
    });
    let mut rep = vec![0usize; n];
    fill_chunks(pool, &mut rep, 4096, |off, chunk| {
        for (i, r) in chunk.iter_mut().enumerate() {
            let u = off + i;
            let ns = neighbors(u);
            *r = u;
            for (p, &v) in ns.iter().enumerate() {
                if v >= u {
                    break;
                }
                if hash[v] != hash[u] {
                    continue;
                }
                let other = neighbors(v);
                if CLOSED {
                    if ns == other {
                        *r = v;
                        break;
                    }
                    continue;
                }
                if ns.len() != other.len() || ns[..p] != other[..p] {
                    continue;
                }
                let q = if other[p] == u {
                    p
                } else {
                    p + other[p..].partition_point(|&w| w < u)
                };
                if other.get(q) == Some(&u)
                    && ns[p + 1..q + 1] == other[p..q]
                    && ns[q + 1..] == other[q + 1..]
                {
                    *r = v;
                    break;
                }
            }
        }
    });
    rep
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
    compress_graph_inner(n, col_ptr, row_idx, 0.0, None, false)
        .expect("min_ratio=0.0 always returns Some")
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
    compress_graph_inner(n, col_ptr, row_idx, min_ratio, None, false)
}

fn compress_graph_inner(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
    pool: Option<&crate::parallel::DagPool>,
    closed: bool,
) -> Option<CompressedGraph> {
    assert!(
        col_ptr.len() >= n + 1,
        "compress_graph: col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );

    if n == 0 {
        if min_ratio > 1.0 {
            return None;
        }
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

    let normalized = if !closed && pool.is_none() {
        canonical_twin_pattern(n, col_ptr, row_idx)
    } else {
        None
    };
    let (col_ptr, row_idx) = normalized.as_ref().map_or((col_ptr, row_idx), |(cp, ri)| {
        (cp.as_slice(), ri.as_slice())
    });
    let parent_rep = if closed {
        twin_representatives::<true>(n, col_ptr, row_idx, pool)
    } else {
        twin_representatives::<false>(n, col_ptr, row_idx, pool)
    };
    let num_merged = parent_rep
        .iter()
        .enumerate()
        .filter(|&(u, &r)| u != r)
        .count();
    let n_comp = n - num_merged;

    if min_ratio > 0.0 && (n as f64) < (n_comp as f64) * min_ratio {
        return None;
    }

    // Assign compressed IDs `0..n_comp`, weights `vwgt`, and expansion CSR.
    let mut orig_to_comp = vec![0usize; n];
    let mut orig_to_comp_u32 = vec![EMPTY_U32; n];
    let mut rep_of_comp = Vec::with_capacity(n_comp);
    let mut vwgt = vec![0u32; n_comp];

    let mut next_cid = 0usize;
    for u in 0..n {
        let r = parent_rep[u];
        if r == u {
            orig_to_comp[u] = next_cid;
            orig_to_comp_u32[u] = next_cid as u32;
            rep_of_comp.push(u);
            vwgt[next_cid] = 1;
            next_cid += 1;
        } else {
            let cid = orig_to_comp[r];
            orig_to_comp[u] = cid;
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

    // Each edge of a full symmetric graph between two twin classes is
    // complete bipartite. Keep the two smallest representatives. Their
    // original order agrees with class order, so no sort or deduplication
    // pass is needed. Only representatives have a valid compressed ID.
    let mut c_col_ptr = vec![0usize; n_comp + 1];
    let candidates = |c: usize| {
        let u = rep_of_comp[c];
        let ids = &orig_to_comp_u32;
        row_idx[col_ptr[u]..col_ptr[u + 1]]
            .iter()
            .filter_map(move |&v| {
                let id = ids[v];
                (id != EMPTY_U32 && id as usize != c).then_some(id as usize)
            })
    };
    fill_chunks(pool, &mut c_col_ptr[1..], 4096, |off, counts| {
        for (i, count) in counts.iter_mut().enumerate() {
            *count = candidates(off + i).count();
        }
    });
    for c in 0..n_comp {
        c_col_ptr[c + 1] += c_col_ptr[c];
    }
    let mut c_row_idx = vec![0usize; c_col_ptr[n_comp]];
    let mut rest = c_row_idx.as_mut_slice();
    let mut pieces = Vec::new();
    const CHUNK: usize = 4096;
    for start in (0..n_comp).step_by(CHUNK) {
        let end = (start + CHUNK).min(n_comp);
        let len = c_col_ptr[end] - c_col_ptr[start];
        let (part, tail) = rest.split_at_mut(len);
        pieces.push((start, end, part));
        rest = tail;
    }
    fill_chunks(pool, &mut pieces, 1, |_, pieces| {
        for (first, end, dst) in pieces {
            let mut k = 0;
            for c in *first..*end {
                for v in candidates(c) {
                    dst[k] = v;
                    k += 1;
                }
            }
            assert_eq!(k, dst.len());
        }
    });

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

    #[test]
    fn cursor_sweep_checks_both_orientations_and_every_diagonal() {
        // Every possible three-column pattern, including empty rows,
        // missing diagonals and unmatched entries on either side.
        for mask in 0..512 {
            let present = |i: usize, j: usize| mask & (1 << (3 * i + j)) != 0;
            let mut t = TripletMatrix::new(3, 3);
            let mut symmetric = true;
            for j in 0..3 {
                for i in 0..3 {
                    if present(i, j) {
                        t.push(i, j, 1.);
                    }
                    symmetric &= present(i, j) == present(j, i);
                }
            }
            let a = t.to_csc().unwrap();
            let borrowed = try_symmetric_identity_pattern(&a, true);
            assert_eq!(borrowed.is_some(), symmetric, "mask={mask}");
            assert_eq!(
                matches!(borrowed, Some(SymmetricPattern::Closed(_))),
                symmetric && (0..3).all(|j| present(j, j))
            );
            let (ptr, row, off) = build_sym_pattern_fast(&a, None);
            assert_eq!(off, a.nnz() - (0..3).filter(|&j| present(j, j)).count());
            for j in 0..3 {
                let expected: Vec<_> = (0..3)
                    .filter(|&i| i != j && (present(i, j) || present(j, i)))
                    .collect();
                assert_eq!(&row[ptr[j]..ptr[j + 1]], &expected);
            }
        }
    }

    #[test]
    fn parallel_twins_and_their_quotient_are_exact_on_interleaved_classes() {
        // Three copies of a cycle in interleaved-ID classes. Every
        // adjacent pair of classes induces a complete bipartite graph.
        let groups = 8193;
        let n = groups * 3;
        let mut ptr = vec![0];
        let mut row = Vec::new();
        for u in 0..n {
            let c = u % groups;
            let start = row.len();
            for offset in [groups - 1, 0, 1] {
                for lane in 0..3 {
                    let v = (c + offset) % groups + lane * groups;
                    if v != u {
                        row.push(v);
                    }
                }
            }
            row[start..].sort_unstable();
            ptr.push(row.len());
        }
        let pool = crate::parallel::DagPool::new(2);
        let x = compress_graph_inner(n, &ptr, &row, 1.05, Some(&pool), false).unwrap();
        let serial = compress_graph(n, &ptr, &row);
        let mut closed = Vec::new();
        let mut cp = vec![0];
        for u in 0..n {
            let first = closed.len();
            closed.extend_from_slice(&row[ptr[u]..ptr[u + 1]]);
            closed.push(u);
            closed[first..].sort_unstable();
            cp.push(closed.len());
        }
        let direct = compress_graph_inner(n, &cp, &closed, 1.05, Some(&pool), true).unwrap();
        let alone = compress_graph_inner(n, &cp, &closed, 1.05, None, true).unwrap();
        assert_eq!(alone.orig_to_comp, serial.orig_to_comp);
        assert_eq!(alone.col_ptr, serial.col_ptr);
        assert_eq!(alone.row_idx, serial.row_idx);
        assert_eq!(direct.orig_to_comp, serial.orig_to_comp);
        assert_eq!(direct.col_ptr, serial.col_ptr);
        assert_eq!(direct.row_idx, serial.row_idx);
        assert_eq!(x.n_comp, groups);
        assert_eq!(x.orig_to_comp, serial.orig_to_comp);
        assert_eq!(x.col_ptr, serial.col_ptr);
        assert_eq!(x.row_idx, serial.row_idx);
        for c in 0..groups {
            assert_eq!(x.members(c), [c, c + groups, c + 2 * groups]);
            let mut expected = [(c + 1) % groups, (c + groups - 1) % groups];
            expected.sort_unstable();
            assert_eq!(&x.row_idx[x.col_ptr[c]..x.col_ptr[c + 1]], &expected);
        }
    }

    #[test]
    fn exact_twins_resist_fingerprint_collisions_and_unsorted_columns() {
        // key(0)+key(6) == key(3)+key(5). Adjacent vertices 1 and 2
        // have the same degree and fingerprint, but are not twins.
        assert_eq!(twin_key(0) + twin_key(6), twin_key(3) + twin_key(5));
        let ptr = [0, 1, 4, 7, 8, 8, 9, 10];
        let adj = [1, 0, 2, 6, 1, 3, 5, 2, 2, 1];
        let g = compress_graph(7, &ptr, &adj);
        assert_ne!(g.orig_to_comp[1], g.orig_to_comp[2]);
        // The first two vertices share a closed neighborhood despite
        // a self loop and a different order of the adjacent vertices.
        let ptr = [0, 4, 7, 9, 11];
        let adj = [0, 3, 1, 2, 0, 2, 3, 1, 0, 0, 1];
        let g = compress_graph(4, &ptr, &adj);
        assert_eq!(g.members(0), &[0, 1]);
        assert_eq!(g.n_comp, 3);
        assert_eq!(g.row_idx, [1, 2, 0, 0]);
        assert!(try_compress_graph(4, &ptr, &adj, 1.34).is_none());
    }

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
