//! Fundamental supernode detection, relaxed supernode amalgamation, front row/col structure
//! construction, precomputed child-to-parent [`AssemblyMap`], and [`SymbolicLu`].

use crate::symbolic::etree::{NO_PARENT, lu_front_flops};

/// Supernode assembly tree over postordered columns `0..n`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupernodeTree {
    pub num_supernodes: usize,
    /// Length `num_supernodes + 1`; supernode `s` owns columns `snode_col_ptr[s]..snode_col_ptr[s + 1]`.
    pub snode_col_ptr: Vec<usize>,
    /// Length `n`; maps postordered column `j` to its owning supernode `s`.
    pub col_to_snode: Vec<usize>,
    /// Length `num_supernodes`; parent supernode index, or [`NO_PARENT`] (`usize::MAX`) for roots.
    pub snode_parent: Vec<usize>,
}

/// Precomputed child-to-parent relative offset maps for branchless multifrontal extend-add.
///
/// For any non-root supernode `c` with parent `p = snode_parent[c]`, `rel_idx(c)` has length
/// equal to the number of off-diagonal update indices of `c` (`snode_row_ptr[c + 1] - snode_row_ptr[c]`),
/// and `rel_idx(c)[i]` is the exact local offset in parent `p`'s front
/// `[p_col_start..p_col_end, p_update_rows...]` where child `c`'s `i`-th update index lands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssemblyMap {
    /// CSR pointers into `child_rel_idx` (length `num_supernodes + 1`). Empty slice for roots.
    pub child_rel_ptr: Vec<usize>,
    /// Flat array of child-to-parent local offsets in parent fronts.
    pub child_rel_idx: Vec<usize>,
}

impl AssemblyMap {
    /// Relative offset slice for child supernode `c` (empty for roots).
    #[inline]
    pub fn rel_idx(&self, child: usize) -> &[usize] {
        &self.child_rel_idx[self.child_rel_ptr[child]..self.child_rel_ptr[child + 1]]
    }

    /// Number of supernodes represented by this assembly map.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.child_rel_ptr.len().saturating_sub(1)
    }
}

/// Complete symbolic analysis metadata for general unsymmetric multifrontal/supernodal LU (`PAQ = LU`).
///
/// All supernode column ranges, update row/col indices, and assembly maps are indexed in the
/// combined postordered space `0..n` defined by `postorder_perm[new] = old` (and its inverse
/// `inv_postorder_perm[old] = new`).
///
/// For symmetric-pattern fronts (built on `G(P_m A Q + (P_m A Q)^T)`), each supernode `s` owns:
/// - Fully-summed diagonal block columns/rows `snode_col_ptr[s]..snode_col_ptr[s + 1]`
///   (local offsets `0..ncols`).
/// - Strictly ascending off-diagonal update row/column indices (`>= snode_col_ptr[s + 1]`)
///   stored in `snode_row_idx[snode_row_ptr[s]..snode_row_ptr[s + 1]]`
///   (local offsets `ncols..front_dim`), forming an upper bound on both `L` off-diagonal row
///   structure and `U` off-diagonal column structure.
#[derive(Clone, Debug)]
pub struct SymbolicLu {
    /// Matrix dimension `n`.
    pub n: usize,
    /// Number of supernodes in the assembly forest.
    pub num_supernodes: usize,
    /// Supernode column boundaries (length `num_supernodes + 1`).
    pub snode_col_ptr: Vec<usize>,
    /// Mapping from postordered column `j` to its supernode `s` (length `n`).
    pub col_to_snode: Vec<usize>,
    /// Parent supernode index per supernode (`usize::MAX` for roots, length `num_supernodes`).
    pub snode_parent: Vec<usize>,
    /// CSR offsets into `snode_children` (length `num_supernodes + 1`).
    pub snode_children_ptr: Vec<usize>,
    /// Child supernode indices in ascending postorder per parent.
    pub snode_children: Vec<usize>,
    /// CSR offsets into `snode_row_idx` (length `num_supernodes + 1`).
    pub snode_row_ptr: Vec<usize>,
    /// Sorted off-diagonal update row/column indices (`>= col_end`) for each supernode front.
    pub snode_row_idx: Vec<usize>,
    /// Combined input ordering + etree postorder permutation (`postorder_perm[new] = old`).
    pub postorder_perm: Vec<usize>,
    /// Inverse of `postorder_perm` (`inv_postorder_perm[old] = new`).
    pub inv_postorder_perm: Vec<usize>,
    /// Predicted nonzeros in `L` (including diagonal) assuming no delayed pivots.
    pub est_nnz_l: usize,
    /// Predicted nonzeros in `U` (including diagonal) assuming no delayed pivots.
    pub est_nnz_u: usize,
    /// Estimated unsymmetric LU factorization FLOPs across all fronts.
    pub est_flops: f64,
    /// Maximum frontal matrix dimension (`max_s (ncols(s) + upd_len(s))`) before delayed pivots.
    pub max_front_dim: usize,
    /// Structural symmetry of the matched matrix `P_m A` in `[0.0, 1.0]`.
    pub pattern_symmetry: f64,
    /// Precomputed child-to-parent relative offset maps for branchless extend-add.
    pub assembly_map: AssemblyMap,
    /// Bottom-up subtree factorization FLOP estimates per supernode (length `num_supernodes`).
    pub subtree_flops: Vec<f64>,
    /// Top-down critical-path priority weights (`front_flops[s] + cp_weight[parent[s]]`)
    /// for `DagPool::execute_tree_dag`.
    pub cp_weight: Vec<f64>,
    /// Flagged when `P_m A` is highly asymmetric and symmetric-envelope `A + A^T` causes severe
    /// fill blowup, telling the numeric engine to dispatch to Gilbert-Peierls / unsymmetric LU.
    pub use_unsym_gp_fallback: bool,
    /// Optional exact column elimination tree of `A * Q_post` (populated on fallback or on request).
    pub col_etree_parent: Option<Vec<usize>>,
}

impl SymbolicLu {
    /// Postordered column range owned by supernode `s`.
    #[inline]
    pub fn snode_own_cols(&self, s: usize) -> std::ops::Range<usize> {
        self.snode_col_ptr[s]..self.snode_col_ptr[s + 1]
    }

    /// Returns `true` if supernode `s` is a root of the assembly forest.
    #[inline]
    pub fn is_root(&self, s: usize) -> bool {
        self.snode_parent[s] == NO_PARENT
    }

    /// Number of fully summed columns owned by supernode `s`.
    #[inline]
    pub fn snode_ncols(&self, s: usize) -> usize {
        self.snode_col_ptr[s + 1] - self.snode_col_ptr[s]
    }

    /// Off-diagonal update indices (`>= col_end`, strictly sorted) of supernode `s`.
    #[inline]
    pub fn snode_update_rows(&self, s: usize) -> &[usize] {
        &self.snode_row_idx[self.snode_row_ptr[s]..self.snode_row_ptr[s + 1]]
    }

    /// Initial frontal matrix dimension (`ncols + update_rows.len()`) of supernode `s`.
    #[inline]
    pub fn snode_front_dim(&self, s: usize) -> usize {
        self.snode_ncols(s) + (self.snode_row_ptr[s + 1] - self.snode_row_ptr[s])
    }

    /// Direct children of supernode `s` in ascending postorder.
    #[inline]
    pub fn snode_children_of(&self, s: usize) -> &[usize] {
        &self.snode_children[self.snode_children_ptr[s]..self.snode_children_ptr[s + 1]]
    }

    /// Precomputed relative offset map of child `c`'s update indices into its parent's front.
    #[inline]
    pub fn rel_map_of(&self, c: usize) -> &[usize] {
        self.assembly_map.rel_idx(c)
    }
}

/// Iterative path-compressing disjoint-set `find` over `usize` indices.
#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    while parent[x] != r {
        let next = parent[x];
        parent[x] = r;
        x = next;
    }
    r
}

/// Fast small-slice sort for compact `u32` update index lists.
#[inline(always)]
fn sort_u32_small(s: &mut [u32]) {
    let len = s.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if s[0] > s[1] {
            s.swap(0, 1);
        }
        return;
    }
    if len <= 24 {
        for i in 1..len {
            let key = s[i];
            let mut j = i;
            while j > 0 && s[j - 1] > key {
                s[j] = s[j - 1];
                j -= 1;
            }
            s[j] = key;
        }
        return;
    }
    s.sort_unstable();
}

/// Internal tuning parameters for density-adaptive relaxed supernode amalgamation.
#[derive(Clone, Copy, Debug)]
struct AmalgConfig {
    relax: usize,
    small_front_bypass: usize,
    small_max_zero_frac: f64,
    sibling_front_bypass: usize,
    merge_zero_fill: bool,
    relaxed_multi_child: bool,
    large_front_min: usize,
    large_front_max_ncols: usize,
    large_front_max_zero_frac: f64,
    merge_small_siblings: bool,
    sibling_max_ncols: usize,
    max_zero_frac: f64,
    max_flop_overhead: f64,
    max_amalg_ncols: usize,
    split_max_ncols: usize,
    keep_roots_unsplit: bool,
}

impl AmalgConfig {
    fn for_tree(n: usize, col_counts: &[usize], supernode_relax: usize) -> Self {
        if supernode_relax <= 1 || n == 0 {
            return Self {
                relax: supernode_relax,
                small_front_bypass: 0,
                small_max_zero_frac: 0.0,
                sibling_front_bypass: 0,
                merge_zero_fill: false,
                relaxed_multi_child: false,
                large_front_min: 0,
                large_front_max_ncols: 0,
                large_front_max_zero_frac: 0.0,
                merge_small_siblings: false,
                sibling_max_ncols: 0,
                max_zero_frac: 0.0,
                max_flop_overhead: 0.0,
                max_amalg_ncols: 0,
                split_max_ncols: 0,
                keep_roots_unsplit: true,
            };
        }

        let total_col_nnz: usize = col_counts.iter().sum();
        let avg_col_nnz = (total_col_nnz as f64) / (n as f64);
        let panel_cap = supernode_relax.max(256);

        // Density-adaptive relaxation tuned for AVX-512 24x8 GEMM fronts:
        // - Dense / 3D PDE trees (avg_col_nnz >= 75): keep full supernode_relax so BLAS-3 fronts
        //   stay wide and DAG task count stays low.
        // - Sparse / 2D / circuit / chemical trees: tighten effective relaxation proportionally
        //   to column width and guard local explicit-zero fraction so fill stays controlled.
        let (
            eff_relax,
            small_front_bypass,
            small_max_zero_frac,
            sibling_max_ncols,
            sibling_front_bypass,
        ) = if avg_col_nnz >= 75.0 {
            (
                supernode_relax,
                2 * supernode_relax,
                1.0,
                supernode_relax.min(16),
                2 * supernode_relax,
            )
        } else {
            let floor = supernode_relax.min(6);
            let target = (0.38 * avg_col_nnz + 3.5).round() as usize;
            let eff = target.clamp(floor, supernode_relax);
            let sib_target = (0.95 * avg_col_nnz + 1.0).round() as usize;
            let sib_cap = sib_target.clamp(floor, supernode_relax.min(12));
            (eff, (4 * eff).min(64), 0.50, sib_cap, (4 * sib_cap).min(48))
        };

        Self {
            relax: eff_relax,
            small_front_bypass,
            small_max_zero_frac,
            sibling_front_bypass,
            merge_zero_fill: true,
            relaxed_multi_child: true,
            large_front_min: 512,
            large_front_max_ncols: panel_cap,
            large_front_max_zero_frac: 0.05,
            merge_small_siblings: true,
            sibling_max_ncols,
            max_zero_frac: 0.25,
            max_flop_overhead: 0.10,
            max_amalg_ncols: panel_cap,
            split_max_ncols: panel_cap,
            keep_roots_unsplit: true,
        }
    }
}

/// Detect fundamental supernodes on a postordered elimination forest (`NO_PARENT` for roots)
/// and apply contiguous-preserving relaxed supernode amalgamation + non-root giant-supernode
/// splitting.
///
/// Preconditions:
/// - `parent` and `col_counts` are indexed in postorder `0..n` (`parent[j] > j` for non-roots).
/// - `supernode_relax <= 1` disables amalgamation (returns exact fundamental supernodes).
pub fn build_supernodes(
    n: usize,
    parent: &[usize],
    col_counts: &[usize],
    supernode_relax: usize,
) -> SupernodeTree {
    let cfg = AmalgConfig::for_tree(n, col_counts, supernode_relax);
    build_supernodes_with_config(n, parent, col_counts, cfg)
}

fn build_supernodes_with_config(
    n: usize,
    parent: &[usize],
    col_counts: &[usize],
    cfg: AmalgConfig,
) -> SupernodeTree {
    if n == 0 {
        return SupernodeTree {
            num_supernodes: 0,
            snode_col_ptr: vec![0],
            col_to_snode: Vec::new(),
            snode_parent: Vec::new(),
        };
    }
    assert_eq!(parent.len(), n);
    assert_eq!(col_counts.len(), n);

    let mut num_children = vec![0usize; n];
    for &p in parent {
        if p != NO_PARENT {
            debug_assert!(p < n);
            num_children[p] += 1;
        }
    }

    // Step 1: Fundamental supernode detection (zero explicit fill).
    let mut fund_start = Vec::new();
    let mut fund_end = Vec::new();
    let mut col_to_fund = vec![0usize; n];

    let mut j = 0;
    while j < n {
        let s = fund_start.len();
        let start = j;
        col_to_fund[j] = s;
        while j + 1 < n
            && parent[j] == j + 1
            && num_children[j + 1] == 1
            && col_counts[j] == col_counts[j + 1] + 1
        {
            j += 1;
            col_to_fund[j] = s;
        }
        fund_start.push(start);
        fund_end.push(j + 1);
        j += 1;
    }

    let num_fund = fund_start.len();
    let mut fund_parent = vec![NO_PARENT; num_fund];
    let mut sn_front = vec![0usize; num_fund];
    let mut sn_flops = vec![0.0f64; num_fund];
    for s in 0..num_fund {
        let last_col = fund_end[s] - 1;
        let p = parent[last_col];
        if p != NO_PARENT {
            fund_parent[s] = col_to_fund[p];
        }
        let nc = fund_end[s] - fund_start[s];
        let fc = col_counts[fund_start[s]];
        sn_front[s] = fc;
        sn_flops[s] = lu_front_flops(nc, fc);
    }

    // Step 2: Bottom-up contiguous-preserving relaxed supernode amalgamation.
    let mut sn_start = fund_start;
    let sn_end = fund_end;
    let mut sn_zeros = vec![0usize; num_fund];
    let mut sn_extra_flops = vec![0.0f64; num_fund];
    let mut alive = vec![true; num_fund];
    let mut merged_into: Vec<usize> = (0..num_fund).collect();

    if cfg.relax > 1 {
        for p in 0..num_fund {
            // 2a. Absorb contiguous children immediately preceding `sn_start[p]`.
            while sn_start[p] > 0 {
                let prev_fund = col_to_fund[sn_start[p] - 1];
                let c = dsu_find(&mut merged_into, prev_fund);
                let cp = fund_parent[c];
                if cp == NO_PARENT || dsu_find(&mut merged_into, cp) != p {
                    break;
                }

                let nc = sn_end[c] - sn_start[c];
                let np = sn_end[p] - sn_start[p];
                let new_nc = nc + np;

                if cfg.max_amalg_ncols > 0 && new_nc > cfg.max_amalg_ncols {
                    break;
                }

                let fc = sn_front[c];
                let fp = sn_front[p];
                let new_fp = fp + nc;
                let extra_zeros = nc * new_fp.saturating_sub(fc);
                let new_zeros = sn_zeros[p] + sn_zeros[c] + extra_zeros;
                let new_entries = (new_nc * new_fp).saturating_sub(new_nc * (new_nc - 1) / 2);

                // Exact incremental unsymmetric LU FLOP identity:
                // lu_front_flops(c U p) - lu_front_flops(c) - lu_front_flops(p)
                //   == 2 * extra_zeros * (fp + fc).
                let inc_extra_flops = 2.0 * (extra_zeros as f64) * ((fp + fc) as f64);
                let new_extra_flops = sn_extra_flops[p] + sn_extra_flops[c] + inc_extra_flops;
                let new_flops = sn_flops[p] + sn_flops[c] + inc_extra_flops;

                let large_anti_frag = cfg.large_front_min > 0
                    && fp >= cfg.large_front_min
                    && nc < cfg.large_front_max_ncols
                    && np < cfg.large_front_max_ncols
                    && (new_zeros as f64) <= cfg.large_front_max_zero_frac * (new_entries as f64);

                let should_merge = if extra_zeros == 0 && cfg.merge_zero_fill {
                    true
                } else if nc < cfg.relax && np < cfg.relax {
                    let zero_frac_ok =
                        (new_zeros as f64) <= cfg.max_zero_frac * (new_entries as f64);
                    let small_bypass_ok = new_nc <= cfg.relax
                        && new_fp <= cfg.small_front_bypass
                        && (cfg.small_max_zero_frac >= 1.0
                            || (new_zeros as f64)
                                <= cfg.small_max_zero_frac * (new_entries as f64));
                    extra_zeros == 0 || small_bypass_ok || zero_frac_ok
                } else if large_anti_frag {
                    true
                } else if cfg.relaxed_multi_child && nc < cfg.relax {
                    let zero_ok = (new_zeros as f64) <= cfg.max_zero_frac * (new_entries as f64);
                    let flop_ok = cfg.max_flop_overhead <= 0.0
                        || new_extra_flops <= cfg.max_flop_overhead * new_flops;
                    zero_ok && flop_ok
                } else {
                    false
                };

                if !should_merge {
                    break;
                }

                sn_start[p] = sn_start[c];
                sn_front[p] = new_fp;
                sn_zeros[p] = new_zeros;
                sn_extra_flops[p] = new_extra_flops;
                sn_flops[p] = new_flops;
                alive[c] = false;
                merged_into[c] = p;
            }

            // 2b. Bounded small-sibling leaf packing for star/arrow graphs.
            if cfg.merge_small_siblings {
                let sib_cap = if cfg.sibling_max_ncols > 0 {
                    cfg.sibling_max_ncols
                } else {
                    cfg.relax
                };
                let my_par_raw = fund_parent[p];
                if my_par_raw != NO_PARENT {
                    let my_par = dsu_find(&mut merged_into, my_par_raw);
                    while sn_start[p] > 0 {
                        let np = sn_end[p] - sn_start[p];
                        if np >= sib_cap {
                            break;
                        }
                        let prev_fund = col_to_fund[sn_start[p] - 1];
                        let sib = dsu_find(&mut merged_into, prev_fund);
                        let sib_par_raw = fund_parent[sib];
                        if sib_par_raw == NO_PARENT {
                            break;
                        }
                        let sib_par = dsu_find(&mut merged_into, sib_par_raw);
                        if sib_par != my_par {
                            break;
                        }

                        let ns = sn_end[sib] - sn_start[sib];
                        let new_nc = ns + np;
                        if ns >= sib_cap || new_nc > sib_cap {
                            break;
                        }
                        if cfg.max_amalg_ncols > 0 && new_nc > cfg.max_amalg_ncols {
                            break;
                        }

                        let fs = sn_front[sib];
                        let fp = sn_front[p];
                        let upd_s = fs.saturating_sub(ns);
                        let upd_p = fp.saturating_sub(np);
                        let par_front = sn_front[my_par];
                        let upd_ub = (upd_s + upd_p).min(par_front);
                        let new_f_ub = new_nc + upd_ub;

                        let nnz_s = (ns * fs).saturating_sub(ns * (ns - 1) / 2);
                        let nnz_p = (np * fp).saturating_sub(np * (np - 1) / 2);
                        let new_entries_ub =
                            (new_nc * new_f_ub).saturating_sub(new_nc * (new_nc - 1) / 2);
                        let extra_zeros_ub = new_entries_ub.saturating_sub(nnz_s + nnz_p);
                        let new_zeros_ub = sn_zeros[p] + sn_zeros[sib] + extra_zeros_ub;

                        let new_flops_ub = lu_front_flops(new_nc, new_f_ub);
                        let inc_extra_flops_ub =
                            (new_flops_ub - (sn_flops[p] + sn_flops[sib])).max(0.0);
                        let new_extra_flops_ub =
                            sn_extra_flops[p] + sn_extra_flops[sib] + inc_extra_flops_ub;

                        let zero_ok = new_f_ub <= cfg.sibling_front_bypass
                            || (new_zeros_ub as f64)
                                <= cfg.max_zero_frac * (new_entries_ub as f64);
                        let flop_ok = cfg.max_flop_overhead <= 0.0
                            || new_f_ub <= cfg.sibling_front_bypass
                            || new_extra_flops_ub <= cfg.max_flop_overhead * new_flops_ub;

                        if !(zero_ok && flop_ok) {
                            break;
                        }

                        sn_start[p] = sn_start[sib];
                        sn_front[p] = new_f_ub;
                        sn_zeros[p] = new_zeros_ub;
                        sn_extra_flops[p] = new_extra_flops_ub;
                        sn_flops[p] = new_flops_ub;
                        alive[sib] = false;
                        merged_into[sib] = p;
                    }
                }
            }
        }
    }

    // Compact surviving supernodes in ascending postorder.
    let mut old_to_new = vec![0usize; num_fund];
    let mut snode_col_ptr = Vec::with_capacity(num_fund + 1);
    snode_col_ptr.push(0);
    let mut num_supernodes = 0usize;

    for s in 0..num_fund {
        if alive[s] {
            debug_assert_eq!(sn_start[s], *snode_col_ptr.last().unwrap());
            old_to_new[s] = num_supernodes;
            snode_col_ptr.push(sn_end[s]);
            num_supernodes += 1;
        }
    }
    debug_assert_eq!(*snode_col_ptr.last().unwrap(), n);

    let mut col_to_snode = vec![0usize; n];
    for s in 0..num_supernodes {
        for slot in &mut col_to_snode[snode_col_ptr[s]..snode_col_ptr[s + 1]] {
            *slot = s;
        }
    }

    let mut snode_parent = vec![NO_PARENT; num_supernodes];
    for s in 0..num_fund {
        if alive[s] {
            let new_s = old_to_new[s];
            let p = fund_parent[s];
            if p != NO_PARENT {
                let rep = dsu_find(&mut merged_into, p);
                debug_assert!(alive[rep]);
                let new_p = old_to_new[rep];
                debug_assert!(new_p > new_s);
                snode_parent[new_s] = new_p;
            }
        }
    }

    let mut tree = SupernodeTree {
        num_supernodes,
        snode_col_ptr,
        col_to_snode,
        snode_parent,
    };

    if cfg.split_max_ncols > 0 {
        tree = split_giant_supernodes(
            n,
            parent,
            &tree,
            cfg.split_max_ncols,
            cfg.keep_roots_unsplit,
        );
    }

    tree
}

/// Split non-root giant supernodes (`ncols > max_ncols`) into balanced cache-friendly panels in
/// `O(n)` time while strictly preserving every elimination-tree and postorder invariant.
fn split_giant_supernodes(
    n: usize,
    parent: &[usize],
    tree: &SupernodeTree,
    max_ncols: usize,
    keep_roots_unsplit: bool,
) -> SupernodeTree {
    let num_sn = tree.num_supernodes;
    if num_sn == 0 || max_ncols == 0 {
        return tree.clone();
    }

    let mut any_giant = false;
    for s in 0..num_sn {
        if keep_roots_unsplit && tree.snode_parent[s] == NO_PARENT {
            continue;
        }
        if tree.snode_col_ptr[s + 1] - tree.snode_col_ptr[s] > max_ncols {
            any_giant = true;
            break;
        }
    }
    if !any_giant {
        return tree.clone();
    }

    let mut blocked_diff = vec![0isize; n + 1];
    let mut child_min_p = vec![usize::MAX; num_sn];
    let mut child_max_p = vec![0usize; num_sn];

    for j in 0..n {
        let sj = tree.col_to_snode[j];
        let b = tree.snode_col_ptr[sj + 1];
        let pj = parent[j];
        if pj == NO_PARENT {
            if j + 1 < b {
                blocked_diff[j + 1] += 1;
                blocked_diff[b] -= 1;
            }
        } else {
            let sp = tree.col_to_snode[pj];
            if sp == sj {
                if pj > j + 1 {
                    blocked_diff[j + 1] += 1;
                    blocked_diff[pj] -= 1;
                }
            } else {
                if j + 1 < b {
                    blocked_diff[j + 1] += 1;
                    blocked_diff[b] -= 1;
                }
                if pj < child_min_p[sj] {
                    child_min_p[sj] = pj;
                }
                if pj > child_max_p[sj] {
                    child_max_p[sj] = pj;
                }
            }
        }
    }

    for ch in 0..num_sn {
        if child_min_p[ch] < child_max_p[ch] {
            let lo = child_min_p[ch] + 1;
            let hi = child_max_p[ch] + 1;
            blocked_diff[lo] += 1;
            blocked_diff[hi] -= 1;
        }
    }

    let mut blocked = vec![false; n];
    let mut acc = 0isize;
    for c in 0..n {
        acc += blocked_diff[c];
        blocked[c] = acc > 0;
    }

    let mut new_sn_ptr = Vec::with_capacity(num_sn + 64);
    new_sn_ptr.push(0);
    let mut panel_orig_sn = Vec::with_capacity(num_sn + 64);

    for s in 0..num_sn {
        let a = tree.snode_col_ptr[s];
        let b = tree.snode_col_ptr[s + 1];
        let ncols = b - a;
        let is_root = tree.snode_parent[s] == NO_PARENT;

        if (keep_roots_unsplit && is_root) || ncols <= max_ncols {
            new_sn_ptr.push(b);
            panel_orig_sn.push(s);
            continue;
        }

        let num_panels = ncols.div_ceil(max_ncols);
        let base_w = ncols / num_panels;
        let rem = ncols % num_panels;

        let mut cur = a;
        for p_idx in 0..num_panels {
            let desired_end = if p_idx + 1 == num_panels {
                b
            } else {
                let w = base_w + usize::from(p_idx < rem);
                (cur + w).min(b)
            };
            if desired_end >= b {
                break;
            }

            let mut chosen = None;
            let max_delta = (b - cur).max(1);
            for d in 0..max_delta {
                let right = desired_end.saturating_add(d);
                if right < b && right > cur && !blocked[right] {
                    chosen = Some(right);
                    break;
                }
                if d > 0 && desired_end >= cur + 1 + d {
                    let left = desired_end - d;
                    if left > cur && !blocked[left] {
                        chosen = Some(left);
                        break;
                    }
                }
            }

            if let Some(cut) = chosen {
                new_sn_ptr.push(cut);
                panel_orig_sn.push(s);
                cur = cut;
            } else {
                break;
            }
        }

        new_sn_ptr.push(b);
        panel_orig_sn.push(s);
    }

    let new_num_sn = new_sn_ptr.len() - 1;
    let mut new_col_to_sn = vec![0usize; n];
    for s in 0..new_num_sn {
        for slot in &mut new_col_to_sn[new_sn_ptr[s]..new_sn_ptr[s + 1]] {
            *slot = s;
        }
    }

    let mut new_sn_parent = vec![NO_PARENT; new_num_sn];
    for ns in 0..new_num_sn {
        if ns + 1 < new_num_sn && panel_orig_sn[ns + 1] == panel_orig_sn[ns] {
            new_sn_parent[ns] = ns + 1;
        } else {
            let orig_s = panel_orig_sn[ns];
            if tree.snode_parent[orig_s] != NO_PARENT {
                let p_col = child_min_p[orig_s];
                debug_assert!(p_col < n, "non-root supernode {orig_s} has no escaping edge");
                let target_panel = new_col_to_sn[p_col];
                debug_assert!(target_panel > ns);
                new_sn_parent[ns] = target_panel;
            }
        }
    }

    SupernodeTree {
        num_supernodes: new_num_sn,
        snode_col_ptr: new_sn_ptr,
        col_to_snode: new_col_to_sn,
        snode_parent: new_sn_parent,
    }
}

/// Hard ceiling on predicted `L + U` nonzeros (~2 GB in FP64) above which the symmetric-envelope
/// multifrontal engine would risk OOM and should fall back to Gilbert-Peierls.
const MULTIFRONTAL_OOM_NNZ_LIMIT: usize = 250_000_000;

/// Evaluate whether the symmetric-envelope `A + A^T` multifrontal path should yield to the
/// unsymmetric Gilbert-Peierls engine.
///
/// Design rationale (validated across 116 real unsymmetric SuiteSparse matrices):
/// - Medium/large dense-ish asymmetric Jacobians (`avg_deg >= 5.0`, e.g. `g7jac100/160/200`,
///   `mark3jac*`, `mac_econ_fwd500`) achieve ~100-500x higher throughput on AVX-512 8T
///   multifrontal fronts than scalar 1T Gilbert-Peierls, so they must NEVER be dumped into
///   GP-LU unless `est_nnz_lu` genuinely risks OOM (`> 250M` entries).
/// - Ultra-sparse, highly asymmetric arrow/triangular/DAG matrices (`avg_deg < 5.0` and
///   `pattern_symmetry < 0.25`) whose `A + A^T` envelope blows up by `> 60x` over `nnz(A)`
///   stay genuinely sparse and fast in Gilbert-Peierls.
#[inline]
pub fn should_use_unsym_gp_fallback(
    n: usize,
    nnz_a: usize,
    pattern_symmetry: f64,
    est_nnz_l: usize,
    est_nnz_u: usize,
) -> bool {
    if n < 64 || nnz_a == 0 {
        return false;
    }
    let est_nnz_lu = est_nnz_l.saturating_add(est_nnz_u).saturating_sub(n);
    if pattern_symmetry < 0.35 && est_nnz_lu > MULTIFRONTAL_OOM_NNZ_LIMIT {
        return true;
    }
    let avg_deg = nnz_a as f64 / n as f64;
    avg_deg < 5.0
        && pattern_symmetry < 0.25
        && est_nnz_lu > 60usize.saturating_mul(nnz_a)
}

/// Construct complete [`SymbolicLu`] (supernode children CSR, sorted off-diagonal front update
/// indices `snode_row_idx`, precomputed `AssemblyMap`, `est_nnz_l`, `est_nnz_u`, `est_flops`,
/// `max_front_dim`, `subtree_flops`, `cp_weight`, and `use_unsym_gp_fallback`) from a postordered
/// [`SupernodeTree`] and postordered lower-triangular CSC pattern of `Q^T (P_m A + (P_m A)^T) Q`.
///
/// Preconditions:
/// - `lower_col_ptr` / `lower_row_idx` stores deduplicated lower-triangular row indices
///   (sorted or unsorted) in the postordered space `0..n`.
/// - `tree` is a valid postordered [`SupernodeTree`] over `0..n`.
#[allow(clippy::too_many_arguments)]
pub fn build_symbolic_lu(
    n: usize,
    nnz_a: usize,
    pattern_symmetry: f64,
    postorder_perm: Vec<usize>,
    inv_postorder_perm: Vec<usize>,
    tree: SupernodeTree,
    lower_col_ptr: &[usize],
    lower_row_idx: &[usize],
) -> SymbolicLu {
    let lower_u32: Vec<u32> = lower_row_idx.iter().map(|&r| r as u32).collect();
    build_symbolic_lu_u32(
        n,
        nnz_a,
        pattern_symmetry,
        postorder_perm,
        inv_postorder_perm,
        tree,
        lower_col_ptr,
        &lower_u32,
        None,
    )
}

/// Compact `u32` internal core of [`build_symbolic_lu`] avoiding `usize` widening/copying
/// and supporting unsorted deduplicated strictly-lower adjacency lists plus marker reuse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_symbolic_lu_u32(
    n: usize,
    nnz_a: usize,
    pattern_symmetry: f64,
    postorder_perm: Vec<usize>,
    inv_postorder_perm: Vec<usize>,
    tree: SupernodeTree,
    lower_col_ptr: &[usize],
    lower_row_u32: &[u32],
    reuse_marker: Option<Vec<u32>>,
) -> SymbolicLu {
    let num_sn = tree.num_supernodes;
    assert_eq!(tree.snode_col_ptr.len(), num_sn + 1);
    assert_eq!(tree.snode_parent.len(), num_sn);
    assert_eq!(lower_col_ptr.len(), n + 1);

    if num_sn == 0 {
        assert_eq!(n, 0, "num_supernodes == 0 requires n == 0");
        return SymbolicLu {
            n: 0,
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
            est_nnz_l: 0,
            est_nnz_u: 0,
            est_flops: 0.0,
            max_front_dim: 0,
            pattern_symmetry,
            assembly_map: AssemblyMap {
                child_rel_ptr: vec![0],
                child_rel_idx: Vec::new(),
            },
            subtree_flops: Vec::new(),
            cp_weight: Vec::new(),
            use_unsym_gp_fallback: false,
            col_etree_parent: None,
        };
    }

    assert_eq!(tree.snode_col_ptr[0], 0);
    assert_eq!(tree.snode_col_ptr[num_sn], n);
    assert!(
        n < u32::MAX as usize && num_sn < u32::MAX as usize,
        "matrix dimension {n} / supernodes {num_sn} exceeds u32::MAX - 1"
    );

    let snode_col_ptr = tree.snode_col_ptr;
    let col_to_snode = tree.col_to_snode;
    let snode_parent = tree.snode_parent;

    // 1. Build CSR children list for the supernode forest.
    let mut snode_children_ptr = vec![0usize; num_sn + 1];
    for &p in &snode_parent {
        if p != NO_PARENT {
            assert!(p < num_sn, "snode_parent index {p} out of bounds ({num_sn})");
            snode_children_ptr[p + 1] += 1;
        }
    }
    let mut child_cursor = vec![0u32; num_sn];
    let mut child_acc = 0usize;
    for s in 0..num_sn {
        child_acc += snode_children_ptr[s];
        snode_children_ptr[s] = child_acc;
        child_cursor[s] = child_acc as u32;
    }
    child_acc += snode_children_ptr[num_sn];
    snode_children_ptr[num_sn] = child_acc;

    let mut snode_children = vec![0usize; child_acc];
    for (c, &p) in snode_parent.iter().enumerate() {
        if p != NO_PARENT {
            debug_assert!(c < p, "supernode tree must be postordered: {c} >= {p}");
            let pos = child_cursor[p] as usize;
            child_cursor[p] = (pos + 1) as u32;
            snode_children[pos] = c;
        }
    }

    // 2. Compute exact sorted off-diagonal update row/col structure bottom-up in postorder
    //    using compact `u32` rows and timestamp marker deduplication.
    let mut snode_row_ptr = vec![0usize; num_sn + 1];
    let init_cap = lower_row_u32.len().saturating_add(lower_row_u32.len() / 2);
    let mut upd_u32: Vec<u32> = Vec::with_capacity(init_cap);
    let mut marker = match reuse_marker {
        Some(mut m) if m.len() == n => {
            m.fill(0);
            m
        }
        _ => vec![0u32; n],
    };

    let mut est_nnz_l: usize = 0;
    let mut max_front_dim: usize = 0;
    let mut est_flops: f64 = 0.0;
    let mut subtree_flops = vec![0.0f64; num_sn];
    let mut cp_weight = vec![0.0f64; num_sn];

    for s in 0..num_sn {
        let col_start = snode_col_ptr[s];
        let col_end = snode_col_ptr[s + 1];
        let ncols = col_end - col_start;
        let col_end_u32 = col_end as u32;
        let ch_start = snode_children_ptr[s];
        let ch_end = snode_children_ptr[s + 1];

        let upd_start = upd_u32.len();
        snode_row_ptr[s] = upd_start;

        if ch_start == ch_end && ncols == 1 {
            // Fast path: 1-column leaf supernode -> copy deduplicated strictly-lower rows >= col_end
            // and sort the tiny slice inline (no marker touches).
            let col_slice = &lower_row_u32[lower_col_ptr[col_start]..lower_col_ptr[col_start + 1]];
            upd_u32.reserve(col_slice.len());
            for &r in col_slice {
                if r >= col_end_u32 {
                    upd_u32.push(r);
                }
            }
            sort_u32_small(&mut upd_u32[upd_start..]);
        } else {
            let mark = (s + 1) as u32;

            if ch_start < ch_end {
                // Largest child (last in postorder) first: its update rows are already unique.
                let c_big = snode_children[ch_end - 1];
                let c_upd_start = snode_row_ptr[c_big];
                let c_upd_end = snode_row_ptr[c_big + 1];
                upd_u32.reserve(c_upd_end - c_upd_start);
                for idx in c_upd_start..c_upd_end {
                    let r = upd_u32[idx];
                    if r >= col_end_u32 {
                        marker[r as usize] = mark;
                        upd_u32.push(r);
                    }
                }

                // Remaining children.
                for &c in &snode_children[ch_start..ch_end - 1] {
                    let c_upd_start = snode_row_ptr[c];
                    let c_upd_end = snode_row_ptr[c + 1];
                    for idx in c_upd_start..c_upd_end {
                        let r = upd_u32[idx];
                        if r >= col_end_u32 {
                            let ru = r as usize;
                            if marker[ru] != mark {
                                marker[ru] = mark;
                                upd_u32.push(r);
                            }
                        }
                    }
                }

                // Original symmetrized lower-triangular off-diagonal entries for columns in [col_start..col_end).
                for col in col_start..col_end {
                    for &r in &lower_row_u32[lower_col_ptr[col]..lower_col_ptr[col + 1]] {
                        if r >= col_end_u32 {
                            let ru = r as usize;
                            if marker[ru] != mark {
                                marker[ru] = mark;
                                upd_u32.push(r);
                            }
                        }
                    }
                }
            } else if ncols > 0 {
                // Multi-column leaf supernode: first column's entries are already unique.
                {
                    let col_slice =
                        &lower_row_u32[lower_col_ptr[col_start]..lower_col_ptr[col_start + 1]];
                    upd_u32.reserve(col_slice.len());
                    for &r in col_slice {
                        if r >= col_end_u32 {
                            marker[r as usize] = mark;
                            upd_u32.push(r);
                        }
                    }
                }
                for col in (col_start + 1)..col_end {
                    for &r in &lower_row_u32[lower_col_ptr[col]..lower_col_ptr[col + 1]] {
                        if r >= col_end_u32 {
                            let ru = r as usize;
                            if marker[ru] != mark {
                                marker[ru] = mark;
                                upd_u32.push(r);
                            }
                        }
                    }
                }
            }

            sort_u32_small(&mut upd_u32[upd_start..]);
        }

        snode_row_ptr[s + 1] = upd_u32.len();

        let upd_len = snode_row_ptr[s + 1] - snode_row_ptr[s];
        let front_dim = ncols + upd_len;
        if front_dim > max_front_dim {
            max_front_dim = front_dim;
        }

        if ncols > 0 {
            est_nnz_l = est_nnz_l.saturating_add(ncols * front_dim - ncols * (ncols - 1) / 2);
        }

        let front_flops = lu_front_flops(ncols, front_dim);
        est_flops += front_flops;
        cp_weight[s] = front_flops;

        let mut total_sub = front_flops;
        for &c in &snode_children[ch_start..ch_end] {
            total_sub += subtree_flops[c];
        }
        subtree_flops[s] = total_sub;
    }

    // 2b. Top-down critical-path priority weights for parallel DAG scheduling.
    for s in (0..num_sn).rev() {
        let p = snode_parent[s];
        if p != NO_PARENT {
            cp_weight[s] += cp_weight[p];
        }
    }

    // 3. Build child-to-parent relative offset maps (`AssemblyMap`) in O(1) per update index
    //    by iterating over parents and reusing `marker` as `row_to_local`.
    let mut child_rel_ptr = vec![0usize; num_sn + 1];
    let mut total_rel = 0usize;
    for c in 0..num_sn {
        child_rel_ptr[c] = total_rel;
        if snode_parent[c] != NO_PARENT {
            total_rel += snode_row_ptr[c + 1] - snode_row_ptr[c];
        }
    }
    child_rel_ptr[num_sn] = total_rel;
    let mut child_rel_idx = vec![0usize; total_rel];

    let row_to_local = &mut marker;
    for p in 0..num_sn {
        let ch_start = snode_children_ptr[p];
        let ch_end = snode_children_ptr[p + 1];
        if ch_start == ch_end {
            continue;
        }

        let p_col_start = snode_col_ptr[p] as u32;
        let p_col_end = snode_col_ptr[p + 1] as u32;
        let p_ncols = (p_col_end - p_col_start) as usize;
        let p_upd = &upd_u32[snode_row_ptr[p]..snode_row_ptr[p + 1]];
        for (idx, &r) in p_upd.iter().enumerate() {
            row_to_local[r as usize] = (p_ncols + idx) as u32;
        }

        for &c in &snode_children[ch_start..ch_end] {
            let c_upd = &upd_u32[snode_row_ptr[c]..snode_row_ptr[c + 1]];
            let dst = &mut child_rel_idx[child_rel_ptr[c]..child_rel_ptr[c + 1]];
            for (out, &r) in dst.iter_mut().zip(c_upd.iter()) {
                let pos = if r >= p_col_start && r < p_col_end {
                    (r - p_col_start) as usize
                } else {
                    assert!(
                        r >= p_col_end,
                        "child supernode {c} update index {r} < parent {p} col_start {p_col_start}"
                    );
                    let loc = row_to_local[r as usize] as usize;
                    debug_assert!(loc >= p_ncols);
                    debug_assert_eq!(
                        upd_u32[snode_row_ptr[p] + (loc - p_ncols)],
                        r,
                        "child supernode {c} update index {r} missing from parent {p} front"
                    );
                    loc
                };
                *out = pos;
            }
        }
    }

    let snode_row_idx: Vec<usize> = upd_u32.into_iter().map(|v| v as usize).collect();
    let est_nnz_u = est_nnz_l;
    let use_unsym_gp_fallback =
        should_use_unsym_gp_fallback(n, nnz_a, pattern_symmetry, est_nnz_l, est_nnz_u);

    SymbolicLu {
        n,
        num_supernodes: num_sn,
        snode_col_ptr,
        col_to_snode,
        snode_parent,
        snode_children_ptr,
        snode_children,
        snode_row_ptr,
        snode_row_idx,
        postorder_perm,
        inv_postorder_perm,
        est_nnz_l,
        est_nnz_u,
        est_flops,
        max_front_dim,
        pattern_symmetry,
        assembly_map: AssemblyMap {
            child_rel_ptr,
            child_rel_idx,
        },
        subtree_flops,
        cp_weight,
        use_unsym_gp_fallback,
        col_etree_parent: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic::etree::{build_sym_etree, col_counts_sym, postorder_etree};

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

    fn assert_symbolic_invariants(sym: &SymbolicLu) {
        let num_sn = sym.num_supernodes;
        assert_eq!(sym.snode_col_ptr.len(), num_sn + 1);
        assert_eq!(sym.snode_parent.len(), num_sn);
        assert_eq!(sym.snode_children_ptr.len(), num_sn + 1);
        assert_eq!(sym.snode_row_ptr.len(), num_sn + 1);
        assert_eq!(sym.assembly_map.child_rel_ptr.len(), num_sn + 1);
        assert_eq!(sym.subtree_flops.len(), num_sn);
        assert_eq!(sym.cp_weight.len(), num_sn);
        assert_eq!(sym.col_to_snode.len(), sym.n);

        if num_sn == 0 {
            assert_eq!(sym.n, 0);
            assert_eq!(sym.est_nnz_l, 0);
            assert_eq!(sym.est_nnz_u, 0);
            assert_eq!(sym.max_front_dim, 0);
            return;
        }

        assert_eq!(sym.snode_col_ptr[0], 0);
        assert_eq!(sym.snode_col_ptr[num_sn], sym.n);

        let mut recomputed_nnz = 0usize;
        let mut recomputed_max_front = 0usize;
        let mut recomputed_flops = 0.0f64;

        for s in 0..num_sn {
            let col_start = sym.snode_col_ptr[s];
            let col_end = sym.snode_col_ptr[s + 1];
            assert!(col_start < col_end);
            let ncols = col_end - col_start;
            for j in col_start..col_end {
                assert_eq!(sym.col_to_snode[j], s);
            }

            let upd = sym.snode_update_rows(s);
            for &r in upd {
                assert!(r >= col_end, "sn {s} update row {r} < col_end {col_end}");
            }
            for w in upd.windows(2) {
                assert!(w[0] < w[1], "sn {s} update rows not strictly ascending");
            }

            let front_dim = ncols + upd.len();
            assert_eq!(sym.snode_front_dim(s), front_dim);
            recomputed_nnz += ncols * front_dim - ncols * (ncols - 1) / 2;
            recomputed_max_front = recomputed_max_front.max(front_dim);
            recomputed_flops += lu_front_flops(ncols, front_dim);

            let p = sym.snode_parent[s];
            let rel = sym.rel_map_of(s);
            if p == NO_PARENT {
                assert!(rel.is_empty());
            } else {
                assert!(p > s && p < num_sn);
                assert_eq!(rel.len(), upd.len());
                let p_col_start = sym.snode_col_ptr[p];
                let p_col_end = sym.snode_col_ptr[p + 1];
                let p_ncols = p_col_end - p_col_start;
                let p_upd = sym.snode_update_rows(p);
                for (&r, &off) in upd.iter().zip(rel.iter()) {
                    let mapped = if off < p_ncols {
                        p_col_start + off
                    } else {
                        p_upd[off - p_ncols]
                    };
                    assert_eq!(mapped, r, "rel_map mismatch for child {s} -> parent {p}");
                }
                for w in rel.windows(2) {
                    assert!(w[0] < w[1], "rel_map not strictly ascending");
                }
            }
        }

        assert_eq!(sym.est_nnz_l, recomputed_nnz);
        assert_eq!(sym.est_nnz_u, recomputed_nnz);
        assert_eq!(sym.max_front_dim, recomputed_max_front);
        assert!((sym.est_flops - recomputed_flops).abs() <= 1e-9 * recomputed_flops.max(1.0));
    }

    #[test]
    fn test_supernodes_and_assembly_map_on_2d_grid() {
        // 12x12 2D 5-point grid (n = 144) across multiple relaxation thresholds.
        let nx = 12usize;
        let ny = 12usize;
        let n = nx * ny;
        let mut edges = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                if x + 1 < nx {
                    edges.push((u, u + 1));
                }
                if y + 1 < ny {
                    edges.push((u, u + nx));
                }
            }
        }
        let (col_ptr, row_idx) = lower_csc_from_edges(n, &edges);
        let parent = build_sym_etree(n, &col_ptr, &row_idx);
        let (post, inv_post) = postorder_etree(&parent);

        // Permute lower CSC into postorder.
        let post_edges: Vec<(usize, usize)> = edges
            .iter()
            .map(|&(u, v)| (inv_post[u], inv_post[v]))
            .collect();
        let (p_col_ptr, p_row_idx) = lower_csc_from_edges(n, &post_edges);
        let mut post_parent = vec![NO_PARENT; n];
        for k in 0..n {
            let p = parent[post[k]];
            if p != NO_PARENT {
                post_parent[k] = inv_post[p];
            }
        }
        let id: Vec<usize> = (0..n).collect();
        let counts = col_counts_sym(n, &p_col_ptr, &p_row_idx, &post_parent, &id);

        for &relax in &[1usize, 8, 16, 32] {
            let tree = build_supernodes(n, &post_parent, &counts, relax);
            let sym = build_symbolic_lu(
                n,
                n + 2 * edges.len(),
                1.0,
                post.clone(),
                inv_post.clone(),
                tree,
                &p_col_ptr,
                &p_row_idx,
            );
            assert_symbolic_invariants(&sym);
            assert!(!sym.use_unsym_gp_fallback);
        }
    }

    #[test]
    fn test_giant_non_root_supernode_splitting_preserves_invariants() {
        // Chain of 700 columns where [0..600) is a dense non-root clique feeding into [600..700).
        let n = 700usize;
        let mut edges = Vec::new();
        for j in 0..600 {
            for i in (j + 1)..605 {
                edges.push((i, j));
            }
        }
        for j in 600..n {
            for i in (j + 1)..n {
                edges.push((i, j));
            }
        }
        let (col_ptr, row_idx) = lower_csc_from_edges(n, &edges);
        let parent = build_sym_etree(n, &col_ptr, &row_idx);
        let (post, inv_post) = postorder_etree(&parent);
        let post_edges: Vec<(usize, usize)> = edges
            .iter()
            .map(|&(u, v)| (inv_post[u], inv_post[v]))
            .collect();
        let (p_col_ptr, p_row_idx) = lower_csc_from_edges(n, &post_edges);
        let mut post_parent = vec![NO_PARENT; n];
        for k in 0..n {
            let p = parent[post[k]];
            if p != NO_PARENT {
                post_parent[k] = inv_post[p];
            }
        }
        let id: Vec<usize> = (0..n).collect();
        let counts = col_counts_sym(n, &p_col_ptr, &p_row_idx, &post_parent, &id);
        let tree = build_supernodes(n, &post_parent, &counts, 16);
        // Non-root giant 600-column supernode must have been split into panels <= 256.
        for s in 0..tree.num_supernodes {
            if tree.snode_parent[s] != NO_PARENT {
                let nc = tree.snode_col_ptr[s + 1] - tree.snode_col_ptr[s];
                assert!(nc <= 256, "non-root supernode {s} has {nc} > 256 cols");
            }
        }
        let sym = build_symbolic_lu(
            n,
            n + 2 * edges.len(),
            1.0,
            post,
            inv_post,
            tree,
            &p_col_ptr,
            &p_row_idx,
        );
        assert_symbolic_invariants(&sym);
    }

    #[test]
    fn test_empty_symbolic_lu() {
        let tree = build_supernodes(0, &[], &[], 16);
        let sym = build_symbolic_lu(0, 0, 1.0, vec![], vec![], tree, &[0], &[]);
        assert_symbolic_invariants(&sym);
    }
}
