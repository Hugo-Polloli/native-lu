//! Check caller-supplied plans before using unchecked assembly kernels.
//! The high-level solver owns its plans privately across value updates.
use super::workspace::UnsymPermMap;
use crate::{CscMatrix, LuError, symbolic::SymbolicLu, types::MatchingResult};
use std::sync::{Arc, Weak};

#[cold]
fn invalid(what: &str) -> LuError {
    LuError::InvalidMatrix(format!("invalid numeric {what}"))
}

fn ranges(ptr: &[usize], parts: usize, n: usize) -> bool {
    ptr.len() == parts + 1
        && ptr.first() == Some(&0)
        && ptr.last() == Some(&n)
        && ptr.windows(2).all(|p| p[0] <= p[1])
}

fn inverse(p: &[usize], inv: &[usize], n: usize) -> bool {
    p.len() == n && inv.len() == n && p.iter().enumerate().all(|(j, &r)| inv.get(r) == Some(&j))
}

pub(super) fn matching(n: usize, m: &MatchingResult) -> Result<(), LuError> {
    if !inverse(&m.col_to_row, &m.row_to_col, n) || m.row_scale.len() != n || m.col_scale.len() != n
    {
        return Err(invalid("matching"));
    }
    Ok(())
}

pub(super) fn layout(
    sym: &SymbolicLu,
    pr: &[usize],
    pc: &[usize],
    dr: &[f64],
    dc: &[f64],
    markers: &mut Vec<f64>,
) -> Result<(), LuError> {
    let n = sym.n;
    if pc != sym.postorder_perm || pr.len() != n || dr.len() != n || dc.len() != n {
        return Err(invalid("permutation or scale dimensions"));
    }
    markers.clear();
    markers.resize(n, 0.);
    for &r in pr {
        if r >= n || std::mem::replace(&mut markers[r], 1.) != 0. {
            return Err(invalid("row permutation"));
        }
    }
    Ok(())
}

fn front_index(sym: &SymbolicLu, s: usize, local: usize) -> Option<usize> {
    let k = sym.snode_ncols(s);
    if local < k {
        Some(sym.snode_col_ptr[s] + local)
    } else {
        sym.snode_update_rows(s).get(local - k).copied()
    }
}

pub(super) fn symbolic(sym: &SymbolicLu) -> Result<(), LuError> {
    let n = sym.n;
    let ns = sym.num_supernodes;
    let assembly = &sym.assembly_map;
    if ns > n
        || ns >= (1usize << 31)
        || n >= u32::MAX as usize
        || sym.max_front_dim > n
        || !inverse(&sym.postorder_perm, &sym.inv_postorder_perm, n)
        || !ranges(&sym.snode_col_ptr, ns, n)
        || sym.snode_col_ptr.windows(2).any(|p| p[0] == p[1])
        || sym.col_to_snode.len() != n
        || sym.snode_parent.len() != ns
        || !ranges(&sym.snode_children_ptr, ns, sym.snode_children.len())
        || !ranges(&sym.snode_row_ptr, ns, sym.snode_row_idx.len())
        || !ranges(&assembly.child_rel_ptr, ns, assembly.child_rel_idx.len())
        || sym.cp_weight.len() != ns
        || sym.subtree_flops.len() != ns
    {
        return Err(invalid("plan dimensions"));
    }
    let mut nonroots = 0;
    for s in 0..ns {
        let own = sym.snode_own_cols(s);
        let upd = sym.snode_update_rows(s);
        if sym.col_to_snode[own.clone()].iter().any(|&v| v != s)
            || upd.iter().any(|&r| r < own.end || r >= n)
            || upd.windows(2).any(|p| p[0] >= p[1])
            || sym.snode_front_dim(s) > sym.max_front_dim
        {
            return Err(invalid("front indices"));
        }
        // Each child has just one parent. Strict ordering excludes a
        // repeated child, so the final count also proves full coverage.
        let children = sym.snode_children_of(s);
        if children.iter().any(|&c| c >= s || sym.snode_parent[c] != s)
            || children.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(invalid("child list"));
        }
        let rel = sym.rel_map_of(s);
        if sym.is_root(s) {
            if !rel.is_empty() || !upd.is_empty() {
                return Err(invalid("root update"));
            }
            continue;
        }
        nonroots += 1;
        let parent = sym.snode_parent[s];
        // Column-parallel extend-add requires distinct, in-range
        // destinations, each naming the corresponding child row.
        if parent <= s
            || parent >= ns
            || rel.len() != upd.len()
            || rel.windows(2).any(|p| p[0] >= p[1])
            || rel
                .iter()
                .zip(upd)
                .any(|(&off, &r)| front_index(sym, parent, off) != Some(r))
        {
            return Err(invalid("child assembly map"));
        }
    }
    if sym.snode_children.len() != nonroots {
        return Err(invalid("parent links"));
    }
    Ok(())
}

// The CSC value indices and new row/column coordinates must describe
// the same entries. An equal dimension and nnz count do not imply this.
pub(super) fn scatter(
    sym: &SymbolicLu,
    map: &UnsymPermMap,
    original: Option<(&CscMatrix, &[usize], &[usize])>,
) -> Result<(), LuError> {
    let n = sym.n;
    let lower = map.lower_val_map.len();
    let upper = map.upper_val_map.len();
    if map.n != n
        || lower.checked_add(upper) != Some(map.nnz_a)
        || !ranges(&map.lower_col_ptr, n, lower)
        || !ranges(&map.upper_row_ptr, n, upper)
        || map.lower_local_row.len() != lower
        || map.lower_new_row.len() != lower
        || map.upper_local_col.len() != upper
        || map.upper_new_col.len() != upper
    {
        return Err(invalid("scatter dimensions"));
    }
    let correct = |k: usize, r: usize, c: usize| {
        if k >= map.nnz_a {
            return false;
        }
        if let Some((a, pr, pc)) = original {
            let j = pc[c];
            a.col_ptr[j] <= k && k < a.col_ptr[j + 1] && a.row_idx[k] == pr[r]
        } else {
            true
        }
    };
    for s in 0..sym.num_supernodes {
        let own = sym.snode_own_cols(s);
        for j in own.clone() {
            for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
                let r = map.lower_new_row[p] as usize;
                if front_index(sym, s, map.lower_local_row[p] as usize) != Some(r)
                    || !correct(map.lower_val_map[p], r, j)
                {
                    return Err(invalid("lower scatter"));
                }
            }
            for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
                let c = map.upper_new_col[p] as usize;
                if c < own.end
                    || front_index(sym, s, map.upper_local_col[p] as usize) != Some(c)
                    || !correct(map.upper_val_map[p], j, c)
                {
                    return Err(invalid("upper scatter"));
                }
            }
        }
    }
    Ok(())
}

// The BTF scatter maps cover the diagonal blocks and all the entries
// above them. Check the original coordinates and the value-sharing
// shortcut without constructing a second copy of the decomposition.
pub(super) fn btf(
    a: &CscMatrix,
    btf: &crate::BtfDecomposition,
    plan: &super::klu_block::KluBlockPlan,
) -> Result<(), LuError> {
    use crate::ordering::btf::BtfBlock;
    let e = &plan.extracted;
    let n = a.n_cols;
    let upper = e.upper_val_map.len();
    if e.n != n
        || e.blocks.len() != btf.num_blocks
        || btf.block_offsets != e.block_offsets
        || btf.perm_r != e.perm_r
        || btf.perm_c != e.perm_c
        || e.perm_r.len() != n
        || e.perm_c.len() != n
        || e.perm_r.iter().chain(&e.perm_c).any(|&i| i >= n)
        || !ranges(&e.block_offsets, e.blocks.len(), n)
        || !ranges(&e.upper_col_ptr, n, upper)
        || e.upper_val.len() != upper
        || e.upper_row_idx.len() != upper
        || upper != e.nnz_upper
        || upper.checked_add(e.nnz_diag_blocks) != Some(a.nnz())
    {
        return Err(invalid("BTF dimensions"));
    }
    let share = !plan.source_values.is_empty() && plan.source_values == a.values;
    let mut seen = vec![false; a.nnz()];
    let mut check = |row: usize, col: usize, p: usize, v: f64| -> Result<(), LuError> {
        let c = e.perm_c[col];
        if p < a.col_ptr[c]
            || p >= a.col_ptr[c + 1]
            || a.row_idx[p] != e.perm_r[row]
            || std::mem::replace(&mut seen[p], true)
            || share && a.values[p] != v
        {
            return Err(invalid("BTF value map"));
        }
        Ok(())
    };
    for (id, b) in e.blocks.iter().enumerate() {
        let base = e.block_offsets[id];
        let end = e.block_offsets[id + 1];
        if b.block_id() != id || b.btf_offset() != base || b.dim() != end - base {
            return Err(invalid("BTF block layout"));
        }
        match b {
            BtfBlock::Singleton { val_idx, value, .. } => {
                if let Some(p) = *val_idx {
                    check(base, base, p, *value)?;
                } else if *value != 0. {
                    return Err(invalid("missing diagonal"));
                }
            }
            BtfBlock::Block {
                matrix, val_map, ..
            } => {
                if matrix.n_rows != matrix.n_cols || matrix.nnz() != val_map.len() {
                    return Err(invalid("BTF diagonal block"));
                }
                matrix.validate()?;
                for j in 0..matrix.n_cols {
                    for p in matrix.col_ptr[j]..matrix.col_ptr[j + 1] {
                        check(
                            base + matrix.row_idx[p],
                            base + j,
                            val_map[p],
                            matrix.values[p],
                        )?;
                    }
                }
            }
        }
        for j in base..end {
            for p in e.upper_col_ptr[j]..e.upper_col_ptr[j + 1] {
                if e.upper_row_idx[p] >= base {
                    return Err(invalid("BTF upper row"));
                }
                check(e.upper_row_idx[p], j, e.upper_val_map[p], e.upper_val[p])?;
            }
        }
    }
    if seen.contains(&false) {
        return Err(invalid("incomplete BTF value map"));
    }
    Ok(())
}

// Block adapters expose both Arcs publicly. A Weak keeps the allocation
// identity reserved without retaining the plan. Arc::make_mut must
// detach the value before it can be edited. Check a replacement once.
#[derive(Debug, Default)]
pub(super) struct BlockPlan {
    sym: Weak<SymbolicLu>,
    map: Weak<UnsymPermMap>,
}

impl BlockPlan {
    pub fn remember(&mut self, sym: &Arc<SymbolicLu>, map: &Arc<UnsymPermMap>) {
        self.sym = Arc::downgrade(sym);
        self.map = Arc::downgrade(map);
    }
    pub fn check(&mut self, sym: &Arc<SymbolicLu>, map: &Arc<UnsymPermMap>) -> Result<(), LuError> {
        if self.sym.as_ptr() != Arc::as_ptr(sym) || self.map.as_ptr() != Arc::as_ptr(map) {
            symbolic(sym)?;
            scatter(sym, map, None)?;
            let mut seen = vec![false; map.nnz_a];
            for &i in map.lower_val_map.iter().chain(&map.upper_val_map) {
                if std::mem::replace(&mut seen[i], true) {
                    return Err(invalid("duplicate scatter entry"));
                }
            }
            self.remember(sym, map);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::{
        fp32::{Fp32FactorWorkspace, factor_multifrontal_fp32, refactor_multifrontal_fp32},
        klu_block::LargeBlockFactor,
        multifrontal::{
            MultifrontalBlockFactor, factor_multifrontal_with_workspace, hybrid_analyze,
            hybrid_factor, refactor_multifrontal_values,
        },
        workspace::FactorWorkspace,
    };
    use crate::{
        BtfMode, LuOptions, OrderingStrategy, ScalingMode, parallel::DagPool,
        symbolic::analyze_symbolic,
    };

    fn opts() -> LuOptions {
        LuOptions {
            num_threads: 2,
            supernode_relax: 1,
            ordering: OrderingStrategy::Natural,
            btf: BtfMode::Off,
            scaling: ScalingMode::None,
            ..LuOptions::default()
        }
    }

    // Two trees with the same dimensions, entry counts, and nonzero diagonal.
    fn example(star: bool) -> (CscMatrix, SymbolicLu) {
        let mut r = vec![0, 1, 2, 3, 4];
        let mut c = r.clone();
        let mut v = vec![8.; 5];
        for i in 0..4 {
            let j = if star { 4 } else { i + 1 };
            r.extend([i, j]);
            c.extend([j, i]);
            v.extend([1., -2.]);
        }
        let a = CscMatrix::from_triplets(5, 5, &r, &c, &v).unwrap();
        let sym = analyze_symbolic(&a, None, &[0, 1, 2, 3, 4], &opts()).unwrap();
        (a, sym)
    }

    #[test]
    fn new_matrix_rebuilds_scatter_but_values_only_preserves_the_layout() {
        let pool = DagPool::new(2);
        let mut ws = FactorWorkspace::new();
        let (a, sa) = example(false);
        let (b, sb) = example(true);
        assert_eq!(a.nnz(), b.nnz());
        let h = hybrid_analyze(&a, &opts(), &pool).unwrap();
        assert!(hybrid_factor(&a, &h, &opts(), &pool).is_ok());
        assert!(hybrid_factor(&b, &h, &opts(), &pool).is_err());
        let first =
            factor_multifrontal_with_workspace(&a, &sa, None, &opts(), &pool, &mut ws).unwrap();
        ws.stash_factors(first);
        let f = factor_multifrontal_with_workspace(&b, &sb, None, &opts(), &pool, &mut ws).unwrap();
        let rhs = [1., 2., 3., 4., 5.];
        let mut x = [0.; 5];
        f.solve_into(&rhs, &mut x, &mut []).unwrap();
        assert!(b.backward_error(&x, &rhs) < 1e-14);
        ws.stash_factors(f);
        assert!(ws.has_perm_map());

        let pc = sb.postorder_perm.clone();
        let mut update = |sym: &SymbolicLu, pr: Vec<usize>| {
            refactor_multifrontal_values(
                &b.values,
                sym,
                pr,
                pc.clone(),
                vec![1.; 5],
                vec![1.; 5],
                &opts(),
                &pool,
                &mut ws,
            )
        };
        let mut duplicate = pc.clone();
        duplicate[1] = duplicate[0];
        assert!(update(&sb, duplicate).is_err());
        let mut edited = sb.clone();
        edited.assembly_map.child_rel_idx[0] = usize::MAX;
        assert!(update(&edited, pc.clone()).is_err());
        let mut edited = sb.clone();
        edited.snode_children[1] = edited.snode_children[0];
        assert!(update(&edited, pc.clone()).is_err());
        assert!(update(&sa, pc.clone()).is_err());
        let next = update(&sb, pc.clone()).unwrap();
        next.solve_into(&rhs, &mut x, &mut []).unwrap();
        assert!(b.backward_error(&x, &rhs) < 1e-14);
    }

    #[test]
    fn fp32_refactor_uses_private_scatter_size_and_checks_public_plan() {
        let pool = DagPool::new(2);
        let (a, sym) = example(false);
        let mut f =
            factor_multifrontal_fp32(&a, &sym, &MatchingResult::identity(5), &opts(), &pool)
                .unwrap();
        let mut ws = Fp32FactorWorkspace::with_threads(2);
        f.stats.nnz_a = 1;
        assert!(matches!(
            refactor_multifrontal_fp32(&[1.], &sym, &mut f, &opts(), &pool, &mut ws),
            Err(LuError::DimensionMismatch(_))
        ));
        let (_, other) = example(true);
        assert!(
            refactor_multifrontal_fp32(&a.values, &other, &mut f, &opts(), &pool, &mut ws).is_err()
        );
        let mut edited = sym.clone();
        edited.postorder_perm[2] = usize::MAX;
        assert!(
            refactor_multifrontal_fp32(&a.values, &edited, &mut f, &opts(), &pool, &mut ws)
                .is_err()
        );
        refactor_multifrontal_fp32(&a.values, &sym, &mut f, &opts(), &pool, &mut ws).unwrap();
    }

    #[test]
    fn hybrid_btf_rejects_a_different_pattern_before_sharing_values() {
        let pool = DagPool::new(2);
        let mut options = opts();
        options.btf = BtfMode::Force;
        // Two irreducible pairs and an upper entry whose row moves.
        let make = |row| {
            CscMatrix::from_triplets(
                4,
                4,
                &[0, 1, 0, 1, row, 2, 3, 2, 3],
                &[0, 0, 1, 1, 2, 2, 2, 3, 3],
                &[4., 1., 1., 3., 1., 5., 1., 2., 6.],
            )
            .unwrap()
        };
        let a = make(0);
        let b = make(1);
        assert_eq!(a.values, b.values);
        let h = hybrid_analyze(&a, &options, &pool).unwrap();
        assert!(matches!(
            h.plan,
            crate::numeric::multifrontal::HybridPlan::BtfKlu { .. }
        ));
        assert!(hybrid_factor(&a, &h, &options, &pool).is_ok());
        assert!(hybrid_factor(&b, &h, &options, &pool).is_err());
        let mut updated = a.clone();
        updated.values[0] += 1.;
        hybrid_factor(&updated, &h, &options, &pool).unwrap();
    }

    #[test]
    fn low_level_factorization_checks_options_and_missing_workspace() {
        let pool = DagPool::new(2);
        let (a, sym) = example(true);
        let mut options = opts();
        options.small_pivot_tol = f64::NAN;
        let mut ws = FactorWorkspace::new();
        assert!(matches!(
            factor_multifrontal_with_workspace(&a, &sym, None, &options, &pool, &mut ws),
            Err(LuError::InvalidOption(_))
        ));
        assert!(matches!(
            factor_multifrontal_fp32(&a, &sym, &MatchingResult::identity(5), &options, &pool),
            Err(LuError::InvalidOption(_))
        ));
        let f =
            factor_multifrontal_with_workspace(&a, &sym, None, &opts(), &pool, &mut ws).unwrap();
        // This is the state if taking the private map was followed by
        // an unwind before the normal return to the caller.
        ws.perm_map.take();
        assert!(matches!(
            refactor_multifrontal_values(
                &a.values,
                &sym,
                f.perm_r,
                f.perm_c,
                f.row_scale,
                f.col_scale,
                &opts(),
                &pool,
                &mut ws
            ),
            Err(LuError::InvalidOption(_))
        ));
    }

    #[test]
    fn replacement_block_plans_are_checked_after_copy_on_write() {
        let pool = DagPool::new(2);
        let (a, s) = example(true);
        let mut ws = FactorWorkspace::new();
        let factors =
            factor_multifrontal_with_workspace(&a, &s, None, &opts(), &pool, &mut ws).unwrap();
        let mut block = MultifrontalBlockFactor {
            symbolic: Arc::new(s),
            perm_map: Arc::new(ws.perm_map.take().unwrap()),
            factors,
            mc64_scaled: false,
            workspace: FactorWorkspace::new(),
        };
        block.refactor_values(&a.values, &opts(), &pool).unwrap();
        let idx = block.perm_map.lower_val_map[0];
        Arc::make_mut(&mut block.perm_map).lower_val_map[0] = a.nnz();
        assert!(block.refactor_values(&a.values, &opts(), &pool).is_err());
        let rhs = [1., 2., 3., 4., 5.];
        let mut x = [0.; 5];
        block.solve_into(&rhs, &mut x, &mut []).unwrap();
        assert!(a.backward_error(&x, &rhs) < 1e-14);
        Arc::make_mut(&mut block.perm_map).lower_val_map[0] = idx;
        block.refactor_values(&a.values, &opts(), &pool).unwrap();
        Arc::make_mut(&mut block.symbolic).max_front_dim = usize::MAX;
        assert!(block.refactor_values(&a.values, &opts(), &pool).is_err());
    }
}
