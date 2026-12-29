use crate::kernel::z::{extend_add, guard, panel, zgemv, ztrsv};
use crate::numeric::{
    multifrontal::{HybridAnalysis, HybridPlan, hybrid_analyze},
    workspace::{
        ACTIVE_CB_POOL_MAX_BYTES, AlignedFrontBuffer, DEFAULT_MAX_FRONT_BYTES, UnsymPermMap,
    },
};
use crate::ordering::btf::BtfBlock;
use crate::parallel::DagPool;
use crate::symbolic::SymbolicLu;
use crate::{
    C64 as Z, ComplexCscMatrix as Matrix, ComplexOp, LuError as E, LuOptions, LuStats,
    PrecisionMode,
};
use std::{cmp::Reverse, collections::BinaryHeap, sync::Mutex, time::Instant};

type Result<T> = std::result::Result<T, E>;
pub(super) fn breakdown() -> E {
    E::NumericalBreakdown("nonfinite complex arithmetic".into())
}
pub(super) fn shape() -> E {
    E::DimensionMismatch("complex matrix or vector shape mismatch".into())
}

pub struct ComplexLuSolver {
    pub(super) opts: LuOptions,
    pool: Option<DagPool>,
    analysis: Option<HybridAnalysis>,
    pub(super) matrix: Option<Matrix>,
    pub(super) factors: Option<Factors>,
    pub(super) stats: LuStats,
    pub(super) norms: [Option<f64>; 2],
}
impl ComplexLuSolver {
    pub fn new(opts: LuOptions) -> Self {
        Self {
            opts,
            pool: None,
            analysis: None,
            matrix: None,
            factors: None,
            stats: LuStats::default(),
            norms: [None; 2],
        }
    }
    pub fn n(&self) -> usize {
        self.stats.n
    }
    pub fn nnz(&self) -> usize {
        self.stats.nnz_a
    }
    pub fn stats(&self) -> &LuStats {
        &self.stats
    }
    pub fn options(&self) -> &LuOptions {
        &self.opts
    }
    pub fn is_analyzed(&self) -> bool {
        self.analysis.is_some()
    }
    pub fn is_factored(&self) -> bool {
        self.factors.is_some()
    }
    pub fn analyze_and_factor(a: &Matrix, opts: LuOptions) -> Result<Self> {
        let mut s = Self::new(opts);
        s.factor(a)?;
        Ok(s)
    }
    pub fn analyze(&mut self, a: &Matrix) -> Result<()> {
        let start = Instant::now();
        self.opts.validate()?;
        a.validate()?;
        if !a.is_square() {
            return Err(shape());
        }
        if self.opts.precision != PrecisionMode::Fp64 {
            return Err(E::InvalidOption("complex LU requires FP64".into()));
        }
        let pool = self
            .pool
            .get_or_insert_with(|| DagPool::new(self.opts.num_threads));
        let mag = a.magnitudes();
        let mut analysis = hybrid_analyze(&mag, &self.opts, pool)?;
        // A sparse input can still have very dense numerical reach after pivoting.
        // For large asymmetric systems with a complete, bounded symbolic envelope,
        // use the blocked updates rather than storing both indices and values for
        // every GP fill entry. Never override the symbolic OOM escape plan.
        if let HybridPlan::SparseGp { symbolic, .. } = &analysis.plan
            && symbolic.num_supernodes > 0
            && symbolic.n >= 4096
            && symbolic.est_nnz_l.saturating_add(symbolic.est_nnz_u)
                <= (1usize << 30) / size_of::<Z>()
            && symbolic.max_front_dim <= 4096
            && symbolic.est_flops >= 1e9
        {
            let (pr, pc) = crate::numeric::multifrontal::compose_postorder_perms(
                Some(&analysis.matching),
                &symbolic.postorder_perm,
            );
            let map = UnsymPermMap::build_par(
                &mag,
                &pr,
                &pc,
                &symbolic.snode_col_ptr,
                &symbolic.snode_row_ptr,
                &symbolic.snode_row_idx,
                pool,
            )?;
            let HybridPlan::SparseGp {
                symbolic,
                ordering_used,
                ..
            } = analysis.plan
            else {
                unreachable!()
            };
            analysis.plan = HybridPlan::Multifrontal {
                symbolic,
                ordering_used,
            };
            analysis.mf_perm_cache = Some((pr, pc, map));
        }
        let n = a.n();
        let mut stats = LuStats {
            n,
            nnz_a: a.nnz(),
            ordering_used: analysis.ordering_used,
            num_btf_blocks: usize::from(n > 0),
            max_btf_block: n,
            ..Default::default()
        };
        match &analysis.plan {
            HybridPlan::BtfKlu { btf, .. } => {
                stats.num_btf_blocks = btf.num_blocks;
                stats.num_singletons = btf.singletons;
                stats.max_btf_block = btf.max_block_size
            }
            HybridPlan::Multifrontal { symbolic, .. } => {
                stats.num_supernodes = symbolic.num_supernodes
            }
            _ => {}
        }
        self.matrix = Some(Matrix {
            col_ptr: mag.col_ptr,
            row_idx: mag.row_idx,
            n_rows: n,
            n_cols: n,
            values: a.values.clone(),
        });
        self.analysis = Some(analysis);
        self.factors = None;
        self.norms = [None; 2];
        stats.analyze_ms = start.elapsed().as_secs_f64() * 1000.;
        self.stats = stats;
        Ok(())
    }
    pub fn factor(&mut self, a: &Matrix) -> Result<()> {
        if let Some(old) = &self.matrix {
            if a.n() != old.n()
                || !a.is_square()
                || a.col_ptr != old.col_ptr
                || a.row_idx != old.row_idx
            {
                return Err(shape());
            }
        } else {
            self.analyze(a)?
        }
        self.factor_values(&a.values)
    }
    pub fn refactor_values(&mut self, v: &[Z]) -> Result<()> {
        self.factor_values(v)
    }
    pub fn factor_values(&mut self, v: &[Z]) -> Result<()> {
        let now = Instant::now();
        let a = self
            .matrix
            .as_mut()
            .ok_or_else(|| E::InvalidOption("analyze first".into()))?;
        if v.len() != a.nnz() {
            return Err(shape());
        }
        if v.iter().any(|z| !z.is_finite()) {
            return Err(E::InvalidMatrix("nonfinite complex value".into()));
        }
        self.factors = None;
        self.norms = [None; 2];
        a.values.copy_from_slice(v);
        let h = self.analysis.as_ref().unwrap();
        let pool = self.pool.as_ref().unwrap();
        let mut stats = LuStats {
            n: a.n(),
            nnz_a: a.nnz(),
            analyze_ms: self.stats.analyze_ms,
            num_btf_blocks: self.stats.num_btf_blocks,
            max_btf_block: self.stats.max_btf_block,
            num_singletons: self.stats.num_singletons,
            ordering_used: h.ordering_used,
            ..Default::default()
        };
        let fac = match &h.plan {
            HybridPlan::Multifrontal { symbolic, .. } => {
                let (pr, pc, map) = h.mf_perm_cache.as_ref().unwrap();
                mf(
                    symbolic,
                    map,
                    pr,
                    pc,
                    &h.matching.row_scale,
                    &h.matching.col_scale,
                    v,
                    &self.opts,
                    pool,
                    &mut stats,
                )?
            }
            HybridPlan::SparseGp { col_perm, .. } => gp(
                &a.col_ptr,
                &a.row_idx,
                v,
                col_perm,
                &h.matching.col_to_row,
                &h.matching.row_scale,
                &h.matching.col_scale,
                &self.opts,
                &mut stats,
            )?,
            HybridPlan::BtfKlu { plan, .. } => {
                let e = &plan.extracted;
                let singleton_scale = if self.opts.small_pivot_tol > 0. {
                    v.iter().map(|z| z.maxabs()).fold(0., f64::max)
                } else {
                    0.
                };
                let mut blocks = Vec::with_capacity(e.blocks.len());
                let mut task = 0;
                for block in &e.blocks {
                    let f = match block {
                        BtfBlock::Singleton { val_idx, .. } => {
                            let d = v
                                [val_idx.ok_or_else(|| E::Singular("missing singleton".into()))?];
                            let d = guard(d, singleton_scale, &self.opts, &mut stats.tiny_pivots)?;
                            stats.nnz_l += 1;
                            stats.nnz_u += 1;
                            Factors::One(d)
                        }
                        BtfBlock::Block {
                            matrix: m, val_map, ..
                        } => {
                            let data: Vec<_> = val_map.iter().map(|&i| v[i]).collect();
                            let q = &plan.task_col_perms[task];
                            task += 1;
                            if m.n_cols <= self.opts.btf_small_block_limit.min(65535) {
                                dense(m, &data, &self.opts, &mut stats)?
                            } else if let Some(pre) = h
                                .btf_pre_mf
                                .iter()
                                .find(|p| p.col_ptr_addr == m.col_ptr.as_ptr() as usize)
                            {
                                mf(
                                    &pre.symbolic,
                                    &pre.perm_map,
                                    &pre.perm_r,
                                    &pre.perm_c,
                                    &pre.row_scale,
                                    &pre.col_scale,
                                    &data,
                                    &self.opts,
                                    pool,
                                    &mut stats,
                                )?
                            } else {
                                let mut local = m.clone();
                                local.values = data.iter().map(|z| z.norm()).collect();
                                let scaling = crate::preproc::equilibrate::preprocess_matrix(
                                    &local,
                                    self.opts.scaling,
                                )?;
                                let id: Vec<_> = (0..m.n_cols).collect();
                                gp(
                                    &m.col_ptr,
                                    &m.row_idx,
                                    &data,
                                    q.as_ref().unwrap_or(&id),
                                    &scaling.col_to_row,
                                    &scaling.row_scale,
                                    &scaling.col_scale,
                                    &self.opts,
                                    &mut stats,
                                )?
                            }
                        }
                    };
                    blocks.push(f)
                }
                Factors::Btf {
                    blocks,
                    e: plan.extracted.clone(),
                    upper: e.upper_val_map.iter().map(|&i| v[i]).collect(),
                }
            }
        };
        stats.factor_ms = now.elapsed().as_secs_f64() * 1000.;
        self.stats = stats;
        self.factors = Some(fac);
        Ok(())
    }
    pub fn extract_lu_csc(&self) -> Option<(Matrix, Matrix)> {
        self.factors.as_ref()?.extract()
    }
}

pub(super) enum Factors {
    One(Z),
    Btf {
        blocks: Vec<Factors>,
        e: std::sync::Arc<crate::ordering::btf::BtfExtractedBlocks>,
        upper: Vec<Z>,
    },
    Panels {
        fronts: Vec<Front>,
        pr: Vec<usize>,
        pc: Vec<usize>,
        dr: Vec<f64>,
        dc: Vec<f64>,
    },
}
pub(super) struct Front {
    rows: Vec<usize>,
    cols: Vec<usize>,
    k: usize,
    l: Vec<Z>,
    u: Vec<Z>,
}
impl Front {
    fn record(&self, s: &mut LuStats) {
        s.nnz_l += self.l.len() - self.k * (self.k.saturating_sub(1)) / 2;
        s.nnz_u += self.u.len() + self.k * (self.k + 1) / 2;
        for j in 0..self.k {
            s.flops_factor += 8. * ((self.rows.len() - j - 1) * (self.cols.len() - j - 1)) as f64
        }
    }
    fn step(&self, y: &mut [Z], x: &mut [Z], scratch: &mut [Z], trans: bool, first: bool) {
        let (m, k) = (self.rows.len(), self.k);
        if k == 0 {
            return;
        }
        let (src, dst) = if trans {
            (&self.cols, &self.rows)
        } else {
            (&self.rows, &self.cols)
        };
        let (head, tail) = scratch.split_at_mut(k);
        for j in 0..k {
            head[j] = y[src[j]]
        }
        let op = if trans { ComplexOp::T } else { ComplexOp::N };
        if first {
            ztrsv(k, &self.l, m, head, !trans, op);
            tail[..src.len() - k].fill(Z::ZERO);
            if trans {
                zgemv(k, src.len() - k, &self.u, k, head, tail, op)
            } else {
                zgemv(m - k, k, &self.l[k..], m, head, tail, op)
            }
            for j in 0..k {
                y[src[j]] = head[j]
            }
            for j in k..src.len() {
                y[src[j]] += tail[j - k]
            }
        } else {
            for j in k..dst.len() {
                tail[j - k] = x[dst[j]]
            }
            if trans {
                zgemv(m - k, k, &self.l[k..], m, tail, head, op)
            } else {
                zgemv(k, dst.len() - k, &self.u, k, tail, head, op)
            }
            ztrsv(k, &self.l, m, head, trans, op);
            for j in 0..k {
                x[dst[j]] = head[j]
            }
        }
    }
}
impl Factors {
    pub(super) fn once(&self, b: &[Z], t: bool) -> Vec<Z> {
        let n = b.len();
        let mut out = vec![Z::ZERO; n];
        match self {
            Self::One(d) => out[0] = b[0] / *d,
            Self::Panels {
                fronts,
                pr,
                pc,
                dr,
                dc,
            } => {
                let (r, c, rs, cs) = if t {
                    (pc, pr, dc, dr)
                } else {
                    (pr, pc, dr, dc)
                };
                let mut y: Vec<_> = r.iter().map(|&i| b[i] * rs[i]).collect();
                let mut x = vec![Z::ZERO; n];
                let mut scratch = vec![
                    Z::ZERO;
                    fronts
                        .iter()
                        .map(|f| f.rows.len().max(f.cols.len()))
                        .max()
                        .unwrap_or(0)
                ];
                for f in fronts {
                    f.step(&mut y, &mut x, &mut scratch, t, true)
                }
                for f in fronts.iter().rev() {
                    f.step(&mut y, &mut x, &mut scratch, t, false)
                }
                for (j, &i) in c.iter().enumerate() {
                    out[i] = x[j] * cs[i]
                }
            }
            Self::Btf { blocks, e, upper } => {
                let (r, c) = if t {
                    (&e.perm_c, &e.perm_r)
                } else {
                    (&e.perm_r, &e.perm_c)
                };
                let mut y: Vec<_> = r.iter().map(|&i| b[i]).collect();
                for j in 0..blocks.len() {
                    let id = if t { j } else { blocks.len() - 1 - j };
                    let range = e.block_range(id);
                    if t {
                        for col in range.clone() {
                            for p in e.upper_col_ptr[col]..e.upper_col_ptr[col + 1] {
                                let v = y[e.upper_row_idx[p]];
                                y[col] -= upper[p] * v
                            }
                        }
                    }
                    match &blocks[id] {
                        Self::One(d) => y[range.start] /= *d,
                        block => {
                            let sol = block.once(&y[range.clone()], t);
                            y[range.clone()].copy_from_slice(&sol)
                        }
                    }
                    if !t {
                        for col in range {
                            let v = y[col];
                            for p in e.upper_col_ptr[col]..e.upper_col_ptr[col + 1] {
                                y[e.upper_row_idx[p]] -= upper[p] * v
                            }
                        }
                    }
                }
                for (j, &i) in c.iter().enumerate() {
                    out[i] = y[j]
                }
            }
        }
        out
    }
    fn extract(&self) -> Option<(Matrix, Matrix)> {
        let Self::Panels { fronts, pr, .. } = self else {
            return None;
        };
        let n = pr.len();
        let mut row = vec![0; n];
        let mut col = row.clone();
        let mut base = 0;
        for f in fronts {
            for i in 0..f.k {
                row[f.rows[i]] = base + i;
                col[f.cols[i]] = base + i
            }
            base += f.k
        }
        let mut l = (vec![], vec![], vec![]);
        let mut u = (vec![], vec![], vec![]);
        let push = |v: &mut (Vec<usize>, Vec<usize>, Vec<Z>), i, j, z| {
            v.0.push(i);
            v.1.push(j);
            v.2.push(z)
        };
        for f in fronts {
            for j in 0..f.k {
                let c = col[f.cols[j]];
                push(&mut l, c, c, Z::ONE);
                for i in 0..f.rows.len() {
                    let z = f.l[j * f.rows.len() + i];
                    if z != Z::ZERO {
                        push(if i > j { &mut l } else { &mut u }, row[f.rows[i]], c, z)
                    }
                }
                for i in f.k..f.cols.len() {
                    let z = f.u[(i - f.k) * f.k + j];
                    if z != Z::ZERO {
                        push(&mut u, c, col[f.cols[i]], z)
                    }
                }
            }
        }
        Some((
            Matrix::from_triplets(n, n, &l.0, &l.1, &l.2).ok()?,
            Matrix::from_triplets(n, n, &u.0, &u.1, &u.2).ok()?,
        ))
    }
}

fn dense(
    m: &crate::CscMatrix,
    data: &[Z],
    opts: &LuOptions,
    stats: &mut LuStats,
) -> Result<Factors> {
    let n = m.n_cols;
    let mut dr = vec![0f64; n];
    for (&r, z) in m.row_idx.iter().zip(data) {
        dr[r] = dr[r].max(z.maxabs())
    }
    for d in &mut dr {
        *d = 1. / d.max(f64::MIN_POSITIVE)
    }
    let mut a = vec![Z::ZERO; front_len(n, n)?];
    let mut scale = vec![0f64; n];
    for j in 0..n {
        for p in m.col_ptr[j]..m.col_ptr[j + 1] {
            let i = m.row_idx[p];
            let z = data[p] * dr[i];
            a[j * n + i] = z;
            scale[j] = scale[j].max(z.abs1())
        }
    }
    let id: Vec<_> = (0..n).collect();
    let mut rows = id.clone();
    let mut cols = id.clone();
    panel(
        &mut a,
        n,
        &mut rows,
        &mut cols,
        n,
        true,
        &scale,
        None,
        opts,
        &mut stats.tiny_pivots,
        None,
    )?;
    let f = Front {
        rows,
        cols,
        k: n,
        l: a,
        u: vec![],
    };
    f.record(stats);
    Ok(Factors::Panels {
        fronts: vec![f],
        pr: id.clone(),
        pc: id,
        dr,
        dc: vec![1.; n],
    })
}

// Left-looking Gilbert-Peierls. The min-heap discovers reachable pivots in
// topological order, even when a scatter finds a new pivot between two queued ones.
#[allow(clippy::too_many_arguments)]
fn gp(
    ptr: &[usize],
    idx: &[usize],
    v: &[Z],
    order: &[usize],
    matched_rows: &[usize],
    dr: &[f64],
    dc: &[f64],
    opts: &LuOptions,
    stats: &mut LuStats,
) -> Result<Factors> {
    let n = order.len();
    let mut row_max = unscaled_rows(opts, n);
    if let Some(rows) = &mut row_max {
        for (&i, z) in idx.iter().zip(v) {
            rows[i] = rows[i].max(z.maxabs());
        }
    }
    let mut pinv = vec![usize::MAX; n];
    let mut x = vec![Z::ZERO; n];
    let mut seen = vec![usize::MAX; n];
    let mut queue = BinaryHeap::new();
    let mut free = vec![];
    let mut fronts: Vec<Front> = Vec::with_capacity(n);
    for (k, &j) in order.iter().enumerate() {
        let mut scale = 0f64;
        macro_rules! touch {
            ($i:expr) => {
                if seen[$i] != k {
                    seen[$i] = k;
                    if pinv[$i] < k {
                        queue.push(Reverse(pinv[$i]))
                    } else {
                        free.push($i)
                    }
                }
            };
        }
        for p in ptr[j]..ptr[j + 1] {
            let i = idx[p];
            touch!(i);
            x[i] = v[p].scale(dr[i], dc[j]);
            scale = scale.max(x[i].maxabs())
        }
        while let Some(Reverse(h)) = queue.pop() {
            let f = &mut fronts[h];
            let r = f.rows[0];
            let val = x[r];
            x[r] = Z::ZERO;
            // The complex refactor rebuilds numeric reach. Exact cancellations
            // therefore need no structural placeholder or downstream scatter.
            if val == Z::ZERO {
                continue;
            }
            if !val.is_finite() {
                return Err(breakdown());
            }
            f.cols.push(j);
            f.u.push(val);
            for (&i, &a) in f.rows[1..].iter().zip(&f.l[1..]) {
                touch!(i);
                x[i] -= a * val
            }
        }
        let half = free.iter().any(|&i| x[i].abs1().is_infinite());
        let mag = |i: usize| {
            if half {
                (x[i] * 0.5).abs1()
            } else {
                x[i].abs1()
            }
        };
        let mut p = *free
            .first()
            .ok_or_else(|| E::Singular("empty sparse column".into()))?;
        for &i in &free {
            if !x[i].is_finite() {
                return Err(breakdown());
            }
            if mag(i) > mag(p) {
                p = i
            }
        }
        let diag = matched_rows[j];
        if diag < n
            && seen[diag] == k
            && pinv[diag] >= k
            && mag(diag) >= opts.pivot_tol * mag(p)
            && x[diag] != Z::ZERO
        {
            p = diag
        }
        if let Some(rows) = &row_max {
            scale = scale.min(rows[p]);
        }
        let d = guard(x[p], scale, opts, &mut stats.tiny_pivots)?;
        let mut rows = vec![p];
        let mut l = vec![d];
        pinv[p] = k;
        for i in free.drain(..) {
            if i != p && x[i] != Z::ZERO {
                let multiplier = x[i] / d;
                if !multiplier.is_finite() {
                    return Err(breakdown());
                }
                rows.push(i);
                l.push(multiplier)
            }
            x[i] = Z::ZERO
        }
        fronts.push(Front {
            rows,
            cols: vec![j],
            k: 1,
            l,
            u: vec![],
        });
    }
    for f in &fronts {
        f.record(stats)
    }
    Ok(Factors::Panels {
        fronts,
        pr: (0..n).collect(),
        pc: (0..n).collect(),
        dr: dr.to_vec(),
        dc: dc.to_vec(),
    })
}

// A large off-diagonal in an already eliminated row is not evidence
// of cancellation at a small pivot in an otherwise small row.
fn unscaled_rows(opts: &LuOptions, n: usize) -> Option<Vec<f64>> {
    (opts.scaling == crate::ScalingMode::None && opts.small_pivot_tol == 0.).then(|| vec![0.; n])
}
fn front_stride(n: usize) -> usize {
    let ld = n.next_multiple_of(4);
    if ld % 256 == 0 { ld + 4 } else { ld }
}
#[test]
fn front_strides_avoid_page_aliases() {
    for n in 1..=1024 {
        let ld = front_stride(n);
        assert!(ld >= n && ld <= n + 7 && ld % 4 == 0 && ld % 256 != 0);
    }
}
fn front_len(ld: usize, n: usize) -> Result<usize> {
    ld.checked_mul(n)
        .filter(|&v| v <= DEFAULT_MAX_FRONT_BYTES / size_of::<Z>())
        .ok_or_else(|| E::AllocationFailed("complex front exceeds byte cap".into()))
}
struct Contribution {
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Vec<Z>,
}
#[allow(clippy::too_many_arguments)]
fn mf(
    sym: &SymbolicLu,
    map: &UnsymPermMap,
    pr: &[usize],
    pc: &[usize],
    dr: &[f64],
    dc: &[f64],
    v: &[Z],
    opts: &LuOptions,
    pool: &DagPool,
    stats: &mut LuStats,
) -> Result<Factors> {
    let ns = sym.num_supernodes;
    let mut scale = vec![0f64; sym.n];
    let mut row_max = unscaled_rows(opts, sym.n);
    let entry = |i: usize, j: usize, p: usize| v[p].scale(dr[pr[i]], dc[pc[j]]);
    let mut lower = Vec::with_capacity(map.lower_val_map.len());
    let mut upper = Vec::with_capacity(map.upper_val_map.len());
    for j in 0..sym.n {
        for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
            let i = map.lower_new_row[p] as usize;
            let z = entry(i, j, map.lower_val_map[p]);
            if let Some(rows) = &mut row_max {
                rows[i] = rows[i].max(z.maxabs());
            }
            scale[j] = scale[j].max(z.maxabs());
            lower.push(z)
        }
        for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
            let i = map.upper_new_col[p] as usize;
            let z = entry(j, i, map.upper_val_map[p]);
            scale[i] = scale[i].max(z.maxabs());
            if let Some(rows) = &mut row_max {
                rows[j] = rows[j].max(z.maxabs());
            }
            upper.push(z)
        }
    }
    if lower.iter().chain(&upper).any(|z| !z.is_finite()) {
        return Err(breakdown());
    }
    let slots: Vec<_> = (0..ns)
        .map(|_| Mutex::new(None::<(Front, Option<Contribution>, usize, usize)>))
        .collect();
    let error = Mutex::new(None);
    let buffers = Mutex::new(Vec::<AlignedFrontBuffer>::new());
    let run = |s: usize| -> Result<()> {
        let own = sym.snode_own_cols(s);
        let base = own.len();
        let mut rows: Vec<_> = own.clone().collect();
        let mut cols = rows.clone();
        let mut kids = vec![];
        for &child in sym.snode_children_of(s) {
            let mut slot = slots[child].lock().unwrap();
            let cb = slot.as_mut().unwrap().1.take().unwrap();
            let offset = rows.len();
            rows.extend_from_slice(&cb.rows);
            cols.extend_from_slice(&cb.cols);
            kids.push((child, offset, cb))
        }
        let count = rows.len();
        let extra = count - base;
        rows.extend_from_slice(sym.snode_update_rows(s));
        cols.extend_from_slice(sym.snode_update_rows(s));
        let n = rows.len();
        let ld = front_stride(n);
        let len = front_len(ld, n)?;
        let mut slab = buffers.lock().unwrap().pop().unwrap_or_default();
        let fresh = slab.try_ensure_len_with_status(2 * len, DEFAULT_MAX_FRONT_BYTES)?;
        // AlignedFrontBuffer owns initialized pairs of f64 and outlives this unique view.
        let a = unsafe {
            std::slice::from_raw_parts_mut(slab.as_mut_slice().as_mut_ptr().cast::<Z>(), len)
        };
        if !fresh {
            a.fill(Z::ZERO)
        }
        let shift = |i: usize| if i < base { i } else { i + extra };
        for (local, j) in own.enumerate() {
            for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
                a[local * ld + shift(map.lower_local_row[p] as usize)] += lower[p]
            }
            for p in map.upper_row_ptr[j]..map.upper_row_ptr[j + 1] {
                a[shift(map.upper_local_col[p] as usize) * ld + local] += upper[p]
            }
        }
        for (c, offset, cb) in kids {
            let ids: Vec<_> = (offset..offset + cb.rows.len())
                .chain(sym.rel_map_of(c).iter().copied().map(shift))
                .collect();
            let dim = ids.len();
            for (j, &col) in ids.iter().enumerate() {
                let mut i = 0;
                while i < dim {
                    let start = i;
                    i += 1;
                    while i < dim && ids[i] == ids[i - 1] + 1 {
                        i += 1
                    }
                    let d = col * ld + ids[start];
                    extend_add(
                        &mut a[d..d + i - start],
                        &cb.data[j * dim + start..j * dim + i],
                    )
                }
            }
        }
        let mut tiny = 0;
        let k = panel(
            a,
            ld,
            &mut rows,
            &mut cols,
            count,
            sym.is_root(s),
            &scale,
            row_max.as_deref(),
            opts,
            &mut tiny,
            Some(pool),
        )?;
        let mut l = Vec::with_capacity(n * k);
        let mut u = Vec::with_capacity(k * (n - k));
        let mut data = Vec::with_capacity((n - k) * (n - k));
        for j in 0..n {
            let col = &a[j * ld..j * ld + n];
            if col.iter().any(|z| !z.is_finite()) {
                return Err(breakdown());
            }
            if j < k {
                l.extend_from_slice(col)
            } else {
                u.extend_from_slice(&col[..k]);
                data.extend_from_slice(&col[k..])
            }
        }
        let cb = Contribution {
            rows: rows[k..count].to_vec(),
            cols: cols[k..count].to_vec(),
            data,
        };
        let mut free = buffers.lock().unwrap();
        if free
            .iter()
            .map(AlignedFrontBuffer::capacity_bytes)
            .sum::<usize>()
            + slab.capacity_bytes()
            <= ACTIVE_CB_POOL_MAX_BYTES
        {
            free.push(slab)
        }
        drop(free);
        *slots[s].lock().unwrap() = Some((
            Front {
                rows,
                cols,
                k,
                l,
                u,
            },
            Some(cb),
            count - k,
            tiny,
        ));
        Ok(())
    };
    let task = |s| {
        if error.lock().unwrap().is_none() {
            if let Err(e) = run(s) {
                *error.lock().unwrap() = Some(e)
            }
        }
    };
    if sym.est_flops < 1e6 || pool.num_threads() == 1 {
        for s in 0..ns {
            run(s)?
        }
    } else {
        pool.execute_tree_dag(
            ns,
            &sym.snode_parent,
            &sym.snode_children_ptr,
            &sym.snode_children,
            &sym.subtree_flops,
            task,
        )
    }
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    stats.num_supernodes += ns;
    let fronts = slots
        .into_iter()
        .map(|slot| {
            let (f, _, delay, tiny) = slot.into_inner().unwrap().unwrap();
            stats.delayed_pivots += delay;
            stats.tiny_pivots += tiny;
            f.record(stats);
            f
        })
        .collect();
    Ok(Factors::Panels {
        fronts,
        pr: pr.to_vec(),
        pc: pc.to_vec(),
        dr: dr.to_vec(),
        dc: dc.to_vec(),
    })
}
