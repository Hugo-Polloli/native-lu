use crate::kernel::z::{
    C32, Coefficients, Stored, SymmetricScalar, extend_add, gemv_par, guard, panel_from,
    rhs::{self, Row},
    symmetric_panel, trsv_par,
};
use crate::numeric::{
    assembly,
    multifrontal::{HybridAnalysis, HybridPlan, MapSeg, RelMapPlan, hybrid_analyze_canonical},
    workspace::{
        ACTIVE_CB_POOL_MAX_BYTES, AlignedFrontBuffer, DEFAULT_MAX_FRONT_BYTES, LargeFrontPool,
        UnsymPermMap,
    },
};
use crate::ordering::btf::BtfBlock;
use crate::parallel::{DagPool, for_chunks_mut};
use crate::symbolic::SymbolicLu;
use crate::{
    ActualPrecision, C64 as Z, ComplexCscMatrix as Matrix, ComplexOp, LuError as E, LuOptions,
    LuStats, PrecisionMode,
};
use std::{
    any::TypeId,
    cmp::Reverse,
    collections::BinaryHeap,
    sync::{Mutex, OnceLock},
    time::Instant,
};

#[path = "tree_solve.rs"]
mod tree_solve;
use tree_solve::TreeSolve;
type Result<T> = std::result::Result<T, E>;
pub(super) fn breakdown() -> E {
    E::NumericalBreakdown("nonfinite complex arithmetic".into())
}
pub(super) fn shape() -> E {
    E::DimensionMismatch("complex matrix or vector shape mismatch".into())
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum FactorPath {
    Requested,
    Double,
    General,
}

pub struct ComplexLuSolver {
    pub(super) opts: LuOptions,
    pub(super) pool: Option<DagPool>,
    analysis: Option<HybridAnalysis>,
    pub(super) matrix: Option<Matrix>,
    pub(super) factors: Option<Factors>,
    pub(super) stats: LuStats,
    pub(super) norms: [Option<f64>; 2],
    // If even refined solves missed their target, keep the full
    // precision factorization policy until the next successful analysis.
    pub(super) mixed_solve_failed: bool,
}

fn fill_magnitudes(mag: &mut [f64], values: &[Z], pool: &DagPool) -> Result<()> {
    if mag.len() != values.len() {
        return Err(shape());
    }
    let block = (values.len() / (pool.num_threads() * 4)).max(32768);
    let overflow = OnceLock::new();
    for_chunks_mut(pool, mag, block, |off, dst| {
        for (m, z) in dst.iter_mut().zip(&values[off..]) {
            *m = z.norm();
            if !m.is_finite() {
                let _ = overflow.set(());
                break;
            }
        }
    });
    if overflow.get().is_some() {
        return Err(E::InvalidMatrix("nonfinite complex entry magnitude".into()));
    }
    Ok(())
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
            mixed_solve_failed: false,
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
        a.validate()?;
        if !a.is_square() {
            return Err(shape());
        }
        let mag = crate::CscMatrix {
            n_rows: a.n_rows,
            n_cols: a.n_cols,
            col_ptr: a.col_ptr.clone(),
            row_idx: a.row_idx.clone(),
            values: vec![0.; a.nnz()],
        };
        self.analyze_canonical(mag, &a.values, start)
    }
    // The FFI canonicalizer has already verified the CSC structure, reduced
    // duplicates and allocated the real array. Reuse it for ordering instead
    // of building a second copy of both indices and values.
    pub(crate) fn analyze_canonical(
        &mut self,
        mut mag: crate::CscMatrix,
        values: &[Z],
        start: Instant,
    ) -> Result<()> {
        self.opts.validate()?;
        let n = mag.n_cols;
        if n != mag.n_rows || values.len() != mag.nnz() {
            return Err(shape());
        }
        let pool = self
            .pool
            .get_or_insert_with(|| DagPool::new(self.opts.num_threads));
        fill_magnitudes(&mut mag.values, values, pool)?;
        let mut analysis = hybrid_analyze_canonical(&mag, &self.opts, pool, None)?;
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
        let mut stats = LuStats {
            n,
            nnz_a: values.len(),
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
            values: values.to_vec(),
        });
        self.analysis = Some(analysis);
        self.mixed_solve_failed = false;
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
            .as_ref()
            .ok_or_else(|| E::InvalidOption("analyze first".into()))?;
        if v.len() != a.nnz() {
            return Err(shape());
        }
        if v.iter().any(|z| !z.is_finite()) {
            return Err(E::InvalidMatrix("nonfinite complex value".into()));
        }
        self.factor_canonical(v, now)
    }

    // The FFI path already checked finiteness, including duplicate sums.
    // Keep an owned copy so future residuals never borrow foreign memory.
    pub(crate) fn factor_canonical(&mut self, v: &[Z], now: Instant) -> Result<()> {
        let a = self
            .matrix
            .as_mut()
            .ok_or_else(|| E::InvalidOption("analyze first".into()))?;
        if v.len() != a.nnz() {
            return Err(shape());
        }
        let pool = self.pool.as_ref().unwrap();
        let size = (v.len() / (pool.num_threads() * 2)).max(131072);
        for_chunks_mut(pool, &mut a.values, size, |off, chunk| {
            chunk.copy_from_slice(&v[off..off + chunk.len()]);
        });
        self.factor_stored(now, FactorPath::Requested)
    }
    pub(super) fn factor_stored(&mut self, now: Instant, path: FactorPath) -> Result<()> {
        let a = self.matrix.as_ref().unwrap();
        let v = &a.values;
        let prior = match self.factors.take() {
            Some(Factors::Panels { fronts, .. })
                if matches!(
                    &self.analysis.as_ref().unwrap().plan,
                    HybridPlan::Multifrontal { .. }
                ) =>
            {
                fronts
            }
            _ => Vec::new(),
        };
        self.norms = [None; 2];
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
        // From here on a failure leaves this handle analyzed but unfactored.
        // Never expose timings, counts or precision from stale factors.
        self.stats = stats.clone();
        let mixed = self.opts.precision == PrecisionMode::Fp32Ir;
        let use_single = mixed
            && !self.mixed_solve_failed
            && path == FactorPath::Requested
            && self.opts.ir_max_iters > 0
            && self.opts.small_pivot_tol == 0.
            // When U is stored scaled down, one subnormal rounding
            // error is 2^-150. Allow margin for two components and a
            // multiplier no larger than sqrt(2)/pivot_tol.
            && self.opts.pivot_tol >= 1. / ((1u64<<22) as f64)
            && matches!(&h.plan, HybridPlan::Multifrontal { .. });
        stats.precision_used = if use_single {
            ActualPrecision::Fp32
        } else if mixed {
            ActualPrecision::Fp64Fallback
        } else {
            ActualPrecision::Fp64
        };
        let fac = match &h.plan {
            HybridPlan::Multifrontal { symbolic, .. } => {
                let (pr, pc, map) = h.mf_perm_cache.as_ref().unwrap();
                let (dr, dc) = (&h.matching.row_scale, &h.matching.col_scale);
                let kind = if path != FactorPath::General
                    && self.opts.small_pivot_tol == 0.
                    && pr == pc
                    && (dr == dc
                        || (matches!(
                            self.opts.scaling,
                            crate::ScalingMode::Auto | crate::ScalingMode::Ruiz
                        ) && dr
                            .iter()
                            .zip(dc)
                            .all(|(&x, &y)| (x - y).abs() <= 1e-8 * x.min(y))))
                {
                    let tol = if self.opts.ir_max_iters > 0
                        && self.opts.scaling == crate::ScalingMode::Auto
                    {
                        (16. * f64::EPSILON).min(self.opts.ir_tol * 0.1)
                    } else {
                        0.
                    };
                    symmetry(&a.col_ptr, &a.row_idx, v, dr, tol)
                } else {
                    Symmetry::General
                };
                let mut effective_dc = std::borrow::Cow::Borrowed(dc.as_slice());
                let adjoint = if kind == Symmetry::General
                    && path != FactorPath::General
                    && pr == pc
                    && self.opts.small_pivot_tol == 0.
                {
                    // Ruiz scales may differ by a few ulps between the two
                    // axes. When a Hermitian block uses a common scale,
                    // all its general ancestors and the solve must also
                    // use that exact column scale.
                    let scales_agree = matches!(
                        self.opts.scaling,
                        crate::ScalingMode::Auto | crate::ScalingMode::Ruiz
                    );
                    let mut common = std::borrow::Cow::Borrowed(dc.as_slice());
                    if scales_agree && dr != dc {
                        common = std::borrow::Cow::Owned(
                            dr.iter()
                                .zip(dc)
                                .map(|(&x, &y)| {
                                    if (x - y).abs() <= 1e-8 * x.min(y) {
                                        x
                                    } else {
                                        y
                                    }
                                })
                                .collect(),
                        );
                    }
                    let blocks =
                        hermitian_subtrees(symbolic, pc, &a.col_ptr, &a.row_idx, v, dr, &common);
                    if !blocks.is_empty() {
                        effective_dc = common;
                    }
                    blocks
                } else {
                    Vec::new()
                };
                let attempt = mf(
                    symbolic,
                    map,
                    pr,
                    pc,
                    &h.matching.row_scale,
                    &effective_dc,
                    kind,
                    &adjoint,
                    &a.col_ptr,
                    &a.row_idx,
                    v,
                    prior,
                    &self.opts,
                    pool,
                    &mut stats,
                );
                if attempt.is_err()
                    && (use_single || kind != Symmetry::General || !adjoint.is_empty())
                {
                    // A failed single-precision attempt does not rule out
                    // double-precision LDL^T. A failed LDL^T always retries LU.
                    let retry = if use_single {
                        FactorPath::Double
                    } else {
                        FactorPath::General
                    };
                    return self.factor_stored(now, retry);
                }
                attempt?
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
                                    Symmetry::General,
                                    &[],
                                    &m.col_ptr,
                                    &m.row_idx,
                                    &data,
                                    Vec::new(),
                                    &self.opts,
                                    pool,
                                    &mut stats,
                                )?
                            } else {
                                let mut local = m.clone();
                                fill_magnitudes(&mut local.values, &data, pool)?;
                                let scaling = crate::preproc::equilibrate::preprocess_matrix_with_workspace_and_pool(
                                    &local,
                                    self.opts.scaling,
                                    &mut crate::preproc::Mc64Workspace::new(),
                                    Some(pool),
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
        if crate::symbolic::profile_enabled() {
            let mut s = PanelStorage::default();
            fac.panel_footprint(&mut s);
            eprintln!(
                "[native-lu complex] stored_entries={} panel_bytes={} capacity_bytes={} precision={:?}",
                s.entries, s.bytes, s.capacity, stats.precision_used
            );
        }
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
        tree: Option<Box<TreeSolve>>,
        symmetric_input: Symmetry,
        pr: Vec<usize>,
        pc: Vec<usize>,
        dr: Vec<f64>,
        dc: Vec<f64>,
    },
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Upper {
    Stored,
    // The diagonal of L holds D. The unit diagonal of L is implicit.
    Transpose, // U = D L^T
    Adjoint,   // U = D L^H with real D
}

// Each front owns both panels in its native format. The strict lower
// part of the first panel stores S L. Its other entries and the second
// panel store q/S times U or D. S is a compile-time constant for each
// scalar. The binary multiplier S/q follows the current factorization.
struct PanelPair<T> {
    l: Vec<T>,
    u: Vec<T>,
    upper_factor: f64,
}
impl<T: Stored> PanelPair<T> {
    fn triangular(&self, lower: bool) -> Coefficients<'_, T> {
        Coefficients::new(
            &self.l,
            if lower {
                1. / T::L_SCALE
            } else {
                self.upper_factor
            },
        )
    }
    fn rectangle(&self) -> Coefficients<'_, T> {
        Coefficients::new(&self.u, self.upper_factor)
    }
    fn apply<R: RightHandSide>(
        &self,
        head: &mut [R],
        tail: &mut [R],
        ld: usize,
        t: bool,
        first: bool,
        diag: bool,
        pool: Option<&DagPool>,
    ) {
        let lower = first != t;
        let tri = self.triangular(lower);
        if diag {
            let d = self.triangular(false);
            for (j, h) in head.iter_mut().enumerate() {
                h.divide(d.at(j * (ld + 1)));
            }
        }
        let (off, stride) = if lower {
            (tri.slice(head.len()..), ld)
        } else {
            (self.rectangle(), head.len())
        };
        if first {
            R::triangular(tri, ld, head, lower, t, pool);
            R::update(off, stride, head, tail, t, pool);
        } else {
            R::update(off, stride, tail, head, t, pool);
            R::triangular(tri, ld, head, lower, t, pool);
        }
    }
}

enum Saved {
    Packed(PanelPair<Z>),
    Real(PanelPair<f64>),
    Single(PanelPair<C32>),
    SingleReal(PanelPair<f32>),
}

macro_rules! with_panel {
    ($saved:expr,$p:ident,$f:expr) => {
        match $saved {
            Saved::Packed($p) => $f,
            Saved::Real($p) => $f,
            Saved::Single($p) => $f,
            Saved::SingleReal($p) => $f,
        }
    };
}
impl Saved {
    fn complex(l: Vec<Z>, u: Vec<Z>) -> Self {
        Self::Packed(PanelPair {
            l,
            u,
            upper_factor: 1.,
        })
    }
    fn entry(&self, i: usize, lower: bool) -> Z {
        with_panel!(self, p, p.triangular(lower).at(i))
    }
    fn upper(&self, i: usize) -> Z {
        with_panel!(self, p, p.rectangle().at(i))
    }
    #[cfg(test)]
    fn weaken_pivot(&mut self) {
        fn weaken<T: Entry>(p: &mut PanelPair<T>) {
            p.l[0] = T::from_entry(p.l[0].wide() * 0.25);
        }
        with_panel!(self, p, weaken(p))
    }
}

// Both the vector and short row-panel solves share the same gather,
// scatter and conjugation, independent of the stored coefficient type.
trait RightHandSide: Copy + Default + std::ops::AddAssign {
    fn conjugate(self) -> Self;
    fn divide(&mut self, d: Z);
    fn triangular<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &mut [Self],
        lower: bool,
        t: bool,
        pool: Option<&DagPool>,
    );
    fn update<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &[Self],
        y: &mut [Self],
        t: bool,
        pool: Option<&DagPool>,
    );
}
impl RightHandSide for Z {
    fn conjugate(self) -> Self {
        self.conj()
    }
    fn divide(&mut self, d: Z) {
        *self /= d;
    }
    fn triangular<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &mut [Self],
        lower: bool,
        t: bool,
        pool: Option<&DagPool>,
    ) {
        trsv_par(
            x.len(),
            a,
            ld,
            x,
            lower,
            if t { ComplexOp::T } else { ComplexOp::N },
            pool,
        )
    }
    fn update<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &[Self],
        y: &mut [Self],
        t: bool,
        pool: Option<&DagPool>,
    ) {
        let (m, n, op) = if t {
            (x.len(), y.len(), ComplexOp::T)
        } else {
            (y.len(), x.len(), ComplexOp::N)
        };
        gemv_par(m, n, a, ld, x, y, op, pool)
    }
}
impl<const W: usize> RightHandSide for Row<W> {
    fn conjugate(self) -> Self {
        Row(self.0.map(Z::conj))
    }
    fn divide(&mut self, d: Z) {
        Row::divide(self, d);
    }
    fn triangular<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &mut [Self],
        lower: bool,
        t: bool,
        pool: Option<&DagPool>,
    ) {
        rhs::triangular(a, ld, x, lower, t, pool)
    }
    fn update<T: Stored>(
        a: Coefficients<'_, T>,
        ld: usize,
        x: &[Self],
        y: &mut [Self],
        t: bool,
        pool: Option<&DagPool>,
    ) {
        rhs::update(a, ld, x, y, t, pool)
    }
}

pub(super) struct Front {
    rows: Vec<usize>,
    cols: Vec<usize>,
    k: usize,
    upper: Upper,
    real: bool,
    saved: Saved,
}
impl Front {
    fn record(&self, s: &mut LuStats) {
        s.nnz_l += self.k * self.rows.len() - self.k * (self.k.saturating_sub(1)) / 2;
        s.nnz_u += self.k * (self.cols.len() - self.k) + self.k * (self.k + 1) / 2;
        for j in 0..self.k {
            let m = self.rows.len() - j - 1;
            // Real subtrees execute one real multiply-add per entry.
            // A complex multiply-add accounts for four such pairs.
            let weight = if self.real { 1.0 } else { 4.0 };
            s.flops_factor += if self.upper != Upper::Stored {
                weight * (m * (m + 1)) as f64
            } else {
                2. * weight * (m * (self.cols.len() - j - 1)) as f64
            };
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn step<R: RightHandSide>(
        &self,
        y: &mut [R],
        x: &mut [R],
        scratch: &mut [R],
        trans: bool,
        first: bool,
        maps: Option<(&[u32], &[u32])>,
        pool: Option<&DagPool>,
    ) {
        let (m, k) = (self.rows.len(), self.k);
        if k == 0 {
            return;
        }
        // For LDL^H, a normal solve conjugates the second triangular
        // solve. A transpose instead conjugates the first one. Apply
        // conjugation at the gather/scatter boundaries, never to L.
        let conjugate = self.upper == Upper::Adjoint && trans == first;
        let convert = |v: R| if conjugate { v.conjugate() } else { v };
        let trans = if self.upper != Upper::Stored {
            !first
        } else {
            trans
        };
        let (src, dst) = if trans {
            (&self.cols, &self.rows)
        } else {
            (&self.rows, &self.cols)
        };
        let source = |j: usize| maps.map_or(src[j], |(rows, _)| rows[src[j]] as usize);
        let destination = |j: usize| maps.map_or(dst[j], |(_, cols)| cols[dst[j]] as usize);
        let n = if first { src.len() } else { dst.len() };
        let (head, tail) = scratch[..n].split_at_mut(k);
        for j in 0..k {
            head[j] = convert(y[source(j)]);
        }
        if first {
            tail.fill(R::default());
        } else {
            for j in k..n {
                tail[j - k] = convert(x[destination(j)]);
            }
        }
        let diag = self.upper != Upper::Stored && !first;
        with_panel!(
            &self.saved,
            p,
            p.apply(head, tail, m, trans, first, diag, pool)
        );
        if first {
            for j in 0..k {
                y[source(j)] = convert(head[j]);
            }
            for j in k..n {
                y[source(j)] += convert(tail[j - k]);
            }
        } else {
            for j in 0..k {
                x[destination(j)] = convert(head[j]);
            }
        }
    }
}

// Panel payload and retained capacity exclude indices, workspace,
// off-diagonal BTF entries and standalone singleton pivots.
#[derive(Default)]
struct PanelStorage {
    entries: usize,
    bytes: usize,
    capacity: usize,
}
impl PanelStorage {
    fn record<T>(&mut self, p: &PanelPair<T>) {
        let n = p.l.len() + p.u.len();
        self.entries += n;
        self.bytes += n * size_of::<T>();
        self.capacity += (p.l.capacity() + p.u.capacity()) * size_of::<T>();
    }
}

impl Factors {
    fn panel_footprint(&self, usage: &mut PanelStorage) {
        match self {
            Self::One(_) => {}
            Self::Btf { blocks, .. } => {
                for b in blocks {
                    b.panel_footprint(usage);
                }
            }
            Self::Panels { fronts, .. } => {
                for f in fronts {
                    with_panel!(&f.saved, p, usage.record(p));
                }
            }
        }
    }
    pub(super) fn is_symmetric(&self) -> bool {
        matches!(
            self,
            Self::Panels {
                symmetric_input: Symmetry::Exact,
                ..
            }
        )
    }
    // For narrow blocks, keep all RHS values of a variable together.
    // The tree scheduler can now use its scalar index maps unchanged.
    fn solve_rows<const W: usize>(&self, b: &[Z], t: bool, out: &mut [Z], pool: &DagPool) {
        let Self::Panels {
            fronts,
            tree,
            pr,
            pc,
            dr,
            dc,
            ..
        } = self
        else {
            unreachable!()
        };
        let (r, c, rs, cs) = if t {
            (pc, pr, dc, dr)
        } else {
            (pr, pc, dr, dc)
        };
        let n = r.len();
        let mut y = vec![Row::<W>::default(); n];
        let mut x = vec![Row::<W>::default(); n];
        let chunk = n.div_ceil(pool.num_threads()).max(2048);
        for_chunks_mut(pool, &mut y, chunk, |off, part| {
            for (row, &i) in part.iter_mut().zip(&r[off..]) {
                row.0 = std::array::from_fn(|j| b[j * n + i] * rs[i]);
            }
        });
        let max_dim = fronts
            .iter()
            .map(|f| f.rows.len().max(f.cols.len()))
            .max()
            .unwrap_or(0);
        let mut scratch = vec![Row::default(); max_dim];
        if let Some(tree) = tree.as_ref().filter(|s| s.fits::<Row<W>>()) {
            tree.solve_rows(
                fronts,
                &mut y,
                &mut x,
                &mut scratch,
                t,
                pool,
                Front::step::<Row<W>>,
            );
        } else {
            for f in fronts {
                f.step(&mut y, &mut x, &mut scratch, t, true, None, Some(pool));
            }
            for f in fronts.iter().rev() {
                f.step(&mut y, &mut x, &mut scratch, t, false, None, Some(pool));
            }
        }
        // Keep writes disjoint even for nontrivial row and column pivot maps.
        for_chunks_mut(pool, out, n, |off, part| {
            for (j, col) in part.chunks_mut(n).enumerate() {
                for (row, &i) in x.iter().zip(c) {
                    col[i] = row.0[off / n + j] * cs[i];
                }
            }
        });
    }

    pub(super) fn initial_solve(
        &self,
        b: &[Z],
        width: usize,
        t: bool,
        out: &mut [Z],
        pool: &DagPool,
    ) {
        let n = b.len() / width;
        let mut start = 0;
        if matches!(self, Self::Panels { .. }) {
            while width - start >= 8 {
                let range = start * n..(start + 8) * n;
                self.solve_rows::<8>(&b[range.clone()], t, &mut out[range], pool);
                start += 8;
            }
            if width - start >= 4 {
                let range = start * n..(start + 4) * n;
                self.solve_rows::<4>(&b[range.clone()], t, &mut out[range], pool);
                start += 4;
            }
        }
        for (col, dst) in b[start * n..].chunks(n).zip(out[start * n..].chunks_mut(n)) {
            dst.copy_from_slice(&self.once_with_pool(col, t, Some(pool)));
        }
    }

    pub(super) fn once_with_pool(&self, b: &[Z], t: bool, pool: Option<&DagPool>) -> Vec<Z> {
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
                tree,
                ..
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
                if let (Some(tree), Some(pool)) = (tree, pool) {
                    tree.solve(fronts, &mut y, &mut x, &mut scratch, t, pool);
                } else {
                    for f in fronts {
                        f.step(&mut y, &mut x, &mut scratch, t, true, None, pool)
                    }
                    for f in fronts.iter().rev() {
                        f.step(&mut y, &mut x, &mut scratch, t, false, None, pool)
                    }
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
                            let sol = block.once_with_pool(&y[range.clone()], t, pool);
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
                if f.upper != Upper::Stored {
                    let d = f.saved.entry(j * (f.rows.len() + 1), false);
                    push(&mut u, c, c, d);
                    for i in j + 1..f.rows.len() {
                        let z = f.saved.entry(j * f.rows.len() + i, i > j);
                        if z != Z::ZERO {
                            push(&mut l, row[f.rows[i]], c, z);
                            push(
                                &mut u,
                                c,
                                col[f.cols[i]],
                                d * if f.upper == Upper::Adjoint {
                                    z.conj()
                                } else {
                                    z
                                },
                            );
                        }
                    }
                    continue;
                }
                for i in 0..f.rows.len() {
                    let z = f.saved.entry(j * f.rows.len() + i, i > j);
                    if z != Z::ZERO {
                        push(if i > j { &mut l } else { &mut u }, row[f.rows[i]], c, z)
                    }
                }
                for i in f.k..f.cols.len() {
                    let z = f.saved.upper((i - f.k) * f.k + j);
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

#[inline]
fn zmag(z: Z) -> f64 {
    let s = z.re * z.re + z.im * z.im;
    if s.is_normal() { s.sqrt() } else { z.norm() }
}

#[inline]
fn unbiased_exp(m: f64) -> i32 {
    let bits = m.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        -1022 - ((bits & ((1u64 << 52) - 1)).leading_zeros() as i32 - 11)
    } else {
        exp - 1023
    }
}

#[inline]
fn pow2_scale(m: f64, half: bool) -> f64 {
    if m == 0.0 || !m.is_finite() {
        return 1.0;
    }
    let e = unbiased_exp(m);
    let shift = if half {
        if e >= 1 {
            -((e + 1) / 2)
        } else if e <= -2 {
            (-e) / 2
        } else {
            0
        }
    } else {
        -e - 1
    }
    .clamp(-1022, 1023);
    f64::from_bits(((shift + 1023) as u64) << 52)
}

fn dense(
    m: &crate::CscMatrix,
    data: &[Z],
    opts: &LuOptions,
    stats: &mut LuStats,
) -> Result<Factors> {
    let n = m.n_cols;
    if n == 0 {
        return Ok(Factors::Panels {
            fronts: vec![],
            tree: None,
            symmetric_input: Symmetry::General,
            pr: vec![],
            pc: vec![],
            dr: vec![],
            dc: vec![],
        });
    }
    if data.iter().any(|z| !z.is_finite()) {
        return Err(breakdown());
    }
    // Power-of-two row/column equilibration removes row and column scale spread
    // without introducing mantissa rounding that would obscure exact rank loss.
    let mut dr = vec![1.0f64; n];
    let mut dc = vec![1.0f64; n];
    let mut r_max = vec![0.0f64; n];
    let mut c_max = vec![0.0f64; n];
    for sweep in 0..8 {
        r_max.fill(0.0);
        c_max.fill(0.0);
        for j in 0..n {
            for p in m.col_ptr[j]..m.col_ptr[j + 1] {
                let i = m.row_idx[p];
                let v = data[p].scale(dr[i], dc[j]).maxabs();
                r_max[i] = r_max[i].max(v);
                c_max[j] = c_max[j].max(v);
            }
        }
        if sweep == 0
            && opts.small_pivot_tol == 0.0
            && (r_max.iter().any(|&v| v == 0.0) || c_max.iter().any(|&v| v == 0.0))
        {
            return Err(E::Singular(format!(
                "zero row or column in dense complex block ({n}x{n})"
            )));
        }
        let half = sweep > 0;
        let mut changed = false;
        for i in 0..n {
            let s = pow2_scale(r_max[i], half);
            let next = dr[i] * s;
            if s != 1.0 && next.is_normal() {
                dr[i] = next;
                changed = true;
            }
        }
        if half {
            for j in 0..n {
                let s = pow2_scale(c_max[j], true);
                let next = dc[j] * s;
                if s != 1.0 && next.is_normal() {
                    dc[j] = next;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut a = vec![Z::ZERO; front_len::<Z>(n, n)?];
    let mut col_scale = vec![0.0f64; n];
    for j in 0..n {
        for p in m.col_ptr[j]..m.col_ptr[j + 1] {
            let i = m.row_idx[p];
            let z = data[p].scale(dr[i], dc[j]);
            if !z.is_finite() {
                return Err(breakdown());
            }
            a[j * n + i] = z;
            col_scale[j] = col_scale[j].max(z.abs1());
        }
    }
    let strict_rel_tol = if opts.small_pivot_tol == 0.0 {
        crate::numeric::gp_lu::strict_singular_rel_tol(n)
    } else {
        0.0
    };
    let id: Vec<_> = (0..n).collect();
    let mut rows = id.clone();
    let cols = id.clone();

    // Port of real factor_dense_col_major entrywise cancellation tracking:
    // stack-allocated for dim <= 64, catches catastrophic cancellation while
    // preserving exact uncancelled trace-scale pivots.
    let n2 = n * n;
    let mut stack_mag = [0.0f64; 4096];
    let mut heap_mag: Vec<f64> = Vec::new();
    let entry_mag: &mut [f64] = if strict_rel_tol > 0.0 {
        let buf = if n <= 64 {
            &mut stack_mag[..n2]
        } else {
            heap_mag.resize(n2, 0.0);
            &mut heap_mag[..n2]
        };
        for idx in 0..n2 {
            buf[idx] = zmag(a[idx]);
        }
        buf
    } else {
        &mut []
    };

    for k in 0..n {
        let col_k_base = k * n;
        let mut piv_row = k;
        let v0 = a[col_k_base + k];
        if !v0.is_finite() {
            return Err(breakdown());
        }
        let mut max_val = zmag(v0);
        for i in (k + 1)..n {
            let v = a[col_k_base + i];
            if !v.is_finite() {
                return Err(breakdown());
            }
            let av = zmag(v);
            if av > max_val {
                max_val = av;
                piv_row = i;
            }
        }

        let piv = if strict_rel_tol > 0.0 {
            let p = a[col_k_base + piv_row];
            let cancelled = max_val <= strict_rel_tol * entry_mag[col_k_base + piv_row];
            if p == Z::ZERO || !p.recip().is_finite() || cancelled {
                return Err(E::Singular(format!(
                    "singular dense complex block ({n}x{n}) at pivot {k}: {max_val:e}"
                )));
            }
            p
        } else {
            let p = guard(
                a[col_k_base + piv_row],
                col_scale[k],
                opts,
                &mut stats.tiny_pivots,
            )?;
            a[col_k_base + piv_row] = p;
            p
        };

        if piv_row != k {
            rows.swap(k, piv_row);
            for j in 0..n {
                a.swap(j * n + k, j * n + piv_row);
            }
            if strict_rel_tol > 0.0 {
                for j in k..n {
                    entry_mag.swap(j * n + k, j * n + piv_row);
                }
            }
        }

        let inv_piv_mag = if strict_rel_tol > 0.0 {
            1.0 / max_val
        } else {
            0.0
        };
        let pivot_ratio = if strict_rel_tol > 0.0 {
            (entry_mag[col_k_base + k] * inv_piv_mag).max(1.0)
        } else {
            1.0
        };
        for i in (k + 1)..n {
            let x = a[col_k_base + i] / piv;
            if !x.is_finite() {
                return Err(breakdown());
            }
            a[col_k_base + i] = x;
            if strict_rel_tol > 0.0 {
                let idx = col_k_base + i;
                entry_mag[idx] = if x == Z::ZERO {
                    0.0
                } else {
                    (entry_mag[idx] * inv_piv_mag).max(zmag(x) * pivot_ratio)
                };
            }
        }

        if k + 1 < n {
            let split_idx = (k + 1) * n;
            let (left, right) = a.split_at_mut(split_idx);
            let col_k = &left[col_k_base + k + 1..col_k_base + n];
            let rem = n - (k + 1);
            if strict_rel_tol > 0.0 {
                let (mag_left, mag_right) = entry_mag.split_at_mut(split_idx);
                let col_mag = &mag_left[col_k_base + k + 1..col_k_base + n];
                for j_rel in 0..rem {
                    let col_j = &mut right[j_rel * n..(j_rel + 1) * n];
                    let u_kj = col_j[k];
                    if u_kj == Z::ZERO {
                        continue;
                    }
                    let u_abs = zmag(u_kj);
                    let u_bound = u_abs.max(mag_right[j_rel * n + k]);
                    let dst = &mut col_j[k + 1..n];
                    let mdst = &mut mag_right[j_rel * n + k + 1..(j_rel + 1) * n];
                    for i in 0..rem {
                        let lk = col_k[i];
                        dst[i] -= lk * u_kj;
                        mdst[i] = mdst[i].max((col_mag[i] * u_abs).max(zmag(lk) * u_bound));
                    }
                }
                for i_rel in 0..rem {
                    if col_k[i_rel] == Z::ZERO {
                        continue;
                    }
                    let row_i = k + 1 + i_rel;
                    if (0..rem).all(|j_rel| {
                        let idx = j_rel * n + row_i;
                        zmag(right[idx]) <= strict_rel_tol * mag_right[idx]
                    }) {
                        return Err(E::Singular(format!(
                            "singular dense complex block ({n}x{n}): row {row_i} vanished after step {k}"
                        )));
                    }
                }
            } else {
                for j_rel in 0..rem {
                    let col_j = &mut right[j_rel * n..(j_rel + 1) * n];
                    let u_kj = col_j[k];
                    if u_kj != Z::ZERO {
                        let dst = &mut col_j[k + 1..n];
                        for i in 0..rem {
                            dst[i] -= col_k[i] * u_kj;
                        }
                    }
                }
            }
        }
    }

    let f = Front {
        rows,
        cols,
        k: n,
        upper: Upper::Stored,
        real: false,
        saved: Saved::complex(a, vec![]),
    };
    f.record(stats);
    Ok(Factors::Panels {
        fronts: vec![f],
        tree: None,
        symmetric_input: Symmetry::General,
        pr: id.clone(),
        pc: id,
        dr,
        dc,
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
    let strict_mode = opts.small_pivot_tol == 0.0;
    let strict_rel_tol = if strict_mode {
        crate::numeric::gp_lu::strict_singular_rel_tol(n)
    } else {
        0.0
    };
    let mut pinv = vec![usize::MAX; n];
    let mut x = vec![Z::ZERO; n];
    let mut seen = vec![usize::MAX; n];
    let mut queue = BinaryHeap::new();
    let mut free = vec![];
    let mut u_fronts: Vec<(usize, f64)> = vec![];
    let mut row_term_max: Vec<f64> = vec![];
    let mut max_multiplier = 1.0f64;
    let mut fronts: Vec<Front> = Vec::with_capacity(n);
    for (k, &j) in order.iter().enumerate() {
        let mut col_a_max = 0f64;
        let mut col_maxabs = 0f64;
        let mut max_upper = 0f64;
        u_fronts.clear();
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
            col_a_max = col_a_max.max(zmag(x[i]));
            col_maxabs = col_maxabs.max(x[i].maxabs());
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
            let val_mag = zmag(val);
            if val_mag > max_upper {
                max_upper = val_mag;
            }
            if strict_mode {
                u_fronts.push((h, val_mag));
            }
            f.cols.push(j);
            let Saved::Packed(p) = &mut f.saved else {
                unreachable!("GP uses complex double panels")
            };
            p.u.push(val);
            for (&i, &a) in f.rows[1..].iter().zip(&p.l[1..]) {
                touch!(i);
                x[i] -= a * val
            }
        }
        if free.is_empty() {
            return Err(E::Singular("empty sparse column".into()));
        }
        let mut max_col = 0.0f64;
        let mut best_row = usize::MAX;
        for &i in &free {
            if !x[i].is_finite() {
                return Err(breakdown());
            }
            let am = zmag(x[i]);
            if am > max_col || (am == max_col && am > 0.0 && (i == matched_rows[j] || i < best_row))
            {
                max_col = am;
                best_row = i;
            }
        }
        let all_rows_max = max_col;
        let diag = matched_rows[j];
        let strict_sing_thresh = if strict_mode {
            strict_rel_tol * col_a_max.max(max_multiplier * max_upper)
        } else {
            0.0
        };
        let mut cold_checked = false;
        let mut cold_diag_uncancelled = true;
        if strict_sing_thresh > 0.0
            && max_col > 0.0
            && (max_col <= strict_sing_thresh
                || (diag < n
                    && seen[diag] == k
                    && pinv[diag] >= k
                    && zmag(x[diag]) >= opts.pivot_tol * max_col
                    && zmag(x[diag]) <= strict_sing_thresh))
        {
            cold_checked = true;
            if row_term_max.len() < n {
                row_term_max.resize(n, 0.0);
            }
            for p in ptr[j]..ptr[j + 1] {
                let i = idx[p];
                if pinv[i] >= k {
                    let av = zmag(v[p].scale(dr[i], dc[j]));
                    if av > row_term_max[i] {
                        row_term_max[i] = av;
                    }
                }
            }
            for &(h, axj) in &u_fronts {
                let f = &fronts[h];
                let Saved::Packed(pl) = &f.saved else {
                    unreachable!("GP uses complex double panels")
                };
                for (&i, &lv) in f.rows[1..].iter().zip(&pl.l[1..]) {
                    if pinv[i] >= k {
                        let term = zmag(lv) * axj;
                        if term > row_term_max[i] {
                            row_term_max[i] = term;
                        }
                    }
                }
            }
            max_col = 0.0;
            best_row = usize::MAX;
            cold_diag_uncancelled = false;
            for &i in &free {
                let av = zmag(x[i]);
                let r_thresh = strict_rel_tol * row_term_max[i];
                row_term_max[i] = 0.0;
                if av > 0.0 && av > r_thresh {
                    if i == diag {
                        cold_diag_uncancelled = true;
                    }
                    if av > max_col || (av == max_col && (i == diag || i < best_row)) {
                        max_col = av;
                        best_row = i;
                    }
                }
            }
        }

        let (p, d) = if strict_mode {
            if best_row == usize::MAX || max_col == 0.0 {
                return Err(E::Singular(format!(
                    "zero or cancelled pivot in complex GP at column {k}"
                )));
            }
            let diag_ok = diag < n
                && seen[diag] == k
                && pinv[diag] >= k
                && (!cold_checked || cold_diag_uncancelled)
                && zmag(x[diag]) >= opts.pivot_tol * max_col
                && x[diag] != Z::ZERO;
            let p = if diag_ok { diag } else { best_row };
            let d = x[p];
            if d == Z::ZERO || !d.recip().is_finite() {
                return Err(E::Singular(format!(
                    "underflow or singular pivot in complex GP at column {k}"
                )));
            }
            let mult_bound = all_rows_max / zmag(d);
            if mult_bound.is_finite() && mult_bound > max_multiplier {
                max_multiplier = mult_bound;
            }
            (p, d)
        } else {
            let p = if best_row == usize::MAX {
                free[0]
            } else if diag < n
                && seen[diag] == k
                && pinv[diag] >= k
                && zmag(x[diag]) >= opts.pivot_tol * max_col
                && x[diag] != Z::ZERO
            {
                diag
            } else {
                best_row
            };
            let d = guard(x[p], col_maxabs, opts, &mut stats.tiny_pivots)?;
            (p, d)
        };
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
            upper: Upper::Stored,
            real: false,
            saved: Saved::complex(l, vec![]),
        });
    }
    for f in &fronts {
        f.record(stats)
    }
    let factors = Factors::Panels {
        fronts,
        tree: None,
        symmetric_input: Symmetry::General,
        pr: (0..n).collect(),
        pc: (0..n).collect(),
        dr: dr.to_vec(),
        dc: dc.to_vec(),
    };
    if crate::numeric::rank::probe_small_system(opts, n) {
        let raw_peak = v.iter().map(|z| z.maxabs()).fold(0., f64::max);
        let entries = (0..n).flat_map(|j| (ptr[j]..ptr[j + 1]).map(move |p| (idx[p], j, v[p])));
        let apply = |b: &[Z], t: bool| Ok(factors.once_with_pool(b, t, None));
        crate::numeric::rank::check_inverse(n, raw_peak, apply, entries)?;
    }
    Ok(factors)
}

// A large off-diagonal in an already eliminated row is not evidence
// of cancellation at a small pivot in an otherwise small row.
fn unscaled_rows(opts: &LuOptions, n: usize) -> Option<Vec<f64>> {
    (opts.scaling == crate::ScalingMode::None && opts.small_pivot_tol == 0.).then(|| vec![0.; n])
}
fn front_stride<T: Entry>(n: usize) -> usize {
    let line = 64 / size_of::<T>();
    let ld = n.next_multiple_of(line);
    if ld % (64 * line) == 0 { ld + line } else { ld }
}
#[test]
fn front_strides_avoid_page_aliases() {
    fn check<T: Entry>() {
        for n in 1..=1024 {
            let ld = front_stride::<T>(n);
            let bytes = ld * size_of::<T>();
            assert!(ld >= n && ld < n + 128 / size_of::<T>());
            assert!(bytes % 64 == 0 && bytes % 4096 != 0);
        }
    }
    check::<Z>();
    check::<f64>();
    check::<C32>();
    check::<f32>();
}
fn front_len<T: Entry>(ld: usize, n: usize) -> Result<usize> {
    ld.checked_mul(n)
        .filter(|&v| v <= DEFAULT_MAX_FRONT_BYTES / size_of::<T>())
        .ok_or_else(|| E::AllocationFailed("complex front exceeds byte cap".into()))
}
// Copy a rectangular panel into compact storage while checking the
// entries used by the factor. A direct Schur update stays in the source
// slab and only needs the finiteness check. Work is divided by columns.
fn save_panel<T: Entry>(
    a: &[T],
    ld: usize,
    rows: usize,
    cols: usize,
    lower: bool,
    output: Option<&mut Vec<T>>,
    pool: &DagPool,
) -> Result<f64> {
    copy_panel(a, ld, rows, cols, lower, output, pool, |x| x)
}
#[allow(clippy::too_many_arguments)]
fn copy_panel<T: Entry, U: Send + Default + Copy>(
    a: &[T],
    ld: usize,
    rows: usize,
    cols: usize,
    lower: bool,
    output: Option<&mut Vec<U>>,
    pool: &DagPool,
    convert: impl Fn(T) -> U + Sync,
) -> Result<f64> {
    if let Some(out) = output.as_ref() {
        assert!(out.is_empty());
    }
    if rows == 0 || cols == 0 {
        return Ok(0.);
    }
    assert!(ld >= rows && (!lower || rows >= cols));
    assert!(a.len() >= rows && (a.len() - rows) / ld >= cols - 1);
    let len = rows * cols; // The source footprint above is at least this large.
    let peak = crate::numeric::rank::Peak::default();
    let width = if len >= 131072 && pool.has_idle_workers() {
        cols.div_ceil(2 * pool.num_threads()).max(4)
    } else {
        cols
    };
    // Both infinities and NaNs have all exponent bits set. An unsigned
    // maximum reduction lets the compiler vectorize the copy and the
    // check in the same pass, even in a short strided column.
    const ABS: u64 = u64::MAX >> 1;
    let observe = |bits: u64, v: T| {
        let z = v.wide();
        bits.max(z.re.to_bits() & ABS).max(z.im.to_bits() & ABS)
    };
    if let Some(out) = output {
        out.try_reserve_exact(len)
            .map_err(|_| E::AllocationFailed("complex panel".into()))?;
        let dst = &mut out.spare_capacity_mut()[..len];
        for_chunks_mut(pool, dst, width * rows, |off, part| {
            let mut bits = 0;
            for (p, col) in part.chunks_exact_mut(rows).enumerate() {
                let j = off / rows + p;
                let values = &a[j * ld..j * ld + rows];
                let lo = if lower { j } else { 0 };
                for v in &mut col[..lo] {
                    v.write(U::default());
                }
                let mut largest = 0;
                for (v, &z) in col[lo..].iter_mut().zip(&values[lo..]) {
                    v.write(convert(z));
                    largest = observe(largest, z);
                }
                bits = bits.max(largest);
            }
            peak.include(f64::from_bits(bits));
        });
        // SAFETY: width * rows and len are whole columns. Every column
        // initializes its prefix and remaining entries exactly once.
        // for_chunks_mut joins before returning, including in nested DAGs.
        unsafe {
            out.set_len(len);
        }
    } else {
        let check = |start: usize, end: usize| {
            let mut bits = 0;
            for j in start..end {
                let lo = if lower { j } else { 0 };
                bits = bits.max(
                    a[j * ld + lo..j * ld + rows]
                        .iter()
                        .copied()
                        .fold(0, observe),
                );
            }
            peak.include(f64::from_bits(bits));
        };
        if width == cols {
            check(0, cols)
        } else {
            pool.parallel_for_chunks(cols, width, check);
        }
    }
    if !peak.value().is_finite() {
        Err(breakdown())
    } else {
        Ok(peak.value())
    }
}

#[test]
fn front_byte_limit_depends_on_element_width() {
    let len = DEFAULT_MAX_FRONT_BYTES / size_of::<f64>();
    assert_eq!(front_len::<f64>(len, 1).unwrap(), len);
    assert!(front_len::<f64>(len + 1, 1).is_err());
    assert_eq!(front_len::<Z>(len / 2, 1).unwrap(), len / 2);
    assert!(front_len::<Z>(len / 2 + 1, 1).is_err());
    assert_eq!(front_len::<C32>(len, 1).unwrap(), len);
    assert!(front_len::<C32>(len + 1, 1).is_err());
    assert_eq!(front_len::<f32>(len * 2, 1).unwrap(), len * 2);
    assert!(front_len::<f32>(len * 2 + 1, 1).is_err());
    assert!(front_len::<f64>(usize::MAX, 2).is_err());
}

#[test]
fn compact_coefficients_match_widened_panels_in_every_solve() {
    fn compare<R: RightHandSide + std::fmt::Debug + PartialEq>(
        a: &Front,
        b: &Front,
        make: impl Fn(usize) -> R,
        pool: &DagPool,
    ) {
        let n = a.rows.len().max(a.cols.len());
        let input: Vec<_> = (0..n).map(&make).collect();
        let initial: Vec<_> = (n..2 * n).map(&make).collect();
        for t in [false, true] {
            let solve = |f: &Front| {
                let mut temp = vec![R::default(); n];
                let (mut y, mut x) = (input.clone(), initial.clone());
                f.step(&mut y, &mut x, &mut temp, t, true, None, Some(pool));
                f.step(&mut y, &mut x, &mut temp, t, false, None, Some(pool));
                (y, x)
            };
            assert_eq!(solve(a), solve(b));
        }
    }
    fn check<T: Entry>(upper: Upper, exponent: i32, pool: &DagPool, (m, k): (usize, usize)) {
        // A non-multiple of every vector width, with no trailing padding.
        // Match the former widening copy, including the diagonal of LDL.
        let explicit = upper == Upper::Stored;
        let n = if explicit { m - 5 } else { m };
        let u_scale = 2f64.powi(exponent);
        let coeff = |i: usize| {
            let x = (i as f64 + 0.1).sin() * 0.003;
            Z::new(
                x,
                if T::REAL {
                    0.
                } else {
                    (i as f64 + 1.9).cos() * 0.004
                },
            )
        };
        let mut l = vec![T::default(); k * m];
        let mut lz = vec![Z::ZERO; k * m];
        for j in 0..k {
            for i in 0..m {
                let p = j * m + i;
                let scale = if i > j { 1. / T::L_SCALE } else { u_scale };
                let v = if i == j { Z::from(2.) } else { coeff(p) };
                l[p] = T::from_entry(v * (1. / scale));
                lz[p] = l[p].wide() * scale;
            }
        }
        let u = if explicit {
            (0..k * (n - k))
                .map(|p| T::from_entry(coeff(p + 3) * (1. / u_scale)))
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        let uz = u.iter().map(|z| z.wide() * u_scale).collect();
        let make = |saved| Front {
            rows: (0..m).collect(),
            cols: (0..n).collect(),
            k,
            upper,
            real: T::REAL,
            saved,
        };
        let a = make(T::saved(PanelPair {
            l,
            u,
            upper_factor: u_scale,
        }));
        let b = make(Saved::complex(lz, uz));
        let z = |i: usize| Z::new((i as f64).sin(), (i as f64 * 1.1).cos());
        compare(&a, &b, z, pool);
        compare(
            &a,
            &b,
            |i| Row::<4>(std::array::from_fn(|j| z(4 * i + j))),
            pool,
        );
        compare(
            &a,
            &b,
            |i| Row::<8>(std::array::from_fn(|j| z(8 * i + j))),
            pool,
        );
    }
    let pool = DagPool::new(2);
    for upper in [Upper::Stored, Upper::Transpose, Upper::Adjoint] {
        check::<f64>(upper, 0, &pool, (327, 49));
        check::<C32>(upper, -44, &pool, (327, 49));
        check::<C32>(upper, 96, &pool, (327, 49));
        check::<f32>(upper, -88, &pool, (327, 49));
    }
    // Both triangular and off-diagonal kernels split across workers.
    check::<C32>(Upper::Stored, -44, &pool, (809, 645));
    check::<f64>(Upper::Adjoint, 0, &pool, (809, 645));
}
#[test]
fn parallel_panel_transfer_validates_only_the_active_triangle_and_respects_stride() {
    let n = 377;
    let ld = n + 7;
    let pool = DagPool::new(2);
    let mut a = vec![Z::new(f64::NAN, 0.); ld * (n - 1) + n];
    for j in 0..n {
        for i in j..n {
            a[j * ld + i] = Z::new(i as f64, j as f64);
        }
    }
    let mut out = Vec::new();
    a[(n - 1) * ld + n - 1].im = -1024.;
    assert_eq!(
        save_panel(&a, ld, n, n, true, Some(&mut out), &pool).unwrap(),
        1024.
    );
    assert_eq!(save_panel(&a, ld, n, n, true, None, &pool).unwrap(), 1024.);
    for j in 0..n {
        for i in 0..n {
            assert_eq!(out[j * n + i], if i < j { Z::ZERO } else { a[j * ld + i] });
        }
    }
    assert!(save_panel(&a, ld, n, n, false, None, &pool).is_err());
    a[(n - 1) * (ld + 1)].im = f64::INFINITY;
    assert!(save_panel(&a, ld, n, n, true, None, &pool).is_err());
    out.clear();
    assert!(save_panel(&a, ld, n, n, true, Some(&mut out), &pool).is_err());
}

// A front is real only when every original entry in its subtree is real.
// Child updates retain their factorization precision through assembly.
// Saved panels also keep their native type. Solves widen coefficients on load.
trait Entry: Stored + SymmetricScalar + std::ops::AddAssign + 'static {
    type Complex: Entry + From<Self>;
    const REAL: bool;
    const SINGLE: bool = size_of::<Self::Complex>() == size_of::<C32>();
    fn read(data: &[f64]) -> &[Self];
    fn write(data: &mut [f64]) -> &mut [Self];
    fn from_entry(v: Z) -> Self;
    #[inline]
    fn single_abs(self) -> f32 {
        // Compare magnitude bits so an isolated NaN in either component
        // cannot be hidden by floating-point max(NaN, finite).
        let z = self.wide();
        f32::from_bits(
            (z.re as f32)
                .abs()
                .to_bits()
                .max((z.im as f32).abs().to_bits()),
        )
    }
    fn saved(pair: PanelPair<Self>) -> Saved;
    fn take(panel: Saved) -> (Vec<Self>, Vec<Self>);
    fn packed(data: Vec<Self>) -> Update;
    fn unpacked(data: &Update) -> &[Self];
    fn add(dst: &mut [Self], src: &[Self]) {
        assert_eq!(dst.len(), src.len());
        for (z, &v) in dst.iter_mut().zip(src) {
            *z += v;
        }
    }
}

// The shared pool counts f64 words. Cast only these four concrete
// layouts. A spare word at the end of a recycled slab is immaterial.
macro_rules! storage {
    ($variant:ident, $bytes:literal) => {
        fn read(data: &[f64]) -> &[Self] {
            const {
                assert!(align_of::<Self>() <= align_of::<f64>());
                assert!(size_of::<Self>() == $bytes);
            }
            let len = std::mem::size_of_val(data) / $bytes;
            // SAFETY: an initialized word slab may be read as f32, f64 or
            // repr(C) pairs of these. No padding and all bit patterns valid.
            // Rounding down stays inside the allocation. The borrow of the
            // source prevents recycling the slab while this view is live.
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), len) }
        }
        fn write(data: &mut [f64]) -> &mut [Self] {
            let len = std::mem::size_of_val(data) / $bytes;
            // SAFETY: same layout as read, with a unique borrow. Any pair
            // of f32 bit patterns also leaves a valid initialized f64.
            unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), len) }
        }
        fn saved(pair: PanelPair<Self>) -> Saved {
            Saved::$variant(pair)
        }
        fn take(panel: Saved) -> (Vec<Self>, Vec<Self>) {
            match panel {
                Saved::$variant(p) => (p.l, p.u),
                _ => Default::default(),
            }
        }
        fn packed(data: Vec<Self>) -> Update {
            Update::$variant(data)
        }
        fn unpacked(data: &Update) -> &[Self] {
            let Update::$variant(v) = data else {
                unreachable!()
            };
            v
        }
    };
}

impl Entry for Z {
    type Complex = Z;
    const REAL: bool = false;
    storage!(Packed, 16);
    fn from_entry(v: Z) -> Self {
        v
    }
    fn add(dst: &mut [Self], src: &[Self]) {
        extend_add(dst, src);
    }
}

impl Entry for f64 {
    type Complex = Z;
    const REAL: bool = true;
    storage!(Real, 8);
    fn from_entry(v: Z) -> Self {
        assert_eq!(v.im, 0.);
        v.re
    }
    fn add(dst: &mut [Self], src: &[Self]) {
        crate::kernel::z::extend_add_real(dst, src);
    }
}

impl Entry for C32 {
    type Complex = C32;
    const REAL: bool = false;
    storage!(Single, 8);
    fn from_entry(v: Z) -> Self {
        Self::narrow(v)
    }
}

impl Entry for f32 {
    type Complex = C32;
    const REAL: bool = true;
    storage!(SingleReal, 4);
    fn from_entry(v: Z) -> Self {
        assert_eq!(v.im, 0.);
        v.re as f32
    }
}

fn real_subtrees(sym: &SymbolicLu, map: &UnsymPermMap, v: &[Z]) -> Vec<bool> {
    // Sampling only skips this optimization. Recheck every consumed entry
    // against the current values before discarding an imaginary component.
    if v.len() > 1024
        && v.iter()
            .step_by(v.len().div_ceil(256))
            .filter(|z| z.im == 0.)
            .count()
            < 16
    {
        return Vec::new();
    }
    let mut flags = vec![false; sym.num_supernodes];
    for s in 0..sym.num_supernodes {
        let own = sym.snode_own_cols(s);
        flags[s] = sym.snode_children_of(s).iter().all(|&kid| flags[kid])
            && map.lower_val_map[map.lower_col_ptr[own.start]..map.lower_col_ptr[own.end]]
                .iter()
                .all(|&p| v[p].im == 0.)
            && map.upper_val_map[map.upper_row_ptr[own.start]..map.upper_row_ptr[own.end]]
                .iter()
                .all(|&p| v[p].im == 0.);
    }
    flags
}

// The dense part of a large update stays in the child's front until the
// parent assembles it. Small updates are packed to avoid pinning large slabs.
enum Update {
    Packed(Vec<Z>),
    Real(Vec<f64>),
    Single(Vec<C32>),
    SingleReal(Vec<f32>),
    // Width alone cannot distinguish an f64 from an interleaved C32.
    Direct(AlignedFrontBuffer, usize, usize, TypeId),
}
struct Contribution {
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Update,
}

thread_local! {
    static SMALL_FRONT: std::cell::Cell<AlignedFrontBuffer> =
        std::cell::Cell::new(AlignedFrontBuffer::new());
}

fn recycle(slab: AlignedFrontBuffer, buffers: &LargeFrontPool) {
    if slab.capacity_bytes() < 1024 * 1024 {
        SMALL_FRONT.set(slab);
    } else {
        buffers.release(slab);
    }
}

struct MappedUpdate<'a, T> {
    ids: &'a [usize],
    src: &'a [T],
    stride: usize,
    plan: RelMapPlan,
}

impl Update {
    fn parts<T: Entry>(&self, dim: usize) -> (&[T], usize) {
        match self {
            Self::Direct(slab, ld, k, kind) => {
                assert_eq!(*kind, TypeId::of::<T>());
                (&T::read(slab.as_slice())[k * (ld + 1)..], *ld)
            }
            packed => (T::unpacked(packed), dim),
        }
    }

    fn mapped<'a, T: Entry>(&'a self, ids: &'a [usize]) -> MappedUpdate<'a, T> {
        let (src, stride) = self.parts::<T>(ids.len());
        MappedUpdate {
            ids,
            src,
            stride,
            plan: RelMapPlan::build(ids),
        }
    }
    fn release(self, buffers: &LargeFrontPool) {
        if let Self::Direct(slab, ..) = self {
            recycle(slab, buffers);
        }
    }

    fn assemble<T: Entry>(
        self,
        a: &mut [T],
        ld: usize,
        ids: &[usize],
        symmetric: bool,
        adjoint: bool,
        buffers: &LargeFrontPool,
        pool: &DagPool,
    ) {
        let block = self.mapped::<T>(ids);
        let dim = ids.len();
        let sorted = ids.is_sorted();
        if symmetric && !sorted {
            // A delayed pivot precedes the symbolic rows in the child's block,
            // but follows the parent's own columns. Reflect a crossing element
            // into the stored triangle, conjugating only for LDL^H.
            for (j, &col) in ids.iter().enumerate() {
                for (i, &row) in ids.iter().enumerate().skip(j) {
                    let z = block.src[j * block.stride + i];
                    a[col.min(row) * ld + col.max(row)] += if adjoint && row < col {
                        z.conjugate()
                    } else {
                        z
                    };
                }
            }
        } else if sorted && dim >= 384 && pool.num_threads() > 1 {
            let width = dim.div_ceil(pool.num_threads()).clamp(32, 128);
            for_chunks_mut(pool, a, width * ld, |off, part| {
                block.add(off, part, ld, symmetric)
            });
        } else {
            block.add(0, a, ld, symmetric);
        }
        self.release(buffers);
    }
}

impl<T: Entry> MappedUpdate<'_, T> {
    // When split into column ranges, the map is strictly increasing.
    // A non-monotone general map is handled in a single range.
    fn add(&self, off: usize, part: &mut [T], ld: usize, symmetric: bool) {
        let Self {
            ids,
            src,
            stride,
            ref plan,
        } = *self;
        let dim = ids.len();
        let lo = off / ld;
        let hi = lo + part.len().div_ceil(ld);
        let first = if lo == 0 {
            0
        } else {
            ids.partition_point(|&c| c < lo)
        };
        for (j, &col) in ids.iter().enumerate().skip(first) {
            if col >= hi {
                break;
            }
            let begin = if symmetric { j } else { 0 };
            let dest = &mut part[(col - lo) * ld..];
            let input = &src[j * stride..][..dim];
            if plan.all_contiguous {
                T::add(&mut dest[ids[begin]..ids[0] + dim], &input[begin..]);
                continue;
            }
            for &segment in plan.segments() {
                match segment {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => {
                        let skip = begin.saturating_sub(src_start);
                        if skip < len {
                            T::add(
                                &mut dest[dst_start + skip..dst_start + len],
                                &input[src_start + skip..src_start + len],
                            );
                        }
                    }
                    MapSeg::Gapped { src_start, len } => {
                        let end = src_start + len;
                        let start = src_start.max(begin);
                        if start < end {
                            for (&r, &v) in ids[start..end].iter().zip(&input[start..end]) {
                                dest[r] += v;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Symmetry {
    General,
    Exact,
    Roundoff,
    HermitianBlocks,
}

// Pair both sides in linear time using one monotone cursor for the
// upper half of each sorted CSC column. A missing entry counts as zero.
fn visit_pairs(
    ptr: &[usize],
    idx: &[usize],
    v: &[Z],
    mut check: impl FnMut(usize, usize, Z, Z) -> bool,
) -> bool {
    let n = ptr.len() - 1;
    let mut next = ptr[..n].to_vec();
    for j in 0..n {
        let end = ptr[j + 1];
        let mut p = next[j];
        while p < end && idx[p] < j {
            if !check(idx[p], j, v[p], Z::ZERO) {
                return false;
            }
            p += 1;
        }
        let d = if p < end && idx[p] == j {
            p += 1;
            v[p - 1]
        } else {
            Z::ZERO
        };
        if !check(j, j, d, d) {
            return false;
        }
        for p in p..end {
            let i = idx[p];
            let mut q = next[i];
            while q < ptr[i + 1] && idx[q] < j {
                if !check(idx[q], i, v[q], Z::ZERO) {
                    return false;
                }
                q += 1;
            }
            let other = if q < ptr[i + 1] && idx[q] == j {
                q += 1;
                v[q - 1]
            } else {
                Z::ZERO
            };
            next[i] = q;
            if !check(i, j, v[p], other) {
                return false;
            }
        }
    }
    true
}

// Only the work estimate uses a sample. An admitted front needs
// conjugate pairs and identical row/column scaling on both endpoints
// of every incident edge, and every contributing child must qualify.
fn hermitian_subtrees(
    sym: &SymbolicLu,
    pc: &[usize],
    ptr: &[usize],
    idx: &[usize],
    v: &[Z],
    dr: &[f64],
    dc: &[f64],
) -> Vec<bool> {
    let n = pc.len();
    if n >= 1024 {
        let mut candidates = 0;
        for t in 0..256 {
            let j = ((t as u64 * n as u64) / 256) as usize;
            if dr[j] != dc[j] {
                continue;
            }
            let col = ptr[j]..ptr[j + 1];
            if !idx[col.clone()]
                .binary_search(&j)
                .is_ok_and(|p| v[col.start + p].im == 0.)
            {
                continue;
            }
            if let Some(p) = col.into_iter().find(|&p| idx[p] != j && v[p] != Z::ZERO) {
                let i = idx[p];
                if idx[ptr[i]..ptr[i + 1]]
                    .binary_search(&j)
                    .is_ok_and(|q| v[ptr[i] + q] == v[p].conj())
                {
                    candidates += 1;
                }
            }
        }
        if candidates < 64 {
            return Vec::new();
        }
    }
    let mut good = vec![true; n];
    visit_pairs(ptr, idx, v, |i, j, z, other| {
        if z != other.conj() || i == j && z == Z::ZERO || dr[i] != dc[i] || dr[j] != dc[j] {
            good[i] = false;
            good[j] = false;
        }
        true
    });
    let mut fronts = vec![false; sym.num_supernodes];
    let mut any = false;
    for s in 0..sym.num_supernodes {
        let ok = sym.snode_own_cols(s).all(|j| good[pc[j]])
            && sym.snode_children_of(s).iter().all(|&kid| fronts[kid]);
        fronts[s] = ok;
        any |= ok;
    }
    if any { fronts } else { Vec::new() }
}

// Sorted CSC gives each column one monotone cursor into its upper half.
// Check every new set of values. Entries stored on only one side count in
// full towards both affected column defects. Explicit zeros are harmless.
fn symmetry(ptr: &[usize], idx: &[usize], v: &[Z], dr: &[f64], tol: f64) -> Symmetry {
    let n = ptr.len() - 1;
    let mut defect = Vec::<[f64; 2]>::new();
    let mut record = |i: usize, j: usize, delta: Z| -> bool {
        if delta == Z::ZERO {
            return true;
        }
        let d = delta.abs1();
        if tol == 0. || !d.is_finite() {
            return false;
        }
        if defect.is_empty() {
            let norm = v[ptr[j]..ptr[j + 1]].iter().map(|z| z.abs1()).sum::<f64>();
            if d > tol * norm {
                return false;
            }
            defect.resize(n, [0.; 2]);
        }
        // A tiny unscaled entry can be the largest entry after congruence
        // scaling. Check the discarded skew in both coordinate systems.
        let scaled = delta.scale(dr[i], dr[j]).abs1();
        if !scaled.is_finite() {
            return false;
        }
        for col in [i, j] {
            defect[col][0] += d;
            defect[col][1] += scaled;
        }
        true
    };
    if !visit_pairs(ptr, idx, v, |i, j, z, other| {
        if i == j {
            z != Z::ZERO
        } else {
            z == other || record(i, j, z - other)
        }
    }) {
        return Symmetry::General;
    }
    if defect.is_empty() {
        return Symmetry::Exact;
    }
    // Since |A - A^T| is symmetric, this also bounds each row of
    // the discarded skew part. Never classify on a global norm alone.
    for (j, [d, scaled]) in defect.into_iter().enumerate() {
        if d == 0. {
            continue;
        }
        let (mut original_norm, mut scaled_norm) = (0., 0.);
        for p in ptr[j]..ptr[j + 1] {
            original_norm += v[p].abs1();
            scaled_norm += v[p].scale(dr[idx[p]], dr[j]).abs1();
        }
        if !original_norm.is_finite()
            || !scaled_norm.is_finite()
            || d > tol * original_norm
            || scaled > tol * scaled_norm
        {
            return Symmetry::General;
        }
    }
    Symmetry::Roundoff
}

#[test]
fn hermitian_subtrees_delay_promote_and_recheck_after_refactor() {
    check_hermitian_subtrees(PrecisionMode::Fp64);
}

#[test]
fn harmless_upper_scale_and_invalid_magnitudes() {
    use crate::{BtfMode, OrderingStrategy, ScalingMode};
    assert!(f32::NAN.single_abs().is_nan());
    for x in [Z::new(1., f64::NAN), Z::new(f64::NAN, 0.)] {
        assert!(C32::narrow(x).single_abs().is_nan());
    }
    let d = Z::new(1., 0.001);
    let a = Matrix::from_triplets(
        2,
        2,
        &[0, 0, 1],
        &[0, 1, 1],
        &[Z::from(1e8), Z::from(1e8), d],
    )
    .unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            ordering: OrderingStrategy::Natural,
            scaling: ScalingMode::None,
            btf: BtfMode::Off,
            precision: PrecisionMode::Fp32Ir,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
    let x = solver.solve(&[Z::from(2e8), d]).unwrap();
    assert!(x.iter().all(|&z| (z - Z::ONE).maxabs() < 1e-10));
}

#[test]
fn balanced_complex_factor_and_refactor_keep_the_physical_units() {
    use crate::{BtfMode, OrderingStrategy, ScalingMode};
    // The first symmetric pivot is accepted, the second is weak and
    // requires an interchange. Vary only the common scale across solves.
    let mut a = Matrix::from_triplets(
        3,
        3,
        &[0, 0, 1, 1, 2, 2],
        &[0, 1, 0, 2, 1, 2],
        &[
            Z::new(3., 1.),
            Z::from(0.125),
            Z::from(0.125),
            Z::new(1., 0.5),
            Z::new(1., 0.5),
            Z::from(2.),
        ],
    )
    .unwrap();
    let orig = a.values.clone();
    let opts = LuOptions {
        ordering: OrderingStrategy::Natural,
        scaling: ScalingMode::None,
        btf: BtfMode::Off,
        num_threads: 2,
        precision: PrecisionMode::Fp32Ir,
        supernode_relax: 4,
        pivot_tol: 0.5,
        ..Default::default()
    };
    let mut solver = ComplexLuSolver::analyze_and_factor(&a, opts).unwrap();
    let expected = [Z::new(1., 0.5), Z::new(-2., 1.), Z::new(0.25, 1.)];
    for scale in [1., 1e-200, 1e200, 1e-300, 1e300] {
        for (z, &v) in a.values.iter_mut().zip(&orig) {
            *z = v * scale;
        }
        solver.refactor_values(&a.values).unwrap();
        let precision = if (1e-200..=1e200).contains(&scale) {
            ActualPrecision::Fp32
        } else {
            ActualPrecision::Fp64Fallback
        };
        assert_eq!(solver.stats().precision_used, precision, "scale={scale}");
        let mut b = [Z::ZERO; 3];
        for (j, &v) in expected.iter().enumerate() {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                b[a.row_idx[p]] += a.values[p] * v;
            }
        }
        let x = solver.solve(&b).unwrap();
        for (&actual, want) in x.iter().zip(expected) {
            assert!(
                (actual - want).maxabs() < 1e-10,
                "scale={scale}, {actual:?} vs {want:?}"
            );
        }
        assert_eq!(
            solver.stats().precision_used,
            precision,
            "solve scale={scale}"
        );
    }
}

#[test]
fn single_real_subtree_joins_hermitian_and_general_parents() {
    check_hermitian_subtrees(PrecisionMode::Fp32Ir);
}

#[cfg(test)]
fn check_hermitian_subtrees(precision: PrecisionMode) {
    let single = precision == PrecisionMode::Fp32Ir;
    use crate::{BtfMode, ComplexOp, OrderingStrategy, ScalingMode};
    let (width, base) = (27, 55);
    let n = base + 201;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    let mut add = |i: usize, j: usize, z: Z| {
        row.push(i);
        col.push(j);
        val.push(z);
    };
    for j in 0..n {
        let d = if j == 0 || j == width || j == base {
            1e-7
        } else {
            5.
        };
        add(j, j, Z::from(d));
        for i in j + 1..n {
            if j < base - 1 && i < base && (i == base - 1 || i / width != j / width) {
                continue;
            }
            if j == base - 1 && i != base && i != base + 2 {
                continue;
            }
            let mut z = if (i, j) == (base, 0) || (i, j) == (base + 1, width) {
                Z::new(0.7, 0.6)
            } else {
                Z::new(0.0007 * ((i * 13 + j * 5) as f64).cos(), 0.0004)
            };
            // The first leaf starts exactly real, including its
            // coupling to the separator. Its sibling is complex.
            if single && j < width {
                z.im = 0.;
            }
            add(i, j, z);
            add(j, i, z.conj());
        }
    }
    let mut a = Matrix::from_triplets(n, n, &row, &col, &val).unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            ordering: OrderingStrategy::Natural,
            scaling: ScalingMode::None,
            btf: BtfMode::Off,
            num_threads: 2,
            supernode_relax: 1,
            pivot_tol: 0.5,
            precision,
            ir_max_iters: if single { 5 } else { 0 },
            ..Default::default()
        },
    )
    .unwrap();
    let x: Vec<_> = (0..13 * n)
        .map(|p| Z::new((p as f64 * 1.234).sin(), (p as f64 * 0.73).cos()))
        .collect();
    let original = a.values.clone();
    for pass in 0..3 {
        let factor = if single && pass == 1 {
            2f64.powi(200)
        } else {
            1.
        };
        if pass != 0 {
            a.values.copy_from_slice(&original);
            a.values.last_mut().unwrap().im = if pass == 1 { 0.25 } else { 0. };
            // Activate an imaginary component in the first leaf while
            // preserving conjugate symmetry. The root becomes general.
            if single {
                let t = if pass == 1 { 0.0004 } else { 0. };
                a.values[1].im = t;
                a.values[a.col_ptr[1]].im = -t;
                for z in &mut a.values {
                    *z = *z * factor;
                }
            }
            solver.refactor_values(&a.values).unwrap();
        }
        assert!(solver.stats().delayed_pivots >= 2);
        for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
            let mut b = vec![Z::ZERO; x.len()];
            for (src, dst) in x.chunks(n).zip(b.chunks_mut(n)) {
                for j in 0..n {
                    for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                        let (i, z) = (a.row_idx[p], a.values[p]);
                        match op {
                            ComplexOp::N => dst[i] += z * src[j],
                            ComplexOp::T => dst[j] += z * src[i],
                            ComplexOp::H => dst[j] += z.conj() * src[i],
                        }
                    }
                }
            }
            let got = solver.solve_multi_rhs_op(&b, 13, op).unwrap();
            assert!(x.iter().zip(got).all(|(&x, y)| (x - y).norm() < 1e-10));
        }
        let Some(Factors::Panels { fronts, pr, pc, .. }) = &solver.factors else {
            panic!()
        };
        assert!(
            fronts
                .iter()
                .filter(|f| f.upper == Upper::Adjoint && f.k > 0)
                .count()
                >= 2
        );
        if single {
            assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
            let first = fronts
                .iter()
                .find(|f| f.cols[..f.k].iter().any(|&j| pc[j] == 1))
                .unwrap();
            assert!(matches!(
                (&first.saved, pass),
                (Saved::SingleReal(_), 0 | 2) | (Saved::Single(_), 1)
            ));
            assert_eq!(
                first.real,
                pass != 1,
                "pass={pass} original columns={:?}",
                first.cols[..first.k]
                    .iter()
                    .map(|&j| pc[j])
                    .collect::<Vec<_>>()
            );
        }
        if pass == 1 {
            assert!(fronts.iter().any(|f| f.upper == Upper::Stored));
        }
        let (l, u) = solver.extract_lu_csc().unwrap();
        let px: Vec<_> = fronts
            .iter()
            .flat_map(|f| &f.cols[..f.k])
            .map(|&j| x[pc[j]])
            .collect();
        let mut b = vec![Z::ZERO; n];
        let mut tmp = b.clone();
        let mut got = b.clone();
        a.spmv(&x[..n], &mut b);
        u.spmv(&px, &mut tmp);
        l.spmv(&tmp, &mut got);
        for (z, &i) in got.iter().zip(fronts.iter().flat_map(|f| &f.rows[..f.k])) {
            let tol = if single { 2e-5 } else { 1e-10 };
            assert!((*z - b[pr[i]]).norm() < tol * factor);
        }
    }
}

#[test]
fn sparse_gp_packed_rhs_have_distinct_row_and_column_reach() {
    // The symmetric envelope becomes dense after the first column.
    // The actual GP factors have a long column and short U rows.
    use crate::{BtfMode, ComplexOp, OrderingStrategy, ScalingMode};
    let n = 257;
    let (mut row, mut col, mut value) = (Vec::new(), Vec::new(), Vec::new());
    let mut add = |i, j, z| {
        row.push(i);
        col.push(j);
        value.push(z);
    };
    for i in 0..n {
        add(i, i, Z::new(4., (i as f64).sin()));
        if i != 0 {
            add(i, 0, Z::new(0.01, -0.01));
        }
        if i % 7 == 3 {
            add(i, n - 1, Z::new(-0.2, 0.12));
        }
    }
    let a = Matrix::from_triplets(n, n, &row, &col, &value).unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            ordering: OrderingStrategy::Natural,
            btf: BtfMode::Off,
            scaling: ScalingMode::None,
            num_threads: 2,
            ir_max_iters: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        solver.analysis.as_ref().unwrap().plan,
        HybridPlan::SparseGp { .. }
    ));
    let width = 13;
    let x: Vec<_> = (0..n * width)
        .map(|p| Z::new((p as f64 * 1.234).sin(), (p as f64 * 0.73).cos()))
        .collect();
    for op in [ComplexOp::N, ComplexOp::T, ComplexOp::H] {
        let mut b = vec![Z::ZERO; x.len()];
        for (src, dst) in x.chunks(n).zip(b.chunks_mut(n)) {
            for ((&i, &j), &z) in row.iter().zip(&col).zip(&value) {
                match op {
                    ComplexOp::N => dst[i] += z * src[j],
                    ComplexOp::T => dst[j] += z * src[i],
                    ComplexOp::H => dst[j] += z.conj() * src[i],
                }
            }
        }
        let got = solver.solve_multi_rhs_op(&b, width, op).unwrap();
        assert!(
            x.iter().zip(&got).all(|(&x, &y)| (x - y).norm() < 1e-12),
            "{op:?}"
        );
    }
}

#[test]
fn btf_gp_rejects_overflowing_magnitudes_on_refactor() {
    // One directed cycle and a singleton. The large sparse BTF block
    // refreshes its scaling from the values supplied on each call.
    let n = 129;
    let mut row = Vec::new();
    let mut col = Vec::new();
    let mut data = Vec::new();
    for j in 0..n {
        row.push(j);
        col.push(j);
        data.push(Z::new(4., 0.));
        if j != n - 1 {
            row.push((j + 1) % (n - 1));
            col.push(j);
            data.push(Z::ONE);
        }
    }
    let a = Matrix::from_triplets(n, n, &row, &col, &data).unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            btf: crate::BtfMode::Force,
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let h = solver.analysis.as_ref().unwrap();
    assert!(matches!(h.plan, HybridPlan::BtfKlu { .. }));
    assert!(h.btf_pre_mf.is_empty());
    let mut changed = a.values.clone();
    changed[0] = Z::new(1.5e308, 1.5e308);
    assert!(matches!(
        solver.refactor_values(&changed),
        Err(E::InvalidMatrix(_))
    ));
    assert!(!solver.is_factored());
    solver.refactor_values(&a.values).unwrap();
}

#[test]
fn unscaled_symmetric_root_uses_both_pivot_scales() {
    let a = Matrix::new(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        [1e-37, 1e-18, 1e-18, 1.].map(|r| Z::new(r, 0.)).to_vec(),
    )
    .unwrap();
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            btf: crate::BtfMode::Off,
            scaling: crate::ScalingMode::None,
            ordering: crate::OrderingStrategy::Natural,
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    // A row pivot at the root suffices, without a second full factorization.
    assert!(solver.factors.as_ref().unwrap().is_symmetric());
    let x = solver.solve(&[a.values[0], a.values[1]]).unwrap();
    assert!((x[0] - Z::ONE).norm() < 1e-13 && x[1].norm() < 1e-13);
}

#[test]
fn stalled_single_hermitian_solve_retries_hermitian_in_double() {
    let n = 129;
    let a = Matrix {
        n_rows: n,
        n_cols: n,
        col_ptr: (0..=n).map(|i| i * n).collect(),
        row_idx: (0..n).cycle().take(n * n).collect(),
        values: (0..n * n)
            .map(|p| {
                let (i, j) = (p % n, p / n);
                if i == j {
                    Z::from(4.)
                } else {
                    Z::new(0.001, if i < j { 0.0002 } else { -0.0002 })
                }
            })
            .collect(),
    };
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            num_threads: 2,
            btf: crate::BtfMode::Off,
            ordering: crate::OrderingStrategy::Natural,
            scaling: crate::ScalingMode::None,
            precision: PrecisionMode::Fp32Ir,
            ir_max_iters: 1,
            use_gmres_ir: false,
            ..LuOptions::default()
        },
    )
    .unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp32);
    let Some(Factors::Panels {
        symmetric_input: Symmetry::HermitianBlocks,
        fronts,
        ..
    }) = &mut solver.factors
    else {
        panic!("missing single-precision Hermitian factors");
    };
    // Corrupt the preconditioner while retaining the original matrix.
    let f = fronts.iter_mut().find(|f| f.k > 0).unwrap();
    f.saved.weaken_pivot();
    let rhs = vec![Z::new(0.25, 1.); 5 * n];
    let x = solver.solve_multi_rhs_op(&rhs, 5, ComplexOp::H).unwrap();
    assert_eq!(solver.stats().precision_used, ActualPrecision::Fp64Fallback);
    assert!(matches!(
        solver.factors,
        Some(Factors::Panels {
            symmetric_input: Symmetry::HermitianBlocks,
            ..
        })
    ));
    let mut ax = vec![Z::ZERO; n];
    for y in x.chunks_exact(n) {
        a.spmv(y, &mut ax);
        assert!(ax.iter().all(|&z| (z - rhs[0]).norm() <= 1e-12));
    }
}

#[test]
fn stalled_symmetric_correction_retries_the_original_general_system() {
    let n = 129;
    let mut a = Matrix {
        n_rows: n,
        n_cols: n,
        col_ptr: (0..=n).map(|i| i * n).collect(),
        row_idx: (0..n).cycle().take(n * n).collect(),
        values: vec![Z::new(0.001, -0.0002); n * n],
    };
    for i in 0..n {
        a.values[i * (n + 1)] = Z::new(3., -0.1);
    }
    a.values[n] += Z::from(f64::EPSILON);
    let mut solver = ComplexLuSolver::analyze_and_factor(
        &a,
        LuOptions {
            num_threads: 2,
            btf: crate::BtfMode::Off,
            ordering: crate::OrderingStrategy::Natural,
            ir_max_iters: 1,
            use_gmres_ir: false,
            ..LuOptions::default()
        },
    )
    .unwrap();
    // Fault injection makes the first correction diverge deterministically.
    // The full matrix stored for residuals and the retry remains untouched.
    let Some(Factors::Panels {
        symmetric_input: Symmetry::Roundoff,
        fronts,
        ..
    }) = &mut solver.factors
    else {
        panic!("expected roundoff-symmetric factors")
    };
    let f = fronts
        .iter_mut()
        .find(|f| f.upper == Upper::Transpose && f.k > 0)
        .unwrap();
    f.saved.weaken_pivot();
    let rhs = vec![Z::ONE; n];
    // All-zero columns converge immediately. A failing column in a
    // later block must restart the entire adjoint solve in double precision.
    let mut batch = vec![Z::ZERO; 37 * n];
    batch[33 * n..34 * n].fill(Z::new(-1., 0.4));
    let out = solver
        .solve_multi_rhs_op(&batch, 37, crate::ComplexOp::H)
        .unwrap();
    assert!(
        out[..33 * n]
            .iter()
            .chain(&out[34 * n..])
            .all(|&z| z == Z::ZERO)
    );
    for i in 0..n {
        let mut r = batch[33 * n + i];
        for j in 0..n {
            r -= a.values[i * n + j].conj() * out[33 * n + j];
        }
        assert!(r.norm() < 1e-12);
    }
    assert!(matches!(
        solver.factors,
        Some(Factors::Panels {
            symmetric_input: Symmetry::General,
            ..
        })
    ));
    let previous = solver.stats().clone();
    assert!(solver.solve(&[Z::ZERO]).is_err());
    assert!(solver.solve(&vec![Z::new(0., f64::NAN); n]).is_err());
    assert_eq!(solver.stats(), &previous);
    let x = solver.solve(&rhs).unwrap();
    assert!(solver.stats().backward_err <= solver.options().ir_tol);
    for i in 0..n {
        let mut r = rhs[i];
        for j in 0..n {
            r -= a.values[j * n + i] * x[j];
        }
        assert!(r.norm() < 1e-12);
    }
}

#[test]
fn symmetry_requires_local_bounds_and_plain_transpose() {
    let (ptr, idx) = ([0, 2, 4], [0, 1, 0, 1]);
    let x = Z::new(0.125, -0.5);
    let tol = 16. * f64::EPSILON;
    let classify =
        |a: Z, b: Z, d: Z, limit| symmetry(&ptr, &idx, &[Z::ONE, a, b, d], &[1.; 2], limit);
    assert_eq!(classify(x, x, Z::ONE, 0.), Symmetry::Exact);
    assert_eq!(classify(x, x.conj(), Z::ONE, tol), Symmetry::General);
    assert_eq!(classify(x, x, Z::ZERO, tol), Symmetry::General);
    let y = x + Z::from(f64::EPSILON);
    assert_eq!(classify(x, y, Z::ONE, 0.), Symmetry::General);
    assert_eq!(classify(x, y, Z::ONE, tol), Symmetry::Roundoff);
    // An unpaired entry is small relative to column 0 only.
    let z = Z::from(f64::EPSILON);
    assert_eq!(classify(z, Z::ZERO, z, tol), Symmetry::General);
    for (cp, ri, vals) in [
        ([0, 1, 3], [0, 0, 1], [Z::ONE, z, Z::ONE]),
        ([0, 2, 3], [0, 1, 1], [Z::ONE, z, Z::ONE]),
    ] {
        assert_eq!(symmetry(&cp, &ri, &vals, &[1.; 2], tol), Symmetry::Roundoff);
        assert_eq!(symmetry(&cp, &ri, &vals, &[1.; 2], 0.), Symmetry::General);
        assert_eq!(
            symmetry(&cp, &ri, &[Z::ONE, Z::ZERO, Z::ONE], &[1.; 2], 0.),
            Symmetry::Exact
        );
    }
    // Several small unpaired upper entries overwhelm one local bound.
    assert_eq!(
        symmetry(
            &[0, 1, 2, 5],
            &[0, 1, 0, 1, 2],
            &[Z::ONE, Z::ONE, z * 10., z * 10., Z::ONE],
            &[1.; 3],
            tol
        ),
        Symmetry::General
    );
    // A unit skew hidden by 1e18 in both columns dominates the scaled
    // submatrix. It must not be discarded by the symmetric solver.
    let cp = [0, 3, 5, 8];
    let ri = [0, 1, 2, 0, 1, 0, 1, 2];
    let v = [1e36, 1e18, 1e18, 1e18, 4., 1e18, 1., 4.].map(Z::from);
    assert_eq!(symmetry(&cp, &ri, &v, &[1.; 3], tol), Symmetry::Roundoff);
    assert_eq!(
        symmetry(&cp, &ri, &v, &[1e-18, 1., 1.], tol),
        Symmetry::General
    );
}

struct Frame<'a, F> {
    s: usize,
    sym: &'a SymbolicLu,
    map: &'a UnsymPermMap,
    entry: &'a F,
    rows: Vec<usize>,
    cols: Vec<usize>,
    kids: Vec<(usize, usize, Contribution)>,
    prior: Option<Front>,
    scale: &'a [f64],
    growth: &'a assembly::Growth,
    panel_peak: &'a crate::numeric::rank::Peak,
    q: f64,
    row_max: Option<&'a [f64]>,
    opts: &'a LuOptions,
    pool: &'a DagPool,
    buffers: &'a LargeFrontPool,
    start: Option<Instant>,
    stages: &'a Mutex<[f64; 5]>,
    profile_real: bool,
    kind: Symmetry,
    adjoint: bool,
    symmetric: bool,
    reflect: bool,
    widen: bool,
}

impl<F: Fn(usize, usize, usize) -> Z + Sync> Frame<'_, F> {
    fn factor<T: Entry>(self) -> Result<(Front, Contribution, usize, usize)> {
        let Self {
            s,
            sym,
            map,
            entry,
            mut rows,
            mut cols,
            kids,
            prior,
            scale,
            growth,
            panel_peak,
            q,
            row_max,
            opts,
            pool,
            buffers,
            start,
            stages,
            profile_real,
            kind,
            adjoint,
            symmetric,
            reflect,
            widen,
        } = self;
        let profile = start.is_some();
        let n = rows.len();
        let own = sym.snode_own_cols(s);
        let base = own.len();
        let count = n - sym.snode_update_rows(s).len();
        let extra = count - base;
        // A first child that spans the whole parent in order already owns
        // exactly the initial Schur complement. Carry its original stride
        // and diagonal offset through chains of such fronts. Leave the child
        // order intact to keep the sum of siblings reproducible.
        let mut kids = kids.into_iter();
        let many = assembly::compensated(kids.len(), n, opts.pivot_tol)
            || kids.len() >= 2
                && (T::SINGLE
                    || kids.as_slice().iter().any(|(child, _, cb)| {
                        let ids = sym.snode_update_rows(*child);
                        let delayed = cb.rows.len();
                        let (data, stride) = cb.data.parts::<T>(ids.len() + delayed);
                        assembly::update_growth(
                            data,
                            stride,
                            &cb.cols,
                            ids,
                            symmetric,
                            |z| z.wide().maxabs(),
                            |j| scale[j],
                        )
                    }));
        let inherited = !many
            && extra == 0
            && kids.as_slice().first().is_some_and(|(child, _, cb)| {
                let ids = sym.rel_map_of(*child);
                matches!(cb.data, Update::Direct(..))
                    && ids.len() == n
                    && ids.iter().copied().eq(0..n)
            });
        let (mut slab, ld, origin, clear) = if inherited {
            let (_, _, cb) = kids.next().unwrap();
            let Update::Direct(slab, ld, origin, kind) = cb.data else {
                unreachable!()
            };
            assert_eq!(kind, TypeId::of::<T>());
            (slab, ld, origin, false)
        } else {
            let ld = front_stride::<T>(n);
            let bytes = front_len::<T>(ld, n)? * size_of::<T>();
            let len = bytes.div_ceil(size_of::<f64>());
            let mut slab = if len < 1024 * 1024 / size_of::<f64>() {
                SMALL_FRONT.take()
            } else {
                buffers.acquire_best_fit(len).unwrap_or_default()
            };
            let fresh = slab.try_ensure_len_with_status(len, DEFAULT_MAX_FRONT_BYTES)?;
            (slab, ld, 0, !fresh)
        };
        let capacity = slab.capacity_bytes();
        let pairs = T::write(slab.as_mut_slice());
        let a = &mut pairs[origin * (ld + 1)..];
        // Older slabs may have a larger physical capacity. Partition
        // only the active frame into complete columns plus the last tail.
        let a = &mut a[..(n - 1) * ld + n];
        let shift = |i: usize| if i < base { i } else { i + extra };
        let initialize = |off: usize, part: &mut [T]| {
            let lo = off / ld;
            let hi = lo + part.len().div_ceil(ld);
            if clear {
                if symmetric {
                    for (j, col) in part.chunks_mut(ld).enumerate() {
                        col[lo + j..n].fill(T::default());
                    }
                } else {
                    part.fill(T::default());
                }
            }
            for local in lo..base.min(hi) {
                let j = own.start + local;
                let dst = &mut part[(local - lo) * ld..];
                for p in map.lower_col_ptr[j]..map.lower_col_ptr[j + 1] {
                    let i = map.lower_new_row[p] as usize;
                    if !symmetric || i >= j {
                        dst[shift(map.lower_local_row[p] as usize)] +=
                            T::from_entry(entry(i, j, map.lower_val_map[p]));
                    }
                }
            }
            // Upper rows contain only off-panel columns. They are sorted
            // by the postordered column in the precomputed scatter map.
            if !symmetric && hi > count {
                for (local, j) in own.clone().enumerate() {
                    let mut p = map.upper_row_ptr[j];
                    let end = map.upper_row_ptr[j + 1];
                    if lo > count {
                        p += map.upper_local_col[p..end]
                            .partition_point(|&c| shift(c as usize) < lo);
                    }
                    while p < end {
                        let col = shift(map.upper_local_col[p] as usize);
                        if col >= hi {
                            break;
                        }
                        let i = map.upper_new_col[p] as usize;
                        part[(col - lo) * ld + local] +=
                            T::from_entry(entry(j, i, map.upper_val_map[p]));
                        p += 1;
                    }
                }
            }
        };
        // One task owns each column until all siblings have contributed.
        // This keeps the floating-point addition order and gives each
        // worker a chance to reuse cleared cache lines. Limit the number
        // of simultaneous segmentation plans on high-degree stars.
        let fused = n >= 192
            && extra == 0
            && !many
            && kids
                .as_slice()
                .iter()
                .all(|(c, _, _)| sym.rel_map_of(*c).is_sorted());
        if many {
            if n >= 384 {
                for_chunks_mut(pool, a, 128 * ld, initialize);
            } else {
                initialize(0, a);
            }
            let blocks = kids.as_slice().iter().map(|(c, offset, cb)| {
                let rel = sym.rel_map_of(*c);
                let (data, stride) = cb.data.parts::<T>(rel.len() + cb.rows.len());
                assembly::Block::new(rel, data, stride, base, extra, *offset, cb.rows.len())
            });
            let reflect = |v: T| if adjoint { v.conjugate() } else { v };
            if T::REAL {
                assembly::merge(
                    a,
                    ld,
                    n,
                    blocks,
                    Some(pool),
                    symmetric,
                    reflect,
                    |v| v.wide().re,
                    |x| T::from_entry(Z::from(x)),
                )
            } else {
                assembly::merge(
                    a,
                    ld,
                    n,
                    blocks,
                    Some(pool),
                    symmetric,
                    reflect,
                    |v| v.wide(),
                    T::from_entry,
                )
            };
            for (_, _, cb) in kids {
                cb.data.release(buffers);
            }
        } else if fused {
            let blocks: Vec<_> = kids
                .as_slice()
                .iter()
                .map(|(c, _, cb)| cb.data.mapped::<T>(sym.rel_map_of(*c)))
                .collect();
            let width = n.div_ceil(pool.num_threads() * 2).clamp(24, 96);
            for_chunks_mut(pool, a, width * ld, |off, part| {
                initialize(off, part);
                for block in &blocks {
                    block.add(off, part, ld, symmetric);
                }
            });
            for (_, _, cb) in kids {
                cb.data.release(buffers);
            }
        } else {
            if n >= 384 {
                for_chunks_mut(pool, a, 128 * ld, initialize);
            } else {
                initialize(0, a);
            }
            for (c, offset, cb) in kids {
                let rel = sym.rel_map_of(c);
                let ids: Vec<_>;
                let mapped = if extra == 0 {
                    rel
                } else {
                    ids = (offset..offset + cb.rows.len())
                        .chain(rel.iter().copied().map(shift))
                        .collect();
                    &ids
                };
                cb.data
                    .assemble(a, ld, mapped, symmetric, adjoint, buffers, pool);
            }
        }
        let mut tiny = 0;
        let real = profile_real
            && (T::REAL
                || a.chunks(ld).enumerate().all(|(j, col)| {
                    col[if symmetric { j } else { 0 }..n]
                        .iter()
                        .all(|z| z.wide().im == 0.)
                }));
        let assembled = profile.then(Instant::now);
        let (k, implicit) = if adjoint {
            symmetric_panel::<_, true>(
                a,
                ld,
                &mut rows,
                &mut cols,
                count,
                sym.is_root(s),
                scale,
                row_max,
                opts,
                &mut tiny,
                pool,
            )?
        } else if symmetric {
            symmetric_panel::<_, false>(
                a,
                ld,
                &mut rows,
                &mut cols,
                count,
                sym.is_root(s),
                scale,
                row_max,
                opts,
                &mut tiny,
                pool,
            )?
        } else {
            (
                panel_from(
                    a,
                    ld,
                    &mut rows,
                    &mut cols,
                    count,
                    sym.is_root(s),
                    scale,
                    row_max,
                    opts,
                    &mut tiny,
                    Some(pool),
                    0,
                )?,
                false,
            )
        };
        if T::SINGLE && growth.weak(a, ld, &cols, k, implicit, T::L_SCALE, T::single_abs) {
            return Err(E::NumericalBreakdown(
                "weak complex FP32 pivot after assembly".into(),
            ));
        }
        if kind == Symmetry::Roundoff
            && (0..k).any(|j| a[j * (ld + 1)].wide().maxabs() * T::L_SCALE <= 1e-9 * scale[cols[j]])
        {
            return Err(breakdown());
        }
        // Preserve the implicit Hermitian update inside its subtree.
        // On the edge to a general parent both triangles are required.
        let promote = reflect && implicit;
        if promote {
            for first in (k..n).step_by(32) {
                let end = (first + 32).min(n);
                for j in first + 1..n {
                    for i in first..end.min(j) {
                        a[j * ld + i] = a[i * ld + j].conjugate();
                    }
                }
            }
        }
        let factored = profile.then(Instant::now);
        let (mut l, mut u) = prior.map(|old| T::take(old.saved)).unwrap_or_default();
        let dim = n - k;
        for (panel, len) in [
            (&mut l, n * k),
            (&mut u, if implicit { 0 } else { k * dim }),
        ] {
            panel.clear();
            if panel.capacity() > len.saturating_mul(4).max(1024) {
                *panel = Vec::new();
            }
        }
        let direct =
            !widen && dim >= 128 && capacity <= (dim * dim).saturating_mul(3 * size_of::<T>());
        let mut hi = save_panel(a, ld, n, k, implicit, Some(&mut l), pool)?.max(1.);
        if dim > 0 && !implicit {
            hi = hi.max(save_panel(
                &a[k * ld..],
                ld,
                k,
                dim,
                false,
                Some(&mut u),
                pool,
            )?);
        }
        if !T::SINGLE {
            panel_peak.include(if implicit { (hi * hi) * hi } else { hi * hi });
        }
        let saved = T::saved(PanelPair {
            l,
            u,
            upper_factor: if T::SINGLE { T::L_SCALE / q } else { 1. },
        });
        let tail = if dim == 0 {
            &[][..]
        } else {
            &a[k * (ld + 1)..]
        };
        let data = if direct {
            save_panel(tail, ld, dim, dim, implicit && !promote, None, pool)?;
            Update::Direct(slab, ld, origin + k, TypeId::of::<T>())
        } else {
            let update = if widen {
                let mut out = Vec::new();
                copy_panel(
                    tail,
                    ld,
                    dim,
                    dim,
                    implicit && !promote,
                    Some(&mut out),
                    pool,
                    T::Complex::from,
                )?;
                T::Complex::packed(out)
            } else {
                let mut out = Vec::new();
                copy_panel(
                    tail,
                    ld,
                    dim,
                    dim,
                    implicit && !promote,
                    Some(&mut out),
                    pool,
                    |v| v,
                )?;
                T::packed(out)
            };
            recycle(slab, buffers);
            update
        };
        let cb = Contribution {
            rows: rows[k..count].to_vec(),
            cols: cols[k..count].to_vec(),
            data,
        };
        if let (Some(t0), Some(t1), Some(t2)) = (start, assembled, factored) {
            let work = (n as f64).powi(3) - (dim as f64).powi(3);
            let mut profile = stages.lock().unwrap();
            profile[0] += (t1 - t0).as_secs_f64();
            profile[1] += (t2 - t1).as_secs_f64();
            profile[2] += t2.elapsed().as_secs_f64();
            profile[3] += work;
            if real {
                profile[4] += work;
            }
        }
        Ok((
            Front {
                rows,
                cols,
                k,
                real: T::REAL,
                upper: if !implicit {
                    Upper::Stored
                } else if adjoint {
                    Upper::Adjoint
                } else {
                    Upper::Transpose
                },
                saved,
            },
            cb,
            count - k,
            tiny,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn mf(
    sym: &SymbolicLu,
    map: &UnsymPermMap,
    pr: &[usize],
    pc: &[usize],
    dr: &[f64],
    dc: &[f64],
    kind: Symmetry,
    hermitian: &[bool],
    ptr: &[usize],
    idx: &[usize],
    v: &[Z],
    prior: Vec<Front>,
    opts: &LuOptions,
    pool: &DagPool,
    stats: &mut LuStats,
) -> Result<Factors> {
    let ns = sym.num_supernodes;
    // A Ruiz sweep can round the two scales a few ulps apart. Once
    // symmetry of the original values and the permutation is established,
    // use exactly one diagonal congruence for both assembly and solves.
    let profile = crate::symbolic::profile_enabled();
    let profile_real = profile && std::env::var_os("NATIVE_LU_PROFILE_REAL_FRONTS").is_some();
    let t0 = profile.then(Instant::now);
    let global_sym = matches!(kind, Symmetry::Exact | Symmetry::Roundoff);
    let use_single = stats.precision_used == ActualPrecision::Fp32;
    let dc = if global_sym { dr } else { dc };
    if profile {
        eprintln!("[native-lu complex] n={} symmetry={kind:?}", sym.n);
    }
    let unit = dr.iter().chain(dc).all(|&d| d == 1.);
    let mut scale = vec![0f64; sym.n];
    let mut row_max = if global_sym {
        None
    } else {
        unscaled_rows(opts, sym.n)
    };
    if let Some(rows) = &mut row_max {
        for j in 0..sym.n {
            for p in ptr[j]..ptr[j + 1] {
                rows[idx[p]] = rows[idx[p]].max(v[p].maxabs());
            }
        }
        row_max = Some(pr.iter().map(|&i| rows[i]).collect());
    }
    // Read the original CSC once for the pivot guards. Gather and scale
    // directly into each front instead of allocating two more copies of A.
    for_chunks_mut(
        pool,
        &mut scale,
        (sym.n / (pool.num_threads() * 4)).max(2048),
        |off, chunk| {
            for (i, out) in chunk.iter_mut().enumerate() {
                let j = pc[off + i];
                let range = ptr[j]..ptr[j + 1];
                if unit {
                    *out = v[range].iter().map(|z| z.maxabs()).fold(0., f64::max);
                } else {
                    for p in range {
                        let z = v[p].scale(dr[idx[p]], dc[j]);
                        if !z.is_finite() {
                            *out = f64::INFINITY;
                            break;
                        }
                        *out = out.max(z.maxabs());
                    }
                }
            }
        },
    );
    if scale.iter().any(|z| !z.is_finite()) {
        return Err(breakdown());
    }
    // Every contribution uses q A, including subtrees that cross
    // between real and complex arithmetic. Aim at [2^88, 2^89) so a
    // typical factorization still has 39 bits of headroom for growth.
    // Use a lower target for a loose pivot threshold.
    let q = if use_single {
        let peak = scale.iter().copied().fold(0., f64::max);
        let exponent = (peak.to_bits() >> 52) as i32 - 1023;
        let reserve = if opts.pivot_tol < 0.01 {
            (0.01 / opts.pivot_tol.max(1e-12)).log2().ceil().min(20.) as i32
        } else {
            0
        };
        let shift = 88 - reserve - exponent;
        // The entire f32 exponent range remains normal or zero in f64
        // after undoing q and the fixed multiplier scale during the copy.
        if !peak.is_normal() || !(-768..=768).contains(&shift) {
            return Err(E::NumericalBreakdown(
                "complex FP32 scale out of range".into(),
            ));
        }
        let q = f64::from_bits(((1023 + shift) as u64) << 52);
        for x in &mut scale {
            *x *= q;
        }
        if let Some(values) = &mut row_max {
            for x in values {
                *x *= q;
            }
        }
        q
    } else {
        1.
    };
    let entry = |i: usize, j: usize, p: usize| {
        let z = if unit {
            v[p]
        } else {
            v[p].scale(dr[pr[i]], dc[pc[j]])
        };
        if use_single { z * q } else { z }
    };
    // A symmetric root may switch to row-pivoted LU. For the unscaled
    // exact input the row and column maxima are identical in pivot order.
    let row_max = if global_sym && opts.scaling == crate::ScalingMode::None {
        Some(scale.as_slice())
    } else {
        row_max.as_deref()
    };
    if let Some(t0) = t0 {
        eprintln!(
            "[native-lu complex] setup_ms={:.2}",
            t0.elapsed().as_secs_f64() * 1000.
        );
    }
    let panel_peak = crate::numeric::rank::Peak::default();
    let growth = assembly::Growth::new(if use_single { sym.n } else { 0 });
    let real_flags = real_subtrees(sym, map, v);
    let mut old = prior.into_iter();
    let slots: Vec<_> = (0..ns)
        .map(|s| {
            // The DAG can retain all slots until a late separator is ready.
            // Release incompatible allocations before launching the workers.
            let real = real_flags.get(s).copied().unwrap_or(false);
            let reuse = old.next().filter(|f| {
                f.real == real
                    && matches!(f.saved, Saved::Single(_) | Saved::SingleReal(_)) == use_single
            });
            Mutex::new((reuse, None::<Contribution>, 0, 0))
        })
        .collect();
    drop(old);
    let error = OnceLock::new();
    let buffers = LargeFrontPool::with_limits(2 * pool.num_threads() + 8, ACTIVE_CB_POOL_MAX_BYTES);
    let stages = Mutex::new([0f64; 5]);
    let run = |s: usize| -> Result<()> {
        let start = profile.then(Instant::now);
        let adjoint = hermitian.get(s).copied().unwrap_or(false);
        let symmetric = global_sym || adjoint;
        let own = sym.snode_own_cols(s);
        let base = own.len();
        let mut rows: Vec<_> = own.clone().collect();
        let mut cols = rows.clone();
        let mut kids = vec![];
        for &child in sym.snode_children_of(s) {
            let mut slot = slots[child].lock().unwrap();
            let cb = slot.1.take().unwrap();
            let offset = rows.len();
            rows.extend_from_slice(&cb.rows);
            cols.extend_from_slice(&cb.cols);
            kids.push((child, offset, cb))
        }
        let count = rows.len();
        let extra = count - base;
        // A chain of rejected symmetric pivots can inflate the dense
        // workspace far past the symbolic estimate. Retry general LU
        // before growing the slab.
        if symmetric && extra > 256 && extra > base.saturating_mul(4) {
            return Err(E::NumericalBreakdown(
                "too many delayed symmetric pivots".into(),
            ));
        }
        rows.extend_from_slice(sym.snode_update_rows(s));
        cols.extend_from_slice(sym.snode_update_rows(s));
        let prior = slots[s].lock().unwrap().0.take();
        let real = real_flags.get(s).copied().unwrap_or(false);
        let frame = Frame {
            s,
            sym,
            map,
            entry: &entry,
            rows,
            cols,
            kids,
            prior,
            scale: &scale,
            growth: &growth,
            panel_peak: &panel_peak,
            q,
            row_max,
            opts,
            pool,
            buffers: &buffers,
            start,
            stages: &stages,
            profile_real,
            kind,
            adjoint,
            symmetric,
            reflect: adjoint && !sym.is_root(s) && !hermitian[sym.snode_parent[s]],
            widen: real && !sym.is_root(s) && !real_flags[sym.snode_parent[s]],
        };
        let (front, cb, delay, tiny) = match (use_single, real) {
            (false, false) => frame.factor::<Z>()?,
            (false, true) => frame.factor::<f64>()?,
            (true, false) => frame.factor::<C32>()?,
            (true, true) => frame.factor::<f32>()?,
        };
        *slots[s].lock().unwrap() = (Some(front), Some(cb), delay, tiny);
        Ok(())
    };
    let task = |s| {
        if error.get().is_none() {
            if let Err(e) = run(s) {
                let _ = error.set(e);
            }
        }
    };
    if sym.est_flops < 1e6 || pool.num_threads() == 1 {
        for s in 0..ns {
            task(s);
            if error.get().is_some() {
                break;
            }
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
    buffers.return_to_global();
    if let Some(e) = error.into_inner() {
        let split = matches!(e, E::Singular(_))
            && !use_single
            && kind == Symmetry::General
            && hermitian.is_empty()
            && opts.small_pivot_tol == 0.
            && opts.supernode_relax > 1
            && ns < sym.n;
        drop(slots);
        if split
            && let Some((fundamental, scatter, retry)) =
                assembly::split_plan(sym, map, pr, pc, opts, pool)?
        {
            return mf(
                &fundamental,
                &scatter,
                pr,
                pc,
                dr,
                dc,
                kind,
                &[],
                ptr,
                idx,
                v,
                Vec::new(),
                &retry,
                pool,
                stats,
            );
        }
        return Err(e);
    }
    if profile {
        let [assemble, panel, save, total, real] = stages.into_inner().unwrap();
        eprintln!(
            "[native-lu complex] aggregate_worker_s assembly={assemble:.4} panel={panel:.4} store={save:.4}"
        );
        if !hermitian.is_empty() {
            eprintln!(
                "[native-lu complex] Hermitian fronts {}/{}",
                hermitian.iter().filter(|&&b| b).count(),
                ns
            );
        }
        if profile_real {
            eprintln!(
                "[native-lu complex] real_front_share={:.4}",
                real / total.max(1.)
            );
        }
    }
    let initial_stats = stats.clone();
    stats.num_supernodes += ns;
    let fronts: Vec<_> = slots
        .into_iter()
        .map(|slot| {
            let (f, _, delay, tiny) = slot.into_inner().unwrap();
            let f = f.unwrap();
            stats.delayed_pivots += delay;
            stats.tiny_pivots += tiny;
            f.record(stats);
            f
        })
        .collect();
    let check = if !use_single && opts.small_pivot_tol == 0. {
        let scale = &scale;
        let diag = fronts.iter().flat_map(|f| {
            (0..f.k).map(move |j| {
                let (r, c) = (f.rows[j], f.cols[j]);
                let bound = row_max.map_or(scale[c], |rm| scale[c].min(rm[r]));
                (
                    r,
                    c,
                    f.saved.entry(j * (f.rows.len() + 1), false).maxabs(),
                    bound,
                )
            })
        });
        let least = scale.iter().copied().fold(f64::INFINITY, f64::min);
        crate::numeric::rank::Candidates::weakest(
            diag,
            pr,
            pc,
            opts.pivot_tol,
            panel_peak.bound(least),
            |growth| {
                for f in &fronts {
                    // The strict rank pass only runs on double panels.
                    match &f.saved {
                        Saved::Packed(p) => crate::numeric::rank::update_growth(
                            f.rows.len(),
                            &f.cols,
                            f.k,
                            &p.l,
                            &p.u,
                            f.upper != Upper::Stored,
                            |z| z.maxabs(),
                            |j| scale[j],
                            growth,
                        ),
                        Saved::Real(p) => crate::numeric::rank::update_growth(
                            f.rows.len(),
                            &f.cols,
                            f.k,
                            &p.l,
                            &p.u,
                            f.upper != Upper::Stored,
                            f64::abs,
                            |j| scale[j],
                            growth,
                        ),
                        _ => unreachable!("rank check on a single panel"),
                    }
                }
            },
        )
    } else {
        None
    };
    let factors = Factors::Panels {
        symmetric_input: if hermitian.is_empty() {
            kind
        } else {
            Symmetry::HermitianBlocks
        },
        tree: TreeSolve::build(sym.n, &fronts, &sym.snode_parent, pool.num_threads()),
        fronts,
        pr: pr.to_vec(),
        pc: pc.to_vec(),
        dr: dr.to_vec(),
        dc: dc.to_vec(),
    };
    let entries = (0..sym.n).flat_map(|j| (ptr[j]..ptr[j + 1]).map(move |p| (idx[p], j, v[p])));
    let apply = |b: &[Z], t: bool| Ok(factors.once_with_pool(b, t, Some(pool)));
    if let Some(pivot) = check {
        if pivot.needs_repivot(
            sym.n,
            None,
            |r, c| {
                let col = v[ptr[c]..ptr[c + 1]]
                    .iter()
                    .map(|z| z.maxabs())
                    .fold(0., f64::max);
                let mut row = 0.0f64;
                for (p, &i) in idx.iter().enumerate() {
                    if i == r {
                        row = row.max(v[p].maxabs());
                    }
                }
                row.min(col)
            },
            apply,
            entries.clone(),
        )? {
            debug_assert!(opts.pivot_tol < 1.);
            *stats = initial_stats;
            let mut retry = opts.clone();
            retry.pivot_tol = 1.;
            drop(factors);
            return mf(
                sym,
                map,
                pr,
                pc,
                dr,
                dc,
                Symmetry::General,
                &[],
                ptr,
                idx,
                v,
                Vec::new(),
                &retry,
                pool,
                stats,
            );
        }
    }
    if opts.small_pivot_tol == 0. && sym.n >= 2 {
        // Charge the extra triangular solve to this block alone. Earlier
        // BTF blocks may have a very different factorization cost.
        let work = stats.flops_factor - initial_stats.flops_factor;
        let stored = (stats.nnz_l - initial_stats.nnz_l) + (stats.nnz_u - initial_stats.nnz_u);
        if use_single {
            check_single_inverse(sym.n, ptr, idx, v, &factors, pool)?;
        } else if crate::numeric::rank::probe_small_system(opts, sym.n)
            || work >= 64. * stored as f64
        {
            let raw_peak = v.iter().map(|z| z.maxabs()).fold(0., f64::max);
            crate::numeric::rank::check_inverse(sym.n, raw_peak, apply, entries)?;
        }
    }
    Ok(factors)
}

// Single-solve row-scaled inverse probe for complex FP32 factors.
// Uses scaling-invariant rowwise residual and Skeel response bounds so
// unbalanced nonsingular matrices remain in FP32 while singular or
// beyond-FP32-resolution systems escalate cleanly to FP64.
fn check_single_inverse(
    n: usize,
    ptr: &[usize],
    idx: &[usize],
    v: &[Z],
    factors: &Factors,
    pool: &DagPool,
) -> Result<()> {
    let mut row_scale = vec![0.0f64; n];
    for (&i, &z) in idx.iter().zip(v) {
        row_scale[i] = row_scale[i].max(z.maxabs());
    }
    let peak = row_scale.iter().copied().fold(0., f64::max);
    if !peak.is_normal() || row_scale.contains(&0.) {
        return Err(E::NumericalBreakdown(
            "invalid row scale in complex FP32 inverse probe".into(),
        ));
    }
    // Center b around sqrt(peak) to leave headroom for both b and x
    // under extreme uniform scaling.
    let g = crate::numeric::rank::probe_scale(peak).recip();
    let mut b = crate::numeric::rank::probe_rhs::<Z>(n, 1.);
    for (s, rhs) in row_scale.iter_mut().zip(&mut b) {
        *s *= g;
        *rhs = *rhs * *s;
    }
    let x = factors.once_with_pool(&b, false, Some(pool));
    if x.iter().any(|z| !z.is_finite()) {
        return Err(E::NumericalBreakdown(
            "nonfinite complex FP32 inverse response".into(),
        ));
    }
    let mut r = b;
    let mut skeel = 0.0f64;
    let min_den = f64::MIN_POSITIVE * 1e12;
    for j in 0..n {
        let xj = x[j];
        let xm = xj.maxabs();
        for p in ptr[j]..ptr[j + 1] {
            let i = idx[p];
            let aij = v[p];
            r[i] -= aij * xj;
            let den = row_scale[i];
            if den >= min_den {
                let ratio = (aij.maxabs() * xm) / den;
                if !ratio.is_finite() {
                    skeel = f64::INFINITY;
                } else if ratio > skeel {
                    skeel = ratio;
                }
            }
        }
    }
    let mut scaled_res = 0.0f64;
    for i in 0..n {
        let den = row_scale[i];
        if den >= min_den {
            let rr = r[i].maxabs() / den;
            if !rr.is_finite() {
                scaled_res = f64::INFINITY;
                break;
            }
            if rr > scaled_res {
                scaled_res = rr;
            }
        }
    }
    let cutoff = 32.0 * (f32::EPSILON as f64);
    if !scaled_res.is_finite() || scaled_res > 1e-2 || !skeel.is_finite() || skeel * cutoff >= 1.0 {
        return Err(E::NumericalBreakdown(format!(
            "complex FP32 inverse probe requires FP64 (res={scaled_res:e}, skeel={skeel:e})"
        )));
    }
    Ok(())
}
