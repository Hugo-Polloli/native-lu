//! `native-lu`: Pure-Rust, zero-dependency, AVX-512 + multi-threaded general unsymmetric
//! sparse direct LU solver (`PAQ = LU`).

pub mod complex;
pub use complex::{C64, Complex64, Complex128, ComplexCscMatrix, ComplexLuSolver, ComplexOp};
pub mod ffi;
pub mod kernel;
pub mod matrix;
pub mod numeric;
pub mod ordering;
pub mod parallel;
pub mod preproc;
mod refinement;
pub mod symbolic;
pub mod types;

pub use matrix::{CscMatrix, CsrMatrix, TripletMatrix};
pub use types::{
    ActualPrecision, BtfDecomposition, BtfMode, LuError, LuOptions, LuStats, MatchingResult,
    OrderingStrategy, PrecisionMode, ScalingMode,
};

use std::time::Instant;

use crate::numeric::fp32::{
    Fp32FactorWorkspace, Fp32LuFactors, factor_fp32_using_plan, fp32_ir_converged,
    refactor_fp32_using_plan, solve_mixed_ir,
};
use crate::numeric::multifrontal::{
    HybridAnalysis, HybridFactors, HybridPlan, hybrid_analyze, hybrid_analyze_canonical,
    hybrid_factor_with_mixed_block, hybrid_refactor_held_values,
};
use crate::numeric::solve::{LinearFactor, SolveWorkspace, solve_batch_with_ir, solve_direct_ir};
use crate::parallel::DagPool;

/// Crate version string exposed to CLI and C-ABI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// The maximum IEEE 754 exponent is all ones if any input is a NaN
// or infinity. Keep the common case vectorizable and locate the first
// invalid element only when the reduction reports a problem.
#[inline]
fn first_nonfinite(values: &[f64]) -> Option<usize> {
    let mask = f64::INFINITY.to_bits();
    if values.iter().map(|x| x.to_bits() & mask).max() == Some(mask) {
        values.iter().position(|v| !v.is_finite())
    } else {
        None
    }
}

#[inline]
fn validate_finite_slice(vals: &[f64], label: &str) -> Result<(), LuError> {
    if let Some(i) = first_nonfinite(vals) {
        return Err(LuError::InvalidMatrix(format!(
            "non-finite {label} value {} at index {i}",
            vals[i]
        )));
    }
    Ok(())
}

/// Internal storage for the active numerical factorization.
#[derive(Debug)]
enum SolverFactors {
    Hybrid(HybridFactors),
    Fp32 {
        factors: Fp32LuFactors,
        workspace: Fp32FactorWorkspace,
    },
}

impl SolverFactors {
    fn linear(&self) -> &dyn LinearFactor {
        match self {
            Self::Hybrid(hf) => hf,
            Self::Fp32 { factors, .. } => factors,
        }
    }

    fn is_mixed(&self) -> bool {
        match self {
            Self::Hybrid(hf) => hf.stats().precision_used == ActualPrecision::Fp32,
            Self::Fp32 { .. } => true,
        }
    }
}

// On a large, low-fill system a full GMRES cycle can cost
// more than an FP64 factorization by repeatedly streaming the factors.
// Limit the Krylov basis on this path and upgrade if it fails to meet
// the same backward-error target. Standalone FP32 factors have no
// full-precision retry and retain their normal refinement policy.
fn short_mixed_cycle(stats: &LuStats) -> bool {
    stats.n >= 65536 && stats.flops_factor <= 256. * stats.nnz_l.saturating_add(stats.nnz_u) as f64
}

fn precision_retry(error: &LuError) -> bool {
    matches!(
        error,
        LuError::NumericalBreakdown(_) | LuError::Singular(_) | LuError::AllocationFailed(_)
    )
}

/// Sparse input formats can contain large numbers of inactive entries.
/// Keep the original CSC layout for the public fixed-pattern interface.
/// A change to a removed position invalidates the compact symbolic plan.
#[derive(Debug)]
struct InactivePattern {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    kept: Vec<u32>,
    omitted: Vec<u32>,
}

impl InactivePattern {
    fn analyze(
        a: CscMatrix,
        opts: &LuOptions,
        pool: &DagPool,
    ) -> Result<(CscMatrix, Option<Self>, HybridAnalysis), LuError> {
        let nnz = a.values.len();
        // Honor explicit analysis choices and keep small patterns intact.
        // On meshes with repeated groups, an inexpensive quotient ordering
        // also pays off on moderately sized matrices.
        let eligible = opts.ordering == OrderingStrategy::Auto
            && opts.btf == BtfMode::Auto
            && opts.scaling == ScalingMode::Auto
            && (1 << 18..=u32::MAX as usize).contains(&nnz)
            && a.is_square();
        if eligible {
            let width = a.n_cols.div_ceil((2 * pool.num_threads()).max(1)).max(2048);
            let mut zeros = vec![0usize; a.n_cols.div_ceil(width)];
            crate::parallel::for_chunks_mut(pool, &mut zeros, 1, |i, dst| {
                let j = i * width;
                let cols = a.col_ptr[j]..a.col_ptr[(j + width).min(a.n_cols)];
                dst[0] = a.values[cols].iter().filter(|&&v| v == 0.).count();
            });
            let count = zeros.iter().sum::<usize>();
            if count >= nnz.div_ceil(8) {
                let groups = crate::ordering::equations::groups(&a);
                if nnz >= 1 << 20 || groups.is_some() {
                    let (compact, kept, omitted) = Self::strip(&a, width, &zeros, count, pool);
                    if let Ok(plan) =
                        hybrid_analyze_canonical(&compact, opts, pool, groups.as_deref())
                    {
                        let original = Self {
                            col_ptr: a.col_ptr,
                            row_idx: a.row_idx,
                            kept,
                            omitted,
                        };
                        return Ok((compact, Some(original), plan));
                    }
                }
            }
        }
        // Stored zeros can complete a structural transversal even when
        // the initial numerical snapshot is singular. In that case run
        // the ordinary full-pattern analysis and return its result.
        let plan = hybrid_analyze_canonical(&a, opts, pool, None)?;
        Ok((a, None, plan))
    }

    // Each column range has known lengths in the compact CSC and both
    // value maps. Splitting the slices at those offsets preserves input
    // order independently of the order in which the tasks run.
    fn strip(
        a: &CscMatrix,
        width: usize,
        zeros: &[usize],
        count: usize,
        pool: &DagPool,
    ) -> (CscMatrix, Vec<u32>, Vec<u32>) {
        fn take<'a, T>(slice: &mut &'a mut [T], n: usize) -> &'a mut [T] {
            let (left, right) = std::mem::take(slice).split_at_mut(n);
            *slice = right;
            left
        }
        let nnz = a.nnz() - count;
        let mut col_ptr = vec![0; a.n_cols + 1];
        let mut row_idx = vec![0; nnz];
        let mut values = vec![0.; nnz];
        let mut kept = vec![0; nnz];
        let mut omitted = vec![0; count];
        let mut rows = &mut row_idx[..];
        let mut vals = &mut values[..];
        let mut keep = &mut kept[..];
        let mut skip = &mut omitted[..];
        let mut first = 0;
        let mut parts = Vec::with_capacity(zeros.len());
        for (i, cp) in col_ptr[1..].chunks_mut(width).enumerate() {
            let col = i * width;
            let len = a.col_ptr[col + cp.len()] - a.col_ptr[col] - zeros[i];
            parts.push((
                first,
                cp,
                take(&mut rows, len),
                take(&mut vals, len),
                take(&mut keep, len),
                take(&mut skip, zeros[i]),
            ));
            first += len;
        }
        crate::parallel::for_chunks_mut(pool, &mut parts, 1, |i, part| {
            let (first, cp, rows, vals, keep, skip) = &mut part[0];
            let mut k = 0;
            let mut z = 0;
            for (j, pointer) in cp.iter_mut().enumerate() {
                let col = i * width + j;
                for p in a.col_ptr[col]..a.col_ptr[col + 1] {
                    if a.values[p] == 0. {
                        skip[z] = p as u32;
                        z += 1;
                    } else {
                        rows[k] = a.row_idx[p];
                        vals[k] = a.values[p];
                        keep[k] = p as u32;
                        k += 1;
                    }
                }
                *pointer = *first + k;
            }
            debug_assert_eq!((k, z), (keep.len(), skip.len()));
        });
        let compact = CscMatrix {
            n_rows: a.n_rows,
            n_cols: a.n_cols,
            col_ptr,
            row_idx,
            values,
        };
        (compact, kept, omitted)
    }
}

/// High-level general unsymmetric sparse direct LU solver (`PAQ = LU`).
///
/// Typical lifecycle:
/// 1. `let mut solver = LuSolver::new(LuOptions::default());`
/// 2. `solver.analyze(&a)?;`
/// 3. `solver.factor(&a)?;`
/// 4. `let x = solver.solve(&b)?;`
/// 5. For repeated Newton-Raphson / IPM iterations with identical sparsity pattern:
///    `solver.refactor_values(&new_values)?;`
#[derive(Debug)]
pub struct LuSolver {
    options: LuOptions,
    pool: Option<DagPool>,
    matrix: Option<CscMatrix>,
    inactive: Option<InactivePattern>,
    analysis: Option<HybridAnalysis>,
    factors: Option<SolverFactors>,
    solve_ws: SolveWorkspace,
    cached_a_inf: Option<f64>,
    cached_a_one: Option<f64>,
    stats: LuStats,
    analyzed: bool,
    factored: bool,
    /// Remember an FP32 failure/fallback on this handle so subsequent factor/refactor calls
    /// skip retrying FP32 and go directly to FP64.
    fp32_failed: bool,
}

impl LuSolver {
    /// Create a new unanalyzed solver with the given options.
    pub fn new(options: LuOptions) -> Self {
        Self {
            options,
            pool: None,
            matrix: None,
            inactive: None,
            analysis: None,
            factors: None,
            solve_ws: SolveWorkspace::new(),
            cached_a_inf: None,
            cached_a_one: None,
            stats: LuStats::default(),
            analyzed: false,
            factored: false,
            fp32_failed: false,
        }
    }

    /// Convenience constructor: analyze and factor `matrix` in one call.
    pub fn analyze_and_factor(matrix: &CscMatrix, options: LuOptions) -> Result<Self, LuError> {
        let mut solver = Self::new(options);
        solver.analyze(matrix)?;
        solver.factor(matrix)?;
        Ok(solver)
    }

    /// Ensure the persistent worker thread pool is initialized.
    #[inline]
    fn ensure_pool(&mut self) -> &DagPool {
        if self.pool.is_none() {
            self.pool = Some(DagPool::new(self.options.num_threads));
        }
        self.pool.as_ref().expect("pool initialized")
    }

    /// Run preprocessing (MC64 matching/equilibration), BTF decomposition, fill-reducing ordering,
    /// and symbolic analysis on `matrix`.
    pub fn analyze(&mut self, matrix: &CscMatrix) -> Result<(), LuError> {
        matrix.validate()?;
        self.analyze_owned(matrix.clone())
    }

    // The Rust entry point validates before cloning. The C parser has
    // already validated all columns, including entries we might omit.
    pub(crate) fn analyze_owned(&mut self, matrix: CscMatrix) -> Result<(), LuError> {
        self.options.validate()?;
        let _ = self.ensure_pool();
        let pool = self.pool.as_ref().expect("pool initialized");
        let start = Instant::now();
        let (matrix, inactive, mut analysis) =
            InactivePattern::analyze(matrix, &self.options, pool)?;
        analysis.analyze_ms = start.elapsed().as_secs_f64() * 1000.;
        let stats = Self::analysis_stats(
            &analysis,
            inactive
                .as_ref()
                .map_or(analysis.nnz_a, |full| full.row_idx.len()),
        );
        self.matrix = Some(matrix);
        self.inactive = inactive;
        self.analysis = Some(analysis);
        self.factors = None;
        self.cached_a_inf = None;
        self.cached_a_one = None;
        self.stats = stats;
        self.analyzed = true;
        self.factored = false;
        self.fp32_failed = false;
        Ok(())
    }

    fn analysis_stats(analysis: &HybridAnalysis, nnz_a: usize) -> LuStats {
        let mut stats = LuStats {
            n: analysis.n,
            nnz_a,
            analyze_ms: analysis.analyze_ms,
            ordering_used: analysis.ordering_used,
            ..LuStats::default()
        };
        match &analysis.plan {
            HybridPlan::BtfKlu { btf, .. } => {
                stats.num_btf_blocks = btf.num_blocks;
                stats.max_btf_block = btf.max_block_size;
                stats.num_singletons = btf.singletons;
            }
            HybridPlan::Multifrontal { symbolic, .. } => {
                stats.num_btf_blocks = usize::from(analysis.n > 0);
                stats.max_btf_block = analysis.n;
                stats.num_singletons = usize::from(analysis.n == 1);
                stats.num_supernodes = symbolic.num_supernodes;
                stats.flops_factor = symbolic.est_flops;
            }
            HybridPlan::SparseGp { .. } => {
                stats.num_btf_blocks = usize::from(analysis.n > 0);
                stats.max_btf_block = analysis.n;
                stats.num_singletons = usize::from(analysis.n == 1);
            }
        }

        stats
    }

    /// Keep analysis diagnostics available while dropping every numerical
    /// statistic from a factorization that is no longer usable.
    fn discard_factors(&mut self) {
        self.factored = false;
        self.factors = None;
        self.stats =
            Self::analysis_stats(self.analysis.as_ref().expect("analyzed solver"), self.nnz());
    }

    /// Perform numerical factorization of `matrix` (must match the analyzed pattern).
    pub fn factor(&mut self, matrix: &CscMatrix) -> Result<(), LuError> {
        if !self.analyzed {
            self.analyze(matrix)?;
        } else {
            if matrix.n_rows != self.n() || matrix.n_cols != self.n() {
                return Err(LuError::DimensionMismatch(format!(
                    "factor matrix shape {}x{} != analyzed {}x{}",
                    matrix.n_rows,
                    matrix.n_cols,
                    self.n(),
                    self.n()
                )));
            }
            if let Some(analyzed) = &self.matrix {
                let (cp, ri) = match &self.inactive {
                    Some(full) => (&full.col_ptr, &full.row_idx),
                    None => (&analyzed.col_ptr, &analyzed.row_idx),
                };
                if &matrix.col_ptr != cp || &matrix.row_idx != ri {
                    return Err(LuError::InvalidMatrix(
                        "factor matrix sparsity pattern differs from analyzed pattern; call analyze() first".into(),
                    ));
                }
            }
        }
        self.factor_values(&matrix.values)
    }

    /// Perform numerical factorization using a raw values slice matching the analyzed pattern.
    pub fn factor_values(&mut self, values: &[f64]) -> Result<(), LuError> {
        if !self.analyzed {
            return Err(LuError::InvalidOption(
                "factor_values called before analyze".into(),
            ));
        }
        self.stage_values(values)?;
        self.factor_loaded()
    }

    /// Copy the new values and report whether an omitted position was
    /// activated. Once promoted, all future factors use the full pattern.
    fn stage_values(&mut self, values: &[f64]) -> Result<bool, LuError> {
        if values.len() != self.nnz() {
            return Err(LuError::DimensionMismatch(format!(
                "values.len() = {} != analyzed nnz = {}",
                values.len(),
                self.nnz()
            )));
        }
        validate_finite_slice(values, "matrix")?;
        self.cached_a_inf = None;
        self.cached_a_one = None;
        let pool = self.pool.as_ref().expect("analyzed solver has a pool");
        let mat = self.matrix.as_mut().expect("matrix analyzed");
        let size = (mat.nnz() / pool.num_threads().max(1)).max(131072);
        if let Some(full) = &self.inactive {
            if full.omitted.iter().any(|&p| values[p as usize] != 0.) {
                // Invalidate before reanalysis. On failure retain the
                // previous analyzed pattern, never stale numerical factors.
                self.factors = None;
                self.factored = false;
                self.stats = Self::analysis_stats(
                    self.analysis.as_ref().expect("matrix analyzed"),
                    values.len(),
                );
                let original = CscMatrix {
                    n_rows: mat.n_rows,
                    n_cols: mat.n_cols,
                    col_ptr: full.col_ptr.clone(),
                    row_idx: full.row_idx.clone(),
                    values: values.to_vec(),
                };
                let plan = hybrid_analyze(&original, &self.options, pool)?;
                self.stats = Self::analysis_stats(&plan, values.len());
                self.analysis = Some(plan);
                self.fp32_failed = false;
                self.matrix = Some(original);
                self.inactive = None;
                return Ok(true);
            }
            crate::parallel::for_chunks_mut(pool, &mut mat.values, size, |offset, dst| {
                for (v, &p) in dst.iter_mut().zip(&full.kept[offset..]) {
                    *v = values[p as usize];
                }
            });
        } else {
            crate::parallel::for_chunks_mut(pool, &mut mat.values, size, |offset, dst| {
                dst.copy_from_slice(&values[offset..offset + dst.len()]);
            });
        }
        Ok(false)
    }

    fn factor_loaded(&mut self) -> Result<(), LuError> {
        // Invalidate any prior factorization before attempting a fresh factor so an error
        // never leaves stale or half-built factors attached to updated matrix values.
        self.discard_factors();
        self.cached_a_inf = None;
        self.cached_a_one = None;

        let _ = self.ensure_pool();
        let pool = self.pool.as_ref().expect("pool initialized");
        let mat = self.matrix.as_ref().expect("matrix analyzed");
        let analysis = self.analysis.as_ref().expect("analysis present");

        let use_fp32 = self.options.precision == PrecisionMode::Fp32Ir
            && !self.fp32_failed
            && matches!(analysis.plan, HybridPlan::Multifrontal { .. });

        if use_fp32 {
            if let HybridPlan::Multifrontal {
                symbolic,
                ordering_used,
            } = &analysis.plan
            {
                let mut ws = Fp32FactorWorkspace::with_threads(pool.num_threads());
                match factor_fp32_using_plan(
                    mat,
                    symbolic,
                    &analysis.matching,
                    &self.options,
                    pool,
                    &mut ws,
                    analysis.mf_perm_cache.as_ref().map(|(_, _, map)| map),
                ) {
                    Ok(mut fp32_fac) => {
                        fp32_fac.stats.analyze_ms = analysis.analyze_ms;
                        fp32_fac.stats.ordering_used = *ordering_used;
                        fp32_fac.stats.num_btf_blocks = usize::from(analysis.n > 0);
                        fp32_fac.stats.max_btf_block = analysis.n;
                        fp32_fac.stats.num_singletons = usize::from(analysis.n == 1);
                        fp32_fac.stats.precision_used = ActualPrecision::Fp32;
                        self.stats = fp32_fac.stats.clone();
                        self.stats.nnz_a = self.nnz();
                        self.factors = Some(SolverFactors::Fp32 {
                            factors: fp32_fac,
                            workspace: ws,
                        });
                        self.factored = true;
                        return Ok(());
                    }
                    Err(e @ LuError::NumericalBreakdown(_))
                    | Err(e @ LuError::Singular(_))
                    | Err(e @ LuError::AllocationFailed(_)) => {
                        if crate::symbolic::profile_enabled() {
                            eprintln!("[FP32-FALLBACK] factor failed -> FP64: {e}");
                        }
                        // Remember FP32 failure on this handle so refactors skip retrying FP32,
                        // and fall back cleanly to FP64 (which also confirms exact singularity).
                        self.fp32_failed = true;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        let mixed_block = self.options.precision == PrecisionMode::Fp32Ir
            && !self.fp32_failed
            && analysis.btf_pre_mf.iter().any(|b| b.dim > analysis.n / 2);
        let hf =
            match hybrid_factor_with_mixed_block(mat, analysis, &self.options, pool, mixed_block) {
                Ok(factors) => factors,
                Err(e) if mixed_block && precision_retry(&e) => {
                    if crate::symbolic::profile_enabled() {
                        eprintln!("[FP32-FALLBACK] diagonal block failed -> FP64: {e}");
                    }
                    self.fp32_failed = true;
                    hybrid_factor_with_mixed_block(mat, analysis, &self.options, pool, false)?
                }
                Err(e) => return Err(e),
            };
        self.install_hybrid(hf);
        Ok(())
    }

    fn install_hybrid(&mut self, hf: HybridFactors) {
        self.stats = hf.stats().clone();
        self.stats.nnz_a = self.nnz();
        if self.options.precision == PrecisionMode::Fp32Ir
            && self.stats.precision_used != ActualPrecision::Fp32
        {
            self.stats.precision_used = ActualPrecision::Fp64Fallback;
        }
        self.factors = Some(SolverFactors::Hybrid(hf));
        self.factored = true;
    }

    /// Fast zero-allocation numerical refactorization for updated matrix values with identical
    /// sparsity pattern (e.g. SPICE Newton-Raphson or IPM steps).
    pub fn refactor_values(&mut self, values: &[f64]) -> Result<(), LuError> {
        if !self.factored || self.factors.is_none() {
            return self.factor_values(values);
        }
        if self.stage_values(values)? {
            return self.factor_loaded();
        }
        let values = &self.matrix.as_ref().expect("matrix analyzed").values[..];
        let pool = self.pool.as_ref().expect("pool initialized");
        let analysis = self.analysis.as_ref().expect("analysis present");

        if self.fp32_failed && self.factors.as_ref().is_some_and(SolverFactors::is_mixed) {
            return self.fallback_fp32_to_fp64();
        }
        let current = self.factors.as_mut().expect("factors present");
        let mixed = current.is_mixed();
        let result = match current {
            SolverFactors::Hybrid(hf) => {
                hybrid_refactor_held_values(values, analysis, hf, &self.options, pool, true)
                    .map(|()| hf.stats().clone())
            }
            SolverFactors::Fp32 { factors, workspace } => {
                let HybridPlan::Multifrontal { symbolic, .. } = &analysis.plan else {
                    unreachable!("standalone FP32 factors require a multifrontal plan")
                };
                refactor_fp32_using_plan(
                    values,
                    symbolic,
                    factors,
                    &self.options,
                    pool,
                    workspace,
                    analysis.mf_perm_cache.as_ref().map(|(_, _, map)| map),
                )
                .map(|()| factors.stats.clone())
            }
        };
        match result {
            Ok(mut stats) => {
                stats.analyze_ms = analysis.analyze_ms;
                stats.ordering_used = analysis.ordering_used;
                stats.nnz_a = self.nnz();
                stats.precision_used = self.stats.precision_used;
                self.stats = stats;
                Ok(())
            }
            Err(e) if mixed && precision_retry(&e) => self.fallback_fp32_to_fp64(),
            Err(e) => {
                self.discard_factors();
                Err(e)
            }
        }
    }

    /// The mixed factor has failed the residual or factorization guard.
    /// Drop it before allocating a double-precision replacement.
    fn fallback_fp32_to_fp64(&mut self) -> Result<(), LuError> {
        self.fp32_failed = true;
        self.discard_factors();
        let pool = self.pool.as_ref().expect("pool initialized");
        let mat = self.matrix.as_ref().expect("matrix present");
        let analysis = self.analysis.as_ref().expect("analysis present");
        let hf = hybrid_factor_with_mixed_block(mat, analysis, &self.options, pool, false)?;
        self.install_hybrid(hf);
        Ok(())
    }

    /// Solve `A x = rhs`, returning `x`.
    pub fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>, LuError> {
        let mut x = vec![0.0; rhs.len()];
        self.solve_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Solve `A x = rhs` into a preallocated output slice `x`.
    pub fn solve_into(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), LuError> {
        self.solve_vector(rhs, x, false)
    }

    fn solve_vector(&mut self, rhs: &[f64], x: &mut [f64], transpose: bool) -> Result<(), LuError> {
        let n = self.n();
        let op = if transpose {
            "solve_transpose"
        } else {
            "solve"
        };
        if !self.factored || self.factors.is_none() {
            return Err(LuError::InvalidOption(format!("{op} called before factor")));
        }
        if rhs.len() != n || x.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "{op} buffer length mismatch: rhs={}, x={}, expected {n}",
                rhs.len(),
                x.len()
            )));
        }
        validate_finite_slice(rhs, "rhs")?;
        if n == 0 {
            return Ok(());
        }
        let start = Instant::now();
        let (iters, berr, report) = loop {
            // A retry can install new factors and still fail to solve.
            // Publish an invalid error estimate until this attempt succeeds.
            self.stats.solve_ms = 0.;
            self.stats.ir_iters = 0;
            self.stats.gmres_inner_iters = 0;
            self.stats.backward_err = f64::INFINITY;
            let factors = self.factors.as_ref().expect("factors present");
            let mat = self.matrix.as_ref().expect("matrix present");
            let pool = self.pool.as_ref();
            let cached = if transpose {
                &mut self.cached_a_one
            } else {
                &mut self.cached_a_inf
            };
            if factors.is_mixed() {
                if !self.fp32_failed {
                    match solve_mixed_ir(
                        mat,
                        factors.linear(),
                        rhs,
                        x,
                        &self.options,
                        transpose,
                        pool,
                        cached,
                        &mut self.solve_ws,
                        short_mixed_cycle(&self.stats),
                    ) {
                        Ok(result) => {
                            if result.2.gmres_total_inner_iters >= 40 {
                                self.fp32_failed = true;
                            }
                            break result;
                        }
                        Err(e) if precision_retry(&e) => {
                            if crate::symbolic::profile_enabled() {
                                eprintln!("[FP32-FALLBACK] refinement failed -> FP64: {e}");
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                self.fallback_fp32_to_fp64()?;
                continue;
            }
            break solve_direct_ir(
                mat,
                factors.linear(),
                rhs,
                x,
                &self.options,
                transpose,
                pool,
                cached,
                &mut self.solve_ws,
            )?;
        };
        self.stats.solve_ms = start.elapsed().as_secs_f64() * 1000.;
        self.stats.ir_iters = iters;
        self.stats.gmres_inner_iters = report.gmres_total_inner_iters;
        self.stats.backward_err = berr;
        Ok(())
    }

    /// Solve `A x = b` in place, overwriting `rhs_and_sol` with `x`.
    pub fn solve_in_place(&mut self, rhs_and_sol: &mut [f64]) -> Result<(), LuError> {
        let rhs = rhs_and_sol.to_vec();
        self.solve_into(&rhs, rhs_and_sol)
    }

    /// Solve the transposed system `A^T x = rhs`, returning `x`.
    pub fn solve_transpose(&mut self, rhs: &[f64]) -> Result<Vec<f64>, LuError> {
        let mut x = vec![0.0; rhs.len()];
        self.solve_transpose_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Solve the transposed system `A^T x = rhs` into `x`.
    pub fn solve_transpose_into(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), LuError> {
        self.solve_vector(rhs, x, true)
    }

    /// Reverse-mode differentiation of `A x = b` reusing the cached LU factorization.
    ///
    /// Given forward solution `x` and upstream gradient `grad_x = dL/dx`, computes
    /// `(grad_a_vals, grad_b)` with zero extra factorizations:
    /// - Solves `A^T w = grad_x`
    /// - `grad_b = w`
    /// - `grad_a_vals[p] = -w[i] * x[j]` for each entry `(i, j)` in the analyzed CSC pattern.
    pub fn backward(
        &mut self,
        x: &[f64],
        grad_x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), LuError> {
        let mut grad_a = vec![0.0; self.nnz()];
        let mut grad_b = vec![0.0; self.n()];
        self.backward_into(x, grad_x, &mut grad_a, &mut grad_b)?;
        Ok((grad_a, grad_b))
    }

    /// Preallocated reverse-mode differentiation of `A x = b` into `grad_a_vals` and `grad_b`.
    pub fn backward_into(
        &mut self,
        x: &[f64],
        grad_x: &[f64],
        grad_a_vals: &mut [f64],
        grad_b: &mut [f64],
    ) -> Result<(), LuError> {
        self.backward_optional_into(Some(x), grad_x, Some(grad_a_vals), grad_b)
    }

    pub(crate) fn backward_optional_into(
        &mut self,
        x: Option<&[f64]>,
        grad_x: &[f64],
        grad_a_vals: Option<&mut [f64]>,
        grad_b: &mut [f64],
    ) -> Result<(), LuError> {
        let n = self.n();
        let nnz = self.nnz();
        if !self.factored || self.factors.is_none() {
            return Err(LuError::InvalidOption(
                "backward called before factor".into(),
            ));
        }
        if grad_x.len() != n || grad_b.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "backward buffer length mismatch: grad_x={}, grad_b={}, expected {n}",
                grad_x.len(),
                grad_b.len()
            )));
        }
        if let Some(ga) = grad_a_vals.as_ref() {
            let xv = x.ok_or_else(|| {
                LuError::InvalidOption("backward requires x when grad_a_vals is requested".into())
            })?;
            if xv.len() != n || ga.len() != nnz {
                return Err(LuError::DimensionMismatch(format!(
                    "backward buffer length mismatch: x={} (expected {n}), grad_a={} (expected {nnz})",
                    xv.len(),
                    ga.len()
                )));
            }
            validate_finite_slice(xv, "x")?;
        }
        if n == 0 {
            return Ok(());
        }
        self.solve_transpose_into(grad_x, grad_b)?;
        if let Some(ga) = grad_a_vals {
            let xv = x.expect("validated above");
            let (col_ptr, row_idx) = match &self.inactive {
                Some(full) => (&full.col_ptr[..], &full.row_idx[..]),
                None => {
                    let mat = self.matrix.as_ref().expect("matrix present");
                    (&mat.col_ptr[..], &mat.row_idx[..])
                }
            };
            for j in 0..n {
                let xj = xv[j];
                for p in col_ptr[j]..col_ptr[j + 1] {
                    let g = -grad_b[row_idx[p]] * xj;
                    if !g.is_finite() {
                        return Err(LuError::NumericalBreakdown(
                            "non-finite matrix gradient in backward".into(),
                        ));
                    }
                    ga[p] = g;
                }
            }
        }
        Ok(())
    }

    /// Solve `A X = B` for `nrhs` column-major right-hand sides (`rhs.len() == n * nrhs`),
    /// returning column-major `X` of length `n * nrhs`.
    pub fn solve_multi_rhs(&mut self, rhs: &[f64], nrhs: usize) -> Result<Vec<f64>, LuError> {
        let mut sol = vec![0.0; rhs.len()];
        self.solve_multi_rhs_into(rhs, &mut sol, nrhs)?;
        Ok(sol)
    }

    /// Solve `A X = B` for `nrhs` column-major right-hand sides into `sol`.
    pub fn solve_multi_rhs_into(
        &mut self,
        rhs: &[f64],
        sol: &mut [f64],
        nrhs: usize,
    ) -> Result<(), LuError> {
        let n = self.n();
        if !self.factored || self.factors.is_none() {
            return Err(LuError::InvalidOption(
                "solve_multi_rhs called before factor".into(),
            ));
        }
        let expected = n.saturating_mul(nrhs);
        if rhs.len() != expected || sol.len() != expected {
            return Err(LuError::DimensionMismatch(format!(
                "solve_multi_rhs length mismatch: rhs={}, sol={}, expected n*nrhs={expected}",
                rhs.len(),
                sol.len()
            )));
        }
        validate_finite_slice(rhs, "rhs")?;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let start = Instant::now();
        let (iters, berr) = loop {
            // A retry can install new factors and still fail to solve.
            // Publish an invalid error estimate until this attempt succeeds.
            self.stats.solve_ms = 0.;
            self.stats.ir_iters = 0;
            self.stats.gmres_inner_iters = 0;
            self.stats.backward_err = f64::INFINITY;
            let factors = self.factors.as_ref().expect("factors present");
            let mat = self.matrix.as_ref().expect("matrix present");
            if !factors.is_mixed() {
                break solve_batch_with_ir(
                    mat,
                    factors.linear(),
                    rhs,
                    sol,
                    nrhs,
                    &self.options,
                    &mut self.solve_ws,
                    false,
                    &mut self.cached_a_inf,
                )?;
            }
            if !self.fp32_failed {
                let mut opts = self.options.clone();
                opts.use_gmres_ir = true;
                opts.ir_tol = opts.ir_tol.min(crate::numeric::fp32::FP32_IR_TARGET_TOL);
                opts.ir_max_iters = opts.ir_max_iters.max(4);
                match solve_batch_with_ir(
                    mat,
                    factors.linear(),
                    rhs,
                    sol,
                    nrhs,
                    &opts,
                    &mut self.solve_ws,
                    true,
                    &mut self.cached_a_inf,
                ) {
                    Ok((i, be)) if fp32_ir_converged(be, self.options.ir_tol) => break (i, be),
                    Ok(_) => {}
                    Err(e) if precision_retry(&e) => {}
                    Err(e) => return Err(e),
                }
            }
            self.fallback_fp32_to_fp64()?;
        };
        self.stats.solve_ms = start.elapsed().as_secs_f64() * 1000.;
        self.stats.ir_iters = iters;
        self.stats.gmres_inner_iters = 0;
        self.stats.backward_err = berr;
        Ok(())
    }

    /// Optionally materialize `(L, U)` as CSC matrices when supported by the active factor engine.
    pub fn extract_lu_csc(&self) -> Option<(CscMatrix, CscMatrix)> {
        match self.factors.as_ref()? {
            SolverFactors::Hybrid(hf) => hf.extract_lu_csc(),
            SolverFactors::Fp32 { .. } => None,
        }
    }

    /// Return current solver statistics.
    #[inline]
    pub fn stats(&self) -> &LuStats {
        &self.stats
    }

    /// Return solver configuration options.
    #[inline]
    pub fn options(&self) -> &LuOptions {
        &self.options
    }

    /// Matrix order `n` (`0` before `analyze`).
    #[inline]
    pub fn n(&self) -> usize {
        self.matrix.as_ref().map_or(0, |m| m.n_cols)
    }

    /// Matrix nonzero count (`0` before `analyze`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.inactive.as_ref().map_or_else(
            || self.matrix.as_ref().map_or(0, CscMatrix::nnz),
            |p| p.row_idx.len(),
        )
    }

    /// Returns `true` if `analyze` has succeeded.
    #[inline]
    pub fn is_analyzed(&self) -> bool {
        self.analyzed
    }

    /// Returns `true` if `factor` has succeeded.
    #[inline]
    pub fn is_factored(&self) -> bool {
        self.factored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_filter_ranges_include_empty_and_all_zero_columns() {
        let n = 13;
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        let mut vals = Vec::new();
        for j in 0..n {
            if j % 4 != 0 {
                for i in 0..n {
                    rows.push(i);
                    vals.push(if j < 4 || (i + j) % 3 == 0 {
                        -0.
                    } else {
                        (i + j + 1) as f64
                    });
                }
            }
            ptr.push(rows.len());
        }
        let a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: ptr,
            row_idx: rows,
            values: vals,
        };
        let keep: Vec<_> = (0..a.nnz())
            .filter(|&p| a.values[p] != 0.)
            .map(|p| p as u32)
            .collect();
        let skip: Vec<_> = (0..a.nnz())
            .filter(|&p| a.values[p] == 0.)
            .map(|p| p as u32)
            .collect();
        let pool = DagPool::new(2);
        for width in [1, 2, 4, 5, 13, 16] {
            let zeros: Vec<_> = (0..n)
                .step_by(width)
                .map(|j| {
                    a.values[a.col_ptr[j]..a.col_ptr[(j + width).min(n)]]
                        .iter()
                        .filter(|&&v| v == 0.)
                        .count()
                })
                .collect();
            let (b, k, z) = InactivePattern::strip(&a, width, &zeros, skip.len(), &pool);
            assert_eq!(k, keep);
            assert_eq!(z, skip);
            b.validate().unwrap();
            for j in 0..n {
                let col = b.col_ptr[j]..b.col_ptr[j + 1];
                let expected = (a.col_ptr[j]..a.col_ptr[j + 1]).filter(|&p| a.values[p] != 0.);
                assert!(
                    col.map(|p| (b.row_idx[p], b.values[p]))
                        .eq(expected.map(|p| (a.row_idx[p], a.values[p])))
                );
            }
        }
    }

    #[test]
    fn stored_zeros_in_mixed_blocks_reactivate_across_a_split_equation_group() {
        let n = 24_000;
        // The last group of four straddles the boundary between the
        // irreducible main block and an upper triangular chain.
        let large = 20_001;
        let mut a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        let mut activate = 0;
        for j in 0..n {
            let start = (j / 4 * 4usize).saturating_sub(4);
            for i in start..(j / 4 * 4 + 8).min(n) {
                let v = if i == j {
                    3.
                } else if i < large && j < large && i.abs_diff(j) <= 4 {
                    -0.071
                } else if i + 1 == j {
                    -0.2
                } else {
                    0.
                };
                if i == large && j == large - 1 {
                    activate = a.values.len();
                }
                a.row_idx.push(i);
                a.values.push(v);
            }
            a.col_ptr.push(a.values.len());
        }
        let mut s = LuSolver::analyze_and_factor(
            &a,
            LuOptions {
                num_threads: 2,
                precision: PrecisionMode::Fp32Ir,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s.stats().max_btf_block, large);
        assert!(s.inactive.is_some());
        let b: Vec<_> = (0..n).map(|i| (i as f64 * 1.2).sin()).collect();
        for pass in 0..3 {
            if pass == 1 {
                a.values[0] = 4.;
            }
            if pass == 2 {
                a.values[activate] = 0.32;
            }
            if pass != 0 {
                s.refactor_values(&a.values).unwrap();
            }
            assert_eq!(s.inactive.is_some(), pass < 2);
            assert_eq!(s.nnz(), a.nnz());
            let x = s.solve(&b).unwrap();
            assert!(a.backward_error(&x, &b) < 1e-12);
            let x = s.solve_transpose(&b).unwrap();
            assert!(a.transpose().backward_error(&x, &b) < 1e-12);
            assert_eq!(s.stats().precision_used, ActualPrecision::Fp32);
        }
        assert_eq!(s.stats().max_btf_block, n);
    }

    #[test]
    fn stored_zeros_activate_on_factor_and_on_refactor() {
        let n = 32768;
        let width = 32;
        // A block diagonal pattern with only the diagonal initially active.
        // Include both signs of zero and entries at both ends of the map.
        let mut a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: (0..=n).map(|i| width * i).collect(),
            row_idx: (0..n)
                .flat_map(|j| (j / width * width)..(j / width * width + width))
                .collect(),
            values: vec![-0.; n * width],
        };
        for j in 0..n {
            a.values[j * width + j % width] = 2.;
        }
        let mut solver = LuSolver::new(LuOptions {
            num_threads: 2,
            ..Default::default()
        });
        let mut v = a.values.clone();
        let ones = vec![1.; n];
        for first in [true, false] {
            solver.analyze(&a).unwrap();
            assert!(solver.inactive.is_some());
            assert_eq!(solver.nnz(), a.nnz());
            assert_eq!(solver.stats().nnz_a, a.nnz());
            if !first {
                solver.factor(&a).unwrap();
                solver.refactor_values(&a.values).unwrap();
                assert_eq!(solver.stats().nnz_a, a.nnz());
                assert_eq!(solver.solve(&ones).unwrap()[1], 0.5);
            }
            v[1] = 0.5;
            v[n * width - 2] = -0.5;
            if first {
                let mut changed = a.clone();
                changed.values.clone_from(&v);
                solver.factor(&changed).unwrap();
            } else {
                solver.refactor_values(&v).unwrap();
            }
            assert!(solver.inactive.is_none());
            assert_eq!(solver.stats().nnz_a, a.nnz());
            let x = solver.solve(&ones).unwrap();
            assert_eq!((x[1], x[n - 2]), (0.375, 0.625));
            let x = solver.solve_transpose(&ones).unwrap();
            assert_eq!((x[0], x[n - 1]), (0.375, 0.625));
            solver.refactor_values(&a.values).unwrap();
            assert_eq!(solver.solve(&ones).unwrap()[1], 0.5);
        }
        // Reactivation that destroys rank must not leave the old solve live.
        solver.analyze(&a).unwrap();
        solver.factor(&a).unwrap();
        v[0] = 0.;
        assert!(solver.refactor_values(&v).is_err());
        assert!(!solver.is_factored());
        assert_eq!(solver.stats().nnz_a, a.nnz());
        assert_eq!(solver.stats().nnz_l, 0);
        assert_eq!(solver.stats().nnz_u, 0);
        assert_eq!(solver.stats().factor_ms, 0.);
        assert_eq!(
            solver.stats().analyze_ms,
            solver.analysis.as_ref().unwrap().analyze_ms
        );
        assert!(solver.solve(&ones).is_err());
        solver.factor(&a).unwrap();
        assert_eq!(solver.solve(&ones).unwrap()[0], 0.5);

        a.values[0] = 0.;
        let full = hybrid_analyze(&a, &solver.options, solver.pool.as_ref().unwrap());
        match (solver.analyze(&a), full) {
            (Ok(()), Ok(_)) => {
                assert!(solver.inactive.is_none());
                a.values[0] = 2.;
                solver.factor(&a).unwrap();
                assert_eq!(solver.solve(&ones).unwrap()[0], 0.5);
            }
            (Err(actual), Err(expected)) => assert_eq!(actual.to_string(), expected.to_string()),
            _ => panic!("a failed compact analysis must use the full-pattern result"),
        }
    }

    fn make_unsym_test_matrix(n: usize) -> CscMatrix {
        let mut t = TripletMatrix::with_capacity(n, n, 4 * n);
        for i in 0..n {
            t.push(i, i, 4.0 + 0.01 * (i as f64));
            if i + 1 < n {
                t.push(i, i + 1, -1.5);
                t.push(i + 1, i, -0.5);
            }
            if i + 3 < n {
                t.push(i, i + 3, 0.25);
            }
        }
        t.to_csc().unwrap()
    }

    #[test]
    fn first_and_cached_solve_errors_use_the_current_operator() {
        for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
            let mut a = make_unsym_test_matrix(64);
            let opts = LuOptions {
                precision,
                btf: BtfMode::Off,
                num_threads: 1,
                ..LuOptions::default()
            };
            let mut solver = LuSolver::analyze_and_factor(&a, opts).unwrap();
            for pass in 0..2 {
                if pass != 0 {
                    for (v, &i) in a.values.iter_mut().zip(&a.row_idx) {
                        if i == 7 {
                            *v *= 64.;
                        }
                    }
                    solver.refactor_values(&a.values).unwrap();
                }
                let at = a.transpose();
                assert_ne!(a.inf_norm(), at.inf_norm());
                for phase in [0.23, 0.87] {
                    let b: Vec<_> = (0..64).map(|i| (phase * i as f64).cos()).collect();
                    let x = solver.solve(&b).unwrap();
                    assert_eq!(solver.stats().backward_err, a.backward_error(&x, &b));
                    let y = solver.solve_transpose(&b).unwrap();
                    assert_eq!(solver.stats().backward_err, at.backward_error(&y, &b));
                }
            }
        }
    }

    #[test]
    fn first_and_cached_batch_errors_follow_value_changes() {
        for precision in [PrecisionMode::Fp64, PrecisionMode::Fp32Ir] {
            for nrhs in [1, 4, 7] {
                let mut a = make_unsym_test_matrix(64);
                let mut solver = LuSolver::analyze_and_factor(
                    &a,
                    LuOptions {
                        precision,
                        btf: BtfMode::Off,
                        num_threads: 1,
                        ..LuOptions::default()
                    },
                )
                .unwrap();
                let b: Vec<_> = (0..64 * nrhs).map(|i| (0.37 * i as f64).cos()).collect();
                for pass in 0..2 {
                    if pass != 0 {
                        for (v, &r) in a.values.iter_mut().zip(&a.row_idx) {
                            if r == 7 {
                                *v *= 64.;
                            }
                        }
                        solver.refactor_values(&a.values).unwrap();
                    }
                    assert!(solver.cached_a_inf.is_none());
                    for _ in 0..2 {
                        let x = solver.solve_multi_rhs(&b, nrhs).unwrap();
                        let worst = x
                            .chunks_exact(64)
                            .zip(b.chunks_exact(64))
                            .map(|(x, b)| a.backward_error(x, b))
                            .fold(0., f64::max);
                        assert_eq!(solver.stats().backward_err, worst);
                        assert_eq!(solver.cached_a_inf, Some(a.inf_norm()));
                    }
                    let y = solver.solve_transpose(&b[..64]).unwrap();
                    assert_eq!(
                        solver.stats().backward_err,
                        a.transpose().backward_error(&y, &b[..64])
                    );
                }
            }
        }
        let a = make_unsym_test_matrix(64);
        let mut solver = LuSolver::analyze_and_factor(
            &a,
            LuOptions {
                ir_max_iters: 0,
                num_threads: 1,
                ..LuOptions::default()
            },
        )
        .unwrap();
        let b = [1.; 64];
        solver.solve(&b).unwrap();
        solver.solve_transpose(&b).unwrap();
        solver.solve_multi_rhs(&[1.; 4 * 64], 4).unwrap();
        assert_eq!(solver.stats().backward_err, 0.);
        assert_eq!((solver.cached_a_one, solver.cached_a_inf), (None, None));
    }

    #[test]
    fn test_lu_solver_end_to_end_all_modes() {
        let a = make_unsym_test_matrix(64);
        let x_true: Vec<f64> = (0..64)
            .map(|i| (0.7 * i as f64 + 1.0).sin() + 0.5 * (0.3 * i as f64).cos())
            .collect();
        let mut b = vec![0.0; 64];
        a.spmv(&x_true, &mut b);

        // 1. Default FP64 end-to-end + refactor + transpose + multi-RHS
        let mut solver = LuSolver::analyze_and_factor(&a, LuOptions::default()).unwrap();
        assert!(solver.is_analyzed());
        assert!(solver.is_factored());
        let x = solver.solve(&b).unwrap();
        let berr = a.backward_error(&x, &b);
        assert!(berr <= 1e-12, "FP64 berr too large: {berr:e}");

        // Transpose solve
        let mut bt = vec![0.0; 64];
        a.spmv_t(&x_true, &mut bt);
        let xt = solver.solve_transpose(&bt).unwrap();
        let mut at_xt = vec![0.0; 64];
        a.spmv_t(&xt, &mut at_xt);
        let err_t = at_xt
            .iter()
            .zip(bt.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(err_t <= 1e-11, "transpose residual too large: {err_t:e}");

        // Multi-RHS (nrhs = 4)
        let nrhs = 4;
        let mut b_multi = vec![0.0; 64 * nrhs];
        for c in 0..nrhs {
            let scale = 1.0 + 0.5 * c as f64;
            for i in 0..64 {
                b_multi[c * 64 + i] = b[i] * scale;
            }
        }
        let x_multi = solver.solve_multi_rhs(&b_multi, nrhs).unwrap();
        for c in 0..nrhs {
            let berr_c = a.backward_error(
                &x_multi[c * 64..(c + 1) * 64],
                &b_multi[c * 64..(c + 1) * 64],
            );
            assert!(berr_c <= 1e-12, "multi-RHS col {c} berr={berr_c:e}");
        }

        // Refactor with mutated values
        let mut a2 = a.clone();
        for (k, v) in a2.values.iter_mut().enumerate() {
            *v *= 1.0 + 0.05 * ((k % 7) as f64 - 3.0);
        }
        let mut b2 = vec![0.0; 64];
        a2.spmv(&x_true, &mut b2);
        solver.refactor_values(&a2.values).unwrap();
        let x2 = solver.solve(&b2).unwrap();
        let berr2 = a2.backward_error(&x2, &b2);
        assert!(berr2 <= 1e-12, "refactor berr too large: {berr2:e}");

        // 2. Opt-in FP32-IR mode
        let mut opts32 = LuOptions::default();
        opts32.precision = PrecisionMode::Fp32Ir;
        opts32.btf = BtfMode::Off;
        let mut solver32 = LuSolver::analyze_and_factor(&a, opts32).unwrap();
        let x32 = solver32.solve(&b).unwrap();
        let berr32 = a.backward_error(&x32, &b);
        assert!(berr32 <= 1e-12, "FP32-IR berr too large: {berr32:e}");
    }
}
