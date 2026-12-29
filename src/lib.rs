//! `native-lu`: Pure-Rust, zero-dependency, AVX-512 + multi-threaded general unsymmetric
//! sparse direct LU solver (`PAQ = LU`).

pub mod complex;
pub use complex::{Complex64, Complex128, C64, ComplexOp, ComplexCscMatrix, ComplexLuSolver};
pub mod ffi;
pub mod kernel;
pub mod matrix;
pub mod numeric;
pub mod ordering;
pub mod parallel;
pub mod preproc;
pub mod symbolic;
pub mod types;

pub use matrix::{CscMatrix, CsrMatrix, TripletMatrix};
pub use types::{
    ActualPrecision, BtfDecomposition, BtfMode, LuError, LuOptions, LuStats, MatchingResult,
    OrderingStrategy, PrecisionMode, ScalingMode,
};

use std::time::Instant;

use crate::numeric::fp32::{
    Fp32FactorWorkspace, Fp32LuFactors, factor_multifrontal_fp32_with_ws,
    fp32_ir_converged, refactor_multifrontal_fp32, solve_fp32_transpose_with_gmres_ir_par,
    solve_fp32_with_gmres_ir_par,
};
use crate::numeric::multifrontal::{
    HybridAnalysis, HybridFactors, HybridPlan, hybrid_analyze, hybrid_factor,
    hybrid_refactor_values,
};
use crate::numeric::solve::{
    ScaledGpFactors, SolveWorkspace, solve_multi_rhs_with_ir_ws,
    solve_transpose_with_ir_par_ws_report, solve_with_ir_par_ws_report,
};
use crate::parallel::DagPool;

/// Crate version string exposed to CLI and C-ABI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[inline]
fn validate_finite_slice(vals: &[f64], label: &str) -> Result<(), LuError> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(LuError::InvalidMatrix(format!(
                "non-finite {label} value {v} at index {i}"
            )));
        }
    }
    Ok(())
}

/// Internal storage for the active numerical factorization.
#[derive(Debug)]
enum SolverFactors {
    Fp64(HybridFactors),
    Fp32 {
        factors: Fp32LuFactors,
        workspace: Fp32FactorWorkspace,
    },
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
        self.options.validate()?;
        matrix.validate()?;
        if !matrix.is_square() {
            return Err(LuError::DimensionMismatch(format!(
                "LuSolver requires a square matrix, got {}x{}",
                matrix.n_rows, matrix.n_cols
            )));
        }

        let _ = self.ensure_pool();
        let pool = self.pool.as_ref().expect("pool initialized");
        let analysis = hybrid_analyze(matrix, &self.options, pool)?;

        let mut stats = LuStats {
            n: analysis.n,
            nnz_a: analysis.nnz_a,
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

        self.matrix = Some(matrix.clone());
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
                if matrix.col_ptr != analyzed.col_ptr || matrix.row_idx != analyzed.row_idx {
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
        {
            let mat = self.matrix.as_mut().ok_or_else(|| {
                LuError::InvalidOption("factor_values called before analyze".into())
            })?;
            if values.len() != mat.values.len() {
                return Err(LuError::DimensionMismatch(format!(
                    "values.len() = {} != analyzed nnz = {}",
                    values.len(),
                    mat.values.len()
                )));
            }
            validate_finite_slice(values, "matrix")?;
            mat.values.copy_from_slice(values);
        }

        // Invalidate any prior factorization before attempting a fresh factor so an error
        // never leaves stale or half-built factors attached to updated matrix values.
        self.factored = false;
        self.factors = None;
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
                match factor_multifrontal_fp32_with_ws(
                    mat,
                    symbolic,
                    &analysis.matching,
                    &self.options,
                    pool,
                    &mut ws,
                ) {
                    Ok(mut fp32_fac) => {
                        fp32_fac.stats.analyze_ms = analysis.analyze_ms;
                        fp32_fac.stats.ordering_used = *ordering_used;
                        fp32_fac.stats.num_btf_blocks = usize::from(analysis.n > 0);
                        fp32_fac.stats.max_btf_block = analysis.n;
                        fp32_fac.stats.num_singletons = usize::from(analysis.n == 1);
                        fp32_fac.stats.precision_used = ActualPrecision::Fp32;
                        self.stats = fp32_fac.stats.clone();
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

        let hf = hybrid_factor(mat, analysis, &self.options, pool)?;
        self.stats = hf.stats().clone();
        self.stats.precision_used = if self.options.precision == PrecisionMode::Fp32Ir {
            ActualPrecision::Fp64Fallback
        } else {
            ActualPrecision::Fp64
        };
        self.factors = Some(SolverFactors::Fp64(hf));
        self.factored = true;
        Ok(())
    }

    /// Fast zero-allocation numerical refactorization for updated matrix values with identical
    /// sparsity pattern (e.g. SPICE Newton-Raphson or IPM steps).
    pub fn refactor_values(&mut self, values: &[f64]) -> Result<(), LuError> {
        if !self.factored || self.factors.is_none() {
            return self.factor_values(values);
        }
        {
            let mat = self.matrix.as_mut().ok_or_else(|| {
                LuError::InvalidOption("refactor_values called before analyze".into())
            })?;
            if values.len() != mat.values.len() {
                return Err(LuError::DimensionMismatch(format!(
                    "values.len() = {} != analyzed nnz = {}",
                    values.len(),
                    mat.values.len()
                )));
            }
            validate_finite_slice(values, "matrix")?;
            mat.values.copy_from_slice(values);
        }
        self.cached_a_inf = None;
        self.cached_a_one = None;

        let pool = self.pool.as_ref().expect("pool initialized");
        let analysis = self.analysis.as_ref().expect("analysis present");

        match self.factors.as_mut().expect("factors present") {
            SolverFactors::Fp64(hf) => {
                if let Err(e) = hybrid_refactor_values(values, analysis, hf, &self.options, pool) {
                    self.factored = false;
                    self.factors = None;
                    return Err(e);
                }
                self.stats = hf.stats().clone();
                self.stats.precision_used = if self.options.precision == PrecisionMode::Fp32Ir {
                    ActualPrecision::Fp64Fallback
                } else {
                    ActualPrecision::Fp64
                };
                return Ok(());
            }
            SolverFactors::Fp32 { factors, workspace } if !self.fp32_failed => {
                if let HybridPlan::Multifrontal {
                    symbolic,
                    ordering_used,
                } = &analysis.plan
                {
                    match refactor_multifrontal_fp32(
                        values,
                        symbolic,
                        factors,
                        &self.options,
                        pool,
                        workspace,
                    ) {
                        Ok(()) => {
                            factors.stats.analyze_ms = analysis.analyze_ms;
                            factors.stats.ordering_used = *ordering_used;
                            factors.stats.num_btf_blocks = usize::from(analysis.n > 0);
                            factors.stats.max_btf_block = analysis.n;
                            factors.stats.num_singletons = usize::from(analysis.n == 1);
                            factors.stats.precision_used = ActualPrecision::Fp32;
                            self.stats = factors.stats.clone();
                            return Ok(());
                        }
                        Err(LuError::NumericalBreakdown(_))
                        | Err(LuError::Singular(_))
                        | Err(LuError::AllocationFailed(_)) => {
                            self.fp32_failed = true;
                        }
                        Err(e) => {
                            self.factored = false;
                            self.factors = None;
                            return Err(e);
                        }
                    }
                }
            }
            SolverFactors::Fp32 { .. } => {
                // Sticky upgrade: `fp32_failed` was marked by a previous slow or failed FP32 solve;
                // fall through to FP64 factorization below.
            }
        }

        // Clean FP64 fallback if FP32 refactorization overflowed, OOM'd, or broke down.
        let mat = self.matrix.as_ref().expect("matrix present");
        match hybrid_factor(mat, analysis, &self.options, pool) {
            Ok(hf) => {
                self.stats = hf.stats().clone();
                self.stats.precision_used = ActualPrecision::Fp64Fallback;
                self.factors = Some(SolverFactors::Fp64(hf));
                self.factored = true;
                Ok(())
            }
            Err(e) => {
                self.factored = false;
                self.factors = None;
                Err(e)
            }
        }
    }

    /// Upgrade an active `Fp32` factorization to full `Fp64` when FP32 GMRES-IR cannot reach
    /// target backward error on an extremely ill-conditioned system.
    fn fallback_fp32_to_fp64(&mut self) -> Result<(), LuError> {
        self.fp32_failed = true;
        let pool = self.pool.as_ref().expect("pool initialized");
        let mat = self.matrix.as_ref().expect("matrix present");
        let analysis = self.analysis.as_ref().expect("analysis present");
        match hybrid_factor(mat, analysis, &self.options, pool) {
            Ok(hf) => {
                self.stats = hf.stats().clone();
                self.stats.precision_used = ActualPrecision::Fp64Fallback;
                self.factors = Some(SolverFactors::Fp64(hf));
                Ok(())
            }
            Err(e) => {
                self.factored = false;
                self.factors = None;
                Err(e)
            }
        }
    }

    /// Solve `A x = rhs`, returning `x`.
    pub fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>, LuError> {
        let mut x = vec![0.0; rhs.len()];
        self.solve_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Solve `A x = rhs` into a preallocated output slice `x`.
    pub fn solve_into(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), LuError> {
        let n = self.n();
        if !self.factored || self.factors.is_none() {
            return Err(LuError::InvalidOption("solve called before factor".into()));
        }
        if rhs.len() != n || x.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "solve buffer length mismatch: rhs={}, x={}, expected {n}",
                rhs.len(),
                x.len()
            )));
        }
        validate_finite_slice(rhs, "rhs")?;
        if n == 0 {
            return Ok(());
        }

        let t0 = Instant::now();
        let mut fallback_needed = false;
        let mut sticky_fp32_upgrade = false;
        if self.options.ir_max_iters > 0 && self.cached_a_inf.is_none() {
            let mat = self.matrix.as_ref().expect("matrix present");
            self.cached_a_inf = Some(mat.inf_norm());
        }
        let cached_a_inf = self.cached_a_inf;
        let fp32_already_failed = self.fp32_failed;
        let result = {
            let mat = self.matrix.as_ref().expect("matrix present");
            let factors = self.factors.as_ref().expect("factors present");
            let pool = self.pool.as_ref();
            match factors {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    solve_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    solve_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    solve_with_ir_par_ws_report(
                        mat,
                        &scaled,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp32 { factors, .. } => {
                    if fp32_already_failed {
                        fallback_needed = true;
                        Ok((0, f64::INFINITY, 0))
                    } else {
                        match solve_fp32_with_gmres_ir_par(
                            mat,
                            factors,
                            rhs,
                            x,
                            &self.options,
                            pool,
                            cached_a_inf,
                            &mut self.solve_ws,
                        ) {
                            Ok((iters, berr, rep)) => {
                                if rep.gmres_total_inner_iters >= 40 {
                                    sticky_fp32_upgrade = true;
                                }
                                Ok((iters, berr, rep.gmres_total_inner_iters))
                            }
                            Err(LuError::NumericalBreakdown(msg)) => {
                                if crate::symbolic::profile_enabled() {
                                    eprintln!("[FP32-FALLBACK] solve GMRES-IR failed -> FP64: {msg}");
                                }
                                fallback_needed = true;
                                Ok((0, f64::INFINITY, 0))
                            }
                            Err(e) => Err(e),
                        }
                    }
                }
            }
        };

        let (ir_iters, berr, gmres_inner_iters) = if fallback_needed {
            self.fallback_fp32_to_fp64()?;
            let mat = self.matrix.as_ref().expect("matrix present");
            let pool = self.pool.as_ref();
            match self.factors.as_ref().expect("fp64 factors") {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    let (it, be, rep) = solve_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    let (it, be, rep) = solve_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    let (it, be, rep) = solve_with_ir_par_ws_report(
                        mat,
                        &scaled,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_inf,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp32 { .. } => unreachable!(),
            }
        } else {
            if sticky_fp32_upgrade {
                self.fp32_failed = true;
            }
            result?
        };

        self.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.ir_iters = ir_iters;
        self.stats.gmres_inner_iters = gmres_inner_iters;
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
        let n = self.n();
        if !self.factored || self.factors.is_none() {
            return Err(LuError::InvalidOption(
                "solve_transpose called before factor".into(),
            ));
        }
        if rhs.len() != n || x.len() != n {
            return Err(LuError::DimensionMismatch(format!(
                "solve_transpose buffer length mismatch: rhs={}, x={}, expected {n}",
                rhs.len(),
                x.len()
            )));
        }
        validate_finite_slice(rhs, "rhs")?;
        if n == 0 {
            return Ok(());
        }

        let t0 = Instant::now();
        let mut fallback_needed = false;
        let mut sticky_fp32_upgrade = false;
        if self.options.ir_max_iters > 0 && self.cached_a_one.is_none() {
            let mat = self.matrix.as_ref().expect("matrix present");
            self.cached_a_one = Some(mat.one_norm());
        }
        let cached_a_one = self.cached_a_one;
        let fp32_already_failed = self.fp32_failed;
        let result = {
            let mat = self.matrix.as_ref().expect("matrix present");
            let factors = self.factors.as_ref().expect("factors present");
            let pool = self.pool.as_ref();
            match factors {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    solve_transpose_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    solve_transpose_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    solve_transpose_with_ir_par_ws_report(
                        mat,
                        &scaled,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )
                    .map(|(it, be, rep)| (it, be, rep.gmres_total_inner_iters))
                }
                SolverFactors::Fp32 { factors, .. } => {
                    if fp32_already_failed {
                        fallback_needed = true;
                        Ok((0, f64::INFINITY, 0))
                    } else {
                        match solve_fp32_transpose_with_gmres_ir_par(
                            mat,
                            factors,
                            rhs,
                            x,
                            &self.options,
                            pool,
                            cached_a_one,
                            &mut self.solve_ws,
                        ) {
                            Ok((iters, berr, rep)) => {
                                if rep.gmres_total_inner_iters >= 40 {
                                    sticky_fp32_upgrade = true;
                                }
                                Ok((iters, berr, rep.gmres_total_inner_iters))
                            }
                            Err(LuError::NumericalBreakdown(msg)) => {
                                if crate::symbolic::profile_enabled() {
                                    eprintln!("[FP32-FALLBACK] solve GMRES-IR failed -> FP64: {msg}");
                                }
                                fallback_needed = true;
                                Ok((0, f64::INFINITY, 0))
                            }
                            Err(e) => Err(e),
                        }
                    }
                }
            }
        };

        let (ir_iters, berr, gmres_inner_iters) = if fallback_needed {
            self.fallback_fp32_to_fp64()?;
            let mat = self.matrix.as_ref().expect("matrix present");
            let pool = self.pool.as_ref();
            match self.factors.as_ref().expect("fp64 factors") {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    let (it, be, rep) = solve_transpose_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    let (it, be, rep) = solve_transpose_with_ir_par_ws_report(
                        mat,
                        factors,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    let (it, be, rep) = solve_transpose_with_ir_par_ws_report(
                        mat,
                        &scaled,
                        rhs,
                        x,
                        &self.options,
                        pool,
                        cached_a_one,
                        &mut self.solve_ws,
                    )?;
                    (it, be, rep.gmres_total_inner_iters)
                }
                SolverFactors::Fp32 { .. } => unreachable!(),
            }
        } else {
            if sticky_fp32_upgrade {
                self.fp32_failed = true;
            }
            result?
        };

        self.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.ir_iters = ir_iters;
        self.stats.gmres_inner_iters = gmres_inner_iters;
        self.stats.backward_err = berr;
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

        let t0 = Instant::now();
        let mut fallback_needed = false;
        let result = {
            let mat = self.matrix.as_ref().expect("matrix present");
            let factors = self.factors.as_ref().expect("factors present");
            match factors {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        factors,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        factors,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        &scaled,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )
                }
                SolverFactors::Fp32 { factors, .. } => {
                    let mut fp32_opts = self.options.clone();
                    fp32_opts.use_gmres_ir = true;
                    fp32_opts.ir_max_iters = fp32_opts.ir_max_iters.max(4);
                    match solve_multi_rhs_with_ir_ws(
                        mat,
                        factors,
                        rhs,
                        sol,
                        nrhs,
                        &fp32_opts,
                        &mut self.solve_ws,
                    ) {
                        Ok((iters, berr)) if fp32_ir_converged(berr, self.options.ir_tol) => {
                            Ok((iters, berr))
                        }
                        Ok(_) | Err(LuError::NumericalBreakdown(_)) => {
                            fallback_needed = true;
                            Ok((0, f64::INFINITY))
                        }
                        Err(e) => Err(e),
                    }
                }
            }
        };

        let (ir_iters, berr) = if fallback_needed {
            self.fallback_fp32_to_fp64()?;
            let mat = self.matrix.as_ref().expect("matrix present");
            match self.factors.as_ref().expect("fp64 factors") {
                SolverFactors::Fp64(HybridFactors::Multifrontal { factors, .. }) => {
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        factors,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )?
                }
                SolverFactors::Fp64(HybridFactors::BtfKlu { factors, .. }) => {
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        factors,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )?
                }
                SolverFactors::Fp64(HybridFactors::SparseGp {
                    factors,
                    row_scale,
                    col_scale,
                    ..
                }) => {
                    let scaled = ScaledGpFactors {
                        factors,
                        row_scale,
                        col_scale,
                    };
                    solve_multi_rhs_with_ir_ws(
                        mat,
                        &scaled,
                        rhs,
                        sol,
                        nrhs,
                        &self.options,
                        &mut self.solve_ws,
                    )?
                }
                SolverFactors::Fp32 { .. } => unreachable!(),
            }
        } else {
            result?
        };

        self.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.ir_iters = ir_iters;
        self.stats.backward_err = berr;
        Ok(())
    }

    /// Optionally materialize `(L, U)` as CSC matrices when supported by the active factor engine.
    pub fn extract_lu_csc(&self) -> Option<(CscMatrix, CscMatrix)> {
        match self.factors.as_ref()? {
            SolverFactors::Fp64(hf) => hf.extract_lu_csc(),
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
        self.matrix.as_ref().map_or(0, CscMatrix::nnz)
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
            let berr_c = a.backward_error(&x_multi[c * 64..(c + 1) * 64], &b_multi[c * 64..(c + 1) * 64]);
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
