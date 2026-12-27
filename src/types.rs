//! Core public types, options, diagnostics, and preprocessing metadata for `native-lu`.

use std::error::Error;
use std::fmt;

/// Error type returned by all `native-lu` matrix, analysis, factorization, solve, and I/O routines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LuError {
    /// Numerically singular matrix encountered during factorization.
    Singular(String),
    /// Structurally singular matrix detected by bipartite matching (`rank < n`).
    StructurallySingular { rank: usize, n: usize },
    /// Malformed matrix structure, non-finite values, or invalid Matrix Market input.
    InvalidMatrix(String),
    /// Dimension mismatch between matrix, permutations, scaling vectors, or RHS/solution buffers.
    DimensionMismatch(String),
    /// Memory allocation failure or capacity overflow.
    AllocationFailed(String),
    /// Numerical breakdown (overflow, NaN/Inf pivot, or iterative refinement divergence).
    NumericalBreakdown(String),
    /// Invalid solver configuration option.
    InvalidOption(String),
    /// Filesystem or stream I/O error.
    IoError(String),
}

impl fmt::Display for LuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LuError::Singular(msg) => write!(f, "singular matrix: {msg}"),
            LuError::StructurallySingular { rank, n } => {
                write!(f, "structurally singular matrix: rank {rank} < {n}")
            }
            LuError::InvalidMatrix(msg) => write!(f, "invalid matrix: {msg}"),
            LuError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            LuError::AllocationFailed(msg) => write!(f, "allocation failed: {msg}"),
            LuError::NumericalBreakdown(msg) => write!(f, "numerical breakdown: {msg}"),
            LuError::InvalidOption(msg) => write!(f, "invalid option: {msg}"),
            LuError::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl Error for LuError {}

impl From<std::io::Error> for LuError {
    fn from(err: std::io::Error) -> Self {
        LuError::IoError(err.to_string())
    }
}

/// Fill-reducing column ordering strategy for `PAQ = LU`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrderingStrategy {
    /// Automatically select between COLAMD, AMD on `A + A^T`, and Nested Dissection on `A + A^T`.
    #[default]
    Auto,
    /// Column Approximate Minimum Degree directly on the bipartite graph of `A`.
    Colamd,
    /// Approximate Minimum Degree on the symmetrized graph `G(P_m A + (P_m A)^T)`.
    AmdAat,
    /// Multilevel Nested Dissection on `G(P_m A + (P_m A)^T)`.
    NestedDissection,
    /// Identity ordering (no fill-reducing permutation).
    Natural,
}

impl OrderingStrategy {
    /// Short lowercase identifier suitable for CLI flags and JSON output.
    pub const fn as_str(self) -> &'static str {
        match self {
            OrderingStrategy::Auto => "auto",
            OrderingStrategy::Colamd => "colamd",
            OrderingStrategy::AmdAat => "amd",
            OrderingStrategy::NestedDissection => "nd",
            OrderingStrategy::Natural => "natural",
        }
    }
}

/// Diagonal matching and equilibration strategy (`D_r * A * D_c`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScalingMode {
    /// Automatically run MC64 matching + scaling when needed, with fast path on well-scaled diagonals.
    #[default]
    Auto,
    /// Duff-Koster MC64 maximum-product bipartite matching and dual scaling.
    Mc64,
    /// Iterative Ruiz `L_inf` row and column equilibration (without row matching permutation).
    Ruiz,
    /// MC64 matching + dual scaling followed by Ruiz `L_inf` refinement sweeps.
    Mc64ThenRuiz,
    /// Disable scaling and matching.
    None,
}

impl ScalingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            ScalingMode::Auto => "auto",
            ScalingMode::Mc64 => "mc64",
            ScalingMode::Ruiz => "ruiz",
            ScalingMode::Mc64ThenRuiz => "mc64_ruiz",
            ScalingMode::None => "none",
        }
    }
}

/// Block Triangular Form (Dulmage-Mendelsohn / Tarjan SCC) policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BtfMode {
    /// Enable BTF decomposition when it exposes meaningful reducible structure.
    #[default]
    Auto,
    /// Always run BTF decomposition and block-triangular factorization.
    Force,
    /// Disable BTF decomposition and factor the full matrix as one block.
    Off,
}

impl BtfMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            BtfMode::Auto => "auto",
            BtfMode::Force => "force",
            BtfMode::Off => "off",
        }
    }
}

/// Arithmetic precision policy for numeric factorization and refinement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Standard full FP64 factorization and FP64 iterative refinement (default).
    #[default]
    Fp64,
    /// Opt-in FP32 factorization with FP64 GMRES-IR refinement to FP64 accuracy.
    Fp32Ir,
}

impl PrecisionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            PrecisionMode::Fp64 => "fp64",
            PrecisionMode::Fp32Ir => "fp32",
        }
    }
}

/// Actual numerical precision used to factor the active system.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActualPrecision {
    /// Standard FP64 factorization (requested and used).
    #[default]
    Fp64,
    /// Opt-in FP32 factorization + FP64 GMRES-IR succeeded.
    Fp32,
    /// FP32 was requested (`PrecisionMode::Fp32Ir`), but fell back cleanly to FP64.
    Fp64Fallback,
}

impl ActualPrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            ActualPrecision::Fp64 => "fp64",
            ActualPrecision::Fp32 => "fp32",
            ActualPrecision::Fp64Fallback => "fp64_fallback",
        }
    }
}

/// Configuration options controlling preprocessing, ordering, factorization, and refinement.
#[derive(Clone, Debug, PartialEq)]
pub struct LuOptions {
    /// Threshold partial pivoting tolerance `u` in `(0.0, 1.0]` (default: `0.1`).
    pub pivot_tol: f64,
    /// Opt-in relative small-pivot perturbation threshold (default: `0.0` = strict singular
    /// rejection; set `> 0.0`, e.g. `1e-13`, to perturb tiny pivots instead of returning `Singular`).
    pub small_pivot_tol: f64,
    /// Fill-reducing ordering strategy (default: `OrderingStrategy::Auto`).
    pub ordering: OrderingStrategy,
    /// Matching and equilibration mode (default: `ScalingMode::Auto`).
    pub scaling: ScalingMode,
    /// Block Triangular Form mode (default: `BtfMode::Auto`).
    pub btf: BtfMode,
    /// Factorization precision mode (default: `PrecisionMode::Fp64`).
    pub precision: PrecisionMode,
    /// Worker thread count (`0` = automatic physical-core detection, `1` = serial).
    pub num_threads: usize,
    /// Maximum iterative refinement iterations (default: `5`).
    pub ir_max_iters: usize,
    /// Target normwise backward error tolerance for iterative refinement (default: `1e-12`).
    pub ir_tol: f64,
    /// Supernode amalgamation relaxation threshold `>= 1` (default: `16`).
    pub supernode_relax: usize,
    /// Diagonal BTF blocks with dimension `<= btf_small_block_limit` use dense stack/arena LU (default: `64`).
    pub btf_small_block_limit: usize,
    /// Use right-preconditioned GMRES-IR when standard IR stalls or in `Fp32Ir` mode (default: `true`).
    pub use_gmres_ir: bool,
}

impl Default for LuOptions {
    fn default() -> Self {
        Self {
            pivot_tol: 0.1,
            small_pivot_tol: 0.0,
            ordering: OrderingStrategy::Auto,
            scaling: ScalingMode::Auto,
            btf: BtfMode::Auto,
            precision: PrecisionMode::Fp64,
            num_threads: 0,
            ir_max_iters: 5,
            ir_tol: 1e-12,
            supernode_relax: 16,
            btf_small_block_limit: 64,
            use_gmres_ir: true,
        }
    }
}

impl LuOptions {
    /// Validate all option invariants before running analysis or factorization.
    pub fn validate(&self) -> Result<(), LuError> {
        if !self.pivot_tol.is_finite() || self.pivot_tol <= 0.0 || self.pivot_tol > 1.0 {
            return Err(LuError::InvalidOption(format!(
                "pivot_tol must be finite and in (0.0, 1.0], got {}",
                self.pivot_tol
            )));
        }
        if !self.small_pivot_tol.is_finite() || self.small_pivot_tol < 0.0 {
            return Err(LuError::InvalidOption(format!(
                "small_pivot_tol must be finite and >= 0.0, got {}",
                self.small_pivot_tol
            )));
        }
        if !self.ir_tol.is_finite() || self.ir_tol < 0.0 {
            return Err(LuError::InvalidOption(format!(
                "ir_tol must be finite and >= 0.0, got {}",
                self.ir_tol
            )));
        }
        if self.supernode_relax == 0 {
            return Err(LuError::InvalidOption(
                "supernode_relax must be >= 1, got 0".into(),
            ));
        }
        Ok(())
    }
}

/// Diagnostic statistics collected across analysis, factorization, and solve phases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LuStats {
    pub n: usize,
    pub nnz_a: usize,
    pub nnz_l: usize,
    pub nnz_u: usize,
    pub num_btf_blocks: usize,
    pub max_btf_block: usize,
    pub num_singletons: usize,
    pub num_supernodes: usize,
    pub delayed_pivots: usize,
    pub tiny_pivots: usize,
    pub analyze_ms: f64,
    pub factor_ms: f64,
    pub solve_ms: f64,
    pub flops_factor: f64,
    pub backward_err: f64,
    pub ir_iters: usize,
    pub gmres_inner_iters: usize,
    pub ordering_used: OrderingStrategy,
    pub precision_used: ActualPrecision,
}

/// Output of bipartite matching (MC64 / Hopcroft-Karp) and diagonal equilibration (`D_r A D_c`).
///
/// Permutation convention:
/// - `col_to_row[j] = i` gives the matched row `i` for column `j`.
/// - `row_to_col[i] = j` is the inverse bijection (`row_to_col[col_to_row[j]] == j`).
/// - Applying row permutation `P_m` defined by `(P_m A)[k, j] = A[col_to_row[k], j]` places
///   every matched entry `(col_to_row[j], j)` onto the diagonal `(j, j)`.
/// - Scaled entry `(i, j)` of `D_r A D_c` is `row_scale[i] * A[i, j] * col_scale[j]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchingResult {
    pub col_to_row: Vec<usize>,
    pub row_to_col: Vec<usize>,
    pub structural_rank: usize,
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
}

impl MatchingResult {
    /// Construct an identity matching with unit row and column scaling.
    pub fn identity(n: usize) -> Self {
        let id: Vec<usize> = (0..n).collect();
        Self {
            col_to_row: id.clone(),
            row_to_col: id,
            structural_rank: n,
            row_scale: vec![1.0; n],
            col_scale: vec![1.0; n],
        }
    }

    /// Returns `true` when the matching achieved full structural rank (`structural_rank == n`).
    #[inline]
    pub fn is_full_rank(&self) -> bool {
        self.structural_rank == self.col_to_row.len()
    }
}

/// Block Triangular Form (BTF) decomposition of a square matrix `A`.
///
/// Permutation convention (`perm[new] = old`):
/// - The permuted matrix `A_btf[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]` is block
///   upper triangular: every nonzero strictly below the diagonal blocks is identically zero.
/// - Diagonal block `k` (`0 <= k < num_blocks`) spans indices
///   `block_offsets[k]..block_offsets[k + 1]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BtfDecomposition {
    pub num_blocks: usize,
    pub block_offsets: Vec<usize>,
    pub perm_r: Vec<usize>,
    pub perm_c: Vec<usize>,
    pub singletons: usize,
    pub max_block_size: usize,
}

impl BtfDecomposition {
    /// Construct a trivial single-block identity BTF decomposition for an `n x n` matrix.
    pub fn trivial(n: usize) -> Self {
        if n == 0 {
            return Self {
                num_blocks: 0,
                block_offsets: vec![0],
                perm_r: Vec::new(),
                perm_c: Vec::new(),
                singletons: 0,
                max_block_size: 0,
            };
        }
        let id: Vec<usize> = (0..n).collect();
        Self {
            num_blocks: 1,
            block_offsets: vec![0, n],
            perm_r: id.clone(),
            perm_c: id,
            singletons: usize::from(n == 1),
            max_block_size: n,
        }
    }
}
