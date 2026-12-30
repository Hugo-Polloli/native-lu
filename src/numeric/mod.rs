//! Numeric LU factorization engines, workspaces, triangular solves, and iterative refinement.

pub(crate) mod assembly;
pub mod fp32;
pub mod gp_lu;
pub mod klu_block;
pub mod multifrontal;
mod parallel_solve;
pub(crate) mod rank;
pub mod solve;
mod validate;
pub mod workspace;

/// Convert an opt-in relative pivot threshold to the scaled system's
/// units. The lower bound keeps the reciprocal representable. Never
/// store an infinite replacement even for extreme but finite options.
#[inline]
pub(crate) fn perturbation_floor(tolerance: f64, scale: f64) -> Result<f64, crate::LuError> {
    if tolerance == 0. {
        return Ok(0.);
    }
    if !tolerance.is_finite() || tolerance < 0. {
        return Err(crate::LuError::InvalidOption(
            "small_pivot_tol must be finite and nonnegative".into(),
        ));
    }
    let bound = tolerance * scale;
    if !bound.is_finite() || scale < 0. {
        return Err(crate::LuError::NumericalBreakdown(
            "invalid perturbation magnitude".into(),
        ));
    }
    Ok(bound.max(f64::MIN_POSITIVE * 1e6))
}
