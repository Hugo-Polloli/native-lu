//! Preprocessing: Duff-Koster MC64 maximum-product bipartite matching with dual scaling
//! (`D_r A D_c`) and iterative Ruiz `L_inf` row/column equilibration.

pub mod equilibrate;
pub mod mc64;

pub use equilibrate::{
    DiagonalCheck, RuizOptions, analyze_diagonal_strength, apply_scaling, apply_scaling_in_place,
    apply_scaling_values, has_strong_zero_free_diagonal, preprocess_matrix,
    preprocess_matrix_with_workspace, ruiz_equilibrate, ruiz_equilibrate_from,
    ruiz_equilibrate_with_options,
};
pub use mc64::{
    Mc64Options, Mc64Workspace, mc64_match_and_scale, mc64_match_and_scale_with_options,
    mc64_match_and_scale_with_workspace,
};
