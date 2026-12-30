#ifndef NATIVE_LU_H
#define NATIVE_LU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status / error codes */
#define NATIVE_LU_OK                         0
#define NATIVE_LU_ERR_INVALID_ARGS          -1
#define NATIVE_LU_ERR_SINGULAR              -2
#define NATIVE_LU_ERR_STRUCTURALLY_SINGULAR -3
#define NATIVE_LU_ERR_NUMERIC               -4
#define NATIVE_LU_ERR_OOM                   -5
#define NATIVE_LU_ERR_NOT_FACTORED          -6
#define NATIVE_LU_ERR_NOT_SUPPORTED         -7
#define NATIVE_LU_ERR_PANIC                 -99

/* Ordering strategies */
#define NATIVE_LU_ORDERING_AUTO              0
#define NATIVE_LU_ORDERING_COLAMD            1
#define NATIVE_LU_ORDERING_AMD_AAT           2
#define NATIVE_LU_ORDERING_ND                3
#define NATIVE_LU_ORDERING_NATURAL           4

/* Matching and scaling strategies */
#define NATIVE_LU_SCALING_AUTO               0
#define NATIVE_LU_SCALING_MC64               1
#define NATIVE_LU_SCALING_RUIZ               2
#define NATIVE_LU_SCALING_MC64_RUIZ          3
#define NATIVE_LU_SCALING_NONE               4

/* Block Triangular Form (BTF) policies */
#define NATIVE_LU_BTF_AUTO                   0
#define NATIVE_LU_BTF_FORCE                  1
#define NATIVE_LU_BTF_OFF                    2

/* Arithmetic precision modes */
#define NATIVE_LU_PRECISION_FP64             0
#define NATIVE_LU_PRECISION_FP32_IR          1
/* Additional output-only codes for native_lu_[z_]factor_precision. */
#define NATIVE_LU_PRECISION_NOT_FACTORED    -1
#define NATIVE_LU_PRECISION_FP64_FALLBACK    2

/* Runtime CPU SIMD levels returned by native_lu_simd_level() */
#define NATIVE_LU_SIMD_SCALAR                0
#define NATIVE_LU_SIMD_AVX2                  1
#define NATIVE_LU_SIMD_AVX512                2
#define NATIVE_LU_SIMD_NEON                  3

/* Independent solver handles may be used concurrently. The caller must
 * ensure a handle remains alive until every call using it has returned.
 * Do not change the factors (including via solve-time retries) between an
 * extract_lu_dims query and the matching extract_lu_csc call. */
typedef struct NativeLuHandle NativeLuHandle;

/* Solver configuration (64 bytes, zero internal padding on 64-bit platforms) */
typedef struct NativeLuOptions {
    int32_t ordering;              /* NATIVE_LU_ORDERING_*  (default: AUTO) */
    int32_t scaling;               /* NATIVE_LU_SCALING_*   (default: AUTO) */
    int32_t btf;                   /* NATIVE_LU_BTF_*       (default: AUTO) */
    int32_t precision;             /* NATIVE_LU_PRECISION_* (default: FP64) */
    int32_t num_threads;           /* 0 = auto physical cores, 1..1024 (default: 0) */
    int32_t ir_max_iters;          /* Iterative refinement max steps >= 0 (default: 5) */
    int32_t supernode_relax;       /* Supernode amalgamation threshold >= 1 (default: 16) */
    int32_t btf_small_block_limit; /* Dense LU cutoff for small BTF blocks (default: 64) */
    int32_t use_gmres_ir;          /* 0 = off, non-zero = GMRES-IR enabled (default: 1) */
    int32_t reserved;              /* Reserved for ABI alignment (must be 0) */
    double  pivot_tol;             /* Threshold partial pivoting u in (0, 1] (default: 0.1) */
    double  small_pivot_tol;       /* Small-pivot perturbation >= 0 (default: 0.0 = strict) */
    double  ir_tol;                /* Target backward error tolerance >= 0 (default: 1e-12) */
} NativeLuOptions;

/* Solver diagnostics and statistics (136 bytes, zero internal padding on 64-bit platforms) */
typedef struct NativeLuStats {
    int64_t n;
    int64_t nnz_a;
    int64_t nnz_l;
    int64_t nnz_u;
    int64_t num_btf_blocks;
    int64_t max_btf_block;
    int64_t num_singletons;
    int64_t num_supernodes;
    int64_t delayed_pivots;
    int64_t tiny_pivots;
    int64_t ir_iters;
    int64_t ordering_used;
    double  analyze_ms;
    double  factor_ms;
    double  solve_ms;
    double  flops_factor;
    double  backward_err;
} NativeLuStats;

/* Return static NUL-terminated SemVer string ("1.3.0-alpha.2"). Never returns NULL. */
const char *native_lu_version(void);

/* Return thread-local NUL-terminated UTF-8 error message for the last failed call ("" on OK). */
const char *native_lu_last_error(void);

/* Return runtime-detected CPU SIMD level: 0 = Scalar, 1 = AVX2, 2 = AVX-512, 3 = NEON. */
int32_t native_lu_simd_level(void);

/* Populate *out with default solver options. */
int32_t native_lu_default_options(NativeLuOptions *out);

/*
 * Analyze a 0-based square CSC matrix (n x n, nnz nonzeros) with int32_t indices
 * (matching SciPy/KLU/SPICE conventions) and allocate an opaque handle in *out.
 *
 * - vals may be NULL for pattern-only symbolic analysis.
 * - opts may be NULL to use native_lu_default_options().
 */
int32_t native_lu_analyze(
    int32_t n,
    int32_t nnz,
    const int32_t *col_ptr,
    const int32_t *row_idx,
    const double *vals,
    const NativeLuOptions *opts,
    NativeLuHandle **out
);

/* 64-bit index variant of native_lu_analyze for matrices with int64_t CSC indices. */
int32_t native_lu_analyze_i64(
    int64_t n,
    int64_t nnz,
    const int64_t *col_ptr,
    const int64_t *row_idx,
    const double *vals,
    const NativeLuOptions *opts,
    NativeLuHandle **out
);

/* Perform full numerical PAQ = LU factorization with pivoting on vals matching analyzed CSC. */
int32_t native_lu_factor(
    NativeLuHandle *h,
    const double *vals
);

/*
 * Fast numerical refactorization reusing the symbolic plan and numerical workspaces
 * (minimizing allocation) for repeated Newton-Raphson / IPM steps.
 * Automatically falls back to full pivoting if any pivot becomes unstable.
 */
int32_t native_lu_refactor(
    NativeLuHandle *h,
    const double *vals
);

/* Solve A * x = b. b and x have length n and may alias (b == x is safe). */
int32_t native_lu_solve(
    NativeLuHandle *h,
    const double *b,
    double *x
);

/* Solve A * x = b in place, overwriting rhs_and_sol (length n) with x. */
int32_t native_lu_solve_in_place(
    NativeLuHandle *h,
    double *rhs_and_sol
);

/* Solve A^T * x = b. b and x have length n and may alias (b == x is safe). */
int32_t native_lu_solve_transpose(
    NativeLuHandle *h,
    const double *b,
    double *x
);

/* Reverse-mode differentiation of A * x = b reusing the cached LU factorization.
 * Solves A^T * w = grad_x, writes grad_b[i] = w[i] (if non-NULL), and writes
 * grad_a_vals[p] = -w[row(p)] * x[col(p)] on the caller's raw CSC pattern
 * (if non-NULL; length equals nnz passed to analyze). grad_b may alias grad_x or x. */
int32_t native_lu_backward(
    NativeLuHandle *h,
    const double *x,
    const double *grad_x,
    double *grad_a_vals,
    double *grad_b
);

/*
 * Solve A * X = B for nrhs column-major (n x nrhs) right-hand sides
 * (B[k * n + i] is row i of RHS k). B and X may alias (B == X is safe).
 */
int32_t native_lu_solve_multi(
    NativeLuHandle *h,
    int32_t nrhs,
    const double *B,
    double *X
);

/* Query dimensions of extracted explicit (L, U) CSC factors (returns -7 if unsupported). */
int32_t native_lu_extract_lu_dims(
    const NativeLuHandle *h,
    int64_t *out_n,
    int64_t *out_nnz_l,
    int64_t *out_nnz_u
);

/* Copy extracted (L, U) CSC factors into caller-allocated arrays. */
int32_t native_lu_extract_lu_csc(
    const NativeLuHandle *h,
    int64_t *l_col_ptr,
    int64_t *l_row_idx,
    double *l_vals,
    int64_t *u_col_ptr,
    int64_t *u_row_idx,
    double *u_vals
);

/* Copy latest solver statistics into *out. */
int32_t native_lu_stats(
    const NativeLuHandle *h,
    NativeLuStats *out
);

/* Write the current NATIVE_LU_PRECISION_* code. A solve can cause fallback. */
int32_t native_lu_factor_precision(const NativeLuHandle *h, int32_t *out);

/* Destroy a handle allocated by native_lu_analyze[_i64]. Passing NULL is a safe no-op. */
void native_lu_free(NativeLuHandle *h);

/* Complex128 ABI. The real API's dimensions, raw CSC value order, alias
 * rules and error codes apply. Sizes count complex elements. Arrays contain
 * adjacent real and imaginary doubles in both precision modes. FP32_IR
 * requests a single-precision preconditioner. Free only with z_free.
 * Multi-RHS buffers are column-major. N, T and H select A, A^T and A^H. */
typedef struct NativeLuComplex64 {
    double re;
    double im;
} NativeLuComplex64;

/* Solve transpose modes for multi-RHS complex entry point */
#define NATIVE_LU_TRANS_N 0  /* A   * X = B */
#define NATIVE_LU_TRANS_T 1  /* A^T * X = B (transpose, no conjugation) */
#define NATIVE_LU_TRANS_H 2  /* A^H * X = B (conjugate transpose / adjoint) */

typedef struct NativeLuZHandle NativeLuZHandle;

int32_t native_lu_z_analyze(
    int32_t n, int32_t nnz,
    const int32_t *col_ptr, const int32_t *row_idx,
    const NativeLuComplex64 *vals,
    const NativeLuOptions *opts,
    NativeLuZHandle **out);

int32_t native_lu_z_analyze_i64(
    int64_t n, int64_t nnz,
    const int64_t *col_ptr, const int64_t *row_idx,
    const NativeLuComplex64 *vals,
    const NativeLuOptions *opts,
    NativeLuZHandle **out);

int32_t native_lu_z_factor(NativeLuZHandle *h, const NativeLuComplex64 *vals);
int32_t native_lu_z_refactor(NativeLuZHandle *h, const NativeLuComplex64 *vals);
int32_t native_lu_z_solve(NativeLuZHandle *h, const NativeLuComplex64 *b, NativeLuComplex64 *x);
int32_t native_lu_z_solve_in_place(NativeLuZHandle *h, NativeLuComplex64 *rhs_and_sol);
int32_t native_lu_z_solve_transpose(NativeLuZHandle *h, const NativeLuComplex64 *b, NativeLuComplex64 *x);
int32_t native_lu_z_solve_adjoint(NativeLuZHandle *h, const NativeLuComplex64 *b, NativeLuComplex64 *x);
/* Complex reverse-mode differentiation of A * x = b for a real-valued loss L(x).
 * Uses Euclidean / PyTorch Wirtinger convention: grad_z = dL/d(Re z) + i * dL/d(Im z),
 * so dL = Re(grad_z^H * dz). Solves A^H * w = grad_x reusing cached LU factors,
 * writes grad_b[i] = w[i] (if non-NULL), and grad_a_vals[p] = -w[row(p)] * conj(x[col(p)])
 * on the caller's raw CSC pattern (if non-NULL). */
int32_t native_lu_z_backward(
    NativeLuZHandle *h,
    const NativeLuComplex64 *x,
    const NativeLuComplex64 *grad_x,
    NativeLuComplex64 *grad_a_vals,
    NativeLuComplex64 *grad_b);
/* With a factored handle and valid trans, nrhs == 0 accepts null B and X. */
int32_t native_lu_z_solve_multi(
    NativeLuZHandle *h, int32_t nrhs, int32_t trans,
    const NativeLuComplex64 *B, NativeLuComplex64 *X);
int32_t native_lu_z_extract_lu_dims(
    const NativeLuZHandle *h, int64_t *out_n, int64_t *out_nnz_l, int64_t *out_nnz_u);
int32_t native_lu_z_extract_lu_csc(
    const NativeLuZHandle *h,
    int64_t *l_col_ptr, int64_t *l_row_idx, NativeLuComplex64 *l_vals,
    int64_t *u_col_ptr, int64_t *u_row_idx, NativeLuComplex64 *u_vals);
int32_t native_lu_z_stats(const NativeLuZHandle *h, NativeLuStats *out);
int32_t native_lu_z_factor_precision(const NativeLuZHandle *h, int32_t *out);
void    native_lu_z_free(NativeLuZHandle *h);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_LU_H */
