# C ABI Reference

The public C header is [include/native_lu.h](../include/native_lu.h). Real entry points use `native_lu_*`; complex128 entry points use `native_lu_z_*` with a distinct handle and interleaved pairs of doubles (`[re0, im0, re1, im1, ...]`). All functions return `NATIVE_LU_OK` (`0`) on success or a negative error code; call `native_lu_last_error()` for thread-local UTF-8 diagnostics.

## Status Codes

| Constant | Value | Meaning |
|---|---:|---|
| `NATIVE_LU_OK` | `0` | Success |
| `NATIVE_LU_ERR_INVALID_ARGS` | `-1` | Null pointer, invalid dimensions/indices, non-finite inputs, or bad options |
| `NATIVE_LU_ERR_SINGULAR` | `-2` | Numerically singular matrix |
| `NATIVE_LU_ERR_STRUCTURALLY_SINGULAR` | `-3` | Structurally rank-deficient matrix (`rank < n`) |
| `NATIVE_LU_ERR_NUMERIC` | `-4` | Numerical breakdown or IR divergence |
| `NATIVE_LU_ERR_OOM` | `-5` | Memory allocation failure |
| `NATIVE_LU_ERR_NOT_FACTORED` | `-6` | Solve or extraction called before factorization |
| `NATIVE_LU_ERR_NOT_SUPPORTED` | `-7` | Optional capability unsupported on active backend |
| `NATIVE_LU_ERR_PANIC` | `-99` | Rust panic caught at FFI boundary |

## `NativeLuOptions` Defaults (64 bytes)

Initialize with `native_lu_default_options(&opts)` before overriding fields.

| Field | Type | Default | Values / Range |
|---|---|---|---|
| `ordering` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` COLAMD, `2` AMD_AAT, `3` ND, `4` NATURAL |
| `scaling` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` MC64, `2` RUIZ, `3` MC64_RUIZ, `4` NONE |
| `btf` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` FORCE, `2` OFF |
| `precision` | `int32_t` | `0` (`FP64`) | `0` FP64 (default), `1` FP32_IR (opt-in) |
| `num_threads` | `int32_t` | `0` | `0` auto physical cores, or `1..1024` |
| `ir_max_iters` | `int32_t` | `5` | `>= 0` |
| `supernode_relax` | `int32_t` | `16` | `>= 1` |
| `btf_small_block_limit` | `int32_t` | `64` | `>= 1` |
| `use_gmres_ir` | `int32_t` | `1` | `0` off, non-zero enabled |
| `pivot_tol` | `double` | `0.1` | `(0.0, 1.0]` |
| `small_pivot_tol` | `double` | `0.0` | `>= 0.0` (`0.0` = strict singular rejection; `> 0.0` = opt-in perturbation) |
| `ir_tol` | `double` | `1e-12` | `>= 0.0` |

## Runtime Queries and Handle Semantics

- **SIMD level (`native_lu_simd_level()`):** `0` Scalar, `1` AVX2, `2` AVX-512, `3` AArch64 NEON.
- **Active precision:** `native_lu_factor_precision()` and `native_lu_z_factor_precision()` report whether the active factor used FP64, FP32, or fell back to FP64 without modifying `NativeLuStats`.
- **Refactor recovery:** Refactor reuses the symbolic plan and recomputes numerical pivots. After a failed in-place numerical refactor, a subsequent successful factor or refactor is required before solving again.
- **Reverse-mode differentiation (`native_lu_backward` / `native_lu_z_backward`):** Computes `(grad_a_vals, grad_b)` for `A * x = b` reusing the cached LU factorization with zero extra factorizations. Solves `A^T * w = grad_x` (real) or `A^H * w = grad_x` (complex, Euclidean / PyTorch Wirtinger convention `grad_z = dL/d(Re z) + i * dL/d(Im z)`). `grad_a_vals` and `grad_b` may individually be `NULL`; when `grad_a_vals` is `NULL`, `x` is ignored and only `grad_b` is computed. `grad_b` may alias `grad_x` or `x`.
- **Duplicate / unsorted CSC gradient semantics (C ABI vs SciPy wrapper):** At the C ABI (`native_lu_backward`, `native_lu_z_backward`), `grad_a_vals` has length equal to the raw `nnz` passed to `analyze` and writes `grad_a_vals[p] = -w[row(p)] * conj(x[col(p)])` per raw CSC slot, so duplicate `(row, col)` entries each receive the identical derivative (matching the additive chain rule for summed duplicates). In the Python SciPy drop-in wrapper (`native_lu.splu(A).backward(x, grad_x)`), `splu` canonicalizes `A` (summing duplicates and sorting row indices) and returns `grad_A` as a canonical `scipy.sparse.csc_matrix` on that canonicalized pattern; callers needing per-raw-slot gradients for uncanonicalized duplicate CSC inputs should call `NativeLuSolver.backward` / the C ABI directly (or gather `grad_A[raw_rows, raw_cols]` from the canonical matrix).
- **Concurrency:** Independent handles may execute concurrently across threads. Calls on a single live handle are serialized by an internal mutex; callers must still protect handle lifetime and prevent mutation between extraction dimension queries and buffer copies.

## Complete C Example

```c
#include <stdio.h>
#include "native_lu.h"

int main(void) {
    NativeLuOptions opts;
    native_lu_default_options(&opts);

    /* 0-based CSC for [[0, 2, 1], [3, 0, 1], [1, 4, 2]] */
    const int32_t n = 3, nnz = 7;
    const int32_t col_ptr[4] = {0, 2, 4, 7};
    const int32_t row_idx[7] = {1, 2, 0, 2, 0, 1, 2};
    const double vals[7]     = {3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0};
    const double b[3]        = {3.0, 4.0, 7.0};
    double x[3]              = {0.0, 0.0, 0.0};

    NativeLuHandle *h = NULL;
    if (native_lu_analyze(n, nnz, col_ptr, row_idx, vals, &opts, &h) != NATIVE_LU_OK ||
        native_lu_factor(h, vals) != NATIVE_LU_OK ||
        native_lu_solve(h, b, x) != NATIVE_LU_OK) {
        fprintf(stderr, "error: %s\n", native_lu_last_error());
        native_lu_free(h);
        return 1;
    }

    NativeLuStats st;
    native_lu_stats(h, &st);
    printf("version=%s simd=%d x=[%.6f, %.6f, %.6f] berr=%.3e\n",
           native_lu_version(), native_lu_simd_level(),
           x[0], x[1], x[2], st.backward_err);

    native_lu_free(h);
    return 0;
}
```

Compile and link from the repository root after `cargo build --release --offline`:

```sh
# Linux
cc -O3 -Iinclude example.c -Ltarget/release -lnative_lu -Wl,-rpath,'$ORIGIN/target/release' -o example

# Windows (MSVC Developer Prompt)
cl /O2 /Iinclude example.c target\release\native_lu.dll.lib /Fe:example.exe
```
