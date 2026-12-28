#!/usr/bin/env python3
"""Changing-values refactorization example for `native-lu` in Python.

Demonstrates analyzing a nonsymmetric sparse matrix once with `splu(A)`,
solving `A x = b`, and then calling `lu.refactor(...)` across genuinely
changing numerical matrices with identical CSC sparsity pattern (exercising
both 1-D value-array and CSC-matrix inputs) while checking normwise backward
error <= 1e-12 at every step.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Prefer an installed `native_lu` wheel; fall back to source checkout when running in-tree.
try:
    from native_lu import splu
except ImportError:
    _REPO_PYTHON = Path(__file__).resolve().parent.parent / "python"
    if _REPO_PYTHON.is_dir() and str(_REPO_PYTHON) not in sys.path:
        sys.path.insert(0, str(_REPO_PYTHON))
    from native_lu import splu


def normwise_backward_error(A: sp.csc_matrix, x: np.ndarray, b: np.ndarray) -> float:
    a_inf = float(sp.linalg.norm(A, np.inf))
    r_inf = float(np.max(np.abs(A @ x - b)))
    x_inf = float(np.max(np.abs(x)))
    b_inf = float(np.max(np.abs(b)))
    denom = a_inf * x_inf + b_inf
    return 0.0 if denom == 0.0 else r_inf / denom


def build_system(grid: int, step: int) -> tuple[sp.csc_matrix, np.ndarray]:
    n = grid * grid
    adv_x = 1.5 + 0.65 * step
    adv_y = -0.9 + 0.45 * step
    react = 0.25 + 0.35 * (step + 1)

    idx = np.arange(n, dtype=np.int32)
    i = idx % grid
    j = idx // grid
    local_mod = 1.0 + 0.15 * np.sin(0.13 * idx + 0.7 * step)

    rows_list = [idx]
    cols_list = [idx]
    vals_list = [(4.0 + react) * local_mod]

    m = i > 0
    rows_list.append(idx[m] - 1)
    cols_list.append(idx[m])
    vals_list.append(-1.0 - 0.5 * adv_x * local_mod[m])

    m = i + 1 < grid
    rows_list.append(idx[m] + 1)
    cols_list.append(idx[m])
    vals_list.append(-1.0 + 0.5 * adv_x * local_mod[m])

    m = j > 0
    rows_list.append(idx[m] - grid)
    cols_list.append(idx[m])
    vals_list.append(-1.0 - 0.5 * adv_y * local_mod[m])

    m = j + 1 < grid
    rows_list.append(idx[m] + grid)
    cols_list.append(idx[m])
    vals_list.append(-1.0 + 0.5 * adv_y * local_mod[m])

    A = sp.csc_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n, n),
        dtype=np.float64,
    )
    A.sum_duplicates()
    A.sort_indices()

    x_true = np.sin(0.7 * idx + 1.0 + 0.3 * step) + 0.5 * np.cos(0.2 * idx)
    b = A @ x_true
    return A, b


def main() -> int:
    grid = 32
    A0, b0 = build_system(grid, 0)

    with splu(A0) as lu:
        x0 = lu.solve(b0)
        berr0 = normwise_backward_error(A0, x0, b0)
        print(f"step 0 (initial factor): n={A0.shape[0]} nnz={A0.nnz} berr={berr0:.3e}")
        assert berr0 <= 1e-12, f"initial solve berr={berr0:.3e} > 1e-12"

        for step in range(1, 6):
            Ak, bk = build_system(grid, step)
            assert np.array_equal(A0.indptr, Ak.indptr)
            assert np.array_equal(A0.indices, Ak.indices)
            assert not np.array_equal(A0.data, Ak.data)

            # Alternate between 1-D raw values fast path and full CSC matrix input
            if step % 2 == 1:
                lu.refactor(Ak.data)
            else:
                lu.refactor(Ak)

            xk = lu.solve(bk)
            berr = normwise_backward_error(Ak, xk, bk)
            mode = "1D data" if step % 2 == 1 else "CSC mat"
            print(f"step {step} (refactor {mode}): n={Ak.shape[0]} nnz={Ak.nnz} berr={berr:.3e}")
            assert berr <= 1e-12, f"step {step} berr={berr:.3e} > 1e-12"

    print("OK: initial solve and 5 changing-value refactors all achieved berr <= 1e-12.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
