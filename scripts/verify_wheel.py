#!/usr/bin/env python3
"""End-to-end verification suite for an installed `native-lu` wheel.

Must be executed from a clean working directory OUTSIDE the repo checkout,
with NO `PYTHONPATH` and NO `NATIVE_LU_LIB` set.

Checks:
1. Package version (`native_lu.__version__`) and native C-ABI version (`native_lu.version()`)
2. Loaded shared library path is strictly inside the installed package (`native_lu/_libs/`)
3. Basic solve (`splu`, `spsolve`, `factorized`) with normwise backward error <= 1e-12
4. Same-pattern refactorization (both 1-D values array and CSC matrix) with genuinely changed values
5. Multi-RHS solve (`(n, k)` dense right-hand side)
6. Transpose solve (`trans="T"`)
7. Complex RHS solve (`complex128`)
8. Singular matrix rejection (`NativeLuSingularError` and `NativeLuStructurallySingularError`)
9. Pattern reanalysis on changed sparsity pattern
10. Failure recovery: failed refactor preserves the previously factored handle intact
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def normwise_berr(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    a_inf = float(sp.linalg.norm(A, np.inf))
    r_inf = float(np.max(np.abs(A @ x - b)))
    x_inf = float(np.max(np.abs(x)))
    b_inf = float(np.max(np.abs(b)))
    denom = a_inf * x_inf + b_inf
    return 0.0 if denom == 0.0 else r_inf / denom


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify an installed native-lu wheel.")
    ap.add_argument("--expected-version", default="1.2.0")
    ap.add_argument("--expected-simd", default="", help="Optional required simd_level() value (e.g. neon)")
    ap.add_argument("--repo-root", default="", help="Optional repo root that must NOT be loaded")
    args = ap.parse_args()

    # Ensure clean environment
    assert not os.environ.get("NATIVE_LU_LIB"), "NATIVE_LU_LIB must be unset for wheel verification"
    assert not os.environ.get("PYTHONPATH"), "PYTHONPATH must be unset for wheel verification"

    import native_lu
    from native_lu import (
        NativeLuSingularError,
        NativeLuStructurallySingularError,
        factorized,
        loaded_library_path,
        simd_level,
        splu,
        spsolve,
    )

    pkg_file = Path(native_lu.__file__).resolve()
    lib_path = loaded_library_path()
    pkg_ver = native_lu.__version__
    nat_ver = native_lu.version()
    simd = simd_level()

    print(f"package_file = {pkg_file}")
    print(f"loaded_lib   = {lib_path}")
    print(f"pkg_version  = {pkg_ver}")
    print(f"native_ver   = {nat_ver}")
    print(f"simd_level   = {simd}")

    assert pkg_ver == args.expected_version, f"pkg version {pkg_ver} != {args.expected_version}"
    assert nat_ver == args.expected_version, f"native version {nat_ver} != {args.expected_version}"
    if args.expected_simd:
        assert simd == args.expected_simd, f"simd_level {simd!r} != expected {args.expected_simd!r}"
    expected_libs_dir = (pkg_file.parent / "_libs").resolve()
    assert lib_path.parent == expected_libs_dir, (
        f"Loaded library {lib_path} is not inside bundled {expected_libs_dir}"
    )
    if args.repo_root:
        repo_res = Path(args.repo_root).resolve()
        assert not str(pkg_file).startswith(str(repo_res)), (
            f"Imported native_lu from repo checkout {pkg_file} instead of installed wheel"
        )
        assert not str(lib_path).startswith(str(repo_res)), (
            f"Loaded shared library from repo checkout {lib_path} instead of installed wheel"
        )

    # 3. Basic solve (unsymmetric with zero diagonal entries)
    A = sp.csc_matrix(
        [
            [0.0, 2.0, 1.0, 0.0],
            [3.0, 0.0, 1.0, -1.0],
            [1.0, 4.0, 2.0, 2.0],
            [0.0, -2.0, 3.0, 5.0],
        ],
        dtype=np.float64,
    )
    x_true = np.array([1.25, -2.5, 0.75, 3.0], dtype=np.float64)
    b = A @ x_true

    x_direct = spsolve(A, b)
    assert normwise_berr(A, x_direct, b) <= 1e-12
    f_solve = factorized(A)
    assert normwise_berr(A, f_solve(b), b) <= 1e-12

    with splu(A, num_threads=2) as lu:
        x = lu.solve(b)
        assert normwise_berr(A, x, b) <= 1e-12

        # 5. Multi-RHS solve
        X_true = np.column_stack([x_true, x_true[::-1] * 2.0, np.array([1.0, 2.0, 3.0, 4.0])])
        B = A @ X_true
        X = lu.solve(B)
        assert X.shape == B.shape
        for k in range(B.shape[1]):
            assert normwise_berr(A, X[:, k], B[:, k]) <= 1e-12

        # 6. Transpose solve (A^T x_t = b_t)
        b_t = A.T @ x_true
        x_t = lu.solve(b_t, trans="T")
        assert normwise_berr(A.T, x_t, b_t) <= 1e-12

        # 7. Complex RHS solve
        x_c_true = x_true + 1j * np.array([-0.5, 1.5, -2.0, 0.25])
        b_c = A @ x_c_true
        x_c = lu.solve(b_c)
        assert np.iscomplexobj(x_c)
        assert normwise_berr(A, x_c.real, b_c.real) <= 1e-12
        assert normwise_berr(A, x_c.imag, b_c.imag) <= 1e-12

        # 4. Same-pattern refactor (1-D array + CSC matrix with non-uniform changed values)
        vals2 = A.data.copy()
        vals2[0] = 7.5
        vals2[3] = -4.25
        vals2[-1] = 9.0
        A2 = sp.csc_matrix((vals2, A.indices.copy(), A.indptr.copy()), shape=A.shape)
        b2 = A2 @ x_true
        lu.refactor(vals2)
        x2 = lu.solve(b2)
        assert normwise_berr(A2, x2, b2) <= 1e-12

        vals3 = vals2 * np.linspace(0.7, 1.9, vals2.size)
        A3 = sp.csc_matrix((vals3, A.indices.copy(), A.indptr.copy()), shape=A.shape)
        b3 = A3 @ x_true
        lu.refactor(A3)
        x3 = lu.solve(b3)
        assert normwise_berr(A3, x3, b3) <= 1e-12

        # 9. Pattern reanalysis on changed sparsity pattern (add a new entry)
        A4 = (A3 + sp.csc_matrix(([0.8], ([0], [3])), shape=A.shape)).tocsc()
        A4.sort_indices()
        b4 = A4 @ x_true
        lu.refactor(A4)
        x4 = lu.solve(b4)
        assert normwise_berr(A4, x4, b4) <= 1e-12

        # 10. Failure recovery: failed refactor (singular matrix) preserves A4 handle
        A_sing_new_pat = sp.csc_matrix(
            [
                [1.0, 2.0, 0.0, 0.0],
                [2.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 1.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        try:
            lu.refactor(A_sing_new_pat)
            raise AssertionError("Expected NativeLuSingularError on singular refactor")
        except NativeLuSingularError:
            pass

        # Previous handle (A4) must still solve accurately
        x4_after = lu.solve(b4)
        assert normwise_berr(A4, x4_after, b4) <= 1e-12

    # 8. Singular rejection (both numerically singular and structurally singular)
    A_num_sing = sp.csc_matrix([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    try:
        splu(A_num_sing)
        raise AssertionError("Expected NativeLuSingularError")
    except NativeLuSingularError:
        pass

    A_struct_sing = sp.csc_matrix([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 4.0]], dtype=np.float64)
    try:
        splu(A_struct_sing)
        raise AssertionError("Expected NativeLuStructurallySingularError")
    except NativeLuStructurallySingularError:
        pass

    print("WHEEL_VERIFY_OK: all 10 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
