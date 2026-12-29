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
10. Failure recovery: failed pattern change preserves the previously factored handle
11. Complex matrices, operation modes, dtype promotion and raw duplicate updates
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp


def normwise_berr(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    a_inf = float(sp.linalg.norm(A, np.inf))
    r_inf = float(np.max(np.abs(A @ x - b)))
    x_inf = float(np.max(np.abs(x)))
    b_inf = float(np.max(np.abs(b)))
    denom = a_inf * x_inf + b_inf
    return 0.0 if denom == 0.0 else r_inf / denom


def verify_checked_arguments(native_lu) -> None:
    for key, bad in (("num_threads", (1 << 32) + 1), ("ir_max_iters", -(1 << 32)),
                     ("btf_small_block_limit", 1 << 31), ("supernode_relax", 2.5),
                     ("precision", True)):
        try:
            native_lu.NativeLuSolver(**{key: bad})
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"invalid option {key} accepted")

    class ConvertOnce:
        def __init__(self, value):
            self.value = value

        def __array__(self, dtype=None, copy=None):
            value, self.value = self.value, None
            if value is None:
                raise AssertionError("array-like converted more than once")
            return np.array(value, dtype=dtype)

    with native_lu.NativeLuSolver(num_threads=1) as solver:
        for dtype in (np.float64, np.complex128):
            v = np.array([2, 1, 3], dtype=dtype)
            solver.analyze(2, [0, 1, 3], [0, 0, 1], ConvertOnce(v))
            empty = np.empty((2, 0), dtype=dtype)
            try:
                solver.solve(empty, adjoint=True)
            except native_lu.NativeLuNotFactoredError:
                pass
            else:
                raise AssertionError("unfactored handle accepted empty solve")
            solver.factor(ConvertOnce(v))
            assert solver.solve(empty, transpose=True).shape == (2, 0)
            out = np.empty(2, dtype=dtype)
            solver.solve_vec_into(ConvertOnce([2, 4]), out, transpose=True)
            np.testing.assert_allclose(out, [1, 1])
            try:
                solver.solve_vec_into(out, [0, 0])
            except TypeError:
                pass
            else:
                raise AssertionError("non-array output accepted")
            for trans in (0, 1, 2):
                block = np.asfortranarray([[2, 3], [4, np.nan]], dtype=dtype)
                before = block.copy()
                try:
                    solver.solve_multi_into(block, block, trans=trans)
                except native_lu.NativeLuError:
                    np.testing.assert_array_equal(block, before)
                else:
                    raise AssertionError("nonfinite RHS accepted")

    with native_lu.splu(sp.eye(2, format="csc"), num_threads=1) as lu:
        with patch.object(lu._solver, "stats", side_effect=RuntimeError("secondary failure")):
            for operation, argument in (("solve", [1., np.nan]), ("refactor", [np.nan, 1.])):
                try:
                    getattr(lu, operation)(argument)
                except native_lu.NativeLuInvalidArgsError:
                    continue
                raise AssertionError("primary solver failure was masked")


def verify_handle_ownership(native_lu) -> None:
    """Exercise Python ownership without racing a native call on a freed pointer."""
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy, deepcopy
    from threading import Event

    with native_lu.NativeLuSolver(num_threads=1) as solver:
        for clone in (copy, deepcopy):
            try:
                clone(solver)
            except TypeError:
                continue
            raise AssertionError("an owning solver must not be copyable")
        try:
            solver.is_complex = True
        except AttributeError:
            pass
        else:
            raise AssertionError("native ABI discriminator must be read-only")

        for dtype in (np.float64, np.complex128):
            solver.analyze_and_factor(2, [0, 1, 3], [0, 0, 1], np.array([2, 1, 3], dtype=dtype))
            for trans in (0, 1, 2):
                block = np.arange(1, 9, dtype=dtype).reshape(2, 4, order="F")
                source, dest = block[:, :-1], block[:, 1:]
                expect = solver.solve(source.copy(), transpose=trans == 1, adjoint=trans == 2)
                solver.solve_multi_into(source, dest, trans=trans)
                assert np.allclose(dest, expect)
            for trans in (-1, 3, 1 << 32):
                try:
                    solver.solve_multi_into(source, dest, trans=trans)
                except ValueError:
                    continue
                raise AssertionError("invalid transpose flag accepted")
            if sys.maxsize > 2**32:
                huge = np.broadcast_to(np.zeros((), dtype=dtype), (2, 1 << 32))
                try:
                    with patch.object(np, "require", side_effect=AssertionError("copy before size check")):
                        solver.solve(huge)
                except ValueError:
                    pass
                else:
                    raise AssertionError("oversized RHS count accepted")

        # A failed publication must release just the provisional handle.
        with patch.object(solver, "_close", side_effect=KeyboardInterrupt):
            try:
                solver.analyze(1, [0, 1], [0], [1.])
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError("interruption was swallowed")
        assert solver.is_complex and solver.n == 2

        class Reenter:
            def __array__(self, dtype=None, copy=None):
                try:
                    solver.close()
                except RuntimeError as err:
                    assert "reentrant" in str(err)
                    return np.array([2, 4], dtype=dtype)
                raise AssertionError("close ran inside solve")

        assert np.allclose(solver.solve(Reenter(), adjoint=True), [1, 1])

        # Hold an operation inside input conversion, before its first native
        # call. Always abort conversion if the lifetime guarantee is violated.
        converting, attempt, release = Event(), Event(), Event()

        class Block:
            def __array__(self, dtype=None, copy=None):
                converting.set()
                if not release.wait(10) or solver.closed:
                    raise AssertionError("handle closed during conversion or test stalled")
                return np.array([2, 4], dtype=dtype)

        def close_after_entry():
            attempt.set()
            solver.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            result = pool.submit(solver.solve, Block(), transpose=True)
            try:
                assert converting.wait(10)
                closed = pool.submit(close_after_entry)
                assert attempt.wait(10)
                with native_lu.NativeLuSolver(num_threads=1) as other:
                    other.analyze_and_factor(1, [0, 1], [0], [3.0])
                    assert other.solve([6.0])[0] == 2.0
                assert not closed.done()
            finally:
                release.set()
            assert np.allclose(result.result(timeout=10), [1, 1])
            closed.result(timeout=10)
        assert solver.closed


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify an installed native-lu wheel.")
    ap.add_argument("--expected-version", default="1.3.0-alpha.1")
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

    expected_pkg = args.expected_version.replace("-alpha.", "a")
    assert pkg_ver == expected_pkg, f"pkg version {pkg_ver} != {expected_pkg}"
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

    # Exercise the complex factorization itself, including noncontiguous RHS,
    # raw value remapping and a real-to-complex handle promotion.
    dense = np.array([[0, 3-2j, 1], [1j, 4+2j, 0], [1, 0, -2+1j]])
    rhs = np.array([[1j, 2+3j], [3-1j, 2], [-3, 5j]])
    for ctor in (sp.csc_matrix, sp.csr_matrix, sp.coo_matrix):
        for dtype in (np.complex64, np.complex128):
            z = ctor(dense.astype(dtype))
            ref = sp.linalg.splu(z.tocsc().astype(np.complex128))
            with splu(z) as lu:
                for mode, op in (("N", z), ("T", z.T), ("H", z.conj().T)):
                    x = lu.solve(rhs[:, ::-1], trans=mode)
                    assert x.dtype == np.complex128
                    np.testing.assert_allclose(x, ref.solve(rhs[:, ::-1], trans=mode),
                                               rtol=1e-12, atol=1e-13)
                    for j in range(2):
                        assert normwise_berr(op, x[:, j], rhs[:, 1-j]) < 1e-12
                lu.refactor(z.data.conj())
                assert normwise_berr(z.conj(), lu.solve(rhs[:, 0]), rhs[:, 0]) < 1e-12
                lu.refactor(z)
                assert normwise_berr(z, lu.solve(rhs[:, 0]), rhs[:, 0]) < 1e-12
            vec = rhs[:, 1]
            np.testing.assert_allclose(spsolve(z, vec), sp.linalg.spsolve(
                z.tocsc().astype(np.complex128), vec), atol=1e-13, rtol=1e-12)
            assert normwise_berr(z, factorized(z)(vec), vec) < 1e-12
    real = sp.csc_matrix([[2., 1.], [1., 3.]])
    with splu(real) as lu:
        z = real.astype(np.complex128)
        z.data += 1j
        lu.refactor(z.data)
        assert normwise_berr(z, lu.solve(vec[:2]), vec[:2]) < 1e-12
    # Unsorted CSC with duplicate coordinates. A phase-only change must
    # refresh both the numeric factors and any previously extracted L/U.
    dup = sp.csc_matrix((np.array([2j, -1j, 3, 2, 4, 0.5j]),
                         np.array([1, 1, 0, 1, 0, 0]), np.array([0, 3, 6])),
                        shape=(2, 2))
    with splu(dup, btf="off") as lu:
        before = lu.U
        assert before.dtype == np.complex128
        lu.refactor(dup.data.conj())
        assert lu.U is not before
        assert normwise_berr(dup.conj(), lu.solve(vec[:2]), vec[:2]) < 1e-12
    # A guarded solve can replace the factors, even with no matrix update.
    # Cache U before deliberately requesting an unattainable IR tolerance.
    j = np.arange(73)
    dense = 0.01 * np.cos(np.outer(j, j) + 2.0) - 0.001j
    np.fill_diagonal(dense, 4.0 - 0.5j)
    dense[1, 0] += 0.1 + 0.125j
    mixed = sp.csc_matrix(dense)
    with splu(mixed, precision="fp32", btf="off", scaling="none",
              ordering="natural", num_threads=2, ir_tol=0.0, ir_max_iters=1,
              use_gmres_ir=False) as lu:
        assert lu.stats["precision_used"] == "fp32"
        before = lu.U
        rhs = np.exp(0.31j * j)
        assert normwise_berr(mixed, lu.solve(rhs), rhs) < 1e-12
        assert lu.stats["precision_used"] == "fp64_fallback"
        assert lu.U is not before
        assert np.any(lu.U.data != before.data)
        try:
            lu.refactor(np.zeros_like(mixed.data))
            raise AssertionError("zero values must invalidate these factors")
        except NativeLuSingularError:
            pass
        assert lu.nnz == 0 and lu.stats["precision_used"] is None
        lu.refactor(mixed.data)
        assert normwise_berr(mixed, lu.solve(rhs), rhs) < 1e-12
    print("Complex128 N/T/H, mixed fallback, refactor and SciPy parity passed")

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

    # The C API requires aligned buffers. NumPy permits contiguous arrays
    # at byte offsets that do not meet that contract.
    def misaligned(a: np.ndarray) -> np.ndarray:
        raw = bytearray(a.nbytes + 1)
        out = np.frombuffer(raw, dtype=a.dtype, offset=1)
        out[:] = a
        assert out.flags.c_contiguous and not out.flags.aligned
        return out

    for idx_type in (np.int32, np.int64):
        for dtype in (np.float64, np.complex128):
            with native_lu.NativeLuSolver(num_threads=1) as solver:
                solver.analyze_and_factor(
                    A.shape[0], misaligned(A.indptr.astype(idx_type)),
                    misaligned(A.indices.astype(idx_type)), misaligned(A.data.astype(dtype)),
                )
                assert normwise_berr(A, solver.solve(misaligned(b.astype(dtype))), b) <= 1e-12

    verify_handle_ownership(native_lu)
    verify_checked_arguments(native_lu)

    # A uint64 index above 2**32 must never wrap into a valid small matrix.
    # A rejected replacement must leave the preceding handle usable.
    with native_lu.NativeLuSolver(num_threads=2) as solver:
        for index_type in (np.uint32, np.uint64, np.dtype(">i8")):
            solver.analyze_and_factor(1, np.array([0, 1], dtype=index_type),
                                      np.array([0], dtype=index_type), [2.0])
            assert solver.solve([4.0])[0] == 2.0
        for cp, ri in (([0, 1], np.array([1 << 32], dtype=np.uint64)),
                       (np.array([0, (1 << 32) + 1], dtype=np.uint64), [0]),
                       ([0, 1], np.array([1 << 63], dtype=np.uint64)),
                       ([0, 1], [0.25]),
                       ([0, 1], [float("inf")]),
                       ([0, float("nan")], [0])):
            try:
                solver.analyze_and_factor(1, cp, ri, [1.0])
            except (ValueError, native_lu.NativeLuInvalidArgsError):
                pass
            else:
                raise AssertionError("invalid CSC index accepted")
            assert solver.solve([4.0])[0] == 2.0

    # Exercise the sequence-only path also available without NumPy.
    with patch.object(native_lu._ffi, "_np", None), native_lu.NativeLuSolver(num_threads=1) as solver:
        solver.analyze_and_factor(2, [0, 1, 3], [0, 0, 1], [2, 1, 3])
        assert np.allclose(solver.solve([2, 4], adjoint=True), [1, 1])
        for bad_index in (1 << 32, 1 << 64, float("inf"), float("nan")):
            try:
                solver.analyze_and_factor(1, [0, 1], [bad_index], [1.0])
            except (ValueError, native_lu.NativeLuInvalidArgsError):
                continue
            raise AssertionError("sequence-only CSC index overflow accepted")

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

    print("WHEEL_VERIFY_OK  All package, solver and ABI checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
