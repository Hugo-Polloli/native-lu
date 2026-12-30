"""SciPy `scipy.sparse.linalg` drop-in replacement backed by `native-lu`.

Provides:
- `NativeSuperLU`: drop-in counterpart to `scipy.sparse.linalg.SuperLU`
- `splu(A, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None)`
- `spsolve(A, b, permc_spec=None, use_umfpack=True)`
- `factorized(A)`
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.sparse as sp

from ._ffi import NativeLuSolver, NativeLuStats, _HandleOwner, _option_int, _serialized

SparseInput = Union[sp.spmatrix, sp.sparray, NDArray[Any]]

_PERMC_SPEC_MAP: Dict[str, str] = {
    "NATURAL": "natural",
    "COLAMD": "colamd",
    "MMD_ATA": "colamd",
    "MMD_AT_PLUS_A": "amd",
    "AMD": "amd",
    "ND": "nd",
    "NESTED_DISSECTION": "nd",
    "METIS": "nd",
    "AUTO": "auto",
}


def _to_canonical_csc(
    A: SparseInput,
) -> Tuple[
    int,
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    Optional[NDArray[np.intp]],
    Optional[NDArray[np.intp]],
    bool,
]:
    """Convert any SciPy sparse matrix/array or 2-D ndarray to canonical CSC buffers.

    Zero-copy when `A` is already a canonical `csc_matrix`/`csc_array` with float64 or complex128 data.

    Returns `(n, indptr, indices, data, data_perm, dup_reduce_starts)` where:
    - `data_perm` (when not `None`) maps a caller's raw 1-D `A.data` vector into the
      canonical sorted CSC order used by `native-lu` (preserving unsorted CSC inputs
      for subsequent `.refactor(new_vals)` calls).
    - `dup_reduce_starts` (when not `None`) holds `np.add.reduceat` group starts to
      sum duplicate `(row, col)` entries after permuting by `data_perm`.
    """
    if sp.issparse(A):
        if A.ndim != 2:
            raise ValueError(f"expected 2-D sparse matrix, got ndim={A.ndim}")
        nrows, ncols = A.shape
        if nrows != ncols:
            raise ValueError(f"expected square matrix, got shape {A.shape}")
        if nrows == 0:
            raise ValueError("matrix must be non-empty (shape (0, 0) is invalid)")
        dtype = np.complex128 if np.iscomplexobj(A) else np.float64
        n = int(nrows)
        if A.format == "csc":
            if A.has_canonical_format:
                data = np.ascontiguousarray(A.data, dtype=dtype)
                return n, A.indptr, A.indices, data, None, None, True

            raw_indptr = np.asarray(A.indptr)
            raw_indices = np.asarray(A.indices)
            raw_data = np.asarray(A.data, dtype=dtype)
            nnz = int(raw_indices.size)
            if nnz == 0:
                return (
                    n,
                    raw_indptr,
                    raw_indices,
                    np.ascontiguousarray(raw_data, dtype=dtype),
                    None,
                    None,
                    True,
                )

            col_lens = np.diff(raw_indptr)
            cols = np.repeat(np.arange(n, dtype=np.int64), col_lens)
            order = np.lexsort((raw_indices, cols)).astype(np.intp, copy=False)
            sorted_rows = raw_indices[order]
            sorted_cols = cols[order]
            dup_mask = (
                (sorted_rows[1:] == sorted_rows[:-1])
                & (sorted_cols[1:] == sorted_cols[:-1])
                if nnz > 1
                else np.empty(0, dtype=bool)
            )
            if not np.any(dup_mask):
                is_identity = bool(np.array_equal(order, np.arange(nnz, dtype=np.intp)))
                data_perm: Optional[NDArray[np.intp]] = None if is_identity else order
                data = (
                    np.ascontiguousarray(raw_data, dtype=dtype)
                    if is_identity
                    else np.ascontiguousarray(raw_data[order], dtype=dtype)
                )
                return n, raw_indptr, sorted_rows, data, data_perm, None, True

            unique_mask = np.empty(nnz, dtype=bool)
            unique_mask[0] = True
            unique_mask[1:] = ~dup_mask
            reduce_starts = np.flatnonzero(unique_mask).astype(np.intp, copy=False)
            canon_indices = sorted_rows[unique_mask]
            counts = np.bincount(sorted_cols[unique_mask], minlength=n)
            canon_indptr = np.empty(n + 1, dtype=raw_indptr.dtype)
            canon_indptr[0] = 0
            np.cumsum(counts, out=canon_indptr[1:])
            canon_data = np.ascontiguousarray(
                np.add.reduceat(raw_data[order], reduce_starts), dtype=dtype
            )
            return n, canon_indptr, canon_indices, canon_data, order, reduce_starts, True

        if A.format in ("csr", "coo"):
            raw_data = np.asarray(A.data, dtype=dtype)
            nnz = int(raw_data.size)
            if nnz == 0:
                csc = A.tocsc()
                return (
                    n,
                    csc.indptr,
                    csc.indices,
                    np.ascontiguousarray(csc.data, dtype=dtype),
                    None,
                    None,
                    True,
                )
            if A.format == "csr":
                row_lens = np.diff(np.asarray(A.indptr))
                rows = np.repeat(np.arange(n, dtype=np.int64), row_lens)
                cols = np.asarray(A.indices, dtype=np.int64)
            else:
                rows = np.asarray(A.row, dtype=np.int64)
                cols = np.asarray(A.col, dtype=np.int64)
            order = np.lexsort((rows, cols)).astype(np.intp, copy=False)
            sorted_rows = rows[order]
            sorted_cols = cols[order]
            dup_mask = (
                (sorted_rows[1:] == sorted_rows[:-1])
                & (sorted_cols[1:] == sorted_cols[:-1])
                if nnz > 1
                else np.empty(0, dtype=bool)
            )
            if not np.any(dup_mask):
                counts = np.bincount(sorted_cols, minlength=n)
                canon_indptr = np.empty(n + 1, dtype=np.int64)
                canon_indptr[0] = 0
                np.cumsum(counts, out=canon_indptr[1:])
                canon_indices = sorted_rows.astype(np.int64, copy=False)
                canon_data = np.ascontiguousarray(raw_data[order], dtype=dtype)
                return n, canon_indptr, canon_indices, canon_data, order, None, True
            unique_mask = np.empty(nnz, dtype=bool)
            unique_mask[0] = True
            unique_mask[1:] = ~dup_mask
            reduce_starts = np.flatnonzero(unique_mask).astype(np.intp, copy=False)
            canon_indices = sorted_rows[unique_mask].astype(np.int64, copy=False)
            counts = np.bincount(sorted_cols[unique_mask], minlength=n)
            canon_indptr = np.empty(n + 1, dtype=np.int64)
            canon_indptr[0] = 0
            np.cumsum(counts, out=canon_indptr[1:])
            canon_data = np.ascontiguousarray(
                np.add.reduceat(raw_data[order], reduce_starts), dtype=dtype
            )
            return n, canon_indptr, canon_indices, canon_data, order, reduce_starts, True

        csc = A.tocsc()
        if not csc.has_canonical_format:
            csc.sum_duplicates()
            csc.sort_indices()
        data = np.ascontiguousarray(csc.data, dtype=dtype)
        return n, csc.indptr, csc.indices, data, None, None, False

    if isinstance(A, np.ndarray):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"expected square 2-D matrix, got shape {A.shape}")
        if A.shape[0] == 0:
            raise ValueError("matrix must be non-empty (shape (0, 0) is invalid)")
        dtype = np.complex128 if np.iscomplexobj(A) else np.float64
        csc = sp.csc_matrix(A, dtype=dtype)
        if not csc.has_canonical_format:
            csc.sum_duplicates()
            csc.sort_indices()
        return (
            int(A.shape[0]),
            csc.indptr,
            csc.indices,
            np.ascontiguousarray(csc.data, dtype=dtype),
            None,
            None,
            False,
        )

    raise TypeError(
        f"expected a scipy.sparse matrix/array or 2-D ndarray, got {type(A).__name__}"
    )


class NativeSuperLU(_HandleOwner):
    """Factored general sparse matrix `P A Q = L U` (solve-compatible with `scipy.sparse.linalg.SuperLU`).

    Supports `.solve(rhs, trans='N')`, `.refactor(A_or_data)` (reuses the symbolic plan
    for unchanged patterns and compatible types), `.L` and `.U` (available for panel factors except real mixed factors),
    `.nnz`, `.shape`, `.stats`, `.close()`, and context manager protocol.
    """

    def __init__(
        self,
        solver: NativeLuSolver,
        n: int,
        stats: NativeLuStats,
        *,
        pattern_indptr: NDArray[Any],
        pattern_indices: NDArray[Any],
        data_perm: Optional[NDArray[np.intp]] = None,
        dup_reduce_starts: Optional[NDArray[np.intp]] = None,
        allow_1d_refactor: bool = True,
    ) -> None:
        super().__init__()
        self._solver = solver
        self._n = int(n)
        self._stats = stats
        self._pattern_indptr = np.array(pattern_indptr, copy=True)
        self._pattern_indices = np.array(pattern_indices, copy=True)
        self._data_perm: Optional[NDArray[np.intp]] = (
            np.array(data_perm, copy=True) if data_perm is not None else None
        )
        self._dup_reduce_starts: Optional[NDArray[np.intp]] = (
            np.array(dup_reduce_starts, copy=True)
            if dup_reduce_starts is not None
            else None
        )
        self._allow_1d_refactor: bool = bool(allow_1d_refactor)
        self._cached_lu: Optional[Tuple[sp.csc_matrix, sp.csc_matrix]] = None

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape `(n, n)` of the factored matrix."""
        return (self._n, self._n)

    @property
    def nnz(self) -> int:
        """Total number of nonzeros in `L` and `U` (`nnz_l + nnz_u`, matching SuperLU)."""
        stats = self._stats
        return int(stats["nnz_l"]) + int(stats["nnz_u"])

    @property
    def stats(self) -> NativeLuStats:
        """Latest factorization/solve statistics."""
        return self._stats.copy()

    @_serialized
    def _ensure_lu_cached(self) -> Tuple[sp.csc_matrix, sp.csc_matrix]:
        if self._cached_lu is None:
            l_cp, l_ri, l_val, u_cp, u_ri, u_val, n = self._solver.extract_lu_csc()
            l_mat = sp.csc_matrix((l_val, l_ri, l_cp), shape=(n, n))
            u_mat = sp.csc_matrix((u_val, u_ri, u_cp), shape=(n, n))
            self._cached_lu = (l_mat, u_mat)
        return self._cached_lu

    @property
    def L(self) -> sp.csc_matrix:
        """Lower triangular factor `L` as a `scipy.sparse.csc_matrix` (when exposed by backend)."""
        return self._ensure_lu_cached()[0]

    @property
    def U(self) -> sp.csc_matrix:
        """Upper triangular factor `U` as a `scipy.sparse.csc_matrix` (when exposed by backend)."""
        return self._ensure_lu_cached()[1]

    @property
    def closed(self) -> bool:
        return self._solver.closed

    @_serialized
    def close(self) -> None:
        """Explicitly release the underlying native solver handle (idempotent)."""
        self._cached_lu = None
        self._solver.close()

    def __enter__(self) -> "NativeSuperLU":
        if self.closed:
            raise RuntimeError("Cannot enter context on a closed NativeSuperLU instance")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return f"<NativeSuperLU shape={self.shape} nnz={self.nnz} [{state}]>"

    @_serialized
    def solve(
        self, rhs: ArrayLike, trans: Literal["N", "T", "H"] = "N"
    ) -> NDArray[Any]:
        """Solve with A (N), its transpose (T) or its conjugate transpose (H).

        Supports 1-D `(n,)` and 2-D `(n, k)` real or complex right-hand sides.
        """
        if self.closed:
            raise RuntimeError("NativeSuperLU handle has already been closed")
        if not isinstance(trans, str):
            raise ValueError(f"trans must be 'N', 'T', or 'H', got {trans!r}")
        t_key = trans.strip().upper()
        if t_key == "N":
            use_transpose = False
        elif t_key in ("T", "H"):
            use_transpose = True
        else:
            raise ValueError(f"trans must be 'N', 'T', or 'H', got {trans!r}")

        b_arr = np.asarray(rhs)
        if b_arr.ndim not in (1, 2):
            raise ValueError(
                f"rhs must be a 1-D or 2-D array, got shape {b_arr.shape}"
            )
        if b_arr.shape[0] != self._n:
            raise ValueError(
                f"rhs has incompatible shape {b_arr.shape} for matrix of shape {self.shape}"
            )

        nonempty = b_arr.ndim == 1 or b_arr.shape[1] > 0
        if nonempty and self._solver.is_complex:
            # A guarded solve can change factors even at the same precision.
            self._cached_lu = None
        try:
            result = self._solver.solve(b_arr, transpose=use_transpose, adjoint=t_key == "H")
        except Exception:
            self._refresh_after_error()
            raise
        if nonempty:
            self._stats = self._solver.stats()
        return result

    @_serialized
    def backward(
        self, x: ArrayLike, grad_x: ArrayLike
    ) -> Tuple[sp.csc_matrix, NDArray[Any]]:
        """Reverse-mode differentiation of `A x = b` reusing the cached LU factorization.

        Returns `(grad_A, grad_b)` where `grad_A` is a canonical `scipy.sparse.csc_matrix`
        (sorted row indices, duplicates summed) matching the canonicalized sparsity pattern
        of `A`. If the original input contained duplicate or unsorted raw CSC slots and you
        need per-raw-slot parameter gradients, use `NativeLuSolver.backward` / the C ABI
        directly (which expands duplicates per raw slot) or index into the canonical `grad_A`.
        For complex systems, uses the Euclidean / PyTorch Wirtinger convention
        (`grad_z = dL/d(Re z) + i * dL/d(Im z)`).
        """
        if self.closed:
            raise RuntimeError("NativeSuperLU handle has already been closed")
        try:
            grad_a_vals, grad_b = self._solver.backward(x, grad_x)
        except Exception:
            self._refresh_after_error()
            raise
        self._stats = self._solver.stats()
        grad_a = sp.csc_matrix(
            (grad_a_vals, self._pattern_indices.copy(), self._pattern_indptr.copy()),
            shape=self.shape,
        )
        return grad_a, grad_b

    def _refresh_after_error(self) -> None:
        # Keep the primary solver exception if the handle is also poisoned.
        try:
            self._stats = self._solver.stats()
        except Exception:
            pass

    def _refactor_values(self, data: NDArray[Any]) -> None:
        self._cached_lu = None
        try:
            self._stats = self._solver.refactor(data)
        except Exception:
            # Failed in-place numerical updates can invalidate the factors.
            self._refresh_after_error()
            raise

    @_serialized
    def refactor(
        self, A_or_data: Union[SparseInput, ArrayLike], *, reanalyze: bool = False
    ) -> "NativeSuperLU":
        """Refactorize with updated numerical values.

        - If `A_or_data` is a 1-D array/sequence matching the analyzed `nnz`, invokes
          the matching refactor entry point after any required permutation or duplicate sum.
          Promoting real factors to complex creates a new handle atomically.
        - If `A_or_data` is a sparse matrix/array with identical CSC pattern (and
          `reanalyze=False`), invokes `native_lu_refactor` on its `data` buffer directly.
        - If the sparsity pattern changed (or `reanalyze=True`), atomically analyzes and
          factors a temporary native handle and swaps it into `self` only after
          factorization succeeds (preserving the previous factorization on failure).
        """
        if self.closed:
            raise RuntimeError("NativeSuperLU handle has already been closed")

        if not sp.issparse(A_or_data):
            arr = np.asarray(A_or_data)
            if arr.ndim == 1:
                dtype = np.complex128 if np.iscomplexobj(arr) else self._solver.dtype
                if reanalyze:
                    raise ValueError(
                        "reanalyze=True requires a sparse matrix, not a 1-D data vector"
                    )
                if not self._allow_1d_refactor:
                    raise ValueError(
                        "1-D value-vector refactor requires the initial matrix to be CSC, CSR, or COO; pass a 2-D sparse/dense matrix instead"
                    )
                if self._data_perm is not None:
                    raw_values = np.asarray(arr, dtype=dtype)
                    if raw_values.size != self._data_perm.size:
                        raise ValueError(
                            f"values length {raw_values.size} != analyzed input nnz ({self._data_perm.size})"
                        )
                    arr = np.ascontiguousarray(raw_values[self._data_perm], dtype=dtype)
                    if self._dup_reduce_starts is not None:
                        arr = np.ascontiguousarray(
                            np.add.reduceat(arr, self._dup_reduce_starts),
                            dtype=dtype,
                        )
                if np.iscomplexobj(arr) and not self._solver.is_complex:
                    self._stats = self._solver.analyze_and_factor(
                        self._n, self._pattern_indptr, self._pattern_indices, arr
                    )
                    self._cached_lu = None
                else:
                    self._refactor_values(arr)
                return self

        n, indptr, indices, data, data_perm, dup_reduce_starts, allow_1d = _to_canonical_csc(
            A_or_data  # type: ignore[arg-type]
        )
        same_pattern = (
            not reanalyze
            and (self._solver.is_complex or not np.iscomplexobj(data))
            and n == self._n
            and np.array_equal(indptr, self._pattern_indptr)
            and np.array_equal(indices, self._pattern_indices)
        )
        if same_pattern:
            self._refactor_values(data)
            self._data_perm = (
                np.array(data_perm, copy=True) if data_perm is not None else None
            )
            self._dup_reduce_starts = (
                np.array(dup_reduce_starts, copy=True)
                if dup_reduce_starts is not None
                else None
            )
            self._allow_1d_refactor = allow_1d
        else:
            self._stats = self._solver.analyze_and_factor(n, indptr, indices, data)
            self._cached_lu = None
            self._n = n
            self._pattern_indptr = np.array(indptr, copy=True)
            self._pattern_indices = np.array(indices, copy=True)
            self._data_perm = (
                np.array(data_perm, copy=True) if data_perm is not None else None
            )
            self._dup_reduce_starts = (
                np.array(dup_reduce_starts, copy=True)
                if dup_reduce_starts is not None
                else None
            )
            self._allow_1d_refactor = allow_1d
        return self


def _resolve_options(
    *,
    permc_spec: Optional[str],
    diag_pivot_thresh: Optional[float],
    relax: Optional[int],
    panel_size: Optional[int],
    options: Optional[Dict[str, Any]],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    del panel_size  # accepted for scipy.sparse.linalg.splu signature compatibility
    resolved: Dict[str, Any] = {}
    if options:
        for k, v in options.items():
            # Map common SuperLU dict keys transparently if passed in options={}
            kl = k.lower()
            if kl == "diagpivotthresh":
                diag_pivot_thresh = float(v)
            elif kl == "colperm":
                permc_spec = str(v)
            elif kl in (
                "ordering",
                "scaling",
                "btf",
                "precision",
                "num_threads",
                "ir_max_iters",
                "supernode_relax",
                "btf_small_block_limit",
                "use_gmres_ir",
                "pivot_tol",
                "small_pivot_tol",
                "ir_tol",
                "lib_path",
            ):
                resolved[kl] = v
    resolved.update(extra)

    if "ordering" not in resolved and permc_spec is not None:
        key = permc_spec.strip().upper()
        if key not in _PERMC_SPEC_MAP:
            raise ValueError(
                f"Unsupported permc_spec={permc_spec!r}; supported: "
                + ", ".join(sorted(_PERMC_SPEC_MAP))
            )
        resolved["ordering"] = _PERMC_SPEC_MAP[key]

    if "pivot_tol" not in resolved and diag_pivot_thresh is not None:
        val = float(diag_pivot_thresh)
        if not 0.0 <= val <= 1.0:
            raise ValueError(
                f"diag_pivot_thresh must be in [0.0, 1.0], got {diag_pivot_thresh}"
            )
        # SuperLU allows 0.0 (always prefer nonzero diagonal); map to tiny positive tol.
        resolved["pivot_tol"] = max(val, 1e-15)

    if "supernode_relax" not in resolved and relax is not None:
        r_int = _option_int("relax", relax)
        if r_int >= 1:
            resolved["supernode_relax"] = r_int

    return resolved


def splu(
    A: SparseInput,
    permc_spec: Optional[str] = None,
    diag_pivot_thresh: Optional[float] = None,
    relax: Optional[int] = None,
    panel_size: Optional[int] = None,
    options: Optional[Dict[str, Any]] = None,
    *,
    ordering: Optional[Union[str, int]] = None,
    scaling: Optional[Union[str, int]] = None,
    btf: Optional[Union[str, int, bool]] = None,
    precision: Optional[Union[str, int]] = None,
    num_threads: Optional[int] = None,
    ir_max_iters: Optional[int] = None,
    ir_tol: Optional[float] = None,
    small_pivot_tol: Optional[float] = None,
    use_gmres_ir: Optional[bool] = None,
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> NativeSuperLU:
    """Compute the sparse LU decomposition `P A Q = L U` of a general square matrix `A`.

    Drop-in replacement for `scipy.sparse.linalg.splu`.
    """
    n, indptr, indices, data, data_perm, dup_reduce_starts, allow_1d = _to_canonical_csc(A)

    extra: Dict[str, Any] = {}
    if ordering is not None:
        extra["ordering"] = ordering
    if scaling is not None:
        extra["scaling"] = scaling
    if btf is not None:
        extra["btf"] = btf
    if precision is not None:
        extra["precision"] = precision
    if num_threads is not None:
        extra["num_threads"] = num_threads
    if ir_max_iters is not None:
        extra["ir_max_iters"] = ir_max_iters
    if ir_tol is not None:
        extra["ir_tol"] = ir_tol
    if small_pivot_tol is not None:
        extra["small_pivot_tol"] = small_pivot_tol
    if use_gmres_ir is not None:
        extra["use_gmres_ir"] = use_gmres_ir
    if lib_path is not None:
        extra["lib_path"] = lib_path

    solver_kwargs = _resolve_options(
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh,
        relax=relax,
        panel_size=panel_size,
        options=options,
        extra=extra,
    )

    solver = NativeLuSolver(**solver_kwargs)
    try:
        solver.analyze(n, indptr, indices, data)
        stats = solver.factor(data)
    except Exception:
        solver.close()
        raise

    return NativeSuperLU(
        solver=solver,
        n=n,
        stats=stats,
        pattern_indptr=indptr,
        pattern_indices=indices,
        data_perm=data_perm,
        dup_reduce_starts=dup_reduce_starts,
        allow_1d_refactor=allow_1d,
    )


def factorized(A: SparseInput, **kwargs: Any) -> Callable[..., NDArray[Any]]:
    """Return a callable `solve(rhs, trans='N')` for solving `A x = rhs`.

    Drop-in replacement for `scipy.sparse.linalg.factorized`.
    """
    return splu(A, **kwargs).solve


def spsolve(
    A: SparseInput,
    b: Union[ArrayLike, sp.spmatrix, sp.sparray],
    permc_spec: Optional[str] = None,
    use_umfpack: bool = True,
    **kwargs: Any,
) -> Union[NDArray[Any], sp.csc_matrix, sp.csc_array]:
    """Solve the general sparse linear system `A x = b`.

    Drop-in replacement for `scipy.sparse.linalg.spsolve`:
    - Automatically converts CSR/COO/dense `A` to canonical CSC.
    - Supports 1-D `(n,)` and 2-D `(n, k)` dense or sparse right-hand sides `b`.
    - Matches SciPy's exact output shape/type rules (returns 1-D `(n,)` for `(n,)` or
      `(n, 1)` RHS; 2-D `(n, k)` for multi-column dense RHS; `csc_matrix`/`csc_array`
      for multi-column sparse RHS).
    """
    del use_umfpack  # accepted for scipy.sparse.linalg.spsolve signature compatibility

    b_is_sparse = sp.issparse(b)
    b_is_sparray = isinstance(b, sp.sparray)

    with splu(A, permc_spec=permc_spec, **kwargs) as lu:
        if b_is_sparse:
            b_dense = b.toarray()  # type: ignore[union-attr]
            if b_dense.ndim == 1:
                return lu.solve(b_dense)
            if b_dense.ndim == 2 and b_dense.shape[1] == 1:
                return lu.solve(b_dense[:, 0])
            sol_dense = lu.solve(b_dense)
            return sp.csc_array(sol_dense) if b_is_sparray else sp.csc_matrix(sol_dense)

        b_arr = np.asarray(b)
        if b_arr.ndim == 2 and b_arr.shape[1] == 1:
            return lu.solve(b_arr[:, 0])
        return lu.solve(b_arr)


__all__ = [
    "NativeSuperLU",
    "splu",
    "spsolve",
    "factorized",
]
