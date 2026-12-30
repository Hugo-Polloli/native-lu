"""Low-level ctypes bindings for the `native-lu` C-ABI.

Auto-locates `native_lu.dll` (Windows), `libnative_lu.so` (Linux), or
`libnative_lu.dylib` (macOS) and passes NumPy array pointers directly to Rust
with zero unnecessary copies.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import operator
import os
import sys
import threading
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

# Status / error codes matching include/native_lu.h
NATIVE_LU_OK = 0
NATIVE_LU_ERR_INVALID_ARGS = -1
NATIVE_LU_ERR_SINGULAR = -2
NATIVE_LU_ERR_STRUCTURALLY_SINGULAR = -3
NATIVE_LU_ERR_NUMERIC = -4
NATIVE_LU_ERR_OOM = -5
NATIVE_LU_ERR_NOT_FACTORED = -6
NATIVE_LU_ERR_NOT_SUPPORTED = -7
NATIVE_LU_ERR_PANIC = -99

# Enum maps matching include/native_lu.h
ORDERING_MAP: Dict[Union[str, int], int] = {
    "auto": 0,
    "colamd": 1,
    "amd": 2,
    "amd_aat": 2,
    "mmd_at_plus_a": 2,
    "nd": 3,
    "nested_dissection": 3,
    "metis": 3,
    "natural": 4,
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
}

ORDERING_NAMES: Dict[int, str] = {
    0: "auto",
    1: "colamd",
    2: "amd",
    3: "nd",
    4: "natural",
}

SCALING_MAP: Dict[Union[str, int], int] = {
    "auto": 0,
    "mc64": 1,
    "ruiz": 2,
    "mc64_ruiz": 3,
    "mc64+ruiz": 3,
    "mc64thenruiz": 3,
    "none": 4,
    "off": 4,
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
}

BTF_MAP: Dict[Union[str, int], int] = {
    "auto": 0,
    "force": 1,
    "on": 1,
    "off": 2,
    "none": 2,
    0: 0,
    1: 1,
    2: 2,
}

PRECISION_MAP: Dict[Union[str, int], int] = {
    "fp64": 0,
    "f64": 0,
    "fp32": 1,
    "f32": 1,
    "fp32ir": 1,
    "fp32_ir": 1,
    0: 0,
    1: 1,
}

SIMD_NAMES: Dict[int, str] = {
    0: "scalar",
    1: "avx2",
    2: "avx512",
    3: "neon",
}


class NativeLuStats(dict):
    """Dictionary of solver statistics with attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from exc

    def copy(self) -> "NativeLuStats":
        return NativeLuStats(super().copy())


class NativeLuError(RuntimeError):
    """Base error raised by `native-lu` FFI calls."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        super().__init__(f"[native-lu error {code}] {message}")


class NativeLuInvalidArgsError(NativeLuError, ValueError):
    """Raised when invalid arguments, index bounds, or non-finite inputs are passed."""


if _np is not None:

    class NativeLuSingularError(NativeLuError, _np.linalg.LinAlgError):
        """Raised when the matrix is numerically singular (is both RuntimeError and LinAlgError)."""

else:

    class NativeLuSingularError(NativeLuError):  # type: ignore[no-redef]
        """Raised when the matrix is numerically singular."""


class NativeLuStructurallySingularError(NativeLuSingularError):
    """Raised when bipartite matching detects structural rank deficiency."""


class NativeLuNumericError(NativeLuError):
    """Raised on numerical breakdown or internal solver error."""


class NativeLuOutOfMemoryError(NativeLuError, MemoryError):
    """Raised when a native memory allocation fails."""


class NativeLuNotFactoredError(NativeLuError):
    """Raised when solve or factor extraction is called before factorization."""


class NativeLuNotSupportedError(NativeLuError, NotImplementedError):
    """Raised when an optional capability is not supported by the active backend."""


class NativeLuPanicError(NativeLuError):
    """Raised when a Rust panic was caught at the FFI boundary."""


class NativeLuOptionsC(ctypes.Structure):
    """Exact 64-byte C-ABI layout matching `include/native_lu.h`."""

    _fields_ = [
        ("ordering", ctypes.c_int32),
        ("scaling", ctypes.c_int32),
        ("btf", ctypes.c_int32),
        ("precision", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("ir_max_iters", ctypes.c_int32),
        ("supernode_relax", ctypes.c_int32),
        ("btf_small_block_limit", ctypes.c_int32),
        ("use_gmres_ir", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("pivot_tol", ctypes.c_double),
        ("small_pivot_tol", ctypes.c_double),
        ("ir_tol", ctypes.c_double),
    ]


class NativeLuStatsC(ctypes.Structure):
    """Exact 136-byte C-ABI layout matching `include/native_lu.h`."""

    _fields_ = [
        ("n", ctypes.c_int64),
        ("nnz_a", ctypes.c_int64),
        ("nnz_l", ctypes.c_int64),
        ("nnz_u", ctypes.c_int64),
        ("num_btf_blocks", ctypes.c_int64),
        ("max_btf_block", ctypes.c_int64),
        ("num_singletons", ctypes.c_int64),
        ("num_supernodes", ctypes.c_int64),
        ("delayed_pivots", ctypes.c_int64),
        ("tiny_pivots", ctypes.c_int64),
        ("ir_iters", ctypes.c_int64),
        ("ordering_used", ctypes.c_int64),
        ("analyze_ms", ctypes.c_double),
        ("factor_ms", ctypes.c_double),
        ("solve_ms", ctypes.c_double),
        ("flops_factor", ctypes.c_double),
        ("backward_err", ctypes.c_double),
    ]


_LIB_LOCK = threading.Lock()
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_DLL_DIR_HANDLES: List[Any] = []


def _platform_lib_names() -> List[str]:
    if sys.platform.startswith("win"):
        return ["native_lu.dll"]
    if sys.platform == "darwin":
        return ["libnative_lu.dylib", "native_lu.dylib"]
    return ["libnative_lu.so", "native_lu.so"]


def _is_bare_lib_name(p: Union[str, os.PathLike[str]]) -> bool:
    """Return True if `p` is a bare library name with no directory separator."""
    s = os.fspath(p)
    if not s:
        return False
    if os.sep in s or (os.altsep and os.altsep in s):
        return False
    return not Path(s).is_absolute()


def _default_lib_candidates() -> List[Path]:
    """Return shared-library search candidates in strict precedence order:
    1. Explicit `NATIVE_LU_LIB` environment override
    2. Bundled wheel/package `native_lu/_libs/` (and adjacent package directory)
    3. Developer `target/release/` (and `target/debug/`) fallback
    4. System library search (`ctypes.util.find_library` and bare OS library names)
    """
    names = _platform_lib_names()
    candidates: List[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if _is_bare_lib_name(p):
            key = f"bare:{os.fspath(p)}"
        else:
            try:
                key = str(p.resolve())
            except OSError:
                key = str(p)
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    # 1. Explicit NATIVE_LU_LIB override
    env_path = os.environ.get("NATIVE_LU_LIB")
    if env_path:
        _add(Path(env_path))

    here = Path(__file__).resolve().parent
    # 2. Bundled wheel/package native_lu/_libs/ (and package root)
    for name in names:
        _add(here / "_libs" / name)
        _add(here / name)

    # 3. Developer target/release/ (and target/debug/) fallback
    # python/native_lu/_ffi.py -> repo root is 2 levels up
    dev_roots = [here.parent.parent, here.parent, Path.cwd().resolve()]
    for base in dev_roots:
        for profile in ("release", "debug"):
            for name in names:
                _add(base / "target" / profile / name)

    # 4. System library lookup
    sys_found = ctypes.util.find_library("native_lu")
    if sys_found:
        _add(Path(sys_found))
    for name in names:
        _add(Path(name))

    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_int64_p = ctypes.POINTER(ctypes.c_int64)
    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.native_lu_version.argtypes = []
    lib.native_lu_version.restype = ctypes.c_char_p

    lib.native_lu_last_error.argtypes = []
    lib.native_lu_last_error.restype = ctypes.c_char_p

    lib.native_lu_simd_level.argtypes = []
    lib.native_lu_simd_level.restype = c_int32

    lib.native_lu_default_options.argtypes = [ctypes.POINTER(NativeLuOptionsC)]
    lib.native_lu_default_options.restype = c_int32

    lib.native_lu_analyze.argtypes = [
        c_int32,
        c_int32,
        c_int32_p,
        c_int32_p,
        c_double_p,
        ctypes.POINTER(NativeLuOptionsC),
        ctypes.POINTER(c_void_p),
    ]
    lib.native_lu_analyze.restype = c_int32

    lib.native_lu_analyze_i64.argtypes = [
        c_int64,
        c_int64,
        c_int64_p,
        c_int64_p,
        c_double_p,
        ctypes.POINTER(NativeLuOptionsC),
        ctypes.POINTER(c_void_p),
    ]
    lib.native_lu_analyze_i64.restype = c_int32

    lib.native_lu_factor.argtypes = [c_void_p, c_double_p]
    lib.native_lu_factor.restype = c_int32

    lib.native_lu_refactor.argtypes = [c_void_p, c_double_p]
    lib.native_lu_refactor.restype = c_int32

    lib.native_lu_solve.argtypes = [c_void_p, c_double_p, c_double_p]
    lib.native_lu_solve.restype = c_int32

    lib.native_lu_solve_in_place.argtypes = [c_void_p, c_double_p]
    lib.native_lu_solve_in_place.restype = c_int32

    lib.native_lu_solve_transpose.argtypes = [c_void_p, c_double_p, c_double_p]
    lib.native_lu_solve_transpose.restype = c_int32

    if hasattr(lib, "native_lu_backward"):
        lib.native_lu_backward.argtypes = [
            c_void_p, c_double_p, c_double_p, c_double_p, c_double_p
        ]
        lib.native_lu_backward.restype = c_int32

    lib.native_lu_solve_multi.argtypes = [c_void_p, c_int32, c_double_p, c_double_p]
    lib.native_lu_solve_multi.restype = c_int32

    lib.native_lu_extract_lu_dims.argtypes = [
        c_void_p,
        c_int64_p,
        c_int64_p,
        c_int64_p,
    ]
    lib.native_lu_extract_lu_dims.restype = c_int32

    lib.native_lu_extract_lu_csc.argtypes = [
        c_void_p,
        c_int64_p,
        c_int64_p,
        c_double_p,
        c_int64_p,
        c_int64_p,
        c_double_p,
    ]
    lib.native_lu_extract_lu_csc.restype = c_int32

    lib.native_lu_stats.argtypes = [c_void_p, ctypes.POINTER(NativeLuStatsC)]
    lib.native_lu_stats.restype = c_int32

    for name in ("native_lu_factor_precision", "native_lu_z_factor_precision"):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [c_void_p, ctypes.POINTER(c_int32)]
            fn.restype = c_int32

    lib.native_lu_free.argtypes = [c_void_p]
    lib.native_lu_free.restype = None

    # ctypes pointers describe the underlying interleaved double storage.
    if hasattr(lib, "native_lu_z_analyze"):
        for suffix in ("analyze", "analyze_i64", "factor", "refactor", "solve",
                       "solve_in_place", "solve_transpose", "extract_lu_dims",
                       "extract_lu_csc", "stats", "free"):
            real = getattr(lib, "native_lu_" + suffix)
            z = getattr(lib, "native_lu_z_" + suffix)
            z.argtypes, z.restype = real.argtypes, real.restype
        lib.native_lu_z_solve_adjoint.argtypes = lib.native_lu_solve.argtypes
        lib.native_lu_z_solve_adjoint.restype = c_int32
        lib.native_lu_z_solve_multi.argtypes = [
            c_void_p, c_int32, c_int32, c_double_p, c_double_p
        ]
        lib.native_lu_z_solve_multi.restype = c_int32
        if hasattr(lib, "native_lu_z_backward"):
            lib.native_lu_z_backward.argtypes = [
                c_void_p, c_double_p, c_double_p, c_double_p, c_double_p
            ]
            lib.native_lu_z_backward.restype = c_int32

    return lib


def _open_cdll(path: Path) -> ctypes.CDLL:
    if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        parent = str(path.resolve().parent)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(parent))
        except OSError:
            pass
    return _configure_signatures(ctypes.CDLL(str(path)))


def load_library(
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> ctypes.CDLL:
    """Load and cache the `native_lu` shared library (thread-safe)."""
    with _LIB_LOCK:
        if lib_path is not None:
            if _is_bare_lib_name(lib_path):
                key = os.fspath(lib_path)
                cached = _LIB_CACHE.get(key)
                if cached is not None:
                    return cached
                try:
                    lib = _configure_signatures(ctypes.CDLL(key))
                except OSError as exc:
                    raise FileNotFoundError(
                        f"native-lu shared library not found via system search: {key}"
                    ) from exc
                _LIB_CACHE[key] = lib
                return lib

            resolved = Path(lib_path).resolve()
            key = str(resolved)
            cached = _LIB_CACHE.get(key)
            if cached is not None:
                return cached
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"native-lu shared library not found at {resolved}"
                )
            lib = _open_cdll(resolved)
            _LIB_CACHE[key] = lib
            return lib

        cached_default = _LIB_CACHE.get("__default__")
        if cached_default is not None:
            return cached_default

        tried: List[str] = []
        for candidate in _default_lib_candidates():
            tried.append(str(candidate))
            if _is_bare_lib_name(candidate):
                key = os.fspath(candidate)
                lib = _LIB_CACHE.get(key)
                if lib is None:
                    try:
                        lib = _configure_signatures(ctypes.CDLL(key))
                    except OSError:
                        continue
                    _LIB_CACHE[key] = lib
                _LIB_CACHE["__default__"] = lib
                return lib
            if candidate.is_file():
                resolved = candidate.resolve()
                key = str(resolved)
                lib = _LIB_CACHE.get(key)
                if lib is None:
                    lib = _open_cdll(resolved)
                    _LIB_CACHE[key] = lib
                _LIB_CACHE["__default__"] = lib
                return lib

        raise FileNotFoundError(
            "Could not locate native-lu shared library. Set NATIVE_LU_LIB or build "
            "with `cargo build --release --lib`. Tried: " + ", ".join(tried)
        )


def _get_last_error(lib: Optional[ctypes.CDLL]) -> str:
    if lib is None:
        return ""
    raw = lib.native_lu_last_error()
    if not raw:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def loaded_library_path(
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> Path:
    """Return the resolved filesystem path of the loaded `native_lu` shared library."""
    lib = load_library(lib_path)
    raw = Path(lib._name)
    return raw if _is_bare_lib_name(raw) else raw.resolve()


def version(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Return the native-lu library version string."""
    lib = load_library(lib_path)
    raw = lib.native_lu_version()
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


def simd_level(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Return runtime CPU SIMD tier ('scalar', 'avx2', 'avx512', or 'neon')."""
    lib = load_library(lib_path)
    return SIMD_NAMES.get(int(lib.native_lu_simd_level()), "scalar")


def last_error(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Return thread-local diagnostic message from the last failed C-ABI call."""
    return _get_last_error(load_library(lib_path))


def check_status(
    code: int, op: str, lib: Optional[ctypes.CDLL] = None
) -> None:
    """Raise a typed `NativeLuError` subclass if `code != NATIVE_LU_OK`."""
    if code == NATIVE_LU_OK:
        return
    detail = _get_last_error(lib)
    suffix = f" ({detail})" if detail else ""
    if code == NATIVE_LU_ERR_INVALID_ARGS:
        raise NativeLuInvalidArgsError(
            code, f"{op}: invalid arguments or non-finite input{suffix}"
        )
    if code == NATIVE_LU_ERR_SINGULAR:
        raise NativeLuSingularError(code, f"{op}: matrix is singular{suffix}")
    if code == NATIVE_LU_ERR_STRUCTURALLY_SINGULAR:
        raise NativeLuStructurallySingularError(
            code, f"{op}: matrix is structurally singular{suffix}"
        )
    if code == NATIVE_LU_ERR_NUMERIC:
        raise NativeLuNumericError(code, f"{op}: numerical failure{suffix}")
    if code == NATIVE_LU_ERR_OOM:
        raise NativeLuOutOfMemoryError(code, f"{op}: out of memory{suffix}")
    if code == NATIVE_LU_ERR_NOT_FACTORED:
        raise NativeLuNotFactoredError(code, f"{op}: solver not factored{suffix}")
    if code == NATIVE_LU_ERR_NOT_SUPPORTED:
        raise NativeLuNotSupportedError(code, f"{op}: operation not supported{suffix}")
    if code == NATIVE_LU_ERR_PANIC:
        raise NativeLuPanicError(
            code, f"{op}: internal Rust panic caught at FFI boundary{suffix}"
        )
    raise NativeLuError(code, f"{op}: unknown error code{suffix}")


def _option_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} requires an integer")
    result = operator.index(value)
    if not -(1 << 31) <= result < (1 << 31):
        raise ValueError(f"{name} exceeds the signed 32-bit ABI range")
    return result


def build_c_options(
    lib: ctypes.CDLL,
    *,
    ordering: Optional[Union[str, int]] = None,
    scaling: Optional[Union[str, int]] = None,
    btf: Optional[Union[str, int]] = None,
    precision: Optional[Union[str, int]] = None,
    num_threads: Optional[int] = None,
    ir_max_iters: Optional[int] = None,
    supernode_relax: Optional[int] = None,
    btf_small_block_limit: Optional[int] = None,
    use_gmres_ir: Optional[bool] = None,
    pivot_tol: Optional[float] = None,
    small_pivot_tol: Optional[float] = None,
    ir_tol: Optional[float] = None,
) -> NativeLuOptionsC:
    """Populate a `NativeLuOptionsC` struct from native defaults plus overrides."""
    opts = NativeLuOptionsC()
    check_status(
        lib.native_lu_default_options(ctypes.byref(opts)),
        "native_lu_default_options",
        lib,
    )

    if ordering is not None:
        key = ordering.strip().lower() if isinstance(ordering, str) else _option_int("ordering", ordering)
        if key not in ORDERING_MAP:
            raise ValueError(f"Unknown ordering strategy: {ordering!r}")
        opts.ordering = ORDERING_MAP[key]

    if scaling is not None:
        key = scaling.strip().lower() if isinstance(scaling, str) else _option_int("scaling", scaling)
        if key not in SCALING_MAP:
            raise ValueError(f"Unknown scaling mode: {scaling!r}")
        opts.scaling = SCALING_MAP[key]

    if btf is not None:
        if isinstance(btf, bool):
            opts.btf = 1 if btf else 2
        else:
            key = btf.strip().lower() if isinstance(btf, str) else _option_int("btf", btf)
            if key not in BTF_MAP:
                raise ValueError(f"Unknown BTF mode: {btf!r}")
            opts.btf = BTF_MAP[key]

    if precision is not None:
        key = precision.strip().lower() if isinstance(precision, str) else _option_int("precision", precision)
        if key not in PRECISION_MAP:
            raise ValueError(f"Unknown precision mode: {precision!r}")
        opts.precision = PRECISION_MAP[key]

    if num_threads is not None:
        opts.num_threads = _option_int("num_threads", num_threads)
    if ir_max_iters is not None:
        opts.ir_max_iters = _option_int("ir_max_iters", ir_max_iters)
    if supernode_relax is not None:
        opts.supernode_relax = _option_int("supernode_relax", supernode_relax)
    if btf_small_block_limit is not None:
        opts.btf_small_block_limit = _option_int("btf_small_block_limit", btf_small_block_limit)
    if use_gmres_ir is not None:
        opts.use_gmres_ir = 1 if use_gmres_ir else 0
    if pivot_tol is not None:
        opts.pivot_tol = float(pivot_tol)
    if small_pivot_tol is not None:
        opts.small_pivot_tol = float(small_pivot_tol)
    if ir_tol is not None:
        opts.ir_tol = float(ir_tol)

    return opts


def stats_c_to_dict(s: NativeLuStatsC) -> NativeLuStats:
    return NativeLuStats(
        {
            "n": int(s.n),
            "nnz_a": int(s.nnz_a),
            "nnz_l": int(s.nnz_l),
            "nnz_u": int(s.nnz_u),
            "num_btf_blocks": int(s.num_btf_blocks),
            "max_btf_block": int(s.max_btf_block),
            "num_singletons": int(s.num_singletons),
            "num_supernodes": int(s.num_supernodes),
            "delayed_pivots": int(s.delayed_pivots),
            "tiny_pivots": int(s.tiny_pivots),
            "ir_iters": int(s.ir_iters),
            "ordering_used": ORDERING_NAMES.get(int(s.ordering_used), "auto"),
            "analyze_ms": float(s.analyze_ms),
            "factor_ms": float(s.factor_ms),
            "solve_ms": float(s.solve_ms),
            "flops_factor": float(s.flops_factor),
            "backward_err": float(s.backward_err),
        }
    )


def as_float64_ptr(seq: Any) -> Tuple[Any, ctypes.POINTER(ctypes.c_double), int]:
    """Return `(keepalive_ref, double*, len)` without copying aligned contiguous float64 arrays."""
    if _np is not None:
        arr = _np.require(seq, dtype=_np.float64, requirements=["C", "A"])
        if arr.ndim != 1:
            arr = arr.ravel()
        ptr = (
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if arr.size > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        return arr, ptr, int(arr.size)
    vals = [float(v) for v in seq]
    n = len(vals)
    buf = (ctypes.c_double * n)(*vals)
    ptr = (
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
        if n > 0
        else ctypes.POINTER(ctypes.c_double)()
    )
    return buf, ptr, n


def _signed_index(value: Any) -> int:
    message = "CSC indices must be integers representable in signed 64 bits"
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if value != index or not -(1 << 63) <= index < 1 << 63:
        raise ValueError(message)
    return index


def _index_array(values: Any) -> Any:
    arr = _np.asarray(values)
    if arr.dtype.kind == "c":
        raise ValueError("CSC indices cannot be complex")
    if arr.size and arr.dtype.kind not in "biu":
        # Preserve integral Python sequences while rejecting fractional offsets.
        return _np.fromiter((_signed_index(x) for x in arr.flat), dtype=_np.int64, count=arr.size)
    if arr.size and arr.dtype.kind == "u" and arr.itemsize == 8 and int(arr.max()) >= 1 << 63:
        raise ValueError("CSC index exceeds the signed 64-bit range")
    return arr


def as_index_ptrs(
    col_ptr: Any, row_idx: Any
) -> Tuple[bool, Any, Any, Any, Any, int, int]:
    """Return `(use_i64, cp_keep, cp_ptr, ri_keep, ri_ptr, cp_len, ri_len)`.

    Preserves aligned contiguous signed 32-bit and 64-bit arrays when
    possible. Unsigned 32-bit and 64-bit arrays use the wider entry point.
    """
    if _np is not None:
        cp_arr = _index_array(col_ptr)
        ri_arr = _index_array(row_idx)
        use_i64 = (
            cp_arr.itemsize > 4 or ri_arr.itemsize > 4
            or (cp_arr.dtype.kind == "u" and cp_arr.itemsize == 4)
            or (ri_arr.dtype.kind == "u" and ri_arr.itemsize == 4)
            or cp_arr.size > 2_147_483_647 or ri_arr.size > 2_147_483_647
        )
        if use_i64:
            cp_c = _np.require(cp_arr, dtype=_np.int64, requirements=["C", "A"]).ravel()
            ri_c = _np.require(ri_arr, dtype=_np.int64, requirements=["C", "A"]).ravel()
            cp_p = cp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            ri_p = (
                ri_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                if ri_c.size > 0
                else ctypes.POINTER(ctypes.c_int64)()
            )
            return True, cp_c, cp_p, ri_c, ri_p, int(cp_c.size), int(ri_c.size)

        cp_c = _np.require(cp_arr, dtype=_np.int32, requirements=["C", "A"]).ravel()
        ri_c = _np.require(ri_arr, dtype=_np.int32, requirements=["C", "A"]).ravel()
        cp_p = cp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        ri_p = (
            ri_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if ri_c.size > 0
            else ctypes.POINTER(ctypes.c_int32)()
        )
        return False, cp_c, cp_p, ri_c, ri_p, int(cp_c.size), int(ri_c.size)

    cp_list = [_signed_index(v) for v in col_ptr]
    ri_list = [_signed_index(v) for v in row_idx]
    wide = any(
        len(seq) > 2_147_483_647 or any(v < -(1 << 31) or v >= 1 << 31 for v in seq)
        for seq in (cp_list, ri_list)
    )
    index_type = ctypes.c_int64 if wide else ctypes.c_int32
    pointer = ctypes.POINTER(index_type)
    cp_buf = (index_type * len(cp_list))(*cp_list)
    ri_buf = (index_type * len(ri_list))(*ri_list)
    cp_p = ctypes.cast(cp_buf, pointer)
    ri_p = ctypes.cast(ri_buf, pointer) if ri_list else pointer()
    return wide, cp_buf, cp_p, ri_buf, ri_p, len(cp_list), len(ri_list)


class _HandleOwner:
    """A native solver has one Python owner and one operation in flight."""

    def __init__(self) -> None:
        if hasattr(self, "_operation_lock"):
            raise RuntimeError("native solver instances cannot be reinitialized in place")
        self._operation_lock = threading.RLock()
        self._in_call = False

    def __copy__(self) -> Any:
        raise TypeError("native solver handles cannot be copied")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("native solver handles cannot be copied")

    def __reduce_ex__(self, protocol: int) -> Any:
        raise TypeError("native solver handles cannot be pickled")


def _serialized(method: Any) -> Any:
    # ctypes releases the GIL. Keep each complete operation (including a
    # dimensions query followed by extraction) exclusive with free or swap.
    # An RLock lets us *reject* recursive use from e.g. __array__ callbacks
    # instead of deadlocking or allowing the callback to free the handle.
    @wraps(method)
    def guarded(self: _HandleOwner, *args: Any, **kwargs: Any) -> Any:
        with self._operation_lock:
            if self._in_call:
                raise RuntimeError("reentrant use of the same solver")
            self._in_call = True
            try:
                return method(self, *args, **kwargs)
            finally:
                self._in_call = False

    return guarded


class NativeLuSolver(_HandleOwner):
    """Own a native solver. Operations on one instance are serialized."""

    def __init__(
        self,
        *,
        ordering: Optional[Union[str, int]] = None,
        scaling: Optional[Union[str, int]] = None,
        btf: Optional[Union[str, int]] = None,
        precision: Optional[Union[str, int]] = None,
        num_threads: Optional[int] = None,
        ir_max_iters: Optional[int] = None,
        supernode_relax: Optional[int] = None,
        btf_small_block_limit: Optional[int] = None,
        use_gmres_ir: Optional[bool] = None,
        pivot_tol: Optional[float] = None,
        small_pivot_tol: Optional[float] = None,
        ir_tol: Optional[float] = None,
        lib_path: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        super().__init__()
        self._is_complex = False
        self._handle: Optional[ctypes.c_void_p] = None
        self._n: int = 0
        self._nnz: int = 0
        self._lib = load_library(lib_path)
        self._opts = build_c_options(
            self._lib,
            ordering=ordering,
            scaling=scaling,
            btf=btf,
            precision=precision,
            num_threads=num_threads,
            ir_max_iters=ir_max_iters,
            supernode_relax=supernode_relax,
            btf_small_block_limit=btf_small_block_limit,
            use_gmres_ir=use_gmres_ir,
            pivot_tol=pivot_tol,
            small_pivot_tol=small_pivot_tol,
            ir_tol=ir_tol,
        )

    @property
    def is_complex(self) -> bool:
        """Whether the current handle uses the complex native ABI."""
        return self._is_complex

    @property
    def closed(self) -> bool:
        handle = self._handle
        return handle is None or not bool(handle.value)

    @property
    def n(self) -> int:
        return self._n

    @property
    def nnz(self) -> int:
        return self._nnz

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise RuntimeError("NativeLuSolver has no active handle (not analyzed or closed)")
        return self._handle

    @_serialized
    def close(self) -> None:
        """Release the underlying native handle (idempotent)."""
        self._close()

    def _close(self) -> None:
        if self._handle is not None and self._handle.value:
            h = self._handle
            self._handle = None
            self._fn("free")(h)

    def __enter__(self) -> "NativeLuSolver":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _fn(self, name: str, complex_mode: Optional[bool] = None) -> Any:
        z = self.is_complex if complex_mode is None else complex_mode
        if z and not hasattr(self._lib, "native_lu_z_analyze"):
            raise NativeLuNotSupportedError(-7, "complex LU requires native-lu >= 1.3")
        return getattr(self._lib, ("native_lu_z_" if z else "native_lu_") + name)

    @property
    def dtype(self) -> Any:
        return _np.complex128 if self.is_complex else _np.float64

    def _values(self, values: Any, z: bool) -> Any:
        if _np is not None:
            values = _np.asarray(values)
        if not z:
            if _np is not None and _np.iscomplexobj(values):
                raise TypeError("complex values require complex analysis")
            return as_float64_ptr(values)
        buf = _np.require(values, dtype=_np.complex128, requirements=["C", "A"]).ravel()
        ptr = (buf.view(_np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
               if buf.size else ctypes.POINTER(ctypes.c_double)())
        return buf, ptr, buf.size

    def analyze(self, n: int, col_ptr: Any, row_idx: Any,
                values: Optional[Any] = None) -> NativeLuStats:
        return self._analyze(n, col_ptr, row_idx, values, False)

    def analyze_and_factor(self, n: int, col_ptr: Any, row_idx: Any,
                           values: Any) -> NativeLuStats:
        """Swap the handle only after both analysis and factorization succeed."""
        return self._analyze(n, col_ptr, row_idx, values, True)

    @_serialized
    def _analyze(self, n: int, col_ptr: Any, row_idx: Any, values: Any,
                 factor: bool) -> NativeLuStats:
        n = operator.index(n)
        wide, _cp, cp, _ri, ri, count, nnz = as_index_ptrs(col_ptr, row_idx)
        if count != n + 1:
            raise ValueError(f"col_ptr length {count} != n + 1 ({n + 1})")
        if values is not None and _np is not None:
            values = _np.asarray(values)
        z = bool(_np is not None and _np.iscomplexobj(values))
        ptr = None
        if values is not None:
            _buf, ptr, size = self._values(values, z)
            if size != nnz:
                raise ValueError(f"values length {size} != row_idx length {nnz}")
        handle = ctypes.c_void_p()
        name = "analyze_i64" if wide else "analyze"
        try:
            rc = self._fn(name, z)(n, nnz, cp, ri, ptr, ctypes.byref(self._opts), ctypes.byref(handle))
            check_status(rc, name, self._lib)
            if factor:
                check_status(self._fn("factor", z)(handle, ptr), "factor", self._lib)
            self._close()
            # Publish the pointer last. An interruption must never leave a live
            # handle paired with the previous ABI or buffer lengths.
            self._is_complex, self._n, self._nnz = z, n, nnz
            self._handle = handle
        except BaseException:
            if handle.value and self._handle is not handle:
                self._fn("free", z)(handle)
            raise
        return self._stats()

    @_serialized
    def factor(self, values: Any) -> NativeLuStats:
        """Perform full numerical LU factorization with pivoting."""
        h = self._require_handle()
        _v_k, v_ptr, v_len = self._values(values, self.is_complex)
        if v_len != self._nnz:
            raise ValueError(f"values length {v_len} != analyzed nnz ({self._nnz})")
        check_status(self._fn("factor")(h, v_ptr), "native_lu_factor", self._lib)
        return self._stats()

    @_serialized
    def refactor(self, values: Any) -> NativeLuStats:
        """Numerical refactorization reusing the symbolic plan."""
        h = self._require_handle()
        _v_k, v_ptr, v_len = self._values(values, self.is_complex)
        if v_len != self._nnz:
            raise ValueError(f"values length {v_len} != analyzed nnz ({self._nnz})")
        check_status(
            self._fn("refactor")(h, v_ptr), "native_lu_refactor", self._lib
        )
        return self._stats()

    @_serialized
    def solve_vec_into(
        self, rhs: Any, out: Any, *, transpose: bool = False, adjoint: bool = False
    ) -> None:
        """Solve directly into a contiguous output of the factor dtype."""
        self._solve_vec_into(rhs, out, transpose=transpose, adjoint=adjoint)

    def _solve_vec_into(
        self, rhs: Any, out: Any, *, transpose: bool = False, adjoint: bool = False
    ) -> None:
        if _np is None:
            raise RuntimeError("solve_vec_into requires NumPy")
        h = self._require_handle()
        if not isinstance(out, _np.ndarray):
            raise TypeError("out must be a NumPy array")
        out = _np.asarray(out)
        rhs = _np.asarray(rhs)
        if not self.is_complex and _np.iscomplexobj(rhs):
            raise TypeError("complex RHS needs a complex output")
        if rhs.size != self._n:
            raise ValueError(f"rhs length {rhs.size} != matrix dimension {self._n}")
        rhs_arr = _np.require(rhs, dtype=self.dtype, requirements=["A", "C"]).ravel()
        if out.size != self._n:
            raise ValueError(f"out length {out.size} != matrix dimension {self._n}")
        if out.dtype != self.dtype or not (out.flags.c_contiguous and out.flags.writeable and out.flags.aligned):
            raise ValueError("out must be a writable aligned C-contiguous array of the solver dtype")
        rhs_ptr = rhs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if adjoint and self.is_complex:
            rc = self._fn("solve_adjoint")(h, rhs_ptr, out_ptr)
            check_status(rc, "native_lu_z_solve_adjoint", self._lib)
        elif transpose or adjoint:
            rc = self._fn("solve_transpose")(h, rhs_ptr, out_ptr)
            check_status(rc, "native_lu_solve_transpose", self._lib)
        else:
            rc = self._fn("solve")(h, rhs_ptr, out_ptr)
            check_status(rc, "native_lu_solve", self._lib)

    @_serialized
    def solve_multi_into(self, rhs_f: Any, out_f: Any, *, trans: int = 0) -> None:
        """Solve into an aligned Fortran-ordered array of the factor dtype."""
        self._solve_multi_into(rhs_f, out_f, trans=trans)

    def _solve_multi_into(
        self, rhs_f: Any, out_f: Any, *, trans: int, private: bool = False
    ) -> None:
        if _np is None:
            raise RuntimeError("solve_multi_into requires NumPy")
        h = self._require_handle()
        if not isinstance(rhs_f, _np.ndarray) or not isinstance(out_f, _np.ndarray):
            raise TypeError("rhs_f and out_f must be NumPy arrays")
        rhs_f, out_f = _np.asarray(rhs_f), _np.asarray(out_f)
        trans = operator.index(trans)
        if trans not in (0, 1, 2):
            raise ValueError("trans must be 0, 1 or 2")
        if rhs_f.ndim != 2 or out_f.ndim != 2:
            raise ValueError("rhs_f and out_f must be 2-D arrays")
        n, nrhs = rhs_f.shape
        if nrhs > 2_147_483_647:
            raise ValueError("nrhs exceeds the signed 32-bit ABI limit")
        if n != self._n or out_f.shape != (n, nrhs):
            raise ValueError(
                f"shape mismatch: rhs={rhs_f.shape}, out={out_f.shape}, n={self._n}"
            )
        if not (
            rhs_f.dtype == self.dtype
            and out_f.dtype == self.dtype
            and rhs_f.flags.f_contiguous
            and out_f.flags.f_contiguous and out_f.flags.writeable
            and rhs_f.flags.aligned and out_f.flags.aligned
        ):
            raise ValueError("rhs_f and out_f must be aligned Fortran arrays of the solver dtype with writable output")
        # An empty batch must still check that the handle is factored.
        b_ptr = rhs_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrhs else None
        x_ptr = out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrhs else None
        if self.is_complex:
            rc = self._fn("solve_multi")(h, nrhs, trans, b_ptr, x_ptr)
        elif trans and nrhs:
            # The real ABI has a single-column transpose call. Stage a public
            # batch so shifted overlap is safe and failure leaves output intact.
            dest = out_f if private or nrhs == 1 else _np.empty_like(out_f, order="F")
            for j in range(nrhs):
                self._solve_vec_into(rhs_f[:, j], dest[:, j], transpose=True)
            if dest is not out_f:
                out_f[...] = dest
            return
        else:
            rc = self._fn("solve_multi")(h, nrhs, b_ptr, x_ptr)
        check_status(rc, "native_lu_solve_multi", self._lib)

    @_serialized
    def solve(self, rhs: Any, *, transpose: bool = False, adjoint: bool = False) -> Any:
        """Solve the normal, transpose or adjoint system for one or more RHS."""
        return self._solve(rhs, transpose=transpose, adjoint=adjoint)

    def _solve(self, rhs: Any, *, transpose: bool = False, adjoint: bool = False) -> Any:
        h = self._require_handle()
        if _np is not None:
            raw = _np.asarray(rhs)
            if raw.ndim not in (1, 2):
                raise ValueError(f"rhs must be 1-D or 2-D, got shape {raw.shape}")
            if raw.shape[0] != self._n:
                raise ValueError(f"rhs shape {raw.shape} incompatible with matrix dimension {self._n}")
            if raw.ndim == 2 and raw.shape[1] > 2_147_483_647:
                raise ValueError("nrhs exceeds the signed 32-bit ABI limit")
            if not self.is_complex and _np.iscomplexobj(raw):
                return self._solve(raw.real, transpose=transpose or adjoint) + 1j * self._solve(
                    raw.imag, transpose=transpose or adjoint)
            if raw.ndim == 1:
                out = _np.empty(self._n, dtype=self.dtype)
                self._solve_vec_into(raw, out, transpose=transpose, adjoint=adjoint)
                return out
            b_f = _np.require(raw, dtype=self.dtype, requirements=["F", "A"])
            out_f = _np.empty(raw.shape, dtype=self.dtype, order="F")
            self._solve_multi_into(b_f, out_f, trans=2 if adjoint else int(transpose), private=True)
            return out_f

        # Pure-Python fallback for 1-D sequences
        _b_k, b_ptr, n = as_float64_ptr(rhs)
        if n != self._n:
            raise ValueError(f"rhs length {n} != matrix dimension {self._n}")
        sol_buf = (ctypes.c_double * n)()
        sol_ptr = ctypes.cast(sol_buf, ctypes.POINTER(ctypes.c_double))
        if transpose or adjoint:
            rc = self._fn("solve_transpose")(h, b_ptr, sol_ptr)
            check_status(rc, "native_lu_solve_transpose", self._lib)
        else:
            rc = self._fn("solve")(h, b_ptr, sol_ptr)
            check_status(rc, "native_lu_solve", self._lib)
        return [float(sol_buf[i]) for i in range(n)]

    @_serialized
    def backward(self, x: Any, grad_x: Any) -> Tuple[Any, Any]:
        """Reverse-mode differentiation of `A x = b` reusing the cached LU factorization.

        Returns `(grad_a_vals, grad_b)` on the analyzed CSC sparsity pattern.
        For complex handles, uses the Euclidean / PyTorch Wirtinger convention
        (`grad_z = dL/d(Re z) + i * dL/d(Im z)`): solves `A^H w = grad_x`,
        `grad_b = w`, `grad_a_vals[p] = -w[row(p)] * conj(x[col(p)])`.
        """
        h = self._require_handle()
        fn = self._fn("backward")
        n = self._n
        nnz = self._nnz
        if _np is not None:
            _x_k, x_ptr, x_len = self._values(x, self.is_complex)
            _gx_k, gx_ptr, gx_len = self._values(grad_x, self.is_complex)
            if x_len != n or gx_len != n:
                raise ValueError(
                    f"x ({x_len}) and grad_x ({gx_len}) lengths must match matrix dimension {n}"
                )
            grad_a = _np.empty(nnz, dtype=self.dtype)
            grad_b = _np.empty(n, dtype=self.dtype)
            ga_ptr = (
                grad_a.view(_np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if nnz > 0
                else ctypes.POINTER(ctypes.c_double)()
            )
            gb_ptr = (
                grad_b.view(_np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if n > 0
                else ctypes.POINTER(ctypes.c_double)()
            )
            check_status(fn(h, x_ptr, gx_ptr, ga_ptr, gb_ptr), "native_lu_backward", self._lib)
            return grad_a, grad_b

        if self.is_complex:
            raise RuntimeError("complex backward requires NumPy")
        _x_k, x_ptr, x_len = as_float64_ptr(x)
        _gx_k, gx_ptr, gx_len = as_float64_ptr(grad_x)
        if x_len != n or gx_len != n:
            raise ValueError(
                f"x ({x_len}) and grad_x ({gx_len}) lengths must match matrix dimension {n}"
            )
        ga_buf = (ctypes.c_double * nnz)()
        gb_buf = (ctypes.c_double * n)()
        ga_ptr = (
            ctypes.cast(ga_buf, ctypes.POINTER(ctypes.c_double))
            if nnz > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        gb_ptr = (
            ctypes.cast(gb_buf, ctypes.POINTER(ctypes.c_double))
            if n > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        check_status(fn(h, x_ptr, gx_ptr, ga_ptr, gb_ptr), "native_lu_backward", self._lib)
        return [float(ga_buf[i]) for i in range(nnz)], [float(gb_buf[i]) for i in range(n)]

    @_serialized
    def extract_lu_csc(self) -> Tuple[Any, Any, Any, Any, Any, Any, int]:
        """Extract explicit `(l_cp, l_ri, l_val, u_cp, u_ri, u_val, n)` NumPy CSC arrays."""
        if _np is None:
            raise RuntimeError("extract_lu_csc requires NumPy")
        h = self._require_handle()
        c_n = ctypes.c_int64()
        c_nnz_l = ctypes.c_int64()
        c_nnz_u = ctypes.c_int64()
        rc = self._fn("extract_lu_dims")(
            h, ctypes.byref(c_n), ctypes.byref(c_nnz_l), ctypes.byref(c_nnz_u)
        )
        check_status(rc, "native_lu_extract_lu_dims", self._lib)

        n = int(c_n.value)
        nnz_l = int(c_nnz_l.value)
        nnz_u = int(c_nnz_u.value)

        l_cp = _np.empty(n + 1, dtype=_np.int64)
        l_ri = _np.empty(nnz_l, dtype=_np.int64)
        l_val = _np.empty(nnz_l, dtype=self.dtype)
        u_cp = _np.empty(n + 1, dtype=_np.int64)
        u_ri = _np.empty(nnz_u, dtype=_np.int64)
        u_val = _np.empty(nnz_u, dtype=self.dtype)

        rc = self._fn("extract_lu_csc")(
            h,
            l_cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            l_ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            if nnz_l > 0
            else ctypes.POINTER(ctypes.c_int64)(),
            l_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if nnz_l > 0
            else ctypes.POINTER(ctypes.c_double)(),
            u_cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            u_ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            if nnz_u > 0
            else ctypes.POINTER(ctypes.c_int64)(),
            u_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if nnz_u > 0
            else ctypes.POINTER(ctypes.c_double)(),
        )
        check_status(rc, "native_lu_extract_lu_csc", self._lib)
        return l_cp, l_ri, l_val, u_cp, u_ri, u_val, n

    @_serialized
    def stats(self) -> NativeLuStats:
        """Return latest solver statistics as a `NativeLuStats` dict."""
        return self._stats()

    def _stats(self) -> NativeLuStats:
        h = self._require_handle()
        st = NativeLuStatsC()
        check_status(
            self._fn("stats")(h, ctypes.byref(st)),
            "native_lu_stats",
            self._lib,
        )
        stats = stats_c_to_dict(st)
        name = "native_lu_z_factor_precision" if self.is_complex else "native_lu_factor_precision"
        precision = getattr(self._lib, name, None)
        if precision is not None:
            code = ctypes.c_int32()
            check_status(precision(h, ctypes.byref(code)), name, self._lib)
            stats["precision_used"] = {
                -1: None, 0: "fp64", 1: "fp32", 2: "fp64_fallback"
            }[code.value]
        return stats


__all__ = [
    "NATIVE_LU_OK",
    "NATIVE_LU_ERR_INVALID_ARGS",
    "NATIVE_LU_ERR_SINGULAR",
    "NATIVE_LU_ERR_STRUCTURALLY_SINGULAR",
    "NATIVE_LU_ERR_NUMERIC",
    "NATIVE_LU_ERR_OOM",
    "NATIVE_LU_ERR_NOT_FACTORED",
    "NATIVE_LU_ERR_NOT_SUPPORTED",
    "NATIVE_LU_ERR_PANIC",
    "ORDERING_MAP",
    "SCALING_MAP",
    "BTF_MAP",
    "PRECISION_MAP",
    "NativeLuOptionsC",
    "NativeLuStatsC",
    "NativeLuStats",
    "NativeLuError",
    "NativeLuInvalidArgsError",
    "NativeLuSingularError",
    "NativeLuStructurallySingularError",
    "NativeLuNumericError",
    "NativeLuOutOfMemoryError",
    "NativeLuNotFactoredError",
    "NativeLuNotSupportedError",
    "NativeLuPanicError",
    "NativeLuSolver",
    "load_library",
    "loaded_library_path",
    "version",
    "simd_level",
    "last_error",
]
