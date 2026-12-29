"""`native-lu`: Pure-Rust, AVX-512 + multi-threaded general unsymmetric sparse LU solver."""

__version__ = "1.3.0a1"

from ._ffi import (
    NATIVE_LU_ERR_INVALID_ARGS,
    NATIVE_LU_ERR_NOT_FACTORED,
    NATIVE_LU_ERR_NOT_SUPPORTED,
    NATIVE_LU_ERR_NUMERIC,
    NATIVE_LU_ERR_OOM,
    NATIVE_LU_ERR_PANIC,
    NATIVE_LU_ERR_SINGULAR,
    NATIVE_LU_ERR_STRUCTURALLY_SINGULAR,
    NATIVE_LU_OK,
    NativeLuError,
    NativeLuInvalidArgsError,
    NativeLuNotFactoredError,
    NativeLuNotSupportedError,
    NativeLuNumericError,
    NativeLuOptionsC,
    NativeLuOutOfMemoryError,
    NativeLuPanicError,
    NativeLuSingularError,
    NativeLuSolver,
    NativeLuStats,
    NativeLuStatsC,
    NativeLuStructurallySingularError,
    last_error,
    load_library,
    loaded_library_path,
    simd_level,
    version,
)
try:
    from .scipy_dropin import NativeSuperLU, factorized, splu, spsolve
except ImportError:  # pragma: no cover (stdlib-only ctypes mode without numpy/scipy)
    NativeSuperLU = None  # type: ignore[assignment,misc]
    factorized = None  # type: ignore[assignment]
    splu = None  # type: ignore[assignment]
    spsolve = None  # type: ignore[assignment]

__all__ = [
    "__version__",
    "splu",
    "spsolve",
    "factorized",
    "NativeSuperLU",
    "NativeLuSolver",
    "NativeLuStats",
    "NativeLuOptionsC",
    "NativeLuStatsC",
    "NativeLuError",
    "NativeLuInvalidArgsError",
    "NativeLuSingularError",
    "NativeLuStructurallySingularError",
    "NativeLuNumericError",
    "NativeLuOutOfMemoryError",
    "NativeLuNotFactoredError",
    "NativeLuNotSupportedError",
    "NativeLuPanicError",
    "NATIVE_LU_OK",
    "NATIVE_LU_ERR_INVALID_ARGS",
    "NATIVE_LU_ERR_SINGULAR",
    "NATIVE_LU_ERR_STRUCTURALLY_SINGULAR",
    "NATIVE_LU_ERR_NUMERIC",
    "NATIVE_LU_ERR_OOM",
    "NATIVE_LU_ERR_NOT_FACTORED",
    "NATIVE_LU_ERR_NOT_SUPPORTED",
    "NATIVE_LU_ERR_PANIC",
    "load_library",
    "loaded_library_path",
    "version",
    "simd_level",
    "last_error",
]
