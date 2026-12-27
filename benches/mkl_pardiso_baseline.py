"""Fair Intel MKL PARDISO (`mtype = 11`, general unsymmetric) baseline harness
and shared exact float64 external verifier for `native-lu`.

Configures Intel oneMKL PARDISO maximally and fairly for real nonsymmetric matrices:
  - `mtype = 11` (real and nonsymmetric)
  - `iparm[1] = 3` (parallel OpenMP Nested Dissection, NOT serial AMD)
  - `iparm[9] = 13` (1e-13 pivot perturbation for unsymmetric)
  - `iparm[10] = 1` (nonsymmetric scaling)
  - `iparm[12] = 1` (weighted matching MC64)
  - `iparm[7] = 2` (max iterative refinement steps)
  - `iparm[34] = 1` (0-based C CSR indexing)
  - `MKL_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `MKL_DYNAMIC=FALSE`
  - 1 full target-matrix warmup pass before timing, median of 3 runs (or 1 if warmup > 5s)
  - Separate `analyze_ms` (phase 11), `factor_ms` (phase 22), `refactor_ms` (repeated phase 22
    reusing phase 11 symbolic analysis), `solve_ms` (phase 33), and `total_ms`
  - Independent float64 normwise backward error against raw `.mtx`:
        berr = ||A x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf)
    with deterministic RHS:
        x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i),  b = A * x_true
  - Subprocess isolation with per-matrix timeout (default 60s) and incremental CSV flush.

Usage:
    # Single matrix (JSON output):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py --single path/to/mat.mtx --threads 8

    # Manifest sweep (smoke_20 or full 100+ corpus):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py \
        --manifest benches/manifest_unsym_100.json --tier smoke_20 --threads-list 8 \
        --timeout 60 --run-tag dev_unsealed --csv-out benches/results_mkl_pardiso_smoke20.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.util
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import scipy.sparse
import scipy.sparse.linalg

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent

BWD_GOLD_TOL = 1e-12
BWD_PASS_TOL = 1e-10

CSV_COLUMNS = [
    "run_tag",
    "matrix",
    "group",
    "domain",
    "size_tier",
    "tier",
    "n",
    "nnz_a",
    "pattern_symmetry",
    "has_zero_diag",
    "solver",
    "precision",
    "threads",
    "status",
    "analyze_ms",
    "factor_ms",
    "refactor_ms",
    "refactor_iters",
    "solve_ms",
    "total_ms",
    "nnz_lu",
    "ir_iters",
    "backward_error",
    "rel_err_x",
    "bwd_grade",
    "verified",
    "error",
]

c_int_p = ctypes.POINTER(ctypes.c_int32)
c_double_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

_DLL_DIR_HANDLES: list[Any] = []


# ---------------------------------------------------------------------------
# Shared Exact Float64 External Verifier & Matrix Market Unsymmetric Loader
# ---------------------------------------------------------------------------


def load_mtx_general(mtx_path: Path) -> scipy.sparse.csr_matrix:
    """Load any square Matrix Market file into exact float64 unsymmetric CSR.

    Handles coordinate `general`, `symmetric`, `skew-symmetric`, `real`, `integer`,
    and `pattern` headers. Sorts column indices within every row and sums duplicates.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        raw = scipy.io.mmread(str(mtx_path))
    if not scipy.sparse.issparse(raw):
        raw = scipy.sparse.coo_matrix(raw)
    if raw.shape[0] != raw.shape[1]:
        raise ValueError(f"Non-square matrix {mtx_path.name}: {raw.shape}")
    if np.iscomplexobj(raw.data):
        raise ValueError(f"Complex matrix not supported: {mtx_path.name}")
    csr = raw.tocsr().astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def make_deterministic_rhs(
    a_csr: scipy.sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct shared deterministic non-trivial ground truth and RHS `b = A * x_true`.

    Formula (0-based `i`):
        x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i)
    """
    n = int(a_csr.shape[0])
    idx = np.arange(n, dtype=np.float64)
    x_true = np.sin(0.7 * idx + 1.0) + 0.5 * np.cos(0.3 * idx)
    b = np.ascontiguousarray(a_csr @ x_true, dtype=np.float64)
    return x_true, b


def matrix_inf_norm(a_csr: scipy.sparse.csr_matrix) -> float:
    """Compute exact ||A||_inf = max_i sum_j |a_ij| in float64."""
    if a_csr.shape[0] == 0:
        return 0.0
    return float(scipy.sparse.linalg.norm(a_csr, np.inf))


def compute_external_backward_error(
    a_csr: scipy.sparse.csr_matrix,
    x: np.ndarray,
    b: np.ndarray,
    *,
    x_true: np.ndarray | None = None,
    a_inf: float | None = None,
) -> tuple[float, float | None]:
    """Compute exact float64 normwise backward error:
        berr = ||A x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf)
    and optional forward relative error ||x - x_true||_inf / ||x_true||_inf.
    """
    n = int(a_csr.shape[0])
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if x_arr.shape[0] != n or not np.all(np.isfinite(x_arr)):
        return math.inf, (math.inf if x_true is not None else None)

    if a_inf is None:
        a_inf = matrix_inf_norm(a_csr)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    b_inf = float(np.max(np.abs(b_arr))) if n > 0 else 0.0
    x_inf = float(np.max(np.abs(x_arr))) if n > 0 else 0.0

    residual = (a_csr @ x_arr) - b_arr
    res_inf = float(np.max(np.abs(residual))) if n > 0 else 0.0
    denom = a_inf * x_inf + b_inf
    if denom > 0.0:
        berr = res_inf / denom
    else:
        berr = 0.0 if res_inf == 0.0 else math.inf

    rel_err: float | None = None
    if x_true is not None:
        xt = np.asarray(x_true, dtype=np.float64).reshape(-1)
        xt_inf = float(np.max(np.abs(xt))) if n > 0 else 0.0
        err_inf = float(np.max(np.abs(x_arr - xt))) if n > 0 else 0.0
        if xt_inf > 0.0:
            rel_err = err_inf / xt_inf
        else:
            rel_err = 0.0 if err_inf == 0.0 else math.inf

    return float(berr), (float(rel_err) if rel_err is not None else None)


def grade_berr(berr: float | None) -> str:
    """Strict external grading: GOLD <= 1e-12, PASS <= 1e-10, FAIL otherwise."""
    if berr is None or not math.isfinite(berr):
        return "FAIL"
    if berr <= BWD_GOLD_TOL:
        return "GOLD"
    if berr <= BWD_PASS_TOL:
        return "PASS"
    return "FAIL"


def classify_size_tier(n: int) -> str:
    if n < 10_000:
        return "small"
    if n < 100_000:
        return "medium"
    return "large"


def resolve_mtx_path(entry: dict[str, Any], manifest_dir: Path) -> Path:
    for key in ("mtx_path", "file", "path"):
        val = entry.get(key)
        if val:
            p = Path(val)
            if p.is_absolute():
                return p
            cand1 = ROOT / p
            if cand1.exists():
                return cand1
            cand2 = manifest_dir / p
            if cand2.exists():
                return cand2
            return cand1
    name = entry.get("name") or entry.get("matrix", "")
    return BENCH_DIR / "matrices" / f"{name}.mtx"


def load_manifest_entries(
    manifest_path: Path,
    *,
    tier: str = "",
    matrices: str = "",
    domain: str = "",
) -> list[dict[str, Any]]:
    """Load and normalize entries from `benches/manifest_unsym_100.json`."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw["matrices"] if isinstance(raw, dict) and "matrices" in raw else raw
    manifest_dir = manifest_path.parent

    wanted_names = {m.strip() for m in matrices.split(",") if m.strip()} if matrices else set()
    wanted_tier = tier.strip().lower()
    wanted_domain = domain.strip().lower()

    entries: list[dict[str, Any]] = []
    for item in items:
        name = str(item.get("name") or item.get("matrix") or "")
        if not name:
            continue
        item_tier = str(item.get("tier", "core_100"))
        item_domain = str(item.get("domain", item.get("kind", "other")))
        if wanted_names and name not in wanted_names:
            continue
        if wanted_tier and wanted_tier != "all" and item_tier.lower() != wanted_tier:
            continue
        if wanted_domain and item_domain.lower() != wanted_domain:
            continue
        n_val = int(item.get("n", 0) or 0)
        size_tier = str(item.get("size_tier") or (classify_size_tier(n_val) if n_val > 0 else ""))
        mtx_path = resolve_mtx_path(item, manifest_dir)
        entries.append(
            {
                "matrix": name,
                "group": str(item.get("group", "")),
                "domain": item_domain,
                "size_tier": size_tier,
                "tier": item_tier,
                "n": n_val,
                "nnz_a": int(item.get("nnz", item.get("nnz_a", 0)) or 0),
                "pattern_symmetry": item.get("pattern_symmetry", ""),
                "has_zero_diag": item.get("has_zero_diag", ""),
                "path": mtx_path,
            }
        )
    return entries


def format_csv_row(
    entry: dict[str, Any],
    res: dict[str, Any],
    *,
    run_tag: str,
    solver_label: str,
    precision: str,
    threads: int,
) -> dict[str, Any]:
    status = str(res.get("status", "error"))
    berr = res.get("backward_error")
    berr_val = float(berr) if isinstance(berr, (int, float)) else None
    rel_x = res.get("rel_err_x", res.get("rel_err"))
    rel_val = float(rel_x) if isinstance(rel_x, (int, float)) else None
    bwd_grade = grade_berr(berr_val) if status == "ok" else "FAIL"
    verified = "PASS" if (status == "ok" and bwd_grade in ("GOLD", "PASS")) else (
        "SKIP" if status == "unavailable" else "FAIL"
    )

    n_val = res.get("n") or entry.get("n") or ""
    nnz_a = res.get("nnz_a") or entry.get("nnz_a") or ""
    size_tier = entry.get("size_tier") or (classify_size_tier(int(n_val)) if n_val else "")

    def _fmt_ms(key: str) -> str:
        v = res.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return f"{float(v):.3f}"
        return ""

    return {
        "run_tag": run_tag,
        "matrix": entry["matrix"],
        "group": entry.get("group", ""),
        "domain": entry.get("domain", ""),
        "size_tier": size_tier,
        "tier": entry.get("tier", ""),
        "n": n_val,
        "nnz_a": nnz_a,
        "pattern_symmetry": entry.get("pattern_symmetry", ""),
        "has_zero_diag": entry.get("has_zero_diag", ""),
        "solver": solver_label,
        "precision": precision,
        "threads": threads,
        "status": status,
        "analyze_ms": _fmt_ms("analyze_ms"),
        "factor_ms": _fmt_ms("factor_ms"),
        "refactor_ms": _fmt_ms("refactor_ms"),
        "refactor_iters": res.get("refactor_iters", "") if res.get("refactor_iters") is not None else "",
        "solve_ms": _fmt_ms("solve_ms"),
        "total_ms": _fmt_ms("total_ms"),
        "nnz_lu": res.get("nnz_lu", "") if res.get("nnz_lu") is not None else "",
        "ir_iters": res.get("ir_iters", "") if res.get("ir_iters") is not None else "",
        "backward_error": (
            f"{berr_val:.3e}" if (berr_val is not None and math.isfinite(berr_val)) else ""
        ),
        "rel_err_x": (
            f"{rel_val:.3e}" if (rel_val is not None and math.isfinite(rel_val)) else ""
        ),
        "bwd_grade": bwd_grade,
        "verified": verified,
        "error": str(res.get("error", "") or "")[:300],
    }


# ---------------------------------------------------------------------------
# Intel MKL PARDISO Runtime Loader & Unsymmetric (`mtype = 11`) Driver
# ---------------------------------------------------------------------------


def _is_mkl_rt_candidate(name: str) -> bool:
    low = name.lower()
    if "mkl_rt" not in low:
        return False
    if sys.platform.startswith("win"):
        return low.endswith(".dll")
    if sys.platform == "darwin":
        return low.endswith(".dylib")
    return ".so" in low


def load_mkl_rt() -> tuple[ctypes.CDLL, str]:
    """Locate and load Intel oneMKL runtime (`mkl_rt*.dll` / `libmkl_rt.so*`)."""
    candidates: list[str] = []
    env_lib = os.environ.get("MKL_RT_LIB")
    if env_lib and os.path.isfile(env_lib):
        candidates.append(env_lib)

    if not candidates:
        try:
            meta_files = importlib.metadata.files("mkl") or []
        except importlib.metadata.PackageNotFoundError:
            meta_files = []
        candidates = [
            str(f.locate())
            for f in meta_files
            if _is_mkl_rt_candidate(str(f)) and os.path.isfile(str(f.locate()))
        ]
        candidates.sort(key=lambda p: (len(os.path.basename(p)), p))

    if not candidates:
        found = ctypes.util.find_library("mkl_rt")
        if found:
            candidates.append(found)

    if not candidates:
        fallback_names = (
            ["mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll"]
            if sys.platform.startswith("win")
            else (
                ["libmkl_rt.dylib"]
                if sys.platform == "darwin"
                else ["libmkl_rt.so.2", "libmkl_rt.so"]
            )
        )
        for name in fallback_names:
            try:
                lib = ctypes.CDLL(name)
                candidates.append(name)
                del lib
                break
            except OSError:
                continue

    if not candidates:
        raise FileNotFoundError(
            "Could not locate Intel MKL runtime (mkl_rt*.dll). "
            "Run via `uv run --no-project --with mkl --with numpy --with scipy python ...`."
        )

    dll_path = candidates[0]
    dll_dir = os.path.dirname(dll_path)
    if dll_dir and sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
    lib = ctypes.CDLL(dll_path)

    lib.pardisoinit.argtypes = [c_void_p, c_int_p, c_int_p]
    lib.pardisoinit.restype = None

    lib.pardiso.argtypes = [
        c_void_p,   # pt
        c_int_p,    # maxfct
        c_int_p,    # mnum
        c_int_p,    # mtype
        c_int_p,    # phase
        c_int_p,    # n
        c_double_p, # a
        c_int_p,    # ia
        c_int_p,    # ja
        c_int_p,    # perm
        c_int_p,    # nrhs
        c_int_p,    # iparm
        c_int_p,    # msglvl
        c_double_p, # b
        c_double_p, # x
        c_int_p,    # error
    ]
    lib.pardiso.restype = None

    if hasattr(lib, "mkl_set_num_threads"):
        lib.mkl_set_num_threads.argtypes = [c_int_p]
        lib.mkl_set_num_threads.restype = None

    if hasattr(lib, "cblas_dgemm"):
        lib.cblas_dgemm.argtypes = [
            ctypes.c_int32,   # Layout (101=RowMajor, 102=ColMajor)
            ctypes.c_int32,   # TransA (111=NoTrans)
            ctypes.c_int32,   # TransB (111=NoTrans)
            ctypes.c_int32,   # m
            ctypes.c_int32,   # n
            ctypes.c_int32,   # k
            ctypes.c_double,  # alpha
            c_double_p,       # A
            ctypes.c_int32,   # lda
            c_double_p,       # B
            ctypes.c_int32,   # ldb
            ctypes.c_double,  # beta
            c_double_p,       # C
            ctypes.c_int32,   # ldc
        ]
        lib.cblas_dgemm.restype = None

    if hasattr(lib, "mkl_get_version_string"):
        lib.mkl_get_version_string.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        lib.mkl_get_version_string.restype = None

    return lib, dll_path


def bench_mkl_dgemm_amd_cap(
    out_json: Path,
    *,
    threads_list: list[int] = (1, 8),
    shapes: list[tuple[int, int, int]] = ((1024, 1024, 256), (2048, 2048, 512), (2048, 2048, 2048)),
    repeats: int = 5,
) -> dict[str, Any]:
    """Measure Intel MKL `cblas_dgemm` 1T/8T GFLOP/s on AMD Ryzen 7 9800X3D to document MKL's AMD AVX2 cap."""
    lib, dll_path = load_mkl_rt()
    ver_buf = ctypes.create_string_buffer(256)
    mkl_version_str = ""
    if hasattr(lib, "mkl_get_version_string"):
        lib.mkl_get_version_string(ver_buf, 256)
        mkl_version_str = ver_buf.value.decode("utf-8", errors="replace").strip()

    rng = np.random.default_rng(42)
    results: list[dict[str, Any]] = []
    CBLAS_COL_MAJOR = 102
    CBLAS_NO_TRANS = 111

    for t in threads_list:
        os.environ["MKL_NUM_THREADS"] = str(t)
        os.environ["OMP_NUM_THREADS"] = str(t)
        os.environ["MKL_DYNAMIC"] = "FALSE"
        if hasattr(lib, "mkl_set_num_threads"):
            tc = ctypes.c_int32(t)
            lib.mkl_set_num_threads(ctypes.byref(tc))

        for (m, n, k) in shapes:
            A = np.asfortranarray(rng.standard_normal((m, k), dtype=np.float64))
            B = np.asfortranarray(rng.standard_normal((k, n), dtype=np.float64))
            C = np.asfortranarray(np.zeros((m, n), dtype=np.float64))
            flops = 2.0 * m * n * k

            # Warmup
            for _ in range(2):
                lib.cblas_dgemm(
                    CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                    m, n, k, -1.0,
                    A.ctypes.data_as(c_double_p), m,
                    B.ctypes.data_as(c_double_p), k,
                    1.0, C.ctypes.data_as(c_double_p), m,
                )

            times_s: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                lib.cblas_dgemm(
                    CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                    m, n, k, -1.0,
                    A.ctypes.data_as(c_double_p), m,
                    B.ctypes.data_as(c_double_p), k,
                    1.0, C.ctypes.data_as(c_double_p), m,
                )
                times_s.append(time.perf_counter() - t0)

            med_s = float(np.median(times_s))
            best_s = float(min(times_s))
            results.append(
                {
                    "threads": t,
                    "m": m,
                    "n": n,
                    "k": k,
                    "median_ms": round(med_s * 1e3, 3),
                    "best_ms": round(best_s * 1e3, 3),
                    "median_gflops": round((flops / med_s) / 1e9, 2),
                    "best_gflops": round((flops / best_s) / 1e9, 2),
                }
            )

    payload = {
        "cpu": "AMD Ryzen 7 9800X3D (8C/16T Zen 5, native 512-bit AVX-512F+DQ+FMA)",
        "mkl_dll": os.path.basename(dll_path),
        "mkl_version": mkl_version_str,
        "mkl_dispatch_note": (
            "Intel oneMKL throttles to AVX2 (256-bit) on non-Intel AMD CPUs rather than "
            "using Zen 5 native 512-bit AVX-512F; native-lu dispatches native AVX-512F+FMA."
        ),
        "mkl_cblas_dgemm": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def solve_single_matrix(
    mtx_path: Path,
    *,
    threads: int = 8,
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 3,
    adaptive_sec: float = 5.0,
    ordering: int = 3,
    par_fac: int = 0,
) -> dict[str, Any]:
    """Run maximally tuned Intel MKL PARDISO (`mtype = 11`, unsymmetric) on one `.mtx`.

    Settings:
      - `mtype = 11` (real nonsymmetric)
      - `iparm[1] = 3` (parallel OpenMP Nested Dissection)
      - `iparm[7] = 2` (max iterative refinement steps)
      - `iparm[9] = 13` (1e-13 pivot perturbation)
      - `iparm[10] = 1` (nonsymmetric scaling)
      - `iparm[12] = 1` (MC64 weighted matching)
      - `iparm[34] = 1` (0-based C indexing)
    """
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"

    lib, dll_path = load_mkl_rt()
    if hasattr(lib, "mkl_set_num_threads"):
        t_c = ctypes.c_int32(threads)
        lib.mkl_set_num_threads(ctypes.byref(t_c))

    a_csr = load_mtx_general(mtx_path)
    n = int(a_csr.shape[0])
    nnz_a = int(a_csr.nnz)
    if n >= (1 << 31) or nnz_a >= (1 << 31):
        return {
            "matrix": mtx_path.stem,
            "n": n,
            "nnz_a": nnz_a,
            "threads": threads,
            "status": "error",
            "error": "Matrix dimensions exceed 32-bit PARDISO index range",
        }

    ia = np.ascontiguousarray(a_csr.indptr, dtype=np.int32)
    ja = np.ascontiguousarray(a_csr.indices, dtype=np.int32)
    a_val = np.ascontiguousarray(a_csr.data, dtype=np.float64)

    x_true, b = make_deterministic_rhs(a_csr)
    a_inf = matrix_inf_norm(a_csr)

    maxfct = ctypes.c_int32(1)
    mnum = ctypes.c_int32(1)
    mtype = ctypes.c_int32(11)  # Real and nonsymmetric
    n_c = ctypes.c_int32(n)
    nrhs = ctypes.c_int32(1)
    msglvl = ctypes.c_int32(0)
    perm = np.zeros(n, dtype=np.int32)

    sym_times: list[float] = []
    fac_times: list[float] = []
    slv_times: list[float] = []
    ref_times: list[float] = []
    x_final = np.zeros(n, dtype=np.float64)
    nnz_lu = 0
    ir_iters = 0
    last_error = 0

    effective_repeats = max(1, repeats)
    pass_idx = 0
    while pass_idx < warmup + effective_repeats:
        is_warmup = pass_idx < warmup
        is_last = (not is_warmup) and (pass_idx + 1 == warmup + effective_repeats)

        pt = np.zeros(64, dtype=np.int64)
        iparm = np.zeros(64, dtype=np.int32)
        error = ctypes.c_int32(0)

        lib.pardisoinit(
            pt.ctypes.data_as(c_void_p),
            ctypes.byref(mtype),
            iparm.ctypes.data_as(c_int_p),
        )
        # 0-based C indexing: iparm(35) = 1 -> iparm[34] = 1
        iparm[34] = 1
        # Parallel OpenMP Nested Dissection: iparm(2) = 3 -> iparm[1] = 3
        iparm[1] = int(ordering)
        # Max iterative refinement steps: iparm(8) = 2 -> iparm[7] = 2
        iparm[7] = 2
        # Pivot perturbation 1e-13 for unsymmetric: iparm(10) = 13 -> iparm[9] = 13
        iparm[9] = 13
        # Enable scaling and MC64 weighted matching: iparm(11) = 1, iparm(13) = 1
        iparm[10] = 1
        iparm[12] = 1
        # Report nnz(L+U) in iparm(18) -> iparm[17] = -1
        iparm[17] = -1
        # Optional two-level parallel factorization: iparm(24) -> iparm[23] (0=default, 1 or 10=2-level)
        if par_fac:
            iparm[23] = int(par_fac)

        x = np.zeros(n, dtype=np.float64)
        b_copy = b.copy()

        def _call_phase(ph: int) -> int:
            phase = ctypes.c_int32(ph)
            err = ctypes.c_int32(0)
            lib.pardiso(
                pt.ctypes.data_as(c_void_p),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(phase),
                ctypes.byref(n_c),
                a_val.ctypes.data_as(c_double_p),
                ia.ctypes.data_as(c_int_p),
                ja.ctypes.data_as(c_int_p),
                perm.ctypes.data_as(c_int_p),
                ctypes.byref(nrhs),
                iparm.ctypes.data_as(c_int_p),
                ctypes.byref(msglvl),
                b_copy.ctypes.data_as(c_double_p),
                x.ctypes.data_as(c_double_p),
                ctypes.byref(err),
            )
            return int(err.value)

        try:
            # Phase 11: Analysis (symbolic ordering + matching + elimination tree)
            t0 = time.perf_counter()
            rc = _call_phase(11)
            t1 = time.perf_counter()
            if rc != 0:
                last_error = rc
                break

            # Phase 22: Numerical factorization
            t2 = time.perf_counter()
            rc = _call_phase(22)
            t3 = time.perf_counter()
            if rc != 0:
                last_error = rc
                break

            # Phase 33: Solve + iterative refinement
            t4 = time.perf_counter()
            rc = _call_phase(33)
            t5 = time.perf_counter()
            if rc != 0:
                last_error = rc
                break

            sym_ms = (t1 - t0) * 1e3
            fac_ms = (t3 - t2) * 1e3
            slv_ms = (t5 - t4) * 1e3

            if is_warmup:
                if (sym_ms + fac_ms + slv_ms) > adaptive_sec * 1e3:
                    effective_repeats = 1
            else:
                sym_times.append(sym_ms)
                fac_times.append(fac_ms)
                slv_times.append(slv_ms)
                nnz_lu = int(iparm[17])
                ir_iters = int(iparm[6])
                x_final = x.copy()

                # Repeated Phase 22 numeric refactorization reusing Phase 11 symbolic data
                if is_last and refactor_iters > 0:
                    k_ref = 1 if fac_ms > 2000.0 else refactor_iters
                    for _ in range(k_ref):
                        tr0 = time.perf_counter()
                        rc_ref = _call_phase(22)
                        tr1 = time.perf_counter()
                        if rc_ref != 0:
                            last_error = rc_ref
                            break
                        ref_times.append((tr1 - tr0) * 1e3)
                    if last_error != 0:
                        break
        finally:
            _call_phase(-1)

        pass_idx += 1

    if last_error != 0 or not sym_times:
        return {
            "matrix": mtx_path.stem,
            "n": n,
            "nnz_a": nnz_a,
            "threads": threads,
            "ordering": ordering,
            "status": f"pardiso_error_{last_error}",
            "error": f"MKL PARDISO mtype=11 returned error code {last_error}",
        }

    berr, rel_err = compute_external_backward_error(
        a_csr, x_final, b, x_true=x_true, a_inf=a_inf
    )
    status = "ok" if math.isfinite(berr) else "non_finite"

    analyze_ms = float(np.median(sym_times))
    factor_ms = float(np.median(fac_times))
    solve_ms = float(np.median(slv_times))
    total_ms = analyze_ms + factor_ms + solve_ms
    refactor_ms = float(np.median(ref_times)) if ref_times else None

    return {
        "matrix": mtx_path.stem,
        "n": n,
        "nnz_a": nnz_a,
        "threads": threads,
        "ordering": ordering,
        "status": status,
        "analyze_ms": round(analyze_ms, 3),
        "factor_ms": round(factor_ms, 3),
        "refactor_ms": round(refactor_ms, 3) if refactor_ms is not None else None,
        "refactor_iters": len(ref_times),
        "solve_ms": round(solve_ms, 3),
        "total_ms": round(total_ms, 3),
        "nnz_lu": nnz_lu,
        "ir_iters": ir_iters,
        "backward_error": berr,
        "rel_err_x": rel_err,
        "dll_path": os.path.basename(dll_path),
        "error": "",
    }


def run_single_isolated(
    mtx_path: Path,
    *,
    threads: int = 8,
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 3,
    adaptive_sec: float = 5.0,
    ordering: int = 3,
    par_fac: int = 0,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run MKL PARDISO in an isolated subprocess with hard timeout."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        str(mtx_path),
        "--threads",
        str(threads),
        "--repeats",
        str(repeats),
        "--warmup",
        str(warmup),
        "--refactor-iters",
        str(refactor_iters),
        "--adaptive-sec",
        str(adaptive_sec),
        "--ordering",
        str(ordering),
        "--par-fac",
        str(par_fac),
    ]
    env = os.environ.copy()
    env["MKL_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_DYNAMIC"] = "FALSE"
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
            return {"status": "crash", "error": err}
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"timed out after {timeout_s:.0f}s"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)[:300]}


def run_manifest_sweep(
    entries: list[dict[str, Any]],
    *,
    threads_list: list[int],
    timeout_s: float,
    repeats: int,
    warmup: int,
    refactor_iters: int,
    adaptive_sec: float,
    ordering: int,
    run_tag: str,
    csv_out: Path,
) -> list[dict[str, Any]]:
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    rows_written: list[dict[str, Any]] = []
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        f.flush()

        for idx, entry in enumerate(entries, start=1):
            mtx_path = entry["path"]
            for threads in threads_list:
                solver_label = f"mkl_pardiso_{threads}t"
                if not mtx_path.exists():
                    res = {"status": "missing", "error": f"file not found: {mtx_path}"}
                else:
                    res = run_single_isolated(
                        mtx_path,
                        threads=threads,
                        repeats=repeats,
                        warmup=warmup,
                        refactor_iters=refactor_iters,
                        adaptive_sec=adaptive_sec,
                        ordering=ordering,
                        timeout_s=timeout_s,
                    )
                row = format_csv_row(
                    entry,
                    res,
                    run_tag=run_tag,
                    solver_label=solver_label,
                    precision="fp64",
                    threads=threads,
                )
                writer.writerow(row)
                f.flush()
                rows_written.append(row)
                print(
                    f"[{idx:3d}/{len(entries)}] {entry['matrix']:22s} {solver_label:15s} "
                    f"status={row['status']:8s} tot={row['total_ms']:>9s}ms "
                    f"(ana={row['analyze_ms']:>8s} fac={row['factor_ms']:>9s} "
                    f"ref={row['refactor_ms']:>9s} slv={row['solve_ms']:>7s}) "
                    f"berr={row['backward_error']:>9s} {row['bwd_grade']:4s}",
                    flush=True,
                )
    return rows_written


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fair Intel MKL PARDISO (mtype=11, unsymmetric) baseline harness"
    )
    ap.add_argument("--single", type=Path, help="Run a single .mtx file and print JSON")
    ap.add_argument("--manifest", type=Path, help="Path to manifest_unsym_100.json")
    ap.add_argument("--tier", type=str, default="all", help="Filter tier (smoke_20, core_100, all)")
    ap.add_argument("--matrices", type=str, default="", help="Comma-separated matrix subset")
    ap.add_argument("--domain", type=str, default="", help="Filter by domain")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--threads-list", type=str, default="8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--refactor-iters", type=int, default=3)
    ap.add_argument("--adaptive-sec", type=float, default=5.0)
    ap.add_argument(
        "--ordering",
        type=int,
        default=3,
        help="PARDISO iparm(2): 3=parallel OpenMP ND (default), 2=METIS ND",
    )
    ap.add_argument(
        "--par-fac",
        type=int,
        default=0,
        help="PARDISO iparm(24) / iparm[23]: 0=default, 1 or 10=two-level parallel factorization",
    )
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--run-tag", type=str, default="dev_unsealed")
    ap.add_argument("--csv-out", type=Path)
    ap.add_argument(
        "--bench-dgemm-cap",
        type=Path,
        default=None,
        help="Run MKL cblas_dgemm 1T/8T microbenchmark on AMD 9800X3D and save JSON report",
    )
    args = ap.parse_args()

    if args.bench_dgemm_cap:
        payload = bench_mkl_dgemm_amd_cap(args.bench_dgemm_cap)
        print(json.dumps(payload, indent=2))
        return

    if args.single:
        res = solve_single_matrix(
            args.single,
            threads=args.threads,
            repeats=args.repeats,
            warmup=args.warmup,
            refactor_iters=args.refactor_iters,
            adaptive_sec=args.adaptive_sec,
            ordering=args.ordering,
            par_fac=args.par_fac,
        )
        print(json.dumps(res))
        return

    if args.manifest:
        if not args.csv_out:
            raise SystemExit("--csv-out is required with --manifest")
        entries = load_manifest_entries(
            args.manifest, tier=args.tier, matrices=args.matrices, domain=args.domain
        )
        threads_list = [int(t.strip()) for t in args.threads_list.split(",") if t.strip()]
        run_manifest_sweep(
            entries,
            threads_list=threads_list,
            timeout_s=args.timeout,
            repeats=args.repeats,
            warmup=args.warmup,
            refactor_iters=args.refactor_iters,
            adaptive_sec=args.adaptive_sec,
            ordering=args.ordering,
            run_tag=args.run_tag,
            csv_out=args.csv_out,
        )
        return

    ap.print_help()


if __name__ == "__main__":
    main()
