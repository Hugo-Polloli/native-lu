r"""Additional unsymmetric sparse LU baselines for `native-lu`:
  - `scipy_superlu` : SciPy / SuperLU (`scipy.sparse.linalg.splu`, 1T)
  - `umfpack`       : SuiteSparse UMFPACK via `kvxopt.umfpack` (1T, separate symbolic/numeric/refactor/solve)
  - `klu`           : SuiteSparse KLU via `kvxopt.klu` (1T, BTF + Gilbert-Peierls, separate symbolic/numeric/refactor/solve)
  - `faer_8t` / `faer_1t` : Standalone Rust `faer` 0.24.4 sparse LU (`benches/faer_baseline/`), verified externally in Python float64
  - `cudss`         : Optional NVIDIA cuDSS general unsymmetric (`"G"`) on RTX 3070 via local Julia 1.12.7 + CUDSS.jl,
                      ALWAYS wrapped with `gpu_lock.py --owner lab-native-lu -- ...`

All solvers share the exact deterministic RHS and exact float64 external verifier from
`benches/mkl_pardiso_baseline.py`, per-matrix subprocess timeout isolation, warmup + adaptive repeats
(median of 3, or 1 if warmup > 5s), and incremental CSV flush after every matrix.

Usage:
    # Probe available baselines cleanly:
    uv run --no-project --with numpy --with scipy --with kvxopt python benches/scipy_baselines.py --probe

    # Single matrix:
    uv run --no-project --with numpy --with scipy --with kvxopt python benches/scipy_baselines.py --single mat.mtx --solver scipy_superlu

    # Manifest sweep (SuperLU + UMFPACK + KLU + faer_8t):
    uv run --no-project --with numpy --with scipy --with kvxopt python benches/scipy_baselines.py \
        --manifest benches/manifest_unsym_100.json --tier smoke_20 \
        --solvers scipy_superlu,umfpack,klu,faer_8t \
        --timeout 60 --run-tag dev_unsealed --csv-out benches/results_baselines_smoke20.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
DL_LABS_DIR = REPO_DIR.parent
GPU_LOCK_SCRIPT = DL_LABS_DIR / "gpu_lock.py"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import mkl_pardiso_baseline as mpb  # noqa: E402

DEFAULT_JULIA_EXE = (
    DL_LABS_DIR
    / "lab-grid-opf"
    / "build"
    / "round3_rust"
    / "coordinator"
    / "julia-1.12.7"
    / "bin"
    / "julia.exe"
)
DEFAULT_JULIA_PROJECT = DL_LABS_DIR / "lab-grid-opf" / "v9_moonshot" / "sota_julia"
DEFAULT_JULIA_DEPOT = (
    f"{DEFAULT_JULIA_PROJECT / 'depot'};"
    f"{DL_LABS_DIR / 'lab-grid-opf' / 'build' / 'round3_rust' / 'coordinator' / 'depot'}"
)

DEFAULT_FAER_CANDIDATES = [
    BENCH_DIR / "faer_baseline" / "target" / "release" / "faer_baseline.exe",
    BENCH_DIR / "faer_baseline" / "target" / "release" / "faer_baseline",
]


def find_faer_bin(explicit: Path | None = None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit
    for p in DEFAULT_FAER_CANDIDATES:
        if p.is_file():
            return p
    return None


def find_julia_exe(explicit: Path | None = None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit
    env_jl = os.environ.get("JULIA_EXE")
    if env_jl and Path(env_jl).is_file():
        return Path(env_jl)
    if DEFAULT_JULIA_EXE.is_file():
        return DEFAULT_JULIA_EXE
    which_jl = shutil.which("julia")
    return Path(which_jl) if which_jl else None


def probe_available_baselines() -> dict[str, Any]:
    """Honestly probe which external sparse LU solvers are installed/usable."""
    info: dict[str, Any] = {
        "scipy_superlu": {"available": True, "version": scipy.__version__},
    }
    try:
        import importlib.metadata

        mkl_ver = importlib.metadata.version("mkl")
        info["mkl_pardiso"] = {"available": True, "version": mkl_ver}
    except Exception as exc:
        info["mkl_pardiso"] = {"available": False, "note": str(exc)}

    try:
        import kvxopt
        import kvxopt.klu
        import kvxopt.umfpack

        kv_ver = getattr(kvxopt, "__version__", "installed")
        info["umfpack"] = {"available": True, "provider": "kvxopt.umfpack", "version": kv_ver}
        info["klu"] = {"available": True, "provider": "kvxopt.klu", "version": kv_ver}
    except Exception as exc:
        info["umfpack"] = {"available": False, "note": f"install via uv --with kvxopt ({exc})"}
        info["klu"] = {"available": False, "note": f"install via uv --with kvxopt ({exc})"}

    faer_bin = find_faer_bin()
    info["faer"] = {
        "available": faer_bin is not None,
        "binary": str(faer_bin) if faer_bin else None,
    }

    jl_exe = find_julia_exe()
    jl_proj = DEFAULT_JULIA_PROJECT if DEFAULT_JULIA_PROJECT.is_dir() else None
    info["julia_cudss"] = {
        "available": bool(jl_exe and jl_proj and GPU_LOCK_SCRIPT.is_file()),
        "julia_exe": str(jl_exe) if jl_exe else None,
        "julia_project": str(jl_proj) if jl_proj else None,
        "gpu_lock": str(GPU_LOCK_SCRIPT) if GPU_LOCK_SCRIPT.is_file() else None,
    }
    info["mumps"] = {
        "available": False,
        "note": "pymumps has no Windows binary wheel; Julia MadNLP MumpsSolver is symmetric-only (sym=2)",
    }
    return info


# ---------------------------------------------------------------------------
# Single-Matrix Solver Implementations
# ---------------------------------------------------------------------------


def _csr_to_kvxopt_spmatrix(a_csr: scipy.sparse.csr_matrix) -> Any:
    import kvxopt

    coo = a_csr.tocoo()
    n = int(a_csr.shape[0])
    return kvxopt.spmatrix(
        coo.data.astype(np.float64, copy=False).tolist(),
        coo.row.astype(np.int64, copy=False).tolist(),
        coo.col.astype(np.int64, copy=False).tolist(),
        (n, n),
    )


def solve_scipy_superlu(
    mtx_path: Path,
    *,
    repeats: int = 3,
    warmup: int = 1,
    adaptive_sec: float = 5.0,
) -> dict[str, Any]:
    a_csr = mpb.load_mtx_general(mtx_path)
    a_csc = a_csr.tocsc()
    a_csc.sort_indices()
    n = int(a_csr.shape[0])
    nnz_a = int(a_csr.nnz)
    x_true, b = mpb.make_deterministic_rhs(a_csr)
    a_inf = mpb.matrix_inf_norm(a_csr)

    fac_times: list[float] = []
    slv_times: list[float] = []
    x_final = np.zeros(n, dtype=np.float64)
    nnz_lu = 0

    eff_repeats = max(1, repeats)
    pass_idx = 0
    while pass_idx < warmup + eff_repeats:
        is_warmup = pass_idx < warmup
        try:
            t0 = time.perf_counter()
            lu = scipy.sparse.linalg.splu(a_csc)
            t1 = time.perf_counter()
            x = lu.solve(b)
            t2 = time.perf_counter()
        except Exception as exc:
            return {
                "matrix": mtx_path.stem,
                "n": n,
                "nnz_a": nnz_a,
                "threads": 1,
                "status": "numeric_failure",
                "error": str(exc)[:300],
            }
        fac_ms = (t1 - t0) * 1e3
        slv_ms = (t2 - t1) * 1e3
        if is_warmup:
            if (fac_ms + slv_ms) > adaptive_sec * 1e3:
                eff_repeats = 1
        else:
            fac_times.append(fac_ms)
            slv_times.append(slv_ms)
            nnz_lu = int(lu.nnz)
            x_final = np.asarray(x, dtype=np.float64)
        pass_idx += 1

    berr, rel_err = mpb.compute_external_backward_error(
        a_csr, x_final, b, x_true=x_true, a_inf=a_inf
    )
    fac_med = float(np.median(fac_times))
    slv_med = float(np.median(slv_times))
    return {
        "matrix": mtx_path.stem,
        "n": n,
        "nnz_a": nnz_a,
        "threads": 1,
        "status": "ok" if math.isfinite(berr) else "non_finite",
        "analyze_ms": 0.0,
        "factor_ms": round(fac_med, 3),
        "refactor_ms": None,
        "refactor_iters": 0,
        "solve_ms": round(slv_med, 3),
        "total_ms": round(fac_med + slv_med, 3),
        "nnz_lu": nnz_lu,
        "ir_iters": 0,
        "backward_error": berr,
        "rel_err_x": rel_err,
        "error": "",
    }


def solve_kvxopt_lu(
    mtx_path: Path,
    *,
    backend: str,
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 3,
    adaptive_sec: float = 5.0,
) -> dict[str, Any]:
    """Run SuiteSparse UMFPACK or KLU via `kvxopt` with separate symbolic/numeric/refactor/solve."""
    try:
        import kvxopt
        if backend == "umfpack":
            import kvxopt.umfpack as mod
        elif backend == "klu":
            import kvxopt.klu as mod
        else:
            raise ValueError(f"Unknown kvxopt backend: {backend}")
    except ImportError as exc:
        return {
            "matrix": mtx_path.stem,
            "threads": 1,
            "status": "unavailable",
            "error": f"kvxopt not installed: {exc}",
        }

    # Keep SuiteSparse/OpenBLAS strictly 1-thread for honest 1T UMFPACK/KLU numbers.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    a_csr = mpb.load_mtx_general(mtx_path)
    n = int(a_csr.shape[0])
    nnz_a = int(a_csr.nnz)
    x_true, b = mpb.make_deterministic_rhs(a_csr)
    a_inf = mpb.matrix_inf_norm(a_csr)

    K = _csr_to_kvxopt_spmatrix(a_csr)

    sym_times: list[float] = []
    fac_times: list[float] = []
    slv_times: list[float] = []
    ref_times: list[float] = []
    x_final = np.zeros(n, dtype=np.float64)

    eff_repeats = max(1, repeats)
    pass_idx = 0
    while pass_idx < warmup + eff_repeats:
        is_warmup = pass_idx < warmup
        is_last = (not is_warmup) and (pass_idx + 1 == warmup + eff_repeats)
        try:
            t0 = time.perf_counter()
            F = mod.symbolic(K)
            t1 = time.perf_counter()
            N = mod.numeric(K, F)
            t2 = time.perf_counter()
            x_kv = kvxopt.matrix(b.tolist(), (n, 1))
            if backend == "umfpack":
                mod.solve(K, N, x_kv)
            else:
                mod.solve(K, F, N, x_kv)
            t3 = time.perf_counter()
        except Exception as exc:
            return {
                "matrix": mtx_path.stem,
                "n": n,
                "nnz_a": nnz_a,
                "threads": 1,
                "status": "numeric_failure",
                "error": str(exc)[:300],
            }

        sym_ms = (t1 - t0) * 1e3
        fac_ms = (t2 - t1) * 1e3
        slv_ms = (t3 - t2) * 1e3

        if is_warmup:
            if (sym_ms + fac_ms + slv_ms) > adaptive_sec * 1e3:
                eff_repeats = 1
        else:
            sym_times.append(sym_ms)
            fac_times.append(fac_ms)
            slv_times.append(slv_ms)
            x_final = np.asarray(list(x_kv), dtype=np.float64)

            if is_last and refactor_iters > 0:
                k_ref = 1 if fac_ms > 2000.0 else refactor_iters
                for _ in range(k_ref):
                    tr0 = time.perf_counter()
                    _N2 = mod.numeric(K, F)
                    tr1 = time.perf_counter()
                    ref_times.append((tr1 - tr0) * 1e3)
        pass_idx += 1

    berr, rel_err = mpb.compute_external_backward_error(
        a_csr, x_final, b, x_true=x_true, a_inf=a_inf
    )
    ana_med = float(np.median(sym_times))
    fac_med = float(np.median(fac_times))
    slv_med = float(np.median(slv_times))
    ref_med = float(np.median(ref_times)) if ref_times else None

    return {
        "matrix": mtx_path.stem,
        "n": n,
        "nnz_a": nnz_a,
        "threads": 1,
        "status": "ok" if math.isfinite(berr) else "non_finite",
        "analyze_ms": round(ana_med, 3),
        "factor_ms": round(fac_med, 3),
        "refactor_ms": round(ref_med, 3) if ref_med is not None else None,
        "refactor_iters": len(ref_times),
        "solve_ms": round(slv_med, 3),
        "total_ms": round(ana_med + fac_med + slv_med, 3),
        "nnz_lu": None,
        "ir_iters": 0,
        "backward_error": berr,
        "rel_err_x": rel_err,
        "error": "",
    }


def run_faer_isolated(
    mtx_path: Path,
    *,
    faer_bin: Path,
    threads: int = 8,
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 3,
    adaptive_sec: float = 5.0,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run standalone Rust `faer_baseline` and verify its dumped solution externally in Python float64."""
    fd, tmp_x = tempfile.mkstemp(prefix="faer_x_", suffix=".bin")
    os.close(fd)
    x_path = Path(tmp_x)
    cmd = [
        str(faer_bin),
        "--mtx",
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
        "--dump-x",
        str(x_path),
        "--json",
    ]
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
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
            return {"status": "crash", "threads": threads, "error": err}
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        data = json.loads(lines[-1])

        # Independent external float64 verification against raw .mtx!
        if data.get("status") == "ok" and x_path.exists():
            a_csr = mpb.load_mtx_general(mtx_path)
            n = int(a_csr.shape[0])
            raw_bytes = x_path.read_bytes()
            if len(raw_bytes) == n * 8:
                x_vec = np.frombuffer(raw_bytes, dtype="<f8")
                x_true, b = mpb.make_deterministic_rhs(a_csr)
                berr, rel_err = mpb.compute_external_backward_error(
                    a_csr, x_vec, b, x_true=x_true
                )
                data["backward_error"] = berr
                data["rel_err_x"] = rel_err
                if not math.isfinite(berr):
                    data["status"] = "non_finite"
        return data
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "threads": threads, "error": f"timed out after {timeout_s:.0f}s"}
    except Exception as exc:
        return {"status": "error", "threads": threads, "error": str(exc)[:300]}
    finally:
        try:
            x_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Optional NVIDIA cuDSS General Unsymmetric ("G") Batch Runner (via gpu_lock)
# ---------------------------------------------------------------------------

JULIA_CUDSS_UNSYM_SRC = r"""
using LinearAlgebra, SparseArrays, CUDA, CUDSS, Printf

BLAS.set_num_threads(1)

function _json_escape(s::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in s
        if c == '"' ; print(io, "\\\"")
        elseif c == '\\' ; print(io, "\\\\")
        elseif c == '\n' ; print(io, "\\n")
        elseif c == '\r' ; print(io, "\\r")
        elseif c == '\t' ; print(io, "\\t")
        elseif UInt32(c) < 0x20 ; @printf(io, "\\u%04x", UInt32(c))
        else ; print(io, c)
        end
    end
    print(io, '"')
    return String(take!(io))
end

function to_json(v)
    if v === nothing ; return "null"
    elseif v isa Bool ; return v ? "true" : "false"
    elseif v isa Integer ; return string(v)
    elseif v isa AbstractFloat ; return (isnan(v) || isinf(v)) ? "null" : repr(Float64(v))
    elseif v isa AbstractString ; return _json_escape(v)
    elseif v isa AbstractVector || v isa Tuple ; return "[" * join((to_json(x) for x in v), ", ") * "]"
    elseif v isa AbstractDict
        return "{" * join((_json_escape(string(k)) * ": " * to_json(val) for (k, val) in v), ", ") * "}"
    else ; return _json_escape(string(v))
    end
end

function load_mtx_general(path::AbstractString)
    open(path, "r") do io
        hdr = split(lowercase(strip(readline(io))))
        length(hdr) >= 5 && hdr[1] == "%%matrixmarket" || error("bad header")
        field = hdr[4]
        sym = hdr[5]
        dim_line = ""
        while !eof(io)
            ln = strip(readline(io))
            if !isempty(ln) && !startswith(ln, "%")
                dim_line = ln
                break
            end
        end
        dims = split(dim_line)
        nrows = parse(Int, dims[1])
        ncols = parse(Int, dims[2])
        nnz_in = parse(Int, dims[3])
        nrows == ncols || error("non-square")
        n = nrows
        I = Vector{Int}()
        J = Vector{Int}()
        V = Vector{Float64}()
        sizehint!(I, sym == "general" ? nnz_in : 2 * nnz_in)
        sizehint!(J, sym == "general" ? nnz_in : 2 * nnz_in)
        sizehint!(V, sym == "general" ? nnz_in : 2 * nnz_in)
        for _ in 1:nnz_in
            ln = strip(readline(io))
            while isempty(ln) || startswith(ln, "%")
                ln = strip(readline(io))
            end
            p = split(ln)
            r = parse(Int, p[1])
            c = parse(Int, p[2])
            v = field == "pattern" ? 1.0 : parse(Float64, p[3])
            push!(I, r); push!(J, c); push!(V, v)
            if r != c && sym == "symmetric"
                push!(I, c); push!(J, r); push!(V, v)
            elseif r != c && sym == "skew-symmetric"
                push!(I, c); push!(J, r); push!(V, -v)
            end
        end
        return sparse(I, J, V, n, n)
    end
end

function sparse_inf_norm(A::SparseMatrixCSC{Float64, Int})
    n = size(A, 1)
    rs = zeros(Float64, n)
    rows = rowvals(A); vals = nonzeros(A)
    @inbounds for col in 1:n, idx in nzrange(A, col)
        rs[rows[idx]] += abs(vals[idx])
    end
    return isempty(rs) ? 0.0 : maximum(rs)
end

function run_one(path::String, repeats::Int, refactor_iters::Int)
    mat = first(splitext(basename(path)))
    try
        A = load_mtx_general(path)
        n = size(A, 1)
        nnz_a = nnz(A)
        x_true = [sin(0.7 * (i - 1) + 1.0) + 0.5 * cos(0.3 * (i - 1)) for i in 1:n]
        b = A * x_true
        a_inf = sparse_inf_norm(A)

        # cuDSS takes CSR; CSR of A == CSC of A^T.
        At = SparseMatrixCSC{Float64, Int32}(transpose(A))
        d_rowptr = CUDA.CuVector{Int32}(At.colptr)
        d_colval = CUDA.CuVector{Int32}(At.rowval)
        d_nzval  = CUDA.CuVector{Float64}(At.nzval)
        d_b = CUDA.CuVector{Float64}(b)
        d_x = CUDA.zeros(Float64, n)
        CUDA.synchronize()

        ana_ms_v = Float64[]
        fac_ms_v = Float64[]
        slv_ms_v = Float64[]
        ref_ms_v = Float64[]
        x_host = zeros(Float64, n)
        nnz_lu = 0
        info = 0

        eff_rep = max(1, repeats)
        pass_i = 0
        while pass_i < 1 + eff_rep
            is_warm = (pass_i == 0)
            is_last = (!is_warm) && (pass_i == eff_rep)
            solver = CUDSS.CudssSolver(d_rowptr, d_colval, d_nzval, "G", 'F')
            CUDSS.cudss_set(solver, "ir_n_steps", 2)
            x_m = CUDSS.CudssMatrix(d_x)
            b_m = CUDSS.CudssMatrix(d_b)

            CUDA.synchronize()
            t0 = time_ns()
            CUDSS.cudss("analysis", solver, x_m, b_m; asynchronous=false)
            CUDA.synchronize()
            t1 = time_ns()
            CUDSS.cudss("factorization", solver, x_m, b_m; asynchronous=false)
            CUDA.synchronize()
            t2 = time_ns()
            CUDSS.cudss("solve", solver, x_m, b_m; asynchronous=false)
            CUDA.synchronize()
            t3 = time_ns()

            info = Int(CUDSS.cudss_get(solver, "info"))
            ana_ms = (t1 - t0) / 1e6
            fac_ms = (t2 - t1) / 1e6
            slv_ms = (t3 - t2) / 1e6
            if is_warm
                if (ana_ms + fac_ms + slv_ms) > 5000.0
                    eff_rep = 1
                end
            else
                push!(ana_ms_v, ana_ms)
                push!(fac_ms_v, fac_ms)
                push!(slv_ms_v, slv_ms)
                nnz_lu = Int(CUDSS.cudss_get(solver, "lu_nnz"))
                x_host = Array(d_x)
                if is_last && refactor_iters > 0 && info == 0
                    k_ref = fac_ms > 2000.0 ? 1 : refactor_iters
                    for _ in 1:k_ref
                        CUDA.synchronize()
                        tr0 = time_ns()
                        CUDSS.cudss("refactorization", solver, x_m, b_m; asynchronous=false)
                        CUDA.synchronize()
                        push!(ref_ms_v, (time_ns() - tr0) / 1e6)
                    end
                end
            end
            pass_i += 1
        end

        sort!(ana_ms_v); sort!(fac_ms_v); sort!(slv_ms_v); sort!(ref_ms_v)
        med(v) = isempty(v) ? nothing : v[div(length(v) + 1, 2)]
        ana_med = med(ana_ms_v); fac_med = med(fac_ms_v); slv_med = med(slv_ms_v)
        ref_med = med(ref_ms_v)

        if all(isfinite, x_host)
            r = A * x_host .- b
            r_inf = maximum(abs, r)
            x_inf = maximum(abs, x_host)
            b_inf = maximum(abs, b)
            denom = a_inf * x_inf + b_inf
            berr = denom > 0.0 ? r_inf / denom : (r_inf == 0.0 ? 0.0 : Inf)
            xt_inf = maximum(abs, x_true)
            rel_x = xt_inf > 0.0 ? maximum(abs, x_host .- x_true) / xt_inf : 0.0
        else
            berr = Inf; rel_x = Inf
        end

        return Dict{String, Any}(
            "matrix" => mat,
            "n" => n,
            "nnz_a" => nnz_a,
            "threads" => 1,
            "status" => (info == 0 && isfinite(berr)) ? "ok" : "factor_error",
            "analyze_ms" => ana_med,
            "factor_ms" => fac_med,
            "refactor_ms" => ref_med,
            "refactor_iters" => length(ref_ms_v),
            "solve_ms" => slv_med,
            "total_ms" => ana_med + fac_med + slv_med,
            "nnz_lu" => nnz_lu,
            "ir_iters" => 2,
            "backward_error" => berr,
            "rel_err_x" => rel_x,
            "error" => info == 0 ? "" : "cudss info=$info",
        )
    catch e
        return Dict{String, Any}(
            "matrix" => mat,
            "threads" => 1,
            "status" => "error",
            "error" => sprint(showerror, e),
        )
    finally
        try
            GC.gc()
            CUDA.reclaim()
        catch
        end
    end
end

out_path = ARGS[1]
repeats = parse(Int, ARGS[2])
ref_iters = parse(Int, ARGS[3])
mtx_paths = ARGS[4:end]

if !CUDA.functional()
    open(out_path, "w") do io
        for p in mtx_paths
            println(io, to_json(Dict("matrix" => first(splitext(basename(p))), "status" => "unavailable", "error" => "CUDA not functional")))
        end
    end
    exit(0)
end

open(out_path, "w") do io
    for p in mtx_paths
        res = run_one(p, repeats, ref_iters)
        println(io, to_json(res))
        flush(io)
    end
end
"""


def _parse_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
            if "matrix" in obj:
                out[str(obj["matrix"])] = obj
        except json.JSONDecodeError:
            continue
    return out


def run_cudss_batch_locked(
    mtx_paths: list[Path],
    *,
    repeats: int = 3,
    refactor_iters: int = 3,
    timeout_s: float = 300.0,
) -> dict[str, dict[str, Any]]:
    """Run NVIDIA cuDSS general unsymmetric (`"G"`) via Julia under `gpu_lock.py`.

    Streams JSONL results incrementally so a single hanging/OOM matrix never loses earlier
    matrices; if a batch times out, automatically marks the culprit matrix `timeout` and
    resumes the remaining matrices cleanly.
    """
    jl_exe = find_julia_exe()
    if jl_exe is None or not DEFAULT_JULIA_PROJECT.is_dir() or not GPU_LOCK_SCRIPT.is_file():
        return {
            p.stem: {
                "matrix": p.stem,
                "threads": 1,
                "status": "unavailable",
                "error": "Julia CUDSS.jl environment or gpu_lock.py not found",
            }
            for p in mtx_paths
        }

    all_results: dict[str, dict[str, Any]] = {}
    remaining = list(mtx_paths)
    env = os.environ.copy()
    env["JULIA_DEPOT_PATH"] = DEFAULT_JULIA_DEPOT
    env["JULIA_NUM_THREADS"] = "1"
    env["JULIA_IMAGE_THREADS"] = "1"
    env["JULIA_NUM_GC_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("CUDA_VISIBLE_DEVICES", None)

    with tempfile.TemporaryDirectory(prefix="cudss_unsym_") as tmpdir:
        tmp = Path(tmpdir)
        jl_script = tmp / "run_cudss_unsym.jl"
        jl_script.write_text(JULIA_CUDSS_UNSYM_SRC, encoding="utf-8")

        attempt = 0
        while remaining:
            attempt += 1
            # Process in manageable chunks of up to 20 matrices so per-chunk timeout stays tight
            chunk = remaining[:20]
            remaining = remaining[20:]
            out_jsonl = tmp / f"out_{attempt}.jsonl"
            chunk_timeout = min(timeout_s, max(90.0, 25.0 * len(chunk)))

            cmd = [
                "uv",
                "run",
                "--no-project",
                "python",
                str(GPU_LOCK_SCRIPT),
                "--owner",
                "lab-native-lu",
                "--",
                str(jl_exe),
                "--startup-file=no",
                "--compiled-modules=existing",
                f"--project={DEFAULT_JULIA_PROJECT}",
                str(jl_script),
                str(out_jsonl),
                str(repeats),
                str(refactor_iters),
                *[str(p) for p in chunk],
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=chunk_timeout,
                    env=env,
                )
                parsed = _parse_jsonl(out_jsonl)
                all_results.update(parsed)
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
                    missing = [p for p in chunk if p.stem not in parsed]
                    if missing:
                        # Mark first unfinished matrix as crash/OOM and retry the rest
                        all_results[missing[0].stem] = {
                            "matrix": missing[0].stem,
                            "threads": 1,
                            "status": "error",
                            "error": err,
                        }
                        remaining = missing[1:] + remaining
            except subprocess.TimeoutExpired:
                parsed = _parse_jsonl(out_jsonl)
                all_results.update(parsed)
                missing = [p for p in chunk if p.stem not in parsed]
                if missing:
                    all_results[missing[0].stem] = {
                        "matrix": missing[0].stem,
                        "threads": 1,
                        "status": "timeout",
                        "error": f"cuDSS chunk timed out after {chunk_timeout:.0f}s",
                    }
                    remaining = missing[1:] + remaining

    return all_results


# ---------------------------------------------------------------------------
# Subprocess Isolation & Manifest Sweep
# ---------------------------------------------------------------------------


def run_python_solver_isolated(
    mtx_path: Path,
    *,
    solver: str,
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 3,
    adaptive_sec: float = 5.0,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        str(mtx_path),
        "--solver",
        solver,
        "--repeats",
        str(repeats),
        "--warmup",
        str(warmup),
        "--refactor-iters",
        str(refactor_iters),
        "--adaptive-sec",
        str(adaptive_sec),
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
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
            return {"status": "crash", "threads": 1, "error": err}
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        return json.loads(lines[-1])
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "threads": 1, "error": f"timed out after {timeout_s:.0f}s"}
    except Exception as exc:
        return {"status": "error", "threads": 1, "error": str(exc)[:300]}


def run_manifest_sweep(
    entries: list[dict[str, Any]],
    *,
    solvers: list[str],
    timeout_s: float,
    repeats: int,
    warmup: int,
    refactor_iters: int,
    adaptive_sec: float,
    run_tag: str,
    csv_out: Path,
    faer_bin: Path | None = None,
) -> list[dict[str, Any]]:
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    faer_exe = find_faer_bin(faer_bin)

    cudss_results: dict[str, dict[str, Any]] = {}
    if "cudss" in solvers:
        existing_paths = [e["path"] for e in entries if e["path"].exists()]
        if existing_paths:
            print(
                f"=== Running cuDSS (RTX 3070 via gpu_lock.py) on {len(existing_paths)} matrices ===",
                flush=True,
            )
            cudss_results = run_cudss_batch_locked(
                existing_paths,
                repeats=repeats,
                refactor_iters=refactor_iters,
                timeout_s=max(120.0, timeout_s * max(1, len(existing_paths) // 2)),
            )

    rows_written: list[dict[str, Any]] = []
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=mpb.CSV_COLUMNS)
        writer.writeheader()
        f.flush()

        for idx, entry in enumerate(entries, start=1):
            mtx_path = entry["path"]
            for solver in solvers:
                threads = 1
                if solver.startswith("faer_"):
                    try:
                        threads = int(solver.split("_")[1].rstrip("t"))
                    except Exception:
                        threads = 8

                if not mtx_path.exists():
                    res = {"status": "missing", "error": f"file not found: {mtx_path}"}
                elif solver in ("scipy_superlu", "umfpack", "klu"):
                    res = run_python_solver_isolated(
                        mtx_path,
                        solver=solver,
                        repeats=repeats,
                        warmup=warmup,
                        refactor_iters=refactor_iters,
                        adaptive_sec=adaptive_sec,
                        timeout_s=timeout_s,
                    )
                elif solver.startswith("faer"):
                    if faer_exe is None:
                        res = {
                            "status": "unavailable",
                            "error": "faer_baseline binary not built",
                        }
                    else:
                        res = run_faer_isolated(
                            mtx_path,
                            faer_bin=faer_exe,
                            threads=threads,
                            repeats=repeats,
                            warmup=warmup,
                            refactor_iters=refactor_iters,
                            adaptive_sec=adaptive_sec,
                            timeout_s=timeout_s,
                        )
                elif solver == "cudss":
                    res = cudss_results.get(
                        entry["matrix"],
                        {"status": "unavailable", "error": "no cuDSS result"},
                    )
                else:
                    res = {"status": "error", "error": f"unknown solver '{solver}'"}

                row = mpb.format_csv_row(
                    entry,
                    res,
                    run_tag=run_tag,
                    solver_label=solver,
                    precision="fp64",
                    threads=threads,
                )
                writer.writerow(row)
                f.flush()
                rows_written.append(row)
                print(
                    f"[{idx:3d}/{len(entries)}] {entry['matrix']:22s} {solver:15s} "
                    f"status={row['status']:8s} tot={row['total_ms']:>9s}ms "
                    f"(ana={row['analyze_ms']:>8s} fac={row['factor_ms']:>9s} "
                    f"ref={row['refactor_ms']:>9s} slv={row['solve_ms']:>7s}) "
                    f"berr={row['backward_error']:>9s} {row['bwd_grade']:4s}",
                    flush=True,
                )
    return rows_written


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unsymmetric sparse LU baselines (SuperLU, UMFPACK, KLU, faer, optional cuDSS)"
    )
    ap.add_argument("--probe", action="store_true", help="Probe available solvers and print JSON")
    ap.add_argument("--single", type=Path, help="Run a single .mtx file and print JSON")
    ap.add_argument(
        "--solver",
        type=str,
        default="scipy_superlu",
        choices=["scipy_superlu", "umfpack", "klu"],
    )
    ap.add_argument("--manifest", type=Path, help="Path to manifest_unsym_100.json")
    ap.add_argument("--tier", type=str, default="all")
    ap.add_argument("--matrices", type=str, default="")
    ap.add_argument("--domain", type=str, default="")
    ap.add_argument(
        "--solvers",
        type=str,
        default="scipy_superlu,umfpack,klu,faer_8t",
        help="Comma-separated solvers: scipy_superlu,umfpack,klu,faer_8t,faer_1t,cudss",
    )
    ap.add_argument("--faer-bin", type=Path, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--refactor-iters", type=int, default=3)
    ap.add_argument("--adaptive-sec", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--run-tag", type=str, default="dev_unsealed")
    ap.add_argument("--csv-out", type=Path)
    args = ap.parse_args()

    if args.probe:
        print(json.dumps(probe_available_baselines(), indent=2))
        return

    if args.single:
        if args.solver == "scipy_superlu":
            res = solve_scipy_superlu(
                args.single,
                repeats=args.repeats,
                warmup=args.warmup,
                adaptive_sec=args.adaptive_sec,
            )
        else:
            res = solve_kvxopt_lu(
                args.single,
                backend=args.solver,
                repeats=args.repeats,
                warmup=args.warmup,
                refactor_iters=args.refactor_iters,
                adaptive_sec=args.adaptive_sec,
            )
        print(json.dumps(res))
        return

    if args.manifest:
        if not args.csv_out:
            raise SystemExit("--csv-out is required with --manifest")
        entries = mpb.load_manifest_entries(
            args.manifest, tier=args.tier, matrices=args.matrices, domain=args.domain
        )
        solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
        run_manifest_sweep(
            entries,
            solvers=solvers,
            timeout_s=args.timeout,
            repeats=args.repeats,
            warmup=args.warmup,
            refactor_iters=args.refactor_iters,
            adaptive_sec=args.adaptive_sec,
            run_tag=args.run_tag,
            csv_out=args.csv_out,
            faer_bin=args.faer_bin,
        )
        return

    ap.print_help()


if __name__ == "__main__":
    main()
