#!/usr/bin/env python3
"""Reproducible End-to-End Python Changing-Values Refactor Benchmark for `native-lu`.

Compares three workflows over 10 changing-value linear solves (including Python
array update, CSC handling, factorization/refactorization, and solve costs):
  1. `scipy_splu_rebuild`     : SciPy `scipy.sparse.linalg.splu` rebuilt each iteration
  2. `native_lu_rebuild_{1,8}t` : `native_lu.splu` rebuilt each iteration (1T & 8T)
  3. `native_lu_refactor_{1,8}t`: `native_lu.splu` analyzed once + `lu.refactor` (1T & 8T)

Benchmarked workloads:
  - Deterministic generated 2D nonsymmetric convection-diffusion Jacobian family
    (`gen_convdiff_50x50`, `gen_convdiff_100x100`, `gen_convdiff_200x200`, `gen_convdiff_300x300`)
  - All 22 chemical-process matrices (`domain == "chem"`) from `benches/manifest_unsym_100.json`

Usage:
    uv run --no-project --with numpy --with scipy python benches/bench_python_refactor.py \
        --csv-out benches/results_python_refactor.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as spla

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
REPO_PYTHON = REPO_DIR / "python"
if REPO_PYTHON.is_dir() and str(REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(REPO_PYTHON))

import native_lu  # noqa: E402


CSV_FIELDS = [
    "family",
    "matrix",
    "n",
    "nnz",
    "method",
    "threads",
    "n_steps",
    "status",
    "full_loop_ms",
    "cold_iter_ms",
    "subseq_mean_ms",
    "subseq_median_ms",
    "max_berr",
    "openblas_threads",
    "mkl_threads",
    "omp_threads",
    "platform",
    "error",
]


def normwise_berr(A: sp.csc_matrix, x: np.ndarray, b: np.ndarray, a_inf: float) -> float:
    r_inf = float(np.max(np.abs(A @ x - b)))
    x_inf = float(np.max(np.abs(x)))
    b_inf = float(np.max(np.abs(b)))
    denom = a_inf * x_inf + b_inf
    return 0.0 if denom == 0.0 else r_inf / denom


def build_convdiff_base(grid: int) -> sp.csc_matrix:
    n = grid * grid
    idx = np.arange(n, dtype=np.int32)
    i = idx % grid
    j = idx // grid
    local_mod = 1.0 + 0.15 * np.sin(0.13 * idx)

    rows_list = [idx]
    cols_list = [idx]
    vals_list = [4.5 * local_mod]

    m = i > 0
    rows_list.append(idx[m] - 1)
    cols_list.append(idx[m])
    vals_list.append(-1.0 - 0.75 * local_mod[m])

    m = i + 1 < grid
    rows_list.append(idx[m] + 1)
    cols_list.append(idx[m])
    vals_list.append(-1.0 + 0.75 * local_mod[m])

    m = j > 0
    rows_list.append(idx[m] - grid)
    cols_list.append(idx[m])
    vals_list.append(-1.0 + 0.45 * local_mod[m])

    m = j + 1 < grid
    rows_list.append(idx[m] + grid)
    cols_list.append(idx[m])
    vals_list.append(-1.0 - 0.45 * local_mod[m])

    A = sp.csc_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n, n),
        dtype=np.float64,
    )
    A.sum_duplicates()
    A.sort_indices()
    return A


def generate_step_values(base_data: np.ndarray, n_steps: int, amp: float = 0.02) -> list[np.ndarray]:
    """Deterministic non-uniform value perturbations on fixed CSC sparsity pattern."""
    nnz = base_data.size
    pos = np.arange(nnz, dtype=np.float64)
    steps: list[np.ndarray] = [base_data.copy()]
    for k in range(1, n_steps):
        # Smooth, non-uniform per-entry scaling in [1 - amp, 1 + amp]
        mult = 1.0 + amp * np.sin(0.37 * pos + 1.13 * k)
        steps.append(np.ascontiguousarray(base_data * mult, dtype=np.float64))
    return steps


def make_rhs_sequence(
    base_csc: sp.csc_matrix, step_vals: list[np.ndarray]
) -> tuple[list[np.ndarray], list[float]]:
    n = base_csc.shape[0]
    idx = np.arange(n, dtype=np.float64)
    b_list: list[np.ndarray] = []
    a_inf_list: list[float] = []
    for k, vals in enumerate(step_vals):
        Ak = sp.csc_matrix((vals, base_csc.indices, base_csc.indptr), shape=base_csc.shape, copy=False)
        x_true = np.sin(0.7 * idx + 1.0 + 0.25 * k) + 0.5 * np.cos(0.3 * idx)
        b_list.append(np.ascontiguousarray(Ak @ x_true, dtype=np.float64))
        a_inf_list.append(float(sp.linalg.norm(Ak, np.inf)))
    return b_list, a_inf_list


def run_method(
    method: str,
    threads: int,
    base_csc: sp.csc_matrix,
    step_vals: list[np.ndarray],
    b_list: list[np.ndarray],
    a_inf_list: list[float],
    *,
    loop_timeout_s: float = 60.0,
) -> dict[str, Any]:
    n_steps = len(step_vals)
    indptr = base_csc.indptr
    indices = base_csc.indices
    shape = base_csc.shape

    iter_ms: list[float] = []
    sols: list[np.ndarray] = []
    status = "OK"
    err_msg = ""

    t_loop0 = time.perf_counter()
    try:
        if method == "scipy_splu_rebuild":
            for k in range(n_steps):
                if time.perf_counter() - t_loop0 > loop_timeout_s:
                    status = "TIMEOUT"
                    err_msg = f"exceeded {loop_timeout_s:.1f}s loop budget at step {k}"
                    break
                t0 = time.perf_counter()
                Ak = sp.csc_matrix((step_vals[k], indices, indptr), shape=shape, copy=False)
                lu = spla.splu(Ak)
                xk = lu.solve(b_list[k])
                iter_ms.append((time.perf_counter() - t0) * 1e3)
                sols.append(xk)
        elif method.startswith("native_lu_rebuild"):
            for k in range(n_steps):
                if time.perf_counter() - t_loop0 > loop_timeout_s:
                    status = "TIMEOUT"
                    err_msg = f"exceeded {loop_timeout_s:.1f}s loop budget at step {k}"
                    break
                t0 = time.perf_counter()
                Ak = sp.csc_matrix((step_vals[k], indices, indptr), shape=shape, copy=False)
                with native_lu.splu(Ak, num_threads=threads) as lu:
                    xk = lu.solve(b_list[k])
                iter_ms.append((time.perf_counter() - t0) * 1e3)
                sols.append(xk)
        elif method.startswith("native_lu_refactor"):
            t0 = time.perf_counter()
            A0 = sp.csc_matrix((step_vals[0], indices, indptr), shape=shape, copy=False)
            with native_lu.splu(A0, num_threads=threads) as lu:
                x0 = lu.solve(b_list[0])
                iter_ms.append((time.perf_counter() - t0) * 1e3)
                sols.append(x0)
                for k in range(1, n_steps):
                    if time.perf_counter() - t_loop0 > loop_timeout_s:
                        status = "TIMEOUT"
                        err_msg = f"exceeded {loop_timeout_s:.1f}s loop budget at step {k}"
                        break
                    tk = time.perf_counter()
                    lu.refactor(step_vals[k])
                    xk = lu.solve(b_list[k])
                    iter_ms.append((time.perf_counter() - tk) * 1e3)
                    sols.append(xk)
        else:
            raise ValueError(f"Unknown method: {method}")
    except Exception as exc:
        status = "ERROR"
        err_msg = f"{type(exc).__name__}: {exc}"

    full_loop_ms = (time.perf_counter() - t_loop0) * 1e3

    max_berr = float("nan")
    if status == "OK" and len(sols) == n_steps:
        berrs = []
        for k in range(n_steps):
            if not np.all(np.isfinite(sols[k])):
                status = "FAIL_NONFINITE"
                err_msg = f"non-finite solution at step {k}"
                break
            Ak = sp.csc_matrix((step_vals[k], indices, indptr), shape=shape, copy=False)
            berrs.append(normwise_berr(Ak, sols[k], b_list[k], a_inf_list[k]))
        if status == "OK":
            max_berr = max(berrs)
            if max_berr > 1e-10:
                status = "FAIL_BERR"
                err_msg = f"max_berr={max_berr:.3e} > 1e-10"

    cold_ms = iter_ms[0] if iter_ms else float("nan")
    subseq = iter_ms[1:] if len(iter_ms) > 1 else []
    subseq_mean = statistics.fmean(subseq) if subseq else float("nan")
    subseq_med = statistics.median(subseq) if subseq else float("nan")

    return {
        "status": status,
        "full_loop_ms": round(full_loop_ms, 4),
        "cold_iter_ms": round(cold_ms, 4) if math.isfinite(cold_ms) else "",
        "subseq_mean_ms": round(subseq_mean, 4) if math.isfinite(subseq_mean) else "",
        "subseq_median_ms": round(subseq_med, 4) if math.isfinite(subseq_med) else "",
        "max_berr": f"{max_berr:.3e}" if math.isfinite(max_berr) else "",
        "error": err_msg,
    }


def load_chem_matrices(manifest_path: Path) -> list[tuple[str, sp.csc_matrix]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[tuple[str, sp.csc_matrix]] = []
    for entry in data["matrices"]:
        if entry.get("domain") != "chem":
            continue
        name = entry["name"]
        mtx_path = REPO_DIR / entry["mtx_path"]
        if not mtx_path.is_file():
            alt = BENCH_DIR / entry["file"]
            if alt.is_file():
                mtx_path = alt
            else:
                raise FileNotFoundError(f"Missing chemical matrix {name}: {mtx_path}")
        mat = sio.mmread(str(mtx_path))
        csc = sp.csc_matrix(mat, dtype=np.float64)
        csc.sum_duplicates()
        csc.sort_indices()
        out.append((name, csc))
    return out


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def print_summary(rows: list[dict[str, Any]]) -> None:
    by_mat: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_mat.setdefault(r["matrix"], {})[r["method"]] = r

    for fam in ("generated_jacobian", "chem_22"):
        fam_mats = [m for m, d in by_mat.items() if next(iter(d.values()))["family"] == fam]
        print(f"\n=== Summary: {fam} ({len(fam_mats)} matrices, 10 changing-value solves) ===")
        for ref_method in ("native_lu_refactor_8t", "native_lu_refactor_1t"):
            for base_method in ("scipy_splu_rebuild", "native_lu_rebuild_8t", "native_lu_rebuild_1t"):
                if ref_method.endswith("1t") and base_method.endswith("8t"):
                    continue
                if ref_method.endswith("8t") and base_method.endswith("1t"):
                    continue
                ratios = []
                ref_sum = 0.0
                base_sum = 0.0
                wins = 0
                slow_cases = []
                for m in fam_mats:
                    rm = by_mat[m].get(ref_method)
                    bm = by_mat[m].get(base_method)
                    if not rm or not bm or rm["status"] != "OK" or bm["status"] != "OK":
                        continue
                    rt = float(rm["full_loop_ms"])
                    bt = float(bm["full_loop_ms"])
                    ratio = bt / rt
                    ratios.append(ratio)
                    ref_sum += rt
                    base_sum += bt
                    if ratio > 1.0:
                        wins += 1
                    else:
                        slow_cases.append((m, ratio, rt, bt))
                if ratios:
                    gm = geomean(ratios)
                    w = base_sum / ref_sum if ref_sum > 0 else float("nan")
                    med = statistics.median(ratios)
                    print(
                        f"  {ref_method} vs {base_method}: n={len(ratios)}/{len(fam_mats)} "
                        f"G={gm:.2f}x W={w:.2f}x med={med:.2f}x wins={wins}/{len(ratios)} "
                        f"(sum {ref_sum/1e3:.2f}s vs {base_sum/1e3:.2f}s)"
                    )
                    if slow_cases:
                        slow_cases.sort(key=lambda t: t[1])
                        worst = ", ".join(f"{m} ({r:.2f}x)" for m, r, _, _ in slow_cases[:5])
                        print(f"    slow cases (<1.0x): {worst}")


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end Python changing-values refactor benchmark.")
    ap.add_argument("--manifest", type=Path, default=BENCH_DIR / "manifest_unsym_100.json")
    ap.add_argument("--csv-out", type=Path, default=BENCH_DIR / "results_python_refactor.csv")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--loop-timeout", type=float, default=60.0)
    ap.add_argument("--skip-chem", action="store_true")
    args = ap.parse_args()

    # Record active BLAS thread env vars
    openblas_t = os.environ.get("OPENBLAS_NUM_THREADS", "unset")
    mkl_t = os.environ.get("MKL_NUM_THREADS", "unset")
    omp_t = os.environ.get("OMP_NUM_THREADS", "unset")
    plat = f"{platform.system()}-{platform.machine()}"

    print(
        f"[bench_python_refactor] native_lu={native_lu.version()} simd={native_lu.simd_level()} "
        f"lib={native_lu.loaded_library_path()}",
        flush=True,
    )
    print(
        f"[bench_python_refactor] BLAS env: OPENBLAS={openblas_t}, MKL={mkl_t}, OMP={omp_t}, platform={plat}",
        flush=True,
    )

    workloads: list[tuple[str, str, sp.csc_matrix]] = []
    for grid in (50, 100, 200, 300):
        workloads.append(("generated_jacobian", f"gen_convdiff_{grid}x{grid}", build_convdiff_base(grid)))

    if not args.skip_chem:
        for name, csc in load_chem_matrices(args.manifest):
            workloads.append(("chem_22", name, csc))

    methods = [
        ("scipy_splu_rebuild", 1),
        ("native_lu_rebuild_1t", 1),
        ("native_lu_refactor_1t", 1),
        ("native_lu_rebuild_8t", 8),
        ("native_lu_refactor_8t", 8),
    ]

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for idx_w, (family, name, base_csc) in enumerate(workloads, 1):
            n = base_csc.shape[0]
            nnz = int(base_csc.nnz)
            step_vals = generate_step_values(base_csc.data, args.n_steps, amp=0.02)
            b_list, a_inf_list = make_rhs_sequence(base_csc, step_vals)
            print(f"[{idx_w:02d}/{len(workloads):02d}] {family}/{name} (n={n}, nnz={nnz})", flush=True)

            # Warm up once on the first matrix to avoid one-time FFI/pool init skew
            if idx_w == 1:
                with native_lu.splu(base_csc, num_threads=8) as _w:
                    _w.solve(b_list[0])
                spla.splu(base_csc).solve(b_list[0])

            for method, threads in methods:
                res = run_method(
                    method,
                    threads,
                    base_csc,
                    step_vals,
                    b_list,
                    a_inf_list,
                    loop_timeout_s=args.loop_timeout,
                )
                row = {
                    "family": family,
                    "matrix": name,
                    "n": n,
                    "nnz": nnz,
                    "method": method,
                    "threads": threads,
                    "n_steps": args.n_steps,
                    "status": res["status"],
                    "full_loop_ms": res["full_loop_ms"],
                    "cold_iter_ms": res["cold_iter_ms"],
                    "subseq_mean_ms": res["subseq_mean_ms"],
                    "subseq_median_ms": res["subseq_median_ms"],
                    "max_berr": res["max_berr"],
                    "openblas_threads": openblas_t,
                    "mkl_threads": mkl_t,
                    "omp_threads": omp_t,
                    "platform": plat,
                    "error": res["error"],
                }
                writer.writerow(row)
                f.flush()
                all_rows.append(row)
                print(
                    f"    {method:24s} {row['status']:8s} loop={row['full_loop_ms']:9.2f}ms "
                    f"cold={str(row['cold_iter_ms']):>8s}ms sub_med={str(row['subseq_median_ms']):>8s}ms "
                    f"berr={row['max_berr']}",
                    flush=True,
                )

    print_summary(all_rows)
    print(f"\nSaved CSV: {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
