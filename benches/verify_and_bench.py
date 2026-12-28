"""Unified External Verification & Fair Head-to-Head Benchmark Harness for `native-lu`.

Runs and compares:
  - `native-lu-bench` (1T FP64, 8T FP64, optional 8T FP32-IR, 10-iteration refactor timing)
  - Intel MKL PARDISO 8T (`mtype = 11`, `iparm[1] = 3`, MC64 matching + scaling + IR)
  - SciPy / SuperLU (`scipy.sparse.linalg.splu`, 1T)
  - SuiteSparse UMFPACK (`kvxopt.umfpack`, 1T)
  - SuiteSparse KLU (`kvxopt.klu`, 1T, BTF + Gilbert-Peierls)
  - `faer` 0.24.4 Sparse LU (`faer_baseline`, 8T)
  - Optional NVIDIA cuDSS (`"G"`, RTX 3070 via `gpu_lock.py`)

Strict zero-cheating verification:
  - Shared deterministic RHS: `x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i)`, `b = A * x_true`
  - Every Rust solver (`native-lu-bench`, `faer_baseline`) dumps raw little-endian float64 `x`
    via `--dump-x`, and Python independently computes exact float64 normwise backward error
    against the raw `.mtx`:
        berr = ||A x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf)
  - Grading: GOLD (<= 1e-12), PASS (<= 1e-10), FAIL (> 1e-10 or NaN/Inf/timeout/crash).
  - Incremental CSV flush after every single solver run + geometric mean speedup breakdown
    on Total, Factor, Refactor, and Solve by domain and size tier.

Usage:
    # Run baselines only on smoke_20 (e.g., before native-lu-bench is ready):
    uv run --no-project --with mkl --with numpy --with scipy --with kvxopt python benches/verify_and_bench.py \
        --manifest benches/manifest_unsym_100.json --tier smoke_20 \
        --only-baselines --baselines mkl_pardiso_8t,scipy_superlu,umfpack,klu,faer_8t \
        --run-tag dev_unsealed --csv-out benches/results_baselines_smoke20.csv

    # Run native-lu (1T, 8T, FP32-IR) and compare head-to-head against saved baseline CSV:
    uv run --no-project --with mkl --with numpy --with scipy --with kvxopt python benches/verify_and_bench.py \
        --manifest benches/manifest_unsym_100.json --tier smoke_20 \
        --only-native --include-fp32 --merge-csv benches/results_baselines_smoke20.csv \
        --run-tag dev_unsealed --csv-out benches/results_smoke20_all.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import mkl_pardiso_baseline as mpb  # noqa: E402
import scipy_baselines as sb  # noqa: E402

DEFAULT_MANIFEST = BENCH_DIR / "manifest_unsym_100.json"
DEFAULT_NATIVE_CANDIDATES = [
    REPO_DIR / "target" / "release" / "native-lu-bench.exe",
    REPO_DIR / "target" / "release" / "native-lu-bench",
    REPO_DIR / "target" / "debug" / "native-lu-bench.exe",
    REPO_DIR / "target" / "debug" / "native-lu-bench",
]


def find_native_bin(explicit: Path | None = None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit
    for p in DEFAULT_NATIVE_CANDIDATES:
        if p.is_file():
            return p
    return None


def _extract_json(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("empty stdout")
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"could not locate JSON in stdout: {text[:300]}")


def run_native_lu_isolated(
    mtx_path: Path,
    *,
    native_bin: Path,
    threads: int,
    precision: str = "fp64",
    ordering: str = "auto",
    btf: str = "auto",
    scaling: str = "auto",
    repeats: int = 3,
    warmup: int = 1,
    refactor_iters: int = 10,
    timeout_s: float = 60.0,
    force_scalar: bool = False,
    expected_simd: str | None = None,
) -> dict[str, Any]:
    """Run `native-lu-bench` in an isolated subprocess and independently verify `x` in Python float64."""
    fd, tmp_x = tempfile.mkstemp(prefix="native_lu_x_", suffix=".bin")
    os.close(fd)
    x_path = Path(tmp_x)

    cmd = [
        str(native_bin),
        "--mtx",
        str(mtx_path),
        "--threads",
        str(threads),
        "--precision",
        precision,
        "--ordering",
        ordering,
        "--btf",
        btf,
        "--scaling",
        scaling,
        "--repeats",
        str(repeats),
        "--warmup",
        str(warmup),
        "--refactor-iters",
        str(refactor_iters),
        "--dump-x",
        str(x_path),
        "--json",
    ]
    env = os.environ.copy()
    env["NATIVE_LU_THREADS"] = str(threads)
    if force_scalar:
        env["NATIVE_LU_FORCE_SCALAR"] = "1"
    else:
        env.pop("NATIVE_LU_FORCE_SCALAR", None)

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

        data = _extract_json(proc.stdout)
        status = str(data.get("status", "ok"))
        if expected_simd is not None and status == "ok":
            got_simd = str(data.get("simd", ""))
            if got_simd != expected_simd:
                return {
                    **data,
                    "status": "simd_mismatch",
                    "error": f"expected simd={expected_simd!r}, got {got_simd!r}",
                }
        nnz_l = data.get("nnz_l")
        nnz_u = data.get("nnz_u")
        if nnz_l is not None and nnz_u is not None:
            data["nnz_lu"] = int(nnz_l) + int(nnz_u)
        elif nnz_l is not None:
            data["nnz_lu"] = int(nnz_l)

        # Independent external float64 verification against raw .mtx!
        if status == "ok":
            a_csr = mpb.load_mtx_general(mtx_path)
            n = int(a_csr.shape[0])
            if not x_path.exists() or x_path.stat().st_size != n * 8:
                return {
                    **data,
                    "status": "verify_missing_x",
                    "backward_error": math.inf,
                    "error": f"--dump-x missing or wrong byte size (got {x_path.stat().st_size if x_path.exists() else 0}, expected {n * 8})",
                }
            x_vec = np.frombuffer(x_path.read_bytes(), dtype="<f8")
            x_true, b = mpb.make_deterministic_rhs(a_csr)
            ext_berr, ext_rel = mpb.compute_external_backward_error(
                a_csr, x_vec, b, x_true=x_true
            )
            data["backward_error"] = ext_berr
            data["rel_err_x"] = ext_rel
            if not math.isfinite(ext_berr):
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
# Analysis, Geometric Mean Speedups, and Domain / Size-Tier Breakdowns
# ---------------------------------------------------------------------------


def _parse_float(val: Any) -> float | None:
    if val in (None, "", "None", "null"):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _geomean(ratios: list[float]) -> float | None:
    pos = [r for r in ratios if r is not None and math.isfinite(r) and r > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(r) for r in pos) / len(pos))


def _is_verified_pass(row: dict[str, Any]) -> bool:
    return str(row.get("verified", "")).upper() == "PASS"


def _compute_speedup_vs(
    by_solver: dict[str, dict[str, dict[str, Any]]],
    num_solver: str,
    den_solver: str,
    metric: str,
    allowed_matrices: set[str] | None = None,
) -> tuple[float | None, int]:
    """Compute geometric mean of (num_solver[metric] / den_solver[metric]).

    When `den_solver` is `native_lu_8t` and `num_solver` is `mkl_pardiso_8t`,
    a value > 1.0x means `native_lu_8t` is faster than `mkl_pardiso_8t`.
    """
    m_num = by_solver.get(num_solver, {})
    m_den = by_solver.get(den_solver, {})
    ratios: list[float] = []
    for mat, r_den in m_den.items():
        if allowed_matrices is not None and mat not in allowed_matrices:
            continue
        r_num = m_num.get(mat)
        if not r_num:
            continue
        if not (_is_verified_pass(r_den) and _is_verified_pass(r_num)):
            continue
        v_num = _parse_float(r_num.get(metric))
        v_den = _parse_float(r_den.get(metric))
        if v_num is not None and v_den is not None and v_num > 0.0 and v_den > 0.0:
            ratios.append(v_num / v_den)
    return _geomean(ratios), len(ratios)


def build_markdown_report(
    rows: list[dict[str, Any]],
    *,
    primary_solver: str | None = None,
) -> str:
    by_solver: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    mat_meta: dict[str, dict[str, Any]] = {}
    solver_order: list[str] = []
    matrix_order: list[str] = []

    for r in rows:
        s = str(r["solver"])
        m = str(r["matrix"])
        if s not in by_solver:
            solver_order.append(s)
        if m not in mat_meta:
            matrix_order.append(m)
            mat_meta[m] = r
        by_solver[s][m] = r

    if primary_solver is None:
        for cand in ("native_lu_8t", "native_lu_1t", "mkl_pardiso_8t"):
            if cand in by_solver:
                primary_solver = cand
                break
        if primary_solver is None and solver_order:
            primary_solver = solver_order[0]

    lines: list[str] = []
    lines.append(f"## Benchmark Summary ({len(matrix_order)} matrices)")
    lines.append("")

    # 1. Overall solver accuracy & timing table (all 5 GeoMeans separately)
    anchor = "mkl_pardiso_8t" if "mkl_pardiso_8t" in by_solver else primary_solver
    lines.append("### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans")
    lines.append("")
    lines.append(
        f"| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | "
        f"GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | "
        f"Speedup vs {anchor} (Tot / Fac / Ref) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in solver_order:
        srows = list(by_solver[s].values())
        n_tot = len(srows)
        n_pass = sum(1 for r in srows if _is_verified_pass(r))
        n_gold = sum(1 for r in srows if str(r.get("bwd_grade", "")) == "GOLD")
        n_fail = n_tot - n_pass
        berrs_f = [
            b for b in (_parse_float(r.get("backward_error")) for r in srows if _is_verified_pass(r))
            if b is not None
        ]
        med_berr = f"{float(np.median(berrs_f)):.2e}" if berrs_f else "-"

        gm_ana = _geomean([_parse_float(r.get("analyze_ms")) or 0.0 for r in srows if _is_verified_pass(r)])
        gm_fac = _geomean([_parse_float(r.get("factor_ms")) or 0.0 for r in srows if _is_verified_pass(r)])
        gm_ref = _geomean([_parse_float(r.get("refactor_ms")) or 0.0 for r in srows if _is_verified_pass(r)])
        gm_slv = _geomean([_parse_float(r.get("solve_ms")) or 0.0 for r in srows if _is_verified_pass(r)])
        gm_tot = _geomean([_parse_float(r.get("total_ms")) or 0.0 for r in srows if _is_verified_pass(r)])

        if anchor and s != anchor:
            sp_t, n_comm = _compute_speedup_vs(by_solver, anchor, s, "total_ms")
            sp_f, _ = _compute_speedup_vs(by_solver, anchor, s, "factor_ms")
            sp_r, _ = _compute_speedup_vs(by_solver, anchor, s, "refactor_ms")
            sp_str = (
                f"{f'{sp_t:.2f}x' if sp_t else '-'} / "
                f"{f'{sp_f:.2f}x' if sp_f else '-'} / "
                f"{f'{sp_r:.2f}x' if sp_r else '-'} (n={n_comm})"
            )
        else:
            sp_str = "1.00x (ref)"

        lines.append(
            f"| {s} | {n_pass}/{n_tot} | {n_gold}/{n_tot} | {n_fail} | {med_berr} | "
            f"{f'{gm_ana:.2f}' if gm_ana else '-'} | "
            f"{f'{gm_fac:.2f}' if gm_fac else '-'} | "
            f"{f'{gm_ref:.2f}' if gm_ref else '-'} | "
            f"{f'{gm_slv:.2f}' if gm_slv else '-'} | "
            f"{f'{gm_tot:.2f}' if gm_tot else '-'} | {sp_str} |"
        )
    lines.append("")

    # 2. Head-to-head geometric mean speedup matrix for primary_solver (Overall + Large/Hard subset)
    if primary_solver and len(solver_order) > 1:
        lines.append(f"### 2. `{primary_solver}` Geometric Mean Speedup vs Each Baseline (>1.0x = `{primary_solver}` faster)")
        lines.append("")
        lines.append("| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for other in solver_order:
            if other == primary_solver:
                continue
            sp_tot, n_tot = _compute_speedup_vs(by_solver, other, primary_solver, "total_ms")
            sp_ana, _ = _compute_speedup_vs(by_solver, other, primary_solver, "analyze_ms")
            sp_fac, _ = _compute_speedup_vs(by_solver, other, primary_solver, "factor_ms")
            sp_ref, _ = _compute_speedup_vs(by_solver, other, primary_solver, "refactor_ms")
            sp_slv, _ = _compute_speedup_vs(by_solver, other, primary_solver, "solve_ms")
            lines.append(
                f"| {other} | {n_tot} | "
                f"{f'{sp_ana:.2f}x' if sp_ana else '-'} | "
                f"{f'{sp_fac:.2f}x' if sp_fac else '-'} | "
                f"{f'{sp_ref:.2f}x' if sp_ref else '-'} | "
                f"{f'{sp_slv:.2f}x' if sp_slv else '-'} | "
                f"{f'{sp_tot:.2f}x' if sp_tot else '-'} |"
            )
        lines.append("")

        # 2b. Large/Hard subset: n >= 50,000 OR mkl_factor_ms >= 50ms
        mkl_rows = by_solver.get("mkl_pardiso_8t", {})
        large_hard_mats: set[str] = set()
        for m in matrix_order:
            n_m = int(mat_meta[m].get("n") or 0)
            mkl_fac = _parse_float(mkl_rows[m].get("factor_ms")) if m in mkl_rows else None
            if n_m >= 50_000 or (mkl_fac is not None and mkl_fac >= 50.0):
                large_hard_mats.add(m)
        if large_hard_mats:
            lines.append(
                f"### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, {len(large_hard_mats)} matrices): "
                f"`{primary_solver}` Speedup (>1.0x = faster)"
            )
            lines.append("")
            lines.append("| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for other in solver_order:
                if other == primary_solver:
                    continue
                sp_tot, n_tot = _compute_speedup_vs(by_solver, other, primary_solver, "total_ms", large_hard_mats)
                sp_ana, _ = _compute_speedup_vs(by_solver, other, primary_solver, "analyze_ms", large_hard_mats)
                sp_fac, _ = _compute_speedup_vs(by_solver, other, primary_solver, "factor_ms", large_hard_mats)
                sp_ref, _ = _compute_speedup_vs(by_solver, other, primary_solver, "refactor_ms", large_hard_mats)
                sp_slv, _ = _compute_speedup_vs(by_solver, other, primary_solver, "solve_ms", large_hard_mats)
                lines.append(
                    f"| {other} | {n_tot} | "
                    f"{f'{sp_ana:.2f}x' if sp_ana else '-'} | "
                    f"{f'{sp_fac:.2f}x' if sp_fac else '-'} | "
                    f"{f'{sp_ref:.2f}x' if sp_ref else '-'} | "
                    f"{f'{sp_slv:.2f}x' if sp_slv else '-'} | "
                    f"{f'{sp_tot:.2f}x' if sp_tot else '-'} |"
                )
            lines.append("")

    # 3. Domain breakdown (Total + 5-phase speedup vs anchor)
    domains = sorted({str(mat_meta[m].get("domain") or "other") for m in matrix_order})
    if domains:
        lines.append("### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)")
        lines.append("")
        hdr = ["Domain", "Matrices", *[f"{s} (ms)" for s in solver_order]]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for dom in domains:
            dom_mats = {m for m in matrix_order if str(mat_meta[m].get("domain") or "other") == dom}
            cells = [dom, str(len(dom_mats))]
            for s in solver_order:
                vals = [
                    _parse_float(by_solver[s][m].get("total_ms"))
                    for m in dom_mats
                    if m in by_solver[s] and _is_verified_pass(by_solver[s][m])
                ]
                gm = _geomean([v for v in vals if v is not None])
                cnt = sum(1 for v in vals if v is not None)
                cells.append(f"{gm:.2f} ({cnt}/{len(dom_mats)})" if gm is not None else f"- (0/{len(dom_mats)})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

        if primary_solver and anchor and primary_solver != anchor:
            lines.append(f"### 3b. Domain 5-Phase Speedup (`{primary_solver}` vs `{anchor}`, >1.0x = faster)")
            lines.append("")
            lines.append("| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for dom in domains:
                dom_mats = {m for m in matrix_order if str(mat_meta[m].get("domain") or "other") == dom}
                sp_t, n_c = _compute_speedup_vs(by_solver, anchor, primary_solver, "total_ms", dom_mats)
                sp_a, _ = _compute_speedup_vs(by_solver, anchor, primary_solver, "analyze_ms", dom_mats)
                sp_f, _ = _compute_speedup_vs(by_solver, anchor, primary_solver, "factor_ms", dom_mats)
                sp_r, _ = _compute_speedup_vs(by_solver, anchor, primary_solver, "refactor_ms", dom_mats)
                sp_s, _ = _compute_speedup_vs(by_solver, anchor, primary_solver, "solve_ms", dom_mats)
                lines.append(
                    f"| {dom} | {n_c}/{len(dom_mats)} | "
                    f"{f'{sp_a:.2f}x' if sp_a else '-'} | "
                    f"{f'{sp_f:.2f}x' if sp_f else '-'} | "
                    f"{f'{sp_r:.2f}x' if sp_r else '-'} | "
                    f"{f'{sp_s:.2f}x' if sp_s else '-'} | "
                    f"{f'{sp_t:.2f}x' if sp_t else '-'} |"
                )
            lines.append("")

    # 4. Size tier breakdown
    tiers = [t for t in ("small", "medium", "large") if any(str(mat_meta[m].get("size_tier")) == t for m in matrix_order)]
    if tiers:
        lines.append("### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)")
        lines.append("")
        hdr = ["Size Tier", "Matrices", *[f"{s} (ms)" for s in solver_order]]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for st in tiers:
            st_mats = {m for m in matrix_order if str(mat_meta[m].get("size_tier")) == st}
            cells = [st, str(len(st_mats))]
            for s in solver_order:
                vals = [
                    _parse_float(by_solver[s][m].get("total_ms"))
                    for m in st_mats
                    if m in by_solver[s] and _is_verified_pass(by_solver[s][m])
                ]
                gm = _geomean([v for v in vals if v is not None])
                cnt = sum(1 for v in vals if v is not None)
                cells.append(f"{gm:.2f} ({cnt}/{len(st_mats)})" if gm is not None else f"- (0/{len(st_mats)})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # 5. Per-matrix table
    lines.append("### 5. Per-Matrix Results (Total ms / Grade)")
    lines.append("")
    hdr = ["Matrix", "Domain", "n", "nnz", *[f"{s} (ms)" for s in solver_order]]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
    for m in matrix_order:
        meta = mat_meta[m]
        cells = [
            m,
            str(meta.get("domain", "")),
            str(meta.get("n", "")),
            str(meta.get("nnz_a", "")),
        ]
        for s in solver_order:
            r = by_solver[s].get(m)
            if not r:
                cells.append("-")
            elif _is_verified_pass(r):
                tval = _parse_float(r.get("total_ms"))
                g = str(r.get("bwd_grade", ""))
                tag = "" if g == "GOLD" else f" [{g}]"
                cells.append(f"{tval:.1f}{tag}" if tval is not None else g)
            else:
                st = str(r.get("status", "err"))
                if st == "ok" and r.get("backward_error"):
                    cells.append(f"FAIL(berr={r['backward_error']})")
                else:
                    cells.append(f"FAIL({st})")
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Unified exact float64 external verifier and fair benchmark harness for native-lu"
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--tier", type=str, default="smoke_20", help="smoke_20, core_100, or all")
    ap.add_argument("--matrices", type=str, default="", help="Optional comma-separated matrix names")
    ap.add_argument("--domain", type=str, default="", help="Optional domain filter")
    ap.add_argument("--csv-out", type=Path, default=BENCH_DIR / "results_verify_bench.csv")
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--run-tag", type=str, default="dev_unsealed")

    ap.add_argument("--native-bin", type=Path, default=None)
    ap.add_argument("--faer-bin", type=Path, default=None)
    ap.add_argument("--native-threads", type=str, default="1,8", help="Threads for native-lu FP64")
    ap.add_argument("--include-fp32", action="store_true", help="Also benchmark native-lu --precision fp32 (8T)")
    ap.add_argument(
        "--compare-neon-scalar",
        action="store_true",
        help="Run alternating native_lu_neon_<T>t and native_lu_scalar_<T>t (requires bench-force-scalar build)",
    )
    ap.add_argument("--native-refactor-iters", type=int, default=10)
    ap.add_argument(
        "--baselines",
        type=str,
        default="mkl_pardiso_8t,scipy_superlu,umfpack,klu,faer_8t",
        help="Comma-separated baselines: mkl_pardiso_8t,mkl_pardiso_1t,scipy_superlu,umfpack,klu,faer_8t,faer_1t,cudss",
    )
    ap.add_argument("--only-baselines", action="store_true", help="Skip native-lu runs")
    ap.add_argument("--only-native", action="store_true", help="Skip baseline runs")
    ap.add_argument(
        "--merge-csv",
        type=Path,
        action="append",
        default=[],
        help="Merge existing CSV file(s) into final CSV and comparison report",
    )
    ap.add_argument("--report-only", action="store_true", help="Only build Markdown report from --merge-csv files")

    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--baseline-refactor-iters", type=int, default=3)
    ap.add_argument("--large-repeats", type=int, default=None, help="Optional repeats override for large matrices (n>=100k or nnz>=1.5M)")
    ap.add_argument("--large-refactor-iters", type=int, default=None, help="Optional refactor-iters override for large matrices")
    ap.add_argument("--adaptive-sec", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--primary-solver", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    if args.report_only:
        merged: list[dict[str, Any]] = []
        for p in args.merge_csv:
            merged.extend(_read_csv_rows(p))
        md = build_markdown_report(merged, primary_solver=args.primary_solver)
        print(md)
        if args.report_out:
            args.report_out.write_text(md + "\n", encoding="utf-8")
        return 0

    entries = mpb.load_manifest_entries(
        args.manifest, tier=args.tier, matrices=args.matrices, domain=args.domain
    )
    native_bin = find_native_bin(args.native_bin)
    faer_bin = sb.find_faer_bin(args.faer_bin)
    baselines = (
        []
        if args.only_native
        else [b.strip() for b in args.baselines.split(",") if b.strip()]
    )

    if args.dry_run:
        info = {
            "manifest": str(args.manifest),
            "tier": args.tier,
            "matrix_count": len(entries),
            "existing_mtx": sum(1 for e in entries if e["path"].exists()),
            "native_bin": str(native_bin) if native_bin else None,
            "faer_bin": str(faer_bin) if faer_bin else None,
            "baselines": baselines,
            "probe": sb.probe_available_baselines(),
        }
        print(json.dumps(info, indent=2))
        return 0

    all_rows: list[dict[str, Any]] = []
    # Keep track of pre-merged rows so final report combines everything cleanly
    merged_rows: list[dict[str, Any]] = []
    for p in args.merge_csv:
        if p.is_file():
            merged_rows.extend(_read_csv_rows(p))

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=mpb.CSV_COLUMNS)
        writer.writeheader()
        for mr in merged_rows:
            writer.writerow({k: mr.get(k, "") for k in mpb.CSV_COLUMNS})
            all_rows.append(mr)
        f.flush()

        # Optional GPU cuDSS batch (wrapped with gpu_lock.py)
        cudss_map: dict[str, dict[str, Any]] = {}
        if "cudss" in baselines:
            existing_paths = [e["path"] for e in entries if e["path"].exists()]
            if existing_paths:
                print(
                    f"=== Running cuDSS (RTX 3070 via gpu_lock.py) on {len(existing_paths)} matrices ===",
                    flush=True,
                )
                cudss_map = sb.run_cudss_batch_locked(
                    existing_paths,
                    repeats=args.repeats,
                    refactor_iters=args.baseline_refactor_iters,
                    timeout_s=max(120.0, args.timeout * max(1, len(existing_paths) // 2)),
                )

        for idx, entry in enumerate(entries, start=1):
            mtx_path = entry["path"]
            is_large_mat = (
                entry.get("size_tier") == "large"
                or int(entry.get("n") or 0) >= 100_000
                or int(entry.get("nnz_a") or 0) >= 1_500_000
            )
            eff_repeats = (
                args.large_repeats
                if (is_large_mat and args.large_repeats is not None)
                else args.repeats
            )
            eff_native_ref = (
                args.large_refactor_iters
                if (is_large_mat and args.large_refactor_iters is not None)
                else args.native_refactor_iters
            )
            eff_base_ref = (
                args.large_refactor_iters
                if (is_large_mat and args.large_refactor_iters is not None)
                else args.baseline_refactor_iters
            )

            # 1. native-lu runs
            if not args.only_baselines and native_bin is not None:
                n_threads = [int(t.strip()) for t in args.native_threads.split(",") if t.strip()]
                configs: list[tuple[str, int, str, bool, str | None]] = []
                if args.compare_neon_scalar:
                    for t in n_threads:
                        pair = [
                            (f"native_lu_neon_{t}t", t, "fp64", False, "neon"),
                            (f"native_lu_scalar_{t}t", t, "fp64", True, "scalar"),
                        ]
                        if idx % 2 == 0:
                            pair.reverse()
                        configs.extend(pair)
                else:
                    configs.extend((f"native_lu_{t}t", t, "fp64", False, None) for t in n_threads)
                if args.include_fp32:
                    t_fp32 = max(n_threads) if n_threads else 8
                    configs.append((f"native_lu_{t_fp32}t_fp32", t_fp32, "fp32", False, None))

                for label, t, prec, force_sc, exp_simd in configs:
                    if not mtx_path.exists():
                        res = {"status": "missing", "error": f"file not found: {mtx_path}"}
                    else:
                        res = run_native_lu_isolated(
                            mtx_path,
                            native_bin=native_bin,
                            threads=t,
                            precision=prec,
                            repeats=eff_repeats,
                            warmup=args.warmup,
                            refactor_iters=eff_native_ref,
                            timeout_s=args.timeout,
                            force_scalar=force_sc,
                            expected_simd=exp_simd,
                        )
                    row = mpb.format_csv_row(
                        entry,
                        res,
                        run_tag=args.run_tag,
                        solver_label=label,
                        precision=str(res.get("precision_used") or prec),
                        threads=t,
                    )
                    writer.writerow(row)
                    f.flush()
                    all_rows.append(row)
                    print(
                        f"[{idx:3d}/{len(entries)}] {entry['matrix']:22s} {label:18s} "
                        f"status={row['status']:8s} tot={row['total_ms']:>9s}ms "
                        f"(ana={row['analyze_ms']:>8s} fac={row['factor_ms']:>9s} "
                        f"ref={row['refactor_ms']:>9s} slv={row['solve_ms']:>7s}) "
                        f"berr={row['backward_error']:>9s} {row['bwd_grade']:4s}",
                        flush=True,
                    )

            # 2. External baselines
            for bname in baselines:
                t = 1
                if not mtx_path.exists():
                    res = {"status": "missing", "error": f"file not found: {mtx_path}"}
                elif bname.startswith("mkl_pardiso"):
                    par_fac = 0
                    base_part = bname
                    if "_ip24_" in bname:
                        base_part, pf_str = bname.rsplit("_ip24_", 1)
                        par_fac = int(pf_str)
                    t = int(base_part.split("_")[-1].rstrip("t")) if base_part.endswith("t") else 8
                    res = mpb.run_single_isolated(
                        mtx_path,
                        threads=t,
                        repeats=eff_repeats,
                        warmup=args.warmup,
                        refactor_iters=eff_base_ref,
                        adaptive_sec=args.adaptive_sec,
                        ordering=3,
                        par_fac=par_fac,
                        timeout_s=args.timeout,
                    )
                elif bname in ("scipy_superlu", "umfpack", "klu"):
                    res = sb.run_python_solver_isolated(
                        mtx_path,
                        solver=bname,
                        repeats=eff_repeats,
                        warmup=args.warmup,
                        refactor_iters=eff_base_ref,
                        adaptive_sec=args.adaptive_sec,
                        timeout_s=args.timeout,
                    )
                elif bname.startswith("faer"):
                    t = int(bname.split("_")[-1].rstrip("t")) if bname.endswith("t") else 8
                    if faer_bin is None:
                        res = {"status": "unavailable", "error": "faer_baseline binary not built"}
                    else:
                        res = sb.run_faer_isolated(
                            mtx_path,
                            faer_bin=faer_bin,
                            threads=t,
                            repeats=eff_repeats,
                            warmup=args.warmup,
                            refactor_iters=eff_base_ref,
                            adaptive_sec=args.adaptive_sec,
                            timeout_s=args.timeout,
                        )
                elif bname == "cudss":
                    res = cudss_map.get(
                        entry["matrix"],
                        {"status": "unavailable", "error": "no cuDSS result"},
                    )
                else:
                    res = {"status": "error", "error": f"unknown baseline '{bname}'"}

                row = mpb.format_csv_row(
                    entry,
                    res,
                    run_tag=args.run_tag,
                    solver_label=bname,
                    precision="fp64",
                    threads=t,
                )
                writer.writerow(row)
                f.flush()
                all_rows.append(row)
                print(
                    f"[{idx:3d}/{len(entries)}] {entry['matrix']:22s} {bname:18s} "
                    f"status={row['status']:8s} tot={row['total_ms']:>9s}ms "
                    f"(ana={row['analyze_ms']:>8s} fac={row['factor_ms']:>9s} "
                    f"ref={row['refactor_ms']:>9s} slv={row['solve_ms']:>7s}) "
                    f"berr={row['backward_error']:>9s} {row['bwd_grade']:4s}",
                    flush=True,
                )

    md = build_markdown_report(all_rows, primary_solver=args.primary_solver)
    print("\n" + md)
    if args.report_out:
        args.report_out.write_text(md + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
