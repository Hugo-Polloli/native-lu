"""Audit all 4 interfaces (Rust/CLI/C-ABI/Python) on structurally AND numerically singular matrices
under BOTH default options AND small_pivot_tol = 0.0 (Referee Requirement #3).

Generates temporary .mtx fixtures in audit_v10/tmp_singular/ and tests:
1. CLI (`target/release/native-lu-bench.exe`)
2. C-ABI (`target/release/native_lu.dll` via ctypes)
3. Python (`python/native_lu/scipy_dropin.py`: `splu`, `spsolve`, `factorized`)
(Rust `LuSolver` is tested directly in `tests/redteam_adversarial.rs`.)
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.io import mmwrite

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import native_lu
from native_lu._ffi import (
    NATIVE_LU_ERR_SINGULAR,
    NATIVE_LU_ERR_STRUCTURALLY_SINGULAR,
    NATIVE_LU_OK,
    NativeLuOptionsC,
    NativeLuSingularError,
    NativeLuStructurallySingularError,
    load_library,
)


def build_singular_fixtures() -> List[Tuple[str, str, sp.csc_matrix]]:
    fixtures: List[Tuple[str, str, sp.csc_matrix]] = []

    # 1. Structurally singular: empty row (n=10)
    rows, cols, vals = [], [], []
    for j in range(10):
        if j != 3:
            rows.append(j); cols.append(j); vals.append(3.0)
        else:
            rows.append(0); cols.append(3); vals.append(2.0)
    fixtures.append(("struct_empty_row_10", "structural", sp.csc_matrix((vals, (rows, cols)), shape=(10, 10))))

    # 2. Structurally singular: empty col (n=10)
    fixtures.append(("struct_empty_col_10", "structural", fixtures[0][2].T.tocsc()))

    # 3. Structurally singular: Hall-violating bipartite (n=12, no empty row/col, rank <= 11)
    rows, cols, vals = [], [], []
    for c in range(4):
        for r in range(3):
            rows.append(r); cols.append(c); vals.append(float(1 + r + c))
    for c in range(4, 12):
        rows.append(c); cols.append(c); vals.append(5.0)
        rows.append(3); cols.append(c); vals.append(0.7)
        rows.append((c + 1) % 12); cols.append(c); vals.append(0.3)
    fixtures.append(("struct_hall_12", "structural", sp.csc_matrix((vals, (rows, cols)), shape=(12, 12))))

    # 4. Numerically singular: duplicate rows (n=8, full structural rank)
    rows, cols, vals = [], [], []
    for j in range(4):
        rows.append(0); cols.append(j); vals.append(float(j + 1))
        rows.append(1); cols.append(j); vals.append(float(j + 1))
    for i in range(2, 8):
        rows.append(i); cols.append(i); vals.append(5.0 + i)
        rows.append(i); cols.append((i + 1) % 8); vals.append(0.7)
    fixtures.append(("numeric_dup_row_8", "numeric", sp.csc_matrix((vals, (rows, cols)), shape=(8, 8))))

    # 5. Numerically singular: large 16x16 grid (n=256, forces Multifrontal) with row 1 = 2.5 * row 0
    nx, ny = 16, 16
    n = nx * ny
    r_list, c_list, v_list = [], [], []
    for y in range(ny):
        for x in range(nx):
            u = y * nx + x
            r_list.append(u); c_list.append(u); v_list.append(5.2)
            if x + 1 < nx:
                r_list.append(u); c_list.append(u + 1); v_list.append(-1.7)
                r_list.append(u + 1); c_list.append(u); v_list.append(-0.35)
            if y + 1 < ny:
                r_list.append(u); c_list.append(u + nx); v_list.append(-1.4)
                r_list.append(u + nx); c_list.append(u); v_list.append(-0.65)
    grid = sp.csr_matrix((v_list, (r_list, c_list)), shape=(n, n))
    # Replace row 1 with 2.5 * row 0
    lil = grid.tolil()
    lil[1, :] = 2.5 * grid[0, :]
    fixtures.append(("numeric_rankdef_256_mf", "numeric", lil.tocsc()))

    return fixtures


def test_c_abi(lib: ctypes.CDLL, mat: sp.csc_matrix, small_pivot_tol: float | None, btf_mode: int) -> Tuple[bool, str]:
    n = mat.shape[0]
    nnz = mat.nnz
    cp = np.ascontiguousarray(mat.indptr, dtype=np.int32)
    ri = np.ascontiguousarray(mat.indices, dtype=np.int32)
    vals = np.ascontiguousarray(mat.data, dtype=np.float64)

    opts = NativeLuOptionsC()
    lib.native_lu_default_options(ctypes.byref(opts))
    opts.btf = btf_mode
    opts.num_threads = 2
    if small_pivot_tol is not None:
        opts.small_pivot_tol = small_pivot_tol

    h = ctypes.c_void_p()
    rc_a = lib.native_lu_analyze(
        ctypes.c_int32(n),
        ctypes.c_int32(nnz),
        cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(opts),
        ctypes.byref(h),
    )
    if rc_a in (NATIVE_LU_ERR_STRUCTURALLY_SINGULAR, NATIVE_LU_ERR_SINGULAR):
        return True, f"analyze rejected rc={rc_a}"
    if rc_a != NATIVE_LU_OK:
        return False, f"analyze unexpected rc={rc_a}"

    rc_f = lib.native_lu_factor(h, vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if rc_f in (NATIVE_LU_ERR_SINGULAR, NATIVE_LU_ERR_STRUCTURALLY_SINGULAR):
        lib.native_lu_free(h)
        return True, f"factor rejected rc={rc_f}"

    # If factor returned OK, check what solve produces on inconsistent RHS
    b = np.zeros(n, dtype=np.float64)
    b[0] = 1.0
    x = np.zeros(n, dtype=np.float64)
    rc_s = lib.native_lu_solve(
        h,
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    lib.native_lu_free(h)
    return False, f"ACCEPTED! factor rc={rc_f}, solve rc={rc_s}, max|x|={np.max(np.abs(x)):.3e}"


def test_python(mat: sp.csc_matrix, small_pivot_tol: float | None, btf_str: str) -> Tuple[bool, str]:
    kwargs: Dict[str, object] = {"btf": btf_str, "num_threads": 2}
    if small_pivot_tol is not None:
        kwargs["small_pivot_tol"] = small_pivot_tol
    b = np.zeros(mat.shape[0], dtype=np.float64)
    b[0] = 1.0
    try:
        x = native_lu.spsolve(mat, b, **kwargs)
        return False, f"ACCEPTED! spsolve returned max|x|={np.max(np.abs(x)):.3e}"
    except (NativeLuSingularError, NativeLuStructurallySingularError) as e:
        return True, f"rejected ({type(e).__name__}: code={e.code})"
    except Exception as e:
        return False, f"unexpected exception {type(e).__name__}: {e}"


def test_cli(bench_exe: Path, mtx_path: Path, small_pivot_tol: float | None, btf_str: str) -> Tuple[bool, str]:
    cmd = [
        str(bench_exe),
        "--mtx", str(mtx_path),
        "--warmup", "0",
        "--repeats", "1",
        "--threads", "2",
        "--btf", btf_str,
        "--json",
    ]
    if small_pivot_tol is not None:
        cmd.extend(["--small-pivot-tol", str(small_pivot_tol)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_line = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout).strip() else ""
        if "singular" in err_line.lower():
            return True, f"rejected exit={proc.returncode} ({err_line[:90]})"
        return False, f"exit={proc.returncode} non-singular msg: {err_line[:90]}"
    return False, f"ACCEPTED! exit=0 stdout={proc.stdout.strip()[:120]}"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="target/release", help="Directory containing native_lu.dll and native-lu-bench.exe")
    args = ap.parse_args()
    build_dir = ROOT / args.build_dir
    tmp_dir = ROOT / "audit_v10" / "tmp_singular"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bench_exe = build_dir / "native-lu-bench.exe"
    lib_path = build_dir / "native_lu.dll"
    os.environ["NATIVE_LU_LIB"] = str(lib_path)
    lib = load_library(lib_path)

    fixtures = build_singular_fixtures()
    results = []
    failures = 0

    for name, kind, mat in fixtures:
        mtx_path = tmp_dir / f"{name}.mtx"
        mmwrite(str(mtx_path), mat)

        for mode_label, spt, btf_c, btf_s in [
            ("default_auto", None, 0, "auto"),
            ("default_mf", None, 2, "off"),
            ("tol0_auto", 0.0, 0, "auto"),
            ("tol0_mf", 0.0, 2, "off"),
        ]:
            ok_c, msg_c = test_c_abi(lib, mat, spt, btf_c)
            ok_py, msg_py = test_python(mat, spt, btf_s)
            ok_cli, msg_cli = (
                test_cli(bench_exe, mtx_path, spt, btf_s)
                if bench_exe.exists()
                else (False, "native-lu-bench.exe missing")
            )
            row = {
                "matrix": name,
                "kind": kind,
                "mode": mode_label,
                "c_abi": {"pass": ok_c, "detail": msg_c},
                "python": {"pass": ok_py, "detail": msg_py},
                "cli": {"pass": ok_cli, "detail": msg_cli},
            }
            results.append(row)
            for iface, ok, msg in [("C-ABI", ok_c, msg_c), ("Python", ok_py, msg_py), ("CLI", ok_cli, msg_cli)]:
                status = "PASS" if ok else "FAIL"
                if not ok:
                    failures += 1
                print(f"[{status}] {name:22s} | {mode_label:12s} | {iface:6s} | {msg}")

    out_json = ROOT / "audit_v10" / "singular_4iface_results.json"
    out_json.write_text(json.dumps({"failures": failures, "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nTotal failures: {failures} / {len(results) * 3} checks (saved to {out_json})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
