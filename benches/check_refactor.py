"""Check both precision requests on 164 real systems or the 23 complex systems.

Run each case in a fresh process to release its factorization workspace. A
report records external backward errors and actual solve precisions. No local
timings enter the paired server results. Auditing requires just Python.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODES = ("fp64", "fp32")
DIAGNOSTICS = ("rhs_relative", "rhs_row", "rhs_spmv",
               "componentwise", "component_row", "component_residual", "component_scale")


@dataclass(frozen=True)
class Suite:
    cases: dict
    singular: dict
    complex_values: bool

    @property
    def operations(self):
        return ("n", "t", "h") if self.complex_values else ("n", "t")

    @property
    def solves(self):
        return [f"{phase}_{op}" for phase in ("initial", "changed") for op in self.operations]

    @property
    def fields(self):
        return ["id", "mtx_sha256", "library_sha256", "threads", "request", "status", "n",
                *("eta_" + x for x in self.solves), *("row_spmv_" + x for x in self.solves),
                *("precision_" + x for x in self.solves),
                *DIAGNOSTICS]


def suite_for(complex_values):
    if complex_values:
        base = HERE / "complex_suitesparse"
        hashes = json.loads((base / "matrix_hashes.json").read_text())
        cases = {f"{group}/{name}": dict(sha256=hashes[f"{group}/{name}"], mtx_path=name + ".mtx")
                 for kind, group, name in json.loads((base / "manifest.json").read_text()) if kind == "complex"}
        singular = {"Bai/dwg961a": "structural"}
    else:
        manifests = ("manifest_unsym_100.json", "manifest_heldout_unsym.json")
        cases = {m["id"]: m for file in manifests for m in json.loads((HERE / file).read_text())["matrices"]}
        singular = {"Rommes/bips07_3078": "structural", "Rommes/bauru5727": "structural",
                    "Rommes/bips07_1998": "numerical", "Rommes/bips07_2476": "structural"}
    if len(cases) != (23 if complex_values else 164) or not singular.keys() <= cases.keys():
        raise ValueError("unexpected manifest")
    return Suite(cases, singular, complex_values)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def residual_magnitudes(a, x, b):
    """Accumulate b - A x exactly, then round the components to binary64."""
    import numpy as np

    # Every binary64 value is an integer times 2**-1074. In units of
    # 2**-2148 every input, product and sum is an integer. The denominators
    # returned by as_integer_ratio are powers of two. Their exponents are
    # bit_length - 1. This is intentionally outside all timed code.
    unit = 1 << 2148

    def scaled(values):
        result = []
        for v in memoryview(values):
            num, den = v.as_integer_ratio()
            result.append(num << (2149 - den.bit_length()))
        return result

    cp, ri = memoryview(a.indptr), memoryview(a.indices)
    re = scaled(b.real)
    ar = memoryview(a.data.real)
    if not np.iscomplexobj(a):
        for j, v in enumerate(memoryview(x)):
            xr, d = v.as_integer_ratio()
            shift = 2150 - d.bit_length()
            for k in range(cp[j], cp[j + 1]):
                p, q = ar[k].as_integer_ratio()
                re[ri[k]] -= (p * xr) << (shift - q.bit_length())
        return np.fromiter((abs(v) / unit for v in re), float, count=len(re))

    im = scaled(b.imag)
    ai = memoryview(a.data.imag)
    for j, v in enumerate(x):
        z = complex(v)
        xr, dx = z.real.as_integer_ratio()
        xi, dy = z.imag.as_integer_ratio()
        sx, sy = 2150 - dx.bit_length(), 2150 - dy.bit_length()
        for k in range(cp[j], cp[j + 1]):
            i = ri[k]
            p, q = ar[k].as_integer_ratio()
            d = q.bit_length()
            re[i] -= (p * xr) << (sx - d)
            im[i] -= (p * xi) << (sy - d)
            if ai[k]:
                p, q = ai[k].as_integer_ratio()
                d = q.bit_length()
                re[i] += (p * xi) << (sy - d)
                im[i] -= (p * xr) << (sx - d)
    return np.fromiter((math.hypot(r / unit, s / unit) for r, s in zip(re, im)), float, count=len(re))


def first_rhs_errors(a, x, b, ax):
    """Use column zero of the initial solve for row-level diagnostics."""
    import numpy as np

    if b.ndim == 2:
        x, b, ax = x[:, 0], b[:, 0], ax[:, 0]
    residual = residual_magnitudes(a, x, b)
    norm_b = np.max(abs(b))
    denominator = abs(a) @ abs(x) + abs(b)
    if not norm_b > 0 or not np.all(np.isfinite(denominator) & (denominator > 0)):
        raise ValueError("invalid rowwise error denominator")
    ratios = residual / denominator
    i, j = int(np.argmax(residual)), int(np.argmax(ratios))
    return dict(rhs_relative=float(residual[i] / norm_b), rhs_row=i,
                rhs_spmv=float(np.max(abs(b - ax)) / norm_b),
                componentwise=float(ratios[j]), component_row=j,
                component_residual=float(residual[j]), component_scale=float(denominator[j]))


def worker(args, suite):
    sys.path.insert(0, str(ROOT / "python"))
    import numpy as np
    from scipy.io import mmread
    from threadpoolctl import threadpool_limits
    import native_lu

    if not Path(native_lu.__file__).resolve().is_relative_to(ROOT / "python"):
        raise RuntimeError(f"unexpected Native LU wrapper {native_lu.__file__}")
    library = args.library.resolve(strict=True)
    case = args.case
    meta = suite.cases[case]
    path = (args.matrix_dir if suite.complex_values else ROOT) / meta["mtx_path"]
    if digest(path) != meta["sha256"]:
        raise ValueError(f"{case} input digest mismatch")
    with threadpool_limits(limits=args.threads):
        a = mmread(path, spmatrix=True).tocsc()
        a.sum_duplicates()
        a.sort_indices()
        n = meta.get("n", a.shape[0])
        dtype = np.complex128 if suite.complex_values else np.float64
        if a.shape != (n, n) or a.dtype != dtype or not np.isfinite(a.data).all():
            raise ValueError(f"{case} wrong shape or dtype")
        rng = np.random.default_rng(130)
        scale = 1 + .002 * np.cos(np.arange(n) + 2.)
        if suite.complex_values:
            # One four-column group and a scalar tail. Complex column scaling
            # generally breaks both transpose and conjugate symmetry.
            # Match the cold driver's seed and first complex RHS exactly.
            b = np.empty((n, 5), dtype=np.complex128, order="F")
            for j in range(5):
                b[:, j] = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            scale = scale + .001j * np.sin(np.arange(n) + 1.)
        else:
            b = rng.standard_normal(n)
        changed = a.copy()
        changed.data *= np.repeat(scale, np.diff(a.indptr))
        b_inf = np.max(abs(b), axis=0)
        for mode in MODES:
            row = dict(id=case, mtx_sha256=meta["sha256"], library_sha256=digest(library),
                       threads=args.threads, request=mode, n=n)
            with native_lu.NativeLuSolver(lib_path=library, num_threads=args.threads, precision=mode) as lu:
                if Path(lu._lib._name).resolve(strict=True) != library:
                    raise RuntimeError("loaded another library")
                try:
                    lu.analyze(n, a.indptr, a.indices, a.data)
                    lu.factor(a.data)
                except native_lu.NativeLuStructurallySingularError:
                    yield dict(row, status="structural")
                    continue
                except native_lu.NativeLuSingularError:
                    yield dict(row, status="numerical")
                    continue
                for label, matrix in (("initial", a), ("changed", changed)):
                    if label == "changed":
                        lu.refactor(matrix.data)
                    for suffix in suite.operations:
                        op = matrix if suffix == "n" else matrix.T
                        x = lu.solve(b, transpose=suffix == "t", adjoint=suffix == "h")
                        # A^H x = conj(A^T conj(x)) avoids copying the sparse matrix.
                        ax = (op @ x.conj()).conj() if suffix == "h" else op @ x
                        magnitudes = abs(op)
                        denom = np.max(magnitudes.sum(axis=1)) * np.max(abs(x), axis=0) + b_inf
                        if not np.all(np.isfinite(denom) & (denom > 0)):
                            raise ValueError(f"{case} nonfinite denominator")
                        key = label + "_" + suffix
                        errors = abs(ax - b)
                        row["eta_" + key] = float(np.max(np.max(errors, axis=0) / denom))
                        scales = magnitudes @ abs(x) + abs(b)
                        if not np.all(np.isfinite(scales) & (scales > 0)):
                            raise ValueError(f"{case} invalid row scales")
                        row["row_spmv_" + key] = float(np.max(errors / scales))
                        del errors, scales, magnitudes
                        row["precision_" + key] = lu.stats().precision_used
                        if suite.complex_values and "NATIVE_LU_PROFILE" in os.environ:
                            print(f"[check_refactor] {case} {mode} {key} {row['library_sha256']}",
                                  file=sys.stderr, flush=True)
                        if key == "initial_n":
                            row.update(first_rhs_errors(a, x, b, ax))
                        del x, ax
                yield dict(row, status="solved")


def audit(path, suite, library=None, *, require_rowwise=False):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != suite.fields:
            raise ValueError("unexpected report header")
        rows = list(reader)
    expected = Counter((c, mode) for c in suite.cases for mode in MODES)
    if Counter((r["id"], r["request"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicated suite")
    if len({(r["library_sha256"], r["threads"]) for r in rows}) != 1:
        raise ValueError("inconsistent library or thread count")
    sha = rows[0]["library_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", sha) or int(rows[0]["threads"]) < 1:
        raise ValueError("missing library hash or invalid thread count")
    if library is not None and digest(library) != sha:
        raise ValueError("library digest mismatch")
    for mode in MODES:
        worst, paths = 0., Counter()
        exact_failures, any_failures, worst_row = 0, 0, 0.
        for row in rows:
            if row["request"] != mode:
                continue
            case = row["id"]
            if row["mtx_sha256"] != suite.cases[case]["sha256"] or row["status"] != suite.singular.get(case, "solved"):
                raise ValueError(f"{case} unexpected matrix or status {row['status']}")
            n = int(row["n"])
            if n < 1 or n != suite.cases[case].get("n", n):
                raise ValueError(f"{case} unexpected matrix order")
            if row["status"] != "solved":
                if any(row[k] for k in DIAGNOSTICS) or any(
                    row[p + key] for p in ("eta_", "row_spmv_", "precision_") for key in suite.solves
                ):
                    raise ValueError(f"{case} singular row contains solve data")
                continue
            for k in DIAGNOSTICS:
                v = float(row[k])
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"{case} invalid {k}")
                if k in ("rhs_row", "component_row") and not 0 <= int(row[k]) < n:
                    raise ValueError(f"{case} row out of range")
                if k == "componentwise" and v > 1.000001:
                    raise ValueError(f"{case} impossible {k}")
            if float(row["component_scale"]) <= 0:
                raise ValueError(f"{case} invalid component scale")
            expected_ratio = float(row["component_residual"]) / float(row["component_scale"])
            if not math.isclose(expected_ratio, float(row["componentwise"]), rel_tol=1e-13):
                raise ValueError(f"{case} inconsistent rowwise error")
            phases = []
            for key in suite.solves:
                eta = float(row["eta_" + key])
                if not 0 <= eta <= 1e-10:
                    raise ValueError(f"{case} {mode} {key} error {eta}")
                if not 0 <= float(row["row_spmv_" + key]) <= 1.000001:
                    raise ValueError(f"{case} {mode} {key} invalid row error")
                worst = max(worst, eta)
                used = row["precision_" + key]
                if used not in (("fp64",) if mode == "fp64" else ("fp32", "fp64_fallback")):
                    raise ValueError(f"{case} {mode} {key} precision {used}")
                if not phases or phases[-1] != used:
                    phases.append(used)
            paths[" -> ".join(phases)] += 1
            exact = float(row["componentwise"])
            peak = max(exact, *(float(row["row_spmv_" + key]) for key in suite.solves))
            exact_failures += exact > 1e-10
            any_failures += peak > 1e-10
            worst_row = max(worst_row, peak)
            if require_rowwise and peak > 1e-10:
                raise ValueError(f"{case} {mode} rowwise error {peak}")
        print(mode, dict(paths), "maximum normwise error", worst, "maximum rowwise error", worst_row,
              "above 1e-10 on first normal RHS (exact residual)", exact_failures,
              "above 1e-10 on any check", any_failures)


def panel_summary(lines, rows):
    """Match the active panels after each solve to a verified complex accuracy report."""
    expected = {(r["id"], r["request"]): r for r in rows if r["status"] == "solved"}
    precision = {"Fp64": "fp64", "Fp32": "fp32", "Fp64Fallback": "fp64_fallback"}
    totals = {}
    seen = set()
    active = None
    block = None
    pattern = re.compile(r"\[native-lu complex\] stored_entries=(\d+) panel_bytes=(\d+) "
                         r"capacity_bytes=(\d+) precision=(\w+)")
    for line in lines:
        if line.startswith("[native-lu complex] stored_entries="):
            match = pattern.fullmatch(line.strip())
            if not match:
                raise ValueError("invalid storage record")
            n, size, capacity = map(int, match.groups()[:3])
            if match[4] not in precision:
                raise ValueError('unknown panel precision')
            actual = precision[match[4]]
            unit = 4 if actual == "fp32" else 8
            if not unit*n <= size <= 2*unit*n or size % unit or capacity < size or capacity % unit:
                raise ValueError("inconsistent panel footprint")
            active = (n, size, capacity, actual)
        elif line.startswith("[check_refactor] "):
            _, case, mode, key, digest = line.split()
            row = expected.get((case, mode))
            if not row or digest != row["library_sha256"] or (case, mode, key) in seen:
                raise ValueError("unexpected storage sample")
            current = (case, mode, key[:-2])
            if block is None:
                block = current
                operation = "n"
            if block != current or not key.endswith("_" + operation):
                raise ValueError("unexpected solve order in storage profile")
            if active is None or active[3] != row.get("precision_" + key):
                raise ValueError("missing or stale storage record")
            seen.add((case, mode, key))
            n, size, capacity, _ = active
            total = totals.setdefault((mode, key), [0, 0, 0])
            total[0] += 16*n
            total[1] += size
            total[2] += capacity
            # A change in values or solver always requires a fresh factorization.
            if operation == "h":
                block = active = None
            else:
                operation = "t" if operation == "n" else "h"
    keys = [k.removeprefix("precision_") for k in rows[0] if k.startswith("precision_")]
    if active or block or seen != {(case, mode, key) for case, mode in expected for key in keys}:
        raise ValueError("incomplete storage profile")
    return totals


def run(args, suite):
    selector = ["--complex", "--matrix-dir", str(args.matrix_dir)] if suite.complex_values else []
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=suite.fields, lineterminator="\n")
        writer.writeheader()
        for case in suite.cases:
            p = subprocess.run([sys.executable, __file__, "--case", case, "--library", str(args.library),
                                "--threads", str(args.threads), *selector], check=True, text=True,
                               stdout=subprocess.PIPE, timeout=args.timeout)
            rows = json.loads(p.stdout)
            writer.writerows(rows)
            f.flush()
            print(case, *(row["status"] for row in rows), flush=True)
    audit(args.output, suite, args.library, require_rowwise=args.require_rowwise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complex", action="store_true", help="check the 23 complex matrices")
    parser.add_argument("--matrix-dir", type=Path, default=Path.cwd(), help="directory of complex .mtx files")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--require-rowwise", action="store_true",
                        help="also require rowwise errors at most 1e-10 on each accepted system")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--panels", type=Path,
                        help="cross-check NATIVE_LU_PROFILE output from a complex accuracy run")
    parser.add_argument("--timeout", type=int, default=300, help="guard in seconds per matrix, both modes")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--case", help=argparse.SUPPRESS)
    action.add_argument("--output", type=Path, help="new report file")
    action.add_argument("--audit", type=Path, help="check an existing CSV using only the standard library")
    args = parser.parse_args()
    suite = suite_for(args.complex)
    if args.panels and not (args.complex and args.audit):
        parser.error("--panels requires --complex and --audit")
    if args.audit:
        audit(args.audit, suite, args.library, require_rowwise=args.require_rowwise)
        if args.panels:
            with args.audit.open(newline="") as src, args.panels.open() as panels:
                totals = panel_summary(panels, list(csv.DictReader(src)))
            for (mode, key), (full, size, capacity) in totals.items():
                print(mode, key, "expanded", full, "stored", size, "capacity", capacity)
    elif not args.library or not args.library.is_file() or args.threads < 1:
        parser.error("provide a release --library and a positive --threads count")
    elif args.case:
        print(json.dumps(list(worker(args, suite)), allow_nan=False))
    else:
        run(args, suite)
