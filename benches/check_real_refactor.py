"""Exercise both real precision requests on Core 116 and Validation 48.

This is a numerical regression check. No local timings enter the cloud
benchmarks. Each matrix runs in a fresh process to release large workspaces.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFESTS = ("manifest_unsym_100.json", "manifest_heldout_unsym.json")
CASES = {m["id"]: m for file in MANIFESTS for m in json.loads((HERE / file).read_text())["matrices"]}
SINGULAR = {"Rommes/bips07_3078": "structural", "Rommes/bauru5727": "structural",
            "Rommes/bips07_1998": "numerical", "Rommes/bips07_2476": "structural"}
MODES = ("fp64", "fp32")
SOLVES = ("initial_n", "initial_t", "changed_n", "changed_t")
FIELDS = ["id", "mtx_sha256", "library_sha256", "threads", "request", "status",
          *("eta_" + x for x in SOLVES), *("precision_" + x for x in SOLVES)]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def worker(case, library, threads):
    sys.path.insert(0, str(ROOT / "python"))
    import numpy as np
    from scipy.io import mmread
    from threadpoolctl import threadpool_limits
    import native_lu

    if not Path(native_lu.__file__).resolve().is_relative_to(ROOT / "python"):
        raise RuntimeError(f"unexpected Native LU wrapper {native_lu.__file__}")
    meta = CASES[case]
    path = ROOT / meta["mtx_path"]
    if digest(path) != meta["sha256"]:
        raise ValueError(f"{case} input digest mismatch")
    with threadpool_limits(limits=threads):
        a = mmread(path, spmatrix=True).tocsc()
        a.sum_duplicates()
        a.sort_indices()
        n = meta["n"]
        if a.shape != (n, n) or a.dtype != np.float64 or not np.isfinite(a.data).all():
            raise ValueError(f"{case} wrong shape or dtype")
        b = np.random.default_rng(130).normal(size=n)
        changed = a.copy()
        changed.data *= np.repeat(1 + .002 * np.cos(np.arange(n) + 2.), np.diff(a.indptr))
        for mode in MODES:
            row = dict(id=case, mtx_sha256=meta["sha256"], library_sha256=digest(library),
                       threads=threads, request=mode)
            with native_lu.NativeLuSolver(lib_path=library, num_threads=threads, precision=mode) as lu:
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
                    for suffix, op in (("n", matrix), ("t", matrix.T)):
                        x = lu.solve(b, transpose=suffix == "t")
                        denom = np.max(abs(op).sum(axis=1)) * np.max(abs(x)) + np.max(abs(b))
                        if not math.isfinite(denom) or denom <= 0:
                            raise ValueError(f"{case} nonfinite denominator")
                        key = label + "_" + suffix
                        row["eta_" + key] = float(np.max(abs(op @ x - b)) / denom)
                        row["precision_" + key] = lu.stats().precision_used
                yield dict(row, status="solved")


def audit(path, library=None):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("unexpected report header")
        rows = list(reader)
    expected = Counter((c, mode) for c in CASES for mode in MODES)
    if len(CASES) != 164 or Counter((r["id"], r["request"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicated real suite")
    if len({(r["library_sha256"], r["threads"]) for r in rows}) != 1:
        raise ValueError("inconsistent library or thread count")
    sha = rows[0]["library_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", sha) or int(rows[0]["threads"]) < 1:
        raise ValueError("missing library hash or invalid thread count")
    if library is not None and digest(library) != sha:
        raise ValueError("library digest mismatch")
    for mode in MODES:
        worst, paths = 0., Counter()
        for row in rows:
            if row["request"] != mode:
                continue
            case = row["id"]
            if row["mtx_sha256"] != CASES[case]["sha256"] or row["status"] != SINGULAR.get(case, "solved"):
                raise ValueError(f"{case} unexpected matrix or status {row['status']}")
            if row["status"] != "solved":
                if any(row[p + key] for p in ("eta_", "precision_") for key in SOLVES):
                    raise ValueError(f"{case} singular row contains solve data")
                continue
            phases = []
            for key in SOLVES:
                eta = float(row["eta_" + key])
                if not 0 <= eta <= 1e-10:
                    raise ValueError(f"{case} {mode} {key} error {eta}")
                worst = max(worst, eta)
                used = row["precision_" + key]
                if used not in (("fp64",) if mode == "fp64" else ("fp32", "fp64_fallback")):
                    raise ValueError(f"{case} {mode} {key} precision {used}")
                if not phases or phases[-1] != used:
                    phases.append(used)
            paths[" -> ".join(phases)] += 1
        print(mode, dict(paths), "maximum error", worst)


def run(args):
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for case in CASES:
            p = subprocess.run([sys.executable, __file__, "--case", case, "--library", str(args.library),
                                "--threads", str(args.threads)], check=True, text=True,
                               stdout=subprocess.PIPE, timeout=args.timeout)
            rows = json.loads(p.stdout)
            writer.writerows(rows)
            f.flush()
            print(case, *(row["status"] for row in rows), flush=True)
    audit(args.output, args.library)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--timeout", type=int, default=300, help="guard in seconds per matrix, both modes")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--case", help=argparse.SUPPRESS)
    action.add_argument("--output", type=Path, help="new report file")
    action.add_argument("--audit", type=Path, help="check an existing CSV using only the standard library")
    args = parser.parse_args()
    if args.audit:
        audit(args.audit, args.library)
    elif not args.library or not args.library.is_file() or args.threads < 1:
        parser.error("provide a release --library and a positive --threads count")
    elif args.case:
        print(json.dumps(list(worker(args.case, args.library.resolve(), args.threads)), allow_nan=False))
    else:
        run(args)
