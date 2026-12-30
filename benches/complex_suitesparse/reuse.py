"""Paired refactor and block solves on the original cold-run allocation."""
import csv
import hashlib
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import numpy as np

from run import (CLOCK, PROBE, Pardiso, diagnostics, environment, input_matrix,
                 measure, mkl, native_solver, save, selected)

CIRCUITS = {"circuit_3", "circuit_4", "memplus", "dc1", "trans4", "scircuit", "rajat24", "rajat29"}
REAL = CIRCUITS | {"2D_27628_bjtcai", "3D_28984_Tetra", "mosfet2", "2D_54019_highK",
                   "pre2", "tmt_unsym", "3D_51448_3D", "FEM_3D_thermal2", "matrix-new_3", "para-5"}
COMPLEX = {"qc2534", "waveguide3D", "light_in_tissue", "Chevron1", "Chevron2",
           "Chevron3", "kim1", "fem_filter", "vfem"}
FIELDS = ["id", "n", "nnz", "mtx_sha256", "solver", "status", "reason",
          "repeat", "order", "elapsed_s", "analyze_ms", "numeric_ms", "refactor_ms",
          "solve_ms", "solve8_ms", "separate8_ms", "eta", "eta8", "eta_separate",
          "precision_used", "ir_steps", "precision_factor", "precision_initial",
          "precision_refactor", "precision8", "precision_separate", "block_first",
          "initial_solve_ms", "mkl_perturbed", "structural_rank", "eta_initial",
          "ir_steps_initial", "mkl_perturbed_initial", "ir_steps8",
          "x_inf", "x_inf_initial", "x_inf8", "x_inf_separate",
          "rel_res", "rel_res_initial", "rel_res8", "rel_res_separate"]


def solvers_for(name):
    if name not in REAL | COMPLEX:
        return []
    solvers = ["current", "pardiso", "baseline", "current_fp32"]
    if name in REAL:
        solvers.append("baseline_fp32")
    solvers.append("pardiso_noir")
    if name in CIRCUITS:
        solvers.extend(["klu", "current_1t", "baseline_1t"])
    return solvers


def verify_modules(paths):
    """Check that Windows resolved the exact files recorded for this run."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    get = kernel.GetModuleHandleW
    get.argtypes, get.restype = [ct.c_wchar_p], ct.c_void_p
    filename = kernel.GetModuleFileNameW
    filename.argtypes = [ct.c_void_p, ct.c_wchar_p, ct.c_uint32]
    filename.restype = ct.c_uint32
    buf = ct.create_unicode_buffer(32768)
    for path in paths:
        module = get(path.name)
        if not module or not 0 < filename(module, buf, len(buf)) < len(buf):
            raise RuntimeError(f"cannot identify {path.name}")
        if not path.samefile(buf.value):
            raise RuntimeError(f"wrong loaded module for {path.name}")


class Klu:
    """The host C compiler supplies klu_common's layout via klu_probe.c."""

    def __init__(self, path="./klu_probe.so"):
        if os.name == "nt":
            path = Path(path).resolve(strict=True)
            self.search_dir = os.add_dll_directory(str(path.parent))
        lib = ct.CDLL(str(path))
        if os.name == "nt":
            self.dlls = [path, *(path.with_name(f"lib{s}.dll") for s in
                               ("klu", "amd", "colamd", "btf", "suitesparseconfig"))]
            verify_modules(self.dlls)
        p, i = ct.c_void_p, ct.c_int32
        lib.probe_analyze.argtypes = [i, p, p]
        lib.probe_analyze.restype = p
        lib.probe_factor.argtypes = [p, p, p, p]
        lib.probe_factor.restype = i
        lib.probe_solve.argtypes = [p, i, i, p]
        lib.probe_solve.restype = i
        lib.probe_free.argtypes = [p]
        lib.probe_free.restype = None
        self.lib, self.handle = lib, None

    def analyze(self, n, cp, ri, v):
        assert cp.dtype == ri.dtype == np.int32 and v.dtype == np.float64
        self.n, self.cp, self.ri = n, cp, ri
        self.handle = self.lib.probe_analyze(n, cp.ctypes.data, ri.ctypes.data)
        if not self.handle:
            raise RuntimeError("klu_analyze failed")

    def factor(self, v):
        if not self.lib.probe_factor(self.handle, self.cp.ctypes.data,
                                     self.ri.ctypes.data, v.ctypes.data):
            raise RuntimeError("klu_factor or klu_refactor failed")

    refactor = factor

    def solve_vec_into(self, b, x):
        np.copyto(x, b)
        if not self.lib.probe_solve(self.handle, self.n, x.size // self.n, x.ctypes.data):
            raise RuntimeError("klu_solve failed")

    def close(self):
        self.lib.probe_free(self.handle)
        self.handle = None


def updated_values(mat):
    """Compute each multiplier once, identically in CSR and CSC."""
    n = mat.shape[0]
    row = 1. + 0.003 * np.sin(np.arange(n) + 1.)
    # The second outer product changes relative entry ratios within a row
    # and column. The complex weight still preserves transpose symmetry.
    col = row if np.iscomplexobj(mat) else 1. + 0.002 * np.cos(np.arange(n) + 2.)
    extra = np.cos(np.sqrt(2.) * (np.arange(n) + 3.))
    counts = np.diff(mat.indptr)
    if mat.format == "csr":
        weight = np.repeat(row, counts) * col[mat.indices]
    else:
        weight = row[mat.indices] * np.repeat(col, counts)
    weight += .0005 * (np.repeat(extra, counts) * extra[mat.indices])
    return mat.data * weight


def worker(conn, solver, a, b, original_norm, *, load_native=native_solver, load_mkl=mkl, load_klu=Klu):
    try:
        use_mkl = solver in ("pardiso", "pardiso_noir")
        use_klu = solver == "klu"
        if use_mkl:
            lib = load_mkl()
            mat = a.tocsr()
        else:
            mat = a.copy()
            if use_klu:
                load_klu().close()
            else:
                make_solver = load_native(solver)
        n = len(b)
        original = mat.data.copy() if use_mkl else a.data
        changed = updated_values(mat)
        mat.data[:] = changed
        norm = np.max(abs(mat).sum(axis=1))
        block = np.iscomplexobj(a)
        if block:
            rng = np.random.default_rng(413)
            rhs = np.asfortranarray(rng.normal(size=(n, 8)) + 1j * rng.normal(size=(n, 8)))
        conn.send("ready")
        trial = -1
        while conn.recv():
            mat.data[:] = original
            x = np.empty_like(b)
            if block:
                many, sep = np.empty_like(rhs), np.empty_like(rhs)
            if use_mkl:
                plan = Pardiso(lib, mat)
                if solver == "pardiso_noir":
                    plan.ip[7] = 0
            else:
                plan = load_klu() if use_klu else make_solver()
            info = {}
            try:
                def solve(v, dest):
                    if use_mkl:
                        plan.call(33, v, dest)
                    elif v.ndim == 1:
                        plan.solve_vec_into(v, dest)
                    else:
                        plan.solve_multi_into(v, dest)

                def precision():
                    return "" if use_klu or use_mkl else plan.stats().get("precision_used", "")

                begin = CLOCK()
                if use_mkl:
                    plan.call(11, b, x)
                else:
                    plan.analyze(n, mat.indptr, mat.indices, mat.data)
                analyzed = CLOCK()
                if use_mkl:
                    plan.call(22, b, x)
                else:
                    plan.factor(mat.data)
                factored = CLOCK()
                info["precision_factor"] = precision()
                initial = CLOCK()
                solve(b, x)
                info["initial_solve_ms"] = 1e3 * (CLOCK() - initial)
                info["precision_initial"] = precision()
                if use_mkl:
                    info.update(ir_steps_initial=plan.ip[6], mkl_perturbed_initial=plan.ip[13])
                elif not use_klu:
                    info["ir_steps_initial"] = plan.stats().ir_iters
                info.update({k + "_initial": v for k, v in diagnostics(a, x, b, original_norm).items()})

                mat.data[:] = changed
                start = CLOCK()
                if use_mkl:
                    plan.call(22, b, x)
                else:
                    plan.refactor(mat.data)
                refactored = CLOCK()
                info["precision_refactor"] = precision()
                start1 = CLOCK()
                solve(b, x)
                solved = CLOCK()
                info["precision_used"] = precision()
                if use_mkl:
                    info.update(ir_steps=plan.ip[6], mkl_perturbed=plan.ip[13])
                elif not use_klu:
                    info["ir_steps"] = plan.stats().ir_iters
                info.update(diagnostics(mat, x, b, norm))
                if block:
                    # Each solver sees the same sequence, alternating which
                    # operation pays the first access to the block RHS.
                    first = (trial + n) % 2 == 0
                    info["block_first"] = int(first)
                    for batched in (first, not first):
                        if batched:
                            start8 = CLOCK()
                            solve(rhs, many)
                            info["solve8_ms"] = 1e3 * (CLOCK() - start8)
                            info["precision8"] = precision()
                            info["ir_steps8"] = plan.ip[6] if use_mkl else plan.stats().ir_iters
                        else:
                            start_sep = CLOCK()
                            for i in range(8):
                                solve(rhs[:, i], sep[:, i])
                            info["separate8_ms"] = 1e3 * (CLOCK() - start_sep)
                            info["precision_separate"] = precision()
                    for value, suffix in ((many, "8"), (sep, "_separate")):
                        info.update({k + suffix: v for k, v in diagnostics(mat, value, rhs, norm).items()})
                result = dict(analyze_ms=1e3 * (analyzed - begin),
                              numeric_ms=1e3 * (factored - analyzed),
                              refactor_ms=1e3 * (refactored - start),
                              solve_ms=1e3 * (solved - start1), **info)
            finally:
                if use_mkl:
                    plan.call(-1, b, x)
                else:
                    plan.close()
            conn.send(result)
            trial += 1
    except Exception as exc:
        conn.send(f"{type(exc).__name__} {str(exc)[:180]}")


def run(arch, uri):
    assert len(os.sched_getaffinity(0)) == 8
    suite = "pilot" if PROBE else "reuse"
    csv_path = Path(f"results_{suite}_{arch}.csv")
    meta = Path(f"bench_env_{suite}_{arch}.json")
    packages = sp.run(["dpkg-query", "-W", "libklu2"], stdout=sp.PIPE, text=True)
    env = environment()
    packages.check_returncode()
    Klu().close()
    env["klu"] = packages.stdout.strip()
    env["klu_sha256"] = hashlib.sha256(Path("klu_probe.so").read_bytes()).hexdigest()
    env["single_cpu"] = min(env["affinity"])
    env["update"] = "two_outer_products_v1"
    meta.write_text(json.dumps(env, indent=2) + "\n")
    save(meta, uri)
    with csv_path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for kind, group, name in selected():
            solvers = solvers_for(name)
            if not solvers:
                continue
            base = dict(id=f"{group}/{name}")
            print("reuse", base["id"], flush=True)
            try:
                a, info = input_matrix(group, name, kind)
                base.update(info)
                for result in measure(a, solvers, worker):
                    if result["status"] != "gold":
                        print(result, flush=True)
                    writer.writerow(dict(base, **result))
                del a
            except Exception as e:
                print(repr(e), flush=True)
                writer.writerow(dict(base, status="input_error", reason=str(e)[:200]))
            out.flush()
            save(csv_path, uri)
    env["finish_utc"] = time.strftime("%FT%TZ", time.gmtime())
    meta.write_text(json.dumps(env, indent=2) + "\n")
    save(meta, uri)


if __name__ == "__main__":
    run(*sys.argv[1:])
