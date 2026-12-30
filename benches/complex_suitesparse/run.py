"""Linux benchmark for a pinned eight-core allocation. See README.md."""
import csv
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess as sp
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.io import mmread
from scipy.sparse.linalg import splu

IPARM = {0: 1, 1: 3, 7: 2, 9: 13, 10: 1, 11: 0, 12: 1, 26: 0, 27: 0, 34: 1, 59: 0}
TIMEOUT = 60.0
# Keep measurements of a slow native baseline for a separate, paired
# before/after table. Only full series within TIMEOUT enter the primary
# PARDISO and SuperLU results. Neither external solver needs an extension.
VERSION_TIMEOUT = 120.0
GOLD = 1e-10
ROOT = Path(__file__).resolve().parent
CLOCK = time.perf_counter
MATRIX_HASHES = json.loads((ROOT / "matrix_hashes.json").read_text())
FIELDS = ["id", "n", "nnz", "mtx_sha256", "solver", "status", "reason",
          "repeat", "order", "factor_ms", "solve_ms", "total_ms", "eta", "ir_steps",
          "analyze_ms", "numeric_ms", "ordering_used", "num_supernodes", "nnz_l", "nnz_u",
          "flops_factor", "delayed_pivots", "tiny_pivots", "mkl_nnz", "mkl_mflops",
          "precision_used", "precision_factor", "elapsed_s", "rel_res", "x_inf",
          "structural_rank", "mkl_perturbed", "superlu_nnz"]

# Diagnostic runs use one untimed warmup and a single observation. Their
# output is deliberately separate from the complete comparison.
PROBE = set(filter(None, os.getenv("NLU_PROBE", "").split(",")))
REPEATS = 1 if PROBE else 3


def selected(confirm=False):
    cases = json.loads((ROOT / "manifest.json").read_text())
    cases.extend(json.loads((ROOT / "challenges.json").read_text()))
    if confirm:
        if PROBE:
            raise ValueError("the complex confirmation requires the complete panel")
        cases = [case for case in cases if case[0] == "complex"]
        if len(cases) != 23:
            raise ValueError("unexpected complex panel size")
    if PROBE:
        cases = [case for case in cases if case[-1] in PROBE]
        assert len(cases) == len(PROBE), PROBE
    return cases


def solver_root(solver):
    if solver == "baseline_fp32":
        return Path("baseline_fp32").resolve()
    return Path(solver.split("_")[0]).resolve()


def native_solver(solver, *, source=None, path=None, threads=8):
    """Pin the wrapper and library to the exact tree in this worker."""
    source = source or solver_root(solver)
    python = (source / "python").resolve(strict=True)
    path = (path or source / "target/release/libnative_lu.so").resolve(strict=True)
    sys.path.insert(0, str(python))
    import native_lu
    if not Path(native_lu.__file__).resolve().is_relative_to(python):
        raise RuntimeError(f"wrong wrapper: {native_lu.__file__}")
    options = dict(num_threads=1 if solver.endswith("_1t") else threads, lib_path=path,
                   precision="fp32" if solver.endswith("_fp32") else None)
    # Load and resolve the shared object before any timed calls. No handle
    # or worker pool survives the warmup or any timed repetition.
    with native_lu.NativeLuSolver(**options) as probe:
        if Path(probe._lib._name).resolve(strict=True) != path:
            raise RuntimeError(f"wrong library: {probe._lib._name}")
    return lambda: native_lu.NativeLuSolver(**options)


def diagnostics(a, x, b, norm):
    """Independent per-column normwise error and unscaled diagnostics."""
    b_inf = np.max(np.abs(b), axis=0)
    x_inf = np.max(np.abs(x), axis=0)
    r_inf = np.max(np.abs(a @ x - b), axis=0)
    den = norm * x_inf + b_inf
    if not (np.all(np.isfinite(den)) and np.all(den > 0) and np.all(b_inf > 0)):
        raise ValueError("invalid error denominator")
    eta = np.max(r_inf / den)
    rel = np.max(r_inf / b_inf)
    if not np.isfinite(eta) or not np.isfinite(rel) or eta > GOLD:
        raise ValueError(f"backward error {eta}, relative residual {rel}, |x| {np.max(x_inf)}")
    return dict(eta=float(eta), rel_res=float(rel), x_inf=float(np.max(x_inf)))


def active_pattern_rank(a):
    """Check the active graph without changing the order seen by any solver."""
    from scipy.sparse.csgraph import structural_rank

    if np.all(a.diagonal()):
        return a.shape[0]
    active = a.tocsr(copy=True)
    active.eliminate_zeros()
    # Visiting sparse rows first shortens the search on small graphs with
    # many missing diagonals. On large circuits it can cost both time and a
    # second copy of the active matrix, so retain their original row order.
    if active.shape[0] <= 4096:
        active = active[np.argsort(np.diff(active.indptr), kind="stable"), :]
    return int(structural_rank(active))


def input_matrix(group, name, kind, path=None):
    path = path or Path(name + ".mtx")
    digest = verify_input(path, group, name)
    a = mmread(path, spmatrix=True).tocsc()
    a.sum_duplicates()
    a.sort_indices()
    assert a.dtype == (np.complex128 if kind == "complex" else np.float64)
    assert a.shape[0] == a.shape[1] and np.isfinite(a.data).all()
    rank = active_pattern_rank(a)
    return a, dict(n=a.shape[0], nnz=a.nnz, mtx_sha256=digest, structural_rank=rank)


def verify_input(path, group, name):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != MATRIX_HASHES[f"{group}/{name}"]:
        raise ValueError(f"unrecognized input {name}: {digest}")
    return digest


def cold_solvers(complex_case):
    solvers = ["current", "pardiso", "baseline"]
    if not PROBE:
        solvers.append("superlu")
    solvers.append("current_fp32")
    if not complex_case:
        solvers.append("baseline_fp32")
    solvers.append("pardiso_noir")
    return solvers


def mkl():
    lib = ct.CDLL("libmkl_rt.so.3", mode=ct.RTLD_GLOBAL)
    lib.mkl_set_num_threads.restype = None
    lib.mkl_set_num_threads(ct.byref(ct.c_int(8)))
    if lib.mkl_get_max_threads() != 8 or lib.mkl_get_dynamic():
        raise RuntimeError("unexpected PARDISO thread limit")
    lib.pardiso.restype = lib.pardisoinit.restype = None
    return lib


class Pardiso:
    """LP64, full CSR, with one symbolic plan reusable across numeric phases."""

    def __init__(self, lib, a, check=False):
        assert a.format == "csr" and a.indices.dtype == a.indptr.dtype == np.int32
        assert a.has_canonical_format and a.dtype in (np.float64, np.complex128)
        self.lib, self.a = lib, a
        self.mtype = 13 if np.iscomplexobj(a) else 11
        self.pt = (ct.c_void_p * 64)()
        self.ip = (ct.c_int * 64)()
        self.perm = np.zeros(a.shape[0], dtype=np.int32)
        lib.pardisoinit(self.pt, ct.byref(ct.c_int(self.mtype)), self.ip)
        for k, v in IPARM.items():
            self.ip[k] = v
        self.ip[26] = int(check)

    def call(self, phase, b, x):
        a = self.a
        assert b.dtype == a.dtype == x.dtype and b.shape == x.shape
        assert b.flags.f_contiguous and x.flags.f_contiguous and len(b) == a.shape[0]
        nrhs = 1 if b.ndim == 1 else b.shape[1]
        ptr = lambda v: v.ctypes.data_as(ct.c_void_p)
        integer = lambda i: ct.byref(ct.c_int(i))
        err = ct.c_int()
        self.lib.pardiso(self.pt, integer(1), integer(1), integer(self.mtype), integer(phase),
                         integer(len(b)), ptr(a.data), ptr(a.indptr), ptr(a.indices),
                         ptr(self.perm), integer(nrhs), self.ip, integer(0), ptr(b), ptr(x),
                         ct.byref(err))
        if err.value:
            raise RuntimeError(f"PARDISO phase {phase} code {err.value}")


def pardiso(lib, a, b, check=False, refinement=IPARM[7]):
    start = CLOCK()
    factor = Pardiso(lib, a, check)
    factor.ip[7] = refinement
    # Validation and factorization do not reference the output vector.
    x = np.empty_like(b)
    try:
        factor.call(11, b, x)
        analyzed = CLOCK()
        factor.call(22, b, x)
        factored = CLOCK()
        factor.call(33, b, x)
        end = CLOCK()
        return x, factored - start, end - factored, factor.ip[6], dict(
            analyze_ms=1000 * (analyzed - start), numeric_ms=1000 * (factored - analyzed),
            mkl_nnz=factor.ip[17], mkl_mflops=factor.ip[18], mkl_perturbed=factor.ip[13])
    finally:
        factor.call(-1, b, x)


def worker(conn, solver, a, b, norm, *, load_native=None, load_mkl=None):
    try:
        use_mkl = solver in ("pardiso", "pardiso_noir")
        if use_mkl:
            lib = (load_mkl or mkl)()
            csr = a.tocsr()
        elif solver != "superlu":
            if PROBE:
                os.environ["NATIVE_LU_PROFILE"] = "1"
            make_solver = (load_native or native_solver)(solver)
        conn.send("ready")
        while conn.recv():
            ir, details = "", {}
            if use_mkl:
                x, factor, solve, ir, details = pardiso(
                    lib, csr, b, refinement=0 if solver == "pardiso_noir" else IPARM[7])
            else:
                start = CLOCK()
                if solver == "superlu":
                    lu = splu(a)
                else:
                    lu = make_solver()
                    lu.analyze(len(b), a.indptr, a.indices, a.data)
                    analyzed = CLOCK()
                    initial = lu.factor(a.data)
                factored = CLOCK()
                x = lu.solve(b)
                end = CLOCK()
                factor, solve = factored - start, end - factored
                if solver != "superlu":
                    stats = lu.stats()
                    details = {k: stats[k] for k in ("ordering_used", "num_supernodes", "nnz_l", "nnz_u",
                               "flops_factor", "delayed_pivots", "tiny_pivots")}
                    details.update(analyze_ms=1000 * (analyzed - start), numeric_ms=1000 * (factored - analyzed),
                                   precision_factor=initial.get("precision_used", ""),
                                   precision_used=stats.get("precision_used", ""))
                    ir = stats.ir_iters
                    lu.close()
                else:
                    details = dict(superlu_nnz=lu.nnz)
                del lu
            conn.send(dict(factor_ms=1000 * factor, solve_ms=1000 * solve, total_ms=1000 * (factor + solve),
                           ir_steps=ir, **diagnostics(a, x, b, norm), **details))
    except Exception as e:
        conn.send(f"{type(e).__name__} {str(e)[:200]}")


def worker_setup(target, conn, solver, a, b, norm):
    # A library's auxiliary preprocessing may use host concurrency.
    # Pin all scalar circuit workers to exactly the same core.
    try:
        cpus = os.sched_getaffinity(0)
        if solver == "klu" or solver.endswith("_1t"):
            cpus = {min(cpus)}
            os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != cpus:
            raise RuntimeError(f"worker affinity {os.sched_getaffinity(0)} != {cpus}")
        os.environ["NATIVE_LU_THREADS"] = str(len(cpus))
    except Exception as exc:
        conn.send(f"worker affinity: {exc}")
        return
    target(conn, solver, a, b, norm)


def receive(conn, proc):
    try:
        return conn.recv()
    except EOFError as exc:
        proc.join(1)
        raise RuntimeError(f"solver exited without a result, exitcode={proc.exitcode}") from exc


def measure(a, solvers, target=worker, *, context="fork", setup=worker_setup, timeout=None, rotation=1):
    # The RHS is independent of A, including for rank-deficient controls.
    rng = np.random.default_rng(130)
    b = rng.standard_normal(a.shape[0])
    if np.iscomplexobj(a):
        b = b + 1j * rng.standard_normal(len(b))
    norm = np.max(abs(a).sum(axis=1))
    ctx = mp.get_context(context)
    active = {}
    budgets = {s: VERSION_TIMEOUT if target is worker and s in ("baseline", "current") and np.iscomplexobj(a)
               else TIMEOUT for s in solvers}
    if timeout is not None:
        budgets = dict.fromkeys(solvers, timeout)
    remaining = budgets.copy()
    def close(name):
        conn, proc = active.pop(name)
        conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join(10)
        if proc.is_alive():
            raise RuntimeError(f"{name} worker did not terminate")
        proc.close()

    def start_worker(name):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=setup, args=(target, child, name, a, b, norm), daemon=True)
        p.start()
        child.close()
        active[name] = (parent, p)

    try:
        # Windows must serialize A for each spawn. Wait for one worker to
        # finish conversion and loading before sending the next copy.
        if context != "spawn":
            for name in solvers:
                start_worker(name)
        for name in solvers:
            if context == "spawn":
                start_worker(name)
            conn, proc = active[name]
            if not conn.poll(120 if context == "spawn" else 45):
                raise RuntimeError(f"{name} worker setup timed out")
            msg = receive(conn, proc)
            if msg != "ready":
                raise RuntimeError(f"{name} worker setup failed: {msg}")
        for rep in range(-1, REPEATS):
            offset = rotation * (rep + 1) % len(solvers)
            for order, name in enumerate(solvers[offset:] + solvers[:offset]):
                if name not in active:
                    continue
                conn, proc = active[name]
                row = dict(solver=name, repeat=rep, order=order)
                try:
                    start = CLOCK()
                    conn.send(True)
                    if not conn.poll(remaining[name]):
                        raise TimeoutError(f"{budgets[name]:g} s total")
                    data = receive(conn, proc)
                    remaining[name] -= CLOCK() - start
                    if isinstance(data, str):
                        raise RuntimeError(data)
                    if remaining[name] < 0:
                        raise TimeoutError(f"{budgets[name]:g} s total")
                    sample = dict(row, status="gold", elapsed_s=budgets[name] - remaining[name], **data)
                except TimeoutError as e:
                    yield dict(row, status="timeout", reason=str(e))
                except Exception as e:
                    yield dict(row, status="error", reason=f"{type(e).__name__} {e}")
                else:
                    yield sample
                    if rep < REPEATS - 1:
                        continue
                    # The last sample is complete. A worker exit now
                    # cannot produce a second observation for that slot.
                    try:
                        conn.send(False)
                    except (EOFError, OSError):
                        pass
                    proc.join(2)
                close(name)
    finally:
        for name in list(active):
            close(name)


def smoke(load_mkl=mkl):
    from scipy.sparse import diags
    lib = load_mkl()
    buf = ct.create_string_buffer(512)
    lib.mkl_get_version_string(buf, 512)
    print(buf.value.decode().strip(), "threads", lib.mkl_get_max_threads(), flush=True)
    # The sparse entry point can be silent in verbose mode. Verify the
    # loaded dispatcher with a complex BLAS call in this untimed process.
    ab = np.eye(128, dtype=np.complex128)
    c = np.zeros_like(ab)
    ptr = lambda v: v.ctypes.data_as(ct.c_void_p)
    one = np.ones(1, dtype=np.complex128)
    lib.cblas_zgemm.restype = None
    lib.cblas_zgemm(102, 111, 111, 128, 128, 128, ptr(one), ptr(ab), 128,
                    ptr(ab), 128, ptr(one), ptr(c), 128)
    if not np.array_equal(c, ab):
        raise RuntimeError("invalid ZGEMM result")
    a = diags([1j, 4+2j, -1.], [-1, 0, 1], shape=(512, 512), format="csr")
    b = np.ones(512, dtype=complex)
    x, *_ = pardiso(lib, a, b, check=True)
    if not np.max(abs(a @ x - b)) < 1e-12:
        raise RuntimeError("PARDISO matrix check failed")
    print("mtype=13 phases=11,22,33,-1 iparm[26]=1 passed")


def save(path, uri):
    if uri:
        for attempt in range(3):
            try:
                sp.run(["gcloud", "storage", "cp", str(path), uri.rstrip("/") + "/" + path.name],
                       check=True, timeout=60)
                return
            except sp.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(2)


def binary_info(current_only=False):
    # Keep runtime introspection in a separate process. Timed workers
    # should never inherit any library handles from their parent.
    result = {}
    solvers = ("current",) if current_only else ("current", "baseline", "baseline_fp32")
    for solver in solvers:
        path = (solver_root(solver) / "target/release/libnative_lu.so").resolve(strict=True)
        lib = ct.CDLL(str(path))
        lib.native_lu_version.restype = ct.c_char_p
        lib.native_lu_simd_level.restype = ct.c_int32
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        result[solver] = dict(version=lib.native_lu_version().decode(),
                              simd=lib.native_lu_simd_level(), sha256=sha)
    print(json.dumps(result))


def assigned_cores():
    cpus = sorted(os.sched_getaffinity(0))
    topology = sp.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    physical = {}
    for line in topology.splitlines():
        if line and not line.startswith("#"):
            cpu, core, socket = map(int, line.split(","))
            physical[cpu] = (socket, core)
    if len(cpus) != 8 or len({physical[c] for c in cpus}) != 8:
        raise RuntimeError("eight distinct physical cores required")
    return cpus, [[c, *physical[c]] for c in cpus]


def environment(confirm=False):
    if not PROBE and any(k in os.environ for k in ("NATIVE_LU_PROFILE", "NATIVE_LU_FORCE_SCALAR")):
        raise RuntimeError("unexpected Native LU profiling or scalar override")
    if os.getenv("MKL_INTERFACE_LAYER", "LP64").upper() != "LP64":
        raise RuntimeError("PARDISO requires LP64")
    if os.getenv("MKL_THREADING_LAYER", "INTEL").upper() != "INTEL":
        raise RuntimeError("unexpected MKL threading layer")
    cpus, topology = assigned_cores()
    mode = "binary-current" if confirm else "binaries"
    builds = json.loads(sp.check_output([sys.executable, __file__, mode], text=True))
    for label, item in builds.items():
        expected = "1.3.0-alpha.1" if label == "current" else "1.3.0"
        if item["version"] != expected or item["simd"] != 2:
            raise RuntimeError(f"{label} version or SIMD mismatch {item}")
    test = sp.run([sys.executable, __file__, "smoke"], stderr=sp.STDOUT,
                  stdout=sp.PIPE, text=True, env=dict(os.environ, MKL_VERBOSE="1"))
    print(test.stdout[-1500:], flush=True)
    test.check_returncode()
    if "MKL_VERBOSE" not in test.stdout or "NThr:8" not in test.stdout or "2026.3" not in test.stdout:
        raise RuntimeError("Unexpected oneMKL runtime or thread count")
    env = dict(platform=platform.platform(), cpu=sp.check_output(["lscpu"], text=True),
               affinity=cpus, cpu_socket_core=topology, binaries=builds,
               python=sys.version, scipy=scipy.__version__,
               numpy=np.__version__, mkl_smoke=test.stdout, mtype=13, iparm=IPARM,
               native_lu="1.3.0-alpha.1", baseline="a0e182e", mtype_real=11, repeats=REPEATS,
               baseline_fp32="a0e182e without MXCSR guard",
               source_sha256=Path("source.sha").read_text().split()[0], pardiso_noir_iparm={**IPARM, 7: 0},
               rustc=sp.check_output(["rustc", "-V"], text=True).strip(),
               variables={k: os.getenv(k) for k in ("RUSTFLAGS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                          "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC", "MKL_VERBOSE", "OMP_WAIT_POLICY")},
               image="dl-labs-bench-v1", machine=os.environ["MACHINE"], zone=os.environ["ZONE"],
               start_utc=time.strftime("%FT%TZ", time.gmtime()), timeout_s=TIMEOUT,
               version_timeout_s=VERSION_TIMEOUT, gold=GOLD)
    if confirm:
        del env["baseline"], env["baseline_fp32"], env["pardiso_noir_iparm"], env["mtype_real"]
        env.update(solvers=["current", "pardiso"], version_timeout_s=TIMEOUT,
                   mkl_layers=[os.getenv(k) for k in ("MKL_INTERFACE_LAYER", "MKL_THREADING_LAYER")],
                   profiling=False)
    return env


def run(arch, uri, *, confirm=False):
    cases = selected(confirm)
    assert len(os.sched_getaffinity(0)) == 8
    suite = "confirm" if confirm else "probe" if PROBE else "alpha"
    out = Path(f"results_{suite}_{arch}.csv")
    meta = Path(f"bench_env_{suite}_{arch}.json")
    env = environment(confirm)
    meta.write_text(json.dumps(env, indent=2) + "\n")
    save(meta, uri)
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for kind, group, name in cases:
            base = dict(id=f"{group}/{name}")
            print(base["id"], flush=True)
            try:
                a, info = input_matrix(group, name, kind)
                base.update(info)
                solvers = env["solvers"] if confirm else cold_solvers(kind == "complex")
                for result in measure(a, solvers, timeout=TIMEOUT if confirm else None):
                    print(result, flush=True)
                    writer.writerow(dict(base, **result))
                del a
            except Exception as e:
                print(repr(e), flush=True)
                writer.writerow(dict(base, status="input_error", reason=str(e)[:200]))
            file.flush()
            save(out, uri)
    env["finish_utc"] = time.strftime("%FT%TZ", time.gmtime())
    meta.write_text(json.dumps(env, indent=2) + "\n")
    save(meta, uri)


def download(confirm=False):
    from concurrent.futures import ThreadPoolExecutor

    def fetch(case):
        _, group, name = case
        dest = Path(name + ".mtx")
        if dest.exists():
            verify_input(dest, group, name)
            return
        tmp = Path(name + ".tmp")
        archive = Path(name + ".tgz")
        for host in ("sparse.tamu.edu/MM", "sparse-files.engr.tamu.edu/MM",
                     "sparse.tamu.edu/MM"):
            try:
                sp.run(["curl", "-fsSL", "--max-time", "180", "--retry", "1",
                        f"https://{host}/{group}/{name}.tar.gz", "-o", archive], check=True)
                with tmp.open("wb") as stream:
                    sp.run(["tar", "-xzOf", archive, f"{name}/{name}.mtx"], stdout=stream, check=True)
                verify_input(tmp, group, name)
                tmp.rename(dest)
                return
            except Exception as exc:
                print(str(exc), flush=True)
            finally:
                tmp.unlink(missing_ok=True)
                archive.unlink(missing_ok=True)
        raise RuntimeError(f"unable to retrieve a verified input for {group}/{name}")

    with ThreadPoolExecutor(4) as executor:
        list(executor.map(fetch, selected(confirm)))


if __name__ == "__main__":
    if sys.argv[1] in ("download", "download-confirm"):
        download(confirm=sys.argv[1] == "download-confirm")
    elif sys.argv[1] == "smoke":
        smoke()
    elif sys.argv[1] in ("binaries", "binary-current"):
        binary_info(current_only=sys.argv[1] == "binary-current")
    elif sys.argv[1] == "confirm":
        run(*sys.argv[2:], confirm=True)
    else:
        run(*sys.argv[1:])
