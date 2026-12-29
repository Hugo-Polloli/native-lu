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
GOLD = 1e-10
ROOT = Path(__file__).resolve().parent
CLOCK = time.perf_counter
FIELDS = ["id", "n", "nnz", "mtx_sha256", "solver", "status", "reason",
          "repeat", "order", "factor_ms", "solve_ms", "total_ms", "eta", "ir_steps"]


def mkl():
    lib = ct.CDLL("libmkl_rt.so.3", mode=ct.RTLD_GLOBAL)
    lib.mkl_set_num_threads.restype = None
    lib.mkl_set_num_threads(ct.byref(ct.c_int(8)))
    assert lib.mkl_get_max_threads() == 8
    lib.pardiso.restype = lib.pardisoinit.restype = None
    return lib


def pardiso(lib, a, b, check=False):
    assert a.format == "csr" and a.indices.dtype == a.indptr.dtype == np.int32
    assert a.has_canonical_format and a.data.dtype == b.dtype == np.complex128
    pt = (ct.c_void_p * 64)()
    ip = (ct.c_int * 64)()
    x = np.empty_like(b)
    perm = np.zeros(len(b), dtype=np.int32)
    ptr = lambda v: v.ctypes.data_as(ct.c_void_p)
    integer = lambda i: ct.byref(ct.c_int(i))
    err = ct.c_int()
    lib.pardisoinit(pt, integer(13), ip)
    for k, v in IPARM.items():
        ip[k] = v
    ip[26] = int(check)

    def call(phase):
        lib.pardiso(pt, integer(1), integer(1), integer(13), integer(phase),
                    integer(len(b)), ptr(a.data), ptr(a.indptr), ptr(a.indices),
                    ptr(perm), integer(1), ip, integer(0), ptr(b), ptr(x), ct.byref(err))
        if err.value:
            raise RuntimeError(f"PARDISO phase {phase} code {err.value}")

    try:
        start = CLOCK()
        call(11)
        call(22)
        factored = CLOCK()
        call(33)
        end = CLOCK()
        return x, factored - start, end - factored, ip[6]
    finally:
        call(-1)


def worker(conn, solver, a, b, norm):
    try:
        if solver == "pardiso":
            lib = mkl()
            csr = a.tocsr()
        elif solver != "superlu":
            source = Path(solver).resolve()
            sys.path.insert(0, str(source / "python"))
            os.environ["NATIVE_LU_LIB"] = str(source / "target/release/libnative_lu.so")
            from native_lu import NativeLuSolver
        conn.send("ready")
        while conn.recv():
            ir = ""
            if solver == "pardiso":
                x, factor, solve, ir = pardiso(lib, csr, b.copy())
            else:
                start = CLOCK()
                if solver == "superlu":
                    lu = splu(a)
                else:
                    lu = NativeLuSolver(num_threads=8)
                    lu.analyze(len(b), a.indptr, a.indices, a.data)
                    lu.factor(a.data)
                factored = CLOCK()
                x = lu.solve(b)
                end = CLOCK()
                factor, solve = factored - start, end - factored
                del lu
            den = norm * np.max(np.abs(x)) + np.max(np.abs(b))
            eta = np.max(np.abs(a @ x - b)) / den
            if not np.isfinite(den) or not np.isfinite(eta) or eta > GOLD:
                raise ValueError(f"backward error {eta} denominator {den}")
            conn.send(dict(factor_ms=1000 * factor, solve_ms=1000 * solve,
                           total_ms=1000 * (factor + solve), eta=eta, ir_steps=ir))
    except Exception as e:
        conn.send(f"{type(e).__name__} {str(e)[:200]}")


def measure(a, solvers):
    # The RHS is independent of A, including for rank-deficient controls.
    rng = np.random.default_rng(130)
    b = rng.standard_normal(a.shape[0])
    if np.iscomplexobj(a):
        b = b + 1j * rng.standard_normal(len(b))
    norm = np.max(abs(a).sum(axis=1))
    ctx = mp.get_context("fork")
    active = {}
    remaining = dict.fromkeys(solvers, TIMEOUT)
    for name in solvers:
        parent, child = ctx.Pipe()
        p = ctx.Process(target=worker, args=(child, name, a, b, norm), daemon=True)
        p.start()
        child.close()
        active[name] = (parent, p)
    for rep in range(-1, 3):
        offset = (rep + 1) % len(solvers)
        for order, name in enumerate(solvers[offset:] + solvers[:offset]):
            if name not in active:
                continue
            conn, proc = active[name]
            row = dict(solver=name, repeat=rep, order=order)
            try:
                if rep == -1:
                    if not conn.poll(30):
                        raise TimeoutError("setup")
                    msg = conn.recv()
                    if msg != "ready":
                        raise RuntimeError(msg)
                start = CLOCK()
                conn.send(True)
                if not conn.poll(remaining[name]):
                    raise TimeoutError("60 s total")
                data = conn.recv()
                remaining[name] -= CLOCK() - start
                if isinstance(data, str):
                    raise RuntimeError(data)
                yield dict(row, status="gold", **data)
                if rep < 2:
                    continue
                conn.send(False)
                proc.join(2)
            except TimeoutError as e:
                yield dict(row, status="timeout", reason=str(e))
            except Exception as e:
                yield dict(row, status="error", reason=f"{type(e).__name__} {e}")
            if proc.is_alive():
                proc.kill()
            proc.join()
            del active[name]


def smoke():
    from scipy.sparse import diags
    lib = mkl()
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
    assert np.array_equal(c, ab)
    a = diags([1j, 4+2j, -1.], [-1, 0, 1], shape=(512, 512), format="csr")
    b = np.ones(512, dtype=complex)
    x, *_ = pardiso(lib, a, b, check=True)
    assert np.max(abs(a @ x - b)) < 1e-12
    print("mtype=13 phases=11,22,33,-1 iparm[26]=1 passed")


def save(path, uri):
    if uri:
        for attempt in range(3):
            try:
                sp.run(["gcloud", "storage", "cp", str(path), uri + "/" + path.name],
                       check=True, timeout=60)
                return
            except sp.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(2)


def run(arch, uri):
    cases = json.loads((ROOT / "manifest.json").read_text())
    assert len(os.sched_getaffinity(0)) == 8
    out = Path(f"results_complex_{arch}.csv")
    meta = Path(f"bench_env_complex_{arch}.json")
    test = sp.run([sys.executable, __file__, "smoke"], stderr=sp.STDOUT,
                  stdout=sp.PIPE, text=True, env=dict(os.environ, MKL_VERBOSE="1"))
    print(test.stdout[-1500:], flush=True)
    test.check_returncode()
    if "MKL_VERBOSE" not in test.stdout or "NThr:8" not in test.stdout or "2026.3" not in test.stdout:
        raise RuntimeError("Unexpected oneMKL runtime or thread count")
    env = dict(platform=platform.platform(), cpu=sp.check_output(["lscpu"], text=True),
               affinity=sorted(os.sched_getaffinity(0)), python=sys.version, scipy=scipy.__version__,
               numpy=np.__version__, mkl_smoke=test.stdout, mtype=13, iparm=IPARM,
               native_lu="1.3.0", baseline="fe87b8a", source_sha256=Path("source.sha").read_text().strip(),
               rustc=sp.check_output(["rustc", "-V"], text=True).strip(),
               variables={k: os.getenv(k) for k in ("RUSTFLAGS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                          "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC", "MKL_VERBOSE", "OMP_WAIT_POLICY")},
               image="dl-labs-bench-v1", machine=os.environ["MACHINE"], zone=os.environ["ZONE"],
               start_utc=time.strftime("%FT%TZ", time.gmtime()), timeout_s=TIMEOUT, gold=GOLD)
    meta.write_text(json.dumps(env, indent=2) + "\n")
    save(meta, uri)
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for kind, group, name in cases:
            base = dict(id=f"{group}/{name}")
            print(base["id"], flush=True)
            try:
                path = Path(name + ".mtx")
                with path.open("rb") as f:
                    base["mtx_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
                a = mmread(path).tocsc()
                a.sum_duplicates()
                a.sort_indices()
                assert np.iscomplexobj(a) == (kind == "complex") and a.shape[0] == a.shape[1]
                base.update(n=a.shape[0], nnz=a.nnz)
                solvers = ["current", "pardiso", "superlu"] if kind == "complex" else ["current", "baseline"]
                for result in measure(a, solvers):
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


def download():
    from concurrent.futures import ThreadPoolExecutor

    def fetch(case):
        _, group, name = case
        dest = Path(name + ".mtx")
        tmp = Path(name + ".tmp")
        for host in ("sparse.tamu.edu/MM", "sparse-files.engr.tamu.edu/MM",
                     "sparse.tamu.edu/MM"):
            try:
                sp.run(["curl", "-fsSL", "--max-time", "180", "--retry", "1",
                        f"https://{host}/{group}/{name}.tar.gz", "-o", name + ".tgz"], check=True)
                with tmp.open("wb") as stream:
                    sp.run(["tar", "-xzOf", name + ".tgz", f"{name}/{name}.mtx"],
                           stdout=stream, check=True)
                tmp.rename(dest)
                Path(name + ".tgz").unlink()
                return
            except Exception as exc:
                print(str(exc), flush=True)
        Path(name + ".failed").touch()

    with ThreadPoolExecutor(4) as executor:
        list(executor.map(fetch, json.loads((ROOT / "manifest.json").read_text())))


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download()
    elif sys.argv[1] == "smoke":
        smoke()
    else:
        run(*sys.argv[1:])
