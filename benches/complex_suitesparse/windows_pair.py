"""Paired Windows checks on two cores or one KLU circuit core. One complete matrix per launch."""
import argparse
import ctypes as ct
import csv
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import subprocess as sp
import sys
import tempfile

# Spawned processes inherit both the affinity and these thread limits before
# importing NumPy, SciPy, the Intel OpenMP runtime or either solver wrapper.
CPUS = [8, 10]
# threadpoolctl otherwise sets this to True when a spawned worker imports
# SciPy. Keep Intel OpenMP's duplicate-runtime check on in every process.
VARIABLES = dict(MKL_NUM_THREADS="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                 KMP_DUPLICATE_LIB_OK="FALSE",
                 MKL_DYNAMIC="FALSE", KMP_AFFINITY="none", OMP_WAIT_POLICY="PASSIVE", NATIVE_LU_THREADS="2",
                 MKL_VERBOSE="0", NLU_PROBE="", MKL_INTERFACE_LAYER="LP64", MKL_THREADING_LAYER="INTEL")
# Rotate two positions per repeat. Both FP64 revisions and PARDISO
# occupy positions 0, 2 and 4 once each. Both mixed revisions and
# SuperLU occupy 1, 3 and 5 once each.
PREFIXES = ("OMP_", "KMP_", "GOMP_", "MKL_", "NATIVE_LU_")
SOLVERS = ["current", "current_fp32", "pardiso", "measured_fp32", "measured", "superlu"]
MEASURED = "fd8049d807b218a770ef5f56d2586c1d36b225ce"
TIMEOUT = 120
ROOT = Path(__file__).resolve().parents[2]


def limits(cpus):
    n = str(len(cpus))
    return dict(VARIABLES, MKL_NUM_THREADS=n, OMP_NUM_THREADS=n, NATIVE_LU_THREADS=n)


def pin(cpus=CPUS):
    import psutil
    p = psutil.Process()
    p.cpu_affinity(cpus)
    if p.cpu_affinity() != cpus:
        raise RuntimeError("affinity mismatch")
    for k in list(os.environ):
        if k.startswith(PREFIXES):
            del os.environ[k]
    os.environ.update(limits(cpus))


def physical_cores(cpus=CPUS):
    """Return all logical CPU masks for processor cores on this Windows host."""
    class Entry(ct.Structure):
        _fields_ = [("mask", ct.c_size_t), ("relation", ct.c_int),
                    ("details", ct.c_uint64 * 2)]

    info = ct.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformation
    info.argtypes = [ct.POINTER(Entry), ct.POINTER(ct.c_uint32)]
    info.restype = ct.c_int
    size = ct.c_uint32()
    if info(None, ct.byref(size)) or ct.get_last_error() != 122:
        raise ct.WinError(ct.get_last_error())
    count, leftover = divmod(size.value, ct.sizeof(Entry))
    if not count or leftover:
        raise RuntimeError("invalid CPU topology size")
    entries = (Entry * count)()
    if not info(entries, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    masks = sorted(e.mask for e in entries if e.relation == 0)
    selected = sum(1 << cpu for cpu in cpus)
    if sum(bool(mask & selected) for mask in masks) != len(cpus):
        raise RuntimeError("expected separate physical cores")
    return masks


def runtime(cpus=CPUS):
    from reuse import verify_modules

    def find(package, filename):
        d = md.distribution(package)
        return next(d.locate_file(f).resolve(strict=True) for f in d.files if f.name.lower() == filename)

    rt = find("mkl", "mkl_rt.3.dll")
    omp = find("intel-openmp", "libiomp5md.dll")
    handles = [os.add_dll_directory(str(d)) for d in {rt.parent, omp.parent}]
    original = os.environ["PATH"]
    try:
        os.environ["PATH"] = os.pathsep.join([str(rt.parent), str(omp.parent), original])
        # The dispatcher may load its threading layer lazily. Bind the
        # exact Intel OpenMP runtime before any dispatcher entry point.
        openmp = ct.CDLL(str(omp))
        lib = ct.CDLL(str(rt))
        lib.search_dirs = handles
        lib.openmp = openmp
        lib.MKL_Set_Num_Threads.restype = None
        lib.MKL_Set_Num_Threads.argtypes = [ct.c_int]
        lib.MKL_Set_Num_Threads(len(cpus))
        if lib.MKL_Get_Max_Threads() != len(cpus) or lib.MKL_Get_Dynamic():
            raise RuntimeError("wrong PARDISO thread limit")
        verify_modules([rt, omp])
    finally:
        os.environ["PATH"] = original
    lib.modules = (rt, omp)
    lib.pardiso.restype = lib.pardisoinit.restype = None
    return lib


def setup(sources, target, conn, solver, a, b, norm, *, cpus=CPUS):
    import psutil
    import run

    def native(name):
        root, library = sources[name.split("_")[0]]
        return run.native_solver(name, source=root, path=library, threads=len(cpus))

    process = psutil.Process()
    mkl = None

    def load_mkl():
        nonlocal mkl
        mkl = runtime(cpus)
        return mkl

    class CheckedPipe:
        # Keep checks outside factor and solve timers, including on failures.
        # Check again after OpenMP has had a chance to initialize.
        recv = conn.recv

        def send(self, value):
            if process.cpu_affinity() != cpus:
                value = "worker affinity changed"
            elif mkl is not None and (mkl.MKL_Get_Max_Threads() != len(cpus) or mkl.MKL_Get_Dynamic()):
                value = "PARDISO thread limit changed"
            conn.send(value)

    if (process.cpu_affinity() != cpus or any(k.startswith(PREFIXES) and k not in VARIABLES for k in os.environ)
            or any(os.getenv(k, "") != v for k, v in limits(cpus).items())):
        conn.send("worker did not inherit thread limits")
        return
    target(CheckedPipe(), solver, a, b, norm, load_native=native, load_mkl=load_mkl)


def archive(revision, root, *, wrapper_only=False):
    from pack import archived_sources
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("use a complete git commit hash")
    inputs = hashlib.sha256()
    for rel, data in sorted(archived_sources(revision, False)):
        inputs.update(f"{hashlib.sha256(data).hexdigest()}  {rel}\n".encode())
        if not wrapper_only or rel.startswith("python/native_lu/"):
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    return inputs.hexdigest()


def build(revision, path):
    """Build the exact archived inputs once, outside the CPU timing reservation."""
    path = path.resolve()
    receipt = path.with_suffix(".build.json")
    if path.suffix != ".dll" or path.exists() or receipt.exists():
        raise ValueError("choose a fresh DLL path")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)
        digest = archive(revision, root)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("CARGO_TARGET_", "CARGO_PROFILE_RELEASE_"))
               and k not in ("CARGO_BUILD_TARGET", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}
        env.update(RUSTFLAGS="-D warnings", CARGO_INCREMENTAL="0", CARGO_TARGET_DIR=str(root / "target"))

        def version(tool):
            return sp.check_output([tool, "-vV"], text=True, cwd=root, env=env, timeout=30).strip()

        command = ["cargo", "build", "--release", "--lib", "--offline", "--locked", "-j", "2"]
        info = dict(revision=revision, source_sha256=digest, rustc=version("rustc"),
                    cargo=version("cargo"), rustflags=env["RUSTFLAGS"], command=command)
        sp.run(command, cwd=root, env=env, timeout=600, check=True)
        dll = root / "target/release/native_lu.dll"
        info["sha256"] = hashlib.sha256(dll.read_bytes()).hexdigest()
        dll.rename(path)
        with receipt.open("x") as f:
            json.dump(info, f, indent=2)
        print(path.name, revision, info["sha256"])


def binary(path, revision, digest):
    lib = ct.CDLL(str(path))
    lib.native_lu_version.restype = ct.c_char_p
    lib.native_lu_simd_level.restype = ct.c_int32
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    info = json.loads(path.with_suffix(".build.json").read_text())
    if (info["revision"], info["source_sha256"], info["sha256"]) != (revision, digest, sha):
        raise ValueError(f"{path.name} does not match its archived build")
    return dict(info, version=lib.native_lu_version().decode(), simd=lib.native_lu_simd_level())


def observe(args, scratch):
    import psutil
    import winreg
    from threadpoolctl import threadpool_limits
    import run
    sys.path.insert(0, str(ROOT / "benches"))
    from check_refactor import suite_for

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    kind, group, name = next(c for c in run.selected() if "/".join(c[1:]) == args.case)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / (name + suffix)).exists() for suffix in (".csv", ".json")):
        raise FileExistsError(f"prior data present for {name}")
    current = args.revision
    if current == MEASURED:
        raise ValueError("the two revisions are identical")
    root = Path(scratch).resolve(strict=True)
    sources, builds = {}, {}
    for label, revision, path in [("measured", MEASURED, args.measured_library),
                                   ("current", current, args.library)]:
        path = path.resolve(strict=True)
        digest = archive(revision, root / label, wrapper_only=True)
        sources[label] = (root / label, path)
        builds[label] = binary(path, revision, digest)
    if builds["current"]["sha256"] == builds["measured"]["sha256"]:
        raise ValueError("the two DLLs are identical")
    extra = {}
    if args.klu_probe:
        import reuse
        if kind != "real" or name not in reuse.CIRCUITS:
            raise ValueError("the single-core comparison requires a circuit")
        adapter = args.klu_probe.resolve(strict=True)
        loaded = reuse.Klu(adapter)
        lib = ct.CDLL(str(adapter.with_name("libklu.dll")))
        lib.klu_version.argtypes = [ct.POINTER(ct.c_int32)]
        lib.klu_version.restype = None
        version = (ct.c_int32 * 3)()
        lib.klu_version(version)
        files = loaded.dlls
        extra.update(klu=list(version), update="two_outer_products_v1",
                     klu_dlls={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        cpus = CPUS[:1]
        solvers = ["current_1t", "klu", "measured_1t"]
        timeout = 60
        target = partial(reuse.worker, load_klu=partial(reuse.Klu, adapter))
        fields = reuse.FIELDS
    else:
        # Run the matrix checker in its own untimed, verbose process.
        # The parent's dispatcher and every worker start with fresh state.
        smoke = sp.check_output([sys.executable, __file__, "--smoke"], text=True, stderr=sp.STDOUT, timeout=60)
        from audit_alpha import check_mkl
        check_mkl(smoke, len(CPUS))
        mkl = runtime()
        buf = ct.create_string_buffer(512)
        mkl.mkl_get_version_string(buf, 512)
        if "2026.3" not in buf.value.decode():
            raise ValueError("expected oneMKL 2026.3")
        extra.update(mkl=buf.value.decode().strip(), iparm=run.IPARM,
                     mkl_dlls={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in mkl.modules})
        cpus, solvers, timeout = CPUS, SOLVERS, TIMEOUT
        target, fields = run.worker, run.FIELDS
    meta = suite_for(kind == "complex").cases[args.case]
    path = (args.matrix_dir if kind == "complex" else ROOT) / meta["mtx_path"]
    clock = lambda: datetime.now(timezone.utc).isoformat(timespec="microseconds")
    host = dict(start=clock(), free_before=psutil.virtual_memory().available,
                utc_offset_min=int(datetime.now().astimezone().utcoffset().total_seconds() // 60))
    with threadpool_limits(limits=len(cpus)):
        a, info = run.input_matrix(group, name, kind, path)
    env = dict(cpu=cpu, cpus=cpus, core_masks=physical_cores(cpus), os=platform.platform(),
               builds=builds, scipy=run.scipy.__version__, numpy=run.np.__version__,
               python=platform.python_version(), variables=limits(cpus),
               timeout_s=timeout, repeats=run.REPEATS, solvers=solvers, **extra)
    host["workers_started"] = clock()
    if not args.klu_probe:
        # Keep the dispatch line and matrix check, omit process-local addresses.
        host["mkl_smoke"] = re.sub(r"0x[\da-fA-F]+", "<address>", smoke)
    psutil.cpu_percent(percpu=True)
    records = list(run.measure(a, solvers, target=target, setup=partial(setup, sources, cpus=cpus),
                               context="spawn", timeout=timeout, rotation=1 if args.klu_probe else 2))
    load = psutil.cpu_percent(percpu=True)
    host.update(end=clock(), free_after=psutil.virtual_memory().available, logical_cpu_pct=load)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        csv_file, meta_file = Path(tmp) / (name + ".csv"), Path(tmp) / (name + ".json")
        write_result(csv_file, meta_file, args.case, fields, records, info, env, host)
        csv_file.rename(args.output / csv_file.name)
        # A complete JSON file marks this observation as ready for auditing.
        meta_file.rename(args.output / meta_file.name)
    print(args.case, len(records), "observations", host["start"], host["end"], flush=True)


def write_result(csv_file, meta_file, case, fields, records, info, env, host):
    with csv_file.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in records:
            writer.writerow(dict(id=case, **info, **result))
            if result["status"] != "gold":
                print(result, flush=True)
    with meta_file.open("x") as f:
        json.dump(dict(id=case, env=env, host=host), f, indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--build"] and len(sys.argv) == 4:
        build(sys.argv[2], Path(sys.argv[3]))
        sys.exit(0)
    if sys.argv[1:] == ["--smoke"]:
        pin()
        os.environ["MKL_VERBOSE"] = "1"
        import run
        run.smoke(runtime)
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--measured-library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--klu-probe", type=Path, help="run the one-core circuit comparison")
    args = parser.parse_args()
    pin(CPUS[:1] if args.klu_probe else CPUS)
    with tempfile.TemporaryDirectory() as tmp:
        observe(args, tmp)
