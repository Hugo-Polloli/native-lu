"""Make reproducible offline source trees, without binaries or local data."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import subprocess as sp
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BENCH = "benches/complex_suitesparse"
BASELINE = "a0e182e02fe5f6969cf9aad728114a68703d4e8b"


def safe_fp32(data):
    # The historical FP32 path changes MXCSR around Rust code. This is
    # undefined behavior even if a guard restores the register. Use a
    # separate build for this comparison only. No numerical code changes.
    start = data.index(b"/// Scoped RAII guard enabling x86")
    end = data.index(b"/// Returns `true` when `mode` explicitly", start)
    body = data[:start] + data[end:]
    call = b"let _ftz = FtzDazGuard::enter();"
    if body.count(call) != 3:
        raise ValueError("unexpected baseline MXCSR guard count")
    return b"".join(line for line in body.splitlines(keepends=True) if line.strip() != call)


DRIVER_FILES = ("run.py", "manifest.json", "challenges.json", "matrix_hashes.json",
                "reuse.py", "klu_probe.c")


def archived_sources(revision, include_driver):
    commit = sp.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=ROOT, text=True, timeout=30,
    ).strip()
    paths = ["Cargo.toml", "Cargo.lock", "src", "python"]
    if include_driver:
        paths.extend(f"{BENCH}/{name}" for name in DRIVER_FILES)
    archive = sp.check_output(["git", "archive", commit, *paths], cwd=ROOT, timeout=60)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for entry in files:
            if not entry.isfile():
                continue
            if (entry.name in paths or entry.name.startswith("src/") and entry.name.endswith(".rs")
                    or entry.name.startswith("python/") and entry.name.endswith(".py")):
                yield entry.name, files.extractfile(entry).read()


def members(revision=None):
    for name, data in archived_sources(BASELINE, False):
        yield "baseline/" + name, data
        if name == "src/numeric/fp32.rs":
            data = safe_fp32(data)
        yield "baseline_fp32/" + name, data
    if revision is not None:
        for name, data in sorted(archived_sources(revision, True)):
            yield "current/" + name, data
        return
    paths = [ROOT / f for f in ("Cargo.toml", "Cargo.lock")]
    paths.extend((ROOT / "src").rglob("*.rs"))
    paths.extend((ROOT / "python").rglob("*.py"))
    paths.extend(ROOT / BENCH / name for name in DRIVER_FILES)
    for source in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        yield "current/" + source.relative_to(ROOT).as_posix(), source.read_bytes()


def pack(path, revision=None):
    if revision is not None and not revision.strip():
        raise ValueError("empty Git revision")
    with path.open("wb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as pair:
            for name, data in members(revision):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                pair.addfile(info, io.BytesIO(data))
    with path.open("rb") as file:
        print(hashlib.file_digest(file, "sha256").hexdigest(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", help="read the current solver and driver from this Git commit")
    args = parser.parse_args()
    pack(args.output, args.revision)
