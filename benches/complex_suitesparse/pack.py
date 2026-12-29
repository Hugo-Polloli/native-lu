"""Make reproducible offline source trees, without binaries or local data."""
import gzip
import hashlib
import io
from pathlib import Path
import subprocess as sp
import sys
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
    assert body.count(call) == 3
    return b"".join(line for line in body.splitlines(keepends=True) if line.strip() != call)


def members():
    archive = sp.check_output(["git", "archive", BASELINE, "Cargo.toml", "Cargo.lock", "src", "python"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as baseline:
        for entry in baseline:
            if entry.isfile() and entry.name.endswith((".toml", ".lock", ".rs", ".py")):
                data = baseline.extractfile(entry).read()
                yield "baseline/" + entry.name, data
                if entry.name == "src/numeric/fp32.rs":
                    data = safe_fp32(data)
                yield "baseline_fp32/" + entry.name, data
    paths = [ROOT / f for f in ("Cargo.toml", "Cargo.lock")]
    paths.extend((ROOT / "src").rglob("*.rs"))
    paths.extend((ROOT / "python").rglob("*.py"))
    paths.extend(ROOT / BENCH / f for f in ("run.py", "manifest.json", "challenges.json", "matrix_hashes.json",
                                                "reuse.py", "klu_probe.c"))
    for source in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        yield "current/" + source.relative_to(ROOT).as_posix(), source.read_bytes()


def pack(path):
    with path.open("wb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as pair:
            for name, data in members():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                pair.addfile(info, io.BytesIO(data))
    with path.open("rb") as file:
        print(hashlib.file_digest(file, "sha256").hexdigest(), path)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
