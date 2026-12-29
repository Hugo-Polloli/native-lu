#!/usr/bin/env python3
"""Deterministic release packager and offline verifier for `native-lu`.

Builds:
- `<repo-root>/SHA256SUMS` (LF only, all tracked files except the manifest in a Git checkout)
- `<output-dir>/native-lu-<version>.zip` (top-level prefix `native-lu-<version>/`)
- `<output-dir>/SHA256SUMS` (strictly LF line endings, covering the release zip)

Use `--checksums-only` to refresh the root manifest without creating an archive.
In a checkout the manifest covers working files named by the Git index. Stage new
files first. Outside Git it covers the source package. Archive membership always
uses the release allowlist separately.

Packaged contents inside `native-lu-<version>.zip`:
- Prebuilt release binaries (from `target/release/`):
  - `bin/native_lu.dll` (or `libnative_lu.so` / `libnative_lu.dylib`)
  - `bin/native_lu.dll.lib` (when present on Windows)
  - `bin/native-lu-bench.exe` (or `native-lu-bench`)
- Pure-Rust zero-dependency source crate:
  - `Cargo.toml`, `Cargo.lock`, `src/**`, `tests/**`
- C header and language bindings:
  - `include/native_lu.h`, `python/native_lu/**`, `adapters/julia/NativeLU.jl`
- Documentation, licensing, audit, and technical paper:
  - `LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `CHANGELOG.md`, `DESIGN.md`,
    `BENCHMARK_REPORT.md` (if present), `audit_v10/REDTEAM_REPORT.md` (if present),
    `paper/main.tex`, `paper/references.bib`, `paper/generate_figures.py`,
    `paper/figures/*.pdf`, `paper/main.pdf`, `scripts/build_release_zip.py`
- Reproducible benchmark scripts, manifest, and raw CSV/JSON artifacts:
  - `benches/*.py`, `benches/manifest_unsym_100.json`, `benches/results_*.csv`,
    `benches/mkl_dgemm_amd_cap.json` (if present), `benches/faer_baseline/Cargo.toml`,
    `benches/faer_baseline/Cargo.lock`, `benches/faer_baseline/src/**`
- Internal `SHA256SUMS` (strictly LF line endings) covering every packaged file.

Strictly excludes `.git/`, `target/`, `benches/matrices*/`, `benches/faer_baseline/target/`,
`__pycache__/`, `dist/`, `*.pdb`, `*.mtx`, and LaTeX build intermediates (`*.aux`, `*.log`,
`*.out`, `*.bbl`, `*.blg`, `*.toc`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__:
    from .build_wheel import parse_cargo_version
else:
    # Resolve the sibling script even under Python's isolated (-I) mode.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from build_wheel import parse_cargo_version
    finally:
        sys.path.pop(0)

FIXED_ZIP_DATE_TIME = (2026, 12, 26, 0, 0, 0)

SKIP_DIR_NAMES = {
    ".git",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "node_modules",
    "experiments",
}

FORBIDDEN_SUFFIXES = (
    ".pdb",
    ".exp",
    ".o",
    ".obj",
    ".d",
    ".rlib",
    ".pyc",
    ".pyo",
    ".aux",
    ".log",
    ".out",
    ".bbl",
    ".blg",
    ".toc",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".mtx",
    ".tar.gz",
    ".tgz",
    ".tar",
    ".zip",
    ".swp",
    ".swo",
    ".tmp",
    ".bak",
)

EXECUTABLE_SUFFIXES = {".sh", ".py", ".exe"}

REQUIRED_EXACT_FILES = [
    "Cargo.toml",
    "Cargo.lock",
    "DESIGN.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "CHANGELOG.md",
    "include/native_lu.h",
    "adapters/julia/NativeLU.jl",
    "scripts/build_release_zip.py",
    "scripts/build_wheel.py",
    "scripts/verify_wheel.py",
    "pyproject.toml",
    "benches/bench_python_refactor.py",
    "benches/check_refactor.py",
    "paper/main.tex",
    "paper/references.bib",
    "paper/generate_figures.py",
    "paper/main.pdf",
    "benches/manifest_unsym_100.json",
    "benches/manifest_heldout_unsym.json",
    "benches/fetch_heldout.py",
    "benches/mkl_pardiso_baseline.py",
    "benches/scipy_baselines.py",
    "benches/verify_and_bench.py",
    "benches/suitesparse_fetch.py",
]

OPTIONAL_EXACT_FILES = [
    "BENCHMARK_REPORT.md",
    "audit_v10/REDTEAM_REPORT.md",
    "audit_v10/check_zero_deps.py",
    "audit_v10/audit_4_interfaces_singular.py",
    "audit_v10/singular_4iface_results.json",
    "benches/bench_env_v10.json",
    "benches/bench_env_heldout_v10.json",
    "benches/mkl_dgemm_amd_cap.json",
    "benches/report_smoke20_gen2.md",
    "benches/report_116_v10.md",
    "benches/report_heldout_v10.md",
    "benches/faer_baseline/Cargo.toml",
    "benches/faer_baseline/Cargo.lock",
    "benches/faer_baseline/src/main.rs",
]

REQUIRED_TREES = [
    "src",
    "tests",
    "examples",
    "python/native_lu",
    "benches/complex_suitesparse",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "src" / "lib.rs").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate native-lu repo root (Cargo.toml + src/lib.rs) upward from {start}"
    )


def is_forbidden_relpath(rel_posix: str) -> Optional[str]:
    """Return a reason string if `rel_posix` violates any exclusion rule, else None."""
    parts = rel_posix.split("/")
    for part in parts[:-1]:
        if part in SKIP_DIR_NAMES:
            return f"forbidden directory component '{part}'"
    if len(parts) >= 2 and parts[0] == "benches" and parts[1].startswith("matrices"):
        return f"forbidden matrices directory '{parts[1]}'"
    lower = rel_posix.lower()
    # Allow prebuilt binaries strictly inside top-level `bin/`
    if parts[0] == "bin" and len(parts) == 2:
        if lower.endswith((".dll", ".dll.lib", ".so", ".dylib", ".exe")) or parts[1] == "native-lu-bench":
            return None
    for suf in FORBIDDEN_SUFFIXES:
        if lower.endswith(suf):
            return f"forbidden file suffix '{suf}'"
    if lower.endswith((".dll", ".so", ".dylib", ".exe", ".lib")):
        return f"binary artifact outside bin/: '{rel_posix}'"
    return None


def audit_zero_external_dependencies(cargo_toml_text: str, label: str = "Cargo.toml") -> None:
    """Ensure root Cargo.toml declares strictly zero third-party crates."""
    in_deps = False
    for raw_line in cargo_toml_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            in_deps = (
                line in {"[dependencies]", "[dev-dependencies]", "[build-dependencies]"}
                or (line.startswith("[target.") and "dependencies]" in line)
            )
            continue
        if in_deps and "=" in line:
            raise ValueError(
                f"Zero-dependency policy violated in {label}: {raw_line.strip()}"
            )


def tracked_files(repo_root: Path) -> Optional[set[str]]:
    """Read the index once, including stage and mode, before reading any paths."""
    repo_root = repo_root.resolve()
    if not (repo_root / ".git").exists():
        return None
    raw = subprocess.check_output(["git", "ls-files", "-z", "--stage"], cwd=repo_root)
    entries = set()
    for record in raw.decode("utf-8").split("\0"):
        if not record:
            continue
        header, rel = record.split("\t", 1)
        mode, _, stage = header.split()
        if stage != "0" or rel in entries:
            raise ValueError(f"Unmerged or duplicate index entry: {rel!r}")
        if mode not in {"100644", "100755"} or any(c in rel for c in "\n\r\\"):
            raise ValueError(f"Expected a regular file with a single-line POSIX name: {rel!r}")
        path = repo_root / rel
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            raise ValueError(f"Expected a regular working file: {rel!r}")
        entries.add(rel)
    if "Cargo.toml" not in entries:
        raise ValueError("Cargo.toml is absent from the Git index")
    return entries


def collect_tree(repo_root: Path, subdir: str, tracked: Optional[set[str]] = None) -> List[Tuple[str, bytes]]:
    base = repo_root / subdir
    if not base.is_dir():
        raise FileNotFoundError(f"Required directory missing: {base}")
    collected: List[Tuple[str, bytes]] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(repo_root).as_posix()
            if (tracked is not None and rel not in tracked) or is_forbidden_relpath(rel) is not None:
                continue
            collected.append((rel, fpath.read_bytes()))
    if not collected:
        raise RuntimeError(f"Required directory '{subdir}' yielded zero files")
    return collected


def collect_prebuilt_binaries(repo_root: Path, require_bins: bool = True) -> List[Tuple[str, bytes]]:
    """Locate prebuilt release shared library and CLI binary in target/release/."""
    rel_dir = repo_root / "target" / "release"
    collected: List[Tuple[str, bytes]] = []

    if sys.platform.startswith("win"):
        lib_candidates = ["native_lu.dll"]
        opt_candidates = ["native_lu.dll.lib"]
        cli_candidates = ["native-lu-bench.exe"]
    elif sys.platform == "darwin":
        lib_candidates = ["libnative_lu.dylib"]
        opt_candidates = []
        cli_candidates = ["native-lu-bench"]
    else:
        lib_candidates = ["libnative_lu.so"]
        opt_candidates = []
        cli_candidates = ["native-lu-bench"]

    for group_name, cands in (("shared library", lib_candidates), ("CLI binary", cli_candidates)):
        found = None
        for fname in cands:
            p = rel_dir / fname
            if p.is_file():
                found = p
                break
        if found is None:
            if require_bins:
                raise FileNotFoundError(
                    f"Required prebuilt {group_name} not found in {rel_dir} (expected {cands}). "
                    "Build first with `cargo build --release --offline`."
                )
        else:
            collected.append((f"bin/{found.name}", found.read_bytes()))

    for fname in opt_candidates:
        p = rel_dir / fname
        if p.is_file():
            collected.append((f"bin/{p.name}", p.read_bytes()))

    return collected


def format_lf_checksums(entries: Dict[str, bytes]) -> bytes:
    """Format strictly LF-terminated SHA256SUMS manifest sorted by relative POSIX path."""
    lines = [
        f"{sha256_bytes(entries[rel])}  {rel}"
        for rel in sorted(entries.keys())
        if rel != "SHA256SUMS"
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    assert b"\r" not in raw, "CR byte detected in SHA256SUMS"
    return raw


def build_package_manifest(
    repo_root: Path,
    *,
    include_binaries: bool = True,
) -> Tuple[Dict[str, bytes], Dict[str, bytes]]:
    """Collect release archive entries and repo-root reproducible manifest entries."""
    repo_root = repo_root.resolve()
    repo_entries: Dict[str, bytes] = {}
    tracked = tracked_files(repo_root)

    def included(path: Path) -> bool:
        rel = path.relative_to(repo_root).as_posix()
        return (tracked is None or rel in tracked) and path.is_file() and not path.is_symlink()

    for rel in REQUIRED_EXACT_FILES:
        src = repo_root / rel
        if not included(src):
            raise FileNotFoundError(f"Required release file missing or untracked: {src}")
        repo_entries[rel] = src.read_bytes()

    for rel in OPTIONAL_EXACT_FILES:
        src = repo_root / rel
        if included(src):
            repo_entries[rel] = src.read_bytes()

    # Collect all raw benchmark result CSVs in benches/ and Intel Xeon artifacts
    bench_dir = repo_root / "benches"
    if bench_dir.is_dir():
        for csv_path in sorted(bench_dir.glob("results_*.csv")):
            if included(csv_path):
                rel = csv_path.relative_to(repo_root).as_posix()
                repo_entries[rel] = csv_path.read_bytes()
        intel_dir = bench_dir / "intel_xeon_8581c"
        if intel_dir.is_dir():
            for p in sorted(intel_dir.iterdir()):
                if included(p) and is_forbidden_relpath(p.relative_to(repo_root).as_posix()) is None:
                    rel = p.relative_to(repo_root).as_posix()
                    repo_entries[rel] = p.read_bytes()

    # Collect generated vector PDF/PNG figures under paper/figures/
    fig_dir = repo_root / "paper" / "figures"
    if fig_dir.is_dir():
        for fig_path in sorted(fig_dir.iterdir()):
            if included(fig_path) and fig_path.suffix.lower() in {".pdf", ".png"}:
                rel = fig_path.relative_to(repo_root).as_posix()
                repo_entries[rel] = fig_path.read_bytes()

    for subdir in REQUIRED_TREES:
        for rel, data in collect_tree(repo_root, subdir, tracked):
            repo_entries[rel] = data

    # Audit zero external dependencies in root Cargo.toml
    audit_zero_external_dependencies(
        repo_entries["Cargo.toml"].decode("utf-8"),
        label="Cargo.toml",
    )

    zip_entries: Dict[str, bytes] = dict(repo_entries)
    if include_binaries:
        for rel, data in collect_prebuilt_binaries(repo_root, require_bins=True):
            zip_entries[rel] = data

    # Verify exclusion guard on every collected entry
    for rel in sorted(zip_entries.keys()):
        reason = is_forbidden_relpath(rel)
        if reason is not None:
            raise RuntimeError(f"Exclusion rule violated for '{rel}': {reason}")

    zip_entries["SHA256SUMS"] = format_lf_checksums(zip_entries)
    return zip_entries, repo_entries


def write_deterministic_zip(
    zip_path: Path,
    top_prefix: str,
    entries: Dict[str, bytes],
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for rel in sorted(entries.keys()):
            arcname = f"{top_prefix}/{rel}"
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            mode = 0o755 if Path(rel).suffix.lower() in EXECUTABLE_SUFFIXES else 0o644
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, entries[rel])


def verify_lf_and_checksums(root_dir: Path, sums_path: Path, *, allow_extra: bool = False) -> int:
    raw = sums_path.read_bytes()
    if b"\r" in raw:
        raise RuntimeError(f"CRLF detected in {sums_path}; strictly LF line endings required")
    text = raw.decode("utf-8")
    expected: Dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {line!r}")
        expected[parts[1]] = parts[0]

    if not allow_extra:
        actual_files = set()
        for cur_root, _, files in os.walk(root_dir):
            for fname in files:
                fpath = Path(cur_root) / fname
                rel = fpath.relative_to(root_dir).as_posix()
                if rel == "SHA256SUMS":
                    continue
                actual_files.add(rel)
        missing = sorted(set(expected.keys()) - actual_files)
        extra = sorted(actual_files - set(expected.keys()))
        if missing or extra:
            raise RuntimeError(f"Checksum manifest mismatch: missing={missing}, extra={extra}")

    for rel, expected_hex in sorted(expected.items()):
        target = root_dir / rel
        if not target.is_file():
            raise RuntimeError(f"File listed in {sums_path} is missing: {rel}")
        actual_hex = sha256_file(target)
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel}: expected {expected_hex}, got {actual_hex}"
            )
    return len(expected)


def run_cargo_offline_suite(
    cargo_exe: str,
    cwd: Path,
    env: Dict[str, str],
    label: str,
) -> dict:
    cmd = [cargo_exe, "test", "--release", "--offline"]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Offline `{label}` failed (exit {proc.returncode}):\n{proc.stdout}"
        )

    warnings = [
        line for line in proc.stdout.splitlines()
        if re.match(r"^\s*warning(\[.*\])?:", line)
    ]
    if warnings:
        raise RuntimeError(
            f"Compiler warnings detected during offline `{label}`:\n"
            + "\n".join(warnings)
        )

    passed_total = 0
    failed_total = 0
    suites: List[int] = []
    for m in re.finditer(
        r"test result:\s+ok\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;", proc.stdout
    ):
        p = int(m.group(1))
        f = int(m.group(2))
        passed_total += p
        failed_total += f
        if p > 0 or f > 0:
            suites.append(p)

    if failed_total != 0 or passed_total == 0:
        raise RuntimeError(
            f"Unexpected cargo test summary (passed={passed_total}, failed={failed_total}):\n{proc.stdout}"
        )

    return {
        "passed": passed_total,
        "failed": failed_total,
        "warnings": len(warnings),
        "suites": suites,
        "elapsed_s": elapsed_s,
    }


def verify_release_offline(
    zip_path: Path,
    external_sums_path: Path,
    top_prefix: str,
    *,
    run_cargo_test: bool = True,
    keep_temp: bool = False,
) -> dict:
    """Extract archive into clean temp dir, verify LF SHA256SUMS, and optionally run cargo tests."""
    ext_raw = external_sums_path.read_bytes()
    if b"\r" in ext_raw:
        raise RuntimeError(f"CRLF detected in {external_sums_path}")
    ext_line = ext_raw.decode("utf-8").strip().splitlines()[0]
    ext_digest, ext_name = ext_line.split("  ", 1)
    if ext_name != zip_path.name:
        raise RuntimeError(f"External SHA256SUMS filename {ext_name!r} != {zip_path.name!r}")
    actual_zip_digest = sha256_file(zip_path)
    if actual_zip_digest != ext_digest:
        raise RuntimeError(
            f"External zip SHA-256 mismatch: expected {ext_digest}, got {actual_zip_digest}"
        )

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = zf.namelist()
        prefix_slash = f"{top_prefix}/"
        for name in names:
            if not name.startswith(prefix_slash):
                raise RuntimeError(f"Zip entry outside {prefix_slash}: {name}")
            rel = name[len(prefix_slash):]
            reason = is_forbidden_relpath(rel)
            if reason is not None:
                raise RuntimeError(f"Zip entry violates exclusion ({reason}): {name}")

    tmp_obj = tempfile.TemporaryDirectory(prefix="native_lu_v10_verify_")
    tmp_dir = Path(tmp_obj.name)
    try:
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            zf.extractall(extract_dir)

        pkg_root = extract_dir / top_prefix
        if not pkg_root.is_dir():
            raise RuntimeError(f"Expected top-level directory {top_prefix}/ inside zip")

        verified_count = verify_lf_and_checksums(pkg_root, pkg_root / "SHA256SUMS")

        lic_text = (pkg_root / "LICENSE").read_text(encoding="utf-8")
        if "PolyForm Noncommercial License 1.0.0" not in lic_text:
            raise RuntimeError("Packaged LICENSE missing PolyForm Noncommercial License 1.0.0")
        if not (pkg_root / "THIRD_PARTY_NOTICES.md").is_file():
            raise RuntimeError("Packaged THIRD_PARTY_NOTICES.md missing")
        if not (pkg_root / "paper" / "main.pdf").is_file():
            raise RuntimeError("Packaged paper/main.pdf missing")
        audit_zero_external_dependencies(
            (pkg_root / "Cargo.toml").read_text(encoding="utf-8"),
            label="Cargo.toml",
        )

        cargo_res = None
        if run_cargo_test:
            cargo_exe = shutil.which("cargo")
            if cargo_exe is None:
                raise RuntimeError("`cargo` not found on PATH for offline release verification")
            isolated_cargo_home = tmp_dir / "empty_cargo_home"
            isolated_cargo_home.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            if "RUSTUP_HOME" not in env:
                default_rustup = Path.home() / ".rustup"
                if default_rustup.is_dir():
                    env["RUSTUP_HOME"] = str(default_rustup)
            env["CARGO_HOME"] = str(isolated_cargo_home)
            env["CARGO_NET_OFFLINE"] = "true"
            env["CARGO_TERM_COLOR"] = "never"
            cargo_res = run_cargo_offline_suite(
                cargo_exe=cargo_exe,
                cwd=pkg_root,
                env=env,
                label="cargo test --release --offline",
            )

        return {
            "zip_sha256": actual_zip_digest,
            "verified_files": verified_count,
            "cargo": cargo_res,
            "temp_dir": str(tmp_dir) if keep_temp else None,
        }
    finally:
        if keep_temp:
            tmp_obj._finalizer.detach()  # type: ignore[attr-defined]
        else:
            tmp_obj.cleanup()


def root_manifest(repo_root: Path, source: Dict[str, bytes]) -> bytes:
    """Hash tracked working files without adding them to the release archive."""
    repo_root = repo_root.resolve()
    tracked = tracked_files(repo_root)
    if tracked is None:
        return format_lf_checksums(source)
    entries = {rel: (repo_root / rel).read_bytes() for rel in tracked if rel != "SHA256SUMS"}
    audit_zero_external_dependencies(entries["Cargo.toml"].decode("utf-8"))
    return format_lf_checksums(entries)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package native-lu release zip, generate LF SHA256SUMS, and verify offline."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to native-lu repository root (auto-detected if omitted).",
    )
    parser.add_argument(
        "--version",
        help="Override the version read from Cargo.toml.",
    )
    parser.add_argument(
        "--checksums-only",
        action="store_true",
        help="Refresh and verify the LF-only root manifest without creating an archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for native-lu-<version>.zip and SHA256SUMS (default: <repo-root>/dist).",
    )
    parser.add_argument(
        "--no-binaries",
        action="store_true",
        help="Omit prebuilt bin/native_lu.dll and bin/native-lu-bench.exe from zip.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip clean-temp-dir extraction and checksum verification.",
    )
    parser.add_argument(
        "--skip-cargo-test",
        action="store_true",
        help="Verify archive and LF SHA256SUMS without invoking cargo test.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary verification directory after completion.",
    )
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    repo_root = args.repo_root.resolve() if args.repo_root else detect_repo_root(script_dir)
    out_dir = args.output_dir.resolve() if args.output_dir else (repo_root / "dist")

    version = args.version or parse_cargo_version(repo_root / "Cargo.toml")
    top_prefix = f"native-lu-{version}"
    zip_path = out_dir / f"{top_prefix}.zip"
    external_sums_path = out_dir / "SHA256SUMS"
    root_sums_path = repo_root / "SHA256SUMS"

    if args.checksums_only and (repo_root / ".git").exists():
        zip_entries, repo_entries = {}, {}
    else:
        zip_entries, repo_entries = build_package_manifest(
            repo_root=repo_root,
            include_binaries=not (args.no_binaries or args.checksums_only),
        )

    # Write strictly-LF repo-root SHA256SUMS covering reproducible repo files
    root_sums_bytes = root_manifest(repo_root, repo_entries)
    root_sums_path.write_bytes(root_sums_bytes)
    checked = verify_lf_and_checksums(repo_root, root_sums_path, allow_extra=True)
    print(f"Repo SHA256SUMS: {root_sums_path} ({checked} entries, LF verified)")
    if args.checksums_only:
        return 0

    # Write deterministic release zip and dist/SHA256SUMS (strictly LF)
    write_deterministic_zip(zip_path, top_prefix, zip_entries)
    zip_digest = sha256_file(zip_path)
    ext_sums_bytes = f"{zip_digest}  {zip_path.name}\n".encode("utf-8")
    assert b"\r" not in ext_sums_bytes
    external_sums_path.write_bytes(ext_sums_bytes)

    print(f"Packaged:        {zip_path} ({zip_path.stat().st_size} bytes, {len(zip_entries)} entries)")
    print(f"Dist SHA256SUMS: {external_sums_path}")
    print(f"  {zip_digest}  {zip_path.name}")

    if not args.skip_verify:
        print("Running offline archive verification...")
        info = verify_release_offline(
            zip_path=zip_path,
            external_sums_path=external_sums_path,
            top_prefix=top_prefix,
            run_cargo_test=not args.skip_cargo_test,
            keep_temp=args.keep_temp,
        )
        cargo_info = info["cargo"]
        if cargo_info is not None:
            print(
                f"VERIFIED: {info['verified_files']} files matched internal LF SHA256SUMS; "
                f"cargo test={cargo_info['passed']} passed (suites={cargo_info['suites']}, "
                f"0 failed, 0 warnings, {cargo_info['elapsed_s']:.2f}s)."
            )
        else:
            print(
                f"VERIFIED: {info['verified_files']} files matched internal LF SHA256SUMS "
                "(cargo test skipped)."
            )
        if info["temp_dir"]:
            print(f"Temp directory retained at: {info['temp_dir']}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
