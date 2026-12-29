#!/usr/bin/env python3
"""Build a platform-specific binary wheel (`py3-none-<platform>`) for `native-lu`.

Bundles the portable baseline Rust `cdylib` (`native_lu.dll` on Windows,
`libnative_lu.so` on Linux, `libnative_lu.dylib` on macOS) into
`native_lu/_libs/` while preserving runtime AVX2 / AVX-512 dispatch and
direct-source `ctypes` usage.

Uses only the Python 3 standard library.

Examples:
    # Build portable x86-64 release cdylib and package wheel into dist/
    python scripts/build_wheel.py

    # Package an already-built cdylib without re-invoking cargo
    python scripts/build_wheel.py --skip-build --lib-path target/release/native_lu.dll

    # Override wheel platform tag (e.g. inside manylinux_2_28 container)
    python scripts/build_wheel.py --platform-tag manylinux_2_28_x86_64
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FIXED_ZIP_TIME = (2026, 12, 28, 0, 0, 0)


def detect_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root upward from {start}")


def parse_pyproject_version(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    in_project = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            in_project = line == "[project]"
            continue
        if in_project:
            m = re.match(r'^version\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    raise ValueError(f"Could not parse [project].version from {pyproject_path}")


def parse_cargo_version(cargo_toml_path: Path) -> str:
    text = cargo_toml_path.read_text(encoding="utf-8")
    in_pkg = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            in_pkg = line == "[package]"
            continue
        if in_pkg:
            m = re.match(r'^version\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    raise ValueError(f"Could not parse [package].version from {cargo_toml_path}")


def default_platform_tag() -> str:
    mach = platform.machine().lower()
    if sys.platform.startswith("win"):
        if mach in ("amd64", "x86_64"):
            return "win_amd64"
        if mach in ("arm64", "aarch64"):
            return "win_arm64"
        return f"win_{mach}"
    if sys.platform.startswith("linux"):
        if mach in ("x86_64", "amd64"):
            return "manylinux_2_28_x86_64"
        if mach in ("aarch64", "arm64"):
            return "manylinux_2_28_aarch64"
        return f"linux_{mach}"
    if sys.platform == "darwin":
        if mach in ("arm64", "aarch64"):
            return "macosx_11_0_arm64"
        return "macosx_10_15_x86_64"
    raise RuntimeError(f"Unsupported platform: {sys.platform} ({mach})")


def default_cdylib_name() -> str:
    if sys.platform.startswith("win"):
        return "native_lu.dll"
    if sys.platform == "darwin":
        return "libnative_lu.dylib"
    return "libnative_lu.so"


def build_cdylib(repo_root: Path, target_cpu: Optional[str]) -> Path:
    cargo_exe = shutil.which("cargo")
    if cargo_exe is None:
        raise RuntimeError("`cargo` not found on PATH; build the cdylib first or install Rust")

    env = os.environ.copy()
    if sys.platform == "darwin" and "MACOSX_DEPLOYMENT_TARGET" not in env:
        env["MACOSX_DEPLOYMENT_TARGET"] = (
            "11.0" if platform.machine().lower() in ("arm64", "aarch64") else "10.15"
        )
    rustflags = env.get("RUSTFLAGS", "").strip()
    if target_cpu:
        flag = f"-C target-cpu={target_cpu}"
        if "target-cpu=" not in rustflags:
            rustflags = f"{rustflags} {flag}".strip()
    if rustflags:
        env["RUSTFLAGS"] = rustflags

    cmd = [cargo_exe, "build", "--release", "--offline", "--lib"]
    print(f"[build_wheel] Running: {' '.join(cmd)} (RUSTFLAGS={rustflags!r})", flush=True)
    subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)

    lib_path = repo_root / "target" / "release" / default_cdylib_name()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Expected built cdylib at {lib_path}")
    return lib_path


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def build_metadata(version: str, readme_text: str) -> bytes:
    headers = [
        "Metadata-Version: 2.4",
        "Name: native-lu",
        f"Version: {version}",
        "Summary: Pure-Rust, zero-dependency, AVX-512 + multi-threaded general unsymmetric sparse direct LU solver (PAQ = LU)",
        "Author-email: Hugo Polloli <Hugo-Polloli@users.noreply.github.com>",
        "License-Expression: PolyForm-Noncommercial-1.0.0",
        "License-File: LICENSE",
        "License-File: THIRD_PARTY_NOTICES.md",
        "Project-URL: Homepage, https://github.com/Hugo-Polloli/native-lu",
        "Project-URL: Repository, https://github.com/Hugo-Polloli/native-lu",
        "Project-URL: Changelog, https://github.com/Hugo-Polloli/native-lu/blob/main/CHANGELOG.md",
        "Keywords: sparse,linear-algebra,lu,solver,scipy,avx512,rust",
        "Classifier: Development Status :: 5 - Production/Stable",
        "Classifier: Intended Audience :: Science/Research",
        "Classifier: Intended Audience :: Developers",
        "Classifier: Operating System :: Microsoft :: Windows",
        "Classifier: Operating System :: POSIX :: Linux",
        "Classifier: Operating System :: MacOS",
        "Classifier: Programming Language :: Python :: 3",
        "Classifier: Programming Language :: Python :: 3 :: Only",
        "Classifier: Programming Language :: Rust",
        "Classifier: Topic :: Scientific/Engineering :: Mathematics",
        "Requires-Python: >=3.9",
        "Requires-Dist: numpy>=1.22",
        "Requires-Dist: scipy>=1.9",
        "Description-Content-Type: text/markdown",
        "",
        readme_text.replace("\r\n", "\n"),
    ]
    return "\n".join(headers).encode("utf-8")


def build_wheel_file(platform_tag: str) -> bytes:
    lines = [
        "Wheel-Version: 1.0",
        "Generator: native-lu-build-wheel",
        "Root-Is-Purelib: false",
        f"Tag: py3-none-{platform_tag}",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def check_binary_arch(lib_path: Path, platform_tag: str) -> None:
    """Verify the binary's machine architecture matches the target wheel platform tag."""
    data = lib_path.read_bytes()
    tag_l = platform_tag.lower()
    want_arm64 = "aarch64" in tag_l or "arm64" in tag_l
    want_x86_64 = "x86_64" in tag_l or "amd64" in tag_l
    if not (want_arm64 or want_x86_64):
        return

    detected: Optional[str] = None
    if len(data) >= 20 and data[:4] == b"\x7fELF":
        endian = "<" if data[5] == 1 else ">"
        e_machine = int.from_bytes(data[18:20], "little" if endian == "<" else "big")
        if e_machine == 0x3E:
            detected = "x86_64"
        elif e_machine == 0xB7:
            detected = "aarch64"
    elif len(data) >= 8 and data[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
        endian = "little" if data[:4] == b"\xcf\xfa\xed\xfe" else "big"
        cputype = int.from_bytes(data[4:8], endian)
        if cputype == 0x01000007:
            detected = "x86_64"
        elif cputype == 0x0100000C:
            detected = "aarch64"
    elif len(data) >= 64 and data[:2] == b"MZ":
        pe_off = int.from_bytes(data[60:64], "little")
        if pe_off + 6 <= len(data) and data[pe_off : pe_off + 4] == b"PE\x00\x00":
            machine = int.from_bytes(data[pe_off + 4 : pe_off + 6], "little")
            if machine == 0x8664:
                detected = "x86_64"
            elif machine == 0xAA64:
                detected = "aarch64"

    if detected is None:
        return
    expected = "aarch64" if want_arm64 else "x86_64"
    if detected != expected:
        raise RuntimeError(
            f"Binary architecture mismatch: {lib_path.name} is {detected}, "
            f"but wheel platform tag {platform_tag!r} requires {expected}."
        )
    print(f"[build_wheel] Verified binary arch: {detected} matches {platform_tag}", flush=True)


def check_linux_glibc_symbols(
    lib_path: Path,
    platform_tag: str = "",
    max_glibc: Tuple[int, int] = (2, 28),
) -> None:
    """Inspect ELF symbol versions on Linux and fail if required GLIBC exceeds ceiling."""
    if not sys.platform.startswith("linux"):
        return
    m_tag = re.match(r"manylinux_(\d+)_(\d+)", platform_tag)
    is_manylinux = m_tag is not None
    if m_tag:
        max_glibc = (int(m_tag.group(1)), int(m_tag.group(2)))
    objdump = shutil.which("objdump")
    if objdump is None:
        if is_manylinux:
            raise RuntimeError(
                f"Cannot audit GLIBC symbols for {platform_tag}: `objdump` not found on PATH."
            )
        return
    proc = subprocess.run([objdump, "-T", str(lib_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        if is_manylinux:
            raise RuntimeError(
                f"`objdump -T {lib_path}` failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return
    versions = set()
    for m in re.finditer(r"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?", proc.stdout):
        versions.add((int(m.group(1)), int(m.group(2))))
    if not versions:
        return
    highest = max(versions)
    print(f"[build_wheel] Max required GLIBC symbol in {lib_path.name}: GLIBC_{highest[0]}.{highest[1]}", flush=True)
    if highest > max_glibc:
        msg = (
            f"{lib_path.name} requires GLIBC_{highest[0]}.{highest[1]} > "
            f"GLIBC_{max_glibc[0]}.{max_glibc[1]} for {platform_tag or 'manylinux_2_28'}. "
            "Build inside a manylinux_2_28 container (e.g. quay.io/pypa/manylinux_2_28_x86_64)."
        )
        if is_manylinux or not platform_tag:
            raise RuntimeError(msg)
        print(f"[build_wheel] WARNING: {msg}", file=sys.stderr, flush=True)


def build_wheel(
    repo_root: Path,
    out_dir: Path,
    *,
    lib_path: Path,
    platform_tag: str,
) -> Path:
    py_ver = parse_pyproject_version(repo_root / "pyproject.toml")
    cargo_ver = parse_cargo_version(repo_root / "Cargo.toml")
    # Cargo uses SemVer and wheel filenames use PEP 440.
    if py_ver != cargo_ver.replace("-alpha.", "a"):
        raise ValueError(f"Version mismatch: pyproject.toml={py_ver} != Cargo.toml={cargo_ver}")

    pkg_dir = repo_root / "python" / "native_lu"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Python package directory missing: {pkg_dir}")

    dist_info = f"native_lu-{py_ver}.dist-info"
    entries: Dict[str, Tuple[bytes, int]] = {}

    for py_file in sorted(pkg_dir.glob("*.py")):
        arcname = f"native_lu/{py_file.name}"
        entries[arcname] = (py_file.read_bytes(), 0o644)

    lib_bytes = lib_path.read_bytes()
    lib_mode = 0o755
    entries[f"native_lu/_libs/{lib_path.name}"] = (lib_bytes, lib_mode)

    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    entries[f"{dist_info}/METADATA"] = (build_metadata(py_ver, readme_text), 0o644)
    entries[f"{dist_info}/WHEEL"] = (build_wheel_file(platform_tag), 0o644)
    entries[f"{dist_info}/top_level.txt"] = (b"native_lu\n", 0o644)
    entries[f"{dist_info}/licenses/LICENSE"] = ((repo_root / "LICENSE").read_bytes(), 0o644)
    entries[f"{dist_info}/licenses/THIRD_PARTY_NOTICES.md"] = (
        (repo_root / "THIRD_PARTY_NOTICES.md").read_bytes(),
        0o644,
    )

    record_path = f"{dist_info}/RECORD"
    record_lines: List[str] = []
    for arcname in sorted(entries.keys()):
        data, _ = entries[arcname]
        record_lines.append(f"{arcname},{record_hash(data)},{len(data)}")
    record_lines.append(f"{record_path},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")
    entries[record_path] = (record_bytes, 0o644)

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"native_lu-{py_ver}-py3-none-{platform_tag}.whl"
    wheel_path = out_dir / wheel_name

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname in sorted(entries.keys()):
            data, mode = entries[arcname]
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, data)

    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    print(f"[build_wheel] Built: {wheel_path} ({wheel_path.stat().st_size:,} bytes)", flush=True)
    print(f"[build_wheel] SHA256: {digest}", flush=True)
    return wheel_path


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Build native-lu binary Python wheel.")
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: dist/)")
    ap.add_argument("--platform-tag", type=str, default=None, help="Wheel platform tag override")
    ap.add_argument("--lib-path", type=Path, default=None, help="Prebuilt cdylib path")
    ap.add_argument("--skip-build", action="store_true", help="Do not run cargo build")
    ap.add_argument(
        "--target-cpu",
        type=str,
        default="x86-64" if platform.machine().lower() in ("x86_64", "amd64") else "",
        help="RUSTFLAGS -C target-cpu value (default: x86-64 portable baseline on x86_64)",
    )
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve() if args.repo_root else detect_repo_root(Path(__file__).parent)
    out_dir = args.out_dir.resolve() if args.out_dir else (repo_root / "dist")
    platform_tag = args.platform_tag or default_platform_tag()

    if args.lib_path is not None:
        lib_path = args.lib_path.resolve()
        if not lib_path.is_file():
            raise FileNotFoundError(f"Shared library not found: {lib_path}")
    elif args.skip_build:
        lib_path = repo_root / "target" / "release" / default_cdylib_name()
        if not lib_path.is_file():
            raise FileNotFoundError(f"Shared library not found: {lib_path}")
    else:
        lib_path = build_cdylib(repo_root, target_cpu=args.target_cpu or None)

    check_binary_arch(lib_path, platform_tag=platform_tag)
    check_linux_glibc_symbols(lib_path, platform_tag=platform_tag)
    build_wheel(repo_root, out_dir, lib_path=lib_path, platform_tag=platform_tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
