"""Zero-dependency audit for native-lu 1.0.

Verifies Cargo.toml, Cargo.lock, and `cargo metadata --format-version 1` contain
strictly ZERO external crate dependencies (normal, dev, or build) for `native-lu`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cargo_toml_path = ROOT / "Cargo.toml"
    cargo_lock_path = ROOT / "Cargo.lock"

    with cargo_toml_path.open("rb") as f:
        manifest = tomllib.load(f)

    pkg = manifest.get("package", {})
    name = pkg.get("name")
    version = pkg.get("version")

    deps = manifest.get("dependencies", {})
    dev_deps = manifest.get("dev-dependencies", {})
    build_deps = manifest.get("build-dependencies", {})
    target_deps = manifest.get("target", {})

    errors = []
    if deps:
        errors.append(f"Cargo.toml [dependencies] non-empty: {list(deps.keys())}")
    if dev_deps:
        errors.append(f"Cargo.toml [dev-dependencies] non-empty: {list(dev_deps.keys())}")
    if build_deps:
        errors.append(f"Cargo.toml [build-dependencies] non-empty: {list(build_deps.keys())}")
    if target_deps:
        errors.append(f"Cargo.toml [target.*] non-empty: {list(target_deps.keys())}")

    with cargo_lock_path.open("rb") as f:
        lock = tomllib.load(f)
    lock_pkgs = lock.get("package", [])
    if len(lock_pkgs) != 1 or lock_pkgs[0].get("name") != "native-lu":
        errors.append(
            f"Cargo.lock has unexpected packages: {[p.get('name') for p in lock_pkgs]}"
        )
    if lock_pkgs and lock_pkgs[0].get("dependencies"):
        errors.append(f"Cargo.lock native-lu has dependencies: {lock_pkgs[0]['dependencies']}")

    meta_out = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--manifest-path", str(cargo_toml_path)],
        text=True,
    )
    meta = json.loads(meta_out)
    meta_pkgs = meta.get("packages", [])
    if len(meta_pkgs) != 1 or meta_pkgs[0].get("name") != "native-lu":
        errors.append(
            f"cargo metadata has unexpected packages: {[p.get('name') for p in meta_pkgs]}"
        )
    if meta_pkgs and meta_pkgs[0].get("dependencies"):
        errors.append(
            f"cargo metadata reports dependencies: {meta_pkgs[0]['dependencies']}"
        )

    result = {
        "package": name,
        "version": version,
        "cargo_toml_dependencies": len(deps),
        "cargo_toml_dev_dependencies": len(dev_deps),
        "cargo_toml_build_dependencies": len(build_deps),
        "cargo_lock_packages": [p.get("name") for p in lock_pkgs],
        "cargo_metadata_packages": [p.get("name") for p in meta_pkgs],
        "zero_external_dependencies": len(errors) == 0,
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
