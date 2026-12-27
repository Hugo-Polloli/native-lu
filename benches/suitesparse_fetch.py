# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch and verify a curated 116-matrix real unsymmetric SuiteSparse corpus.

Downloads real square unsymmetric Matrix Market (.mtx) benchmarks from the
official SuiteSparse Matrix Collection into `benches/matrices/`, validates
that every file is square, real-valued, general (not symmetric), finite, and
genuinely unsymmetric (`nnz(A - A^T) > 0`), computes exact pattern/numeric
symmetry, zero-diagonal counts, and SHA-256 checksums, deletes temporary
tarballs immediately, enforces disk budget and >5% free-space guard, and
atomically writes `benches/manifest_unsym_100.json`.

Usage:
    uv run --no-project python benches/suitesparse_fetch.py --tier smoke_20
    uv run --no-project python benches/suitesparse_fetch.py --tier all --workers 8
    uv run --no-project python benches/suitesparse_fetch.py --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MIRRORS: tuple[str, ...] = (
    "https://suitesparse-collection-website.herokuapp.com/MM/{group}/{name}.tar.gz",
    "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz",
)


@dataclass(frozen=True)
class MatrixSpec:
    group: str
    name: str
    domain: str
    tier: str  # "smoke_20" or "core_100"
    description: str

    @property
    def suite_id(self) -> str:
        return f"{self.group}/{self.name}"


# Curated corpus of 116 real, square, strictly unsymmetric SuiteSparse matrices
# spanning n = 1,030 to 917,825 across 5 domains:
#   - cfd (26)
#   - circuits (30)
#   - tcad (17)
#   - chem (22)
#   - power_em_struct (21)
# Includes a fast, balanced 20-matrix `smoke_20` subset (4 per domain, n=1k..80k).
CORPUS: tuple[MatrixSpec, ...] = (
    # ==================== 1. CFD / Navier-Stokes / Fluid Dynamics (26) ====================
    MatrixSpec("HB", "orsirr_1", "cfd", "smoke_20", "Oil reservoir simulation irregular grid"),
    MatrixSpec("HB", "sherman5", "cfd", "smoke_20", "Fully implicit black oil simulator 3D"),
    MatrixSpec("Garon", "garon2", "cfd", "smoke_20", "2D FEM Navier-Stokes CFD"),
    MatrixSpec("Simon", "venkat01", "cfd", "smoke_20", "Unstructured 2D Euler flow solver"),
    MatrixSpec("HB", "sherman3", "cfd", "core_100", "Black oil simulation 3D IMPES"),
    MatrixSpec("DRIVCAV", "cavity26", "cfd", "core_100", "Driven cavity Navier-Stokes flow"),
    MatrixSpec("Garon", "garon1", "cfd", "core_100", "2D FEM Navier-Stokes CFD (small)"),
    MatrixSpec("Simon", "raefsky1", "cfd", "core_100", "Incompressible flow in a pressure-driven pipe"),
    MatrixSpec("Simon", "raefsky3", "cfd", "core_100", "Fluid structure interaction turbulence"),
    MatrixSpec("FIDAP", "ex37", "cfd", "core_100", "FIDAP CFD benchmark ex37"),
    MatrixSpec("FIDAP", "ex40", "cfd", "core_100", "3D die swell Navier-Stokes CFD"),
    MatrixSpec("FIDAP", "ex19", "cfd", "core_100", "FIDAP CFD benchmark ex19"),
    MatrixSpec("Goodwin", "goodwin", "cfd", "core_100", "Fluid mechanics finite element problem"),
    MatrixSpec("Goodwin", "rim", "cfd", "core_100", "Fluid mechanics RIM flow"),
    MatrixSpec("FEMLAB", "poisson3Da", "cfd", "core_100", "3D unsymmetric FEMLAB PDE"),
    MatrixSpec("FEMLAB", "poisson3Db", "cfd", "core_100", "3D unsymmetric FEMLAB PDE (large)"),
    MatrixSpec("FEMLAB", "ns3Da", "cfd", "core_100", "3D Navier-Stokes FEMLAB"),
    MatrixSpec("Shen", "e40r0100", "cfd", "core_100", "2D driven cavity flow Re=100"),
    MatrixSpec("Bai", "af23560", "cfd", "core_100", "Transient stability airfoil Navier-Stokes"),
    MatrixSpec("Simon", "bbmat", "cfd", "core_100", "2D airfoil fluid flow (classic LU benchmark)"),
    MatrixSpec("Bova", "rma10", "cfd", "core_100", "3D CFD Charleston Harbor model"),
    MatrixSpec("Shyy", "shyy161", "cfd", "core_100", "Direct viscous flow CFD"),
    MatrixSpec("Norris", "lung2", "cfd", "core_100", "Coupled temperature/water vapor transport in lung"),
    MatrixSpec("Norris", "stomach", "cfd", "core_100", "3D finite difference electro-physical model"),
    MatrixSpec("vanHeukelum", "cage11", "cfd", "core_100", "DNA electrophoresis Markov transition matrix"),
    MatrixSpec("vanHeukelum", "cage12", "cfd", "core_100", "DNA electrophoresis Markov transition (large)"),

    # ==================== 2. Circuits / SPICE / Electronic Design (30) ====================
    MatrixSpec("Sandia", "fpga_dcop_01", "circuits", "smoke_20", "Sandia FPGA DC operating point circuit"),
    MatrixSpec("Bomhof", "circuit_3", "circuits", "smoke_20", "Analog circuit simulation (BTF/KLU)"),
    MatrixSpec("Hamm", "memplus", "circuits", "smoke_20", "Motorola digital memory circuit"),
    MatrixSpec("Bomhof", "circuit_4", "circuits", "smoke_20", "Large circuit simulation (BTF/KLU)"),
    MatrixSpec("Sandia", "fpga_trans_01", "circuits", "core_100", "Sandia FPGA transient circuit simulation"),
    MatrixSpec("Hamm", "add20", "circuits", "core_100", "20-bit adder circuit simulation"),
    MatrixSpec("Grund", "meg1", "circuits", "core_100", "Electronic circuit simulation (low psym)"),
    MatrixSpec("Bomhof", "circuit_2", "circuits", "core_100", "Circuit simulation (small BTF)"),
    MatrixSpec("Hamrle", "Hamrle2", "circuits", "core_100", "Electrical network circuit (near-zero psym)"),
    MatrixSpec("Rajat", "rajat03", "circuits", "core_100", "Circuit simulation rajat03"),
    MatrixSpec("IBM_Austin", "coupled", "circuits", "core_100", "Coupled circuit simulation"),
    MatrixSpec("Oberwolfach", "chipcool0", "circuits", "core_100", "Convective thermal flow chip cooling"),
    MatrixSpec("Rajat", "rajat27", "circuits", "core_100", "Circuit simulation rajat27"),
    MatrixSpec("ATandT", "onetone1", "circuits", "core_100", "Harmonic balance frequency-domain circuit"),
    MatrixSpec("Rajat", "rajat15", "circuits", "core_100", "Circuit simulation rajat15"),
    MatrixSpec("Rajat", "rajat22", "circuits", "core_100", "Circuit simulation rajat22"),
    MatrixSpec("Hamm", "bcircuit", "circuits", "core_100", "Motorola circuit bcircuit"),
    MatrixSpec("Rajat", "rajat20", "circuits", "core_100", "Circuit simulation rajat20"),
    MatrixSpec("Sandia", "ASIC_100k", "circuits", "core_100", "Sandia Xyce 100k ASIC circuit"),
    MatrixSpec("Hamm", "hcircuit", "circuits", "core_100", "Motorola circuit hcircuit"),
    MatrixSpec("IBM_EDA", "dc1", "circuits", "core_100", "IBM EDA DC circuit simulation"),
    MatrixSpec("IBM_EDA", "trans4", "circuits", "core_100", "IBM EDA transient circuit simulation"),
    MatrixSpec("ATandT", "twotone", "circuits", "core_100", "Two-tone harmonic balance circuit"),
    MatrixSpec("Hamm", "scircuit", "circuits", "core_100", "Motorola circuit scircuit"),
    MatrixSpec("Freescale", "transient", "circuits", "core_100", "Freescale transient SPICE circuit"),
    MatrixSpec("Sandia", "ASIC_320ks", "circuits", "core_100", "Sandia Xyce 320k ASIC circuit"),
    MatrixSpec("Rajat", "rajat24", "circuits", "core_100", "Large circuit simulation rajat24"),
    MatrixSpec("Rajat", "rajat21", "circuits", "core_100", "Large circuit simulation rajat21"),
    MatrixSpec("Rajat", "rajat29", "circuits", "core_100", "Very large circuit simulation rajat29"),
    MatrixSpec("ATandT", "pre2", "circuits", "core_100", "Large AT&T harmonic balance circuit"),

    # ==================== 3. Semiconductor TCAD / Device & Materials (17) ====================
    MatrixSpec("Wang", "swang1", "tcad", "smoke_20", "Semiconductor device discretization"),
    MatrixSpec("Hohn", "sinc12", "tcad", "smoke_20", "Single-material crack BEM (low psym)"),
    MatrixSpec("Wang", "wang4", "tcad", "smoke_20", "3D semiconductor device simulation"),
    MatrixSpec("Sanghavi", "ecl32", "tcad", "smoke_20", "Semiconductor device simulation ecl32"),
    MatrixSpec("Schenk_ISEI", "igbt3", "tcad", "core_100", "IGBT semiconductor device TCAD"),
    MatrixSpec("Hohn", "sinc15", "tcad", "core_100", "Single-material crack BEM (medium)"),
    MatrixSpec("Schenk_ISEI", "nmos3", "tcad", "core_100", "NMOS semiconductor device TCAD"),
    MatrixSpec("Schenk_IBMSDS", "2D_27628_bjtcai", "tcad", "core_100", "2D BJT semiconductor device TCAD"),
    MatrixSpec("Schenk_IBMSDS", "3D_28984_Tetra", "tcad", "core_100", "3D tetrahedral semiconductor TCAD"),
    MatrixSpec("VLSI", "mosfet2", "tcad", "core_100", "3D MOSFET semiconductor TCAD"),
    MatrixSpec("Ronis", "xenon1", "tcad", "core_100", "Complex zeolite/xenon materials model"),
    MatrixSpec("Schenk_IBMSDS", "2D_54019_highK", "tcad", "core_100", "2D high-K gate semiconductor TCAD"),
    MatrixSpec("Schenk_ISEI", "barrier2-1", "tcad", "core_100", "3D semiconductor barrier device TCAD"),
    MatrixSpec("Norris", "torso2", "tcad", "core_100", "2D/3D bio-electric torso finite difference"),
    MatrixSpec("Ronis", "xenon2", "tcad", "core_100", "Complex zeolite/xenon materials (large)"),
    MatrixSpec("VLSI", "ss1", "tcad", "core_100", "Semiconductor process simulation ss1"),
    MatrixSpec("Schenk_ISEI", "para-4", "tcad", "core_100", "3D semiconductor device TCAD para-4"),

    # ==================== 4. Chemical Engineering & Process / Econ (22) ====================
    MatrixSpec("HB", "west2021", "chem", "smoke_20", "15-stage chemical plant model (zero diag)"),
    MatrixSpec("Mallya", "lhr10", "chem", "smoke_20", "Light hydrocarbon recovery process"),
    MatrixSpec("Grund", "bayer04", "chem", "smoke_20", "Bayer chemical process simulation"),
    MatrixSpec("Hollinger", "g7jac100", "chem", "smoke_20", "G7 macroeconomic model Jacobian"),
    MatrixSpec("HB", "mahindas", "chem", "core_100", "Economic model of Victoria Australia"),
    MatrixSpec("Zitney", "rdist3a", "chem", "core_100", "Reactive distillation column"),
    MatrixSpec("Zitney", "extr1", "chem", "core_100", "Dynamic extractive distillation"),
    MatrixSpec("Mallya", "lhr04", "chem", "core_100", "Light hydrocarbon recovery (small)"),
    MatrixSpec("Zitney", "rdist1", "chem", "core_100", "Chemical distillation column rdist1"),
    MatrixSpec("Zitney", "hydr1", "chem", "core_100", "Hydrocarbon separation process"),
    MatrixSpec("Grund", "bayer10", "chem", "core_100", "Bayer chemical process bayer10"),
    MatrixSpec("Grund", "poli_large", "chem", "core_100", "Economic process simulation"),
    MatrixSpec("Mallya", "lhr17", "chem", "core_100", "Light hydrocarbon recovery lhr17"),
    MatrixSpec("Hollinger", "mark3jac060", "chem", "core_100", "MARK3 economic Jacobian (60)"),
    MatrixSpec("Mallya", "lhr34", "chem", "core_100", "Light hydrocarbon recovery lhr34"),
    MatrixSpec("Watson", "chem_master1", "chem", "core_100", "Chemical master equation"),
    MatrixSpec("Hollinger", "g7jac160", "chem", "core_100", "G7 economic Jacobian (160)"),
    MatrixSpec("Hollinger", "mark3jac120", "chem", "core_100", "MARK3 economic Jacobian (120)"),
    MatrixSpec("Grund", "bayer01", "chem", "core_100", "Large Bayer chemical process"),
    MatrixSpec("Hollinger", "g7jac200", "chem", "core_100", "G7 economic Jacobian (200)"),
    MatrixSpec("Mallya", "lhr71", "chem", "core_100", "Large light hydrocarbon recovery"),
    MatrixSpec("Williams", "mac_econ_fwd500", "chem", "core_100", "Large macroeconomic forward model"),

    # ==================== 5. Power / EM / Thermal / Structural Unsym (21) ====================
    MatrixSpec("TOKAMAK", "utm5940", "power_em_struct", "smoke_20", "Nuclear fusion tokamak plasma EM"),
    MatrixSpec("TSOPF", "TSOPF_RS_b39_c7", "power_em_struct", "smoke_20", "Transient stability OPF power network"),
    MatrixSpec("HVDC", "hvdc1", "power_em_struct", "smoke_20", "HVDC power network simulation"),
    MatrixSpec("Averous", "epb2", "power_em_struct", "smoke_20", "Plate heat exchanger thermal flow"),
    MatrixSpec("TSOPF", "TSOPF_RS_b162_c1", "power_em_struct", "core_100", "Transient stability OPF (162-bus)"),
    MatrixSpec("Rommes", "bips98_606", "power_em_struct", "core_100", "Brazilian power system dynamics"),
    MatrixSpec("FEMLAB", "sme3Da", "power_em_struct", "core_100", "3D structural mechanics unsymmetric"),
    MatrixSpec("Rommes", "bips07_1693", "power_em_struct", "core_100", "Brazilian power system 2007 (1693)"),
    MatrixSpec("TSOPF", "TSOPF_RS_b300_c1", "power_em_struct", "core_100", "Transient stability OPF (300-bus)"),
    MatrixSpec("Averous", "epb1", "power_em_struct", "core_100", "Plate heat exchanger (small)"),
    MatrixSpec("Botonakis", "FEM_3D_thermal1", "power_em_struct", "core_100", "3D FEM nonlinear thermal problem"),
    MatrixSpec("Rommes", "bips07_3078", "power_em_struct", "core_100", "Brazilian power system 2007 (3078)"),
    MatrixSpec("Rommes", "bauru5727", "power_em_struct", "core_100", "Power system model reduction"),
    MatrixSpec("Vavasis", "av41092", "power_em_struct", "core_100", "2D unsymmetric finite element PDE"),
    MatrixSpec("FEMLAB", "sme3Dc", "power_em_struct", "core_100", "3D structural mechanics unsymmetric (large)"),
    MatrixSpec("Averous", "epb3", "power_em_struct", "core_100", "Plate heat exchanger (large)"),
    MatrixSpec("Botonakis", "FEM_3D_thermal2", "power_em_struct", "core_100", "3D FEM nonlinear thermal (large)"),
    MatrixSpec("QLi", "crashbasis", "power_em_struct", "core_100", "LP simplex crash basis unsymmetric"),
    MatrixSpec("HVDC", "hvdc2", "power_em_struct", "core_100", "Large HVDC power network simulation"),
    MatrixSpec("Botonakis", "thermomech_dK", "power_em_struct", "core_100", "Thermomechanical coupled FEM"),
    MatrixSpec("CEMW", "tmt_unsym", "power_em_struct", "core_100", "Large 2D unsymmetric electromagnetics"),
)


def size_tier(n: int) -> str:
    if n < 15_000:
        return "small"
    if n < 75_000:
        return "medium"
    return "large"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_disk_headroom(path: Path, min_free_pct: float = 5.5) -> tuple[float, float]:
    """Return (free_gb, free_pct) and raise if free space drops below min_free_pct."""
    usage = shutil.disk_usage(path)
    free_pct = 100.0 * usage.free / usage.total
    free_gb = usage.free / (1024 ** 3)
    if free_pct < min_free_pct:
        raise RuntimeError(
            f"Disk free space {free_pct:.2f}% ({free_gb:.1f} GiB) is below safety guard {min_free_pct}%"
        )
    return free_gb, free_pct


def inspect_and_validate_mtx(path: Path) -> dict[str, Any]:
    """Validate Matrix Market general real unsymmetric file and compute exact stats."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline()
        if not header_line:
            raise ValueError(f"{path.name}: empty file")
        header_clean = header_line.strip()
        tokens = header_clean.lower().split()
        if len(tokens) < 5 or tokens[0] != "%%matrixmarket" or tokens[1] != "matrix":
            raise ValueError(f"{path.name}: invalid MatrixMarket banner {header_clean!r}")
        if tokens[2] != "coordinate":
            raise ValueError(f"{path.name}: expected coordinate format, got {tokens[2]!r}")
        if tokens[3] not in ("real", "integer"):
            raise ValueError(f"{path.name}: expected real/integer field, got {tokens[3]!r}")
        if tokens[4] != "general":
            raise ValueError(
                f"{path.name}: expected unsymmetric 'general' matrix, got {tokens[4]!r}"
            )

        dim_line = ""
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            dim_line = stripped
            break

        if not dim_line:
            raise ValueError(f"{path.name}: missing dimension line")

        dim_parts = dim_line.split()
        if len(dim_parts) < 3:
            raise ValueError(f"{path.name}: malformed dimension line {dim_line!r}")

        nrows, ncols, nnz_stored = int(dim_parts[0]), int(dim_parts[1]), int(dim_parts[2])
        if nrows != ncols or nrows <= 0:
            raise ValueError(f"{path.name}: non-square or empty dimensions {nrows}x{ncols}")
        if nnz_stored <= 0:
            raise ValueError(f"{path.name}: non-positive nnz_stored={nnz_stored}")

        # Bit shift wide enough for nrows up to 16M
        shift = 24
        diag_vals: dict[int, float] = {}
        upper: dict[int, float] = {}
        lower: dict[int, float] = {}
        entries_seen = 0

        for line in f:
            stripped = line.strip()
            if not stripped or stripped[0] == "%":
                continue
            parts = stripped.split()
            if len(parts) < 3:
                raise ValueError(f"{path.name}: malformed entry {stripped!r}")
            r = int(parts[0])
            c = int(parts[1])
            v = float(parts[2])
            if not (1 <= r <= nrows and 1 <= c <= ncols):
                raise ValueError(f"{path.name}: out-of-range index ({r}, {c}) for n={nrows}")
            if not math.isfinite(v):
                raise ValueError(f"{path.name}: non-finite value {v} at ({r}, {c})")
            entries_seen += 1
            if r == c:
                diag_vals[r] = diag_vals.get(r, 0.0) + v
            elif r < c:
                k = (r << shift) | c
                upper[k] = upper.get(k, 0.0) + v
            else:
                k = (c << shift) | r
                lower[k] = lower.get(k, 0.0) + v

        if entries_seen != nnz_stored:
            raise ValueError(
                f"{path.name}: header nnz_stored={nnz_stored} != actual entries={entries_seen}"
            )

        # Strip exact zeros (SuiteSparse includes structural explicit zeros in some TCAD/circuit matrices)
        diag_nonzero = sum(1 for v in diag_vals.values() if v != 0.0)
        has_zero_diag = nrows - diag_nonzero

        upper_nz = {k: v for k, v in upper.items() if v != 0.0}
        lower_nz = {k: v for k, v in lower.items() if v != 0.0}
        nnz_actual = diag_nonzero + len(upper_nz) + len(lower_nz)
        if nnz_actual <= 0:
            raise ValueError(f"{path.name}: matrix has zero nonzeros")

        total_offdiag = len(upper_nz) + len(lower_nz)
        matched_pat = 0
        matched_num = 0
        if len(upper_nz) <= len(lower_nz):
            small_d, big_d = upper_nz, lower_nz
        else:
            small_d, big_d = lower_nz, upper_nz
        for k, v1 in small_d.items():
            v2 = big_d.get(k)
            if v2 is not None:
                matched_pat += 1
                if v1 == v2:
                    matched_num += 1

        if total_offdiag > 0:
            pattern_symmetry = (2.0 * matched_pat) / total_offdiag
            numeric_symmetry = (2.0 * matched_num) / total_offdiag
            nnz_unsym = total_offdiag - 2 * matched_num
        else:
            pattern_symmetry = 1.0
            numeric_symmetry = 1.0
            nnz_unsym = 0

        if nnz_unsym <= 0:
            raise ValueError(
                f"{path.name}: matrix is numerically symmetric (nnz(A - A^T) == 0)"
            )

        return {
            "n": nrows,
            "nnz": nnz_actual,
            "nnz_stored": nnz_stored,
            "pattern_symmetry": round(pattern_symmetry, 6),
            "numeric_symmetry": round(numeric_symmetry, 6),
            "nnz_unsym": nnz_unsym,
            "has_zero_diag": has_zero_diag,
            "diag_nonzero": diag_nonzero,
            "header": header_clean,
        }


def download_and_extract(spec: MatrixSpec, out_dir: Path, timeout: int = 180) -> tuple[Path, str]:
    """Download tarball from SuiteSparse mirrors, extract primary .mtx, delete tarball."""
    dest_path = out_dir / f"{spec.name}.mtx"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ss_{spec.name}_", dir=str(out_dir)))
    tar_path = tmp_dir / f"{spec.name}.tar.gz"
    last_err: Exception | None = None
    used_url = ""

    try:
        for template in MIRRORS:
            url = template.format(group=spec.group, name=spec.name)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "native-lu-suitesparse-fetch/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp, tar_path.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
                used_url = url
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if tar_path.exists():
                    tar_path.unlink()
        else:
            raise RuntimeError(f"All mirrors failed for {spec.suite_id}: {last_err}")

        primary_candidates = (f"{spec.name}/{spec.name}.mtx", f"{spec.name}.mtx")
        extracted_tmp = tmp_dir / f"{spec.name}.mtx"

        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            chosen = None
            for cand in primary_candidates:
                for m in members:
                    if m.isfile() and m.name.lstrip("./") == cand:
                        chosen = m
                        break
                if chosen is not None:
                    break
            if chosen is None:
                mtx_members = [
                    m for m in members
                    if m.isfile()
                    and m.name.lower().endswith(".mtx")
                    and not m.name.lower().endswith(("_b.mtx", "_x.mtx", "_coord.mtx", "_aux.mtx", "_c.mtx"))
                ]
                if not mtx_members:
                    raise RuntimeError(f"No primary .mtx found inside {spec.suite_id} tarball")
                mtx_members.sort(key=lambda m: len(m.name))
                chosen = mtx_members[0]

            src = tf.extractfile(chosen)
            if src is None:
                raise RuntimeError(f"Could not extract {chosen.name} from {spec.suite_id}")
            with src, extracted_tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)

        # Delete tarball immediately to keep peak disk usage minimal
        if tar_path.exists():
            tar_path.unlink()

        os.replace(extracted_tmp, dest_path)
        return dest_path, used_url
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def process_one(args_tuple: tuple[MatrixSpec, str, bool]) -> dict[str, Any]:
    spec, out_dir_str, force = args_tuple
    out_dir = Path(out_dir_str)
    dest_path = out_dir / f"{spec.name}.mtx"
    used_url = MIRRORS[0].format(group=spec.group, name=spec.name)

    if dest_path.exists() and not force:
        try:
            stats = inspect_and_validate_mtx(dest_path)
            action = "cached"
        except Exception:
            dest_path.unlink(missing_ok=True)
            dest_path, used_url = download_and_extract(spec, out_dir)
            stats = inspect_and_validate_mtx(dest_path)
            action = "redownloaded"
    else:
        dest_path, used_url = download_and_extract(spec, out_dir)
        try:
            stats = inspect_and_validate_mtx(dest_path)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise
        action = "downloaded"

    size_bytes = dest_path.stat().st_size
    digest = sha256_file(dest_path)

    return {
        "name": spec.name,
        "group": spec.group,
        "id": spec.suite_id,
        "domain": spec.domain,
        "tier": spec.tier,
        "size_tier": size_tier(stats["n"]),
        "description": spec.description,
        "n": stats["n"],
        "nnz": stats["nnz"],
        "nnz_stored": stats["nnz_stored"],
        "pattern_symmetry": stats["pattern_symmetry"],
        "numeric_symmetry": stats["numeric_symmetry"],
        "nnz_unsym": stats["nnz_unsym"],
        "has_zero_diag": stats["has_zero_diag"],
        "diag_nonzero": stats["diag_nonzero"],
        "mtx_path": f"benches/matrices/{spec.name}.mtx",
        "file": f"matrices/{spec.name}.mtx",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "sha256": digest,
        "header": stats["header"],
        "source_url": used_url,
        "_action": action,
    }


def write_manifest_atomic(manifest_path: Path, entries: list[dict[str, Any]], max_mb: float) -> dict[str, Any]:
    entries_sorted = sorted(entries, key=lambda r: (0 if r["tier"] == "smoke_20" else 1, r["n"], r["name"]))
    total_bytes = sum(r["size_bytes"] for r in entries_sorted)
    smoke_count = sum(1 for r in entries_sorted if r["tier"] == "smoke_20")
    domain_counts: dict[str, int] = {}
    for r in entries_sorted:
        domain_counts[r["domain"]] = domain_counts.get(r["domain"], 0) + 1

    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "SuiteSparse Matrix Collection (Unsymmetric Real Corpus)",
        "max_budget_mb": max_mb,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "matrix_count": len(entries_sorted),
        "smoke_20_count": smoke_count,
        "domain_counts": domain_counts,
        "matrices": entries_sorted,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest


def verify_manifest(manifest_path: Path, benches_dir: Path) -> int:
    if not manifest_path.exists():
        print(f"ERROR: manifest not found at {manifest_path}", file=sys.stderr)
        return 1
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = 0
    total_bytes = 0
    for entry in data.get("matrices", []):
        p = benches_dir / entry["file"]
        if not p.exists():
            print(f"FAIL {entry['id']}: missing file {p}", file=sys.stderr)
            failures += 1
            continue
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            print(f"FAIL {entry['id']}: sha256 mismatch", file=sys.stderr)
            failures += 1
            continue
        try:
            stats = inspect_and_validate_mtx(p)
        except Exception as exc:
            print(f"FAIL {entry['id']}: {exc}", file=sys.stderr)
            failures += 1
            continue
        if stats["n"] != entry["n"] or stats["nnz"] != entry["nnz"]:
            print(f"FAIL {entry['id']}: dims/nnz mismatch", file=sys.stderr)
            failures += 1
            continue
        total_bytes += p.stat().st_size
        print(
            f"OK   {entry['id']:30s} [{entry['tier']:8s}] {entry['domain']:15s} "
            f"n={entry['n']:7d} nnz={entry['nnz']:8d} psym={entry['pattern_symmetry']:.3f} "
            f"zdiag={entry['has_zero_diag']:6d} {entry['size_mb']:6.2f} MiB"
        )

    print(
        f"\nVerified {len(data.get('matrices', [])) - failures}/{len(data.get('matrices', []))} "
        f"matrices ({total_bytes / (1024 * 1024):.2f} MiB total)."
    )
    return 0 if failures == 0 else 1


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fetch and verify curated SuiteSparse real unsymmetric benchmarks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "matrices",
        help="Directory for extracted .mtx files (default: benches/matrices)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=script_dir / "manifest_unsym_100.json",
        help="Path to write manifest JSON (default: benches/manifest_unsym_100.json)",
    )
    parser.add_argument(
        "--tier",
        choices=("smoke_20", "core_100", "all"),
        default="all",
        help="Which corpus tier to fetch (default: all)",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=3584.0,
        help="Maximum total extracted corpus size in MiB (default: 3584.0 = 3.5 GiB)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent download + validation worker processes (default: 8)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if valid .mtx already exists",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files against manifest",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated matrix names to fetch",
    )
    args = parser.parse_args()

    if args.verify_only:
        return verify_manifest(args.manifest, args.manifest.parent)

    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    free_gb, free_pct = check_disk_headroom(out_dir, min_free_pct=5.5)
    print(f"Disk headroom OK: {free_gb:.1f} GiB free ({free_pct:.2f}%)")

    selected = list(CORPUS)
    if args.tier != "all":
        selected = [s for s in selected if s.tier == args.tier]
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [s for s in CORPUS if s.name in wanted or s.suite_id in wanted]
        if not selected:
            print(f"ERROR: no matrices matched --only={args.only!r}", file=sys.stderr)
            return 1

    # Load existing manifest records so partial runs (--tier core_100 / --only) preserve prior verified entries
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.manifest.exists() and (args.tier != "all" or args.only):
        try:
            prev = json.loads(args.manifest.read_text(encoding="utf-8"))
            for rec in prev.get("matrices", []):
                p = args.manifest.parent / rec["file"]
                if p.exists():
                    existing_by_id[rec["id"]] = rec
        except Exception:
            pass

    print(f"Fetching {len(selected)} SuiteSparse real unsymmetric matrices (tier={args.tier}) into {out_dir}")
    print(f"Disk budget: <= {args.max_mb:.1f} MiB | Workers: {args.workers}\n")

    entries_by_id: dict[str, dict[str, Any]] = dict(existing_by_id)
    errors: list[tuple[str, str]] = []

    work_items = [(spec, str(out_dir), args.force) for spec in selected]
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(process_one, item): item[0] for item in work_items}
        done_count = 0
        for fut in concurrent.futures.as_completed(future_map):
            spec = future_map[fut]
            done_count += 1
            try:
                rec = fut.result()
                action = rec.pop("_action")
                entries_by_id[rec["id"]] = rec
                print(
                    f"[{done_count:3d}/{len(selected):3d} {action:10s}] {rec['id']:30s} "
                    f"[{rec['tier']:8s}] {rec['domain']:15s} "
                    f"n={rec['n']:7d} nnz={rec['nnz']:8d} psym={rec['pattern_symmetry']:.3f} "
                    f"zdiag={rec['has_zero_diag']:6d} size={rec['size_mb']:6.2f} MiB",
                    flush=True,
                )
            except Exception as exc:
                errors.append((spec.suite_id, str(exc)))
                print(f"[{done_count:3d}/{len(selected):3d} FAILED    ] {spec.suite_id:30s} -> {exc}", file=sys.stderr, flush=True)

    entries = list(entries_by_id.values())

    # Enforce strict disk budget (drop largest core_100 matrices first if somehow exceeded)
    max_bytes = int(args.max_mb * 1024 * 1024)
    total_bytes = sum(r["size_bytes"] for r in entries)
    if total_bytes > max_bytes:
        print(
            f"\nWARNING: total size {total_bytes / (1024 * 1024):.2f} MiB exceeds "
            f"{args.max_mb:.1f} MiB budget; trimming largest core_100 files...",
            file=sys.stderr,
        )
        by_size = sorted(
            [r for r in entries if r["tier"] != "smoke_20"],
            key=lambda r: r["size_bytes"],
            reverse=True,
        )
        removed_ids: set[str] = set()
        for r in by_size:
            if total_bytes <= max_bytes:
                break
            p = out_dir / f"{r['name']}.mtx"
            p.unlink(missing_ok=True)
            total_bytes -= r["size_bytes"]
            removed_ids.add(r["id"])
            print(f"  removed {r['id']} ({r['size_mb']:.2f} MiB)", file=sys.stderr)
        entries = [r for r in entries if r["id"] not in removed_ids]

    manifest = write_manifest_atomic(args.manifest, entries, args.max_mb)
    free_gb_end, free_pct_end = check_disk_headroom(out_dir, min_free_pct=5.0)
    print(
        f"\nDone: {manifest['matrix_count']} verified real unsymmetric matrices "
        f"(smoke_20={manifest['smoke_20_count']}, domains={manifest['domain_counts']}).\n"
        f"Total size: {manifest['total_size_mb']:.2f} MiB / {args.max_mb:.1f} MiB budget. "
        f"Disk free: {free_gb_end:.1f} GiB ({free_pct_end:.2f}%).\n"
        f"Manifest written to {args.manifest}"
    )
    if errors:
        print(f"Skipped/failed ({len(errors)}):", file=sys.stderr)
        for sid, msg in errors:
            print(f"  - {sid}: {msg}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
