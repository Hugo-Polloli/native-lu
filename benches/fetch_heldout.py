# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch and verify a brand-new 48-matrix unseen held-out real unsymmetric SuiteSparse corpus.

Strictly disjoint from `benches/manifest_unsym_100.json` (verified programmatically before
downloading), spanning CFD, circuits, semiconductor TCAD, chemical engineering, economics,
optimization/OPF, power networks, thermal, EM, and structural unsymmetric matrices across
small, medium, and large sizes.

Stores extracted `.mtx` files in gitignored `benches/matrices_heldout/` and atomically writes
`benches/manifest_heldout_unsym.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from suitesparse_fetch import (  # noqa: E402
    MatrixSpec,
    check_disk_headroom,
    process_one,
    write_manifest_atomic,
)

HELDOUT_CORPUS: tuple[MatrixSpec, ...] = (
    # ==================== 1. CFD / Fluid Dynamics (8) ====================
    MatrixSpec("HB", "orsreg_1", "cfd", "heldout", "3D oil reservoir simulation regular grid"),
    MatrixSpec("Shyy", "shyy41", "cfd", "heldout", "Direct viscous flow CFD (shyy41)"),
    MatrixSpec("FIDAP", "ex35", "cfd", "heldout", "2D fluid flow FIDAP benchmark ex35"),
    MatrixSpec("vanHeukelum", "cage10", "cfd", "heldout", "DNA electrophoresis Markov model cage10"),
    MatrixSpec("FIDAP", "ex11", "cfd", "heldout", "3D steady flow FIDAP benchmark ex11"),
    MatrixSpec("Simon", "venkat25", "cfd", "heldout", "2D unstructured Euler CFD flow (step 25)"),
    MatrixSpec("Simon", "venkat50", "cfd", "heldout", "2D unstructured Euler CFD flow (step 50)"),
    MatrixSpec("Norris", "torso3", "cfd", "heldout", "3D finite difference electro-physical torso3"),

    # ==================== 2. Circuits / SPICE / EDA (10) ====================
    MatrixSpec("Sandia", "fpga_dcop_19", "circuits", "heldout", "Sandia FPGA DC operating point #19"),
    MatrixSpec("Bomhof", "circuit_1", "circuits", "heldout", "Circuit simulation circuit_1 (BTF)"),
    MatrixSpec("Hamm", "add32", "circuits", "heldout", "32-bit adder circuit simulation"),
    MatrixSpec("ATandT", "onetone2", "circuits", "heldout", "Harmonic balance frequency-domain circuit #2"),
    MatrixSpec("Rajat", "rajat16", "circuits", "heldout", "Large circuit simulation rajat16"),
    MatrixSpec("Sandia", "ASIC_100ks", "circuits", "heldout", "Sandia Xyce 100k ASIC circuit (ks)"),
    MatrixSpec("Rajat", "rajat23", "circuits", "heldout", "Large circuit simulation rajat23"),
    MatrixSpec("IBM_EDA", "dc2", "circuits", "heldout", "IBM EDA DC circuit simulation dc2"),
    MatrixSpec("IBM_EDA", "trans5", "circuits", "heldout", "IBM EDA transient circuit simulation trans5"),
    MatrixSpec("Sandia", "ASIC_320k", "circuits", "heldout", "Sandia Xyce 320k ASIC circuit"),

    # ==================== 3. Semiconductor TCAD / Device (7) ====================
    MatrixSpec("Wang", "swang2", "tcad", "heldout", "Semiconductor device discretization swang2"),
    MatrixSpec("Schenk_IBMSDS", "3D_51448_3D", "tcad", "heldout", "3D semiconductor device TCAD 3D_51448_3D"),
    MatrixSpec("Wang", "wang3", "tcad", "heldout", "3D semiconductor device simulation wang3"),
    MatrixSpec("Schenk_ISEI", "ohne2", "tcad", "heldout", "3D semiconductor device TCAD ohne2"),
    MatrixSpec("Schenk_ISEI", "barrier2-2", "tcad", "heldout", "3D semiconductor barrier TCAD (step 2)"),
    MatrixSpec("Schenk_IBMSDS", "matrix-new_3", "tcad", "heldout", "IBM semiconductor device TCAD matrix-new_3"),
    MatrixSpec("Schenk_ISEI", "para-5", "tcad", "heldout", "3D semiconductor device TCAD para-5"),

    # ==================== 4. Chemical Engineering & Process (7) ====================
    MatrixSpec("Zitney", "radfr1", "chem", "heldout", "Distillation column model radfr1"),
    MatrixSpec("Grund", "bayer09", "chem", "heldout", "Bayer chemical process simulation bayer09"),
    MatrixSpec("Zitney", "rdist2", "chem", "heldout", "Reactive distillation column rdist2"),
    MatrixSpec("Mallya", "lhr07", "chem", "heldout", "Light hydrocarbon recovery process lhr07"),
    MatrixSpec("Mallya", "lhr11", "chem", "heldout", "Light hydrocarbon recovery process lhr11"),
    MatrixSpec("Grund", "bayer02", "chem", "heldout", "Bayer chemical process simulation bayer02"),
    MatrixSpec("Mallya", "lhr14", "chem", "heldout", "Light hydrocarbon recovery process lhr14"),

    # ==================== 5. Economic & Optimization (6) ====================
    MatrixSpec("Hollinger", "g7jac060", "econ_opt", "heldout", "G7 macroeconomic model Jacobian (60)"),
    MatrixSpec("Hollinger", "mark3jac040", "econ_opt", "heldout", "MARK3 economic Jacobian (40)"),
    MatrixSpec("Hollinger", "g7jac140", "econ_opt", "heldout", "G7 macroeconomic model Jacobian (140)"),
    MatrixSpec("Hollinger", "mark3jac100", "econ_opt", "heldout", "MARK3 economic Jacobian (100)"),
    MatrixSpec("Hollinger", "g7jac180", "econ_opt", "heldout", "G7 macroeconomic model Jacobian (180)"),
    MatrixSpec("Hollinger", "mark3jac140", "econ_opt", "heldout", "MARK3 economic Jacobian (140)"),

    # ==================== 6. Power / OPF / EM / Thermal / Structural (8) ====================
    MatrixSpec("Averous", "epb0", "power_em_struct", "heldout", "Plate heat exchanger thermal flow epb0"),
    MatrixSpec("TOKAMAK", "utm3060", "power_em_struct", "heldout", "Tokamak plasma EM simulation utm3060"),
    MatrixSpec("Rommes", "bips98_1142", "power_em_struct", "heldout", "Brazilian power system 1998 (1142)"),
    MatrixSpec("Rommes", "bips98_1450", "power_em_struct", "heldout", "Brazilian power system 1998 (1450)"),
    MatrixSpec("Rommes", "bips07_1998", "power_em_struct", "heldout", "Brazilian power system 2007 (1998)"),
    MatrixSpec("Rommes", "bips07_2476", "power_em_struct", "heldout", "Brazilian power system 2007 (2476)"),
    MatrixSpec("Oberwolfach", "chipcool1", "power_em_struct", "heldout", "Convective thermal flow chip cooling #1"),
    MatrixSpec("FEMLAB", "sme3Db", "power_em_struct", "heldout", "3D structural mechanics unsymmetric sme3Db"),
    MatrixSpec("TSOPF", "TSOPF_RS_b300_c2", "power_em_struct", "heldout", "Transient stability OPF optimization (300-bus c2)"),
    MatrixSpec("TSOPF", "TSOPF_RS_b678_c1", "power_em_struct", "heldout", "Transient stability OPF optimization (678-bus c1)"),
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch unseen held-out SuiteSparse unsymmetric corpus")
    ap.add_argument("--output-dir", type=Path, default=BENCH_DIR / "matrices_heldout")
    ap.add_argument("--manifest", type=Path, default=BENCH_DIR / "manifest_heldout_unsym.json")
    ap.add_argument("--max-mb", type=float, default=1800.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    # Enforce strict disjointness from the 116-matrix corpus!
    orig_manifest = json.loads((BENCH_DIR / "manifest_unsym_100.json").read_text(encoding="utf-8"))
    orig_names = {str(x.get("name") or x.get("matrix")) for x in orig_manifest["matrices"]}
    overlap = [s.name for s in HELDOUT_CORPUS if s.name in orig_names]
    if overlap:
        print(f"ERROR: held-out corpus overlaps manifest_unsym_100.json: {overlap}", file=sys.stderr)
        return 1
    seen = set()
    dups = [s.name for s in HELDOUT_CORPUS if (s.name in seen or seen.add(s.name))]
    if dups:
        print(f"ERROR: duplicate held-out matrix names: {dups}", file=sys.stderr)
        return 1

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb, free_pct = check_disk_headroom(out_dir, min_free_pct=5.2)
    print(f"Disk headroom OK: {free_gb:.1f} GiB free ({free_pct:.2f}%)")
    print(f"Fetching {len(HELDOUT_CORPUS)} strictly disjoint unseen SuiteSparse matrices into {out_dir}")

    entries: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    work_items = [(spec, str(out_dir), args.force) for spec in HELDOUT_CORPUS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one, item): item[0] for item in work_items}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            spec = futs[fut]
            done += 1
            try:
                rec = fut.result()
                action = rec.pop("_action")
                rec["mtx_path"] = f"benches/matrices_heldout/{spec.name}.mtx"
                rec["file"] = f"matrices_heldout/{spec.name}.mtx"
                entries.append(rec)
                print(
                    f"[{done:2d}/{len(HELDOUT_CORPUS):2d} {action:10s}] {rec['id']:30s} "
                    f"{rec['domain']:15s} n={rec['n']:7d} nnz={rec['nnz']:8d} "
                    f"psym={rec['pattern_symmetry']:.3f} zdiag={rec['has_zero_diag']:6d} "
                    f"size={rec['size_mb']:6.2f} MiB",
                    flush=True,
                )
            except Exception as exc:
                errors.append((spec.suite_id, str(exc)))
                print(f"[{done:2d}/{len(HELDOUT_CORPUS):2d} FAILED    ] {spec.suite_id:30s} -> {exc}", file=sys.stderr, flush=True)

    manifest = write_manifest_atomic(args.manifest, entries, args.max_mb)
    manifest["source"] = "SuiteSparse Matrix Collection (Unseen Held-Out Real Unsymmetric Corpus, disjoint from manifest_unsym_100.json)"
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    free_gb_end, free_pct_end = check_disk_headroom(out_dir, min_free_pct=5.0)
    print(
        f"\nDone: {manifest['matrix_count']} verified strictly-disjoint unseen matrices "
        f"(domains={manifest['domain_counts']}).\n"
        f"Total size: {manifest['total_size_mb']:.2f} MiB. "
        f"Disk free: {free_gb_end:.1f} GiB ({free_pct_end:.2f}%).\n"
        f"Manifest written to {args.manifest}"
    )
    if errors:
        print(f"Skipped/failed ({len(errors)}):", file=sys.stderr)
        for sid, msg in errors:
            print(f"  - {sid}: {msg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
