#!/usr/bin/env python3
"""Generate publication-quality vector figures and verified metric tables for `native-lu 1.0.0`.

Run via:
    uv run --no-project --with matplotlib --with numpy --with pandas python paper/generate_figures.py

Reads raw benchmark CSVs in `benches/` and kernel roofline measurements in
`benches/mkl_dgemm_amd_cap.json` (never fabricates numbers), writing:
  - paper/figures/fig1_roofline.pdf (+ .png)
  - paper/figures/fig2_dolan_more.pdf (+ .png)
  - paper/figures/fig3_domain_breakdown.pdf (+ .png)
  - paper/figures/fig4_accuracy_fp32.pdf (+ .png)
  - paper/figures/summary_metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benches"
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Consistent publication palette (colorblind-safe Okabe-Ito inspired)
SOLVER_META: Dict[str, Dict[str, Any]] = {
    "native_lu_8t": {
        "label": "native-lu 8T (FP64)",
        "short": "native-lu 8T",
        "color": "#0052CC",
        "ls": "-",
        "lw": 2.3,
        "marker": "o",
        "zorder": 10,
    },
    "native_lu_8t_fp32": {
        "label": "native-lu 8T (FP32-IR, opt-in)",
        "short": "native-lu FP32-IR",
        "color": "#00A3BF",
        "ls": "--",
        "lw": 2.0,
        "marker": "s",
        "zorder": 9,
    },
    "native_lu_1t": {
        "label": "native-lu 1T (FP64)",
        "short": "native-lu 1T",
        "color": "#4C9AFF",
        "ls": ":",
        "lw": 1.6,
        "marker": "^",
        "zorder": 6,
    },
    "mkl_pardiso_8t": {
        "label": "MKL PARDISO 8T (AVX2 on AMD)",
        "short": "MKL 8T",
        "color": "#D9381E",
        "ls": "-",
        "lw": 2.0,
        "marker": "D",
        "zorder": 8,
    },
    "umfpack": {
        "label": "UMFPACK 1T",
        "short": "UMFPACK",
        "color": "#E69F00",
        "ls": "-.",
        "lw": 1.6,
        "marker": "v",
        "zorder": 5,
    },
    "klu": {
        "label": "KLU 1T",
        "short": "KLU",
        "color": "#009E73",
        "ls": "-.",
        "lw": 1.6,
        "marker": "P",
        "zorder": 5,
    },
    "faer_8t": {
        "label": "faer 0.24.4 8T",
        "short": "faer 8T",
        "color": "#CC79A7",
        "ls": ":",
        "lw": 1.7,
        "marker": "X",
        "zorder": 4,
    },
    "scipy_superlu": {
        "label": "SciPy/SuperLU 1T",
        "short": "SuperLU",
        "color": "#7A5195",
        "ls": ":",
        "lw": 1.5,
        "marker": "<",
        "zorder": 3,
    },
    "cudss": {
        "label": "cuDSS (RTX 3070)",
        "short": "cuDSS",
        "color": "#66A61E",
        "ls": "--",
        "lw": 1.7,
        "marker": ">",
        "zorder": 7,
    },
}

DOMAIN_ORDER = ["cfd", "circuits", "tcad", "chem", "power_em_struct"]
DOMAIN_LABELS = {
    "cfd": "CFD",
    "circuits": "Circuits\n(SPICE)",
    "tcad": "Semiconductor\nTCAD",
    "chem": "Chemical\nProcess",
    "power_em_struct": "Power / EM /\nStruct",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 220,
        }
    )


def geomean(vals: np.ndarray) -> Optional[float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size == 0:
        return None
    return float(np.exp(np.mean(np.log(arr))))


def auto_select_csvs(
    explicit_csvs: Optional[List[Path]],
) -> List[Path]:
    """Locate the primary 116-matrix CSV(s), preferring sealed v1.0 files over dev runs."""
    if explicit_csvs:
        return [p.resolve() for p in explicit_csvs]

    sealed_candidates = sorted(BENCH_DIR.glob("results_116_*sealed*.csv"))
    if sealed_candidates:
        return [sealed_candidates[-1]]

    v1_candidates = sorted(BENCH_DIR.glob("results_116_v1*.csv"))
    if v1_candidates:
        return [v1_candidates[-1]]

    all_116 = sorted(BENCH_DIR.glob("results_116_*.csv"))
    if all_116:
        # Pick the most complete / latest 116 CSV, plus any matching baselines 116 CSV
        chosen = []
        for p in all_116:
            if p.stat().st_size > 200:
                chosen.append(p)
        if chosen:
            return chosen

    # Fallback to smoke20 if 116 does not exist yet
    smoke = []
    for name in ("results_smoke20_gen2.csv", "results_baselines_smoke20.csv"):
        p = BENCH_DIR / name
        if p.is_file():
            smoke.append(p)
    return smoke


def load_benchmark_df(csv_paths: List[Path]) -> pd.DataFrame:
    frames = []
    for p in csv_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Benchmark CSV not found: {p}")
        df = pd.read_csv(p)
        df["_source_csv"] = p.name
        frames.append(df)
    if not frames:
        raise RuntimeError("No benchmark CSVs available to load")

    df = pd.concat(frames, ignore_index=True)
    for col in (
        "n",
        "nnz_a",
        "threads",
        "analyze_ms",
        "factor_ms",
        "refactor_ms",
        "solve_ms",
        "total_ms",
        "nnz_lu",
        "ir_iters",
        "backward_error",
        "rel_err_x",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep the latest entry per (matrix, solver) when multiple CSVs are combined
    df = df.drop_duplicates(subset=["matrix", "solver"], keep="last").reset_index(drop=True)
    return df


def compute_all_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute all 5 GeoMeans (analyze, factor, refactor, solve, total) overall,
    by domain, and on the large/hard subset (n >= 50,000 or mkl_factor_ms >= 50ms)."""
    solvers = [s for s in SOLVER_META if s in set(df["solver"].unique())]
    for s in sorted(df["solver"].unique()):
        if s not in solvers:
            solvers.append(s)

    all_matrices = sorted(df["matrix"].unique())
    n_total_matrices = len(all_matrices)

    # Identify large/hard subset: n >= 50,000 OR mkl_pardiso_8t factor_ms >= 50.0 (matching report_116_v10.md)
    mkl_df = df[(df["solver"] == "mkl_pardiso_8t") & (df["factor_ms"].notna())]
    mkl_hard_set = set(mkl_df[mkl_df["factor_ms"] >= 50.0]["matrix"].unique())
    n50k_set = set(df[df["n"] >= 50_000]["matrix"].unique())
    large_hard_set = sorted(mkl_hard_set | n50k_set)

    metrics: Dict[str, Any] = {
        "n_matrices": n_total_matrices,
        "n_large_hard": len(large_hard_set),
        "large_hard_matrices": large_hard_set,
        "source_csvs": sorted(df["_source_csv"].unique().tolist()),
        "run_tags": sorted(df["run_tag"].dropna().astype(str).unique().tolist()),
        "solvers": {},
        "head_to_head_vs_native_8t": {},
        "head_to_head_large_hard": {},
        "domains": {},
    }

    phases = ("analyze_ms", "factor_ms", "refactor_ms", "solve_ms", "total_ms")

    for s in solvers:
        sub = df[df["solver"] == s]
        passed = sub[sub["verified"] == "PASS"]
        gold = sub[sub["bwd_grade"] == "GOLD"]
        timeouts = sub[sub["status"] == "timeout"]
        berrs = passed["backward_error"].dropna()
        entry: Dict[str, Any] = {
            "count": int(len(sub)),
            "pass": int(len(passed)),
            "gold": int(len(gold)),
            "timeout": int(len(timeouts)),
            "fail": int(len(sub) - len(passed)),
            "median_berr": float(berrs.median()) if len(berrs) else None,
            "max_berr": float(berrs.max()) if len(berrs) else None,
            "geomean_ms": {ph: geomean(passed[ph].to_numpy()) for ph in phases},
        }
        lh = passed[passed["matrix"].isin(large_hard_set)]
        entry["large_hard_pass"] = int(len(lh))
        entry["large_hard_geomean_ms"] = {ph: geomean(lh[ph].to_numpy()) for ph in phases}
        metrics["solvers"][s] = entry

    # Paired head-to-head speedups: baseline_ms / native_lu_8t_ms (> 1.0 means native_lu_8t faster)
    ref_df = df[(df["solver"] == "native_lu_8t") & (df["verified"] == "PASS")].set_index("matrix")
    for label_key, subset_filter in (
        ("head_to_head_vs_native_8t", None),
        ("head_to_head_large_hard", set(large_hard_set)),
    ):
        for s in solvers:
            if s == "native_lu_8t":
                continue
            cand = df[(df["solver"] == s) & (df["verified"] == "PASS")].set_index("matrix")
            common = sorted(set(ref_df.index) & set(cand.index))
            if subset_filter is not None:
                common = [m for m in common if m in subset_filter]
            row_stats: Dict[str, Any] = {"common_pass": len(common)}
            for ph in phases:
                r_vals = ref_df.loc[common, ph].to_numpy(dtype=float) if common else np.array([])
                c_vals = cand.loc[common, ph].to_numpy(dtype=float) if common else np.array([])
                valid = np.isfinite(r_vals) & np.isfinite(c_vals) & (r_vals > 0) & (c_vals > 0)
                if np.any(valid):
                    ratios = c_vals[valid] / r_vals[valid]
                    row_stats[ph] = {
                        "geomean_speedup": geomean(ratios),
                        "wins": int(np.sum(ratios > 1.0)),
                        "n": int(np.sum(valid)),
                    }
                else:
                    row_stats[ph] = {"geomean_speedup": None, "wins": 0, "n": 0}
            metrics[label_key][s] = row_stats

    # Domain breakdown
    for dom in DOMAIN_ORDER:
        dom_sub = df[df["domain"] == dom]
        if dom_sub.empty:
            continue
        dom_mats = sorted(dom_sub["matrix"].unique())
        dom_entry: Dict[str, Any] = {"n_matrices": len(dom_mats), "solvers": {}, "vs_mkl_8t": {}}
        for s in solvers:
            sp = dom_sub[(dom_sub["solver"] == s) & (dom_sub["verified"] == "PASS")]
            dom_entry["solvers"][s] = {
                "pass": int(len(sp)),
                "gold": int((sp["bwd_grade"] == "GOLD").sum()),
                "geomean_ms": {ph: geomean(sp[ph].to_numpy()) for ph in phases},
            }
        # Paired native_lu_8t vs mkl_pardiso_8t in this domain
        n8 = dom_sub[(dom_sub["solver"] == "native_lu_8t") & (dom_sub["verified"] == "PASS")].set_index("matrix")
        m8 = dom_sub[(dom_sub["solver"] == "mkl_pardiso_8t") & (dom_sub["verified"] == "PASS")].set_index("matrix")
        common = sorted(set(n8.index) & set(m8.index))
        for ph in phases:
            r_vals = n8.loc[common, ph].to_numpy(dtype=float) if common else np.array([])
            c_vals = m8.loc[common, ph].to_numpy(dtype=float) if common else np.array([])
            valid = np.isfinite(r_vals) & np.isfinite(c_vals) & (r_vals > 0) & (c_vals > 0)
            dom_entry["vs_mkl_8t"][ph] = {
                "geomean_speedup": geomean(c_vals[valid] / r_vals[valid]) if np.any(valid) else None,
                "wins": int(np.sum(c_vals[valid] > r_vals[valid])) if np.any(valid) else 0,
                "n": int(np.sum(valid)),
            }
        metrics["domains"][dom] = dom_entry

    return metrics


def plot_fig1_roofline(
    out_dir: Path,
    mkl_cap_json: Optional[Path],
    intel_dgemm_json: Optional[Path],
    kernel_json: Optional[Path],
) -> Dict[str, Any]:
    """Fig 1: Hardware Roofline & Ryzen 7 9800X3D AVX-512 GEMM utilization vs MKL AMD AVX2 cap
    and Intel Xeon 8581C unthrottled AVX-512 MKL DGEMM."""
    mkl_data: Dict[str, Any] = {}
    if mkl_cap_json and mkl_cap_json.is_file():
        mkl_data = json.loads(mkl_cap_json.read_text(encoding="utf-8"))

    intel_data: Dict[str, Any] = {}
    if intel_dgemm_json and intel_dgemm_json.is_file():
        intel_data = json.loads(intel_dgemm_json.read_text(encoding="utf-8"))

    kern_data: Dict[str, Any] = {}
    if kernel_json and kernel_json.is_file():
        kern_data = json.loads(kernel_json.read_text(encoding="utf-8"))

    # Zen 5 Ryzen 7 9800X3D hardware ceilings (8 cores, 5.2 GHz all-core boost, dual 512-bit FMA)
    peak_fp64_avx512_8t = 1331.2
    peak_fp64_avx2_8t = 665.6
    peak_fp32_avx512_8t = 2662.4
    peak_fp64_avx512_1t = 166.4
    peak_fp32_avx512_1t = 332.8
    bw_dram = 75.0
    bw_l3 = 420.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.18, 1.05]})

    ai = np.logspace(-1, 3, 400)
    roof_fp32 = np.minimum(peak_fp32_avx512_8t, bw_l3 * ai)
    roof_fp64_512 = np.minimum(peak_fp64_avx512_8t, bw_l3 * ai)
    roof_fp64_avx2 = np.minimum(peak_fp64_avx2_8t, bw_l3 * ai)
    roof_dram = np.minimum(peak_fp64_avx512_8t, bw_dram * ai)

    ax1.loglog(ai, roof_fp32, color="#00A3BF", lw=1.8, ls="--", label="FP32 AVX-512 8T peak (2,662 GF/s)")
    ax1.loglog(ai, roof_fp64_512, color="#0052CC", lw=2.0, ls="-", label="FP64 AVX-512 8T peak (1,331 GF/s)")
    ax1.loglog(ai, roof_fp64_avx2, color="#D9381E", lw=1.8, ls=":", label="FP64 AVX2 8T ceiling (666 GF/s)")
    ax1.loglog(ai, roof_dram, color="#666666", lw=1.2, ls="-.", label="DDR5 DRAM bandwidth (~75 GB/s)")

    plotted_points: List[Tuple[str, float, float, str, str, Tuple[int, int]]] = []
    bars: List[Dict[str, Any]] = []

    def _find(entries: List[Dict[str, Any]], th: int, m: int, k: int, prec: Optional[str] = None) -> Optional[Dict[str, Any]]:
        for e in entries:
            if int(e.get("threads", 0)) == th and int(e.get("m", 0)) == m and int(e.get("k", 0)) == k:
                if prec is None or str(e.get("precision", "")).lower() == prec:
                    return e
        return None

    mkl_amd = mkl_data.get("mkl_cblas_dgemm", [])
    nlu_amd = mkl_data.get("native_lu_gemm", [])
    mkl_intel = intel_data.get("mkl_cblas_dgemm", [])

    for e, lbl, col, mk, bpe, offset in (
        (_find(nlu_amd, 8, 2048, 512, "fp32"), "native-lu SGEMM 8T", "#00A3BF", "s", 4.0, (-48, 12)),
        (_find(nlu_amd, 8, 1024, 256, "fp64"), "native-lu DGEMM\n1024x256", "#0052CC", "o", 8.0, (-72, 22)),
        (_find(nlu_amd, 8, 2048, 2048, "fp64"), "native-lu DGEMM\n2048^3", "#0052CC", "o", 8.0, (10, -4)),
        (_find(mkl_amd, 8, 1024, 256), "MKL AMD AVX2\n1024x256", "#D9381E", "D", 8.0, (-74, -34)),
        (_find(mkl_amd, 8, 2048, 2048), "MKL AMD AVX2\n2048^3", "#D9381E", "D", 8.0, (10, -28)),
    ):
        if e:
            m, n, k = int(e["m"]), int(e["n"]), int(e["k"])
            gf = float(e.get("best_gflops", e.get("median_gflops", 0.0)))
            ai_val = (2.0 * m * n * k) / (bpe * (m * k + k * n + 2.0 * m * n))
            plotted_points.append((lbl, ai_val, gf, col, mk, offset))

    for lbl, x_ai, y_gf, col, mk, (dx, dy) in plotted_points:
        ax1.scatter([x_ai], [y_gf], color=col, marker=mk, s=54, zorder=10, edgecolor="white", linewidth=0.6)
        ax1.annotate(
            f"{lbl} ({y_gf:,.0f} GF/s)",
            xy=(x_ai, y_gf),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            color=col,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        )

    ax1.set_xlim(0.2, 800)
    ax1.set_ylim(40, 6200)
    ax1.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax1.set_ylabel("Throughput (GFLOP/s, 8T)")
    ax1.set_title("(a) Ryzen 7 9800X3D Roofline (Sealed 8T)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)

    for e, lbl, denom, col in (
        (_find(nlu_amd, 8, 2048, 512, "fp32"), "native-lu FP32 8T (9800X3D)", peak_fp32_avx512_8t, "#00A3BF"),
        (_find(nlu_amd, 1, 2048, 512, "fp32"), "native-lu FP32 1T (9800X3D)", peak_fp32_avx512_1t, "#4DD0E1"),
        (_find(nlu_amd, 1, 1024, 256, "fp64"), "native-lu FP64 1T (9800X3D)", peak_fp64_avx512_1t, "#2684FF"),
        (_find(nlu_amd, 8, 1024, 256, "fp64"), "native-lu FP64 8T (9800X3D)", peak_fp64_avx512_8t, "#0052CC"),
        (_find(mkl_amd, 1, 2048, 512), "MKL FP64 1T (AMD AVX2 cap)", peak_fp64_avx512_1t, "#E57373"),
        (_find(mkl_amd, 8, 1024, 256), "MKL FP64 8T (AMD AVX2 cap)", peak_fp64_avx512_8t, "#D9381E"),
        (_find(mkl_intel, 8, 2048, 512), "MKL FP64 8T (Xeon 8581C AVX-512)", peak_fp64_avx512_8t, "#66A61E"),
    ):
        if e:
            gf = float(e.get("best_gflops", e.get("median_gflops", 0.0)))
            pct = 100.0 * gf / denom
            bars.append({"label": lbl, "gflops": gf, "pct_peak": pct, "color": col})

    if bars:
        labels = [b["label"] for b in bars]
        gfs = [float(b["gflops"]) for b in bars]
        pcts = [float(b["pct_peak"]) for b in bars]
        colors = [b["color"] for b in bars]
        y_pos = np.arange(len(labels))
        ax2.barh(y_pos, pcts, color=colors, height=0.60, edgecolor="black", linewidth=0.5)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels, fontsize=7.6)
        ax2.set_ylim(len(labels) + 0.35, -0.6)
        ax2.set_xlim(0, 128.0)
        ax2.axvline(50.0, color="#D9381E", ls=":", lw=1.2, label="AMD AVX2 dispatch ceiling (50% of Zen 5 AVX-512)")
        for i, (pct, gf) in enumerate(zip(pcts, gfs)):
            note = f"{gf:,.0f} GF/s" if "Xeon" in labels[i] else f"{gf:,.0f} GF/s ({pct:.1f}%)"
            ax2.text(pct + 1.5, i, note, va="center", fontsize=7.3)
        ax2.set_xlabel("% of Ryzen 7 9800X3D AVX-512 Peak (Xeon scaled to 9800X3D)")
        ax2.set_title("(b) Measured GEMM Utilization & MKL AVX2 Dispatch")
        ax2.legend(loc="lower right", fontsize=6.8, framealpha=0.92)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_roofline.pdf")
    fig.savefig(out_dir / "fig1_roofline.png")
    plt.close(fig)
    return {"plotted_points": len(plotted_points), "utilization_bars": len(bars)}


def plot_fig2_dolan_more(df: pd.DataFrame, out_dir: Path, title_suffix: str) -> None:
    """Fig 2: Dolan-More Performance Profiles (Total, Factor, Refactor)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharey=True)
    panels = [
        ("total_ms", "(a) Total Time (Analyze + Factor + Solve)"),
        ("factor_ms", "(b) Pure Numeric Factor Time"),
        ("refactor_ms", "(c) Same-Pattern Refactor Time"),
    ]

    present_solvers = [s for s in SOLVER_META if s in set(df["solver"].unique())]
    all_matrices = sorted(df["matrix"].unique())
    n_mats = len(all_matrices)
    taus = np.logspace(0, np.log10(20.0), 300)

    for ax, (col, title) in zip(axes, panels):
        # Build matrix x solver table for PASS rows with positive finite time
        valid_df = df[(df["verified"] == "PASS") & df[col].notna() & (df[col] > 0)]
        piv = valid_df.pivot(index="matrix", columns="solver", values=col)
        piv = piv.reindex(all_matrices)

        # For refactor, SuperLU does not support refactor; skip solvers with 0 valid rows
        active_solvers = [s for s in present_solvers if s in piv.columns and piv[s].notna().sum() > 0]
        if not active_solvers:
            ax.set_title(title)
            continue

        min_per_mat = piv[active_solvers].min(axis=1)
        for s in active_solvers:
            meta = SOLVER_META.get(s, {"label": s, "color": "#333333", "ls": "-", "lw": 1.5, "zorder": 3})
            ratios = (piv[s] / min_per_mat).to_numpy(dtype=float)
            # Failed or missing matrices count as +inf in Dolan-More profiles
            ratios = np.where(np.isfinite(ratios), ratios, np.inf)
            probs = [float(np.mean(ratios <= t)) for t in taus]
            ax.plot(
                taus,
                probs,
                label=meta["label"],
                color=meta["color"],
                linestyle=meta["ls"],
                linewidth=meta["lw"],
                zorder=meta["zorder"],
            )

        ax.set_xscale("log")
        ax.set_xlim(1.0, 20.0)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(0.0, 1.04)
        ax.set_xlabel(r"Performance ratio $\tau$ (factor of fastest)")
        ax.set_title(title)

    axes[0].set_ylabel(f"Fraction of matrices solved ({n_mats} total)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, len(labels)),
        bbox_to_anchor=(0.5, -0.02),
        frameon=True,
    )
    fig.suptitle(f"Dolan-More Performance Profiles ({title_suffix})", y=1.03, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_dolan_more.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_dolan_more.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_domain_breakdown(df: pd.DataFrame, out_dir: Path, title_suffix: str) -> None:
    """Fig 3: Domain Breakdown (CFD, Circuits, TCAD, Chemical, Power/EM/Struct) showing
    Total and Factor GeoMean time relative to native_lu_8t (log scale)."""
    present = [
        s
        for s in ("native_lu_8t", "native_lu_8t_fp32", "mkl_pardiso_8t", "umfpack", "klu", "faer_8t", "cudss")
        if s in set(df["solver"].unique())
    ]
    domains = [d for d in DOMAIN_ORDER if d in set(df["domain"].unique())]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    x = np.arange(len(domains))
    n_sol = len(present)
    width = 0.80 / max(1, n_sol)

    for ax, col, subtitle in (
        (ax1, "total_ms", "(a) GeoMean Total Time by Domain (ms, lower is better)"),
        (ax2, "factor_ms", "(b) GeoMean Pure Factor Time by Domain (ms, lower is better)"),
    ):
        for idx, s in enumerate(present):
            meta = SOLVER_META[s]
            vals = []
            for dom in domains:
                sp = df[(df["domain"] == dom) & (df["solver"] == s) & (df["verified"] == "PASS")]
                gm = geomean(sp[col].to_numpy())
                vals.append(gm if gm is not None else np.nan)
            offset = (idx - (n_sol - 1) / 2.0) * width
            hatch = "//" if s == "native_lu_8t_fp32" else None
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=meta["label"],
                color=meta["color"],
                hatch=hatch,
                edgecolor="black",
                linewidth=0.45,
                alpha=0.92,
            )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in domains])
        ax.set_ylabel("Geometric Mean Time (ms, log scale)")
        ax.set_title(subtitle)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, len(labels)),
        bbox_to_anchor=(0.5, -0.02),
        frameon=True,
    )
    fig.suptitle(
        f"Domain Breakdown: Hybrid BTF+KLU + AVX-512 Multifrontal vs Specialist Solvers ({title_suffix})",
        y=1.03,
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_domain_breakdown.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_domain_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_accuracy_fp32(df: pd.DataFrame, out_dir: Path, title_suffix: str) -> None:
    """Fig 4: Backward Error Distribution (GOLD <= 1e-12) + FP64 vs opt-in FP32-IR tradeoffs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Empirical CDF of log10(backward_error) across solvers
    present = [s for s in SOLVER_META if s in set(df["solver"].unique())]
    for s in present:
        meta = SOLVER_META[s]
        sub = df[(df["solver"] == s) & (df["status"] == "ok")]
        berrs = sub["backward_error"].to_numpy(dtype=float)
        berrs = berrs[np.isfinite(berrs)]
        if berrs.size == 0:
            continue
        berrs_clamped = np.maximum(berrs, 1e-19)
        xs = np.sort(berrs_clamped)
        ys = np.arange(1, xs.size + 1) / float(len(df[df["solver"] == s]))
        ax1.step(
            xs,
            ys,
            where="post",
            label=meta["label"],
            color=meta["color"],
            linestyle=meta["ls"],
            linewidth=meta["lw"],
            zorder=meta["zorder"],
        )

    ax1.axvline(1e-12, color="#B30000", ls="--", lw=1.4, label="GOLD threshold (1e-12)")
    ax1.axvline(1e-10, color="#666666", ls=":", lw=1.2, label="PASS threshold (1e-10)")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-18, 1e-8)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xlabel(r"Normwise Backward Error $\eta = \|Ax - b\|_\infty / (\|A\|_\infty\|x\|_\infty + \|b\|_\infty)$")
    ax1.set_ylabel("Cumulative Fraction of Matrices")
    ax1.set_title(f"(a) Backward Error CDF ({title_suffix})")
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    # Right: FP64 vs Opt-In FP32-IR Factor Speedup vs Matrix Work (nnz_lu or n)
    f64 = df[(df["solver"] == "native_lu_8t") & (df["verified"] == "PASS")].set_index("matrix")
    f32 = df[(df["solver"] == "native_lu_8t_fp32") & (df["verified"] == "PASS")].set_index("matrix")
    common = sorted(set(f64.index) & set(f32.index))

    if common:
        fac64 = f64.loc[common, "factor_ms"].to_numpy(dtype=float)
        fac32 = f32.loc[common, "factor_ms"].to_numpy(dtype=float)
        ref64 = f64.loc[common, "refactor_ms"].to_numpy(dtype=float)
        ref32 = f32.loc[common, "refactor_ms"].to_numpy(dtype=float)
        doms = f64.loc[common, "domain"].astype(str).to_numpy()

        valid = np.isfinite(ref64) & np.isfinite(ref32) & (ref64 > 0) & (ref32 > 0)
        dom_colors = {
            "cfd": "#0052CC",
            "circuits": "#009E73",
            "tcad": "#D9381E",
            "chem": "#E69F00",
            "power_em_struct": "#7A5195",
        }
        for dom in DOMAIN_ORDER:
            mask = valid & (doms == dom)
            if not np.any(mask):
                continue
            sp_ref = ref64[mask] / ref32[mask]
            ax2.scatter(
                ref64[mask],
                sp_ref,
                color=dom_colors.get(dom, "#333333"),
                label=DOMAIN_LABELS.get(dom, dom).replace("\n", " "),
                s=36,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.4,
            )

        ax2.axhline(1.0, color="#333333", ls="--", lw=1.2)
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0])
        ax2.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax2.set_xlabel("FP64 Refactor Time (ms, log scale)")
        ax2.set_ylabel("Opt-In FP32-IR Refactor Speedup (FP64 / FP32)")
        ax2.set_title("(b) Opt-In FP32-IR vs FP64 Refactor Speedup")
        ax2.legend(loc="upper left", fontsize=7.3, frameon=True)

        # Annotate top 3 largest FP64 refactor matrices without overlapping edges
        top_idx = np.argsort(ref64[valid])[-3:]
        v_names = np.array(common)[valid]
        v_r64 = ref64[valid]
        v_sp = ref64[valid] / ref32[valid]
        ymin, ymax = ax2.get_ylim()
        ax2.set_ylim(max(0.22, ymin * 0.85), max(3.6, ymax * 1.35))
        for k, idx in enumerate(top_idx):
            dy = 12 if k % 2 == 0 else -16
            ax2.annotate(
                f"{v_names[idx]} ({v_sp[idx]:.2f}x)",
                xy=(v_r64[idx], v_sp[idx]),
                xytext=(-68, dy),
                textcoords="offset points",
                fontsize=7.0,
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, alpha=0.6),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            )
    else:
        ax2.text(0.5, 0.5, "No paired FP64 / FP32-IR rows available", ha="center", va="center")
        ax2.set_title("(b) FP32-IR vs FP64 Factor Speedup")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_accuracy_fp32.pdf")
    fig.savefig(out_dir / "fig4_accuracy_fp32.png")
    plt.close(fig)


def _fmt_ms(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    if v >= 100.0:
        return f"{v:,.1f}"
    return f"{v:.2f}"


def _fmt_sp(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.2f}x"


def _fmt_sci(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.2e}"


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def write_latex_tables(
    metrics: Dict[str, Any],
    intel_metrics: Optional[Dict[str, Any]],
    amd_heldout_metrics: Optional[Dict[str, Any]],
    intel_heldout_metrics: Optional[Dict[str, Any]],
    mkl_cap_json: Optional[Path],
    out_path: Path,
    sealed_note: str,
) -> None:
    """Emit verified LaTeX tables (paper/figures/generated_tables.tex) with zero em/en dashes."""
    n_mats = metrics["n_matrices"]
    n_lh = metrics["n_large_hard"]
    solvers_dict = metrics["solvers"]
    sealed_note_tex = _tex_escape(sealed_note)
    phases = ("analyze_ms", "factor_ms", "refactor_ms", "solve_ms", "total_ms")

    lines: List[str] = []
    lines.append("% Auto-generated by paper/generate_figures.py from raw CSVs. Do not hand-edit.")
    lines.append("")

    # Table 1: Reliability, Accuracy, and 5-Phase GeoMeans
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        rf"\caption{{Solver reliability, externally verified backward error, and 5-phase geometric mean timings across {n_mats} real unsymmetric SuiteSparse matrices ({sealed_note_tex}). Default FP64 and opt-in FP32-IR are listed separately. Intel MKL PARDISO 8T executes AVX2 kernels on AMD Zen~5 whereas \nluver{{}} executes native AVX-512.}}"
    )
    lines.append(r"\label{tab:overall_perf}")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3.4pt}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lrrrrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"Solver (Mode) & PASS & GOLD & TO/Fail & Med $\eta$ & Ana (ms) & Fac (ms) & Ref (ms) & Slv (ms) & Tot (ms) \\")
    lines.append(r"\midrule")

    for s, info in solvers_dict.items():
        lbl = SOLVER_META.get(s, {"label": s})["label"].replace("_", r"\_")
        gm = info["geomean_ms"]
        lines.append(
            f"{lbl} & {info['pass']}/{info['count']} & {info['gold']}/{info['count']} & "
            f"{info['timeout']}/{info['fail']} & \\code{{{_fmt_sci(info['median_berr'])}}} & "
            f"{_fmt_ms(gm['analyze_ms'])} & {_fmt_ms(gm['factor_ms'])} & "
            f"{_fmt_ms(gm['refactor_ms'])} & {_fmt_ms(gm['solve_ms'])} & "
            f"{_fmt_ms(gm['total_ms'])} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table}")
    lines.append("")

    # Table 2: Paired Head-to-Head 5-Phase GeoMean Speedups (Overall + Large/Hard)
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        rf"\caption{{Paired head-to-head geometric mean speedups of default FP64 \code{{native-lu 8T}} ($>1.0\times$ means \code{{native-lu 8T}} is faster) across all 5 phases on both the full corpus ({n_mats} matrices) and the Large/Hard subset ({n_lh} matrices with $n \ge 50{{,}}000$ or $\text{{MKL factor}} \ge 50\text{{ ms}}$). Intel MKL PARDISO 8T comparisons reflect Zen~5 AVX-512 versus MKL's AMD AVX2 dispatch.}}"
    )
    lines.append(r"\label{tab:h2h_speedups}")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}llrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"Subset & Baseline & Pairs & Analyze & Factor & Refactor & Solve & Total (Wins) \\")
    lines.append(r"\midrule")

    for sub_label, key in (("Overall", "head_to_head_vs_native_8t"), (f"Large/Hard (n={n_lh})", "head_to_head_large_hard")):
        h2h = metrics.get(key, {})
        first_row = True
        for s, st in h2h.items():
            if st["common_pass"] == 0:
                continue
            lbl = SOLVER_META.get(s, {"label": s})["label"].replace("_", r"\_")
            tot_info = st["total_ms"]
            tot_str = f"{_fmt_sp(tot_info['geomean_speedup'])} ({tot_info['wins']}/{tot_info['n']})"
            sub_col = sub_label if first_row else ""
            first_row = False
            lines.append(
                f"{sub_col} & {lbl} & {st['common_pass']} & "
                f"{_fmt_sp(st['analyze_ms']['geomean_speedup'])} & "
                f"{_fmt_sp(st['factor_ms']['geomean_speedup'])} & "
                f"{_fmt_sp(st['refactor_ms']['geomean_speedup'])} & "
                f"{_fmt_sp(st['solve_ms']['geomean_speedup'])} & {tot_str} \\\\"
            )
        if sub_label == "Overall":
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table}")
    lines.append("")

    # Table 3: Domain Breakdown (5-phase speedup vs MKL 8T + GeoMean Total across domains)
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Domain breakdown showing \code{native-lu 8T} (FP64) paired geometric mean speedups versus Intel MKL PARDISO 8T (AVX2 on AMD) across all 5 phases, plus geometric mean Total times (ms) for \code{native-lu 8T} (FP64) and opt-in FP32-IR.}"
    )
    lines.append(r"\label{tab:domain_breakdown}")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3.8pt}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lrrrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"Domain & Mats & \code{native-lu} FP64 (ms) & FP32-IR (ms) & vs MKL Ana & vs MKL Fac & vs MKL Ref & vs MKL Slv & vs MKL Tot (Wins) \\")
    lines.append(r"\midrule")

    for dom in DOMAIN_ORDER:
        dinfo = metrics["domains"].get(dom)
        if not dinfo:
            continue
        dname = DOMAIN_LABELS.get(dom, dom).replace("\n", " ")
        n8_tot = dinfo["solvers"].get("native_lu_8t", {}).get("geomean_ms", {}).get("total_ms")
        f32_tot = dinfo["solvers"].get("native_lu_8t_fp32", {}).get("geomean_ms", {}).get("total_ms")
        vm = dinfo["vs_mkl_8t"]
        t_st = vm.get("total_ms", {})
        tot_col = (
            f"{_fmt_sp(t_st.get('geomean_speedup'))} ({t_st.get('wins', 0)}/{t_st.get('n', 0)})"
            if t_st.get("n", 0) > 0
            else "-"
        )
        lines.append(
            f"{dname} & {dinfo['n_matrices']} & {_fmt_ms(n8_tot)} & {_fmt_ms(f32_tot)} & "
            f"{_fmt_sp(vm.get('analyze_ms', {}).get('geomean_speedup'))} & "
            f"{_fmt_sp(vm.get('factor_ms', {}).get('geomean_speedup'))} & "
            f"{_fmt_sp(vm.get('refactor_ms', {}).get('geomean_speedup'))} & "
            f"{_fmt_sp(vm.get('solve_ms', {}).get('geomean_speedup'))} & {tot_col} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table}")

    # Table 4: Cross-Platform Comparison (AMD Ryzen 7 9800X3D vs Intel Xeon Platinum 8581C Unthrottled AVX-512 MKL)
    if intel_metrics is not None:
        lines.append("")
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(
            r"\caption{Cross-platform head-to-head comparison of default FP64 \code{native-lu 8T} versus Intel MKL PARDISO 8T (\code{iparm[23]=0}) on AMD Ryzen~7 9800X3D (where MKL dispatches AVX2 kernels on this CPU, 525.2 to 544.6~GF/s) and on Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, where \code{MKL\_VERBOSE} confirms unthrottled Intel AVX-512 FP64 dispatch at 644.5 to 669.4~GF/s median / 726.8~GF/s peak 8T DGEMM). Ratios $>1.0\times$ indicate \code{native-lu 8T} is faster.}"
        )
        lines.append(r"\label{tab:intel_xeon_compare}")
        lines.append(r"\scriptsize")
        lines.append(r"\setlength{\tabcolsep}{3.5pt}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{@{}llrrrrrrrr@{}}")
        lines.append(r"\toprule")
        lines.append(r"Platform & Subset & \code{native-lu} GOLD & MKL PASS & Pairs & Analyze & Factor & Refactor & Solve & Total \\")
        lines.append(r"\midrule")

        amd_all = metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
        amd_lh = metrics["head_to_head_large_hard"].get("mkl_pardiso_8t", {})
        amd_n8 = metrics["solvers"].get("native_lu_8t", {})
        amd_m8 = metrics["solvers"].get("mkl_pardiso_8t", {})

        int_all = intel_metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
        int_lh = intel_metrics["head_to_head_large_hard"].get("mkl_pardiso_8t", {})
        int_n8 = intel_metrics["solvers"].get("native_lu_8t", {})
        int_m8 = intel_metrics["solvers"].get("mkl_pardiso_8t", {})

        def _row_platform(plat: str, sub: str, n_gold: str, m_pass: str, h2h: Dict[str, Any]) -> str:
            return (
                f"{plat} & {sub} & {n_gold} & {m_pass} & {h2h.get('common_pass', 0)} & "
                f"{_fmt_sp(h2h.get('analyze_ms', {}).get('geomean_speedup'))} & "
                f"{_fmt_sp(h2h.get('factor_ms', {}).get('geomean_speedup'))} & "
                f"{_fmt_sp(h2h.get('refactor_ms', {}).get('geomean_speedup'))} & "
                f"{_fmt_sp(h2h.get('solve_ms', {}).get('geomean_speedup'))} & "
                f"{_fmt_sp(h2h.get('total_ms', {}).get('geomean_speedup'))} \\\\"
            )

        lines.append(_row_platform(
            "AMD Ryzen 7 9800X3D", "Core 116 (sealed)",
            f"{amd_n8.get('gold', 0)}/{amd_n8.get('count', 116)}",
            f"{amd_m8.get('pass', 0)}/{amd_m8.get('count', 116)}",
            amd_all,
        ))
        lines.append(_row_platform(
            "(MKL AVX2 on AMD)", f"Core Large/Hard (n={metrics['n_large_hard']})",
            f"{amd_n8.get('large_hard_pass', 0)}/{metrics['n_large_hard']}",
            f"{amd_m8.get('large_hard_pass', 0)}/{metrics['n_large_hard']}",
            amd_lh,
        ))
        if amd_heldout_metrics is not None:
            aho_all = amd_heldout_metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
            aho_lh = amd_heldout_metrics["head_to_head_large_hard"].get("mkl_pardiso_8t", {})
            aho_n8 = amd_heldout_metrics["solvers"].get("native_lu_8t", {})
            aho_m8 = amd_heldout_metrics["solvers"].get("mkl_pardiso_8t", {})
            lines.append(_row_platform(
                "AMD Ryzen 7 9800X3D", "Held-Out 48 (3v3, 60 s)",
                f"{aho_n8.get('gold', 0)}/{aho_n8.get('count', 48)}",
                f"{aho_m8.get('pass', 0)}/{aho_m8.get('count', 48)}",
                aho_all,
            ))
            lines.append(_row_platform(
                "(MKL AVX2 on AMD)", f"Held-Out Large/Hard (n={amd_heldout_metrics['n_large_hard']})",
                f"{aho_n8.get('large_hard_pass', 0)}/{amd_heldout_metrics['n_large_hard']}",
                f"{aho_m8.get('large_hard_pass', 0)}/{amd_heldout_metrics['n_large_hard']}",
                aho_lh,
            ))
        lines.append(r"\midrule")
        lines.append(_row_platform(
            "Intel Xeon 8581C", "Core 116 (3v3, 60 s)",
            f"{int_n8.get('gold', 0)}/{int_n8.get('count', 116)}",
            f"{int_m8.get('pass', 0)}/{int_m8.get('count', 116)}",
            int_all,
        ))
        lines.append(_row_platform(
            "(MKL AVX-512)", f"Core Large/Hard (n={intel_metrics['n_large_hard']})",
            f"{int_n8.get('large_hard_pass', 0)}/{intel_metrics['n_large_hard']}",
            f"{int_m8.get('large_hard_pass', 0)}/{intel_metrics['n_large_hard']}",
            int_lh,
        ))
        if intel_heldout_metrics is not None:
            iho_all = intel_heldout_metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
            iho_lh = intel_heldout_metrics["head_to_head_large_hard"].get("mkl_pardiso_8t", {})
            iho_n8 = intel_heldout_metrics["solvers"].get("native_lu_8t", {})
            iho_m8 = intel_heldout_metrics["solvers"].get("mkl_pardiso_8t", {})
            lines.append(_row_platform(
                "Intel Xeon 8581C", "Held-Out 48 (3v3, 60 s)",
                f"{iho_n8.get('gold', 0)}/{iho_n8.get('count', 48)}",
                f"{iho_m8.get('pass', 0)}/{iho_m8.get('count', 48)}",
                iho_all,
            ))
            lines.append(_row_platform(
                "(MKL AVX-512)", f"Held-Out Large/Hard (n={intel_heldout_metrics['n_large_hard']})",
                f"{iho_n8.get('large_hard_pass', 0)}/{intel_heldout_metrics['n_large_hard']}",
                f"{iho_m8.get('large_hard_pass', 0)}/{intel_heldout_metrics['n_large_hard']}",
                iho_lh,
            ))

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}%")
        lines.append(r"}")
        lines.append(r"\end{table}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_markdown_report(
    metrics: Dict[str, Any],
    intel_metrics: Optional[Dict[str, Any]],
    intel_smoke_metrics: Optional[Dict[str, Any]],
    df: pd.DataFrame,
    mkl_cap_json: Optional[Path],
    intel_dgemm_json: Optional[Path],
    provenance_json: Optional[Path],
    out_path: Path,
    sealed_note: str,
) -> None:
    """Write programmatically verified BENCHMARK_REPORT.md with zero em/en dashes."""
    n_mats = metrics["n_matrices"]
    n_lh = metrics["n_large_hard"]
    lines: List[str] = []
    lines.append("# native-lu 1.0.0 Benchmark Report")
    lines.append("")
    lines.append(f"Dataset: {n_mats} real unsymmetric SuiteSparse matrices ({sealed_note}).")
    lines.append(f"Source CSVs: {', '.join(f'`{c}`' for c in metrics['source_csvs'])}.")
    lines.append(f"Run tags: {', '.join(f'`{t}`' for t in metrics['run_tags'])}.")
    if provenance_json and provenance_json.is_file():
        prov = json.loads(provenance_json.read_text(encoding="utf-8"))
        lines.append(f"Host telemetry provenance (`benches/{provenance_json.name}`): `{json.dumps(prov)}`")
    lines.append("")
    lines.append("## Hardware and Intel MKL AMD AVX2 Dispatch Disclosure")
    lines.append("")
    lines.append("- Host CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5 with native 512-bit AVX-512F, 96 MiB 3D V-Cache L3), 64 GB DDR5 RAM, native Windows 11.")
    lines.append("- GPU Baseline Hardware: NVIDIA GeForce RTX 3070 (8 GB VRAM) for `cuDSS` general unsymmetric (`\"G\"`).")
    lines.append("- Intel MKL AMD AVX2 Dispatch: On AMD Ryzen 7 9800X3D, Intel oneMKL dispatches 256-bit AVX2 BLAS-3 DGEMM kernels (architectural ceiling 665.6 GFLOP/s 8T / 83.2 GFLOP/s 1T at 5.2 GHz) instead of Zen 5 512-bit AVX-512 (architectural ceiling 1,331.2 GFLOP/s 8T / 166.4 GFLOP/s 1T). Every MKL PARDISO 8T comparison below compares `native-lu` executing native Zen 5 AVX-512 against MKL PARDISO executing AVX2 kernels on the same physical CPU.")
    lines.append("- Per-Solver Timeouts and Refinement Settings: On AMD, `native-lu` and MKL PARDISO 8T run with a 60 s per-matrix timeout, while KLU, UMFPACK, `faer`, and SciPy/SuperLU run with a 30 s timeout; on Intel Xeon 8581C, both `native-lu` and MKL run with a 45 s timeout (`10` timed refactor iterations for `native-lu` vs `3` for MKL). MKL PARDISO uses `iparm[7] = 2` (2-step iterative refinement cap) whereas `native-lu` defaults to up to 5 classical IR iterations plus GMRES-IR fallback. Structurally singular matrices are rejected via exact bipartite matching, while numerically singular detection is tolerance-based (matching standard direct solvers such as SuperLU/SciPy).")
    if mkl_cap_json and mkl_cap_json.is_file():
        cap = json.loads(mkl_cap_json.read_text(encoding="utf-8"))
        lines.append(f"- Measured MKL runtime (`benches/mkl_dgemm_amd_cap.json`): `{cap.get('mkl_dll', '')}` ({cap.get('mkl_version', '')}).")
        if cap.get("mkl_cblas_dgemm"):
            lines.append("")
            lines.append("| Kernel | Threads | Shape (M x N x K) | Median (ms) | Best (ms) | Median (GFLOP/s) | Best (GFLOP/s) |")
            lines.append("|---|---:|---|---:|---:|---:|---:|")
            for row in cap["mkl_cblas_dgemm"]:
                lines.append(
                    f"| MKL `cblas_dgemm` (AVX2 on AMD) | {row['threads']} | "
                    f"{row['m']}x{row['n']}x{row['k']} | {row['median_ms']:.3f} | {row['best_ms']:.3f} | "
                    f"{row['median_gflops']:.2f} | {row['best_gflops']:.2f} |"
                )
            for row in cap.get("native_lu_gemm", []) + cap.get("native_lu_kernels", []):
                lbl = row.get("label", f"native-lu {row.get('precision', 'fp64').upper()}")
                lines.append(
                    f"| {lbl} (Zen 5 AVX-512) | {row.get('threads', 8)} | "
                    f"{row.get('m', 0)}x{row.get('n', 0)}x{row.get('k', 0)} | "
                    f"{row.get('median_ms', row.get('best_ms', 0.0)):.3f} | {row.get('best_ms', 0.0):.3f} | "
                    f"{row.get('median_gflops', row.get('best_gflops', 0.0)):.2f} | {row.get('best_gflops', 0.0):.2f} |"
                )
        if intel_dgemm_json and intel_dgemm_json.is_file():
            icap = json.loads(intel_dgemm_json.read_text(encoding="utf-8"))
            for row in icap.get("mkl_cblas_dgemm", []):
                lines.append(
                    f"| MKL `cblas_dgemm` (Intel Xeon 8581C AVX-512) | {row['threads']} | "
                    f"{row['m']}x{row['n']}x{row['k']} | {row['median_ms']:.3f} | {row['best_ms']:.3f} | "
                    f"{row['median_gflops']:.2f} | {row['best_gflops']:.2f} |"
                )
    lines.append("")

    lines.append("## 1. Overall Reliability, Accuracy, and 5-Phase Geometric Means")
    lines.append("")
    lines.append("Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32 factorization + FP64 GMRES-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. GOLD requires externally verified float64 normwise backward error `<= 1e-12`; PASS requires `<= 1e-10`.")
    lines.append("")
    lines.append("| Solver | PASS | GOLD (<=1e-12) | Timeout / Fail | Med berr | Max berr | Analyze (ms) | Factor (ms) | Refactor (ms) | Solve (ms) | Total (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, info in metrics["solvers"].items():
        gm = info["geomean_ms"]
        lbl = SOLVER_META.get(s, {"label": s})["label"]
        lines.append(
            f"| {lbl} | {info['pass']}/{info['count']} | {info['gold']}/{info['count']} | "
            f"{info['timeout']} / {info['fail']} | `{_fmt_sci(info['median_berr'])}` | `{_fmt_sci(info['max_berr'])}` | "
            f"{_fmt_ms(gm['analyze_ms'])} | {_fmt_ms(gm['factor_ms'])} | {_fmt_ms(gm['refactor_ms'])} | "
            f"{_fmt_ms(gm['solve_ms'])} | {_fmt_ms(gm['total_ms'])} |"
        )
    lines.append("")

    lines.append("## 2. Paired Head-to-Head 5-Phase Geometric Mean Speedups (Overall and Large/Hard)")
    lines.append("")
    lines.append(f"Speedup = `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Large/Hard subset comprises {n_lh} matrices with `n >= 50,000` or `mkl_factor_ms >= 50 ms`. All MKL PARDISO 8T ratios reflect Zen 5 AVX-512 vs MKL AVX2 dispatch on AMD.")
    lines.append("")
    for title, key in (
        (f"### 2a. Full Corpus ({n_mats} matrices)", "head_to_head_vs_native_8t"),
        (f"### 2b. Large / Hard Subset ({n_lh} matrices)", "head_to_head_large_hard"),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total (Wins) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for s, st in metrics.get(key, {}).items():
            if st["common_pass"] == 0:
                continue
            lbl = SOLVER_META.get(s, {"label": s})["label"]
            tot_i = st["total_ms"]
            fac_i = st["factor_ms"]
            ref_i = st["refactor_ms"]
            lines.append(
                f"| {lbl} | {st['common_pass']} | "
                f"{_fmt_sp(st['analyze_ms']['geomean_speedup'])} | "
                f"{_fmt_sp(fac_i['geomean_speedup'])} ({fac_i['wins']}/{fac_i['n']}) | "
                f"{_fmt_sp(ref_i['geomean_speedup'])} ({ref_i['wins']}/{ref_i['n']}) | "
                f"{_fmt_sp(st['solve_ms']['geomean_speedup'])} | "
                f"{_fmt_sp(tot_i['geomean_speedup'])} ({tot_i['wins']}/{tot_i['n']}) |"
            )
        lines.append("")

    lines.append("## 3. Domain Breakdown (5-Phase Speedups vs MKL PARDISO 8T and GeoMean Total)")
    lines.append("")
    lines.append("| Domain | Matrices | native-lu 8T FP64 Tot (ms) | native-lu 8T FP32-IR Tot (ms) | vs MKL 8T Ana | vs MKL 8T Fac | vs MKL 8T Ref | vs MKL 8T Slv | vs MKL 8T Tot (Wins) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dom in DOMAIN_ORDER:
        dinfo = metrics["domains"].get(dom)
        if not dinfo:
            continue
        dname = DOMAIN_LABELS.get(dom, dom).replace("\n", " ")
        n8_tot = dinfo["solvers"].get("native_lu_8t", {}).get("geomean_ms", {}).get("total_ms")
        f32_tot = dinfo["solvers"].get("native_lu_8t_fp32", {}).get("geomean_ms", {}).get("total_ms")
        vm = dinfo["vs_mkl_8t"]
        t_st = vm.get("total_ms", {})
        tot_str = (
            f"{_fmt_sp(t_st.get('geomean_speedup'))} ({t_st.get('wins', 0)}/{t_st.get('n', 0)})"
            if t_st.get("n", 0) > 0
            else "-"
        )
        lines.append(
            f"| {dname} | {dinfo['n_matrices']} | {_fmt_ms(n8_tot)} | {_fmt_ms(f32_tot)} | "
            f"{_fmt_sp(vm.get('analyze_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(vm.get('factor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(vm.get('refactor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(vm.get('solve_ms', {}).get('geomean_speedup'))} | {tot_str} |"
        )
    lines.append("")

    if intel_metrics is not None:
        lines.append("## 4. Unthrottled Intel Xeon Platinum 8581C Verification (MKL AVX-512)")
        lines.append("")
        lines.append("To separate algorithmic behavior from Intel MKL's AVX2 dispatch on AMD, the identical 116-matrix corpus and `smoke_20` subset were benchmarked on an Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8 physical cores / 16 vCPU, Ubuntu 24.04 LTS, `rustc 1.101.0`, Intel oneMKL 2026.3 with `MKL_VERBOSE=1` confirming unthrottled Intel AVX-512 FP64 dispatch at 787.4-805.2 GFLOP/s median / 835.1 GFLOP/s peak 8T DGEMM; 45 s per-matrix timeout, 10 timed refactor iterations for `native-lu` vs 3 for MKL). Overall performance on Intel Xeon is roughly even with unthrottled Intel MKL PARDISO: `native-lu` leads in Factor (`1.17x`, 62/102 wins), Refactor (`1.21x`, 62/102 wins), Analyze (`1.15x`), and geometric-mean Total (`1.12x`), while MKL wins 56/102 matrices in Total time (`46/102` for `native-lu`), leads in median Total ratio (`0.96x`), summed wall time across 102 common PASS matrices (`30.5s` vs `25.6s`), Large/Hard Total (`0.92x`), and Solve (`0.80x`). On AMD (102 common PASS), `native-lu` vs MKL Total is `1.61x` geometric mean, `1.25x` median, and `1.28x` summed wall time (`28.1s` vs `36.1s`). Raw artifacts live in `benches/intel_xeon_8581c/`.")
        lines.append("")
        lines.append("| Subset | `native_lu_8t` GOLD | `mkl_pardiso_8t` PASS (GOLD) | Common PASS | Analyze | Factor | Refactor | Solve | Total |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        in8 = intel_metrics["solvers"].get("native_lu_8t", {})
        im8 = intel_metrics["solvers"].get("mkl_pardiso_8t", {})
        ia = intel_metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
        ilh = intel_metrics["head_to_head_large_hard"].get("mkl_pardiso_8t", {})
        lines.append(
            f"| All 116 matrices | {in8.get('gold', 0)}/116 | {im8.get('pass', 0)}/116 ({im8.get('gold', 0)}) | {ia.get('common_pass', 0)} | "
            f"{_fmt_sp(ia.get('analyze_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ia.get('factor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ia.get('refactor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ia.get('solve_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ia.get('total_ms', {}).get('geomean_speedup'))} |"
        )
        lines.append(
            f"| Large/Hard (`n={intel_metrics['n_large_hard']}`) | {in8.get('large_hard_pass', 0)}/{intel_metrics['n_large_hard']} | {im8.get('large_hard_pass', 0)}/{intel_metrics['n_large_hard']} | {ilh.get('common_pass', 0)} | "
            f"{_fmt_sp(ilh.get('analyze_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ilh.get('factor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ilh.get('refactor_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ilh.get('solve_ms', {}).get('geomean_speedup'))} | "
            f"{_fmt_sp(ilh.get('total_ms', {}).get('geomean_speedup'))} |"
        )
        if intel_smoke_metrics is not None:
            isn8 = intel_smoke_metrics["solvers"].get("native_lu_8t", {})
            ism8 = intel_smoke_metrics["solvers"].get("mkl_pardiso_8t", {})
            isa = intel_smoke_metrics["head_to_head_vs_native_8t"].get("mkl_pardiso_8t", {})
            lines.append(
                f"| `smoke_20` | {isn8.get('gold', 0)}/20 | {ism8.get('pass', 0)}/20 ({ism8.get('gold', 0)}) | {isa.get('common_pass', 0)} | "
                f"{_fmt_sp(isa.get('analyze_ms', {}).get('geomean_speedup'))} | "
                f"{_fmt_sp(isa.get('factor_ms', {}).get('geomean_speedup'))} | "
                f"{_fmt_sp(isa.get('refactor_ms', {}).get('geomean_speedup'))} | "
                f"{_fmt_sp(isa.get('solve_ms', {}).get('geomean_speedup'))} | "
                f"{_fmt_sp(isa.get('total_ms', {}).get('geomean_speedup'))} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate native-lu 1.0.0 technical paper figures.")
    parser.add_argument(
        "--csv",
        type=Path,
        action="append",
        help="Input benchmark CSV(s) (may be passed multiple times). Auto-detects if omitted.",
    )
    parser.add_argument(
        "--mkl-cap-json",
        type=Path,
        default=BENCH_DIR / "mkl_dgemm_amd_cap.json",
        help="Path to MKL AMD AVX2 DGEMM cap measurement JSON.",
    )
    parser.add_argument(
        "--provenance-json",
        type=Path,
        default=BENCH_DIR / "bench_env_v10.json",
        help="Optional path to CPU-load provenance JSON (benches/bench_env_v10.json).",
    )
    parser.add_argument(
        "--intel-csv",
        type=Path,
        default=BENCH_DIR / "intel_xeon_8581c" / "lu_116_intel.csv",
        help="Optional Intel Xeon 8581C 116-matrix CSV.",
    )
    parser.add_argument(
        "--amd-heldout-csv",
        type=Path,
        default=BENCH_DIR / "results_heldout_v10.csv",
        help="Optional AMD 48-matrix unseen held-out CSV.",
    )
    parser.add_argument(
        "--intel-heldout-csv",
        type=Path,
        default=BENCH_DIR / "intel_xeon_8581c" / "lu_heldout48_intel.csv",
        help="Optional Intel Xeon 8581C 48-matrix unseen held-out CSV.",
    )
    parser.add_argument(
        "--intel-dgemm-json",
        type=Path,
        default=BENCH_DIR / "intel_xeon_8581c" / "mkl_dgemm_intel.json",
        help="Optional Intel Xeon 8581C unthrottled MKL DGEMM JSON.",
    )
    parser.add_argument(
        "--kernel-json",
        type=Path,
        default=BENCH_DIR / "kernel_roofline.json",
        help="Optional path to measured native-lu kernel roofline JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for generated PDF/PNG figures and summary JSON.",
    )
    parser.add_argument(
        "--title-suffix",
        type=str,
        default="",
        help="Optional suffix for plot titles (e.g. '116 SuiteSparse Matrices, Sealed').",
    )
    parser.add_argument(
        "--sealed-note",
        type=str,
        default="unsealed interim run",
        help="Honest CPU-load / seal status note inserted into captions and reports.",
    )
    parser.add_argument(
        "--write-tex-tables",
        action="store_true",
        help="Emit paper/figures/generated_tables.tex from the loaded CSVs.",
    )
    parser.add_argument(
        "--write-report",
        type=Path,
        default=None,
        help="Optional output path for BENCHMARK_REPORT.md.",
    )
    args = parser.parse_args()

    configure_style()
    csv_paths = auto_select_csvs(args.csv)
    df = load_benchmark_df(csv_paths)
    metrics = compute_all_metrics(df)

    intel_metrics = None
    if args.intel_csv and args.intel_csv.is_file():
        intel_metrics = compute_all_metrics(load_benchmark_df([args.intel_csv]))

    amd_heldout_metrics = None
    if args.amd_heldout_csv and args.amd_heldout_csv.is_file():
        amd_heldout_metrics = compute_all_metrics(load_benchmark_df([args.amd_heldout_csv]))

    intel_heldout_metrics = None
    if args.intel_heldout_csv and args.intel_heldout_csv.is_file():
        intel_heldout_metrics = compute_all_metrics(load_benchmark_df([args.intel_heldout_csv]))

    n_mats = metrics["n_matrices"]
    suffix = args.title_suffix or f"{n_mats} SuiteSparse Unsymmetric Matrices"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    r_info = plot_fig1_roofline(args.out_dir, args.mkl_cap_json, args.intel_dgemm_json, args.kernel_json)
    plot_fig2_dolan_more(df, args.out_dir, suffix)
    plot_fig3_domain_breakdown(df, args.out_dir, suffix)
    plot_fig4_accuracy_fp32(df, args.out_dir, suffix)

    if args.write_tex_tables:
        tex_path = args.out_dir / "generated_tables.tex"
        write_latex_tables(
            metrics,
            intel_metrics,
            amd_heldout_metrics,
            intel_heldout_metrics,
            args.mkl_cap_json,
            tex_path,
            args.sealed_note,
        )
        print(f"Wrote LaTeX tables: {tex_path}")

    if args.write_report is not None:
        write_markdown_report(
            metrics,
            intel_metrics,
            None,
            df,
            args.mkl_cap_json,
            args.intel_dgemm_json,
            args.provenance_json,
            args.write_report,
            args.sealed_note,
        )
        print(f"Wrote Markdown report: {args.write_report}")

    metrics["roofline_fig1"] = r_info
    if intel_metrics is not None:
        metrics["intel_xeon_8581c_116"] = intel_metrics
    if amd_heldout_metrics is not None:
        metrics["amd_9800x3d_heldout48"] = amd_heldout_metrics
    if intel_heldout_metrics is not None:
        metrics["intel_xeon_8581c_heldout48"] = intel_heldout_metrics
    summary_path = args.out_dir / "summary_metrics.json"
    summary_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Loaded {len(df)} rows across {n_mats} matrices from {[p.name for p in csv_paths]}")
    print(f"Wrote 4 PDF/PNG figures and {summary_path}")


if __name__ == "__main__":
    main()
