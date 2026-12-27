# Native LU

> Notice: `native-lu` is an independent project and is not affiliated with, endorsed by, or derived from Intel oneMKL PARDISO, SuiteSparse (UMFPACK, KLU, COLAMD, AMD, BTF), SuperLU, MUMPS, NVIDIA cuDSS, or `faer`. Licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).
>
> Authorship: the solver, tests, scripts and documentation were written by AI coding agents.

> 1.0.0 Sealed Benchmark Summary (116-Matrix Core + 48-Matrix Previously Held-Out File-Disjoint Validation SuiteSparse Corpora, externally verified in Python float64; GOLD `<= 1e-12` and PASS `<= 1e-10` measure **normwise backward stability**, not forward error on severely ill-conditioned matrices such as `shyy161`/`shyy41`, e.g., `shyy161` attains `berr = 1.15e-20` despite a huge condition number and large forward error; timeouts: 60 s for all solvers on the Intel Xeon 116-matrix & 48-matrix validation corpora, on the AMD 48-matrix validation corpus, and for `native-lu` & MKL on the AMD 116-matrix corpus; 30 s for KLU/UMFPACK/`faer`/SuperLU on the AMD 116-matrix corpus):
> - **AMD Ryzen 7 9800X3D (8C/16T Zen 5, TRUE SEALED, `quiet_verified=true`, pinned physical 8C, `benches/results_116_v10.csv`, `benches/bench_env_v10.json`):**
>   - Default FP64 `native_lu_8t`: **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices; median `berr = 1.80e-16`; rejects 2 genuinely structurally singular matrices `bips07_3078` and `bauru5727`; 1 timeout `cage12` where MKL also timed out).
>   - vs **Intel MKL PARDISO 8T (same-session)** (`mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` IR cap vs `native-lu`'s 5 IR + GMRES-IR, `iparm[10] = 1`, `iparm[12] = 1`; **MKL dispatches AVX2 kernels on this CPU**: `525.2-544.6 GFLOP/s` 8T DGEMM vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s`; 104/116 PASS, 102/116 GOLD; 102 common PASS): **1.29x geomean Total** (median **1.14x**, summed wall time **1.05x** at `18.69s vs 19.59s`; summed Solve time **2.27x** at `0.54s vs 1.23s`, with `pre2` FP64 8T solve `39.9 ms`) / **1.25x Analyze / 1.11x Factor / 1.40x Refactor / 1.93x Solve** (wins `69/102` Total, `62/102` Factor, `76/102` Refactor, `97/102` Solve). Large/Hard subset (`n >= 50k` or `mkl_factor >= 50 ms`, 51 matrices, 43 common): **1.13x Total / 1.01x Analyze / 1.19x Factor / 1.38x Refactor / 1.90x Solve** (`27/43` Total wins, `41/43` Solve wins). TCAD (`n=16`): **1.05x Total / 1.11x Factor / 1.14x Refactor / 1.86x Solve** (`10/16` Total wins). 8T vs 1T Solve scaling: **1.46x** overall (`1.72x` Large/Hard). Note: `native-lu` (`1T`, `8T`, `8T FP32`) and `mkl_pardiso_8t` ran together in the same quiet-box session under an equal 3-repeat refactor protocol (`0` single-refactor exceptions on `native-lu` or `mkl_pardiso_8t` in this session; earlier `v1.0.0_sealed` merged rows for KLU/UMFPACK/`faer`/SuperLU/cuDSS have single-refactor exceptions on `15` `faer`, `14` UMFPACK, `11` KLU [`7` PASS], and `1` cuDSS `cage12`).
>   - vs other baselines (common PASS, merged `v1.0.0_sealed` rows): **4.73x Total / 1.68x Factor / 1.89x Refactor / 2.53x Solve** vs **NVIDIA cuDSS** (RTX 3070 8 GB, 105/116 PASS, `100/102` Total wins; Large/Hard `n=43`: **3.78x Total / 1.30x Factor / 1.44x Refactor / 1.20x Solve**, `41/43` Total wins); **2.91x Total / 9.43x Factor / 13.93x Refactor / 7.03x Solve** vs **UMFPACK 1T** (105/116 PASS); **2.19x Total / 8.21x Factor / 12.38x Refactor / 2.22x Solve** vs **KLU 1T** (81/116 PASS, 70 GOLD; on Circuits Total, `native_lu_8t` vs KLU is `1.10x` geomean with `9/24` wins and `0.82x` median, `1.42x` Solve; `1.00x` geomean with `3/9` wins on validation circuits); **4.67x Total / 17.01x Factor / 20.69x Refactor** vs **`faer 0.24.4` 8T** (97/116 PASS); **4.16x Total / 21.21x Factor** vs **SciPy/SuperLU 1T** (96/116 PASS).
>   - Opt-in FP32 factorization + FP64 GMRES-IR (`--precision fp32`, `native_lu_8t_fp32`, MXCSR FTZ/DAZ enabled during `f32` fill-in, **113/116 GOLD** including `pre2` via clean FP64 fallback, median `berr = 2.36e-16`; actual precision recorded per matrix: `40` `fp32`, `73` `fp64_fallback`): **1.16x faster Refactor** overall (`n=113`), **1.13x faster Refactor** on Large/Hard (`n=50`), and **1.56x faster Refactor** on the true-`fp32` subset (`n=40`) than default FP64, while summed Solve is `0.99s vs 0.61s` (`0.62x`, slower due to FP64 GMRES-IR) and summed Total is `29.44s vs 22.36s` (`0.76x`, due to first-factor fallback overhead).
> - **Previously Held-Out File-Disjoint 48-Matrix Validation Corpus (file-disjoint by name and hash from the 116-matrix corpus; 8 matrices share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.53x` AMD / `1.26x` Intel [`1.05x` summed; `T10` `1.08x` GM / `1.05x` summed]; equal 60 s timeout across all 9 solvers, with `native-lu` + both MKL configs run in the same quiet-box session under equal 3-repeat refactors [`0` MKL exceptions], while merged baseline rows have 1 refactor iteration on `6` KLU, `5` `faer`, and `4` UMFPACK passing rows; AMD 9800X3D, `quiet_verified=true`, `benches/results_heldout_v10.csv`, `benches/bench_env_heldout_v10.json`):**
>   - `native_lu_8t` (FP64) and `native_lu_8t_fp32` (`14` `fp32`, `32` `fp64_fallback`; `6/22` Large/Hard true `fp32`; Refactor `1.11x` overall / `1.40x` true-`fp32`, summed Solve `0.34s vs 0.32s` [`0.94x`], summed Total `14.77s vs 11.16s` [`0.76x`]) both achieve **46/46 (100%) GOLD** on all 46 nonsingular validation matrices (`med berr = 1.40e-16` FP64, `1.62e-16` FP32-IR; 0 timeouts; both cleanly reject the 2 genuinely singular Brazilian power matrices `bips07_1998` [numerically singular] and `bips07_2476` [structurally singular] that KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10` also reject).
>   - vs **Intel MKL PARDISO 8T same-session (`iparm[23]=0`, 44/48 PASS, 42 GOLD; `n=42` common)**: **1.56x Total** (`35/42` wins, median `1.52x`, summed `1.26x` at `10.67s vs 13.49s`) / **1.58x Analyze / 1.15x Factor / 1.26x Refactor / 1.94x Solve** (Large/Hard `n=20`: **1.56x Total / 1.71x Factor / 1.73x Refactor / 1.90x Solve**, `17/20` wins; wins all 6 domains including TCAD `1.10x` Total / `1.71x` Solve).
>   - vs **Intel MKL PARDISO 8T two-level parallel same-session (`iparm[23]=10`, 38/48 PASS, 10 `pardiso_error_-15` failures; `n=38` common)**: **1.57x Total** (`34/38` wins, median `1.42x`, summed `1.26x` at `10.61s vs 13.39s`) / **1.61x Analyze / 0.89x Factor / 0.90x Refactor / 2.19x Solve** (Large/Hard `n=20`: **1.50x Total / 1.35x Factor / 1.35x Refactor / 2.62x Solve**, `18/20` wins).
>   - vs other baselines (equal 60 s timeout, merged rows): **2.45x Total / 7.52x Factor / 10.04x Refactor** vs **KLU 1T** (`37/48` PASS; Large/Hard `3.87x` Total); **3.24x Total / 7.58x Factor / 9.77x Refactor / 5.49x Solve** vs **UMFPACK 1T** (`44/48` PASS); **3.50x Total / 8.95x Factor / 9.04x Refactor** vs **`faer 0.24.4` 8T** (`41/48` PASS); **5.19x Total / 21.70x Factor** vs **SciPy/SuperLU 1T** (`39/48` PASS).
> - **Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, commit `2f5ce6b`, AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at `614.2-619.6 GFLOP/s` median / `636.6 GFLOP/s` peak 8T DGEMM, same-session interleaved across all 5 solvers, equal 60 s timeout / strict 3v3 refactor protocol with `0` exceptions, `benches/intel_xeon_8581c/`):**
>   - **116-matrix core corpus (`lu_116_intel.csv`):** `native_lu_8t` and opt-in `native_lu_8t_fp32` (`40` `fp32` + `73` `fp64_fallback`) both achieve **113/116 GOLD** (**99.1% GOLD** on 114 nonsingular matrices, `med berr = 1.74e-16` FP64, `2.39e-16` FP32-IR; `pre2` FP64 8T solve `73.5 ms` vs MKL `112.8 ms`) vs Intel MKL PARDISO 8T (AVX-512) **104/116 PASS (102/116 GOLD)** (`iparm[23]=0`) and **91/116 PASS** (`iparm[23]=10`, 24 `pardiso_error_-15` failures). Across 102 common PASS vs `mkl_pardiso_8t`, `native_lu_8t` leads every phase in geomean: Cold **1.20x Total** (`G = 1.20x`, `W = 0.96x` at `27.00s vs 25.93s`, `min(G,W) = 0.96x`, median `1.05x`, `53/102` wins; summed Solve **1.39x** at `0.83s vs 1.16s`) / **1.23x Analyze / 1.05x Factor / 1.11x Refactor / 1.24x Solve** (`74/102` wins); Reuse `T10 = A + F + S + 10*(R + S)`: **`G = 1.16x`**, `W = 0.95x` (`136.92s vs 129.66s`), `min(G,W) = 0.95x`, `64/102` wins. Large/Hard (`n=44`): Cold **`G = 1.02x`**, `W = 0.96x`, `1.14x` Factor, `1.11x` Refactor, **1.31x Solve**; `T10`: **`G = 1.10x`**, `W = 0.95x`, `25/44` wins. vs MKL `iparm[23]=10` (`n=91`): Cold **`G = 1.25x`**, **`W = 1.01x`** (`20.97s vs 21.21s`), **`min(G,W) = 1.01x`** (`53/91` wins, `1.61x` Solve); `T10`: **`G = 1.18x`**, **`W = 1.07x`**, **`min(G,W) = 1.07x`** (`56/91` wins). Opt-in `native_lu_8t_fp32` (`113/116` GOLD): **1.29x Refactor** vs MKL `iparm[23]=0` (**1.51x Refactor** over FP64 on the `40` true-`fp32` matrices).
>   - **48-matrix previously held-out file-disjoint validation corpus (`lu_heldout48_intel.csv`):** `native_lu_8t` and `native_lu_8t_fp32` (`14` `fp32` + `32` `fp64_fallback`) both achieve **46/46 (100%) GOLD** (`med berr = 1.59e-16` FP64, `1.47e-16` FP32-IR, 0 timeouts) vs MKL `iparm[23]=0` **45/48 PASS (42 GOLD)** and MKL `iparm[23]=10` **38/48 PASS**. vs `mkl_pardiso_8t` (`n=43` common): Cold **`G = 1.27x`**, **`W = 1.03x`** (`14.97s vs 15.45s`), **`min(G,W) = 1.03x`** (median `1.06x`, `23/43` wins, `1.33x` Analyze, `0.97x` Factor, `0.98x` Refactor, **1.16x Solve**, summed Solve **1.42x**); `T10`: **`G = 1.11x`**, **`W = 1.03x`** (`96.14s vs 99.35s`), **`min(G,W) = 1.03x`** (`24/43` wins). Large/Hard (`n=19`): Cold **`G = 1.11x`**, **`W = 1.03x`**, **`min(G,W) = 1.03x`** (`1.04x` Analyze / **1.32x Factor / 1.31x Refactor / 1.28x Solve**); `T10`: **`G = 1.23x`**, **`W = 1.04x`**, **`min(G,W) = 1.04x`** (`12/19` wins); wins 5 of 6 domains. vs MKL `iparm[23]=10` (`n=38` common): Cold **`G = 1.27x`**, **`W = 1.07x`** (`14.85s vs 15.82s`), **`min(G,W) = 1.07x`** (`21/38` wins, **1.52x Solve**); `T10`: **`G = 1.06x`**, **`W = 1.09x`**, **`min(G,W) = 1.06x`**.
> - **Verification & Red-Team (`audit_v10/REDTEAM_REPORT.md`):** 148 passing release tests on a fresh clone (122 unit + 20 integration + 6 adversarial red-team gates; 5 ignored: 3 microbenchmarks + 2 SuiteSparse `.mtx` suites requiring downloaded matrices), 60/60 4-interface singular rejection audit (Rust/CLI/C-ABI/Python), 3,200 concurrent 16-thread C-ABI lifecycles (0 panics, 0 leaks), 3-ISA verified (`x86-64` 0 VEX/EVEX assembly leaks, `x86-64-v3`, `native`), 0 compiler warnings, 0 external crate dependencies.

Pure-Rust, zero-dependency, AVX-512 and multi-threaded general unsymmetric sparse direct LU solver:

$$P \, (D_r A D_c) \, Q = L \, U$$

where $A \in \mathbb{R}^{n \times n}$ is a general real nonsingular sparse matrix (arbitrary sparsity symmetry, including 100% zero-diagonal circuit and chemical Jacobians), $D_r$ and $D_c$ are positive diagonal row and column equilibration matrices, $P$ combines maximum-product matching with dynamic threshold partial pivoting, $Q$ is a fill-reducing column permutation, $L$ is unit lower triangular, and $U$ is upper triangular.

`native-lu` combines two factorization engines behind a single automatic dispatcher:
- Reducible and ultra-sparse graphs (SPICE circuits, chemical process Jacobians, power-grid switching networks) decompose via Dulmage-Mendelsohn Block Triangular Form (BTF) into singletons, small contiguous-arena dense blocks, and Gilbert-Peierls left-looking sparse LU blocks with zero-DFS same-pivot refactorization.
- Large irreducible and mesh-like graphs (CFD, semiconductor TCAD, FEM, electromagnetics) factor via a parallel bottom-up supernodal rectangular multifrontal engine with inter-nodal delayed pivoting and runtime-dispatched AVX-512 (`24x8` FP64, `48x8` FP32) and AVX2 (`8x6` FP64, `16x6` FP32) BLAS-3 microkernels.

## Architecture Overview

```mermaid
flowchart LR
    A["CscMatrix (0-based CSC)"] --> B["Preproc (MC64 Job 5 / Ruiz)"]
    B --> C["BTF (Tarjan SCC, Auto)"]
    C --> D["BTF Path: Singletons + Dense <=64 + GP-LU + MF Blocks"]
    C --> E["Irreducible Path: COLAMD / AMD / Parallel ND"]
    E --> F["Symbolic Analysis (etree, col counts, supernodes)"]
    F --> G["Chase-Lev DAG Pool (bottom-up + nested 2D)"]
    G --> H["Rectangular Front LU + AVX-512 24x8 / 48x8 GEMM"]
    H --> I["Delayed Pivots + Contribution Block"]
    I --> G
    D --> J["Solve (Forward / Back / Transpose / Multi-RHS)"]
    G --> J
    J --> K["FP64 IR / Equilibrated DD-GMRES-IR"]
```

| Module | Role |
|---|---|
| `src/types.rs`, `src/matrix.rs` | Public options, stats, error types (`LuError`), 0-based CSC/CSR/Triplet matrices, Matrix Market reader, SpMV, exact `||A||_inf`, and normwise backward error evaluation. |
| `src/preproc/` | Duff-Koster MC64 Job 5 maximum-product matching and dual scaling (`mc64.rs`: O(nnz) diagonal fast path, ratio-domain Phase 1, lazy per-column log costs, Hopcroft-Karp tight-edge matching, indexed-heap Dijkstra with fallback Ruiz warm-start, Hall dead-row pruning, reusable `Mc64Workspace`); iterative `L_inf` Ruiz equilibration (`equilibrate.rs`). |
| `src/ordering/` | Iterative stack-safe Tarjan SCC BTF and scaled block extraction (`btf.rs`); pure-Rust COLAMD (`colamd.rs`); AMD on `G(P_m A + (P_m A)^T)` (`amd_aat.rs`); parallel multilevel Nested Dissection (`nd_aat.rs`); identical-adjacency graph compression and automatic selector (`mod.rs`). |
| `src/symbolic/` | Elimination trees, parallel nnz-balanced edge bucketing (`nnz >= 1,500,000`), postordering, Gilbert-Ng-Peyton column counts (`etree.rs`), and relaxed supernode amalgamation (`supernode.rs`, default `supernode_relax = 16`). |
| `src/kernel/` | Runtime-dispatched BLIS-packed rectangular GEMM (`gemm_avx512.rs`: AVX-512 `24x8` FP64 and `48x8` FP32 with 8x K-unroll and in-register `8x8` transpose packers; AVX2 `8x6` FP64 and `16x6` FP32; scalar `4x4`); blocked threshold-pivoted panel LU, TRSM, parallel TRSV, and 8-col AVX-512 / 4-col AVX2 GEMV in `f64` and `f32` (`dense_lu.rs`). |
| `src/parallel/` | Lock-free Chase-Lev work-stealing thread pool, bottom-up assembly-tree DAG scheduler, weighted LPT block dispatch, and idle-aware nested 2D intra-front parallelism (`dag_pool.rs`). |
| `src/numeric/` | KLU-style BTF-first dispatcher (`klu_block.rs`); Gilbert-Peierls sparse LU with zero-DFS `refactor_same_pivots()` (`gp_lu.rs`); parallel bottom-up rectangular multifrontal engine with delayed pivoting, `DirectDense` single-child handoff, and adaptive temporal/non-temporal AVX-512 stores (`multifrontal.rs`, `workspace.rs`); two-level tree-parallel + depth-wavefront forward/backward single-RHS solves (`SolveSchedule`), sequential transpose (`A^T x = b`) and BLAS-3 multi-RHS solves, plus classical IR and DD-GMRES-IR (`solve.rs`); opt-in FP32 multifrontal factorization with scoped MXCSR FTZ/DAZ + FP64 GMRES-IR (`fp32.rs`). |
| `src/ffi/` | Stable C-ABI v1.0 (`c_api.rs`, `include/native_lu.h`) with 16 exported symbols, `catch_unwind` panic boundaries, thread-local error messages, and 32-bit / 64-bit CSC entry points. |
| `python/native_lu/` | Zero-copy `ctypes` bindings (`_ffi.py`) and solve-compatible `scipy.sparse.linalg` drop-in (`scipy_dropin.py`: `splu`, `spsolve`, `factorized`, `NativeSuperLU`; explicit `L`/`U` unavailable for BTF/FP32). |
| `adapters/julia/NativeLU.jl` | Idiomatic Julia `LinearAlgebra` / `SparseArrays` wrapper (`native_lu`, `NativeLU.factorize`, `lu!`, `refactor!`, `ldiv!`, `\`, `transpose(F) \ b`; no `LinearAlgebra.lu` type piracy). |

## Zero-Dependency Build

Root `Cargo.toml` declares zero external crate dependencies (`[dependencies]` is empty). The library (`native_lu`) and benchmark CLI (`native-lu-bench`) depend only on the Rust standard library (`std`) and `core::arch` intrinsics, building cleanly offline without external BLAS, LAPACK, METIS, or SuiteSparse installations.

```bash
# Portable release build (runtime CPUID dispatches AVX-512, AVX2, or scalar)
cargo build --release --offline

# Run unit, BTF/MC64, correctness, FFI, and kernel verification suites
cargo test --release --offline
```

Optional host ISA tuning for non-kernel loops (symbolic scatter, triangular solves, scaling):

```bash
# x86-64-v3 servers and workstations (AVX2 + FMA + BMI2)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --offline

# Current host CPU (Zen 5 / Sapphire Rapids AVX-512 or ARM64)
RUSTFLAGS="-C target-cpu=native" cargo build --release --offline
```

Build outputs:

| Artifact | Purpose |
|---|---|
| `target/release/libnative_lu.rlib` | Rust library crate |
| `target/release/native_lu.dll` (+ `native_lu.dll.lib`) / `libnative_lu.so` / `libnative_lu.dylib` | C-ABI v1.0 shared library |
| `target/release/native-lu-bench.exe` / `target/release/native-lu-bench` | Standalone Matrix Market benchmark and verification CLI |

## Quickstarts

### Rust

```rust
use native_lu::{CscMatrix, LuOptions, LuSolver};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 3x3 unsymmetric matrix with a zero diagonal entry:
    //   [ 0  2  1 ]
    //   [ 3  0  1 ]
    //   [ 1  4  2 ]
    let rows = [1, 2, 0, 2, 0, 1, 2];
    let cols = [0, 0, 1, 1, 2, 2, 2];
    let vals = [3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0];
    let mat = CscMatrix::from_triplets(3, 3, &rows, &cols, &vals)?;

    let mut solver = LuSolver::new(LuOptions::default());
    solver.analyze(&mat)?;
    solver.factor(&mat)?;

    let b = [3.0, 4.0, 7.0];
    let x = solver.solve(&b)?;
    let xt = solver.solve_transpose(&b)?;
    println!("x = {:?}, x_T = {:?}, berr = {:.3e}", x, xt, solver.stats().backward_err);

    // Same-pattern refactorization (reuses symbolic plan, BTF maps, and workspaces)
    let new_vals = [6.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0];
    solver.refactor_values(&new_vals)?;
    let x2 = solver.solve(&b)?;
    println!("x2 = {:?}", x2);
    Ok(())
}
```

### C

Header: `include/native_lu.h`. All functions return `NATIVE_LU_OK` (`0`) on success or a negative error code; call `native_lu_last_error()` for thread-local UTF-8 diagnostics.

```c
#include <stdio.h>
#include "native_lu.h"

int main(void) {
    NativeLuOptions opts;
    native_lu_default_options(&opts);

    /* 0-based CSC for [[0, 2, 1], [3, 0, 1], [1, 4, 2]] */
    const int32_t n = 3, nnz = 7;
    const int32_t col_ptr[4] = {0, 2, 4, 7};
    const int32_t row_idx[7] = {1, 2, 0, 2, 0, 1, 2};
    const double vals[7]     = {3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0};
    const double b[3]        = {3.0, 4.0, 7.0};
    double x[3]              = {0.0, 0.0, 0.0};

    NativeLuHandle *h = NULL;
    if (native_lu_analyze(n, nnz, col_ptr, row_idx, vals, &opts, &h) != NATIVE_LU_OK ||
        native_lu_factor(h, vals) != NATIVE_LU_OK ||
        native_lu_solve(h, b, x) != NATIVE_LU_OK) {
        fprintf(stderr, "error: %s\n", native_lu_last_error());
        native_lu_free(h);
        return 1;
    }

    NativeLuStats st;
    native_lu_stats(h, &st);
    printf("version=%s simd=%d x=[%.6f, %.6f, %.6f] berr=%.3e\n",
           native_lu_version(), native_lu_simd_level(),
           x[0], x[1], x[2], st.backward_err);

    native_lu_free(h);
    return 0;
}
```

Compile and link:

```bash
# Linux
cc -O3 -Iinclude example.c -Ltarget/release -lnative_lu -Wl,-rpath,'$ORIGIN/target/release' -o example

# Windows (MSVC Developer Prompt)
cl /O2 /Iinclude example.c target\release\native_lu.dll.lib /Fe:example.exe
```

### Python / SciPy Drop-In

`python/native_lu/` wraps `native_lu.dll` / `libnative_lu.so` via standard-library `ctypes` with zero-copy NumPy buffer passing and provides solve-compatible drop-in equivalents for `scipy.sparse.linalg.{splu, spsolve, factorized}` (explicit `.L`/`.U` factor extraction is unavailable for BTF and FP32-IR backends). Set `NATIVE_LU_LIB` if the shared library is located outside `target/release/`.

```python
import numpy as np
import scipy.sparse as sp
from python.native_lu import splu, spsolve

A = sp.csc_matrix([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0], [1.0, 4.0, 2.0]])
b = np.array([3.0, 4.0, 7.0])

with splu(A, ordering="auto", num_threads=0) as lu:
    x = lu.solve(b)
    xt = lu.solve(b, trans="T")
    # Fast same-pattern refactorization with updated values
    lu.refactor(A.data * 2.0)
    x2 = lu.solve(b)

x_direct = spsolve(A, b)
```

Opt-in mixed-precision FP32 factorization with FP64 GMRES-IR:

```python
lu_f32 = splu(A, precision="fp32")
```

### Julia (`adapters/julia/NativeLU.jl`)

```julia
include("adapters/julia/NativeLU.jl")
using .NativeLU, LinearAlgebra, SparseArrays

A = sparse([2, 3, 1, 3, 1, 2, 3], [1, 1, 2, 2, 3, 3, 3],
           [3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0], 3, 3)
b = [3.0, 4.0, 7.0]

F = native_lu(A; num_threads = 0) # or NativeLU.factorize(A; num_threads = 0)
x = F \ b
xt = transpose(F) \ b
NativeLU.refactor!(F, A.nzval .* 2.0)
x2 = F \ b
close(F)
```

## Benchmark CLI

`native-lu-bench` loads any real square Matrix Market (`.mtx`) file, runs warmup and timed passes, optionally times `refactor_values()`, computes exact FP64 normwise backward error, and emits human-readable or `--json` output.

```bash
# Default FP64 mode (8 threads, 3 repeats, 3 timed refactors)
./target/release/native-lu-bench --mtx path/to/matrix.mtx --threads 8 --warmup 1 --repeats 3 --refactor-iters 3 --json

# Opt-in FP32 factorization + FP64 GMRES-IR mode
./target/release/native-lu-bench --mtx path/to/matrix.mtx --threads 8 --precision fp32 --json
```

## Benchmark Methodology and Hardware Disclosures

### Hardware and Baseline Disclosure

- Host CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5 with native 512-bit AVX-512F and 96 MiB 3D V-Cache L3), 64 GB DDR5 RAM, native Windows 11.
- GPU Baseline Hardware: NVIDIA GeForce RTX 3070 (8 GB VRAM) for `cuDSS` general unsymmetric (`"G"`).
- Intel MKL AMD AVX2 Dispatch Disclosure: On AMD Ryzen 7 9800X3D, Intel oneMKL dispatches 256-bit AVX2 BLAS-3 DGEMM kernels rather than Zen 5 512-bit AVX-512. Every Intel MKL PARDISO 8T comparison on AMD therefore compares `native-lu` using native Zen 5 AVX-512 against Intel MKL PARDISO running on AVX2 kernels on the same physical CPU. Direct `cblas_dgemm` vs `native-lu` `dgemm_sub` measurements on this exact host are recorded in `benches/mkl_dgemm_amd_cap.json` and `BENCHMARK_REPORT.md`.
- Per-Solver Timeouts and Refinement Configurations (all verified externally in Python float64 against raw `.mtx` files with deterministic RHS `x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i)`, `b = A * x_true`, GOLD `<= 1e-12`, PASS `<= 1e-10`; timeouts: **60 s** for all solvers on the Intel Xeon 116-matrix & 48-matrix held-out corpora and on the AMD 48-matrix held-out corpus with equal 3 refactor repeats, **60 s** for `native-lu` & MKL on the AMD 116-matrix corpus, and **30 s** for KLU/UMFPACK/`faer`/SuperLU on the AMD 116-matrix corpus):
  - Intel MKL PARDISO 8T: `mtype = 11` (real nonsymmetric), `iparm[1] = 3` (parallel OpenMP Nested Dissection), `iparm[7] = 2` (2-step iterative refinement cap, compared to `native-lu`'s default of up to 5 classical IR steps plus GMRES-IR fallback), `iparm[9] = 13` (`1e-13` pivot perturbation), `iparm[10] = 1` (scaling), `iparm[12] = 1` (MC64 weighted matching), `iparm[34] = 1` (0-based CSR), `MKL_DYNAMIC=FALSE`.
  - SuiteSparse UMFPACK 1T and KLU 1T: via `kvxopt.umfpack` / `kvxopt.klu`, `OPENBLAS_NUM_THREADS=1`, separate symbolic, numeric, refactor, and solve timings.
  - `faer` 0.24.4 8T: standalone Rust binary (`benches/faer_baseline/`), Rayon 8T, verified externally via `--dump-x`.
  - SciPy / SuperLU 1T: `scipy.sparse.linalg.splu` (symbolic folded into factorization; refactor not exposed).
  - NVIDIA `cuDSS`: general unsymmetric `"G"` via Julia `CUDSS.jl` on RTX 3070 (`ir_n_steps = 2`, 1T host analysis, H2D transfer excluded).

### Sealed Benchmark Results (AMD Ryzen 7 9800X3D and Intel Xeon Platinum 8581C)

All numbers below are programmatically verified from `benches/results_116_v10.csv` (`run_tag = v10_sealed_same_session` for `native-lu` and `mkl_pardiso_8t`, `benches/bench_env_v10.json` with `quiet_verified = true`, `pinned_physical_8c = true`), `benches/results_heldout_v10.csv` (`run_tag = v10_heldout_48_same_session` for `native-lu` and both MKL configs, `benches/bench_env_heldout_v10.json`), `benches/mkl_dgemm_amd_cap.json`, and `benches/intel_xeon_8581c/{lu_116_intel.csv, lu_heldout48_intel.csv, mkl_dgemm_intel.json}`. Speedup is `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Full breakdowns live in `BENCHMARK_REPORT.md` and `paper/main.pdf`.

#### Dense GEMM Roofline and Intel MKL AMD AVX2 Dispatch (`benches/mkl_dgemm_amd_cap.json` & `mkl_dgemm_intel.json`)

| Kernel / Platform | Threads | `1024x1024x256` Best (GF/s) | `2048x2048x512` Best (GF/s) | `2048x2048x2048` Best (GF/s) |
|---|---:|---:|---:|---:|
| `native-lu` `dgemm_sub` FP64 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 143.2 / **1,035.0** | 134.9 / **1,031.2** | 132.4 / **927.9** |
| `native-lu` `sgemm_sub` FP32 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 295.2 / **2,136.4** | 300.9 / **2,301.5** | 293.1 / **2,202.5** |
| Intel MKL 2026.3 `cblas_dgemm` (AMD 9800X3D, **AVX2 dispatch**) | 1 / 8 | 75.9 / 544.6 | 77.6 / 532.2 | 77.0 / 525.2 |
| Intel MKL 2026.3 `cblas_dgemm` (Intel Xeon 8581C, **AVX-512**) | 1 / 8 | 101.4 / 553.3 | 89.3 / 636.6 | 87.4 / 627.3 |

#### 116-Matrix Sealed SuiteSparse Corpus: AMD Ryzen 7 9800X3D (9 Solvers)

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. `native-lu` (`1T`, `8T`, `8T FP32`) and `mkl_pardiso_8t` ran together in the same quiet-box session (`v10_sealed_same_session`); Intel MKL PARDISO 8T ratios on AMD reflect native Zen 5 AVX-512 vs MKL AVX2 dispatch.

| Solver (Mode) | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) | `native_lu_8t` Speedup (Ana / Fac / Ref / Slv / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `native_lu_8t` (FP64, default) | **113/116** | **113/116** | `1.80e-16` | 35.50 | 9.98 | 6.66 | 1.51 | 50.27 | reference (99.1% GOLD on 114 nonsingular) |
| `native_lu_1t` (FP64) | **113/116** | **113/116** | `1.63e-16` | 51.27 | 22.14 | 15.33 | 2.20 | 81.89 | 1.44x / 2.22x / 2.30x / **1.46x** / 1.63x (`n=113`) |
| `native_lu_8t_fp32` (FP32-IR, opt-in) | **113/116** | **113/116** | `2.36e-16` | 35.20 | 15.60 | 5.75 | 1.82 | 56.61 | 0.99x / 1.56x / **0.86x** / 1.21x / 1.13x (`n=113`; `40` `fp32` + `73` `fp64_fallback`; FP32 1.16x faster Ref, summed Slv `0.99s vs 0.61s`, summed Tot `29.44s vs 22.36s`) |
| `mkl_pardiso_8t` (AVX2 on AMD, same-session) | 104/116 | 102/116 | `9.20e-17` | 40.00 | 10.28 | 8.61 | 2.74 | 58.71 | **1.25x / 1.11x / 1.40x / 1.93x / 1.29x** (`n=102`) |
| `klu` (1T) | 81/116 | 70/116 | `6.56e-16` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 | 0.36x / **8.21x / 12.38x / 2.22x / 2.19x** (`n=81`; Circuits Tot `1.10x` GM, `9/24` wins, `0.82x` med) |
| `umfpack` (1T) | 105/116 | 105/116 | `8.97e-17` | 21.27 | 78.40 | 75.97 | 8.99 | 123.24 | 0.70x / **9.43x / 13.93x / 7.03x / 2.91x** (`n=105`) |
| `faer_8t` (0.24.4) | 97/116 | 97/116 | `1.03e-16` | 28.61 | 115.45 | 90.14 | 2.41 | 166.08 | 1.10x / **17.01x / 20.69x / 2.24x / 4.67x** (`n=97`) |
| `scipy_superlu` (1T) | 96/116 | 96/116 | `1.27e-16` | - | 139.50 | - | 2.82 | 143.78 | - / **21.21x** / - / **2.71x / 4.16x** (`n=96`) |
| `cudss` (RTX 3070) | 105/116 | 105/116 | `8.73e-17` | 191.11 | 16.94 | 12.72 | 3.84 | 230.09 | **5.76x / 1.68x / 1.89x / 2.53x / 4.73x** (`n=102`) |

#### Previously Held-Out File-Disjoint 48-Matrix Validation Corpus (Equal 60 s Timeout, AMD 9800X3D)

All 48 matrices in `benches/manifest_heldout_unsym.json` are file-disjoint by name and file hash from the 116-matrix corpus (`benches/results_heldout_v10.csv`, `quiet_verified = true`; 8 share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.53x` AMD / `1.26x` Intel [`1.05x` summed; `T10` `1.08x` GM / `1.05x` summed]; `native-lu` + both MKL configs ran in the same quiet-box session under equal 3-repeat refactors, while merged baseline rows have 1 refactor iteration on `6` KLU, `5` `faer`, and `4` UMFPACK passing rows). Two Brazilian power matrices (`bips07_1998` [numerically singular], `bips07_2476` [structurally singular]) are genuinely singular and rejected by `native-lu`, KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10`. On all 46 nonsingular matrices, `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD**.

| Solver (Mode) | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) | `native_lu_8t` Speedup (Ana / Fac / Ref / Slv / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `native_lu_8t` (FP64, default) | **46/48** | **46/48** | `1.40e-16` | 29.28 | 11.57 | 8.85 | 1.55 | 46.00 | reference (100% GOLD on 46 nonsingular) |
| `native_lu_1t` (FP64) | **46/48** | **46/48** | `1.36e-16` | 39.88 | 23.92 | 17.64 | 2.13 | 73.27 | 1.36x / 2.07x / 1.99x / **1.37x** / 1.59x (`n=46`) |
| `native_lu_8t_fp32` (FP32-IR, opt-in) | **46/48** | **46/48** | `1.62e-16` | 29.55 | 17.43 | 7.95 | 1.91 | 53.84 | 1.01x / 1.51x / **0.90x** / 1.23x / 1.17x (`n=46`; `14` `fp32` + `32` `fp64_fallback`; FP32 1.11x faster Ref, summed Slv `0.34s vs 0.32s`, summed Tot `14.77s vs 11.16s`) |
| `mkl_pardiso_8t` (`iparm[23]=0`, AVX2, same-session) | 44/48 | 42/48 | `7.19e-17` | 41.28 | 11.72 | 9.79 | 2.75 | 64.15 | **1.58x / 1.15x / 1.26x / 1.94x / 1.56x** (`n=42`, `35/42` wins) |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`, same-session) | 38/48 | 38/48 | `7.13e-17` | 47.36 | 11.65 | 9.09 | 3.70 | 76.19 | **1.61x** / 0.89x / 0.90x / **2.19x / 1.57x** (`n=38`, `34/38` wins) |
| `klu` (1T) | 37/48 | 34/48 | `5.43e-16` | 5.51 | 41.12 | 40.54 | 1.53 | 60.46 | 0.32x / **7.52x / 10.04x / 1.76x / 2.45x** (`n=37`) |
| `umfpack` (1T) | 44/48 | 44/48 | `8.84e-17` | 22.96 | 78.25 | 76.81 | 7.75 | 133.98 | 0.86x / **7.58x / 9.77x / 5.49x / 3.24x** (`n=44`) |
| `faer_8t` (0.24.4) | 41/48 | 41/48 | `1.35e-16` | 25.63 | 90.53 | 70.86 | 1.99 | 134.19 | 1.04x / **8.95x / 9.04x / 1.49x / 3.50x** (`n=41`) |
| `scipy_superlu` (1T) | 39/48 | 39/48 | `1.18e-16` | - | 138.84 | - | 2.41 | 142.77 | - / **21.70x** / - / **2.48x / 5.19x** (`n=39`) |

#### Cross-Platform Head-to-Head vs Intel MKL PARDISO 8T (AMD 9800X3D vs Intel Xeon 8581C AVX-512)

AMD Ryzen 7 9800X3D rows below were compiled from the `2f5ce6b` solver source (same-session quiet-box runs completed at 19:06 and 21:14 prior to the 22:04 commit), and Intel Xeon Platinum 8581C rows were sealed directly on commit `2f5ce6b`; both ran under equal 60 s timeout and strict 3v3 refactor protocols (`0` exceptions).

| Platform & MKL Dispatch | Subset | `native_lu_8t` GOLD | MKL PASS (GOLD) | Pairs | Analyze | Factor | Refactor | Solve | Cold Total (`G` / `W` / Wins) | `T10` (`G` / `W`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD, same-session) | All 116 (sealed) | 113/116 | 104/116 (102) | 102 | **1.25x** | **1.11x** | **1.40x** | **1.93x** | **1.29x** / **1.05x** (`69/102`, med `1.14x`) | - |
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD, same-session) | Large/Hard (`n=51`) | 50/51 | 43/51 (43) | 43 | **1.01x** | **1.19x** | **1.38x** | **1.90x** | **1.13x** (`27/43`) | - |
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD, same-session) | Validation 48 | 46/48 | 44/48 (42) | 42 | **1.58x** | **1.15x** | **1.26x** | **1.94x** | **1.56x** / **1.26x** (`35/42`, med `1.52x`) | - |
| **Intel Xeon 8581C (MKL AVX-512, `2f5ce6b`)** | **All 116 (3v3, 60 s)** | **113/116** | 104/116 (102) | 102 | **1.23x** | **1.05x** | **1.11x** | **1.24x** | **1.20x** / 0.96x (`53/102`, med `1.05x`) | **1.16x** / 0.95x |
| **Intel Xeon 8581C (MKL AVX-512, `2f5ce6b`)** | **Large/Hard (`n=51`)** | **50/51** | 44/51 (44) | 44 | 0.96x | **1.14x** | **1.11x** | **1.31x** | **1.02x** / 0.96x (`17/44`) | **1.10x** / 0.95x |
| **Intel Xeon 8581C (MKL AVX-512, `2f5ce6b`)** | **Validation 48** | **46/48** | 45/48 (42) | 43 | **1.33x** | 0.97x | 0.98x | **1.16x** | **1.27x** / **1.03x** (`23/43`, med `1.06x`) | **1.11x** / **1.03x** |
| **Intel Xeon 8581C (MKL AVX-512, `2f5ce6b`)** | **Validation Large/Hard (`n=21`)** | **21/21** | 19/21 (19) | 19 | **1.04x** | **1.32x** | **1.31x** | **1.28x** | **1.11x** / **1.03x** (`8/19`) | **1.23x** / **1.04x** |

#### Domain 5-Phase Speedups (`native_lu_8t` FP64 vs `mkl_pardiso_8t`)

| Domain (Matrices) | AMD 9800X3D 116-Matrix (same-session, Ana / Fac / Ref / Slv / Tot) | Intel Xeon 8581C 116-Matrix (`2f5ce6b`, Ana / Fac / Ref / Slv / Tot) |
|---|---|---|
| CFD (26) | 1.18x / 1.19x / 1.47x / 1.87x / **1.23x** (`n=22`, `17/22`) | 1.11x / 1.04x / 1.04x / 1.14x / **1.09x** (`n=22`, `10/22`) |
| Chemical Process (22) | 1.57x / 1.07x / 1.24x / 2.00x / **1.53x** (`n=17`, `12/17`) | 1.62x / 0.96x / 1.09x / 1.11x / **1.48x** (`n=17`, `11/17`) |
| Circuits / SPICE (30) | 1.44x / 0.90x / 1.37x / 1.86x / **1.36x** (`n=29`, `21/29`) | 1.44x / 1.04x / 1.17x / 1.45x / **1.35x** (`n=29`, `20/29`) |
| Power / EM / Struct (21) | 1.18x / 1.45x / 1.82x / 2.10x / **1.29x** (`n=18`, `9/18`) | 1.10x / 1.28x / 1.36x / 1.32x / **1.15x** (`n=18`, `7/18`) |
| Semiconductor TCAD (17) | 0.89x / 1.11x / 1.14x / 1.86x / **1.05x** (`n=16`, `10/16`) | 0.88x / 0.98x / 0.90x / 1.11x / 0.94x (`n=16`, `5/16`) |

## C-ABI v1.0 Reference Summary

### Status Codes (`include/native_lu.h`)

| Constant | Value | Meaning |
|---|---:|---|
| `NATIVE_LU_OK` | `0` | Success |
| `NATIVE_LU_ERR_INVALID_ARGS` | `-1` | Null pointer, invalid dimensions/indices, non-finite inputs, or bad options |
| `NATIVE_LU_ERR_SINGULAR` | `-2` | Numerically singular matrix |
| `NATIVE_LU_ERR_STRUCTURALLY_SINGULAR` | `-3` | Structurally rank-deficient matrix (`rank < n`) |
| `NATIVE_LU_ERR_NUMERIC` | `-4` | Numerical breakdown or IR divergence |
| `NATIVE_LU_ERR_OOM` | `-5` | Memory allocation failure |
| `NATIVE_LU_ERR_NOT_FACTORED` | `-6` | Solve or extraction called before factorization |
| `NATIVE_LU_ERR_NOT_SUPPORTED` | `-7` | Optional capability unsupported on active backend |
| `NATIVE_LU_ERR_PANIC` | `-99` | Rust panic caught at FFI boundary |

### `NativeLuOptions` Defaults (64 bytes)

| Field | Type | Default | Values / Range |
|---|---|---|---|
| `ordering` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` COLAMD, `2` AMD_AAT, `3` ND, `4` NATURAL |
| `scaling` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` MC64, `2` RUIZ, `3` MC64_RUIZ, `4` NONE |
| `btf` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` FORCE, `2` OFF |
| `precision` | `int32_t` | `0` (`FP64`) | `0` FP64 (default), `1` FP32_IR (opt-in) |
| `num_threads` | `int32_t` | `0` | `0` auto physical cores, or `1..1024` |
| `ir_max_iters` | `int32_t` | `5` | `>= 0` |
| `supernode_relax` | `int32_t` | `16` | `>= 1` |
| `btf_small_block_limit` | `int32_t` | `64` | `>= 1` |
| `use_gmres_ir` | `int32_t` | `1` | `0` off, non-zero enabled |
| `pivot_tol` | `double` | `0.1` | `(0.0, 1.0]` |
| `small_pivot_tol` | `double` | `0.0` | `>= 0.0` (`0.0` = tolerance-based singular rejection; `> 0.0` enables opt-in perturbation) |
| `ir_tol` | `double` | `1e-12` | `>= 0.0` |

## Known Caveats and Limitations

1. **Intel MKL AMD AVX2 dispatch, Intel Xeon verification, and session/determinism disclosures**: On AMD Ryzen 7 9800X3D (Zen 5), Intel MKL dispatches AVX2 (256-bit) kernels on this CPU (`525.2-544.6 GFLOP/s` 8T) whereas `native-lu` executes native Zen 5 AVX-512 (512-bit) kernels (`927.9-1,035.0 GFLOP/s` 8T FP64); in the same quiet-box session across 102 common PASS pairs on the 116-matrix AMD corpus, `native-lu 8T` achieves `1.29x` geomean Total (`1.14x` median, `1.05x` summed wall time at `18.69s vs 19.59s`, summed Solve `2.27x` at `0.54s vs 1.23s`), and `1.56x` geomean Total (`1.52x` median, `1.94x` Solve) across 42 common PASS pairs on the 48-matrix previously held-out file-disjoint validation corpus (`1.57x` vs MKL `iparm[23]=10`; `0` single-refactor exceptions on `native-lu` or MKL in either same-session run, while merged baseline rows have 1 refactor iteration on `15` `faer`, `14` UMFPACK, `11` KLU [`7` PASS], `1` cuDSS on core, and `6` KLU, `5` `faer`, `4` UMFPACK on validation). On Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, commit `2f5ce6b`, AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at `614.2-619.6` median / `636.6 GFLOP/s` peak 8T DGEMM, same-session interleaved across all 5 solvers, equal 60 s timeout / strict 3v3 refactor protocol with `0` exceptions), `native-lu 8T` achieved `113/116` GOLD and led MKL `iparm[23]=0` in every phase on core 116 (Cold `G = 1.20x`, `W = 0.96x`, `min(G,W) = 0.96x`, `1.05x` median, `53/102` wins, `1.24x` Solve, summed Solve `1.39x`, Large/Hard `1.02x` Total / `1.31x` Solve; `T10` `G = 1.16x`, `W = 0.95x`, `64/102` wins) and beat MKL on BOTH `G` and `W` on validation 48 (`46/46` GOLD, Cold `G = 1.27x`, `W = 1.03x`, `min(G,W) = 1.03x`, `1.06x` median, `23/43` wins, Large/Hard `G = 1.11x`, `W = 1.03x`; `T10` `G = 1.11x`, `W = 1.03x`, `24/43` wins). Single-threaded (`num_threads = 1`) execution is bit-identical across runs; multi-threaded (`num_threads > 1`) execution exhibits normal floating-point rounding-level non-determinism in parallel reductions while maintaining GOLD normwise backward stability (`<= 1e-12`).
2. **Timeouts, singular detection, IR floor, and subnormals**: Across the 116-matrix corpus, `cage12` exceeds the 60 s timeout for both `native-lu` and MKL PARDISO 8T on both AMD and Intel (KLU, UMFPACK, `faer`, and SuperLU use a 30 s timeout on the 116-matrix AMD corpus and an equal 60 s timeout on the 48-matrix unseen corpus). Structurally singular matrices (`bips07_3078`, `bauru5727`, `bips07_2476`, `rank < n`) are rejected via exact bipartite matching, while numerically singular matrices (`bips07_1998` and rank-deficient matrices) are rejected under default `small_pivot_tol = 0.0` using a `2.8e-15 * scale_ref` strict machine-noise floor (lowered from `4e-15` after `rim`'s legitimate pressure-mode pivot landed at `~3.9e-15` on Linux Intel Xeon, while still rejecting all 60/60 singular checks across Rust/CLI/C-ABI/Python and `--scaling none`). Subnormal entries (`< f64::MIN_POSITIVE`, e.g., a 1x1 subnormal scalar `[1e-310]`) fall below the normal-range matching/pivot floor and are rejected as singular under default settings. Iterative refinement targets `ir_tol = 1e-12` (normwise backward error) and returns `LuError::NumericalBreakdown` only if refinement fails to reach the `1e-4` failure floor. Note that `GOLD <= 1e-12` measures normwise backward stability, not forward error on severely ill-conditioned matrices (`shyy161`/`shyy41`, where `shyy161` attains `berr = 1.15e-20` with a huge condition number and large forward error).
3. **Real-valued matrices only**: Complex-valued matrices (`Complex64`/`Complex128`) are not supported in `native-lu 1.0.0` (the Python drop-in handles complex right-hand sides for real matrices by splitting real and imaginary parts).
4. **Opt-in FP32-IR precision tradeoffs**: `--precision fp32` (`PrecisionMode::Fp32Ir`, using scoped MXCSR FTZ/DAZ during `f32` factorization) is strictly opt-in and records actual precision (`fp32` vs `fp64_fallback`) in `LuStats::precision_used` and CLI JSON (`"precision_used"`). When FP32 factorization hits a numerical/memory guard or a solve requires `>= 40` inner GMRES iterations, the handle falls back cleanly to FP64 and sets a sticky flag so subsequent solves and `refactor_values` calls stay in FP64. It accelerates compute-bound multifrontal refactorization (**1.16x** overall / **1.56x** on true-`fp32` matrices on the 116-matrix corpus, and **1.11x** overall / **1.40x** on true-`fp32` matrices on the 48-matrix validation corpus over FP64), while summed Solve (`0.99s vs 0.61s` core, `0.34s vs 0.32s` validation) and summed Total (`29.44s vs 22.36s` core, `14.77s vs 11.16s` validation) are slower than default FP64 due to FP64 GMRES-IR solve overhead and first-factor fallback cost. Extremely ill-conditioned matrices (`cond(A) > 1e7`) may stall in FP32-IR and fall back to default FP64.
5. **Licensing**: `native-lu` is licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).

## Licensing and Provenance

- Noncommercial use: PolyForm Noncommercial License 1.0.0 (`LICENSE`).
- Commercial use: Separate commercial licensing is available; contact Hugo Polloli.
- Provenance and literature citations: Independent from-scratch pure-Rust implementation from published literature. See `THIRD_PARTY_NOTICES.md`.
