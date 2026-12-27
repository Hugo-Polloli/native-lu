# native-lu 1.0.0

> Notice: `native-lu` is an independent project and is not affiliated with, endorsed by, or derived from Intel oneMKL PARDISO, SuiteSparse (UMFPACK, KLU, COLAMD, AMD, BTF), SuperLU, MUMPS, NVIDIA cuDSS, or `faer`. Licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).
>
> **AI-Assisted Engineering Disclosure:** No source code in `native-lu` was written by hand. Development followed a human-directed multi-agent AI engineering workflow: Hugo Polloli owned project scope, architectural decisions, acceptance criteria, referee constraints, and review, while autonomous AI coding agents implemented the Rust modules, adversarial test suites, benchmark harnesses, figure scripts, and manuscript drafts. No external solver source code was provided in prompts or workspace context, though frontier models are trained on public software corpora and this workflow is not a formal legal clean-room implementation. No independent external human audit or third-party reproduction has occurred yet.

> 1.0.0 Sealed Benchmark Summary (116 Real Unsymmetric SuiteSparse Matrices, externally verified in Python float64; GOLD `<= 1e-12`, PASS `<= 1e-10`; timeouts: 60 s for `native-lu` & MKL on AMD, 30 s for KLU/UMFPACK/`faer`/SuperLU on AMD, 45 s on Intel Xeon):
> - **AMD Ryzen 7 9800X3D (8C/16T Zen 5, TRUE SEALED, `quiet_verified=true`, pinned physical 8C, `benches/results_116_v10.csv`, `benches/bench_env_v10.json`):**
>   - Default FP64 `native_lu_8t`: **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices; median `berr = 1.80e-16`; rejects 2 genuinely structurally singular matrices `bips07_3078` and `bauru5727`; 1 timeout `cage12` where MKL also timed out).
>   - vs **Intel MKL PARDISO 8T** (`mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` IR cap vs `native-lu`'s 5 IR + GMRES-IR, `iparm[10] = 1`, `iparm[12] = 1`; **MKL dispatches AVX2 kernels on this CPU**: `525.2-544.6 GFLOP/s` 8T DGEMM vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s`; 104/116 PASS, 102/116 GOLD; 102 common PASS): **1.61x geomean Total** (median **1.25x**, summed wall time **1.28x** at `28.1s vs 36.1s`) / **1.43x Analyze / 1.81x Factor / 1.89x Refactor / 1.78x Solve** (wins `77/102` Total, `75/102` Factor, `80/102` Refactor). Large/Hard subset (`n >= 50k` or `mkl_factor >= 50 ms`, 54 matrices, 47 common): **1.48x Total / 1.27x Analyze / 2.03x Factor / 1.83x Refactor / 1.38x Solve**.
>   - vs other baselines (common PASS): **3.83x Total / 1.49x Factor / 1.65x Refactor** vs **NVIDIA cuDSS** (RTX 3070 8 GB, 105/116 PASS; Large/Hard `n=47`: **2.86x Total / 1.09x Factor / 1.15x Refactor**); **2.38x Total / 8.59x Factor / 12.39x Refactor** vs **UMFPACK 1T** (105/116 PASS); **1.77x Total / 7.63x Factor / 11.23x Refactor** vs **KLU 1T** (81/116 PASS, 70 GOLD; KLU leads Total on circuits at `0.92x`); **3.86x Total / 15.72x Factor / 18.66x Refactor** vs **`faer 0.24.4` 8T** (97/116 PASS); **3.43x Total / 19.80x Factor** vs **SciPy/SuperLU 1T** (96/116 PASS).
>   - Opt-in FP32 factorization + FP64 GMRES-IR (`--precision fp32`, `native_lu_8t_fp32`, 112/116 GOLD, median `berr = 2.65e-16`): **1.16x faster Refactor** overall (`n=112`) and **1.28x faster Refactor** on Large/Hard (`n=52`) than default FP64, using AVX-512 `48x8` SGEMM (`2,136.4-2,301.5 GFLOP/s` 8T).
> - **Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, unthrottled Intel MKL AVX-512 FP64 at `787.4-805.2 GFLOP/s` median / `835.1 GFLOP/s` peak 8T DGEMM, 45 s timeout, 10 native vs 3 MKL refactor repeats, `benches/intel_xeon_8581c/`):**
>   - **116-matrix corpus (`lu_116_intel.csv`):** `native_lu_8t` **112/116 GOLD** (`med berr = 2.20e-16`) vs unthrottled Intel MKL PARDISO 8T **104/116 PASS (102/116 GOLD)** — **roughly even overall**: across 102 common PASS, `native-lu` leads in **1.17x Factor / 1.21x Refactor** (`62/102` wins each), `1.15x` Analyze, and `1.12x` geomean Total, while MKL wins **56/102** matrices in Total time (`46/102` for `native-lu`, median `0.96x`, summed wall time `30.5s vs 25.6s`), Large/Hard Total (`0.92x`; Factor `1.12x`, Refactor `1.11x`), and Solve (`0.80x`).
>   - **`smoke_20` (`lu_smoke20_intel.csv`, 20/20 GOLD both):** **1.28x Total / 1.40x Analyze / 1.10x Factor / 1.38x Refactor** (`0.92x` Solve).
> - **Verification & Red-Team (`audit_v10/REDTEAM_REPORT.md`):** 144 passing release tests on a fresh clone (119 unit + 20 integration + 5 adversarial red-team gates; 5 ignored: 3 microbenchmarks + 2 SuiteSparse `.mtx` suites requiring downloaded matrices), 60/60 4-interface singular rejection audit (Rust/CLI/C-ABI/Python), 3,200 concurrent 16-thread C-ABI lifecycles (0 panics, 0 leaks), 3-ISA verified (`x86-64` 0 VEX/EVEX assembly leaks, `x86-64-v3`, `native`), 0 compiler warnings, 0 external crate dependencies.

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
| `src/symbolic/` | Elimination trees, parallel nnz-balanced edge bucketing (`nnz >= 250,000`), postordering, Gilbert-Ng-Peyton column counts (`etree.rs`), and relaxed supernode amalgamation (`supernode.rs`, default `supernode_relax = 16`). |
| `src/kernel/` | Runtime-dispatched BLIS-packed rectangular GEMM (`gemm_avx512.rs`: AVX-512 `24x8` FP64 and `48x8` FP32 with 8x K-unroll and in-register `8x8` transpose packers; AVX2 `8x6` FP64 and `16x6` FP32; scalar `4x4`); blocked threshold-pivoted panel LU, TRSM, TRSV, and GEMV in `f64` and `f32` (`dense_lu.rs`). |
| `src/parallel/` | Lock-free Chase-Lev work-stealing thread pool, bottom-up assembly-tree DAG scheduler, weighted LPT block dispatch, and idle-aware nested 2D intra-front parallelism (`dag_pool.rs`). |
| `src/numeric/` | KLU-style BTF dispatcher (`klu_block.rs`); Gilbert-Peierls sparse LU with zero-DFS `refactor_same_pivots()` (`gp_lu.rs`); parallel bottom-up rectangular multifrontal engine with delayed pivoting, `DirectDense` single-child handoff, and adaptive temporal/non-temporal AVX-512 stores (`multifrontal.rs`, `workspace.rs`); vectorized forward/backward, transpose, and multi-RHS solves plus classical IR and DD-GMRES-IR (`solve.rs`); opt-in FP32 multifrontal factorization + FP64 GMRES-IR (`fp32.rs`). |
| `src/ffi/` | Stable C-ABI v1.0 (`c_api.rs`, `include/native_lu.h`) with 16 exported symbols, `catch_unwind` panic boundaries, thread-local error messages, and 32-bit / 64-bit CSC entry points. |
| `python/native_lu/` | Zero-copy `ctypes` bindings (`_ffi.py`) and `scipy.sparse.linalg` drop-in (`scipy_dropin.py`: `splu`, `spsolve`, `factorized`, `NativeSuperLU`). |
| `adapters/julia/NativeLU.jl` | Idiomatic Julia `LinearAlgebra` / `SparseArrays` wrapper (`lu`, `lu!`, `refactor!`, `ldiv!`, `\`, `transpose(F) \ b`). |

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

`python/native_lu/` wraps `native_lu.dll` / `libnative_lu.so` via standard-library `ctypes` with zero-copy NumPy buffer passing and provides drop-in equivalents for `scipy.sparse.linalg.{splu, spsolve, factorized}`. Set `NATIVE_LU_LIB` if the shared library is located outside `target/release/`.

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

F = NativeLU.lu(A; num_threads = 0)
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
- Per-Solver Timeouts and Refinement Configurations (all verified externally in Python float64 against raw `.mtx` files with deterministic RHS `x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i)`, `b = A * x_true`, GOLD `<= 1e-12`, PASS `<= 1e-10`; timeouts: **60 s** for `native-lu` & MKL on AMD, **30 s** for KLU/UMFPACK/`faer`/SuperLU on AMD, and **45 s** on Intel Xeon with 10 timed refactor iterations for `native-lu` vs 3 for MKL):
  - Intel MKL PARDISO 8T: `mtype = 11` (real nonsymmetric), `iparm[1] = 3` (parallel OpenMP Nested Dissection), `iparm[7] = 2` (2-step iterative refinement cap, compared to `native-lu`'s default of up to 5 classical IR steps plus GMRES-IR fallback), `iparm[9] = 13` (`1e-13` pivot perturbation), `iparm[10] = 1` (scaling), `iparm[12] = 1` (MC64 weighted matching), `iparm[34] = 1` (0-based CSR), `MKL_DYNAMIC=FALSE`.
  - SuiteSparse UMFPACK 1T and KLU 1T: via `kvxopt.umfpack` / `kvxopt.klu`, `OPENBLAS_NUM_THREADS=1`, separate symbolic, numeric, refactor, and solve timings.
  - `faer` 0.24.4 8T: standalone Rust binary (`benches/faer_baseline/`), Rayon 8T, verified externally via `--dump-x`.
  - SciPy / SuperLU 1T: `scipy.sparse.linalg.splu` (symbolic folded into factorization; refactor not exposed).
  - NVIDIA `cuDSS`: general unsymmetric `"G"` via Julia `CUDSS.jl` on RTX 3070 (`ir_n_steps = 2`, 1T host analysis, H2D transfer excluded).

### Sealed Benchmark Results (AMD Ryzen 7 9800X3D and Intel Xeon Platinum 8581C)

All numbers below are programmatically verified from `benches/results_116_v10.csv` (`run_tag = v1.0.0_sealed`, `benches/bench_env_v10.json` with `quiet_verified = true`, `pinned_physical_8c = true`), `benches/mkl_dgemm_amd_cap.json`, and `benches/intel_xeon_8581c/{lu_116_intel.csv, lu_smoke20_intel.csv, mkl_dgemm_intel.json}`. Speedup is `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Full breakdowns live in `BENCHMARK_REPORT.md` and `paper/main.pdf`.

#### Dense GEMM Roofline and Intel MKL AMD AVX2 Dispatch (`benches/mkl_dgemm_amd_cap.json` & `mkl_dgemm_intel.json`)

| Kernel / Platform | Threads | `1024x1024x256` Best (GF/s) | `2048x2048x512` Best (GF/s) | `2048x2048x2048` Best (GF/s) |
|---|---:|---:|---:|---:|
| `native-lu` `dgemm_sub` FP64 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 143.2 / **1,035.0** | 134.9 / **1,031.2** | 132.4 / **927.9** |
| `native-lu` `sgemm_sub` FP32 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 295.2 / **2,136.4** | 300.9 / **2,301.5** | 293.1 / **2,202.5** |
| Intel MKL 2026.3 `cblas_dgemm` (AMD 9800X3D, **AVX2 dispatch**) | 1 / 8 | 75.9 / 544.6 | 77.6 / 532.2 | 77.0 / 525.2 |
| Intel MKL 2026.3 `cblas_dgemm` (Intel Xeon 8581C, **AVX-512**) | 1 / 8 | 112.9 / 778.7 | 111.4 / 835.1 | 110.8 / 803.6 |

#### 116-Matrix Sealed SuiteSparse Corpus: AMD Ryzen 7 9800X3D (9 Solvers)

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. Intel MKL PARDISO 8T ratios on AMD reflect native Zen 5 AVX-512 vs MKL AVX2 dispatch.

| Solver (Mode) | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) | `native_lu_8t` Speedup (Ana / Fac / Ref / Slv / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `native_lu_8t` (FP64, default) | **113/116** | **113/116** | `1.80e-16` | 43.63 | 11.08 | 7.56 | 2.67 | 62.21 | reference (99.1% GOLD on 114 nonsingular) |
| `native_lu_1t` (FP64) | **113/116** | **113/116** | `1.80e-16` | 64.31 | 24.74 | 16.81 | 2.52 | 100.14 | 1.47x / 2.23x / 2.22x / 0.95x / 1.61x (`n=113`) |
| `native_lu_8t_fp32` (FP32-IR, opt-in) | **112/116** | **112/116** | `2.65e-16` | 42.77 | 15.60 | 6.20 | 3.57 | 66.88 | 1.01x / 1.47x / **0.86x** / 1.41x / 1.12x (`n=112`; FP32 1.16x faster Ref) |
| `mkl_pardiso_8t` (AVX2 on AMD) | 104/116 | 102/116 | `9.15e-17` | 55.96 | 18.67 | 13.28 | 4.41 | 90.29 | **1.43x / 1.81x / 1.89x / 1.78x / 1.61x** (`n=102`) |
| `klu` (1T) | 81/116 | 70/116 | `6.56e-16` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 | 0.29x / **7.63x / 11.23x** / 1.31x / **1.77x** (`n=81`) |
| `umfpack` (1T) | 105/116 | 105/116 | `8.97e-17` | 21.27 | 78.40 | 75.97 | 8.99 | 123.24 | 0.57x / **8.59x / 12.39x / 4.19x / 2.38x** (`n=105`) |
| `faer_8t` (0.24.4) | 97/116 | 97/116 | `1.03e-16` | 28.61 | 115.45 | 90.14 | 2.41 | 166.08 | 0.90x / **15.72x / 18.66x** / 1.37x / **3.86x** (`n=97`) |
| `scipy_superlu` (1T) | 96/116 | 96/116 | `1.27e-16` | - | 139.50 | - | 2.82 | 143.78 | - / **19.80x** / - / 1.65x / **3.43x** (`n=96`) |
| `cudss` (RTX 3070) | 105/116 | 105/116 | `8.73e-17` | 191.11 | 16.94 | 12.72 | 3.84 | 230.09 | **4.72x / 1.49x / 1.65x / 1.43x / 3.83x** (`n=102`) |

#### Cross-Platform Head-to-Head vs Intel MKL PARDISO 8T (AMD 9800X3D vs Unthrottled Intel Xeon 8581C)

| Platform & MKL Dispatch | Subset | `native_lu_8t` GOLD | MKL PASS (GOLD) | Pairs | Analyze | Factor | Refactor | Solve | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD) | All 116 (sealed) | 113/116 | 104/116 (102) | 102 | **1.43x** | **1.81x** | **1.89x** | **1.78x** | **1.61x** |
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD) | Large/Hard (`n=54`) | 53/54 | 47/54 (47) | 47 | **1.27x** | **2.03x** | **1.83x** | **1.38x** | **1.48x** |
| **Intel Xeon 8581C (Unthrottled AVX-512)** | **All 116** | **112/116** | 104/116 (102) | 102 | **1.15x** | **1.17x** | **1.21x** | 0.80x | **1.12x** |
| **Intel Xeon 8581C (Unthrottled AVX-512)** | **Large/Hard (`n=51`)** | **50/51** | 44/51 (44) | 44 | 0.93x | **1.12x** | **1.11x** | 0.60x | 0.92x |
| **Intel Xeon 8581C (Unthrottled AVX-512)** | **`smoke_20`** | **20/20** | 20/20 (20) | 20 | **1.40x** | **1.10x** | **1.38x** | 0.92x | **1.28x** |

#### Domain 5-Phase Speedups (`native_lu_8t` FP64 vs `mkl_pardiso_8t`)

| Domain (Matrices) | AMD 9800X3D (Ana / Fac / Ref / Slv / Tot) | Intel Xeon 8581C Unthrottled (Ana / Fac / Ref / Slv / Tot) |
|---|---|---|
| CFD (26) | 1.09x / 1.13x / 1.52x / 1.53x / **1.14x** (`n=22`) | 1.15x / 1.01x / 0.96x / 0.80x / **1.05x** (`n=22`) |
| Chemical Process (22) | 1.61x / 2.25x / 2.07x / 2.37x / **1.91x** (`n=17`) | 1.42x / 1.11x / 1.24x / 0.80x / **1.32x** (`n=17`) |
| Circuits / SPICE (30) | 1.64x / 1.81x / 2.04x / 1.57x / **1.71x** (`n=29`) | 1.34x / 1.32x / 1.48x / 0.95x / **1.29x** (`n=29`) |
| Power / EM / Struct (21) | 1.88x / 2.80x / 2.77x / 1.88x / **2.17x** (`n=18`) | 1.06x / 1.47x / 1.50x / 0.88x / **1.11x** (`n=18`) |
| Semiconductor TCAD (17) | 1.06x / 1.68x / 1.30x / 1.91x / **1.37x** (`n=16`) | 0.78x / 0.93x / 0.89x / 0.52x / 0.78x (`n=16`) |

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

1. **Intel MKL AMD AVX2 dispatch and Intel Xeon verification**: On AMD Ryzen 7 9800X3D (Zen 5), Intel MKL dispatches AVX2 (256-bit) kernels on this CPU (`525.2-544.6 GFLOP/s` 8T) whereas `native-lu` executes native Zen 5 AVX-512 (512-bit) kernels (`927.9-1,035.0 GFLOP/s` 8T FP64); across 102 common PASS pairs on AMD, `native-lu 8T` achieves `1.61x` geomean Total (`1.25x` median, `1.28x` summed wall time at `28.1s vs 36.1s`). To separate algorithmic behavior from MKL's AVX2 dispatch on AMD, we also benchmarked on an Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, unthrottled Intel AVX-512 FP64 at `787.4-835.1 GFLOP/s`, 45 s timeout, 10 native vs 3 MKL refactor repeats), where `native-lu 8T` is **roughly even overall with unthrottled Intel MKL PARDISO**: `native-lu` leads in Factor (**1.17x**, `62/102` wins), Refactor (**1.21x**, `62/102` wins), Analyze (`1.15x`), and geomean Total (`1.12x`, **112/116 GOLD** vs MKL **104/116 PASS** under MKL's `iparm[7]=2` IR cap), while MKL wins **56/102** matrices in Total time (`46/102` for `native-lu`, median `0.96x`, summed wall time `30.5s vs 25.6s`), Large/Hard Total (`0.92x`), single-RHS triangular solve (`0.80x`), and TCAD total time (`0.78x`).
2. **Timeouts and singular detection**: Across the 116-matrix corpus, `cage12` exceeds the timeout for both `native-lu` and MKL PARDISO 8T (60 s on AMD, 45 s on Intel; KLU, UMFPACK, `faer`, and SuperLU use a 30 s timeout on AMD). Structurally singular matrices (`bips07_3078`, `bauru5727`, `rank < n`) are rejected via exact bipartite matching, while numerically singular detection under default `small_pivot_tol = 0.0` is tolerance-based (matching standard direct solvers such as SuperLU/SciPy). On Linux Intel Xeon 8581C (`rustc 1.101.0`), severely ill-conditioned `rim` trips the tolerance-based singular check (`112/116`), whereas on Windows AMD 9800X3D (`rustc 1.100.0`) it solves to `6.82e-21` GOLD (`113/116`); MKL fails `rim` backward error on both hosts (`2.75e-10` on AMD, `1.52e-9` on Intel).
3. **Real-valued matrices only**: Complex-valued matrices (`Complex64`/`Complex128`) are not supported in `native-lu 1.0.0` (the Python drop-in handles complex right-hand sides for real matrices by splitting real and imaginary parts).
4. **Opt-in FP32-IR precision tradeoffs**: `--precision fp32` (`PrecisionMode::Fp32Ir`) is strictly opt-in. It accelerates compute-bound multifrontal refactorization (**1.16x** overall and **1.28x** on the Large/Hard subset over FP64), but adds FP64 GMRES-IR overhead during solve (`1.41x` slower solve) and yields no benefit on small or BTF-dominated matrices where FP64 is already memory- or latency-bound. Extremely ill-conditioned matrices (`cond(A) > 1e7`) may stall in FP32-IR and require default FP64.
5. **Licensing**: `native-lu` is licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).

## Licensing and Provenance

- Noncommercial use: PolyForm Noncommercial License 1.0.0 (`LICENSE`).
- Commercial use: Separate commercial licensing is available; contact Hugo Polloli.
- Provenance and literature citations: Independent from-scratch pure-Rust implementation from published literature. See `THIRD_PARTY_NOTICES.md`.
