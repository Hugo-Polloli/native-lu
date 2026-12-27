# native-lu 1.0.0

> Notice: `native-lu` is an independent project and is not affiliated with, endorsed by, or derived from Intel oneMKL PARDISO, SuiteSparse (UMFPACK, KLU, COLAMD, AMD, BTF), SuperLU, MUMPS, NVIDIA cuDSS, or `faer`. Licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).
>
> **AI-Assisted Engineering Disclosure:** No source code in `native-lu` was written by hand. Development followed a human-directed multi-agent AI engineering workflow: Hugo Polloli owned project scope, architectural decisions, acceptance criteria, referee constraints, and review, while autonomous AI coding agents implemented the Rust modules, adversarial test suites, benchmark harnesses, figure scripts, and manuscript drafts. No external solver source code was provided in prompts or workspace context, though frontier models are trained on public software corpora and this workflow is not a formal legal clean-room implementation. No independent external human audit or third-party reproduction has occurred yet.

> 1.0.0 Sealed Benchmark Summary (116-Matrix Core + 48-Matrix File-Disjoint Unseen Held-Out SuiteSparse Corpora, externally verified in Python float64; GOLD `<= 1e-12` and PASS `<= 1e-10` measure **normwise backward stability**, not forward error on severely ill-conditioned matrices such as `shyy161`/`shyy41`, e.g., `shyy161` attains `berr = 1.15e-20` despite a huge condition number and large forward error; timeouts: 60 s for all solvers on the Intel Xeon 116-matrix & 48-matrix held-out corpora, on the AMD 48-matrix held-out corpus, and for `native-lu` & MKL on the AMD 116-matrix corpus; 30 s for KLU/UMFPACK/`faer`/SuperLU on the AMD 116-matrix corpus):
> - **AMD Ryzen 7 9800X3D (8C/16T Zen 5, TRUE SEALED, `quiet_verified=true`, pinned physical 8C, `benches/results_116_v10.csv`, `benches/bench_env_v10.json`):**
>   - Default FP64 `native_lu_8t`: **113/116 GOLD** (**99.1% GOLD** on 114 structurally nonsingular matrices; median `berr = 1.52e-16`; rejects 2 genuinely structurally singular matrices `bips07_3078` and `bauru5727`; 1 timeout `cage12` where MKL also timed out).
>   - vs **Intel MKL PARDISO 8T** (`mtype = 11`, `iparm[1] = 3`, `iparm[7] = 2` IR cap vs `native-lu`'s 5 IR + GMRES-IR, `iparm[10] = 1`, `iparm[12] = 1`; **MKL dispatches AVX2 kernels on this CPU**: `525.2-544.6 GFLOP/s` 8T DGEMM vs `native-lu` Zen 5 AVX-512 `927.9-1,035.0 GFLOP/s`; 104/116 PASS, 102/116 GOLD; 102 common PASS): **2.08x geomean Total** (median **1.69x**, summed wall time **1.99x** at `18.19s vs 36.12s`; summed Solve time **3.50x** at `0.53s vs 1.87s`, with `pre2` now updated in the sealed CSV) / **1.83x Analyze / 2.11x Factor / 2.23x Refactor / 3.20x Solve** (wins `92/102` Total, `86/102` Factor, `89/102` Refactor). Large/Hard subset (`n >= 50k` or `mkl_factor >= 50 ms`, 54 matrices, 47 common): **2.12x Total / 1.71x Analyze / 2.71x Factor / 2.56x Refactor / 3.45x Solve** (`45/47` Total wins). TCAD (`n=16`): **1.94x Total / 2.17x Factor / 3.66x Solve** (`15/16` Total wins). 8T vs 1T Solve scaling: **1.50x** overall (`1.79x` Large/Hard). Note: on both AMD corpora, `native-lu` (`1T`, `8T`, `8T FP32`) ran with an equal 3-repeat refactor protocol (`--native-refactor-iters 3`) and merged the unchanged sealed baseline rows from commit `71250a9` (`696/1,044` core rows, `288/432` held-out rows; on AMD held-out, 6 KLU, 5 `faer`, and 4 UMFPACK passing rows used 1 refactor iteration).
>   - vs other baselines (common PASS): **4.92x Total / 1.75x Factor / 1.95x Refactor / 2.58x Solve** vs **NVIDIA cuDSS** (RTX 3070 8 GB, 105/116 PASS, `102/102` Total wins; Large/Hard `n=47`: **4.06x Total / 1.47x Factor / 1.61x Refactor / 1.39x Solve**, `47/47` Total wins); **3.06x Total / 9.92x Factor / 14.46x Refactor / 7.23x Solve** vs **UMFPACK 1T** (105/116 PASS); **2.26x Total / 8.44x Factor / 12.56x Refactor / 2.24x Solve** vs **KLU 1T** (81/116 PASS, 70 GOLD; on Circuits Total, `native_lu_8t` vs KLU is `1.15x` geomean with `8/24` wins and `0.78x` median, `1.53x` Solve; `0.95x` geomean with `3/9` wins on held-out circuits); **4.89x Total / 17.81x Factor / 21.20x Refactor** vs **`faer 0.24.4` 8T** (97/116 PASS); **4.35x Total / 22.20x Factor** vs **SciPy/SuperLU 1T** (96/116 PASS).
>   - Opt-in FP32 factorization + FP64 GMRES-IR (`--precision fp32`, `native_lu_8t_fp32`, MXCSR FTZ/DAZ enabled during `f32` fill-in, **113/116 GOLD** including `pre2` via clean FP64 fallback, median `berr = 7.32e-16`; actual precision recorded per matrix: `67` `fp32`, `46` `fp64_fallback`): **1.26x faster Refactor** overall (`n=113`), **1.24x faster Refactor** on Large/Hard (`n=53`), and **1.47x faster Refactor** on the true-`fp32` subset (`n=67`) than default FP64, using AVX-512 `48x8` SGEMM (`2,136.4-2,301.5 GFLOP/s` 8T) and parallel `SolveSchedule` FP32 solves.
> - **Unseen Held-Out 48-Matrix SuiteSparse Unsymmetric Corpus (file-disjoint by name and hash from the 116-matrix corpus; 8 matrices share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.99x` AMD / `1.31x` Intel; equal 60 s timeout across all 9 solvers, with 3 timed refactors on `native-lu`/MKL and 1 refactor on 6 KLU, 5 `faer`, and 4 UMFPACK passing rows, AMD 9800X3D, `quiet_verified=true`, `benches/results_heldout_v10.csv`, `benches/bench_env_heldout_v10.json`):**
>   - `native_lu_8t` (FP64) and `native_lu_8t_fp32` (`27` `fp32`, `19` `fp64_fallback`; `19/23` Large/Hard true `fp32`) both achieve **46/46 (100%) GOLD** on all 46 nonsingular unseen matrices (`med berr = 1.39e-16` FP64, `3.39e-16` FP32-IR; 0 timeouts; both cleanly reject the 2 genuinely singular Brazilian power matrices `bips07_1998` [numerically singular] and `bips07_2476` [structurally singular] that KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10` also reject).
>   - vs **Intel MKL PARDISO 8T (`iparm[23]=0`, 44/48 PASS, 43 GOLD; `n=42` common)**: **1.92x Total** (`38/42` wins, median `1.82x`, summed `1.29x` at `10.83s vs 13.96s`) / **1.81x Analyze / 1.64x Factor / 1.86x Refactor / 3.11x Solve** (Large/Hard `n=21`: **1.63x Total / 1.95x Factor / 2.21x Refactor / 2.52x Solve**, `18/21` wins; wins all 6 domains including TCAD `1.32x` Total / `1.39x` Factor).
>   - vs **Intel MKL PARDISO 8T two-level parallel (`iparm[23]=10`, 38/48 PASS, 10 `pardiso_error_-15` failures; `n=38` common)**: **1.91x Total** (`35/38` wins) / **1.80x Analyze / 1.36x Factor / 1.37x Refactor / 2.97x Solve** (Large/Hard `n=21`: **1.49x Total / 1.46x Factor / 1.62x Refactor / 2.74x Solve**, `18/21` wins).
>   - vs other baselines (equal 60 s timeout): **2.41x Total / 7.36x Factor / 10.65x Refactor** vs **KLU 1T** (`37/48` PASS; Large/Hard `5.03x` Total); **3.19x Total / 7.46x Factor / 10.23x Refactor / 5.35x Solve** vs **UMFPACK 1T** (`44/48` PASS); **3.45x Total / 8.81x Factor / 9.50x Refactor** vs **`faer 0.24.4` 8T** (`41/48` PASS); **5.14x Total / 21.50x Factor** vs **SciPy/SuperLU 1T** (`39/48` PASS).
> - **Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, Ubuntu 24.04 LTS, AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at `644.5-669.4 GFLOP/s` median / `726.8 GFLOP/s` peak 8T DGEMM, equal 60 s timeout / 3v3 refactor protocol across all 5 solvers, `benches/intel_xeon_8581c/`, measured on commit `71250a9` -- Intel Xeon re-verification pending on the new commit):**
>   - **116-matrix core corpus (`lu_116_intel.csv`):** `native_lu_8t` **113/116 GOLD** (**99.1% GOLD** on 114 nonsingular matrices, `med berr = 1.63e-16`) vs Intel MKL PARDISO 8T (AVX-512) **104/116 PASS (102/116 GOLD)** (`iparm[23]=0`) and **91/116 PASS** (`iparm[23]=10`, 24 `pardiso_error_-15` failures). Across 102 common PASS vs `mkl_pardiso_8t`, `native_lu_8t` leads every phase in geomean: **1.26x Total** (median **1.07x**, **61/102** wins, summed wall time `28.07s vs 25.19s` = `0.90x`; summed Solve time `0.90x` at `1.28s vs 1.15s` due to the `pre2` outlier, which predates the `1e-6` pivot-floor fix) / **1.31x Analyze / 1.14x Factor / 1.16x Refactor / 1.28x Solve** (`77/102` wins); Large/Hard (`n=44`): `0.99x` Total (`21/44` wins, `1.08x` Factor, `1.08x` Refactor, **1.26x Solve**). vs MKL `iparm[23]=10` (`n=91`): **1.28x Total** (`50/91` wins, median `1.07x`, summed `21.90s vs 20.52s`) / **1.30x Analyze / 0.93x Factor / 0.91x Refactor / 1.61x Solve** (`84/91` wins). Opt-in `native_lu_8t_fp32` (`112/116` GOLD): **1.38x Refactor** vs MKL `iparm[23]=0`.
>   - **48-matrix unseen held-out corpus (`lu_heldout48_intel.csv`, file-disjoint):** `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD** (`med berr = 1.46e-16` FP64, `2.50e-16` FP32-IR, 0 timeouts) vs MKL `iparm[23]=0` **45/48 PASS (42 GOLD)** and MKL `iparm[23]=10` **38/48 PASS**. vs `mkl_pardiso_8t` (`n=43` common): **1.32x Total** (median **1.07x**, **25/43** wins, summed `15.64s vs 14.73s` = `0.94x`) / **1.42x Analyze / 1.03x Factor / 1.03x Refactor / 1.19x Solve** (`31/43` wins; Large/Hard `n=19`: **1.07x Total / 1.06x Analyze / 1.20x Factor / 1.20x Refactor / 1.24x Solve**; wins 5 of 6 domains). vs MKL `iparm[23]=10` (`n=38` common): **1.32x Total** (`23/38` wins, median `1.04x`, summed `15.52s vs 15.00s` = `0.97x`) / **1.44x Analyze / 0.76x Factor / 0.74x Refactor / 1.53x Solve** (`33/38` wins; Large/Hard `n=19`: **1.07x Total / 1.69x Solve**).
> - **Verification & Red-Team (`audit_v10/REDTEAM_REPORT.md`):** 145 passing release tests on a fresh clone (119 unit + 20 integration + 6 adversarial red-team gates; 5 ignored: 3 microbenchmarks + 2 SuiteSparse `.mtx` suites requiring downloaded matrices), 60/60 4-interface singular rejection audit (Rust/CLI/C-ABI/Python), 3,200 concurrent 16-thread C-ABI lifecycles (0 panics, 0 leaks), 3-ISA verified (`x86-64` 0 VEX/EVEX assembly leaks, `x86-64-v3`, `native`), 0 compiler warnings, 0 external crate dependencies.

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

All numbers below are programmatically verified from `benches/results_116_v10.csv` (`run_tag = v10_post_crush`, `benches/bench_env_v10.json` with `quiet_verified = true`, `pinned_physical_8c = true`), `benches/results_heldout_v10.csv` (`run_tag = v10_heldout_48`, `benches/bench_env_heldout_v10.json`), `benches/mkl_dgemm_amd_cap.json`, and `benches/intel_xeon_8581c/{lu_116_intel.csv, lu_heldout48_intel.csv, mkl_dgemm_intel.json}`. Speedup is `baseline_ms / native_lu_8t_ms` (`> 1.00x` means default FP64 `native_lu_8t` is faster). Full breakdowns live in `BENCHMARK_REPORT.md` and `paper/main.pdf`.

#### Dense GEMM Roofline and Intel MKL AMD AVX2 Dispatch (`benches/mkl_dgemm_amd_cap.json` & `mkl_dgemm_intel.json`)

| Kernel / Platform | Threads | `1024x1024x256` Best (GF/s) | `2048x2048x512` Best (GF/s) | `2048x2048x2048` Best (GF/s) |
|---|---:|---:|---:|---:|
| `native-lu` `dgemm_sub` FP64 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 143.2 / **1,035.0** | 134.9 / **1,031.2** | 132.4 / **927.9** |
| `native-lu` `sgemm_sub` FP32 (AMD 9800X3D, Zen 5 AVX-512) | 1 / 8 | 295.2 / **2,136.4** | 300.9 / **2,301.5** | 293.1 / **2,202.5** |
| Intel MKL 2026.3 `cblas_dgemm` (AMD 9800X3D, **AVX2 dispatch**) | 1 / 8 | 75.9 / 544.6 | 77.6 / 532.2 | 77.0 / 525.2 |
| Intel MKL 2026.3 `cblas_dgemm` (Intel Xeon 8581C, **AVX-512**) | 1 / 8 | 110.9 / 316.2 | 109.3 / 726.8 | 103.7 / 653.8 |

#### 116-Matrix Sealed SuiteSparse Corpus: AMD Ryzen 7 9800X3D (9 Solvers)

Default FP64 (`native_lu_8t`, `native_lu_1t`) and opt-in FP32-IR (`native_lu_8t_fp32`, `--precision fp32`) are reported separately. Intel MKL PARDISO 8T ratios on AMD reflect native Zen 5 AVX-512 vs MKL AVX2 dispatch.

| Solver (Mode) | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) | `native_lu_8t` Speedup (Ana / Fac / Ref / Slv / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `native_lu_8t` (FP64, default) | **113/116** | **113/116** | `1.52e-16` | 33.94 | 9.57 | 6.44 | 1.47 | 48.05 | reference (99.1% GOLD on 114 nonsingular) |
| `native_lu_1t` (FP64) | **113/116** | **113/116** | `1.63e-16` | 49.84 | 21.44 | 14.81 | 2.20 | 79.34 | 1.47x / 2.24x / 2.30x / **1.50x** / 1.65x (`n=113`) |
| `native_lu_8t_fp32` (FP32-IR, opt-in) | **113/116** | **113/116** | `7.32e-16` | 33.66 | 12.49 | 5.12 | 2.32 | 52.12 | 0.99x / 1.30x / **0.79x** / 1.58x / 1.08x (`n=113`; `67` `fp32` + `46` `fp64_fallback`; FP32 1.26x faster Ref) |
| `mkl_pardiso_8t` (AVX2 on AMD) | 104/116 | 102/116 | `9.15e-17` | 55.96 | 18.67 | 13.28 | 4.41 | 90.29 | **1.83x / 2.11x / 2.23x / 3.20x / 2.08x** (`n=102`) |
| `klu` (1T) | 81/116 | 70/116 | `6.56e-16` | 6.86 | 36.48 | 33.44 | 1.81 | 55.07 | 0.37x / **8.44x / 12.56x / 2.24x / 2.26x** (`n=81`; Circuits Tot `1.15x` GM, `8/24` wins, `0.78x` med) |
| `umfpack` (1T) | 105/116 | 105/116 | `8.97e-17` | 21.27 | 78.40 | 75.97 | 8.99 | 123.24 | 0.73x / **9.92x / 14.46x / 7.23x / 3.06x** (`n=105`) |
| `faer_8t` (0.24.4) | 97/116 | 97/116 | `1.03e-16` | 28.61 | 115.45 | 90.14 | 2.41 | 166.08 | 1.15x / **17.81x / 21.20x / 2.28x / 4.89x** (`n=97`) |
| `scipy_superlu` (1T) | 96/116 | 96/116 | `1.27e-16` | - | 139.50 | - | 2.82 | 143.78 | - / **22.20x** / - / **2.75x / 4.35x** (`n=96`) |
| `cudss` (RTX 3070) | 105/116 | 105/116 | `8.73e-17` | 191.11 | 16.94 | 12.72 | 3.84 | 230.09 | **5.99x / 1.75x / 1.95x / 2.58x / 4.92x** (`n=102`) |

#### Unseen Held-Out 48-Matrix SuiteSparse Corpus (File-Disjoint by Name & Hash, Equal 60 s Timeout, AMD 9800X3D)

All 48 matrices in `benches/manifest_heldout_unsym.json` are file-disjoint by name and file hash from the 116-matrix corpus (`benches/results_heldout_v10.csv`, `quiet_verified = true`; 8 share a sparsity pattern with a core matrix and 42 share a name family, and excluding those 8 leaves Total at `1.99x` AMD / `1.31x` Intel; 3 timed refactors on `native-lu`/MKL, while 6 KLU, 5 `faer`, and 4 UMFPACK passing rows used 1 refactor iteration). Two Brazilian power matrices (`bips07_1998` [numerically singular], `bips07_2476` [structurally singular]) are genuinely singular and rejected by `native-lu`, KLU, UMFPACK, `faer`, SuperLU, and MKL `iparm[23]=10`. On all 46 nonsingular matrices, `native_lu_8t` and `native_lu_8t_fp32` both achieve **46/46 (100%) GOLD**.

| Solver (Mode) | PASS | GOLD (`<=1e-12`) | Med `berr` | GM Ana (ms) | GM Fac (ms) | GM Ref (ms) | GM Slv (ms) | GM Tot (ms) | `native_lu_8t` Speedup (Ana / Fac / Ref / Slv / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `native_lu_8t` (FP64, default) | **46/48** | **46/48** | `1.39e-16` | 29.49 | 11.72 | 8.46 | 1.58 | 46.52 | reference (100% GOLD on 46 nonsingular) |
| `native_lu_1t` (FP64) | **46/48** | **46/48** | `1.36e-16` | 39.36 | 23.94 | 17.16 | 2.16 | 72.72 | 1.33x / 2.04x / 2.03x / **1.37x** / 1.56x (`n=46`) |
| `native_lu_8t_fp32` (FP32-IR, opt-in) | **46/48** | **46/48** | `3.39e-16` | 28.81 | 12.98 | 6.71 | 2.66 | 49.33 | 0.98x / 1.11x / **0.79x** / 1.68x / 1.06x (`n=46`; `27` `fp32` + `19` `fp64_fallback`; FP32 1.26x faster Ref) |
| `mkl_pardiso_8t` (`iparm[23]=0`, AVX2) | 44/48 | 43/48 | `7.19e-17` | 47.64 | 17.03 | 13.79 | 4.49 | 80.16 | **1.81x / 1.64x / 1.86x / 3.11x / 1.92x** (`n=42`, `38/42` wins) |
| `mkl_pardiso_8t_ip24_10` (`iparm[23]=10`) | 38/48 | 38/48 | `7.13e-17` | 53.65 | 18.28 | 13.19 | 5.08 | 93.84 | **1.80x / 1.36x / 1.37x / 2.97x / 1.91x** (`n=38`, `35/38` wins) |
| `klu` (1T) | 37/48 | 34/48 | `5.43e-16` | 5.51 | 41.12 | 40.54 | 1.53 | 60.46 | 0.31x / **7.36x / 10.65x / 1.69x / 2.41x** (`n=37`) |
| `umfpack` (1T) | 44/48 | 44/48 | `8.84e-17` | 22.96 | 78.25 | 76.81 | 7.75 | 133.98 | 0.85x / **7.46x / 10.23x / 5.35x / 3.19x** (`n=44`) |
| `faer_8t` (0.24.4) | 41/48 | 41/48 | `1.35e-16` | 25.63 | 90.53 | 70.86 | 1.99 | 134.19 | 1.03x / **8.81x / 9.50x / 1.45x / 3.45x** (`n=41`) |
| `scipy_superlu` (1T) | 39/48 | 39/48 | `1.18e-16` | - | 138.84 | - | 2.41 | 142.77 | - / **21.50x** / - / **2.41x / 5.14x** (`n=39`) |

#### Cross-Platform Head-to-Head vs Intel MKL PARDISO 8T (AMD 9800X3D vs Intel Xeon 8581C AVX-512)

Intel Xeon 8581C rows below were sealed on commit `71250a9`; Intel Xeon re-verification is pending on the new commit.

| Platform & MKL Dispatch | Subset | `native_lu_8t` GOLD | MKL PASS (GOLD) | Pairs | Analyze | Factor | Refactor | Solve | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD) | All 116 (sealed) | 113/116 | 104/116 (102) | 102 | **1.83x** | **2.11x** | **2.23x** | **3.20x** | **2.08x** |
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD) | Large/Hard (`n=54`) | 53/54 | 47/54 (47) | 47 | **1.71x** | **2.71x** | **2.56x** | **3.45x** | **2.12x** |
| AMD Ryzen 7 9800X3D (MKL AVX2 on AMD) | Unseen Held-Out 48 | 46/48 | 44/48 (43) | 42 | **1.81x** | **1.64x** | **1.86x** | **3.11x** | **1.92x** |
| **Intel Xeon 8581C (MKL AVX-512, `71250a9`)** | **All 116 (equal 3v3, 60 s)** | **113/116** | 104/116 (102) | 102 | **1.31x** | **1.14x** | **1.16x** | **1.28x** | **1.26x** (`61/102`, med `1.07x`) |
| **Intel Xeon 8581C (MKL AVX-512, `71250a9`)** | **Large/Hard (`n=51`)** | **50/51** | 44/51 (44) | 44 | 0.98x | **1.08x** | **1.08x** | **1.26x** | 0.99x (`21/44`) |
| **Intel Xeon 8581C (MKL AVX-512, `71250a9`)** | **Unseen Held-Out 48** | **46/48** | 45/48 (42) | 43 | **1.42x** | **1.03x** | **1.03x** | **1.19x** | **1.32x** (`25/43`, med `1.07x`) |
| **Intel Xeon 8581C (MKL AVX-512, `71250a9`)** | **Held-Out Large/Hard (`n=21`)** | **21/21** | 19/21 (19) | 19 | **1.06x** | **1.20x** | **1.20x** | **1.24x** | **1.07x** (`9/19`) |

#### Domain 5-Phase Speedups (`native_lu_8t` FP64 vs `mkl_pardiso_8t`)

| Domain (Matrices) | AMD 9800X3D 116-Matrix (Ana / Fac / Ref / Slv / Tot) | Intel Xeon 8581C 116-Matrix (`71250a9`, Ana / Fac / Ref / Slv / Tot) |
|---|---|---|
| CFD (26) | 1.35x / 1.43x / 1.96x / 2.21x / **1.45x** (`n=22`) | 1.16x / 1.06x / 1.03x / 1.17x / **1.13x** (`n=22`, `11/22`) |
| Chemical Process (22) | 2.03x / 2.47x / 2.24x / 3.60x / **2.41x** (`n=17`) | 1.77x / 1.14x / 1.20x / 1.15x / **1.62x** (`n=17`, `12/17`) |
| Circuits / SPICE (30) | 2.09x / 1.92x / 2.08x / 3.47x / **2.18x** (`n=29`) | 1.56x / 1.18x / 1.29x / 1.49x / **1.46x** (`n=29`, `22/29`) |
| Power / EM / Struct (21) | 2.37x / 3.31x / 3.60x / 3.48x / **2.77x** (`n=18`) | 1.16x / 1.47x / 1.47x / 1.47x / **1.23x** (`n=18`, `10/18`) |
| Semiconductor TCAD (17) | 1.46x / 2.17x / 1.74x / 3.66x / **1.94x** (`n=16`) | 0.93x / 0.89x / 0.82x / 1.04x / 0.90x (`n=16`, `6/16`) |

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

1. **Intel MKL AMD AVX2 dispatch, Intel Xeon verification, and session/determinism disclosures**: On AMD Ryzen 7 9800X3D (Zen 5), Intel MKL dispatches AVX2 (256-bit) kernels on this CPU (`525.2-544.6 GFLOP/s` 8T) whereas `native-lu` executes native Zen 5 AVX-512 (512-bit) kernels (`927.9-1,035.0 GFLOP/s` 8T FP64); across 102 common PASS pairs on the 116-matrix AMD corpus, `native-lu 8T` achieves `2.08x` geomean Total (`1.69x` median, `1.99x` summed wall time at `18.19s vs 36.12s`, summed Solve `3.50x` at `0.53s vs 1.87s`; `native-lu` ran with an equal 3-repeat refactor protocol and merged the unchanged sealed baseline rows from commit `71250a9`), and `1.92x` geomean Total (`1.82x` median, `3.11x` Solve) across 42 common PASS pairs on the 48-matrix file-disjoint unseen held-out corpus (`1.91x` vs MKL `iparm[23]=10`; 6 KLU, 5 `faer`, and 4 UMFPACK passing rows used 1 refactor iteration). On Intel Xeon Platinum 8581C (5th Gen Emerald Rapids, 8C/16T, AVX-512 DGEMM dispatch verified via `MKL_VERBOSE=1` at `644.5-669.4` median / `726.8 GFLOP/s` peak 8T DGEMM, equal 60 s timeout / 3v3 refactor protocol across all 5 solvers, measured on commit `71250a9`; Intel Xeon re-verification is pending on the new commit), `native-lu 8T` achieved `113/116` GOLD and led MKL `iparm[23]=0` in every phase on core 116 (`1.26x` Total, `1.07x` median, `61/102` wins, `1.28x` Solve, summed Total `0.90x`, summed Solve `0.90x` due to `pre2`, Large/Hard `0.99x` Total / `1.26x` Solve) and on held-out 48 (`46/46` GOLD, `1.32x` Total, `1.07x` median, `25/43` wins, Large/Hard `1.07x` Total). Single-threaded (`num_threads = 1`) execution is bit-identical across runs; multi-threaded (`num_threads > 1`) execution exhibits normal floating-point rounding-level non-determinism in parallel reductions while maintaining GOLD normwise backward stability (`<= 1e-12`).
2. **Timeouts, singular detection, IR floor, and subnormals**: Across the 116-matrix corpus, `cage12` exceeds the 60 s timeout for both `native-lu` and MKL PARDISO 8T on both AMD and Intel (KLU, UMFPACK, `faer`, and SuperLU use a 30 s timeout on the 116-matrix AMD corpus and an equal 60 s timeout on the 48-matrix unseen corpus). Structurally singular matrices (`bips07_3078`, `bauru5727`, `bips07_2476`, `rank < n`) are rejected via exact bipartite matching, while numerically singular matrices (`bips07_1998` and rank-deficient matrices) are rejected under default `small_pivot_tol = 0.0` using a `2.8e-15 * scale_ref` strict machine-noise floor (lowered from `4e-15` after `rim`'s legitimate pressure-mode pivot landed at `~3.9e-15` on Linux Intel Xeon, while still rejecting all 60/60 singular checks across Rust/CLI/C-ABI/Python and `--scaling none`). Subnormal entries (`< f64::MIN_POSITIVE`, e.g., a 1x1 subnormal scalar `[1e-310]`) fall below the normal-range matching/pivot floor and are rejected as singular under default settings. Iterative refinement targets `ir_tol = 1e-12` (normwise backward error) and returns `LuError::NumericalBreakdown` only if refinement fails to reach the `1e-4` failure floor. Note that `GOLD <= 1e-12` measures normwise backward stability, not forward error on severely ill-conditioned matrices (`shyy161`/`shyy41`, where `shyy161` attains `berr = 1.15e-20` with a huge condition number and large forward error).
3. **Real-valued matrices only**: Complex-valued matrices (`Complex64`/`Complex128`) are not supported in `native-lu 1.0.0` (the Python drop-in handles complex right-hand sides for real matrices by splitting real and imaginary parts).
4. **Opt-in FP32-IR precision tradeoffs**: `--precision fp32` (`PrecisionMode::Fp32Ir`, using scoped MXCSR FTZ/DAZ during `f32` factorization) is strictly opt-in and records actual precision (`fp32` vs `fp64_fallback`) in `LuStats::precision_used` and CLI JSON (`"precision_used"`). When FP32 factorization hits a numerical/memory guard, the handle falls back cleanly to FP64 and remembers the fallback so subsequent `refactor_values` calls skip retrying FP32. It accelerates compute-bound multifrontal refactorization (**1.26x** overall / **1.47x** on true-`fp32` matrices on the 116-matrix corpus, and **1.26x** overall / **1.38x** Large/Hard / **1.45x** true-`fp32` on the 48-matrix unseen corpus over FP64), but adds FP64 GMRES-IR overhead during solve and yields no benefit on small or BTF-dominated matrices where FP64 is already memory- or latency-bound. Extremely ill-conditioned matrices (`cond(A) > 1e7`) may stall in FP32-IR and fall back to default FP64.
5. **Licensing**: `native-lu` is licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).

## Licensing and Provenance

- Noncommercial use: PolyForm Noncommercial License 1.0.0 (`LICENSE`).
- Commercial use: Separate commercial licensing is available; contact Hugo Polloli.
- Provenance and literature citations: Independent from-scratch pure-Rust implementation from published literature. See `THIRD_PARTY_NOTICES.md`.
