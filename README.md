# Native LU

Native LU is a Rust solver for real and complex unsymmetric sparse systems that can reuse the analysis when only the matrix values change. At runtime it selects native AVX-512 or AVX2 kernels on x86-64 CPUs and NEON kernels on ARM64 CPUs (with a scalar fallback), with no dependency on Intel MKL or external BLAS.

[Rust](#rust) · [C](#c) · [Python](#try-it-in-python) · [Julia](adapters/julia/NativeLU.jl) · [Matrix Market CLI](#benchmark-cli) · [PolyForm Noncommercial 1.0.0](LICENSE)

## Try it in Python

Build a self-contained wheel (bundling the portable `x86-64` or `aarch64`/`arm64` Rust library with runtime AVX2/AVX-512/NEON dispatch; `.github/workflows/wheels.yml` builds `win_amd64`, `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, and `macosx_11_0_arm64`) and install it with `pip`:

```bash
python scripts/build_wheel.py --out-dir dist
pip install dist/native_lu-1.3.0a2-py3-none-*.whl
```

Or run directly from a source checkout after `cargo build --release --offline` (`cd python` and start Python).

```python
from native_lu import splu
from scipy.sparse import csc_matrix

A = csc_matrix([[3., 1.], [2., 4.]])
with splu(A) as lu:
    print(lu.solve([5., 10.]))  # [1. 2.]
```

For another right-hand side, call `lu.solve(b)` again inside the block. If the values change but the CSC pattern stays fixed, call `lu.refactor(A.data * 2.0)` before solving the doubled system. See [examples/refactor.py](examples/refactor.py) and [examples/refactor.rs](examples/refactor.rs).

### Changing-Values Python Refactor Benchmark (10 Solves)

`benches/bench_python_refactor.py` measures 10 changing-value solves end-to-end in Python (including array updates, CSC handling, factorization/refactorization, and solve, `OPENBLAS=MKL=OMP=1`) on 4 generated 2D convection-diffusion Jacobians (`n = 2,500..90,000`) and the 22 SuiteSparse chemical-process matrices (`chem_22`):

| Platform | Workload | `native_lu_refactor_8t` vs `scipy_splu_rebuild` (`G` / `W`, Wins) | `native_lu_refactor_8t` vs `native_lu_rebuild_8t` (`G` / `W`, Wins) |
|---|---|---:|---:|
| AMD Ryzen 7 9800X3D (Windows) | Generated Jacobian (4) | [6.92x / 9.52x](benches/results_python_refactor.csv) (`0.34s vs 3.23s`, 4/4) | 4.20x / 4.28x (4/4) |
| AMD Ryzen 7 9800X3D (Windows) | Chemical Process (`chem_22`) | [5.83x / 12.77x](benches/results_python_refactor.csv) (`11.07s vs 141.28s`, 20/20; SciPy 2 TO) | 3.76x / 2.78x (22/22) |
| AMD EPYC 9B45 Turin (Linux) | Generated Jacobian (4) | [8.41x / 12.05x](benches/amd_epyc_turin/results_python_refactor_epyc.csv) (`0.25s vs 3.07s`, 4/4) | 4.18x / 4.65x (4/4) |
| AMD EPYC 9B45 Turin (Linux) | Chemical Process (`chem_22`) | [7.32x / 17.67x](benches/amd_epyc_turin/results_python_refactor_epyc.csv) (`7.80s vs 137.85s`, 20/20; SciPy 2 TO) | 4.17x / 2.84x (22/22) |

On cold single-thread rebuilds (`native_lu_rebuild_1t`), SciPy SuperLU is faster on some medium sparse matrices (for example `bayer01` `705 ms` vs `1190 ms` on Ryzen), while reusing the symbolic analysis with `lu.refactor` beats SciPy on every matrix SciPy completed across both sets (SciPy timed out on 2/22 `chem_22` matrices; `386 ms` 1T / `356 ms` 8T on `bayer01`).

## Earlier real measurements against Intel oneMKL PARDISO

Cold time includes analysis, factorization and one solve in FP64 (`A + F + S`); reuse `T10` is 10 total solves (`A + F + S + 9 * (R + S)`). Each cell gives **geometric mean / summed time ratio (`G` / `W`)** on matrices both solvers passed (`mkl / native_lu`, above `1.00x` favors Native LU).

| SuiteSparse set | AMD Ryzen 7 9800X3D (1.0.0) | AMD EPYC 9B45 Turin (1.1.0, 8T) | Intel Xeon Platinum 8581C (1.1.0, 8T) |
|---|---:|---:|---:|
| Core 116 (Cold) | [1.29x / 1.05x](benches/results_116_v10.csv) · 102 pairs | [1.53x / 1.30x](benches/amd_epyc_turin/lu_116_epyc.csv) · 103 pairs | [1.32x / 1.10x](benches/intel_xeon_8581c/lu_116_intel.csv) · 102 pairs |
| Core 116 (`T10`) | - | [1.71x / 1.53x](benches/amd_epyc_turin/lu_116_epyc.csv) · 97/103 wins | [1.33x / 1.20x](benches/intel_xeon_8581c/lu_116_intel.csv) · 80/102 wins |
| Validation 48 (Cold) | [1.56x / 1.26x](benches/results_heldout_v10.csv) · 42 pairs | [1.59x / 1.39x](benches/amd_epyc_turin/lu_heldout48_epyc.csv) · 42 pairs | [1.36x / 1.16x](benches/intel_xeon_8581c/lu_heldout48_intel.csv) · 43 pairs |
| Validation 48 (`T10`) | - | [1.61x / 1.50x](benches/amd_epyc_turin/lu_heldout48_epyc.csv) · 40/42 wins | [1.29x / 1.19x](benches/intel_xeon_8581c/lu_heldout48_intel.csv) · 31/43 wins |

On Intel Xeon 8581C (`MKL_VERBOSE=1` verified AVX-512 DGEMM), Native LU `1.1.0` leads MKL `iparm[23]=0` on both geometric mean and summed wall time across Core 116 Cold (`1.32x / 1.10x`, `20.70 s` vs `22.79 s`, `68/102` wins), Core 116 `T10` (`1.33x / 1.20x`, `87.75 s` vs `105.23 s`, `80/102` wins), Validation 48 Cold (`1.36x / 1.16x`, `12.42 s` vs `14.36 s`, `30/43` wins), and Validation 48 `T10` (`1.29x / 1.19x`, `71.78 s` vs `85.27 s`, `31/43` wins). Against MKL's two-level parallel setting (`iparm[23]=10`), Xeon Core measured `1.36x / 1.14x` Cold (`1.32x / 1.27x` `T10`) on 91 pairs and Validation measured `1.41x / 1.20x` Cold (`1.25x / 1.28x` `T10`) on 38 pairs (note: on `torso3`, `mkl_pardiso_8t_ip24_10` ran 1 refactor iteration on both Xeon and EPYC held-out CSVs; default `iparm[23]=0` has 0 exceptions). On AMD Ryzen 9800X3D and AMD EPYC 9B45 Turin, MKL dispatches non-AVX-512 kernels while Native LU uses native Zen 5 AVX-512.

On all three CPUs Native LU reached GOLD (`<= 1e-12` normwise backward error) on 113/116 Core matrices and 46/46 nonsingular Validation matrices. It rejected two singular matrices in each set and timed out on Core's `cage12` at 60 s.

[Benchmark protocol](BENCHMARK_REPORT.md) · [AMD EPYC Turin (`1.1.0`)](benches/amd_epyc_turin/EPYC_SUMMARY.md) · [Intel Xeon (`1.1.0`)](benches/intel_xeon_8581c/INTEL_SUMMARY.md) · [GCP Axion ARM64 (`1.2.0`)](benches/arm64_axion_c4a/AXION_SUMMARY.md) · [Verification](audit_v10/REDTEAM_REPORT.md) · [Paper (PDF)](paper/main.pdf) · [Provenance](THIRD_PARTY_NOTICES.md)

## Complex systems in 1.3.0-alpha.2

Rust uses `Complex64 { re: f64, im: f64 }`, `ComplexCscMatrix` and `ComplexLuSolver`. Python promotes complex64 matrices to complex128. `lu.solve(b, trans="T")` solves with the transpose and `trans="H"` uses the adjoint. Real factors still solve a complex RHS in two real solves. See [Rust](examples/complex_refactor.rs) and [Python](examples/complex_refactor.py) frequency sweeps.

The C functions in [native_lu.h](include/native_lu.h) use `native_lu_z_*`, a distinct handle, and interleaved pairs of doubles. Refactor reuses the symbolic plan and recomputes numerical pivots. A failed in-place numerical refactor requires a successful factor or refactor before solving again.

The benchmark CLI detects complex coordinate headers, including symmetric, Hermitian and skew-symmetric storage. For these inputs `--rhs` and `--dump-x` use little-endian pairs of doubles in real, imaginary order. The default generated solution uses the real benchmark signal at i for the real part and at i + 0.5 for the imaginary part. The earlier release benchmarks cover real systems.

Use `precision="fp32"` to request a mixed factorization in Python. Complex multifrontal panels and their updates use complex64, or real float32 on exactly real subtrees. Solves convert coefficients to double precision as they read them. The original complex128 matrix remains available for iterative refinement. A small or unsafe pivot, an unsupported plan or insufficient refinement can lead to full double precision. Check `lu.stats["precision_used"]` after the solve on a SciPy-compatible factor. The C functions `native_lu_factor_precision` and `native_lu_z_factor_precision` expose the same state.

Python serializes operations on one solver instance, including `close()` and refactor. Use separate solver instances for concurrent work. Native handles cannot be copied.

For multiple right-hand sides, pass an array of shape `(n, k)`. The solver groups columns for normal, transpose and adjoint solves and checks convergence separately for each column. It can reuse a real subtree, a transpose-symmetric factor or a Hermitian subtree after checking the current values. [Design and numerical guards](DESIGN.md#analysis-and-factorization-in-130-alpha2) describe those checks and the general LU retry.

Real Auto analysis can skip explicitly stored zeros on large sparse inputs. The caller still passes the original CSC value array. Activating any omitted entry rebuilds the plan on the complete pattern before the solver accepts new factors.

### Paired alpha measurements at `fd8049d`

The [eight-core measurements](benches/complex_suitesparse/RESULTS_ALPHA.md) compare oneMKL 2026.3 PARDISO, SciPy SuperLU, the baseline `a0e182e` and the alpha in the same session on each CPU. They precede changes to AVX2 kernels, bindings, [rowwise refinement](DESIGN.md#refining-small-equations), mixed factor storage, numerical rank checks and circuit ordering. Each cold solve includes analysis, factorization and one right-hand side. Every warmup and timed solution must have normwise backward error at most `1e-10`. G is the geometric mean of reference / alpha time ratios and W is the ratio of summed medians on common passes. Higher than one favors the alpha.

| CPU | Set | Alpha passed | PARDISO / alpha, G / W | Alpha wins / pairs | SuperLU / alpha, G / W | Alpha wins / pairs |
|---|---|---:|---:|---:|---:|---:|
| Xeon 8581C | Complex | 22/23 | 1.540 / 1.811 | 19/20 | 4.823 / 16.396 | 13/14 |
| EPYC 9B45 | Complex | 22/23 | 1.913 / 2.662 | 19/20 | 5.232 / 18.005 | 13/14 |
| Xeon 8581C | Real | 25/25 | 1.511 / 1.712 | 21/25 | 9.281 / 20.122 | 15/16 |
| EPYC 9B45 | Real | 25/25 | 1.887 / 2.140 | 23/25 | 10.944 / 25.574 | 18/18 |

PARDISO used the general complex type `mtype=13` and real type `mtype=11`. The real set includes five controls and 20 targeted challenges. Several matrices guided development. Native LU rejected the structurally singular `dwg961a`. PARDISO's residual pass there is excluded from paired times. Two further complex systems missed the PARDISO error threshold, and eight timed out with SuperLU. SuperLU also timed out on nine real matrices on Xeon and seven on EPYC. A small normwise error does not imply a small error in every equation. See the [accuracy checks and exclusions](benches/complex_suitesparse/RESULTS_ALPHA.md#accuracy-and-rank).

Native LU reported AVX-512 on both hosts. The oneMKL smoke test identified an AVX-512 path on Xeon and reported only `Intel(R) Architecture processors` on EPYC. This dispatch difference can affect the comparison. The smoke test does not identify every kernel inside PARDISO.

On the nine complex value updates, PARDISO / alpha refactor G was 1.223 on Xeon and 2.373 on EPYC. For eight right-hand sides after refactor it was 2.989 and 4.046 with two PARDISO refinement steps, or 0.946 and 1.199 with PARDISO refinement disabled. The alpha checked its residual and took zero correction steps on these batches. At `fd8049d`, mixed precision took longer overall for cold solves. Alpha.2 stores mixed factors in FP32 and widens them during solves. The server comparison for this layout is pending. KLU was faster at one-thread analysis on most of the smaller circuits. The [full tables](benches/complex_suitesparse/RESULTS_ALPHA.md) include PARDISO without refinement, actual precision, matched version comparisons, individual matrices and all timeouts.

### Local alpha.2 check

Two four-thread Windows sessions on a Ryzen 7 9800X3D interleaved alpha.2 with `fd8049d` and `a0e182e`. Across `circuit_4`, `bayer01`, `epb2`, `e40r0100`, `sinc12`, `venkat01`, `hvdc1`, `dc1` and `poisson3Da`, the geometric means of alpha.2 / `fd8049d` median time ratios were 0.82 for factorization and 0.78 for same-value refactorization. The corresponding ratios against `a0e182e` were 0.85 and 0.82. Each session has equal weight. Under concurrent CPU load, one copy of the same build took up to 1.49 times as long as the other on an individual phase. These runs cannot establish a 10% per-matrix bound. The Xeon and EPYC tables above still describe `fd8049d`.

### Complex SuiteSparse baseline at a0e182e

The [23-matrix suite](benches/complex_suitesparse/) measures fresh analysis, factorization and one solve. Native LU and oneMKL 2026.3 PARDISO (`mtype=13`) used eight threads. SciPy 1.18.1 used sequential SuperLU. Each solver had 60 seconds per matrix for one warmup and three interleaved measured runs. A passing series required normwise backward error at most `1e-10` in all four runs.

| CPU | Native LU passed | PARDISO passed | SuperLU passed | PARDISO / Native LU, G / W, wins | SuperLU / Native LU, G / W, wins |
|---|---:|---:|---:|---:|---:|
| [Xeon Platinum 8581C](benches/complex_suitesparse/results_complex_xeon.csv) | 20/23 | 21/23 | 14/23 | 0.759 / 0.513, 5/18 | 2.768 / 5.625, 13/14 |
| [EPYC 9B45](benches/complex_suitesparse/results_complex_epyc.csv) | 22/23 | 21/23 | 14/23 | 0.985 / 0.915, 5/20 | 3.111 / 5.890, 13/14 |

G is the geometric mean of paired median time ratios. W divides the sums of medians. Ratios above one favor Native LU. Wins count faster Native LU cases among pairs passing on both solvers. PARDISO won most paired cases on both CPUs. SuperLU was faster on `mhd1280b`.

Native LU and SuperLU rejected the structurally singular `dwg961a`. PARDISO met the residual threshold there and missed it on `RFdevice` and `kim2` on both hosts. Native LU timed out on Xeon for `fem_hifreq_circuit` and `dielFilterV2clx`. SuperLU timed out on eight inputs per host. The five [real controls](benches/complex_suitesparse/#real-controls) passed with both versions. The 1.2.0 / 1.3.0 geometric mean ratios were 0.979 on Xeon and 0.997 on EPYC.

## ARM64 NEON (`1.2.0`) on GCP Axion (`c4a-standard-16`, Neoverse-V2)

`native-lu 1.2.0` adds a native ARM64 NEON SIMD backend (`SimdLevel::Neon`, `NATIVE_LU_SIMD_NEON = 3`) with `8x8` FP64 / `16x8` FP32 GEMM microkernels, NEON dense panel LU / TRSM / TRSV / GEMV, and hoisted NEON multifrontal extend-add. On GCP Axion (`c4a-standard-16`, ARM Neoverse-V2, 8 physical cores, portable build), NEON GEMM reaches `305 GFLOP/s` FP64 and `680 GFLOP/s` FP32 (`2048x2048x2048`). Across SuiteSparse Core 116 (`113/116` GOLD), `native_lu_neon_8t` measures:

| Baseline (Core 116, GCP Axion 8T) | Common PASS | `native_lu_neon_8t` Speedup (Tot / Fac / Ref) |
|---|---:|---|
| `native_lu_scalar_8t` (8T) | 113 | **1.14x** / **1.38x** / **1.41x** |
| `faer_8t` (8T) | 103 | **3.29x** / **11.25x** / **10.86x** |
| `umfpack` (1T) | 105 | **3.09x** / **10.23x** / **11.54x** |
| `klu` (1T) | 84 | **2.59x** / **9.93x** / **11.48x** |
| `scipy_superlu` (1T) | 97 | **5.38x** / **30.03x** / - |

Full CSVs and kernel logs are in [benches/arm64_axion_c4a/AXION_SUMMARY.md](benches/arm64_axion_c4a/AXION_SUMMARY.md).

`1.2.0` also ships Performance Round 2: generation-tagged ND coarsening and FM heap optimizations (`1.07x` ND dev speedup, `rajat29` `1.31x` Cold / `1.25x` `T10`), hoisted AVX-512/AVX2/NEON extend-add dispatch, BTF `est_flops` and equal-share scheduling fixes, and bounded delay-bloat reduction (`-22%` to `-48%` delayed pivots).

Authorship: the solver, tests, scripts and documentation were written by AI coding agents.

## How It Works

For a nonsingular real or complex sparse matrix $A$, the general factorization uses

$$P \, (D_r A D_c) \, Q = L \, U$$

The positive diagonal matrices $D_r$ and $D_c$ scale rows and columns. The permutations $P$ and $Q$ account for matching, ordering, pivot choices and delays. $L$ is unit lower triangular and $U$ is upper triangular. The [design notes](DESIGN.md#analysis-and-factorization-in-130-alpha2) describe when a structured or lower-precision factor serves as a preconditioner for refinement on the full input.

The dispatcher can split a reducible matrix into block triangular form (BTF). It solves singletons directly and chooses a factorization for each larger diagonal block. Sparse blocks use Gilbert-Peierls LU and can reuse pivot information for numerical updates. Small real blocks can use dense LU. Large irreducible systems can use a parallel multifrontal factorization that passes Schur complements and delayed pivots up an assembly tree.

<details>
<summary>Architecture diagram and module map</summary>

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
| `src/types.rs`, `src/matrix.rs` | Options, statistics, errors, sparse matrix formats and Matrix Market I/O |
| `src/preproc/` | Maximum-product matching, scaling, dual checks and diagonal probes |
| `src/ordering/` | Block triangular form, COLAMD, AMD, weighted nested dissection, exact graph twins, lattice checks and partial elimination |
| `src/symbolic/` | Elimination trees, postorder, column counts, supernodes and assembly maps |
| `src/kernel/` | Runtime SIMD dispatch for real and complex updates, dense pivoting, triangular solves and batches of right-hand sides |
| `src/parallel/` | Worker pool, work stealing, dependency scheduling and nested parallel loops |
| `src/numeric/` | Real block, sparse and multifrontal LU, value changes, triangular solves and iterative refinement |
| `src/complex/` | Complex panels, symmetry and real-subtree checks, solves on the elimination tree and refinement against the input matrix |
| `src/ffi/` | Real and complex C entry points, 32-bit and 64-bit indices, thread-local errors and factor precision queries |
| `python/native_lu/` | NumPy bindings and SciPy-compatible solve interfaces |
| `adapters/julia/NativeLU.jl` | Julia wrappers for real systems, including refactorization and transpose solves |

</details>

## Zero-Dependency Build

Root `Cargo.toml` declares zero external crate dependencies (`[dependencies]` is empty). The library (`native_lu`) and benchmark CLI (`native-lu-bench`) depend only on the Rust standard library (`std`) and `core::arch` intrinsics, building cleanly offline without external BLAS, LAPACK, METIS, or SuiteSparse installations.

```bash
# Portable release build (runtime CPUID dispatches AVX-512, AVX2, or scalar)
cargo build --release --offline

# Run unit, BTF/MC64, correctness, FFI, and kernel verification suites
cargo test --release --offline
```

To refresh `SHA256SUMS` after staging new files, run `python scripts/build_release_zip.py --checksums-only`. In a Git checkout this hashes the working copies of all tracked files except the manifest. The command verifies the LF-only output and creates no archive.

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

After `cargo build --release --offline`, the `python/` package loads the native library with `ctypes`. It can pass aligned NumPy buffers with matching dtype and layout directly. It copies inputs when needed. The SciPy adapter provides `splu`, `spsolve` and `factorized`. Explicit `.L` and `.U` are available for panel-based complex factors. Extraction converts stored single-precision coefficients to complex128 and removes the internal binary scaling. Real mixed factors and block triangular plans do not expose them. Set `NATIVE_LU_LIB` if the shared library is located outside `target/release/`.

```python
import numpy as np
import scipy.sparse as sp
from native_lu import splu, spsolve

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

`native-lu-bench` loads real square or complex coordinate Matrix Market (`.mtx`) file, runs warmup and timed passes, optionally times `refactor_values()`, computes exact FP64 normwise backward error, and emits human-readable or `--json` output.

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
2. **Timeouts.** Both Native LU and MKL PARDISO exceed 60 seconds on `cage12` with eight threads on AMD and Intel. The AMD Core comparison gives KLU, UMFPACK, faer and SuperLU 30 seconds. The Validation comparison gives all solvers 60 seconds.
3. **Rank detection.** Matching detects structural rank loss. With `small_pivot_tol = 0`, numerical checks use pivot size, cancellation and selected inverse columns. These tests can miss singular systems or reject an ill-conditioned nonsingular system. Dense and sparse GP blocks check individual pivots. Complex GP and both real and complex multifrontal FP64 factors add a general inverse probe through order 4096. Above that size, real factors and low-work complex factors rely on pivot and growth checks. Complex factors with at least 64 factorization flops per stored factor entry keep the general probe. See [numerical rank checks](DESIGN.md#cancellation-across-fronts) for coverage by path.
4. **Subnormals.** A subnormal pivot can fall below the normal-range matching or pivot floor. The default policy rejects the scalar matrix `[1e-310]`.
5. **Refinement.** The default target is `ir_tol = 1e-12` normwise backward error. The failure threshold is `1e-4`. Small backward error can coexist with large forward error on ill-conditioned systems such as `shyy161`.
6. Explicit complex factor extraction supports multifrontal and sparse GP plans. A guarded solve can change the factors. Extract them after the solve if you need the final version. Real BTF and mixed real factors do not expose explicit `L` and `U`.
7. Mixed precision is opt-in. The CLI flag `--precision fp32` and Rust option `PrecisionMode::Fp32Ir` request a single-precision preconditioner. The reported mode is `fp32` or `fp64_fallback`. Real BTF may use single precision only for a dominant multifrontal block. A failed mixed solve switches subsequent numerical updates to double precision until a new analysis. A complex factor-time retry can try single precision again on a later value change. Refinement and retries can cost more than the factorization saves. The historical FP32 tables above describe the earlier releases.
8. **Licensing**: `native-lu` is licensed under the PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license).

## Licensing and Provenance

- Native LU is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). For commercial evaluation or production licensing, contact Hugo Polloli with the intended use and platform.
- Provenance and literature citations: independent from-scratch pure-Rust implementation from published literature, not affiliated with, endorsed by, or derived from Intel oneMKL PARDISO, SuiteSparse, SuperLU, MUMPS, NVIDIA cuDSS, or `faer`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
