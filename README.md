# Native LU

A zero-dependency pure-Rust sparse LU solver for real and complex unsymmetric linear systems, with Python (`scipy.sparse.linalg.splu` drop-in), C, and Julia bindings.

No Intel MKL, BLAS, LAPACK, METIS, or SuiteSparse required. Native LU compiles with `std` alone and dispatches handwritten AVX-512, AVX2, or ARM64 NEON kernels at runtime.

- **Faster than Intel oneMKL PARDISO on Intel Xeon (AVX-512 verified):** 1.32x cold / 1.33x T10 geomean across SuiteSparse Core 116 (113/116 GOLD `<= 1e-12`), and 1.36x cold / 1.29x T10 on Validation 48 (46/46 nonsingular GOLD). On AMD EPYC Turin: 1.53x cold / 1.71x T10.
- **6x to 18x faster than SciPy SuperLU in Python refactor loops:** `lu.refactor(new_vals)` reuses symbolic analysis, BTF structure, and workspaces across changing-value solves (6.9x to 8.4x geomean, 9.5x to 17.7x total wall time).
- **Complex, ARM64 & differentiable solves:** 1.54x (Xeon) / 1.91x (EPYC) geomean faster than MKL PARDISO on complex SuiteSparse systems; 3.29x faster than `faer` and 5.38x faster than SuperLU on ARM64 Neoverse-V2; reverse-mode `backward()` computes exact sparse `dL/dA` and `dL/db` reusing cached LU factors for real FP64 and complex128 across Rust, C, and Python.

[Python](#quickstart-python-scipy-drop-in) · [Benchmarks](#benchmarks) · [Rust, C & Julia](#rust-c-and-julia) · [C ABI](docs/c-abi.md) · [Design](DESIGN.md) · [Paper](paper/main.pdf) · [License](LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Native LU geometric mean speedup benchmarks vs Intel oneMKL PARDISO, SciPy SuperLU, and faer" src="assets/benchmarks-light.svg">
  </picture>
</p>

## Quickstart: Python (SciPy Drop-In)

Build and install a self-contained wheel (bundling the portable native library with runtime AVX-512/AVX2/NEON dispatch):

```sh
python scripts/build_wheel.py --out-dir dist
pip install dist/native_lu-*.whl
```

Drop in for `scipy.sparse.linalg.splu` / `spsolve`, and call `lu.refactor(new_vals)` whenever values change on a fixed CSC sparsity pattern:

```python
import numpy as np
import scipy.sparse as sp
from native_lu import splu, spsolve

A = sp.csc_matrix([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0], [1.0, 4.0, 2.0]])
b = np.array([3.0, 4.0, 7.0])

with splu(A) as lu:
    x = lu.solve(b)                  # normal solve (supports (n, k) multi-RHS)
    xt = lu.solve(b, trans="T")      # transpose ("H" for complex adjoint)
    lu.refactor(A.data * 2.0)        # reuse symbolic plan and workspaces
    x2 = lu.solve(b)

x_direct = spsolve(A, b)
```

Complex matrices (`complex128`, or `complex64` promoted automatically) use the same `splu` / `refactor` API; see [examples/refactor.py](examples/refactor.py) and [examples/complex_refactor.py](examples/complex_refactor.py). Call `lu.backward(x, grad_x)` for exact reverse-mode sparse gradients `dL/dA` and `dL/db` reusing the cached LU factors (real FP64 and complex128 across Rust, C, and Python). Pass `precision="fp32"` for opt-in mixed-precision preconditioning with FP64 GMRES-IR (`lu.stats["precision_used"]` reports `"fp32"` or `"fp64_fallback"`).

## Benchmarks

Geometric mean (`G`) and summed wall-time (`W`) speedups (`baseline / native_lu`, higher is faster) at 8 threads on mutually passing pairs. Cold time is `Analyze + Factor + Solve`; `T10` is cold plus 9 refactor+solve cycles.

| Workload | CPU | Baseline | Pairs | Speedup (`G` / `W`) | Wins |
|---|---|---|---:|---:|---:|
| SuiteSparse Core 116 (Cold / `T10`) | Intel Xeon 8581C | MKL PARDISO 8T (AVX-512) | 102 | **1.32x / 1.10x** · **1.33x / 1.20x** | 68/102 · 80/102 |
| SuiteSparse Val 48 (Cold / `T10`) | Intel Xeon 8581C | MKL PARDISO 8T (AVX-512) | 43 | **1.36x / 1.16x** · **1.29x / 1.19x** | 30/43 · 31/43 |
| SuiteSparse Core 116 (Cold / `T10`) | AMD EPYC 9B45 | MKL PARDISO 8T | 103 | **1.53x / 1.30x** · **1.71x / 1.53x** | 90/103 · 97/103 |
| Complex SuiteSparse 23 (Cold) | Xeon / EPYC | MKL PARDISO 8T (`mtype=13`) | 20 | **1.54x / 1.81x** · **1.91x / 2.66x** | 19/20 · 19/20 |
| Python 10x Refactor (`chem_22`) | EPYC / Ryzen | SciPy SuperLU | 20 | **7.32x / 17.67x** · **5.83x / 12.77x** | 20/20 (2 SciPy TO) |
| SuiteSparse Core 116 (ARM64 NEON) | GCP Axion (Neoverse-V2) | `faer` 8T / SuperLU 1T | 103 / 97 | **3.29x** (11.3x Fac) · **5.38x** (30.0x Fac) | 113/116 GOLD |

Across all x86-64 and ARM64 hosts, Native LU reaches GOLD (`<= 1e-12` normwise backward error) on **113/116** Core matrices (rejecting 2 singular matrices; `cage12` exceeds 60 s for both Native LU and MKL) and **46/46** nonsingular Validation matrices. On Intel Xeon, MKL AVX-512 DGEMM dispatch is verified via `MKL_VERBOSE=1`; on AMD CPUs, MKL dispatches AVX2 while Native LU uses native Zen 5 AVX-512.

Detailed methodology, domain breakdowns, and raw CSVs: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) · [Xeon](benches/intel_xeon_8581c/INTEL_SUMMARY.md) · [EPYC](benches/amd_epyc_turin/EPYC_SUMMARY.md) · [ARM64 Axion](benches/arm64_axion_c4a/AXION_SUMMARY.md) · [Complex suite](benches/complex_suitesparse/RESULTS_ALPHA.md) · [Verification](audit_v10/REDTEAM_REPORT.md).

## Rust, C, and Julia

### Rust

```rust
use native_lu::{CscMatrix, LuOptions, LuSolver};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mat = CscMatrix::from_triplets(
        3, 3,
        &[1, 2, 0, 2, 0, 1, 2],
        &[0, 0, 1, 1, 2, 2, 2],
        &[3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0],
    )?;

    let mut solver = LuSolver::new(LuOptions::default());
    solver.analyze(&mat)?;
    solver.factor(&mat)?;

    let b = [3.0, 4.0, 7.0];
    let x = solver.solve(&b)?;
    let xt = solver.solve_transpose(&b)?;

    solver.refactor_values(&[6.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0])?;
    let x2 = solver.solve(&b)?;
    println!("x = {:?}, xt = {:?}, x2 = {:?}", x, xt, x2);
    Ok(())
}
```

Complex systems use `Complex64`, `ComplexCscMatrix`, and `ComplexLuSolver` ([examples/complex_refactor.rs](examples/complex_refactor.rs)).

### Julia (`adapters/julia/NativeLU.jl`)

```julia
include("adapters/julia/NativeLU.jl")
using .NativeLU, SparseArrays

A = sparse([2, 3, 1, 3, 1, 2, 3], [1, 1, 2, 2, 3, 3, 3],
           [3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0], 3, 3)
F = native_lu(A; num_threads = 0)
x = F \ [3.0, 4.0, 7.0]
NativeLU.refactor!(F, A.nzval .* 2.0)
x2 = F \ [3.0, 4.0, 7.0]
close(F)
```

### C

See [docs/c-abi.md](docs/c-abi.md) and [include/native_lu.h](include/native_lu.h) for the C ABI (`native_lu_*` real and `native_lu_z_*` complex entry points), status codes, 64-byte `NativeLuOptions` defaults, and compile/link commands.

## How It Works

$$P \, (D_r A D_c) \, Q = L \, U$$

Native LU equilibrates rows and columns ($D_r, D_c$) with MC64 maximum-product matching and Ruiz scaling, detects reducible structure via Tarjan block triangular form (BTF), and dispatches each block to singletons, dense LU, Gilbert-Peierls sparse LU, or parallel supernodal multifrontal LU with delayed pivoting. Complex panels automatically exploit real subtrees and guarded symmetric/Hermitian structure when values permit, falling back to general LU on any violation. See [DESIGN.md](DESIGN.md) for ordering, complex 1m kernels, rowwise refinement, and numerical rank guards.

<details>
<summary>Architecture diagram and module map</summary>

```mermaid
flowchart LR
    A["CscMatrix (0-based CSC)"] --> B["Preproc (MC64 / Ruiz)"]
    B --> C["BTF (Tarjan SCC, Auto)"]
    C --> D["BTF Path: Singletons + Dense + GP-LU + MF Blocks"]
    C --> E["Irreducible Path: COLAMD / AMD / Parallel ND"]
    E --> F["Symbolic Analysis (etree, col counts, supernodes)"]
    F --> G["Chase-Lev DAG Pool (bottom-up + nested 2D)"]
    G --> H["Rectangular Front LU + AVX-512 / AVX2 / NEON GEMM"]
    H --> I["Delayed Pivots + Contribution Block"]
    I --> G
    D --> J["Solve (Forward / Back / Transpose / Adjoint / Multi-RHS)"]
    G --> J
    J --> K["FP64 IR / Rowwise Refinement / DD-GMRES-IR"]
```

| Module | Role |
|---|---|
| [src/types.rs](src/types.rs), [src/matrix.rs](src/matrix.rs) | Options, statistics, errors, sparse formats, and Matrix Market I/O |
| [src/preproc/](src/preproc/) | MC64 maximum-product matching, Ruiz scaling, and diagonal probes |
| [src/ordering/](src/ordering/) | BTF, COLAMD, AMD, parallel weighted nested dissection, lattices, and exact twins |
| [src/symbolic/](src/symbolic/) | Elimination trees, postorder, column counts, supernodes, and assembly maps |
| [src/kernel/](src/kernel/) | Runtime-dispatched AVX-512, AVX2, NEON, and scalar real/complex dense kernels |
| [src/parallel/](src/parallel/) | Work-stealing Chase-Lev DAG pool and nested 2D front parallelism |
| [src/numeric/](src/numeric/), [src/complex/](src/complex/) | Real and complex multifrontal, sparse GP, and block LU, refactor, solves, and IR |
| [src/ffi/](src/ffi/) | Real and complex C ABI handles (32/64-bit indices) and precision queries |

</details>

## Build and CLI

Root `Cargo.toml` declares zero external crate dependencies (`std` and `core::arch` only):

```sh
cargo build --release --offline
cargo test --release --offline
```

Optional host tuning for non-kernel loops: `RUSTFLAGS="-C target-cpu=native" cargo build --release --offline`.

Run the standalone Matrix Market benchmark and verification CLI (`native-lu-bench`) on real or complex `.mtx` files:

```sh
./target/release/native-lu-bench --mtx path/to/matrix.mtx --threads 8 --warmup 1 --repeats 3 --refactor-iters 3 --json
```

## Limitations

- **Rank detection and subnormals:** Structural rank loss is rejected by exact bipartite matching. With `small_pivot_tol = 0`, numerical rank checks combine pivot floors, cancellation tracking, and inverse probes (coverage by path in [DESIGN.md](DESIGN.md#cancellation-across-fronts)); subnormal pivots below `f64::MIN_POSITIVE` are rejected as singular by default.
- **Conditioning and opt-in FP32:** Normwise backward error (`ir_tol = 1e-12`) can coexist with large forward error on severely ill-conditioned matrices (`shyy161`). Mixed precision (`--precision fp32` / `PrecisionMode::Fp32Ir`) automatically falls back to FP64 on instability, and refinement retries can outweigh factorization savings on cold solves.
- **Factor extraction and concurrency:** Explicit `.L`/`.U` extraction is supported for panel-based complex factors (extract after a guarded solve if factors may have retried), not for real BTF or mixed real factors. Single solver instances serialize operations in Python; use separate instances for concurrent solves.

## License and Provenance

Native LU is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Contact Hugo Polloli for commercial evaluation or production licensing.

Independent clean-room Rust implementation based on [published literature](THIRD_PARTY_NOTICES.md), not affiliated with, endorsed by, or derived from Intel oneMKL PARDISO, SuiteSparse, SuperLU, MUMPS, NVIDIA cuDSS, or `faer`. The solver, tests, scripts, and documentation were written with AI coding agents.
