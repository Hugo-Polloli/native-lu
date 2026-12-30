# Paired SuiteSparse benchmarks

[The server results](RESULTS_ALPHA.md) describe the paired comparisons at `fd8049d`, including failed series, sensitivity to the largest jobs and the differences between requested and actual precision.

The alpha uses [23 complex systems and five real controls](manifest.json), plus [20 real challenges](challenges.json). The latter target fill, matching, circuit analysis and repeated factorization. Several of these systems guided development. This is a fixed engineering comparison, not a held-out estimate of performance on arbitrary systems.

## Inputs and measurement

[run.py](run.py) fetches Matrix Market files from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/). Each decompressed file must match [a pinned SHA-256](matrix_hashes.json) before it can enter the benchmark. SciPy expands symmetry, sums duplicates and sorts indices before timing. Native LU, KLU and SuperLU use full CSC. PARDISO uses full zero-based CSR with 32-bit indices. Stored zeros are retained. The structural rank diagnostic excludes them. The right-hand side is independent Gaussian noise from NumPy seed 130, with separate real and imaginary draws for complex matrices.

Each host has eight physical cores available to a pinned process group. The driver records the logical CPU, socket and physical core for each assignment and rejects duplicate cores. KLU and both one-thread native workers are pinned to the same single CPU. Each native library's runtime version, SIMD level and SHA-256 are checked for consistency between cold and reuse runs on its host. Workers load the requested library, finish any format conversion and signal readiness before the first warmup. The parent runs one solver at a time. The order rotates by one position per round. Each matrix and solver get one warmup (round `-1`) followed by three measurements. Fresh handles and factors are built in every round. A timeout or error ends the series. No incomplete series contributes to a speed ratio.

The cold metric is elapsed wall time from solver construction through analysis, numerical factorization and one solve. It includes Python binding calls and any internal retry. External validation, input preparation and destruction are outside the timed interval. The 60 second budget covers all four rounds together, including communication, checks and factor disposal after readiness. Only the two native complex double-precision versions can continue to 120 seconds. Their `elapsed_s` column determines eligibility. A series over 60 seconds is excluded from all primary scores and can enter only the separately labeled version comparison.

Every warmup and timed solution must satisfy the normwise backward-error threshold

```text
eta = ||A x - b||inf / (||A||inf ||x||inf + ||b||inf) <= 1e-10
```

The check uses the unscaled original system for the initial solve and the changed system after refactor. Batched solves must pass for every column. Each record also reports the maximum solution norm and the residual divided by the right-hand side norm. A small backward error does not imply small forward error or uniqueness. In particular, `dwg961a` has structural rank 705 of 961. A solution of a perturbed system with a large norm can pass the backward-error test on this input. The CSV keeps those residual passes. The auditor classifies them separately as `residual_only` and excludes them from timings. It requires the alpha to reject the control as structurally singular and pass all 22 other complex matrices.

For each pair, form the intersection of full passing series. Compute the median of each measured metric separately per matrix. The geometric mean uses the reference median divided by the candidate median. The ratio of sums divides the sum of reference medians by the sum of candidate medians. A ratio above one favors the candidate. A win is a strictly smaller candidate median. Medians of individual phases need not sum to the median total. Comparing different pairs can change both the denominator and the matrix set. Three timings per matrix cannot establish that small differences are repeatable. As sensitivity checks for the primary PARDISO comparison, the auditor computes the ratios separately for each timed round on the same eligible pairs. It also recomputes the median-based ratios after dropping each matrix in turn. These ranges describe variation in the observed data. They are not confidence intervals.

## Solver configurations

| CSV name | Configuration |
|---|---|
| `current` | Native LU 1.3.0-alpha.1, eight threads, default double precision |
| `baseline` | Unmodified Native LU at `a0e182e02fe5f6969cf9aad728114a68703d4e8b`, same settings |
| `current_fp32` | Alpha with single-precision factors requested and double-precision refinement. The `precision_*` columns distinguish actual use from fallback at each phase |
| `baseline_fp32` | Real cases only. The same baseline with the MXCSR guard removed by [pack.py](pack.py) before building a separate library |
| `pardiso` | Intel oneMKL 2026.3 LP64, eight threads, `mtype=13` for complex systems or `mtype=11` for real systems, phases 11, 22 and 33 |
| `pardiso_noir` | Additional real and complex series with the refinement setting `iparm[7]=0`. The CSV records the actual iterations reported by the solver |
| `superlu` | SciPy `splu` defaults, sequential SuperLU with one OpenBLAS thread. Cold suite only |
| `klu`, `current_1t`, `baseline_1t` | Eight real circuits in the reuse suite. KLU uses its defaults via [a C adapter](klu_probe.c) and the two native versions request one thread |

The baseline real FP32 guard changes the floating-point environment while Rust code is running. The [Rust intrinsic contract](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_setcsr.html) prohibits this. The additional build removes only that guard and its three entry calls. The change can alter both performance and arithmetic on subnormals. The double-precision version comparisons use the original sources.

For PARDISO, the driver initializes defaults with `pardisoinit` and applies the zero-based `IPARM` overrides in [run.py](run.py). They include parallel nested dissection, matching, scaling, pivot perturbation exponent 13 and a maximum of two refinement steps for the primary series. The [oneMKL parameter reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2026-3/pardiso-iparm-parameter.html) uses one-based indices. An untimed smoke run checks the CSR layout with the matrix checker, captures the runtime version, and confirms eight-thread BLAS dispatch. Verbose output is off during measurement. All complex inputs use the general PARDISO type, including those for which Native LU detects structure internally. The comparison does not cover PARDISO's specialized symmetric modes. OpenMP uses passive waiting. Native LU uses its own worker pool. Libraries retain their normal memory caches while the workers live, since [forcing a oneMKL buffer purge](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2026-3/mkl-free-buffers.html) can slow subsequent calls.

Native LU reported AVX-512 on both hosts. The oneMKL smoke test identified an AVX-512 path on Xeon and reported only `Intel(R) Architecture processors` on EPYC. This dispatch difference can affect the comparison. The smoke test does not identify every kernel inside PARDISO. See the `mkl_smoke` fields in the [Xeon](bench_env_alpha_xeon.json) and [EPYC](bench_env_alpha_epyc.json) records.

## Changes of values and multiple right-hand sides

[reuse.py](reuse.py) covers nine complex and 18 real inputs. Each round measures analysis, factorization, one checked initial solve, numerical refactor and another checked solve. The new values are prepared outside the timer. With zero-based indices the updated entries are

```text
s_i = 1 + 0.003 sin(i + 1)
t_j = s_j                          for complex inputs
t_j = 1 + 0.002 cos(j + 2)         for real inputs
h_i = cos(sqrt(2) * (i + 3))
A_new[i,j] = A[i,j] * (s_i * t_j + 0.0005 h_i h_j)
```

The second outer product changes relative entry ratios even after row and column scaling. The real-valued symmetric entry multipliers on complex inputs preserve both transpose and Hermitian symmetry when present. The pattern and the location of explicit zeros stay fixed. These updates exercise changes in magnitudes, without simulating topology changes or adversarial pivot sequences. The reference calls are PARDISO phase 22 with its symbolic state retained and KLU's `klu_refactor`. KLU reuses the pivot sequence and its stored pattern. Native LU may choose new numerical pivots. A comparison of analysis time includes the different work each API performs, in particular matching and scaling in the native analysis.

After the new complex factorization the driver solves eight independent Gaussian columns from seed 413 as one block and again as eight separate calls. The order alternates with the round and matrix size. Both use preallocated output and both are checked. The records include the refinement counts reported after the initial solve, changed single solve and block call. The count from the last separate column would not represent the whole group of eight and is omitted. The auditor excludes a mixed-precision block comparison if the active factors switch precision between the changed-value solve and either group of eight solves.

## Reproduction

The results use the same source bundle on both hosts. [pack.py](pack.py) reads the baseline from Git and the current solver, wrappers and measurement scripts from the working tree. Make a clean source directory outside the checkout. Run the following in a shell with the repository as its initial directory and Python 3.11 or newer. The host needs oneMKL 2026.3 on the loader path, NumPy, SciPy, the Rust toolchain, curl, tar, a C compiler, KLU 2 and its public SuiteSparse headers. The benchmark-only libraries have no role in the Rust build.

```bash
set -euo pipefail
out=$(mktemp -d)
python benches/complex_suitesparse/pack.py --revision fd8049d807b218a770ef5f56d2586c1d36b225ce "$out/source.tgz"
cd "$out"
sha256sum source.tgz > source.sha
tar -xzf source.tgz
export RUSTFLAGS='-C target-cpu=native -D warnings'
export MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export MKL_VERBOSE=0 OMP_WAIT_POLICY=PASSIVE
unset NLU_PROBE NATIVE_LU_PROFILE
for src in current baseline baseline_fp32; do
  (cd "$src" && cargo build --release --lib --offline -j 2)
done
bench=current/benches/complex_suitesparse
cc -std=c17 -Wall -Wextra -Werror -O2 -fPIC -shared \
  -I/usr/include/suitesparse "$bench/klu_probe.c" -l:libklu.so.2 -o klu_probe.so
python "$bench/run.py" download
cpus=$(lscpu -p=CPU,CORE,SOCKET | awk -F, '!/^#/ && !seen[$2 "," $3]++ {print $1}' | sed -n '1,8p' | paste -sd,)
export MACHINE=c4-standard-16 ZONE=us-central1-a
arch=xeon
taskset -c "$cpus" python -u "$bench/run.py" "$arch" ""
taskset -c "$cpus" python -u "$bench/reuse.py" "$arch" ""
```

The command above reconstructs the measured alpha from Git, including the driver and input lists. Both commits must be available locally. With the same packing tools, its SHA-256 is `83e85d66d90024d1379e6ac44c881260c194fe5fbab8001e62c943890b2f9375`. Omitting `--revision` runs the working tree instead. Later changes align AVX2 edge updates with full tiles, validate Python indices, serialize operations on each Python handle and correct shifted output in real transpose batches. A change to the untimed structural rank check orders the validation copy of small graphs. The real C solve now borrows its preallocated scratch buffers directly. C handle cleanup, recovery after panic and Python argument checks also changed. Native LU used AVX-512 on both hosts. The benchmark supplied signed 32-bit sparse indices. Each benchmark worker owns its handle. The reported times include the wrappers at the measured revision and exclude the later Python locking cost. The subsequent [rowwise refinement check](../../DESIGN.md#refining-small-equations) can also change the number of solves and trigger a double-precision retry. Further changes keep mixed complex panels in single precision, check for [cancellation across fronts](../../DESIGN.md#cancellation-across-fronts) and revise circuit ordering and setup. None of those changes is included in the server timing tables.

Use the actual machine type, zone and `arch=epyc` on the second host. The last argument can identify a GCS directory for incremental uploads. [audit_alpha.py](audit_alpha.py) uses the standard library to read both hosts' four CSV files and four JSON metadata files in one directory. Run it with that directory as its argument to check completeness, protocol settings, hashes, ordering, budgets, numerical gates, medians, wins and ratios. [test_audit_alpha.py](test_audit_alpha.py) exercises failure cases. Setting `NLU_PROBE` produces separate diagnostic files with one timed round. The auditor does not accept them for the comparison.

## Numerical refactor checks

[check_refactor.py](../check_refactor.py) launches a fresh process for each matrix, verifies the source hash and library selection, and runs both precision requests. These local runs contribute no timing ratios.

- The real suite uses the 116 core and 48 validation files with one independent Gaussian right-hand side. It solves the normal and transpose systems, multiplies column `j` by `1 + 0.002 cos(j + 2)`, refactors and repeats both solves.
- The complex suite uses all 23 complex inputs with five independent complex Gaussian right-hand sides. Its scale also adds `0.001 i sin(j + 1)`, which can break transpose and Hermitian symmetry without changing sparsity. It checks normal, transpose and adjoint solves on both matrices. Each entry reports the maximum of the five independently normalized errors.

For the first column of the initial normal solve, the checker also evaluates every equation independently. It represents the input floating-point numbers as integer multiples of powers of two. Products and sums in `b - A x` are exact multiples of `2^-2148`. The real and imaginary parts are rounded to binary64 before taking the magnitude. All denominators use ordinary binary64 arithmetic. The recorded row indices start at zero.

- `rhs_relative` divides the largest residual magnitude by `||b||inf`. `rhs_spmv` uses SciPy's sparse product for the same measure.
- `row_spmv_*` records the worst componentwise error across the columns of each solve with a SciPy sparse product. These fields include transpose, adjoint and changed-value solves.
- `componentwise` is the maximum of `|r_i| / (|b_i| + sum_j |a_ij| |x_j|)`. The report includes the maximizing row, its residual and its scale. Complex values use the Euclidean modulus. This is the rowwise measure behind [LAPACK's real refinement test](https://netlib.org/lapack/explore-html/df/d32/dgerfs_8f_source.html) with the actual positive row scales of these systems.

The independent diagnostics expose the effect of scaling and cancellation. A small normwise error does not imply a small error in every equation. None of these measures establishes solution uniqueness or bounds forward error without further conditioning information.

The auditor checks the expected input set, hashes, thresholds, singularity classifications and actual precision at each solve. The four singular real systems and one structurally singular complex system must be rejected. Use `--library` with the built library and `--output` with a fresh CSV path, or `--audit` with an existing report. For complex inputs add `--complex` and, when solving, `--matrix-dir` pointing to the decompressed files.

## Historical 1.3.0 measurements at a0e182e

[The old auditor](audit.py) and the `results_complex_*` and `bench_env_complex_*` files retain the earlier comparison against 1.2.0 at `fe87b8a`. Its cold suite had 23 complex systems and five real controls. It used the same primary 60 second gate and backward-error criterion. To reproduce that protocol, use the driver and instructions at `a0e182e`.

## Real controls

The historical ratios below divide the 1.2.0 median by the 1.3.0 median at `a0e182e`. All ten version pairs passed the numerical gate. Three measured rounds per input do not establish equivalence or isolate a change in solver performance from run-to-run variation.

| Input | Xeon 8581C | EPYC 9B45 |
|---|---:|---:|
| Bomhof/circuit_3 | 0.959 | 1.015 |
| Hamm/memplus | 1.038 | 0.982 |
| Averous/epb2 | 1.004 | 1.007 |
| Simon/venkat01 | 0.960 | 0.990 |
| FEMLAB/poisson3Da | 0.937 | 0.988 |
| Geometric mean | 0.979 | 0.997 |
| Ratio of sums | 0.967 | 0.994 |
