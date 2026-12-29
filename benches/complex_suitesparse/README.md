# Complex SuiteSparse protocol

The manifest specifies 23 complex systems and five real controls. Matrix Market inputs come from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/). The CSV records the hash of each decompressed file. SciPy expands symmetry, sums duplicates and sorts indices before timing. The driver uses full CSC for Native LU and SuperLU and full zero-based CSR for PARDISO. A deterministic Gaussian RHS (NumPy seed 130) is independent of the matrix. The complex RHS has independent real and imaginary parts.

Each host runs one worker per solver. Only one worker solves at a time. The order rotates after each round. Each round builds fresh factors and solves once. Round -1 is the warmup. Rounds 0, 1 and 2 provide the median total time. Timings include Python binding calls, analysis, factorization and one solve. They exclude input preparation, external residual checks and destruction. The 60 s budget applies to one solver on one case across all four rounds, including communication, checks and factor disposal. A timeout ends that pair. An incomplete series never contributes a timing ratio.

- Native LU uses eight threads and default solver options. The real controls compare identical inputs to version 1.2.0 at `fe87b8a`.
- SciPy uses `splu` with its standard sequential SuperLU factorization. OpenBLAS is limited to one thread.
- PARDISO uses oneMKL LP64 with eight threads and `mtype=13` for every complex system. Timings cover phases 11, 22 and 33. The driver calls `pardisoinit` and explicitly sets parallel nested dissection, two refinement steps at most, pivot perturbation exponent 13, scaling and matching. See `IPARM` in [run.py](run.py) for all overrides. The untimed smoke test checks CSR indexing with the matrix checker and records the oneMKL version and verbose complex BLAS dispatch from the same runtime. Verbose output is off for measured solves.

Every warmup and timed solution must satisfy `||Ax-b||∞ / (||A||∞ ||x||∞ + ||b||∞) <= 1e-10` in complex128 or float64. This is a normwise backward error test. It does not establish uniqueness or bound forward error on ill-conditioned systems. The comparison uses the intersection of full passing series for each pair. G denotes the geometric mean of competitor/native median times. W denotes the ratio of their summed medians. A ratio above one favors Native LU. The real controls use 1.2.0 as the numerator.

## Real controls

The median time ratios below compare 1.2.0 to 1.3.0. All ten version pairs passed the numerical gate. Three measured rounds per input do not establish equivalence or isolate a change in solver performance from run-to-run variation.

| Input | Xeon 8581C | EPYC 9B45 |
|---|---:|---:|
| Bomhof/circuit_3 | 0.959 | 1.015 |
| Hamm/memplus | 1.038 | 0.982 |
| Averous/epb2 | 1.004 | 1.007 |
| Simon/venkat01 | 0.960 | 0.990 |
| FEMLAB/poisson3Da | 0.937 | 0.988 |
| Geometric mean | 0.979 | 0.997 |
| Ratio of sums | 0.967 | 0.994 |

## Reproduction

Use a Linux machine with eight physical cores available to the process, oneMKL 2026.3 on the loader path, Python, NumPy, SciPy, Rust, curl and tar. Create sibling `current/` and `baseline/` source trees at 1.3.0 and `fe87b8a`. Record the source archive SHA-256 in `source.sha` in their parent. Run from that parent with `MACHINE` and `ZONE` set to the machine type and zone. Replace the sample CPU list with one logical CPU per physical core.

```bash
export RUSTFLAGS='-C target-cpu=native'
export MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export MKL_VERBOSE=0 OMP_WAIT_POLICY=PASSIVE
for src in current baseline; do
  (cd "$src" && cargo build --release --lib --offline -j 4)
done
driver=current/benches/complex_suitesparse/run.py
python "$driver" download
taskset -c 0-7 python "$driver" xeon ""
```

Use `epyc` for the second host. The last argument can be a GCS directory for incremental uploads. Run [audit.py](audit.py) beside both sets of CSV and JSON files to check completeness, identical source and input hashes, numerical gates, medians, win counts and ratios.
