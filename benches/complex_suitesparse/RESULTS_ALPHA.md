# Native LU 1.3.0-alpha.1 paired SuiteSparse results

The measured implementation is `fd8049d807b218a770ef5f56d2586c1d36b225ce`. Its source bundle has SHA-256 `83e85d66d90024d1379e6ac44c881260c194fe5fbab8001e62c943890b2f9375`. The two servers ran the same bundle. Each compared the alpha to `a0e182e`, oneMKL PARDISO 2026.3 and SciPy SuperLU in the same session. The [protocol and reproduction commands](README.md) describe later changes to AVX2 tiles, bindings, refinement, mixed factor storage, numerical rank checks and circuit ordering. The eight-core ratios apply only to the measured revision.

We used eight physical cores on each host. Cold time includes construction, analysis, factorization and one solve. Each solver runs one warmup and three timed calls per matrix. All four calls must finish in 60 seconds with normwise backward error at most `1e-10`. G is the geometric mean of reference / candidate time ratios on common passes. W divides sums of per-matrix medians on those same pairs. Larger than 1 favors the candidate. A win is a strictly shorter median time. Each table uses its own pair set unless stated otherwise.

| CPU | Class | Passed / attempted | PARDISO pairs | Alpha wins | Alpha s | PARDISO s | G | W |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Xeon | complex | 22/23 | 20 | 19 | 18.765 | 33.984 | 1.540 | 1.811 |
| Xeon | real | 25/25 | 25 | 21 | 6.651 | 11.386 | 1.511 | 1.712 |
| EPYC | complex | 22/23 | 20 | 19 | 14.785 | 39.357 | 1.913 | 2.662 |
| EPYC | real | 25/25 | 25 | 23 | 5.061 | 10.830 | 1.887 | 2.140 |

The complex comparison uses PARDISO `mtype=13` on all inputs. The real comparison uses `mtype=11` on five existing controls and 20 targeted challenges. Several matrices guided development. These results do not estimate the performance of other matrix distributions, the full 116 or 48 real sets, or specialized PARDISO symmetric modes. The [trial records](#source-records) include all failed and timed-out series.

Native LU reported AVX-512 on both hosts. The oneMKL smoke test identified an AVX-512 path on Xeon and reported only `Intel(R) Architecture processors` on EPYC. This dispatch difference can affect the comparison. The smoke test does not identify every kernel inside PARDISO. Both [Xeon](bench_env_alpha_xeon.json) and [EPYC](bench_env_alpha_epyc.json) metadata include the oneMKL verbose output for the untimed ZGEMM.

## Where the original complex solver lost time

The archived [Xeon](results_complex_xeon.csv) and [EPYC](results_complex_epyc.csv) runs recorded factor time including analysis, plus solve time. Each entry below is a sum of per-matrix medians on the original intersection. Separate phase medians need not add to a median total. These rows describe the starting point. The version comparisons below use new measurements on the same host and inputs.

| CPU | Common passes | Native LU / PARDISO cold seconds | Factor gap, s | Solve gap, s | Total gap, s |
|---|---:|---:|---:|---:|---:|
| Xeon 8581C | 18 | 27.691 / 14.195 | 11.289 | 2.245 | 13.495 |
| EPYC 9B45 | 20 | 42.616 / 38.983 | 1.809 | 1.810 | 3.633 |

On Xeon, `dielFilterV3clx` and `mono_500Hz` accounted for 5.760 and 4.781 seconds of the difference. Two more large inputs, `dielFilterV2clx` and `fem_hifreq_circuit`, timed out on Native LU and were absent from the 18 pairs. On EPYC, `dielFilterV2clx` and `mono_500Hz` accounted for 1.228 and 1.059 seconds. The EPYC factor phase had a 1.057 geometric mean for PARDISO time divided by Native LU time. The solve phase had 0.573, which helps explain the overall 0.985 result.

The [algorithm changes](../../DESIGN.md#analysis-and-factorization-in-130-alpha1) target both phases. They reduce work on verified grids and compressed graphs, use a real or lower-triangle front when the entries permit it, and parallelize triangular solves on independent subtrees. Timings compare complete implementations. They do not isolate the causal effect of a particular kernel.

## Complex cold solves

| CPU | Candidate | Reference | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha | PARDISO | 19/20 | 18.765 | 33.984 | 1.540 | 1.811 |
| Xeon | Alpha | PARDISO, IR 0 | 19/20 | 18.765 | 32.642 | 1.433 | 1.740 |
| Xeon | Alpha | a0e182e | 20/20 | 12.746 | 39.190 | 2.020 | 3.075 |
| Xeon | Alpha | SciPy SuperLU | 13/14 | 1.571 | 25.764 | 4.823 | 16.396 |
| EPYC | Alpha | PARDISO | 19/20 | 14.785 | 39.357 | 1.913 | 2.662 |
| EPYC | Alpha | PARDISO, IR 0 | 18/20 | 14.785 | 37.962 | 1.806 | 2.568 |
| EPYC | Alpha | a0e182e | 22/22 | 17.462 | 48.776 | 1.985 | 2.793 |
| EPYC | Alpha | SciPy SuperLU | 13/14 | 1.028 | 18.510 | 5.232 | 18.005 |

### Pairing and sensitivity

These rows fix the intersection of both native versions and PARDISO at 60 seconds, so each CPU compares the same matrices before and after the change.

| CPU | Native version | Pairs | Native s | PARDISO s | Native wins | G | W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | a0e182e | 18 | 30.885 | 15.357 | 5 | 0.752 | 0.497 |
| Xeon | Alpha | 18 | 9.272 | 15.357 | 17 | 1.499 | 1.656 |
| EPYC | a0e182e | 20 | 43.140 | 39.357 | 6 | 0.966 | 0.912 |
| EPYC | Alpha | 20 | 14.785 | 39.357 | 19 | 1.913 | 2.662 |

The extended version comparison allows **both** native double-precision solvers 120 seconds per series to retain the slower baseline cases. The extension affects only the 120 second rows.

| CPU | Limit per solver | Wins / pairs | Alpha s | Base s | G | W |
|---|---|---:|---:|---:|---:|---:|
| Xeon | 60 s | 20/20 | 12.746 | 39.190 | 2.020 | 3.075 |
| Xeon | 120 s | 22/22 | 22.238 | 76.723 | 2.146 | 3.450 |
| EPYC | 60 s | 22/22 | 17.462 | 48.776 | 1.985 | 2.793 |
| EPYC | 120 s | 22/22 | 17.462 | 48.776 | 1.985 | 2.793 |

For the primary comparison against PARDISO, each round gives G / W on the same eligible pairs. The last two columns give the minimum and maximum median-based ratios when omitting one matrix at a time. These are descriptive ranges. Three rounds do not establish confidence intervals.

| CPU | Round 1 | Round 2 | Round 3 | Omit one G | Omit one W |
|---|---:|---:|---:|---:|---:|
| Xeon | 1.532 / 1.805 | 1.532 / 1.799 | 1.539 / 1.823 | 1.510 to 1.596 | 1.710 to 1.919 |
| EPYC | 1.897 / 2.639 | 1.916 / 2.668 | 1.920 / 2.686 | 1.867 to 2.002 | 2.534 to 2.800 |

### Time by phase

Phase medians are computed independently on the eligible pairs for each reference. The numeric phase excludes analysis. The solve includes the solver's own refinement or retry.

| CPU | Reference | Pairs | Measure | Alpha s | Reference s | G | W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | a0e182e | 20 | Analysis | 4.101 | 8.604 | 1.666 | 2.098 |
| Xeon | a0e182e | 20 | Numeric | 8.066 | 26.323 | 1.957 | 3.263 |
| Xeon | a0e182e | 20 | Solve | 0.592 | 4.373 | 3.718 | 7.390 |
| Xeon | PARDISO | 20 | Analysis | 5.750 | 8.991 | 1.540 | 1.564 |
| Xeon | PARDISO | 20 | Numeric | 12.212 | 23.227 | 1.359 | 1.902 |
| Xeon | PARDISO | 20 | Solve | 0.824 | 1.784 | 1.820 | 2.167 |
| EPYC | a0e182e | 22 | Analysis | 5.045 | 8.668 | 1.656 | 1.718 |
| EPYC | a0e182e | 22 | Numeric | 11.539 | 35.419 | 1.873 | 3.069 |
| EPYC | a0e182e | 22 | Solve | 0.890 | 4.695 | 3.387 | 5.273 |
| EPYC | PARDISO | 20 | Analysis | 4.149 | 7.624 | 1.717 | 1.837 |
| EPYC | PARDISO | 20 | Numeric | 9.876 | 29.755 | 1.842 | 3.013 |
| EPYC | PARDISO | 20 | Solve | 0.774 | 1.979 | 1.830 | 2.555 |

The largest absolute gain against PARDISO comes from numeric factorization on both servers. The alpha was slower on `mhd1280a` on both. Both solvers returned a residual larger than the right-hand side there. SciPy SuperLU was faster on `mhd1280b`. Eight SuperLU series timed out on each server and contribute no time ratios.

## Real cold solves

| CPU | Candidate | Reference | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha | PARDISO | 21/25 | 6.651 | 11.386 | 1.511 | 1.712 |
| Xeon | Alpha | PARDISO, IR 0 | 19/24 | 6.522 | 10.619 | 1.453 | 1.628 |
| Xeon | Alpha | a0e182e | 24/25 | 6.651 | 10.999 | 1.460 | 1.654 |
| Xeon | Alpha | SciPy SuperLU | 15/16 | 1.462 | 29.414 | 9.281 | 20.122 |
| EPYC | Alpha | PARDISO | 23/25 | 5.061 | 10.830 | 1.887 | 2.140 |
| EPYC | Alpha | PARDISO, IR 0 | 21/24 | 4.956 | 10.226 | 1.815 | 2.063 |
| EPYC | Alpha | a0e182e | 24/25 | 5.061 | 8.510 | 1.482 | 1.681 |
| EPYC | Alpha | SciPy SuperLU | 18/18 | 1.704 | 43.570 | 10.944 | 25.574 |

Relative to the original native double-precision solver, `circuit_4` was the only regression on both servers. Relative to PARDISO, the alpha lost on `e40r0100` and `bayer01` on both, plus `FEM_3D_thermal2` and `epb2` on Xeon. These are 25 selected cases. The earlier real release tables in the [project README](../../README.md) cover other sets and cannot be chained to these ratios.

| CPU | Cohort | Wins / pairs | Alpha s | Base s | G | W |
|---|---|---:|---:|---:|---:|---:|
| Xeon | Controls | 5/5 | 0.207 | 0.258 | 1.188 | 1.249 |
| Xeon | Challenges | 19/20 | 6.444 | 10.741 | 1.537 | 1.667 |
| EPYC | Controls | 5/5 | 0.160 | 0.192 | 1.159 | 1.201 |
| EPYC | Challenges | 19/20 | 4.901 | 8.318 | 1.576 | 1.697 |

### Time by phase against PARDISO and the original solver

| CPU | Reference | Pairs | Measure | Alpha s | Reference s | G | W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | a0e182e | 25 | Analysis | 3.430 | 6.104 | 1.524 | 1.780 |
| Xeon | a0e182e | 25 | Numeric | 2.855 | 4.445 | 1.226 | 1.557 |
| Xeon | a0e182e | 25 | Solve | 0.377 | 0.422 | 1.098 | 1.119 |
| Xeon | PARDISO | 25 | Analysis | 3.430 | 6.046 | 1.551 | 1.763 |
| Xeon | PARDISO | 25 | Numeric | 2.855 | 4.743 | 1.282 | 1.661 |
| Xeon | PARDISO | 25 | Solve | 0.377 | 0.594 | 1.384 | 1.576 |
| EPYC | a0e182e | 25 | Analysis | 2.494 | 4.368 | 1.504 | 1.751 |
| EPYC | a0e182e | 25 | Numeric | 2.310 | 3.880 | 1.238 | 1.679 |
| EPYC | a0e182e | 25 | Solve | 0.233 | 0.264 | 1.098 | 1.133 |
| EPYC | PARDISO | 25 | Analysis | 2.494 | 5.108 | 1.786 | 2.048 |
| EPYC | PARDISO | 25 | Numeric | 2.310 | 5.135 | 1.824 | 2.223 |
| EPYC | PARDISO | 25 | Solve | 0.233 | 0.577 | 1.809 | 2.480 |

The phase ratios below divide each earlier native time by the alpha time with the same precision request. FP32* uses a separate build of `a0e182e` without its MXCSR guard. The original code changed floating-point control bits in violation of the [Rust intrinsic contract](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_setcsr.html). Removing that guard can change subnormal arithmetic and timing. For the FP64 rows the original code is unchanged.

| CPU | Precision request | Pairs | Analysis G / W | Numeric G / W | Solve G / W | Cold G / W |
|---|---|---:|---:|---:|---:|---:|
| Xeon | FP64 | 25 | 1.524 / 1.780 | 1.226 / 1.557 | 1.098 / 1.119 | 1.460 / 1.654 |
| Xeon | FP32* | 25 | 1.531 / 1.789 | 2.228 / 5.891 | 1.139 / 1.773 | 1.932 / 3.595 |
| EPYC | FP64 | 25 | 1.504 / 1.751 | 1.238 / 1.679 | 1.098 / 1.133 | 1.482 / 1.681 |
| EPYC | FP32* | 25 | 1.498 / 1.773 | 1.989 / 3.116 | 1.182 / 1.696 | 1.718 / 2.369 |

Most of the summed FP32* difference comes from matrices where every timed alpha run used double precision after a fallback decision. On Xeon the guard-disabled baseline mixed request spent 10.735 seconds in numeric factorization on `para-5`, versus 1.368 seconds for baseline FP64. The alpha mixed request used double precision and took 1.137 seconds. This single case accounts for 9.597 seconds of the 15.843 second aggregate numeric gap. Subnormal arithmetic is a possible contributor. These runs did not measure hardware assists or isolate that effect. The next split uses only series where the alpha's reported precision stayed constant. The earlier solver did not expose actual precision.

| CPU | Alpha path | Pairs | Numeric G / W | Alpha numeric s | Base numeric s | Cold G / W |
|---|---|---:|---:|---:|---:|---:|
| Xeon | Retained | 8 | 1.699 / 1.903 | 0.167 | 0.317 | 1.463 / 1.698 |
| Xeon | Fallback | 16 | 2.559 / 6.266 | 2.954 | 18.513 | 2.183 / 3.957 |
| EPYC | Retained | 8 | 1.823 / 2.165 | 0.104 | 0.225 | 1.460 / 1.706 |
| EPYC | Fallback | 16 | 2.062 / 3.187 | 2.285 | 7.282 | 1.807 / 2.385 |

### Stored factor entries and cold time

The first two numeric columns count the sum of the reported L and U entries in millions. The counts indicate storage and work. Peak memory was not measured. Times include analysis and one solve. The inputs include a [strongly unsymmetric pattern](https://sparse.tamu.edu/ATandT/pre2), [device simulation](https://sparse.tamu.edu/VLSI/mosfet2) and a [symmetric pattern with stored zeros](https://sparse.tamu.edu/Schenk_ISEI/para-5). The solver chooses orderings from the input graph and matching. Several of the device cases have very large residuals relative to the right-hand side. See the [accuracy checks](#accuracy-and-rank).

| CPU | Matrix | L+U base, M | L+U alpha, M | Base ms | Alpha ms | PARDISO ms | Base / alpha |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | `pre2` | 122.07 | 99.69 | 2,628.6 | 1,661.9 | 3,043.1 | 1.58 |
| Xeon | `mosfet2` | 42.86 | 34.53 | 487.4 | 242.8 | 421.0 | 2.01 |
| Xeon | `rajat29` | 28.54 | 8.76 | 977.0 | 351.7 | 1,163.4 | 2.78 |
| Xeon | `3D_51448_3D` | 33.77 | 26.43 | 251.2 | 203.1 | 207.7 | 1.24 |
| Xeon | `3D_28984_Tetra` | 14.88 | 7.84 | 133.5 | 83.7 | 114.6 | 1.59 |
| Xeon | `matrix-new_3` | 128.13 | 42.91 | 1,131.9 | 309.5 | 1,118.3 | 3.66 |
| Xeon | `para-5` | 192.08 | 157.55 | 1,957.0 | 1,585.8 | 1,866.6 | 1.23 |
| EPYC | `pre2` | 122.07 | 99.69 | 2,068.6 | 1,357.1 | 2,856.5 | 1.52 |
| EPYC | `mosfet2` | 42.86 | 34.53 | 378.5 | 185.3 | 433.6 | 2.04 |
| EPYC | `rajat29` | 28.54 | 8.76 | 648.4 | 207.7 | 1,015.9 | 3.12 |
| EPYC | `3D_51448_3D` | 33.77 | 26.43 | 176.0 | 125.6 | 206.9 | 1.40 |
| EPYC | `3D_28984_Tetra` | 14.88 | 7.84 | 90.2 | 53.7 | 106.8 | 1.68 |
| EPYC | `matrix-new_3` | 128.13 | 42.91 | 1,015.4 | 232.6 | 1,213.1 | 4.37 |
| EPYC | `para-5` | 192.08 | 157.55 | 1,774.2 | 1,388.0 | 2,069.5 | 1.28 |

Variation over rounds and leave-one-out ranges use the same definitions as for the complex comparison.

| CPU | Round 1 | Round 2 | Round 3 | Omit one G | Omit one W |
|---|---:|---:|---:|---:|---:|
| Xeon | 1.498 / 1.720 | 1.509 / 1.704 | 1.498 / 1.702 | 1.457 to 1.565 | 1.619 to 1.879 |
| EPYC | 1.893 / 2.123 | 1.907 / 2.161 | 1.896 / 2.151 | 1.809 to 1.965 | 1.992 to 2.385 |

## Influence of expensive cases

The three largest time differences in favor of the alpha account for most of the summed advantage on each host. To quantify that concentration, the table removes those three pairs after measurement and recomputes G and W against PARDISO on the rest. No timeout or failed solve is assigned a synthetic time.

| CPU | Class | Omitted matrices | Gap removed, s | Initial gap, s | Wins / pairs left | G | W |
|---|---|---|---:|---:|---:|---:|---:|
| Xeon | complex | `dielFilterV2clx`, `dielFilterV3clx`, `fem_hifreq_circuit` | 13.048 | 15.220 | 16/17 | 1.470 | 1.379 |
| Xeon | real | `pre2`, `rajat29`, `matrix-new_3` | 3.002 | 4.735 | 18/22 | 1.389 | 1.400 |
| EPYC | complex | `dielFilterV2clx`, `fem_hifreq_circuit`, `dielFilterV3clx` | 20.066 | 24.572 | 16/17 | 1.775 | 2.047 |
| EPYC | real | `pre2`, `matrix-new_3`, `rajat29` | 3.288 | 5.769 | 20/22 | 1.717 | 1.760 |

## Refactorization and block solves

These measurements use new numerical values on the same pattern. The reuse subsets contain nine complex and 18 real matrices. All initial and updated solves must pass for a series to qualify. The [protocol](README.md#changes-of-values-and-multiple-right-hand-sides) defines the perturbation, validation and ordering of the block and separate calls. A changed solve is one right-hand side after refactorization.

### Complex

| CPU | Candidate | Reference | Metric | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha | a0e182e | Refactor | 9/9 | 0.965 | 2.569 | 2.156 | 2.662 |
| Xeon | Alpha | PARDISO | Refactor | 8/9 | 0.965 | 1.247 | 1.223 | 1.292 |
| Xeon | Alpha | a0e182e | Changed solve | 9/9 | 0.125 | 0.719 | 5.286 | 5.760 |
| Xeon | Alpha | PARDISO | Changed solve | 9/9 | 0.125 | 0.185 | 1.507 | 1.480 |
| Xeon | Alpha | PARDISO, IR 0 | Changed solve | 0/9 | 0.125 | 0.056 | 0.391 | 0.445 |
| EPYC | Alpha | a0e182e | Refactor | 9/9 | 0.683 | 1.604 | 2.057 | 2.348 |
| EPYC | Alpha | PARDISO | Refactor | 9/9 | 0.683 | 1.527 | 2.373 | 2.237 |
| EPYC | Alpha | a0e182e | Changed solve | 9/9 | 0.103 | 0.483 | 4.390 | 4.684 |
| EPYC | Alpha | PARDISO | Changed solve | 9/9 | 0.103 | 0.207 | 1.894 | 2.012 |
| EPYC | Alpha | PARDISO, IR 0 | Changed solve | 0/9 | 0.103 | 0.069 | 0.545 | 0.669 |

The only complex refactor loss to primary PARDISO was `light_in_tissue` on Xeon, 17.02 versus 16.31 ms. PARDISO with refinement disabled won every updated single-column solve on both hosts. The double-precision alpha computed its backward error inside the solve and reported zero refinement steps on every passing trial. The trial records do not reveal all of PARDISO's internal checks.

### Eight complex right-hand sides

| CPU | Candidate | Reference | Metric | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha | a0e182e | Eight RHS | 9/9 | 0.348 | 5.178 | 12.150 | 14.899 |
| Xeon | Alpha | PARDISO | Eight RHS | 9/9 | 0.348 | 1.113 | 2.989 | 3.204 |
| Xeon | Alpha | PARDISO, IR 0 | Eight RHS | 4/9 | 0.348 | 0.356 | 0.946 | 1.024 |
| Xeon | Alpha | Alpha | Block vs eight calls | 9/9 | 0.348 | 0.909 | 2.506 | 2.616 |
| EPYC | Alpha | a0e182e | Eight RHS | 9/9 | 0.222 | 3.606 | 15.428 | 16.280 |
| EPYC | Alpha | PARDISO | Eight RHS | 9/9 | 0.222 | 0.902 | 4.046 | 4.071 |
| EPYC | Alpha | PARDISO, IR 0 | Eight RHS | 6/9 | 0.222 | 0.282 | 1.199 | 1.272 |
| EPYC | Alpha | Alpha | Block vs eight calls | 9/9 | 0.222 | 0.812 | 3.747 | 3.666 |

Block versus eight calls compares one alpha batch to eight single-column alpha solves of the same columns. Relative to PARDISO with refinement disabled, the block results were mixed. On Xeon the alpha had the shorter sum but won only four pairs. Of the 27 timed block solves per host, all 27 reported two refinement steps with primary PARDISO and zero with either the double-precision alpha or the additional PARDISO configuration. The timing gap includes that difference.

### Real

| CPU | Candidate | Reference | Metric | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha | a0e182e | Refactor | 15/18 | 2.656 | 4.269 | 1.264 | 1.607 |
| Xeon | Alpha | PARDISO | Refactor | 12/18 | 2.656 | 4.216 | 1.352 | 1.587 |
| Xeon | Alpha | a0e182e | Changed solve | 14/18 | 0.302 | 0.367 | 1.153 | 1.215 |
| Xeon | Alpha | PARDISO | Changed solve | 17/18 | 0.302 | 0.507 | 1.458 | 1.679 |
| Xeon | Alpha | PARDISO, IR 0 | Changed solve | 0/18 | 0.302 | 0.114 | 0.350 | 0.378 |
| Xeon | Alpha mixed | a0e182e mixed* | Refactor | 14/18 | 2.643 | 4.906 | 1.355 | 1.856 |
| Xeon | Alpha mixed | a0e182e mixed* | Changed solve | 14/18 | 0.304 | 0.452 | 1.235 | 1.488 |
| EPYC | Alpha | a0e182e | Refactor | 16/18 | 2.199 | 3.670 | 1.313 | 1.669 |
| EPYC | Alpha | PARDISO | Refactor | 16/18 | 2.199 | 4.760 | 2.019 | 2.165 |
| EPYC | Alpha | a0e182e | Changed solve | 18/18 | 0.193 | 0.237 | 1.180 | 1.223 |
| EPYC | Alpha | PARDISO | Changed solve | 18/18 | 0.193 | 0.512 | 2.008 | 2.648 |
| EPYC | Alpha | PARDISO, IR 0 | Changed solve | 2/18 | 0.193 | 0.153 | 0.574 | 0.789 |
| EPYC | Alpha mixed | a0e182e mixed* | Refactor | 13/18 | 2.153 | 3.529 | 1.246 | 1.639 |
| EPYC | Alpha mixed | a0e182e mixed* | Changed solve | 17/18 | 0.191 | 0.290 | 1.261 | 1.514 |

The real double-precision refactor took longer than `a0e182e` on `circuit_4` and `2D_54019_highK` on both hosts, and on `2D_27628_bjtcai` on Xeon. The updated solve was also slower than PARDISO with refinement disabled in most cases.

## Circuit analysis and KLU

Native one-thread analysis improved over `a0e182e` on all eight circuits. KLU still finished analysis first on most of the smaller circuits. The one-thread native workers and KLU share the same single physical core for their respective runs. Eight-thread native versus KLU compares different thread counts. The KLU adapter uses the system SuiteSparse library and its default settings. A failure at any phase removes the complete series from the paired comparison.

| CPU | Candidate | Reference | Metric | Wins / pairs | Candidate s | Reference s | G | W |
|---|---|---|---|---:|---:|---:|---:|---:|
| Xeon | Alpha 1T | a0e182e 1T | Analysis | 8/8 | 0.765 | 1.656 | 1.603 | 2.164 |
| Xeon | Alpha 1T | a0e182e 1T | Numeric | 5/8 | 0.372 | 0.638 | 1.162 | 1.714 |
| Xeon | Alpha 1T | a0e182e 1T | Refactor | 5/8 | 0.334 | 0.593 | 1.169 | 1.775 |
| Xeon | Alpha 1T | a0e182e 1T | Updated solve | 7/8 | 0.137 | 0.171 | 1.085 | 1.251 |
| Xeon | Alpha 1T | KLU | Analysis | 1/7 | 0.587 | 0.552 | 0.655 | 0.941 |
| Xeon | Alpha 1T | KLU | Numeric | 4/7 | 0.266 | 0.557 | 1.191 | 2.092 |
| Xeon | Alpha 1T | KLU | Refactor | 1/7 | 0.239 | 0.248 | 0.615 | 1.037 |
| Xeon | Alpha 1T | KLU | Updated solve | 0/7 | 0.102 | 0.036 | 0.251 | 0.353 |
| Xeon | Alpha | KLU | Analysis | 1/7 | 0.494 | 0.552 | 0.717 | 1.119 |
| Xeon | Alpha | KLU | Numeric | 5/7 | 0.105 | 0.557 | 2.268 | 5.312 |
| Xeon | Alpha | KLU | Refactor | 4/7 | 0.102 | 0.248 | 1.106 | 2.423 |
| Xeon | Alpha | KLU | Updated solve | 0/7 | 0.054 | 0.036 | 0.377 | 0.672 |
| EPYC | Alpha 1T | a0e182e 1T | Analysis | 8/8 | 0.512 | 1.071 | 1.570 | 2.090 |
| EPYC | Alpha 1T | a0e182e 1T | Numeric | 4/8 | 0.255 | 0.419 | 1.140 | 1.642 |
| EPYC | Alpha 1T | a0e182e 1T | Refactor | 8/8 | 0.228 | 0.386 | 1.171 | 1.695 |
| EPYC | Alpha 1T | a0e182e 1T | Updated solve | 6/8 | 0.087 | 0.128 | 1.144 | 1.476 |
| EPYC | Alpha 1T | KLU | Analysis | 3/8 | 0.512 | 0.720 | 0.894 | 1.406 |
| EPYC | Alpha 1T | KLU | Numeric | 6/8 | 0.255 | 7.872 | 2.408 | 30.868 |
| EPYC | Alpha 1T | KLU | Refactor | 2/8 | 0.228 | 6.383 | 1.424 | 28.045 |
| EPYC | Alpha 1T | KLU | Updated solve | 1/8 | 0.087 | 0.081 | 0.357 | 0.939 |
| EPYC | Alpha | KLU | Analysis | 3/8 | 0.405 | 0.720 | 1.017 | 1.779 |
| EPYC | Alpha | KLU | Numeric | 6/8 | 0.083 | 7.872 | 5.435 | 94.899 |
| EPYC | Alpha | KLU | Refactor | 5/8 | 0.080 | 6.383 | 3.074 | 79.972 |
| EPYC | Alpha | KLU | Updated solve | 1/8 | 0.041 | 0.081 | 0.633 | 2.008 |

Median analysis times in milliseconds follow. Xeon KLU did not complete the `rajat24` series in 60 seconds.

| Circuit | Xeon base 1T | Alpha 1T | Alpha 8T | KLU | EPYC base 1T | Alpha 1T | Alpha 8T | KLU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `circuit_3` | 3.29 | 3.09 | 3.19 | 3.04 | 2.49 | 2.39 | 2.49 | 2.70 |
| `memplus` | 9.85 | 7.13 | 7.10 | 5.44 | 6.65 | 4.89 | 4.97 | 4.80 |
| `circuit_4` | 41.33 | 34.85 | 35.46 | 15.90 | 26.84 | 22.26 | 23.03 | 14.37 |
| `dc1` | 78.74 | 45.17 | 38.37 | 20.54 | 47.63 | 27.51 | 23.14 | 14.61 |
| `trans4` | 77.87 | 43.81 | 38.63 | 20.44 | 47.77 | 27.45 | 23.18 | 14.58 |
| `scircuit` | 187.61 | 126.63 | 104.31 | 70.51 | 141.64 | 98.49 | 80.11 | 55.44 |
| `rajat24` | 351.24 | 178.57 | 135.99 | NA | 229.74 | 133.00 | 99.84 | 287.60 |
| `rajat29` | 906.14 | 326.13 | 266.53 | 416.42 | 568.14 | 196.34 | 148.14 | 326.29 |

On EPYC, KLU spent 6.176 of 6.383 refactor seconds on `rajat24`, against 0.0176 seconds for the eight-thread alpha on that case. The large summed ratio depends on this outlier. The next table excludes it from both architectures and uses seven common circuits.

| CPU | Native threads | Measure | Wins / pairs | Alpha s | KLU s | G | W |
|---|---|---|---:|---:|---:|---:|---:|
| Xeon | 1 | Analysis | 1/7 | 0.587 | 0.552 | 0.655 | 0.941 |
| Xeon | 1 | Numeric | 4/7 | 0.266 | 0.557 | 1.191 | 2.092 |
| Xeon | 1 | Refactor | 1/7 | 0.239 | 0.248 | 0.615 | 1.037 |
| Xeon | 1 | Updated solve | 0/7 | 0.102 | 0.036 | 0.251 | 0.353 |
| Xeon | 8 | Analysis | 1/7 | 0.494 | 0.552 | 0.717 | 1.119 |
| Xeon | 8 | Numeric | 5/7 | 0.105 | 0.557 | 2.268 | 5.312 |
| Xeon | 8 | Refactor | 4/7 | 0.102 | 0.248 | 1.106 | 2.423 |
| Xeon | 8 | Updated solve | 0/7 | 0.054 | 0.036 | 0.377 | 0.672 |
| EPYC | 1 | Analysis | 2/7 | 0.379 | 0.433 | 0.788 | 1.141 |
| EPYC | 1 | Numeric | 5/7 | 0.182 | 0.491 | 1.412 | 2.703 |
| EPYC | 1 | Refactor | 1/7 | 0.164 | 0.208 | 0.779 | 1.268 |
| EPYC | 1 | Updated solve | 0/7 | 0.062 | 0.024 | 0.273 | 0.388 |
| EPYC | 8 | Analysis | 2/7 | 0.305 | 0.433 | 0.876 | 1.419 |
| EPYC | 8 | Numeric | 5/7 | 0.063 | 0.491 | 2.965 | 7.750 |
| EPYC | 8 | Refactor | 4/7 | 0.062 | 0.208 | 1.562 | 3.335 |
| EPYC | 8 | Updated solve | 0/7 | 0.031 | 0.024 | 0.459 | 0.781 |

## Mixed precision

FP32-IR is opt-in. The tables count actual precision over the three timed rounds and all recorded stages. For the complex solver a retained mixed run uses single-precision front arithmetic and widens the factors. A retained real BTF run may use single precision on just the dominant block. Changed mode means that both mixed and fallback states occurred within a series. Unscored means no eligible complete series. The overall ratios include the cost of unsuccessful attempts and double retries. The retained-only ratios select cases after measurement and describe that subset only.

### Cold time

| CPU | Input | All mixed | Changed mode | All fallback | Unscored | Mixed request vs FP64, G / W | Retained only, G / W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | complex | 17 | 0 | 5 | 1 | 0.838 / 0.718 (22) | 0.805 / 0.662 (17) |
| Xeon | real | 8 | 1 | 16 | 0 | 0.886 / 0.903 (25) | 0.985 / 1.042 (8) |
| EPYC | complex | 17 | 0 | 5 | 1 | 0.894 / 0.843 (22) | 0.876 / 0.815 (17) |
| EPYC | real | 8 | 1 | 16 | 0 | 0.914 / 0.931 (25) | 0.992 / 1.072 (8) |

On the real suite, `tmt_unsym` changed mode on each server. Against the revised native FP64 default the FP32 request was slower overall. The difference on retained complex cases includes both slower numeric factorization in aggregate and more expensive solves. On retained real cases the faster summed factorization outweighed the extra solve cost, while G for cold time stayed below one. The next table isolates series whose recorded mode never changed, using FP64 time divided by time for a mixed request.

| CPU | Class | Group | Pairs | Numeric G / W | Solve G / W | Cold G / W |
|---|---|---|---:|---:|---:|---:|
| Xeon | complex | Retained | 17 | 0.824 / 0.587 | 0.509 / 0.409 | 0.805 / 0.662 |
| Xeon | complex | Fallback | 5 | 0.909 / 0.906 | 0.998 / 0.993 | 0.962 / 0.946 |
| Xeon | real | Retained | 8 | 0.980 / 1.187 | 0.802 / 0.859 | 0.985 / 1.042 |
| Xeon | real | Fallback | 16 | 0.625 / 0.855 | 1.016 / 1.039 | 0.859 / 0.928 |
| EPYC | complex | Retained | 17 | 0.953 / 0.814 | 0.491 / 0.403 | 0.876 / 0.815 |
| EPYC | complex | Fallback | 5 | 0.908 / 0.879 | 1.008 / 0.990 | 0.961 / 0.932 |
| EPYC | real | Retained | 8 | 0.999 / 1.404 | 0.858 / 0.907 | 0.992 / 1.072 |
| EPYC | real | Fallback | 16 | 0.674 / 0.913 | 1.002 / 0.978 | 0.899 / 0.954 |

### Refactor time

| CPU | Input | All mixed | Changed mode | All fallback | Unscored | Mixed request vs FP64, G / W | Retained only, G / W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | complex | 7 | 2 | 0 | 0 | 0.905 / 0.881 (9) | 0.892 / 0.811 (7) |
| Xeon | real | 3 | 1 | 14 | 0 | 1.032 / 1.005 (18) | 1.254 / 1.460 (3) |
| EPYC | complex | 7 | 2 | 0 | 0 | 0.960 / 0.898 (9) | 0.974 / 0.944 (7) |
| EPYC | real | 3 | 1 | 14 | 0 | 1.090 / 1.021 (18) | 1.680 / 1.872 (3) |

Refactor ratios compare just the updated numeric phase. Analysis and initial factorization have already run. A mode change earlier in the series can affect which implementation performs the update.

## Accuracy and rank

GOLD requires a normwise backward error at most `1e-10` on every solve, including the warmup. The maxima here cover the raw passing samples and, for reuse, all checked right-hand sides. The precision column gives the requested mode.

| CPU | Suite | Precision requested | Passed | Worst backward error |
|---|---|---|---:|---:|
| Xeon | complex cold | double | 22/23 | 1.247e-15 |
| Xeon | complex cold | mixed | 22/23 | 4.269e-13 |
| Xeon | real cold | double | 25/25 | 8.565e-16 |
| Xeon | real cold | mixed | 25/25 | 7.169e-13 |
| Xeon | complex reuse | double | 9/9 | 6.790e-16 |
| Xeon | complex reuse | mixed | 9/9 | 9.970e-13 |
| Xeon | real reuse | double | 18/18 | 8.803e-16 |
| Xeon | real reuse | mixed | 18/18 | 6.309e-13 |
| EPYC | complex cold | double | 22/23 | 1.247e-15 |
| EPYC | complex cold | mixed | 22/23 | 4.269e-13 |
| EPYC | real cold | double | 25/25 | 8.803e-16 |
| EPYC | real cold | mixed | 25/25 | 7.741e-13 |
| EPYC | complex reuse | double | 9/9 | 6.790e-16 |
| EPYC | complex reuse | mixed | 9/9 | 9.970e-13 |
| EPYC | real reuse | double | 18/18 | 8.565e-16 |
| EPYC | real reuse | mixed | 18/18 | 6.309e-13 |

The complex suite has one structural control. [`dwg961a`](https://sparse.tamu.edu/Bai/dwg961a) has rank 705 of 961. Native LU rejected the input. PARDISO reported 256 perturbed pivots and a small backward error. Its raw passes are retained under `residual_only` and excluded from every timing ratio. PARDISO exceeded the backward-error target on `RFdevice` and `kim2`. Full structural rank on the other 22 inputs does not establish numerical nonsingularity. The collection reports numerical ranks of 963 of 1,280 for [`mhd1280a`](https://sparse.tamu.edu/Bai/mhd1280a) and 1,278 of 1,280 for [`mhd1280b`](https://sparse.tamu.edu/Bai/mhd1280b).

Normwise backward error can be small when the solution is large and an individual equation is inaccurate. As a sensitivity check, we additionally required `||A x - b||inf / ||b||inf <= 1e-6` in the warmup and all timed calls. This threshold was chosen after the experiment. Counts show the passing subset of each solver's original GOLD cases. The ratios compare native double precision to primary PARDISO on the intersection after this additional screen.

| CPU | Class | Alpha | Alpha mixed | PARDISO | Alpha wins / pairs | G | W |
|---|---|---:|---:|---:|---:|---:|---:|
| Xeon | complex | 20/22 | 20/22 | 19/20 | 19/19 | 1.596 | 1.812 |
| Xeon | real | 15/25 | 13/25 | 16/25 | 11/15 | 1.458 | 1.608 |
| EPYC | complex | 20/22 | 20/22 | 19/20 | 19/19 | 2.002 | 2.663 |
| EPYC | real | 15/25 | 13/25 | 17/25 | 13/15 | 1.730 | 2.003 |

The complex alpha missed this screen on `mhd1280a` and `RFdevice`. On `sinc12`, the maximum over calls on Xeon was `1.98e-4` for native double precision and `7.61e-8` for primary PARDISO. On EPYC those residuals were `2.60e-4` and `1.09e-7`. PARDISO also passed the extra screen on EPYC `rajat29`, with `3.88e-7` against `1.91e-6` for the alpha. On `mosfet2`, both native double precision and PARDISO produced RHS-relative residuals above `1e18`. Normwise timing results for such cases cannot establish a useful forward solution. Subsequent local checks use a separate [row-by-row residual test](README.md#numerical-refactor-checks).

### PARDISO refinement

For cold solves, C `iparm[7]` was 2 in the primary configuration and 0 in the additional configuration. These counts come from the reported iterations on passing timed solves, excluding warmup. Disabling refinement lost the `sinc12` real case on both hosts.

| CPU | Input | PARDISO configuration | Measured solves | Reported step count (frequency) |
|---|---|---|---:|---:|
| Xeon | complex | primary | 60 | 2 (60) |
| Xeon | complex | iparm[7] = 0 | 60 | 0 (60) |
| Xeon | real | primary | 75 | 2 (75) |
| Xeon | real | iparm[7] = 0 | 72 | 0 (72) |
| EPYC | complex | primary | 60 | 2 (60) |
| EPYC | complex | iparm[7] = 0 | 60 | 0 (60) |
| EPYC | real | primary | 75 | 2 (75) |
| EPYC | real | iparm[7] = 0 | 72 | 0 (72) |

The same pattern held on the reuse suite. Including warmup on each host, the solver-reported counts for all 108 initial, 108 changed and 36 eight-column calls were two for primary PARDISO and zero for either PARDISO with refinement disabled or the double-precision alpha. The native residual check remained inside the solve timer. None of these counts includes the driver’s independent check.

## Cold results by matrix

Each entry is the median time in milliseconds. Base denotes `a0e182e`. A dagger marks a native series that passed only at 120 seconds. ERR denotes a rejected solve, rank a residual pass on the structural control and TO a timeout. The PARDISO columns use the primary refinement configuration.

### Complex inputs

| Matrix | Xeon base | Alpha | PARDISO | EPYC base | Alpha | PARDISO |
|---|---:|---:|---:|---:|---:|---:|
| `qc324` | 3.3 | 2.4 | 4.6 | 2.9 | 2.2 | 3.6 |
| `young1c` | 1.7 | 1.5 | 2.5 | 1.4 | 1.4 | 1.8 |
| `young4c` | 1.7 | 1.5 | 2.4 | 1.4 | 1.4 | 1.9 |
| `dwg961a` | ERR | ERR | rank | ERR | ERR | rank |
| `dwg961b` | 1.9 | 1.9 | 4.2 | 1.6 | 1.5 | 3.7 |
| `mhd1280a` | 12.5 | 11.0 | 8.6 | 9.1 | 8.9 | 7.1 |
| `mhd1280b` | 2.7 | 2.4 | 2.9 | 2.2 | 1.9 | 2.0 |
| `qc2534` | 88.8 | 54.1 | 71.9 | 56.4 | 33.5 | 58.5 |
| `waveguide3D` | 110.2 | 69.8 | 81.4 | 81.2 | 54.3 | 86.6 |
| `light_in_tissue` | 86.6 | 40.3 | 58.5 | 60.7 | 28.3 | 58.2 |
| `Chevron1` | 96.2 | 32.2 | 57.2 | 70.2 | 22.0 | 48.8 |
| `kim1` | 276.9 | 94.6 | 128.1 | 174.1 | 61.7 | 128.6 |
| `fem_filter` | 1,054.5 | 442.7 | 610.9 | 738.8 | 350.5 | 722.9 |
| `RFdevice` | 2,880.8 | 1,716.6 | ERR | 2,069.2 | 1,466.1 | ERR |
| `Chevron2` | 238.8 | 81.9 | 144.7 | 160.9 | 52.4 | 126.4 |
| `vfem` | 1,614.8 | 663.3 | 779.0 | 1,025.8 | 504.8 | 879.9 |
| `mono_500Hz` | 9,256.4 | 3,049.9 | 3,823.4 | 5,695.6 | 2,420.1 | 4,739.3 |
| `Chevron3` | 1,213.5 | 390.1 | 729.5 | 804.5 | 248.7 | 617.4 |
| `dielFilterV3clx` | 14,262.5 | 3,545.0 | 7,457.7 | 8,889.7 | 2,761.1 | 8,384.2 |
| `kim2` | 5,423.3 | 1,757.1 | ERR | 3,567.2 | 1,211.3 | ERR |
| `fem_hifreq_circuit` | 16,702.0† | 4,695.8 | 8,535.1 | 10,408.9 | 3,727.6 | 10,158.3 |
| `dielFilterV2clx` | 20,831.7† | 4,796.5 | 10,092.5 | 13,162.2 | 3,992.5 | 12,005.1 |
| `Chevron4` | 2,562.3 | 787.7 | 1,389.3 | 1,792.3 | 509.9 | 1,322.3 |

### Real inputs

| Matrix | Xeon base | Alpha | PARDISO | EPYC base | Alpha | PARDISO |
|---|---:|---:|---:|---:|---:|---:|
| `circuit_3` | 5.8 | 5.3 | 13.7 | 4.8 | 4.7 | 11.0 |
| `memplus` | 14.7 | 11.9 | 23.7 | 10.8 | 8.9 | 18.7 |
| `epb2` | 53.6 | 50.4 | 44.7 | 43.4 | 39.8 | 41.0 |
| `venkat01` | 117.3 | 78.9 | 107.4 | 75.4 | 52.4 | 97.3 |
| `poisson3Da` | 66.7 | 60.1 | 75.4 | 57.4 | 53.8 | 108.3 |
| `sinc12` | 137.2 | 128.7 | 147.6 | 113.7 | 104.8 | 140.2 |
| `hvdc1` | 28.8 | 21.9 | 27.4 | 21.8 | 15.8 | 20.5 |
| `circuit_4` | 52.1 | 52.9 | 68.8 | 31.2 | 33.4 | 50.7 |
| `2D_27628_bjtcai` | 44.2 | 30.9 | 41.4 | 26.7 | 19.5 | 33.0 |
| `3D_28984_Tetra` | 133.5 | 83.7 | 114.6 | 90.2 | 53.7 | 106.8 |
| `mosfet2` | 487.4 | 242.8 | 421.0 | 378.5 | 185.3 | 433.6 |
| `2D_54019_highK` | 94.4 | 78.3 | 85.7 | 57.0 | 46.8 | 70.8 |
| `bayer01` | 104.3 | 95.9 | 85.5 | 75.4 | 70.7 | 68.8 |
| `dc1` | 96.5 | 52.9 | 117.6 | 59.1 | 31.7 | 88.2 |
| `trans4` | 94.4 | 51.7 | 117.5 | 55.1 | 32.0 | 87.4 |
| `scircuit` | 200.9 | 128.3 | 211.0 | 152.6 | 94.9 | 175.3 |
| `rajat24` | 334.8 | 194.4 | 431.0 | 216.5 | 130.5 | 366.6 |
| `rajat29` | 977.0 | 351.7 | 1,163.4 | 648.4 | 207.7 | 1,015.9 |
| `pre2` | 2,628.6 | 1,661.9 | 3,043.1 | 2,068.6 | 1,357.1 | 2,856.5 |
| `tmt_unsym` | 1,292.2 | 542.3 | 1,321.1 | 891.2 | 328.1 | 1,084.4 |
| `e40r0100` | 90.6 | 79.8 | 51.3 | 65.2 | 56.0 | 39.9 |
| `3D_51448_3D` | 251.2 | 203.1 | 207.7 | 176.0 | 125.6 | 206.9 |
| `FEM_3D_thermal2` | 603.5 | 547.9 | 480.1 | 401.1 | 387.1 | 425.4 |
| `matrix-new_3` | 1,131.9 | 309.5 | 1,118.3 | 1,015.4 | 232.6 | 1,213.1 |
| `para-5` | 1,957.0 | 1,585.8 | 1,866.6 | 1,774.2 | 1,388.0 | 2,069.5 |

## Exclusions

All cold series omitted from primary timed results are listed here. The CSV files contain the error messages.

| CPU | Input | Solver | Outcome | Matrices |
|---|---|---|---|---|
| Xeon | complex | a0e182e | Error | `dwg961a` |
| Xeon | complex | a0e182e | Over 60 s | `fem_hifreq_circuit`, `dielFilterV2clx` |
| Xeon | complex | Alpha | Error | `dwg961a` |
| Xeon | complex | Alpha mixed | Error | `dwg961a` |
| Xeon | complex | PARDISO | Error | `RFdevice`, `kim2` |
| Xeon | complex | PARDISO | Residual only | `dwg961a` |
| Xeon | complex | PARDISO, IR 0 | Error | `RFdevice`, `kim2` |
| Xeon | complex | PARDISO, IR 0 | Residual only | `dwg961a` |
| Xeon | complex | SciPy SuperLU | Error | `dwg961a` |
| Xeon | complex | SciPy SuperLU | Timeout | `fem_filter`, `RFdevice`, `vfem`, `mono_500Hz`, `dielFilterV3clx`, `kim2`, `fem_hifreq_circuit`, `dielFilterV2clx` |
| Xeon | real | PARDISO, IR 0 | Error | `sinc12` |
| Xeon | real | SciPy SuperLU | Timeout | `mosfet2`, `dc1`, `trans4`, `rajat24`, `pre2`, `tmt_unsym`, `FEM_3D_thermal2`, `matrix-new_3`, `para-5` |
| EPYC | complex | a0e182e | Error | `dwg961a` |
| EPYC | complex | Alpha | Error | `dwg961a` |
| EPYC | complex | Alpha mixed | Error | `dwg961a` |
| EPYC | complex | PARDISO | Error | `RFdevice`, `kim2` |
| EPYC | complex | PARDISO | Residual only | `dwg961a` |
| EPYC | complex | PARDISO, IR 0 | Error | `RFdevice`, `kim2` |
| EPYC | complex | PARDISO, IR 0 | Residual only | `dwg961a` |
| EPYC | complex | SciPy SuperLU | Error | `dwg961a` |
| EPYC | complex | SciPy SuperLU | Timeout | `fem_filter`, `RFdevice`, `vfem`, `mono_500Hz`, `dielFilterV3clx`, `kim2`, `fem_hifreq_circuit`, `dielFilterV2clx` |
| EPYC | real | PARDISO, IR 0 | Error | `sinc12` |
| EPYC | real | SciPy SuperLU | Timeout | `mosfet2`, `dc1`, `trans4`, `rajat24`, `pre2`, `matrix-new_3`, `para-5` |

The following reuse series did not qualify.

| CPU | Input | Solver | Outcome | Matrices |
|---|---|---|---|---|
| Xeon | real | KLU | Timeout | `rajat24` |

## Source records

[audit_alpha.py](audit_alpha.py) checks all four pairs of source records together. The input hashes, machine and library metadata, trial order, validation, time limits and performance ratios can be checked without the matrices. Rerunning the numerical experiments requires the matrix files, the pinned source revisions and the [benchmark dependencies](README.md#reproduction).

| CPU | Suite | CSV | Environment | Samples | Start (UTC) | End (UTC) |
|---|---|---|---|---:|---:|---:|
| Xeon | Cold | [Trials](results_alpha_xeon.csv) | [Metadata](bench_env_alpha_xeon.json) | 1182 | 2026-12-29 23:07:37 | 2026-12-29 23:53:23 |
| Xeon | Reuse | [Trials](results_reuse_xeon.csv) | [Metadata](bench_env_reuse_xeon.json) | 708 | 2026-12-29 23:53:26 | 2026-12-30 00:05:22 |
| EPYC | Cold | [Trials](results_alpha_epyc.csv) | [Metadata](bench_env_alpha_epyc.json) | 1189 | 2026-12-29 22:13:46 | 2026-12-29 22:54:45 |
| EPYC | Reuse | [Trials](results_reuse_epyc.csv) | [Metadata](bench_env_reuse_epyc.json) | 708 | 2026-12-29 22:54:48 | 2026-12-29 23:04:27 |
