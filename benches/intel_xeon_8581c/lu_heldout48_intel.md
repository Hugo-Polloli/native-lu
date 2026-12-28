## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 51.74 | 32.08 | 28.79 | 3.64 | 98.26 | 0.81x / 0.49x / 0.49x (n=43) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.51e-16 | 37.09 | 12.59 | 11.01 | 2.45 | 56.61 | 1.36x / 1.21x / 1.22x (n=43) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 1.60e-16 | 37.02 | 18.83 | 9.78 | 2.83 | 66.16 | 1.17x / 0.83x / 1.40x (n=43) |
| mkl_pardiso_8t | 45/48 | 42/48 | 3 | 7.22e-17 | 44.26 | 13.19 | 11.64 | 2.68 | 67.21 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 6.91e-17 | 52.21 | 12.81 | 11.06 | 4.24 | 81.89 | 0.99x / 1.39x / 1.41x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.39x | 2.55x | 2.62x | 1.49x | 1.74x |
| native_lu_8t_fp32 | 46 | 1.00x | 1.50x | 0.89x | 1.16x | 1.17x |
| mkl_pardiso_8t | 43 | 1.37x | 1.21x | 1.22x | 1.20x | 1.36x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.43x | 0.92x | 0.91x | 1.57x | 1.41x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.59x | 3.76x | 3.96x | 2.03x | 2.28x |
| native_lu_8t_fp32 | 21 | 0.99x | 1.88x | 0.97x | 1.13x | 1.29x |
| mkl_pardiso_8t | 19 | 1.10x | 1.49x | 1.51x | 1.24x | 1.20x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.10x | 1.14x | 1.18x | 1.73x | 1.20x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 92.10 (8/8) | 49.96 (8/8) | 57.15 (8/8) | 67.37 (8/8) | 70.10 (8/8) |
| chem | 7 | 14.85 (7/7) | 13.57 (7/7) | 13.64 (7/7) | 19.61 (7/7) | 10.52 (4/7) |
| circuits | 10 | 55.39 (10/10) | 37.79 (10/10) | 42.74 (10/10) | 56.37 (10/10) | 54.08 (10/10) |
| econ_opt | 6 | 580.00 (6/6) | 215.81 (6/6) | 266.53 (6/6) | 327.07 (3/6) | 322.00 (3/6) |
| power_em_struct | 10 | 42.71 (8/10) | 30.72 (8/10) | 33.94 (8/10) | 39.56 (10/10) | 75.27 (6/10) |
| tcad | 7 | 898.10 (7/7) | 309.82 (7/7) | 460.07 (7/7) | 319.58 (7/7) | 341.60 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.29x | 1.33x | 1.20x | 1.21x | 1.35x |
| chem | 7/7 | 1.57x | 0.92x | 0.95x | 1.14x | 1.44x |
| circuits | 10/10 | 1.56x | 1.25x | 1.37x | 1.53x | 1.49x |
| econ_opt | 3/6 | 1.19x | 1.23x | 1.10x | 0.42x | 1.17x |
| power_em_struct | 8/10 | 1.49x | 1.77x | 1.85x | 1.38x | 1.59x |
| tcad | 7/7 | 1.04x | 0.90x | 0.90x | 1.20x | 1.03x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 7.82 (18/18) | 6.76 (18/18) | 7.13 (18/18) | 12.03 (18/18) | 9.09 (13/18) |
| medium | 19 | 304.66 (17/19) | 136.16 (17/19) | 158.70 (17/19) | 113.67 (16/19) | 145.29 (14/19) |
| large | 11 | 1075.06 (11/11) | 471.79 (11/11) | 655.31 (11/11) | 522.46 (11/11) | 530.64 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 2.3 | 2.3 | 2.3 | 4.0 | 4.1 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.5 | 0.3 | 0.3 | 2.2 | 2.0 |
| epb0 | power_em_struct | 1794 | 7764 | 1.3 | 1.4 | 1.5 | 3.4 | 3.2 |
| orsreg_1 | cfd | 2205 | 14133 | 3.3 | 2.6 | 3.0 | 6.7 | 7.3 |
| circuit_1 | circuits | 2624 | 35823 | 3.9 | 3.5 | 4.0 | 7.9 | 8.0 |
| utm3060 | power_em_struct | 3060 | 42211 | 7.7 | 6.2 | 7.6 | 15.0 | 17.6 |
| bayer09 | chem | 3083 | 21216 | 6.9 | 7.0 | 6.8 | 11.6 | 11.4 |
| swang2 | tcad | 3169 | 20841 | 3.4 | 3.4 | 3.8 | 6.3 | 7.4 |
| rdist2 | chem | 3198 | 56934 | 6.4 | 6.8 | 6.9 | 13.9 | 13.6 |
| shyy41 | cfd | 4720 | 20042 | 2.5 | 2.2 | 2.5 | 7.4 | 8.3 |
| add32 | circuits | 4960 | 23884 | 3.4 | 3.0 | 3.2 | 6.4 | 5.8 |
| lhr07 | chem | 7337 | 156508 | 30.0 | 26.7 | 25.9 | 37.2 [PASS] | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 13.9 | 13.7 | 15.2 | 11.8 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 40.6 | 33.4 | 35.3 | 43.4 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 15.3 | 15.6 | 16.9 | 13.8 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 208.2 | 80.2 | 73.0 | 89.6 | 97.3 |
| bayer02 | chem | 13935 | 63679 | 26.4 | 21.8 | 21.4 | 19.1 | 19.2 |
| lhr14 | chem | 14270 | 307858 | 49.6 | 40.9 | 41.5 | 56.5 [PASS] | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 15.9 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 252.5 | 100.8 | 139.4 | 102.5 | 97.9 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 18.3 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 279.8 | 117.8 | 140.2 | 115.5 | 114.4 |
| mark3jac040 | econ_opt | 18289 | 113435 | 166.4 | 74.1 | 91.8 | FAIL(berr=1.530e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 271.6 | 214.0 | 217.4 | 947.0 | 837.5 |
| ex35 | cfd | 19716 | 228208 | 25.8 | 25.6 | 22.2 | 32.0 | 31.8 |
| chipcool1 | power_em_struct | 20082 | 281150 | 212.4 | 73.8 | 76.3 | 65.9 | 68.3 |
| wang3 | tcad | 26064 | 177168 | 222.4 | 71.5 | 67.1 | 57.4 | 58.7 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 265.9 | 172.1 | 169.6 | 413.2 | 356.5 |
| sme3Db | power_em_struct | 29067 | 2081063 | 342.7 | 158.9 | 208.3 | 152.2 | 156.6 |
| onetone2 | circuits | 36057 | 227628 | 150.1 | 66.3 | 66.7 | 50.3 | 47.6 |
| g7jac140 | econ_opt | 41490 | 565956 | 1097.0 | 352.7 | 464.1 | 460.4 | 445.4 |
| mark3jac100 | econ_opt | 45769 | 285215 | 526.4 | 190.0 | 224.5 | FAIL(berr=2.052e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 750.5 | 235.2 | 364.6 | 177.7 | 184.5 |
| g7jac180 | econ_opt | 53370 | 747276 | 1712.4 | 528.5 | 701.0 | 658.1 | 655.0 |
| venkat25 | cfd | 62424 | 1717792 | 221.7 | 117.7 | 147.1 | 103.9 | 101.9 |
| venkat50 | cfd | 62424 | 1717792 | 231.7 | 128.4 | 164.7 | 111.0 | 107.2 |
| mark3jac140 | econ_opt | 64089 | 399735 | 826.5 | 326.8 | 381.2 | FAIL(berr=1.848e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 214.7 | 138.2 | 170.6 | 158.8 | 159.9 |
| ASIC_100ks | circuits | 99190 | 578890 | 184.3 | 140.0 | 176.4 | 170.8 | 168.5 |
| rajat23 | circuits | 110355 | 556938 | 152.6 | 135.3 | 128.8 | 142.4 | 143.9 |
| barrier2-2 | tcad | 113076 | 3805068 | 3842.6 | 1087.0 | 1936.7 | 1140.3 | 1208.0 |
| dc2 | circuits | 116835 | 766396 | 125.9 | 109.6 | 136.3 | 132.0 | 119.4 |
| trans5 | circuits | 116835 | 766396 | 121.1 | 101.8 | 134.6 | 131.2 | 117.8 |
| matrix-new_3 | tcad | 125329 | 2678750 | 4489.1 | 1133.6 | 1668.2 | 1095.6 | 1156.9 |
| para-5 | tcad | 155924 | 5416358 | 6630.3 | 1907.1 | 3881.2 | 1779.9 | 1857.7 |
| ohne2 | tcad | 181343 | 11063545 | 7321.9 | 2057.0 | 3731.4 | 2398.3 | 2618.4 |
| torso3 | cfd | 259156 | 4429042 | 8998.8 | 2103.8 | 2848.1 | 2531.9 | 2890.8 |
| ASIC_320k | circuits | 321821 | 2635364 | 3192.7 | 868.5 | 1009.6 | 877.2 | 876.6 |
