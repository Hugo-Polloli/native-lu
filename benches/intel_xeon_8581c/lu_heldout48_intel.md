## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 59.45 | 37.42 | 33.85 | 3.96 | 114.10 | 0.78x / 0.47x / 0.46x (n=43) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.36e-16 | 42.67 | 15.76 | 13.78 | 2.62 | 66.22 | 1.32x / 1.08x / 1.09x (n=43) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 1.60e-16 | 42.14 | 22.41 | 12.15 | 3.03 | 75.20 | 1.16x / 0.78x / 1.24x (n=43) |
| mkl_pardiso_8t | 45/48 | 42/48 | 3 | 7.22e-17 | 50.09 | 14.84 | 12.82 | 2.95 | 76.01 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 6.91e-17 | 58.59 | 14.39 | 12.19 | 4.54 | 91.78 | 0.99x / 1.38x / 1.40x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.39x | 2.38x | 2.46x | 1.51x | 1.72x |
| native_lu_8t_fp32 | 46 | 0.99x | 1.42x | 0.88x | 1.16x | 1.14x |
| mkl_pardiso_8t | 43 | 1.36x | 1.08x | 1.09x | 1.23x | 1.32x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.37x | 0.81x | 0.79x | 1.57x | 1.33x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.49x | 3.65x | 3.82x | 2.03x | 2.20x |
| native_lu_8t_fp32 | 21 | 0.99x | 1.83x | 0.96x | 1.14x | 1.26x |
| mkl_pardiso_8t | 19 | 1.00x | 1.34x | 1.36x | 1.34x | 1.10x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.00x | 1.04x | 1.04x | 1.75x | 1.10x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 110.73 (8/8) | 58.31 (8/8) | 63.03 (8/8) | 74.34 (8/8) | 79.11 (8/8) |
| chem | 7 | 18.57 (7/7) | 14.67 (7/7) | 14.33 (7/7) | 23.44 (7/7) | 12.29 (4/7) |
| circuits | 10 | 58.06 (10/10) | 43.14 (10/10) | 49.20 (10/10) | 61.28 (10/10) | 58.92 (10/10) |
| econ_opt | 6 | 679.04 (6/6) | 289.42 (6/6) | 343.08 (6/6) | 381.03 (3/6) | 377.07 (3/6) |
| power_em_struct | 10 | 50.00 (8/10) | 35.74 (8/10) | 38.98 (8/10) | 46.48 (10/10) | 86.90 (6/10) |
| tcad | 7 | 1060.08 (7/7) | 364.50 (7/7) | 510.70 (7/7) | 348.04 (7/7) | 369.60 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.31x | 1.13x | 1.14x | 1.09x | 1.27x |
| chem | 7/7 | 1.86x | 0.78x | 0.78x | 1.20x | 1.60x |
| circuits | 10/10 | 1.53x | 1.04x | 1.08x | 1.56x | 1.42x |
| econ_opt | 3/6 | 0.87x | 1.12x | 1.06x | 0.47x | 0.94x |
| power_em_struct | 8/10 | 1.48x | 1.74x | 1.84x | 1.50x | 1.58x |
| tcad | 7/7 | 0.95x | 0.85x | 0.80x | 1.24x | 0.95x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 9.47 (18/18) | 8.00 (18/18) | 8.04 (18/18) | 14.43 (18/18) | 10.88 (13/18) |
| medium | 19 | 356.80 (17/19) | 163.78 (17/19) | 186.71 (17/19) | 131.00 (16/19) | 166.62 (14/19) |
| large | 11 | 1149.97 (11/11) | 519.23 (11/11) | 716.02 (11/11) | 522.18 (11/11) | 533.99 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 2.8 | 2.7 | 2.2 | 5.1 | 5.0 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.5 | 0.4 | 0.4 | 2.6 | 2.5 |
| epb0 | power_em_struct | 1794 | 7764 | 1.6 | 1.6 | 1.9 | 4.1 | 4.0 |
| orsreg_1 | cfd | 2205 | 14133 | 4.0 | 3.4 | 3.8 | 7.4 | 9.2 |
| circuit_1 | circuits | 2624 | 35823 | 4.3 | 4.4 | 4.8 | 10.5 | 9.5 |
| utm3060 | power_em_struct | 3060 | 42211 | 9.1 | 7.4 | 9.6 | 17.8 | 22.1 |
| bayer09 | chem | 3083 | 21216 | 8.6 | 8.4 | 8.5 | 13.6 | 13.9 |
| swang2 | tcad | 3169 | 20841 | 4.1 | 4.2 | 4.0 | 8.0 | 8.6 |
| rdist2 | chem | 3198 | 56934 | 8.5 | 8.2 | 8.1 | 16.5 | 15.3 |
| shyy41 | cfd | 4720 | 20042 | 3.1 | 3.0 | 2.9 | 9.3 | 9.9 |
| add32 | circuits | 4960 | 23884 | 3.7 | 3.8 | 4.0 | 7.9 | 7.3 |
| lhr07 | chem | 7337 | 156508 | 36.7 | 26.7 | 26.6 | 45.4 [PASS] | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 15.7 | 16.5 | 16.4 | 13.8 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 49.9 | 28.9 | 29.7 | 51.7 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 18.3 | 19.1 | 19.0 | 15.1 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 281.0 | 112.2 | 84.6 | 104.4 | 109.1 |
| bayer02 | chem | 13935 | 63679 | 31.9 | 31.9 | 33.2 | 22.5 | 21.5 |
| lhr14 | chem | 14270 | 307858 | 64.6 | 31.7 | 31.8 | 64.3 [PASS] | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 20.9 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 299.1 | 122.0 | 159.0 | 118.6 | 116.9 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 21.2 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 340.6 | 165.1 | 201.7 | 135.7 | 135.1 |
| mark3jac040 | econ_opt | 18289 | 113435 | 183.6 | 86.2 | 98.2 | FAIL(berr=3.276e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 292.6 | 233.9 | 246.6 | 1140.5 | 927.5 |
| ex35 | cfd | 19716 | 228208 | 31.4 | 22.2 | 20.6 | 34.1 | 37.8 |
| chipcool1 | power_em_struct | 20082 | 281150 | 259.7 | 86.1 | 84.9 | 78.1 | 77.0 |
| wang3 | tcad | 26064 | 177168 | 269.5 | 89.4 | 74.8 | 69.5 | 72.6 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 308.9 | 189.9 | 192.2 | 464.0 | 397.9 |
| sme3Db | power_em_struct | 29067 | 2081063 | 393.6 | 182.1 | 233.0 | 169.9 | 173.2 |
| onetone2 | circuits | 36057 | 227628 | 182.4 | 95.0 | 94.7 | 59.7 | 58.0 |
| g7jac140 | econ_opt | 41490 | 565956 | 1308.7 | 532.3 | 633.0 | 535.2 | 526.5 |
| mark3jac100 | econ_opt | 45769 | 285215 | 612.2 | 261.7 | 303.2 | FAIL(berr=1.301e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 876.5 | 259.8 | 405.6 | 203.2 | 211.1 |
| g7jac180 | econ_opt | 53370 | 747276 | 2061.7 | 760.9 | 975.4 | 761.8 | 753.8 |
| venkat25 | cfd | 62424 | 1717792 | 258.1 | 133.2 | 166.6 | 113.8 | 110.6 |
| venkat50 | cfd | 62424 | 1717792 | 260.5 | 134.9 | 170.3 | 112.2 | 110.9 |
| mark3jac140 | econ_opt | 64089 | 399735 | 948.9 | 389.7 | 439.7 | FAIL(berr=1.848e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 211.1 | 167.3 | 202.7 | 160.9 | 157.8 |
| ASIC_100ks | circuits | 99190 | 578890 | 187.8 | 138.1 | 177.0 | 166.7 | 170.4 |
| rajat23 | circuits | 110355 | 556938 | 155.8 | 150.9 | 148.4 | 140.0 | 141.1 |
| barrier2-2 | tcad | 113076 | 3805068 | 4504.7 | 1218.0 | 2099.1 | 1133.0 | 1185.7 |
| dc2 | circuits | 116835 | 766396 | 126.7 | 108.0 | 143.5 | 133.6 | 121.1 |
| trans5 | circuits | 116835 | 766396 | 124.9 | 107.1 | 147.9 | 133.2 | 127.0 |
| matrix-new_3 | tcad | 125329 | 2678750 | 5090.6 | 1276.5 | 2011.1 | 1067.8 | 1157.9 |
| para-5 | tcad | 155924 | 5416358 | 8011.9 | 2256.2 | 4270.2 | 1853.4 | 1940.9 |
| ohne2 | tcad | 181343 | 11063545 | 8357.7 | 2486.6 | 4193.7 | 2438.2 | 2667.2 |
| torso3 | cfd | 259156 | 4429042 | 10170.5 | 2362.9 | 2841.3 | 2494.8 | 2827.7 |
| ASIC_320k | circuits | 321821 | 2635364 | 3045.9 | 889.8 | 1045.2 | 863.0 | 858.0 |
