## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 55.25 | 36.65 | 33.09 | 4.46 | 109.69 | 0.81x / 0.49x / 0.47x (n=43) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.46e-16 | 40.16 | 16.69 | 14.41 | 2.86 | 65.51 | 1.32x / 1.03x / 1.03x (n=43) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 2.50e-16 | 40.66 | 21.16 | 12.23 | 4.80 | 75.41 | 1.14x / 0.80x / 1.21x (n=43) |
| mkl_pardiso_8t | 45/48 | 42/48 | 3 | 8.73e-17 | 49.48 | 15.04 | 12.82 | 3.09 | 75.55 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 6.91e-17 | 57.71 | 14.43 | 12.08 | 4.82 | 90.83 | 1.00x / 1.38x / 1.42x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.38x | 2.20x | 2.30x | 1.56x | 1.67x |
| native_lu_8t_fp32 | 46 | 1.01x | 1.27x | 0.85x | 1.68x | 1.15x |
| mkl_pardiso_8t | 43 | 1.42x | 1.03x | 1.03x | 1.19x | 1.32x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.44x | 0.76x | 0.74x | 1.53x | 1.32x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.50x | 3.27x | 3.50x | 2.09x | 2.13x |
| native_lu_8t_fp32 | 21 | 1.01x | 1.49x | 0.88x | 2.10x | 1.26x |
| mkl_pardiso_8t | 19 | 1.06x | 1.20x | 1.20x | 1.24x | 1.07x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.06x | 0.91x | 0.93x | 1.69x | 1.07x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 107.59 (8/8) | 57.67 (8/8) | 65.35 (8/8) | 75.44 (8/8) | 77.80 (8/8) |
| chem | 7 | 16.66 (7/7) | 13.90 (7/7) | 13.99 (7/7) | 22.60 (7/7) | 12.46 (4/7) |
| circuits | 10 | 56.13 (10/10) | 42.29 (10/10) | 49.46 (10/10) | 62.02 (10/10) | 58.73 (10/10) |
| econ_opt | 6 | 645.81 (6/6) | 268.04 (6/6) | 276.83 (6/6) | 385.82 (3/6) | 370.74 (3/6) |
| power_em_struct | 10 | 48.77 (8/10) | 36.05 (8/10) | 39.69 (8/10) | 45.85 (10/10) | 86.37 (6/10) |
| tcad | 7 | 1062.30 (7/7) | 394.85 (7/7) | 597.47 (7/7) | 340.37 (7/7) | 359.34 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.38x | 1.11x | 1.06x | 1.18x | 1.31x |
| chem | 7/7 | 1.91x | 0.79x | 0.79x | 1.14x | 1.63x |
| circuits | 10/10 | 1.61x | 1.02x | 1.06x | 1.46x | 1.47x |
| econ_opt | 3/6 | 1.04x | 1.05x | 1.02x | 0.47x | 1.02x |
| power_em_struct | 8/10 | 1.47x | 1.69x | 1.76x | 1.34x | 1.55x |
| tcad | 7/7 | 1.00x | 0.71x | 0.68x | 1.24x | 0.86x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 8.75 (18/18) | 7.55 (18/18) | 7.79 (18/18) | 14.03 (18/18) | 10.42 (13/18) |
| medium | 19 | 351.79 (17/19) | 163.94 (17/19) | 186.32 (17/19) | 132.31 (16/19) | 168.96 (14/19) |
| large | 11 | 1134.08 (11/11) | 544.92 (11/11) | 765.60 (11/11) | 525.71 (11/11) | 532.70 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 2.0 | 2.0 | 2.0 | 4.8 | 4.8 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.5 | 0.4 | 0.4 | 2.5 | 2.4 |
| epb0 | power_em_struct | 1794 | 7764 | 1.5 | 1.5 | 1.8 | 3.9 | 3.4 |
| orsreg_1 | cfd | 2205 | 14133 | 3.8 | 3.1 | 3.5 | 7.3 | 7.9 |
| circuit_1 | circuits | 2624 | 35823 | 4.0 | 4.0 | 4.6 | 9.5 | 8.9 |
| utm3060 | power_em_struct | 3060 | 42211 | 8.7 | 7.4 | 9.3 | 17.1 | 21.1 |
| bayer09 | chem | 3083 | 21216 | 7.9 | 7.9 | 8.0 | 13.6 | 13.9 |
| swang2 | tcad | 3169 | 20841 | 3.9 | 3.9 | 3.8 | 8.0 | 8.3 |
| rdist2 | chem | 3198 | 56934 | 8.2 | 7.7 | 7.5 | 15.2 | 15.9 |
| shyy41 | cfd | 4720 | 20042 | 2.9 | 2.8 | 2.8 | 9.0 | 9.6 |
| add32 | circuits | 4960 | 23884 | 3.5 | 3.7 | 3.9 | 7.8 | 6.9 |
| lhr07 | chem | 7337 | 156508 | 33.7 | 26.6 | 25.9 | 44.3 [PASS] | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 14.5 | 16.0 | 15.5 | 13.8 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 47.9 | 29.3 | 29.3 | 50.7 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 16.5 | 18.0 | 17.7 | 15.4 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 280.0 | 105.9 | 86.6 | 106.0 | 107.5 |
| bayer02 | chem | 13935 | 63679 | 27.7 | 33.9 | 35.5 | 21.6 | 22.5 |
| lhr14 | chem | 14270 | 307858 | 60.1 | 30.9 | 31.3 | 63.1 [PASS] | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 19.1 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 287.5 | 115.5 | 166.5 | 117.2 | 119.6 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 22.8 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 306.5 | 150.6 | 152.2 | 136.7 | 128.5 |
| mark3jac040 | econ_opt | 18289 | 113435 | 193.1 | 88.1 | 92.5 | FAIL(berr=1.756e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 321.9 | 251.0 | 255.1 | 1110.7 | 976.6 |
| ex35 | cfd | 19716 | 228208 | 32.4 | 21.4 | 23.2 | 40.2 | 36.0 |
| chipcool1 | power_em_struct | 20082 | 281150 | 242.9 | 87.6 | 93.1 | 74.4 | 80.8 |
| wang3 | tcad | 26064 | 177168 | 254.9 | 91.4 | 86.7 | 65.2 | 68.0 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 322.7 | 208.8 | 206.2 | 481.7 | 419.8 |
| sme3Db | power_em_struct | 29067 | 2081063 | 394.4 | 192.2 | 274.4 | 168.9 | 174.1 |
| onetone2 | circuits | 36057 | 227628 | 175.8 | 105.5 | 102.9 | 61.3 | 58.1 |
| g7jac140 | econ_opt | 41490 | 565956 | 1261.8 | 495.4 | 474.1 | 543.2 | 522.3 |
| mark3jac100 | econ_opt | 45769 | 285215 | 574.7 | 231.8 | 261.3 | FAIL(berr=2.478e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 957.5 | 287.0 | 519.7 | 208.1 | 215.2 |
| g7jac180 | econ_opt | 53370 | 747276 | 1990.0 | 725.0 | 691.3 | 773.4 | 759.5 |
| venkat25 | cfd | 62424 | 1717792 | 257.6 | 140.6 | 194.2 | 114.0 | 119.8 |
| venkat50 | cfd | 62424 | 1717792 | 259.9 | 141.7 | 186.4 | 117.9 | 119.8 |
| mark3jac140 | econ_opt | 64089 | 399735 | 849.5 | 335.5 | 373.2 | FAIL(berr=1.231e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 201.8 | 160.4 | 196.6 | 168.7 | 164.0 |
| ASIC_100ks | circuits | 99190 | 578890 | 191.7 | 133.4 | 172.8 | 176.2 | 179.9 |
| rajat23 | circuits | 110355 | 556938 | 155.7 | 150.8 | 147.7 | 145.4 | 142.3 |
| barrier2-2 | tcad | 113076 | 3805068 | 5050.0 | 1589.6 | 2637.5 | 1167.6 | 1265.3 |
| dc2 | circuits | 116835 | 766396 | 125.5 | 107.5 | 151.6 | 138.6 | 127.0 |
| trans5 | circuits | 116835 | 766396 | 123.8 | 102.8 | 158.9 | 139.6 | 126.8 |
| matrix-new_3 | tcad | 125329 | 2678750 | 5166.8 | 1427.6 | 2830.0 | 1022.1 | 1092.2 |
| para-5 | tcad | 155924 | 5416358 | 8147.8 | 2502.4 | 4368.8 | 1773.7 | 1852.2 |
| ohne2 | tcad | 181343 | 11063545 | 7603.1 | 2587.9 | 4908.3 | 2318.5 | 2501.7 |
| torso3 | cfd | 259156 | 4429042 | 9451.9 | 2649.1 | 2754.1 | 2382.6 | 2667.3 |
| ASIC_320k | circuits | 321821 | 2635364 | 2792.7 | 906.3 | 993.7 | 866.5 | 848.3 |
