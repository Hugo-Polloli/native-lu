## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 39.90 | 21.22 | 19.23 | 2.57 | 72.24 | 0.95x / 0.65x / 0.65x (n=42) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.48e-16 | 27.68 | 9.44 | 8.49 | 1.71 | 43.21 | 1.57x / 1.40x / 1.42x (n=42) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 1.60e-16 | 27.82 | 13.72 | 7.26 | 2.06 | 48.68 | 1.39x / 0.98x / 1.69x (n=42) |
| mkl_pardiso_8t | 44/48 | 43/48 | 4 | 8.92e-17 | 36.56 | 11.61 | 10.54 | 2.48 | 59.47 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 7.74e-17 | 42.28 | 11.40 | 10.29 | 3.41 | 71.19 | 1.01x / 1.38x / 1.38x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.44x | 2.25x | 2.27x | 1.50x | 1.67x |
| native_lu_8t_fp32 | 46 | 1.00x | 1.45x | 0.86x | 1.20x | 1.13x |
| mkl_pardiso_8t | 42 | 1.51x | 1.40x | 1.42x | 1.59x | 1.57x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.54x | 1.06x | 1.07x | 1.84x | 1.58x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.54x | 3.24x | 3.22x | 1.86x | 2.01x |
| native_lu_8t_fp32 | 21 | 1.00x | 1.89x | 0.91x | 1.17x | 1.21x |
| mkl_pardiso_8t | 19 | 1.10x | 1.93x | 1.88x | 1.92x | 1.33x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.10x | 1.48x | 1.43x | 2.25x | 1.31x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 68.53 (8/8) | 36.01 (8/8) | 38.78 (8/8) | 58.50 (8/8) | 62.23 (8/8) |
| chem | 7 | 11.75 (7/7) | 9.16 (7/7) | 9.18 (7/7) | 14.75 (6/7) | 8.71 (4/7) |
| circuits | 10 | 35.46 (10/10) | 26.59 (10/10) | 30.77 (10/10) | 43.64 (10/10) | 39.98 (10/10) |
| econ_opt | 6 | 454.31 (6/6) | 206.16 (6/6) | 241.99 (6/6) | 305.74 (3/6) | 314.15 (3/6) |
| power_em_struct | 10 | 32.43 (8/10) | 22.88 (8/10) | 24.92 (8/10) | 34.23 (10/10) | 67.33 (6/10) |
| tcad | 7 | 673.40 (7/7) | 272.23 (7/7) | 350.57 (7/7) | 339.97 (7/7) | 348.96 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.49x | 1.74x | 1.74x | 1.60x | 1.62x |
| chem | 6/7 | 2.05x | 0.89x | 0.86x | 1.21x | 1.78x |
| circuits | 10/10 | 1.76x | 1.29x | 1.41x | 1.76x | 1.64x |
| econ_opt | 3/6 | 0.93x | 1.23x | 1.26x | 0.90x | 1.03x |
| power_em_struct | 8/10 | 1.62x | 2.24x | 2.19x | 1.87x | 1.84x |
| tcad | 7/7 | 1.09x | 1.14x | 1.12x | 1.82x | 1.25x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 5.91 (18/18) | 4.92 (18/18) | 5.03 (18/18) | 9.56 (17/18) | 7.55 (13/18) |
| medium | 19 | 232.04 (17/19) | 108.32 (17/19) | 125.52 (17/19) | 103.94 (16/19) | 136.95 (14/19) |
| large | 11 | 715.75 (11/11) | 365.00 (11/11) | 462.44 (11/11) | 445.39 (11/11) | 438.67 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 1.6 | 1.6 | 1.6 | 3.4 | 3.4 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.3 | 0.2 | 0.2 | 1.7 | 1.5 |
| epb0 | power_em_struct | 1794 | 7764 | 1.0 | 1.0 | 1.2 | 2.6 | 2.5 |
| orsreg_1 | cfd | 2205 | 14133 | 2.4 | 2.0 | 2.3 | 5.3 | 6.2 |
| circuit_1 | circuits | 2624 | 35823 | 2.5 | 2.5 | 2.8 | 8.5 | 6.5 |
| utm3060 | power_em_struct | 3060 | 42211 | 5.6 | 4.7 | 5.8 | 13.4 | 15.3 |
| bayer09 | chem | 3083 | 21216 | 5.7 | 5.6 | 5.6 | 9.5 | 9.7 |
| swang2 | tcad | 3169 | 20841 | 2.6 | 2.7 | 2.5 | 6.2 | 6.4 |
| rdist2 | chem | 3198 | 56934 | 5.0 | 4.8 | 4.9 | 11.0 | 11.5 |
| shyy41 | cfd | 4720 | 20042 | 1.8 | 1.6 | 1.7 | 6.3 | 6.5 |
| add32 | circuits | 4960 | 23884 | 2.2 | 2.3 | 2.4 | 5.3 | 4.9 |
| lhr07 | chem | 7337 | 156508 | 23.7 | 16.8 | 16.8 | FAIL(berr=2.385e-09) | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 10.7 | 10.8 | 10.8 | 9.3 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 32.6 | 17.9 | 17.8 | 36.9 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 12.7 | 12.9 | 12.7 | 10.8 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 175.6 | 71.5 | 54.5 | 80.9 | 91.4 |
| bayer02 | chem | 13935 | 63679 | 20.9 | 20.8 | 20.8 | 16.9 | 15.4 |
| lhr14 | chem | 14270 | 307858 | 41.3 | 19.8 | 19.9 | 45.6 | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 14.4 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 184.5 | 73.9 | 100.7 | 96.7 | 96.4 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 15.5 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 214.8 | 110.2 | 126.6 | 106.3 | 112.9 |
| mark3jac040 | econ_opt | 18289 | 113435 | 138.6 | 59.7 | 71.0 | FAIL(berr=5.321e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 191.3 | 149.3 | 148.7 | 826.0 | 723.8 |
| ex35 | cfd | 19716 | 228208 | 20.9 | 13.4 | 13.4 | 26.0 | 28.5 |
| chipcool1 | power_em_struct | 20082 | 281150 | 169.9 | 56.8 | 56.4 | 67.6 | 72.4 |
| wang3 | tcad | 26064 | 177168 | 175.1 | 57.7 | 50.2 | 57.4 | 55.9 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 205.9 | 121.1 | 120.2 | 360.0 | 310.0 |
| sme3Db | power_em_struct | 29067 | 2081063 | 242.2 | 110.3 | 157.8 | 138.1 | 148.3 |
| onetone2 | circuits | 36057 | 227628 | 126.6 | 61.5 | 63.2 | 45.4 | 44.2 |
| g7jac140 | econ_opt | 41490 | 565956 | 844.1 | 396.4 | 471.0 | 428.9 | 432.9 |
| mark3jac100 | econ_opt | 45769 | 285215 | 421.9 | 183.1 | 209.7 | FAIL(berr=3.570e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 528.8 | 190.9 | 284.8 | 202.8 | 208.6 |
| g7jac180 | econ_opt | 53370 | 747276 | 1301.0 | 602.7 | 745.1 | 626.6 | 634.3 |
| venkat25 | cfd | 62424 | 1717792 | 160.9 | 82.1 | 109.4 | 87.6 | 87.9 |
| venkat50 | cfd | 62424 | 1717792 | 158.7 | 81.2 | 112.1 | 89.7 | 88.0 |
| mark3jac140 | econ_opt | 64089 | 399735 | 637.2 | 266.8 | 303.6 | FAIL(berr=1.506e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 135.1 | 104.7 | 137.2 | 117.4 | 112.0 |
| ASIC_100ks | circuits | 99190 | 578890 | 123.8 | 93.7 | 119.5 | 127.0 | 122.7 |
| rajat23 | circuits | 110355 | 556938 | 101.4 | 96.6 | 96.9 | 110.2 | 97.6 |
| barrier2-2 | tcad | 113076 | 3805068 | 2913.2 | 980.6 | 1459.6 | 1233.0 | 1255.5 |
| dc2 | circuits | 116835 | 766396 | 82.1 | 67.0 | 90.9 | 93.5 | 85.2 |
| trans5 | circuits | 116835 | 766396 | 82.0 | 68.8 | 92.8 | 93.6 | 85.9 |
| matrix-new_3 | tcad | 125329 | 2678750 | 3221.7 | 1114.6 | 1672.1 | 1183.9 | 1234.7 |
| para-5 | tcad | 155924 | 5416358 | 5251.4 | 1793.2 | 2673.3 | 2018.9 | 2047.6 |
| ohne2 | tcad | 181343 | 11063545 | 5213.3 | 1920.1 | 2740.2 | 2460.9 | 2654.7 |
| torso3 | cfd | 259156 | 4429042 | 6584.7 | 1860.6 | 1453.4 | 2591.5 | 2869.6 |
| ASIC_320k | circuits | 321821 | 2635364 | 1308.1 | 500.8 | 593.6 | 506.1 | 487.1 |
