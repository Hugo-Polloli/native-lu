## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 40.26 | 21.16 | 19.13 | 2.55 | 72.22 | 0.96x / 0.65x / 0.66x (n=42) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.60e-16 | 27.82 | 8.72 | 7.73 | 1.65 | 42.65 | 1.59x / 1.52x / 1.57x (n=42) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 1.60e-16 | 27.68 | 12.80 | 6.72 | 2.01 | 48.42 | 1.40x / 1.05x / 1.83x (n=42) |
| mkl_pardiso_8t | 44/48 | 43/48 | 4 | 8.19e-17 | 36.56 | 11.57 | 10.60 | 2.47 | 59.48 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 7.74e-17 | 42.34 | 11.53 | 10.32 | 3.42 | 71.36 | 1.01x / 1.36x / 1.38x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.45x | 2.43x | 2.47x | 1.54x | 1.69x |
| native_lu_8t_fp32 | 46 | 0.99x | 1.47x | 0.87x | 1.21x | 1.14x |
| mkl_pardiso_8t | 42 | 1.51x | 1.52x | 1.57x | 1.64x | 1.59x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.57x | 1.19x | 1.20x | 1.91x | 1.64x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.69x | 3.39x | 3.41x | 1.94x | 2.15x |
| native_lu_8t_fp32 | 21 | 1.00x | 1.92x | 0.92x | 1.20x | 1.24x |
| mkl_pardiso_8t | 19 | 1.18x | 2.06x | 2.05x | 2.02x | 1.43x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.19x | 1.60x | 1.56x | 2.37x | 1.42x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 68.01 (8/8) | 36.62 (8/8) | 39.54 (8/8) | 59.06 (8/8) | 62.00 (8/8) |
| chem | 7 | 11.77 (7/7) | 10.52 (7/7) | 10.48 (7/7) | 14.86 (6/7) | 8.63 (4/7) |
| circuits | 10 | 36.16 (10/10) | 25.33 (10/10) | 29.46 (10/10) | 43.28 (10/10) | 40.25 (10/10) |
| econ_opt | 6 | 450.93 (6/6) | 177.82 (6/6) | 214.23 (6/6) | 305.68 (3/6) | 315.84 (3/6) |
| power_em_struct | 10 | 32.47 (8/10) | 22.76 (8/10) | 24.90 (8/10) | 34.11 (10/10) | 67.50 (6/10) |
| tcad | 7 | 661.28 (7/7) | 261.20 (7/7) | 342.75 (7/7) | 340.30 (7/7) | 352.17 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.41x | 1.86x | 1.87x | 1.65x | 1.61x |
| chem | 6/7 | 1.73x | 0.99x | 1.05x | 1.23x | 1.59x |
| circuits | 10/10 | 1.78x | 1.52x | 1.71x | 1.72x | 1.71x |
| econ_opt | 3/6 | 1.27x | 1.28x | 1.29x | 1.13x | 1.25x |
| power_em_struct | 8/10 | 1.62x | 2.28x | 2.23x | 1.96x | 1.86x |
| tcad | 7/7 | 1.13x | 1.19x | 1.16x | 1.84x | 1.30x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 5.94 (18/18) | 5.21 (18/18) | 5.31 (18/18) | 9.62 (17/18) | 7.58 (13/18) |
| medium | 19 | 231.73 (17/19) | 102.94 (17/19) | 120.18 (17/19) | 103.36 (16/19) | 136.41 (14/19) |
| large | 11 | 709.60 (11/11) | 341.03 (11/11) | 442.99 (11/11) | 444.36 (11/11) | 442.52 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 1.6 | 1.6 | 1.6 | 3.4 | 3.4 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.3 | 0.2 | 0.2 | 1.6 | 1.5 |
| epb0 | power_em_struct | 1794 | 7764 | 1.0 | 1.0 | 1.2 | 2.6 | 2.6 |
| orsreg_1 | cfd | 2205 | 14133 | 2.5 | 2.0 | 2.3 | 5.6 | 6.4 |
| circuit_1 | circuits | 2624 | 35823 | 2.6 | 2.5 | 2.9 | 8.4 | 6.6 |
| utm3060 | power_em_struct | 3060 | 42211 | 5.8 | 4.7 | 5.9 | 14.3 | 15.7 |
| bayer09 | chem | 3083 | 21216 | 5.8 | 5.7 | 5.7 | 9.5 | 9.7 |
| swang2 | tcad | 3169 | 20841 | 2.7 | 2.7 | 2.5 | 6.1 | 6.6 |
| rdist2 | chem | 3198 | 56934 | 4.7 | 5.1 | 5.1 | 11.6 | 11.7 |
| shyy41 | cfd | 4720 | 20042 | 1.8 | 1.7 | 1.6 | 6.3 | 6.5 |
| add32 | circuits | 4960 | 23884 | 2.3 | 2.3 | 2.4 | 5.3 | 4.9 |
| lhr07 | chem | 7337 | 156508 | 24.6 | 21.3 | 21.0 | FAIL(berr=2.385e-09) | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 10.7 | 10.8 | 10.8 | 9.7 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 33.2 | 26.0 | 26.0 | 36.8 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 12.7 | 12.8 | 12.8 | 10.5 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 159.2 | 65.6 | 54.9 | 81.6 | 91.4 |
| bayer02 | chem | 13935 | 63679 | 21.9 | 17.2 | 16.8 | 16.9 | 14.4 |
| lhr14 | chem | 14270 | 307858 | 39.9 | 31.8 | 31.9 | 45.5 | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 14.3 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 187.5 | 72.3 | 100.4 | 96.8 | 96.9 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 14.3 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 215.9 | 92.0 | 111.6 | 106.4 | 112.3 |
| mark3jac040 | econ_opt | 18289 | 113435 | 139.9 | 61.9 | 71.8 | FAIL(berr=3.658e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 189.7 | 147.2 | 147.3 | 819.9 | 720.6 |
| ex35 | cfd | 19716 | 228208 | 20.9 | 17.9 | 16.8 | 26.2 | 26.5 |
| chipcool1 | power_em_struct | 20082 | 281150 | 170.3 | 56.8 | 59.0 | 67.5 | 72.2 |
| wang3 | tcad | 26064 | 177168 | 174.3 | 58.6 | 50.6 | 57.5 | 56.7 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 199.8 | 119.1 | 118.0 | 363.5 | 309.7 |
| sme3Db | power_em_struct | 29067 | 2081063 | 241.9 | 107.7 | 153.2 | 137.3 | 147.0 |
| onetone2 | circuits | 36057 | 227628 | 126.7 | 52.4 | 51.5 | 45.5 | 44.2 |
| g7jac140 | econ_opt | 41490 | 565956 | 813.3 | 320.7 | 398.7 | 428.6 | 438.8 |
| mark3jac100 | econ_opt | 45769 | 285215 | 423.2 | 152.8 | 176.5 | FAIL(berr=4.223e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 537.0 | 184.8 | 281.8 | 204.5 | 210.2 |
| g7jac180 | econ_opt | 53370 | 747276 | 1268.1 | 492.7 | 640.1 | 626.2 | 639.3 |
| venkat25 | cfd | 62424 | 1717792 | 161.9 | 80.8 | 109.5 | 88.2 | 87.8 |
| venkat50 | cfd | 62424 | 1717792 | 162.3 | 81.1 | 110.7 | 87.5 | 87.3 |
| mark3jac140 | econ_opt | 64089 | 399735 | 637.4 | 229.9 | 267.8 | FAIL(berr=2.344e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 135.0 | 90.3 | 116.4 | 117.7 | 113.2 |
| ASIC_100ks | circuits | 99190 | 578890 | 126.1 | 90.9 | 118.9 | 126.5 | 122.3 |
| rajat23 | circuits | 110355 | 556938 | 102.5 | 88.6 | 87.9 | 104.4 | 104.1 |
| barrier2-2 | tcad | 113076 | 3805068 | 2738.0 | 895.5 | 1366.5 | 1237.0 | 1266.7 |
| dc2 | circuits | 116835 | 766396 | 83.5 | 67.3 | 91.9 | 93.5 | 85.3 |
| trans5 | circuits | 116835 | 766396 | 85.7 | 68.0 | 93.8 | 93.7 | 85.5 |
| matrix-new_3 | tcad | 125329 | 2678750 | 3182.0 | 1048.5 | 1601.5 | 1185.9 | 1263.5 |
| para-5 | tcad | 155924 | 5416358 | 4944.5 | 1795.0 | 2787.4 | 2028.8 | 2035.5 |
| ohne2 | tcad | 181343 | 11063545 | 5101.0 | 1691.2 | 2508.3 | 2458.5 | 2639.1 |
| torso3 | cfd | 259156 | 4429042 | 6351.9 | 1703.3 | 1448.3 | 2629.9 | 2889.4 |
| ASIC_320k | circuits | 321821 | 2635364 | 1317.5 | 448.7 | 555.6 | 509.2 | 488.1 |
