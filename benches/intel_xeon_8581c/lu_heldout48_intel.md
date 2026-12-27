## Benchmark Summary (48 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46/48 | 46/48 | 2 | 1.56e-16 | 59.18 | 38.02 | 34.43 | 4.15 | 114.59 | 0.75x / 0.43x / 0.42x (n=43) |
| native_lu_8t | 46/48 | 46/48 | 2 | 1.59e-16 | 42.17 | 16.13 | 14.17 | 2.71 | 66.29 | 1.27x / 0.97x / 0.98x (n=43) |
| native_lu_8t_fp32 | 46/48 | 46/48 | 2 | 1.47e-16 | 42.14 | 23.14 | 12.54 | 3.14 | 76.03 | 1.11x / 0.70x / 1.13x (n=43) |
| mkl_pardiso_8t | 45/48 | 42/48 | 3 | 7.04e-17 | 48.68 | 13.55 | 12.02 | 2.86 | 73.21 | 1.00x (ref) |
| mkl_pardiso_8t_ip24_10 | 38/48 | 38/48 | 10 | 6.91e-17 | 56.89 | 13.50 | 11.56 | 4.53 | 88.63 | 0.99x / 1.36x / 1.39x (n=38) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 46 | 1.40x | 2.36x | 2.43x | 1.53x | 1.73x |
| native_lu_8t_fp32 | 46 | 1.00x | 1.43x | 0.88x | 1.16x | 1.15x |
| mkl_pardiso_8t | 43 | 1.33x | 0.97x | 0.98x | 1.16x | 1.27x |
| mkl_pardiso_8t_ip24_10 | 38 | 1.35x | 0.74x | 0.72x | 1.52x | 1.27x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 21 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 21 | 1.51x | 3.61x | 3.76x | 2.07x | 2.21x |
| native_lu_8t_fp32 | 21 | 1.00x | 1.83x | 0.96x | 1.15x | 1.27x |
| mkl_pardiso_8t | 19 | 1.04x | 1.32x | 1.31x | 1.28x | 1.11x |
| mkl_pardiso_8t_ip24_10 | 19 | 1.04x | 1.01x | 1.01x | 1.73x | 1.11x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| cfd | 8 | 112.08 (8/8) | 58.32 (8/8) | 64.23 (8/8) | 71.90 (8/8) | 76.40 (8/8) |
| chem | 7 | 17.46 (7/7) | 14.09 (7/7) | 13.99 (7/7) | 21.51 (7/7) | 10.87 (4/7) |
| circuits | 10 | 58.76 (10/10) | 44.26 (10/10) | 50.75 (10/10) | 60.20 (10/10) | 56.65 (10/10) |
| econ_opt | 6 | 690.72 (6/6) | 276.22 (6/6) | 335.20 (6/6) | 392.80 (3/6) | 386.49 (3/6) |
| power_em_struct | 10 | 51.11 (8/10) | 36.55 (8/10) | 39.62 (8/10) | 43.18 (10/10) | 84.50 (6/10) |
| tcad | 7 | 1080.87 (7/7) | 373.67 (7/7) | 527.06 (7/7) | 348.24 (7/7) | 365.98 (7/7) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 8/8 | 1.28x | 1.08x | 1.02x | 1.04x | 1.23x |
| chem | 7/7 | 1.80x | 0.69x | 0.72x | 1.08x | 1.53x |
| circuits | 10/10 | 1.48x | 0.92x | 0.98x | 1.52x | 1.36x |
| econ_opt | 3/6 | 1.01x | 1.09x | 1.03x | 0.48x | 1.02x |
| power_em_struct | 8/10 | 1.37x | 1.47x | 1.56x | 1.29x | 1.44x |
| tcad | 7/7 | 0.97x | 0.79x | 0.76x | 1.24x | 0.93x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 18 | 9.17 (18/18) | 7.82 (18/18) | 7.88 (18/18) | 12.61 (18/18) | 9.34 (13/18) |
| medium | 19 | 366.48 (17/19) | 163.60 (17/19) | 191.19 (17/19) | 132.60 (16/19) | 169.59 (14/19) |
| large | 11 | 1184.24 (11/11) | 542.01 (11/11) | 746.63 (11/11) | 548.72 (11/11) | 554.55 (11/11) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) | mkl_pardiso_8t_ip24_10 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radfr1 | chem | 1048 | 13299 | 2.0 | 2.1 | 2.1 | 4.1 | 4.0 |
| fpga_dcop_19 | circuits | 1220 | 5892 | 0.4 | 0.4 | 0.4 | 2.2 | 1.9 |
| epb0 | power_em_struct | 1794 | 7764 | 1.6 | 1.7 | 1.9 | 3.2 | 3.1 |
| orsreg_1 | cfd | 2205 | 14133 | 4.0 | 3.3 | 3.6 | 5.9 | 7.5 |
| circuit_1 | circuits | 2624 | 35823 | 4.3 | 4.3 | 4.6 | 8.8 | 8.3 |
| utm3060 | power_em_struct | 3060 | 42211 | 8.6 | 7.6 | 9.3 | 15.4 | 20.9 |
| bayer09 | chem | 3083 | 21216 | 8.3 | 8.2 | 8.1 | 11.3 | 11.7 |
| swang2 | tcad | 3169 | 20841 | 4.1 | 4.0 | 3.9 | 6.8 | 7.0 |
| rdist2 | chem | 3198 | 56934 | 8.2 | 7.9 | 7.9 | 14.2 | 14.7 |
| shyy41 | cfd | 4720 | 20042 | 3.1 | 2.9 | 2.9 | 7.4 | 8.5 |
| add32 | circuits | 4960 | 23884 | 3.7 | 3.5 | 3.9 | 6.4 | 5.9 |
| lhr07 | chem | 7337 | 156508 | 37.0 | 27.2 | 26.1 | 45.1 [PASS] | FAIL(pardiso_error_-15) |
| bips98_1142 | power_em_struct | 9735 | 40983 | 15.8 | 16.1 | 16.2 | 12.2 | FAIL(pardiso_error_-15) |
| lhr11 | chem | 10964 | 233741 | 47.8 | 29.1 | 28.6 | 51.8 | FAIL(pardiso_error_-15) |
| bips98_1450 | power_em_struct | 11305 | 44678 | 18.8 | 19.2 | 18.9 | 13.5 | FAIL(pardiso_error_-15) |
| cage10 | cfd | 11397 | 150645 | 286.5 | 114.0 | 81.6 | 104.5 | 109.3 |
| bayer02 | chem | 13935 | 63679 | 31.6 | 32.5 | 32.7 | 21.0 | 20.2 |
| lhr14 | chem | 14270 | 307858 | 64.5 | 30.9 | 31.7 | 65.6 [PASS] | FAIL(pardiso_error_-15) |
| bips07_1998 | power_em_struct | 15066 | 62198 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 18.1 | FAIL(pardiso_error_-15) |
| ex11 | cfd | 16614 | 1096948 | 305.8 | 124.0 | 164.7 | 121.4 | 117.4 |
| bips07_2476 | power_em_struct | 16861 | 66498 | FAIL(crash) | FAIL(crash) | FAIL(crash) | 21.1 [PASS] | FAIL(pardiso_error_-15) |
| g7jac060 | econ_opt | 17730 | 203316 | 335.4 | 151.5 | 182.3 | 141.6 | 139.8 |
| mark3jac040 | econ_opt | 18289 | 113435 | 209.1 | 89.6 | 108.4 | FAIL(berr=2.167e-10) | FAIL(pardiso_error_-15) |
| TSOPF_RS_b678_c1 | power_em_struct | 18696 | 4396289 | 330.9 | 250.6 | 253.4 | 1133.7 | 982.2 |
| ex35 | cfd | 19716 | 228208 | 31.5 | 21.7 | 21.4 | 36.5 | 36.0 |
| chipcool1 | power_em_struct | 20082 | 281150 | 263.4 | 84.4 | 87.5 | 77.5 | 78.5 |
| wang3 | tcad | 26064 | 177168 | 277.8 | 91.0 | 78.1 | 68.7 | 69.1 |
| TSOPF_RS_b300_c2 | power_em_struct | 28338 | 2943887 | 319.4 | 202.1 | 203.4 | 480.2 | 415.6 |
| sme3Db | power_em_struct | 29067 | 2081063 | 406.7 | 190.1 | 242.6 | 173.5 | 174.3 |
| onetone2 | circuits | 36057 | 227628 | 187.9 | 101.8 | 105.1 | 61.6 | 57.8 |
| g7jac140 | econ_opt | 41490 | 565956 | 1317.4 | 512.1 | 620.2 | 547.0 | 533.5 |
| mark3jac100 | econ_opt | 45769 | 285215 | 610.1 | 244.0 | 283.1 | FAIL(berr=3.238e-08) | FAIL(pardiso_error_-15) |
| 3D_51448_3D | tcad | 51448 | 1056610 | 893.2 | 259.3 | 437.8 | 209.7 | 221.5 |
| g7jac180 | econ_opt | 53370 | 747276 | 2083.5 | 735.7 | 979.4 | 782.2 | 773.9 |
| venkat25 | cfd | 62424 | 1717792 | 266.5 | 135.9 | 176.4 | 117.2 | 118.1 |
| venkat50 | cfd | 62424 | 1717792 | 264.0 | 135.8 | 175.9 | 117.2 | 114.5 |
| mark3jac140 | econ_opt | 64089 | 399735 | 924.9 | 355.8 | 417.5 | FAIL(berr=1.353e-08) | FAIL(pardiso_error_-15) |
| rajat16 | circuits | 94294 | 641159 | 216.2 | 170.2 | 209.3 | 168.7 | 168.2 |
| ASIC_100ks | circuits | 99190 | 578890 | 195.4 | 143.2 | 186.4 | 175.8 | 179.5 |
| rajat23 | circuits | 110355 | 556938 | 157.6 | 155.5 | 164.5 | 152.6 | 146.5 |
| barrier2-2 | tcad | 113076 | 3805068 | 4624.1 | 1319.8 | 2245.0 | 1177.5 | 1251.5 |
| dc2 | circuits | 116835 | 766396 | 134.4 | 111.3 | 146.0 | 142.6 | 127.3 |
| trans5 | circuits | 116835 | 766396 | 129.2 | 113.6 | 149.0 | 145.0 | 126.1 |
| matrix-new_3 | tcad | 125329 | 2678750 | 5237.4 | 1349.1 | 1950.2 | 1109.1 | 1207.1 |
| para-5 | tcad | 155924 | 5416358 | 8291.4 | 2328.8 | 4435.3 | 1912.6 | 1999.6 |
| ohne2 | tcad | 181343 | 11063545 | 8358.3 | 2600.1 | 4321.9 | 2555.8 | 2731.9 |
| torso3 | cfd | 259156 | 4429042 | 10305.5 | 2426.0 | 3176.5 | 2559.3 | 2945.6 |
| ASIC_320k | circuits | 321821 | 2635364 | 3211.9 | 945.8 | 1079.7 | 888.6 | 883.1 |
