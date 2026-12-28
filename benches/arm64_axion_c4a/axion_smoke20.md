## Benchmark Summary (20 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs native_lu_neon_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_neon_8t | 20/20 | 20/20 | 0 | 1.49e-16 | 11.39 | 3.94 | 3.27 | 0.79 | 17.02 | 1.00x (ref) |
| native_lu_scalar_8t | 20/20 | 20/20 | 0 | 1.45e-16 | 11.40 | 4.98 | 4.20 | 0.81 | 18.79 | 0.91x / 0.79x / 0.78x (n=20) |
| klu | 18/20 | 16/20 | 2 | 4.09e-16 | 3.52 | 16.31 | 16.07 | 1.06 | 26.78 | 0.48x / 0.17x / 0.14x (n=18) |
| umfpack | 20/20 | 20/20 | 0 | 5.32e-17 | 8.42 | 31.54 | 30.98 | 3.85 | 48.63 | 0.35x / 0.12x / 0.11x (n=20) |
| scipy_superlu | 20/20 | 20/20 | 0 | 1.41e-16 | - | 97.32 | - | 1.82 | 100.17 | 0.17x / 0.04x / - (n=20) |
| faer_8t | 20/20 | 20/20 | 0 | 1.09e-16 | 16.67 | 42.86 | 35.80 | 1.15 | 72.23 | 0.24x / 0.09x / 0.09x (n=20) |

### 2. `native_lu_neon_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_neon_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_scalar_8t | 20 | 1.00x | 1.26x | 1.28x | 1.03x | 1.10x |
| klu | 18 | 0.40x | 5.95x | 7.19x | 1.65x | 2.09x |
| umfpack | 20 | 0.74x | 8.00x | 9.48x | 4.86x | 2.86x |
| scipy_superlu | 20 | - | 24.69x | - | 2.29x | 5.88x |
| faer_8t | 20 | 1.46x | 10.87x | 10.96x | 1.45x | 4.24x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 3 matrices): `native_lu_neon_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_scalar_8t | 3 | 1.00x | 1.46x | 1.49x | 1.04x | 1.22x |
| klu | 2 | 0.46x | 10.49x | 11.58x | 2.13x | 2.96x |
| umfpack | 3 | 2.18x | 24.76x | 26.07x | 8.42x | 10.32x |
| scipy_superlu | 3 | - | 138.04x | - | 4.51x | 34.10x |
| faer_8t | 3 | 3.30x | 82.78x | 79.10x | 5.60x | 23.34x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cfd | 4 | 11.60 (4/4) | 12.59 (4/4) | 38.46 (4/4) | 25.56 (4/4) | 54.89 (4/4) | 32.95 (4/4) |
| chem | 4 | 24.73 (4/4) | 27.01 (4/4) | 12.48 (3/4) | 38.89 (4/4) | 55.86 (4/4) | 36.84 (4/4) |
| circuits | 4 | 5.55 (4/4) | 5.65 (4/4) | 4.12 (4/4) | 21.46 (4/4) | 71.63 (4/4) | 144.03 (4/4) |
| power_em_struct | 4 | 17.79 (4/4) | 18.27 (4/4) | 22.76 (4/4) | 34.45 (4/4) | 39.47 (4/4) | 44.42 (4/4) |
| tcad | 4 | 50.47 (4/4) | 66.78 (4/4) | 535.74 (3/4) | 369.88 (4/4) | 1163.47 (4/4) | 253.18 (4/4) |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 11 | 6.04 (11/11) | 6.37 (11/11) | 11.16 (11/11) | 13.25 (11/11) | 19.23 (11/11) | 19.19 (11/11) |
| medium | 8 | 62.73 (8/8) | 74.55 (8/8) | 127.90 (6/8) | 217.82 (8/8) | 694.15 (8/8) | 232.91 (8/8) |
| large | 1 | 44.84 (1/1) | 44.82 (1/1) | 34.39 (1/1) | 489.89 (1/1) | 1443.96 (1/1) | 13264.57 (1/1) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| orsirr_1 | cfd | 1030 | 6858 | 1.5 | 1.6 | 2.0 | 2.4 | 3.4 | 2.9 |
| fpga_dcop_01 | circuits | 1220 | 5892 | 0.3 | 0.3 | 0.2 | 0.8 | 1.3 | 0.7 |
| west2021 | chem | 2021 | 7353 | 1.0 | 1.0 | 0.6 | 1.6 | 1.5 | 1.0 |
| swang1 | tcad | 3169 | 20841 | 3.4 | 3.5 | 4.2 | 6.0 | 7.0 | 10.6 |
| sherman5 | cfd | 3312 | 20793 | 3.9 | 4.2 | 5.9 | 6.1 | 8.5 | 6.9 |
| utm5940 | power_em_struct | 5940 | 83842 | 11.0 | 11.7 | 33.9 | 21.5 | 36.3 | 29.2 |
| sinc12 | tcad | 7500 | 294986 | 122.5 | 151.8 | 6758.2 [PASS] | 902.2 | 3221.2 | 429.0 |
| lhr10 | chem | 10672 | 232633 | 34.0 | 35.4 | 55.6 | 41.8 | 43.2 | 66.4 |
| circuit_3 | circuits | 12127 | 48137 | 4.9 | 4.9 | 4.4 | 11.5 | 16.1 | 137.9 |
| garon2 | cfd | 13535 | 390607 | 33.3 | 36.5 | 174.8 | 83.0 | 253.1 | 117.1 |
| TSOPF_RS_b39_c7 | power_em_struct | 14098 | 252446 | 7.5 | 7.6 | 4.8 | 26.3 | 15.7 | 63.5 |
| memplus | circuits | 17758 | 126150 | 12.7 | 13.5 | 8.6 | 48.3 | 846.1 | 327.2 |
| bayer04 | chem | 20545 | 159082 | 48.0 | 47.8 | 54.2 [PASS] | 32.4 | 39.8 | 45.2 |
| hvdc1 | power_em_struct | 24842 | 159981 | 24.8 | 24.5 | 11.7 | 30.8 | 26.4 | 25.5 |
| epb2 | power_em_struct | 25228 | 175027 | 49.1 | 50.8 | 142.6 | 80.7 | 160.9 | 82.2 |
| wang4 | tcad | 26068 | 177196 | 74.1 | 108.4 | 5399.3 | 643.8 | 4345.2 | 554.0 |
| g7jac100 | chem | 29610 | 384636 | 230.0 | 316.9 | FAIL(timeout) | 1061.4 | 3707.0 | 617.9 |
| ecl32 | tcad | 51993 | 380415 | 208.2 | 340.7 | FAIL(timeout) | 5372.8 | 18643.5 | 1627.7 |
| venkat01 | cfd | 62424 | 1717792 | 91.2 | 101.6 | 1045.1 | 355.8 | 1254.1 | 501.2 |
| circuit_4 | circuits | 80209 | 307604 | 44.8 | 44.8 | 34.4 | 489.9 | 1444.0 | 13264.6 |
