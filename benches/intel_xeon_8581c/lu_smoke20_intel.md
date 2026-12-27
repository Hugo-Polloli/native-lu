## Benchmark Summary (20 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 20/20 | 20/20 | 0 | 1.48e-16 | 22.93 | 8.94 | 7.34 | 1.31 | 35.46 | 0.91x / 0.58x / 0.60x (n=20) |
| native_lu_8t | 20/20 | 20/20 | 0 | 1.48e-16 | 17.27 | 4.74 | 3.18 | 1.38 | 25.00 | 1.28x / 1.10x / 1.38x (n=20) |
| mkl_pardiso_8t | 20/20 | 20/20 | 0 | 7.48e-17 | 24.24 | 5.23 | 4.39 | 1.27 | 32.13 | 1.00x (ref) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 20 | 1.33x | 1.89x | 2.31x | 0.95x | 1.42x |
| mkl_pardiso_8t | 20 | 1.40x | 1.10x | 1.38x | 0.92x | 1.28x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 4 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_1t | 4 | 1.60x | 2.82x | 2.90x | 1.01x | 1.96x |
| mkl_pardiso_8t | 4 | 0.93x | 0.95x | 0.88x | 0.58x | 0.92x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- |
| cfd | 4 | 22.58 (4/4) | 19.92 (4/4) | 20.96 (4/4) |
| chem | 4 | 58.52 (4/4) | 38.22 (4/4) | 49.03 (4/4) |
| circuits | 4 | 9.69 (4/4) | 9.05 (4/4) | 16.06 (4/4) |
| power_em_struct | 4 | 31.54 (4/4) | 22.52 (4/4) | 30.50 (4/4) |
| tcad | 4 | 138.83 (4/4) | 62.96 (4/4) | 67.98 (4/4) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 4/4 | 1.36x | 0.75x | 1.20x | 1.01x | 1.05x |
| chem | 4/4 | 1.38x | 0.88x | 1.24x | 0.84x | 1.28x |
| circuits | 4/4 | 1.88x | 1.40x | 1.87x | 1.62x | 1.77x |
| power_em_struct | 4/4 | 1.32x | 1.81x | 1.86x | 0.95x | 1.35x |
| tcad | 4/4 | 1.17x | 0.98x | 0.97x | 0.52x | 1.08x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_1t (ms) | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- |
| small | 11 | 11.09 (11/11) | 9.66 (11/11) | 16.05 (11/11) |
| medium | 8 | 159.46 (8/8) | 79.47 (8/8) | 74.96 (8/8) |
| large | 1 | 75.75 (1/1) | 83.95 (1/1) | 75.73 (1/1) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_1t (ms) | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| orsirr_1 | cfd | 1030 | 6858 | 2.4 | 5.4 | 4.5 |
| fpga_dcop_01 | circuits | 1220 | 5892 | 0.7 | 0.6 | 2.5 |
| west2021 | chem | 2021 | 7353 | 2.3 | 2.2 | 5.7 |
| swang1 | tcad | 3169 | 20841 | 3.8 | 3.2 | 7.8 |
| sherman5 | cfd | 3312 | 20793 | 6.1 | 5.8 | 10.2 |
| utm5940 | power_em_struct | 5940 | 83842 | 17.7 | 13.6 | 22.2 |
| sinc12 | tcad | 7500 | 294986 | 386.4 | 183.8 | 164.4 |
| lhr10 | chem | 10672 | 232633 | 59.8 | 44.4 | 58.4 |
| circuit_3 | circuits | 12127 | 48137 | 8.5 | 8.1 | 14.3 |
| garon2 | cfd | 13535 | 390607 | 74.2 | 43.1 | 38.7 |
| TSOPF_RS_b39_c7 | power_em_struct | 14098 | 252446 | 14.4 | 13.8 | 29.6 |
| memplus | circuits | 17758 | 126150 | 20.4 | 17.6 | 24.4 |
| bayer04 | chem | 20545 | 159082 | 121.0 | 73.6 | 56.5 |
| hvdc1 | power_em_struct | 24842 | 159981 | 30.6 | 28.0 | 27.6 |
| epb2 | power_em_struct | 25228 | 175027 | 127.0 | 48.9 | 47.7 |
| wang4 | tcad | 26068 | 177196 | 280.5 | 95.3 | 74.1 |
| g7jac100 | chem | 29610 | 384636 | 717.7 | 292.2 | 307.6 |
| ecl32 | tcad | 51993 | 380415 | 893.1 | 277.9 | 224.3 |
| venkat01 | cfd | 62424 | 1717792 | 241.9 | 116.5 | 107.5 |
| circuit_4 | circuits | 80209 | 307604 | 75.7 | 84.0 | 75.7 |
