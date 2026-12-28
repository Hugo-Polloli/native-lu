## Benchmark Summary (116 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs native_lu_neon_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_neon_8t | 113/116 | 113/116 | 3 | 1.80e-16 | 38.76 | 10.67 | 9.39 | 2.10 | 56.27 | 1.00x (ref) |
| native_lu_scalar_8t | 113/116 | 113/116 | 3 | 1.78e-16 | 38.80 | 14.77 | 13.22 | 2.15 | 63.99 | 0.88x / 0.72x / 0.71x (n=113) |
| klu | 84/116 | 73/116 | 32 | 6.98e-16 | 7.52 | 48.21 | 47.46 | 2.37 | 74.23 | 0.39x / 0.10x / 0.09x (n=84) |
| umfpack | 105/116 | 105/116 | 11 | 8.01e-17 | 22.70 | 87.07 | 86.04 | 10.12 | 143.78 | 0.32x / 0.10x / 0.09x (n=105) |
| scipy_superlu | 97/116 | 97/116 | 19 | 1.37e-16 | - | 209.45 | - | 3.63 | 214.97 | 0.19x / 0.03x / - (n=97) |
| faer_8t | 103/116 | 103/116 | 13 | 1.40e-16 | 33.32 | 102.95 | 87.54 | 2.83 | 156.32 | 0.30x / 0.09x / 0.09x (n=103) |

### 2. `native_lu_neon_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_neon_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_scalar_8t | 113 | 1.00x | 1.38x | 1.41x | 1.02x | 1.14x |
| klu | 84 | 0.35x | 9.93x | 11.48x | 1.89x | 2.59x |
| umfpack | 105 | 0.69x | 10.23x | 11.54x | 5.66x | 3.09x |
| scipy_superlu | 97 | - | 30.03x | - | 2.32x | 5.38x |
| faer_8t | 103 | 1.02x | 11.25x | 10.86x | 1.57x | 3.29x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 39 matrices): `native_lu_neon_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_scalar_8t | 38 | 1.00x | 1.51x | 1.54x | 1.02x | 1.19x |
| klu | 22 | 0.43x | 14.02x | 15.54x | 2.21x | 2.63x |
| umfpack | 31 | 1.47x | 15.27x | 16.33x | 6.87x | 5.62x |
| scipy_superlu | 24 | - | 57.32x | - | 2.95x | 8.38x |
| faer_8t | 28 | 1.11x | 17.19x | 16.02x | 2.36x | 4.53x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cfd | 26 | 49.80 (25/26) | 58.14 (25/26) | 167.32 (17/26) | 140.44 (24/26) | 224.19 (22/26) | 163.74 (25/26) |
| chem | 22 | 39.39 (22/22) | 42.80 (22/22) | 30.06 (17/22) | 66.89 (22/22) | 107.14 (22/22) | 62.33 (22/22) |
| circuits | 30 | 41.97 (30/30) | 44.11 (30/30) | 33.23 (25/30) | 89.61 (25/30) | 157.41 (23/30) | 108.59 (21/30) |
| power_em_struct | 21 | 69.60 (19/21) | 75.27 (19/21) | 97.70 (16/21) | 185.45 (19/21) | 237.24 (18/21) | 175.87 (19/21) |
| tcad | 17 | 141.27 (17/17) | 199.37 (17/17) | 504.62 (9/17) | 730.58 (15/17) | 1118.42 (12/17) | 722.15 (16/17) |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 42 | 10.14 (42/42) | 10.67 (42/42) | 13.37 (39/42) | 17.48 (42/42) | 27.30 (42/42) | 23.60 (42/42) |
| medium | 43 | 95.18 (41/43) | 112.83 (41/43) | 333.57 (28/43) | 347.87 (40/43) | 858.04 (39/43) | 362.88 (41/43) |
| large | 31 | 302.01 (30/31) | 362.02 (30/31) | 318.81 (17/31) | 1450.84 (23/31) | 1658.71 (16/31) | 1474.35 (20/31) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_neon_8t (ms) | native_lu_scalar_8t (ms) | klu (ms) | umfpack (ms) | scipy_superlu (ms) | faer_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| orsirr_1 | cfd | 1030 | 6858 | 1.5 | 1.6 | 2.0 | 2.4 | 3.4 | 2.9 |
| fpga_dcop_01 | circuits | 1220 | 5892 | 0.4 | 0.3 | 0.2 | 0.8 | 1.3 | 0.7 |
| west2021 | chem | 2021 | 7353 | 1.0 | 1.0 | 0.7 | 1.6 | 1.5 | 1.0 |
| swang1 | tcad | 3169 | 20841 | 3.4 | 3.6 | 4.2 | 6.0 | 7.0 | 10.7 |
| sherman5 | cfd | 3312 | 20793 | 3.9 | 4.2 | 5.9 | 6.1 | 8.4 | 6.8 |
| utm5940 | power_em_struct | 5940 | 83842 | 10.7 | 12.1 | 33.8 | 21.3 | 36.6 | 28.8 |
| sinc12 | tcad | 7500 | 294986 | 110.9 | 146.2 | 6918.0 [PASS] | 901.8 | 3200.5 | 424.2 |
| lhr10 | chem | 10672 | 232633 | 34.1 | 35.7 | 55.1 | 41.7 | 43.0 | 66.4 |
| circuit_3 | circuits | 12127 | 48137 | 4.8 | 4.8 | 4.5 | 11.6 | 15.9 | 137.6 |
| garon2 | cfd | 13535 | 390607 | 32.9 | 36.4 | 176.4 | 83.1 | 254.1 | 116.3 |
| TSOPF_RS_b39_c7 | power_em_struct | 14098 | 252446 | 7.7 | 7.8 | 4.7 | 26.5 | 15.6 | 63.4 |
| memplus | circuits | 17758 | 126150 | 12.7 | 13.4 | 8.5 | 47.8 | 824.7 | 325.8 |
| bayer04 | chem | 20545 | 159082 | 47.4 | 47.4 | 53.3 [PASS] | 32.0 | 39.3 | 44.9 |
| hvdc1 | power_em_struct | 24842 | 159981 | 25.1 | 24.5 | 11.6 | 30.6 | 26.4 | 25.8 |
| epb2 | power_em_struct | 25228 | 175027 | 46.9 | 51.2 | 139.8 | 80.0 | 160.8 | 82.7 |
| wang4 | tcad | 26068 | 177196 | 76.2 | 110.3 | 5125.7 | 634.8 | 4316.8 | 551.2 |
| g7jac100 | chem | 29610 | 384636 | 224.5 | 319.3 | FAIL(timeout) | 1054.9 | 3685.9 | 615.5 |
| ecl32 | tcad | 51993 | 380415 | 210.8 | 347.2 | FAIL(timeout) | 5393.3 | 18657.5 | 1630.0 |
| venkat01 | cfd | 62424 | 1717792 | 105.2 | 114.2 | 1049.3 | 358.4 | 1260.8 | 506.1 |
| circuit_4 | circuits | 80209 | 307604 | 54.2 | 55.3 | 35.6 | 494.5 | 1473.7 | 13240.9 |
| fpga_trans_01 | circuits | 1220 | 7382 | 0.5 | 0.5 | 0.3 | 0.8 | 1.8 | 1.0 |
| mahindas | chem | 1258 | 7682 | 1.6 | 1.6 | 0.8 | 1.4 | 2.7 | 3.1 |
| add20 | circuits | 2395 | 17319 | 2.1 | 2.1 | 1.1 | 3.4 | 5.0 | 7.5 |
| rdist3a | chem | 2398 | 61896 | 8.1 | 8.1 | 6.5 | 5.5 | 7.2 | 12.1 |
| extr1 | chem | 2837 | 11407 | 2.3 | 2.3 | 1.7 | 2.9 | 2.5 | 1.7 |
| meg1 | circuits | 2904 | 58142 | 5.6 | 5.4 | 2.7 [PASS] | 5.6 | 26.1 | 22.7 |
| garon1 | cfd | 3175 | 88927 | 6.5 | 7.1 | 16.5 | 12.1 | 21.9 | 16.1 |
| raefsky1 | cfd | 3242 | 294276 | 22.4 | 29.2 | 518.3 | 106.2 | 487.7 | 102.4 |
| ex37 | cfd | 3565 | 67591 | 5.0 | 5.6 | 8.9 | 8.9 | 11.1 | 8.1 |
| lhr04 | chem | 4101 | 82682 | 15.4 | 15.7 | 34.4 | 15.5 | 16.7 | 27.6 |
| rdist1 | chem | 4134 | 94408 | 15.3 | 15.3 | 6.7 | 9.1 | 11.1 | 18.3 |
| circuit_2 | circuits | 4510 | 21199 | 2.4 | 2.3 | 1.8 [PASS] | 2.9 | 8.3 | 18.5 |
| cavity26 | cfd | 4562 | 138187 | 22.0 | 23.0 | FAIL(berr=7.331e-06) | 18.8 | 50.2 | 29.6 |
| sherman3 | cfd | 5005 | 20033 | 4.5 | 5.0 | 9.5 | 8.2 | 12.8 | 11.8 |
| hydr1 | chem | 5308 | 23752 | 10.8 | 11.2 | 4.5 | 6.0 | 5.5 | 4.4 |
| TSOPF_RS_b162_c1 | power_em_struct | 5374 | 205399 | 6.7 | 6.5 | 3.6 | 20.8 | 12.9 | 27.1 |
| Hamrle2 | circuits | 5952 | 22162 | 15.7 | 15.8 | 4.5 | 7.1 | 5.7 | 4.6 |
| bips98_606 | power_em_struct | 7135 | 34738 | 9.5 | 9.4 | 2.8 | 9.0 | 6.2 | 5.5 |
| goodwin | cfd | 7320 | 324784 | 53.4 | 56.7 | FAIL(berr=3.386e-06) | 110.1 | 391.1 | 99.4 |
| rajat03 | circuits | 7602 | 32653 | 6.2 | 6.4 | 6.3 | 10.3 | 10.3 | 14.5 |
| ex40 | cfd | 7740 | 458012 | 83.6 | 92.9 | 13354.2 [PASS] | 132.9 | 322.5 | 141.3 |
| igbt3 | tcad | 10938 | 234006 | 16.8 | 17.3 | 54.6 | 38.1 | 64.8 | 55.4 |
| coupled | circuits | 11341 | 98523 | 23.7 | 24.2 | 22.1 | 30.8 | 96.3 | 298.5 |
| sinc15 | tcad | 11532 | 568526 | 248.7 | 362.6 | FAIL(timeout) | 3373.8 | 11041.3 | 1116.4 |
| ex19 | cfd | 12005 | 259879 | 22.9 | 21.6 | 19.9 | 30.4 | 31.9 | 52.6 |
| sme3Da | power_em_struct | 12504 | 874887 | 52.2 | 57.8 | 416.1 | 161.8 | 434.2 | 185.5 |
| bips07_1693 | power_em_struct | 13275 | 49044 | 7.9 | 8.0 | 5.8 | 13.8 | 10.0 | 7.5 |
| bayer10 | chem | 13436 | 94926 | 40.0 | 40.5 | 26.0 | 28.2 | 23.9 | 26.0 |
| poisson3Da | cfd | 13514 | 352762 | 61.5 | 70.5 | 3422.4 | 462.7 | 2669.6 | 313.4 |
| TSOPF_RS_b300_c1 | power_em_struct | 14538 | 1474325 | 61.4 | 60.9 | 28.9 | 199.3 | 127.6 | 302.1 |
| epb1 | power_em_struct | 14734 | 95053 | 18.4 | 18.4 | 38.9 | 31.7 | 49.6 | 37.1 |
| poli_large | chem | 15575 | 33074 | 2.3 | 2.3 | 1.2 | 2.3 | 5.1 | 3.4 |
| e40r0100 | cfd | 17281 | 553562 | 75.4 | 76.2 | FAIL(berr=6.472e-04) | 136.3 | 441.3 | 166.4 |
| lhr17 | chem | 17576 | 381975 | 52.7 | 55.5 | 129.8 | 72.3 | 81.1 | 94.0 |
| FEM_3D_thermal1 | power_em_struct | 17880 | 430740 | 55.0 | 62.6 | 1405.8 | 303.4 | 996.3 | 347.4 |
| nmos3 | tcad | 18588 | 386594 | 29.5 | 32.1 | 163.5 | 80.1 | 194.7 | 137.6 |
| chipcool0 | circuits | 20082 | 281150 | 69.9 | 90.2 | 5724.7 | 666.7 | 2339.3 | 372.2 |
| ns3Da | cfd | 20414 | 1679599 | 225.5 | 290.8 | 13241.6 [PASS] | 1121.5 | 5905.1 | 748.1 |
| rajat27 | circuits | 20640 | 99777 | 18.0 | 17.9 | 12.0 | 36.5 | 93.8 | 86.0 |
| bips07_3078 | power_em_struct | 21128 | 75729 | FAIL(crash) | FAIL(crash) | FAIL(numeric_failure) | FAIL(numeric_failure) | FAIL(numeric_failure) | FAIL(numeric_failure) |
| raefsky3 | cfd | 21200 | 1488768 | 73.6 | 90.6 | 1264.4 | 289.4 | 1918.3 | 451.5 |
| rim | cfd | 22560 | 1014951 | 99.6 | 102.5 | FAIL(berr=4.840e-07) | 397.9 | 1359.5 | 338.5 |
| af23560 | cfd | 23560 | 484256 | 79.3 | 100.3 | 1056.7 | 287.1 | 849.9 | 363.6 |
| mark3jac060 | chem | 27449 | 170695 | 111.6 | 130.6 | 15209.0 [PASS] | 1108.4 | 4453.6 | 449.6 |
| 2D_27628_bjtcai | tcad | 27628 | 442898 | 36.7 | 40.3 | 220.1 | 98.9 | 305.4 | 167.2 |
| 3D_28984_Tetra | tcad | 28984 | 599170 | 124.8 | 185.8 | FAIL(timeout) | 3537.8 | 2881.8 | 1677.0 |
| lhr34 | chem | 35152 | 764014 | 72.3 | 74.2 | 753.5 | 146.3 | 163.1 | 191.4 |
| onetone1 | circuits | 36057 | 341088 | 126.5 | 140.1 | FAIL(berr=1.113e-08) | 210.6 | 512.3 | 158.4 |
| rajat15 | circuits | 37261 | 443573 | 79.3 | 80.7 | 153.4 | 251.7 | 2731.5 | 789.7 |
| bbmat | cfd | 38744 | 1771722 | 344.7 | 501.6 | FAIL(timeout) | 6141.4 | 8181.5 | 1571.2 |
| cage11 | cfd | 39082 | 559722 | 774.9 | 1562.9 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | 17968.3 |
| rajat22 | circuits | 39899 | 197264 | 34.2 | 34.0 | 18.8 [PASS] | 103.8 | 90.2 | 411.1 |
| bauru5727 | power_em_struct | 40366 | 145019 | FAIL(crash) | FAIL(crash) | FAIL(numeric_failure) | FAIL(numeric_failure) | FAIL(numeric_failure) | FAIL(numeric_failure) |
| chem_master1 | chem | 40401 | 201201 | 42.4 | 44.5 | 123.7 | 84.0 | 132.1 | 77.4 |
| av41092 | power_em_struct | 41092 | 1683902 | 1446.7 | 1493.3 | FAIL(timeout) | 3555.0 | 12358.2 | 1145.8 |
| sme3Dc | power_em_struct | 42930 | 3148656 | 212.2 | 276.6 | 5576.0 | 1087.5 | 4609.8 | 1001.9 |
| rma10 | cfd | 46835 | 2374001 | 178.3 | 189.5 | 705.4 | 527.8 | 952.3 | 434.5 |
| mosfet2 | tcad | 46994 | 1499460 | 472.8 | 726.8 | FAIL(timeout) | 11768.4 | FAIL(timeout) | 3236.2 |
| g7jac160 | chem | 47430 | 656616 | 458.1 | 700.1 | FAIL(timeout) | 2932.4 | 8735.4 | 1208.9 |
| xenon1 | tcad | 48600 | 1181120 | 153.6 | 238.4 | 11954.8 | 1432.8 | 10876.0 | 1212.0 |
| 2D_54019_highK | tcad | 54019 | 996414 | 77.9 | 90.8 | 849.3 | 283.4 | 1844.1 | 499.8 |
| mark3jac120 | chem | 54929 | 342475 | 240.1 | 282.0 | FAIL(timeout) | 3514.2 | 16715.1 | 1166.6 |
| bayer01 | chem | 57735 | 277774 | 100.6 | 96.3 | 164.5 [PASS] | 87.5 | 82.5 | 95.2 |
| g7jac200 | chem | 59310 | 837936 | 584.8 | 884.3 | FAIL(timeout) | 3630.9 | 11810.7 | 1576.8 |
| bcircuit | circuits | 68902 | 375558 | 52.3 | 51.5 | 55.5 | 122.6 | 108.8 | 130.5 |
| lhr71 | chem | 70304 | 1528092 | 135.2 | 141.2 | 756.1 | 298.5 | 331.2 | 408.0 |
| shyy161 | cfd | 76480 | 329762 | 48.8 | 49.2 | 143.6 | 173.1 | 292.0 | 227.0 |
| epb3 | power_em_struct | 84617 | 463625 | 106.1 | 107.9 | 307.8 | 204.0 | 582.6 | 231.1 |
| poisson3Db | cfd | 85623 | 2374949 | 608.6 | 950.6 | FAIL(timeout) | 14352.1 | FAIL(timeout) | 7058.1 |
| rajat20 | circuits | 86916 | 605045 | 100.6 | 111.8 | FAIL(berr=1.274e-07) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| ASIC_100k | circuits | 99340 | 954163 | 173.9 | 177.4 | 1013.9 | 767.3 | FAIL(timeout) | FAIL(numeric_failure) |
| hcircuit | circuits | 105676 | 513072 | 65.1 | 65.1 | 39.3 | 160.7 | 311.6 | 260.5 |
| lung2 | cfd | 109460 | 492564 | 30.2 | 30.5 | 24.4 | 87.9 | 52.7 | 33.4 |
| barrier2-1 | tcad | 113076 | 3805068 | 1194.1 | 2321.4 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | 17289.7 |
| torso2 | tcad | 115967 | 1033473 | 169.8 | 174.4 | 705.5 | 343.8 | 862.4 | 419.8 |
| dc1 | circuits | 116835 | 766396 | 90.2 | 93.0 | 66.1 | 4866.7 | FAIL(timeout) | FAIL(timeout) |
| trans4 | circuits | 116835 | 766396 | 90.9 | 90.5 | 66.2 | 4838.0 | FAIL(timeout) | FAIL(timeout) |
| twotone | circuits | 120750 | 1224224 | 323.0 | 444.5 | FAIL(timeout) | 515.0 | 2576.4 | 787.0 |
| cage12 | cfd | 130228 | 2032536 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| FEM_3D_thermal2 | power_em_struct | 147900 | 3489300 | 550.8 | 756.6 | FAIL(timeout) | 6094.7 | FAIL(timeout) | 4348.4 |
| para-4 | tcad | 153226 | 5326228 | 1887.4 | 3791.2 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| xenon2 | tcad | 157464 | 3866688 | 823.0 | 1543.3 | FAIL(timeout) | 9854.5 | FAIL(timeout) | 9478.3 |
| crashbasis | power_em_struct | 160000 | 1750416 | 420.5 | 545.3 | 4184.8 | 903.4 | 1472.0 | 598.7 |
| scircuit | circuits | 170998 | 958936 | 179.0 | 180.8 | 180.4 | 472.7 | 414.7 | 436.1 |
| transient | circuits | 178866 | 961790 | 143.7 | 147.2 | 219.3 | 5853.1 | 21482.7 | FAIL(timeout) |
| hvdc2 | power_em_struct | 189860 | 1347273 | 182.9 | 182.0 | 246.5 [PASS] | 311.9 | 265.0 | 352.3 |
| thermomech_dK | power_em_struct | 204316 | 2846228 | 356.0 | 399.7 | 3857.1 | 1202.2 | 3322.5 | 1443.2 |
| ss1 | tcad | 205282 | 845089 | 583.2 | 1093.7 | FAIL(timeout) | 8358.2 | FAIL(timeout) | 4170.3 |
| mac_econ_fwd500 | chem | 206500 | 1273389 | 3266.1 | 3443.5 | FAIL(timeout) | 5280.0 | 21898.9 | 2425.6 |
| stomach | cfd | 213360 | 3021648 | 684.5 | 983.7 | FAIL(timeout) | 6158.7 | FAIL(timeout) | 3922.1 |
| ASIC_320ks | circuits | 321671 | 1827807 | 265.3 | 271.3 | 817.6 | 4355.1 | FAIL(timeout) | 10749.7 |
| rajat24 | circuits | 358172 | 1948235 | 290.9 | 298.3 | 16032.2 [PASS] | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| rajat21 | circuits | 411676 | 1893370 | 310.0 | 321.6 | 371.9 | FAIL(timeout) | 6079.6 | FAIL(numeric_failure) |
| rajat29 | circuits | 643994 | 4866270 | 1181.2 | 1300.2 | FAIL(timeout) | FAIL(timeout) | 9353.1 | FAIL(numeric_failure) |
| pre2 | circuits | 659033 | 5959282 | 2700.1 | 4094.3 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| tmt_unsym | power_em_struct | 917825 | 4584801 | 1329.5 | 1447.1 | FAIL(timeout) | 6904.6 | 24950.2 | 4148.5 |
