## Benchmark Summary (116 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_8t | 111/116 | 111/116 | 5 | 2.35e-16 | 73.48 | 18.27 | 11.87 | 5.05 | 105.91 | 3.10x / 3.63x / 4.77x (n=99) |
| native_lu_8t_fp32 | 111/116 | 111/116 | 5 | 8.33e-16 | 73.39 | 22.73 | 11.72 | 10.82 | 125.78 | 2.60x / 2.95x / 4.85x (n=99) |
| mkl_pardiso_8t | 102/116 | 99/116 | 14 | 9.29e-17 | 150.12 | 62.63 | 51.97 | 20.00 | 296.42 | 1.00x (ref) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_8t_fp32 | 111 | 1.00x | 1.24x | 0.99x | 2.14x | 1.19x |
| mkl_pardiso_8t | 99 | 2.29x | 3.63x | 4.77x | 4.28x | 3.10x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 80 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_8t_fp32 | 77 | 0.99x | 1.26x | 0.94x | 2.43x | 1.24x |
| mkl_pardiso_8t | 69 | 2.17x | 5.09x | 5.89x | 4.49x | 3.41x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- |
| cfd | 26 | 94.90 (25/26) | 106.90 (25/26) | 307.36 (22/26) |
| chem | 22 | 57.20 (21/22) | 64.76 (21/22) | 162.60 (17/22) |
| circuits | 30 | 72.53 (29/30) | 89.76 (29/30) | 263.92 (29/30) |
| power_em_struct | 21 | 170.73 (19/21) | 189.73 (19/21) | 375.18 (19/21) |
| tcad | 17 | 298.13 (17/17) | 407.36 (17/17) | 515.49 (15/17) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 22/26 | 1.86x | 4.82x | 6.02x | 6.80x | 3.52x |
| chem | 17/22 | 3.07x | 4.52x | 3.97x | 5.79x | 3.74x |
| circuits | 28/30 | 2.84x | 2.66x | 4.74x | 2.51x | 3.02x |
| power_em_struct | 17/21 | 2.65x | 4.08x | 6.07x | 5.80x | 3.26x |
| tcad | 15/17 | 1.24x | 2.91x | 3.20x | 2.93x | 2.06x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- |
| small | 42 | 18.67 (42/42) | 19.63 (42/42) | 103.10 (38/42) |
| medium | 43 | 179.92 (40/43) | 209.08 (40/43) | 425.04 (38/43) |
| large | 31 | 630.06 (29/31) | 919.25 (29/31) | 819.32 (26/31) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_8t (ms) | native_lu_8t_fp32 (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| orsirr_1 | cfd | 1030 | 6858 | 2.5 | 3.4 | 359.4 |
| fpga_dcop_01 | circuits | 1220 | 5892 | 1.2 | 1.0 | 337.6 |
| west2021 | chem | 2021 | 7353 | 2.4 | 2.4 | 336.2 |
| swang1 | tcad | 3169 | 20841 | 7.4 | 6.2 | 1612.1 |
| sherman5 | cfd | 3312 | 20793 | 7.6 | 14.4 | 540.6 |
| utm5940 | power_em_struct | 5940 | 83842 | 40.7 | 57.3 | 2579.6 |
| sinc12 | tcad | 7500 | 294986 | 444.4 | 281.7 | 1876.0 |
| lhr10 | chem | 10672 | 232633 | 46.9 | 65.3 | 273.3 |
| circuit_3 | circuits | 12127 | 48137 | 10.0 | 14.5 | 209.1 |
| garon2 | cfd | 13535 | 390607 | 55.8 | 68.6 | 944.6 |
| TSOPF_RS_b39_c7 | power_em_struct | 14098 | 252446 | 26.4 | 13.9 | 2785.4 |
| memplus | circuits | 17758 | 126150 | 62.6 | 177.1 | 71.4 |
| bayer04 | chem | 20545 | 159082 | 71.8 | 80.1 | 462.4 |
| hvdc1 | power_em_struct | 24842 | 159981 | 137.3 | 99.3 | 80.6 |
| epb2 | power_em_struct | 25228 | 175027 | 83.9 | 95.6 | 2757.2 |
| wang4 | tcad | 26068 | 177196 | 155.6 | 106.5 | 167.1 |
| g7jac100 | chem | 29610 | 384636 | 404.3 | 681.8 | 4903.9 |
| ecl32 | tcad | 51993 | 380415 | 332.8 | 309.6 | 367.2 |
| venkat01 | cfd | 62424 | 1717792 | 174.3 | 215.0 | 146.4 |
| circuit_4 | circuits | 80209 | 307604 | 65.4 | 65.8 | 106.9 |
| fpga_trans_01 | circuits | 1220 | 7382 | 0.9 | 0.9 | 2.4 |
| mahindas | chem | 1258 | 7682 | 2.9 | 2.1 | 21.2 |
| add20 | circuits | 2395 | 17319 | 3.1 | 4.1 | 6.4 |
| rdist3a | chem | 2398 | 61896 | 8.4 | 10.2 | 12.2 |
| extr1 | chem | 2837 | 11407 | 3.6 | 3.9 | 8.1 |
| meg1 | circuits | 2904 | 58142 | 8.8 | 6.2 | 17.9 |
| garon1 | cfd | 3175 | 88927 | 8.1 | 10.8 | 14.3 |
| raefsky1 | cfd | 3242 | 294276 | 25.5 | 30.7 | 68.0 |
| ex37 | cfd | 3565 | 67591 | 7.2 | 6.9 | 15.9 |
| lhr04 | chem | 4101 | 82682 | 18.8 | 20.8 | 34.9 [PASS] |
| rdist1 | chem | 4134 | 94408 | 19.1 | 20.2 | 33.8 |
| circuit_2 | circuits | 4510 | 21199 | 4.6 | 3.9 | 9.5 |
| cavity26 | cfd | 4562 | 138187 | 24.7 | 23.9 | 23.6 |
| sherman3 | cfd | 5005 | 20033 | 7.4 | 7.6 | 8.3 |
| hydr1 | chem | 5308 | 23752 | 11.3 | 14.9 | FAIL(berr=4.442e-09) |
| TSOPF_RS_b162_c1 | power_em_struct | 5374 | 205399 | 9.5 | 11.1 | 161.6 |
| Hamrle2 | circuits | 5952 | 22162 | 14.8 | 16.4 | FAIL(berr=6.350e-05) |
| bips98_606 | power_em_struct | 7135 | 34738 | 12.0 | 12.6 | 12.8 |
| goodwin | cfd | 7320 | 324784 | 81.4 | 72.3 | FAIL(berr=1.687e-08) |
| rajat03 | circuits | 7602 | 32653 | 5.7 | 6.0 | 868.4 |
| ex40 | cfd | 7740 | 458012 | 169.5 | 192.2 | 106.5 |
| igbt3 | tcad | 10938 | 234006 | 31.6 | 38.8 | 90.0 |
| coupled | circuits | 11341 | 98523 | 43.4 | 42.6 | 396.0 |
| sinc15 | tcad | 11532 | 568526 | 833.1 | 830.3 | FAIL(berr=1.175e-08) |
| ex19 | cfd | 12005 | 259879 | 34.9 | 38.7 | 59.7 |
| sme3Da | power_em_struct | 12504 | 874887 | 330.4 | 490.3 | 3112.2 |
| bips07_1693 | power_em_struct | 13275 | 49044 | 36.1 | 22.8 | 62.8 |
| bayer10 | chem | 13436 | 94926 | 55.6 | 82.6 | 445.4 |
| poisson3Da | cfd | 13514 | 352762 | 394.6 | 325.9 | 197.1 |
| TSOPF_RS_b300_c1 | power_em_struct | 14538 | 1474325 | 109.5 | 98.0 | 339.4 |
| epb1 | power_em_struct | 14734 | 95053 | 28.7 | 36.9 | 26.7 |
| poli_large | chem | 15575 | 33074 | 3.8 | 4.1 | 162.1 |
| e40r0100 | cfd | 17281 | 553562 | 144.7 | 157.3 | 609.7 |
| lhr17 | chem | 17576 | 381975 | 122.2 | 105.6 | 979.0 |
| FEM_3D_thermal1 | power_em_struct | 17880 | 430740 | 217.0 | 124.0 | 1399.4 |
| nmos3 | tcad | 18588 | 386594 | 60.6 | 97.5 | 136.9 |
| chipcool0 | circuits | 20082 | 281150 | 102.3 | 101.0 | 206.3 |
| ns3Da | cfd | 20414 | 1679599 | 319.0 | 397.5 | 1512.2 |
| rajat27 | circuits | 20640 | 99777 | 34.7 | 37.4 | 131.3 |
| bips07_3078 | power_em_struct | 21128 | 75729 | FAIL(crash) | FAIL(crash) | 66.7 [PASS] |
| raefsky3 | cfd | 21200 | 1488768 | 149.6 | 234.2 | 743.0 |
| rim | cfd | 22560 | 1014951 | 238.9 | 274.9 | FAIL(berr=1.616e-10) |
| af23560 | cfd | 23560 | 484256 | 212.0 | 175.4 | 1726.7 |
| mark3jac060 | chem | 27449 | 170695 | 123.2 | 125.6 | FAIL(berr=1.297e-09) |
| 2D_27628_bjtcai | tcad | 27628 | 442898 | 117.3 | 911.1 | 260.5 |
| 3D_28984_Tetra | tcad | 28984 | 599170 | 279.8 | 337.4 | 328.0 |
| lhr34 | chem | 35152 | 764014 | 451.3 | 578.7 | 209.6 |
| onetone1 | circuits | 36057 | 341088 | 146.4 | 158.9 | 185.1 |
| rajat15 | circuits | 37261 | 443573 | 106.6 | 126.9 | 964.9 |
| bbmat | cfd | 38744 | 1771722 | 805.2 | 727.1 | 13866.5 |
| cage11 | cfd | 39082 | 559722 | 1141.7 | 795.2 | 15816.7 |
| rajat22 | circuits | 39899 | 197264 | 68.2 | 73.3 | 515.2 |
| bauru5727 | power_em_struct | 40366 | 145019 | FAIL(crash) | FAIL(crash) | 156.5 [PASS] |
| chem_master1 | chem | 40401 | 201201 | 79.1 | 77.9 | 47.6 |
| av41092 | power_em_struct | 41092 | 1683902 | 984.9 | 1770.8 | FAIL(berr=6.518e-04) |
| sme3Dc | power_em_struct | 42930 | 3148656 | 313.7 | 780.0 | 554.8 |
| rma10 | cfd | 46835 | 2374001 | 267.9 | 323.0 | 311.2 |
| mosfet2 | tcad | 46994 | 1499460 | 1431.6 | 1827.2 | 2886.2 |
| g7jac160 | chem | 47430 | 656616 | 785.2 | 694.1 | 1020.0 |
| xenon1 | tcad | 48600 | 1181120 | 208.1 | 211.2 | 263.2 |
| 2D_54019_highK | tcad | 54019 | 996414 | 156.8 | 143.3 | 101.3 |
| mark3jac120 | chem | 54929 | 342475 | 300.2 | 275.9 | FAIL(berr=1.059e-08) |
| bayer01 | chem | 57735 | 277774 | 123.4 | 130.1 | 95.1 |
| g7jac200 | chem | 59310 | 837936 | 807.2 | 753.9 | 1098.4 |
| bcircuit | circuits | 68902 | 375558 | 88.0 | 102.8 | 94.8 |
| lhr71 | chem | 70304 | 1528092 | FAIL(berr=6.284e-08) | FAIL(berr=6.284e-08) | FAIL(berr=1.042e-10) |
| shyy161 | cfd | 76480 | 329762 | 275.6 | 357.3 | FAIL(berr=1.235e-08) |
| epb3 | power_em_struct | 84617 | 463625 | 282.8 | 308.8 | 168.8 |
| poisson3Db | cfd | 85623 | 2374949 | 1593.8 | 2987.6 | 1210.0 |
| rajat20 | circuits | 86916 | 605045 | 214.4 | 221.4 | 213.0 |
| ASIC_100k | circuits | 99340 | 954163 | 220.6 | 267.3 | 195.4 |
| hcircuit | circuits | 105676 | 513072 | 99.0 | 112.3 | 298.9 |
| lung2 | cfd | 109460 | 492564 | 55.5 | 58.1 | 217.0 |
| barrier2-1 | tcad | 113076 | 3805068 | 1943.7 | 12036.4 | 1811.7 |
| torso2 | tcad | 115967 | 1033473 | 203.1 | 266.5 | 202.2 |
| dc1 | circuits | 116835 | 766396 | 170.3 | 215.2 | 1409.8 |
| trans4 | circuits | 116835 | 766396 | 222.7 | 217.8 | 179.6 |
| twotone | circuits | 120750 | 1224224 | 606.8 | 616.3 | 740.1 |
| cage12 | cfd | 130228 | 2032536 | FAIL(timeout) | FAIL(timeout) | FAIL(timeout) |
| FEM_3D_thermal2 | power_em_struct | 147900 | 3489300 | 993.8 | 1209.4 | 707.6 |
| para-4 | tcad | 153226 | 5326228 | 3413.2 | 16344.6 | 4623.1 |
| xenon2 | tcad | 157464 | 3866688 | 1463.0 | 1171.2 | FAIL(timeout) |
| crashbasis | power_em_struct | 160000 | 1750416 | 1760.2 | 1934.0 | FAIL(timeout) |
| scircuit | circuits | 170998 | 958936 | 2276.0 | 3647.0 | 1027.0 |
| transient | circuits | 178866 | 961790 | 505.0 | 762.3 | 566.0 |
| hvdc2 | power_em_struct | 189860 | 1347273 | 423.0 | 485.1 | 584.2 |
| thermomech_dK | power_em_struct | 204316 | 2846228 | 1114.7 | 1252.7 | 952.8 |
| ss1 | tcad | 205282 | 845089 | 1404.2 | 1229.9 | 1893.1 |
| mac_econ_fwd500 | chem | 206500 | 1273389 | 2687.1 | 6481.8 | FAIL(berr=6.586e-06) |
| stomach | cfd | 213360 | 3021648 | 1317.1 | 1242.7 | 2462.3 |
| ASIC_320ks | circuits | 321671 | 1827807 | 637.3 | 953.4 | 2773.9 |
| rajat24 | circuits | 358172 | 1948235 | 756.0 | 752.4 | 805.5 |
| rajat21 | circuits | 411676 | 1893370 | 794.6 | 12055.4 | 1041.0 |
| rajat29 | circuits | 643994 | 4866270 | 2805.5 | 2873.1 | 4607.2 |
| pre2 | circuits | 659033 | 5834044 | FAIL(timeout) | FAIL(timeout) | 10162.6 |
| tmt_unsym | power_em_struct | 917825 | 4584801 | 3134.6 | 6022.2 | 2583.8 |
