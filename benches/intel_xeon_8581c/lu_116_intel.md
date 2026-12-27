## Benchmark Summary (116 matrices)

### 1. Overall Solver Pass Rate, Accuracy, and 5-Phase GeoMeans

| Solver | PASS | GOLD (<=1e-12) | FAIL/TO | Med berr | GM Analyze | GM Factor | GM Refactor | GM Solve | GM Total | Speedup vs mkl_pardiso_8t (Tot / Fac / Ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_lu_8t | 112/116 | 112/116 | 4 | 2.20e-16 | 56.80 | 13.26 | 10.87 | 4.59 | 81.98 | 1.12x / 1.17x / 1.21x (n=102) |
| mkl_pardiso_8t | 104/116 | 102/116 | 12 | 9.11e-17 | 58.32 | 14.47 | 12.27 | 3.48 | 82.48 | 1.00x (ref) |

### 2. `native_lu_8t` Geometric Mean Speedup vs Each Baseline (>1.0x = `native_lu_8t` faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mkl_pardiso_8t | 102 | 1.15x | 1.17x | 1.21x | 0.80x | 1.12x |

### 2b. Large/Hard Subset (`n >= 50,000` or `mkl_factor_ms >= 50ms`, 51 matrices): `native_lu_8t` Speedup (>1.0x = faster)

| Baseline | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mkl_pardiso_8t | 44 | 0.93x | 1.12x | 1.11x | 0.60x | 0.92x |

### 3. Domain Breakdown (GeoMean Total ms, PASS matrices)

| Domain | Matrices | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- |
| cfd | 26 | 73.83 (24/26) | 72.11 (22/26) |
| chem | 22 | 57.95 (22/22) | 52.78 (17/22) |
| circuits | 30 | 61.72 (30/30) | 83.12 (29/30) |
| power_em_struct | 21 | 91.47 (19/21) | 79.91 (20/21) |
| tcad | 17 | 217.46 (17/17) | 163.61 (16/17) |

### 3b. Domain 5-Phase Speedup (`native_lu_8t` vs `mkl_pardiso_8t`, >1.0x = faster)

| Domain | Common PASS | Analyze | Factor | Refactor | Solve | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cfd | 22/26 | 1.15x | 1.01x | 0.96x | 0.80x | 1.05x |
| chem | 17/22 | 1.42x | 1.11x | 1.24x | 0.80x | 1.32x |
| circuits | 29/30 | 1.34x | 1.32x | 1.48x | 0.95x | 1.29x |
| power_em_struct | 18/21 | 1.06x | 1.47x | 1.50x | 0.88x | 1.11x |
| tcad | 16/17 | 0.78x | 0.93x | 0.89x | 0.52x | 0.78x |

### 4. Size-Tier Breakdown (GeoMean Total ms, PASS matrices)

| Size Tier | Matrices | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- |
| small | 42 | 15.25 (42/42) | 21.01 (38/42) |
| medium | 43 | 140.03 (40/43) | 105.79 (38/43) |
| large | 31 | 422.86 (30/31) | 376.44 (28/31) |

### 5. Per-Matrix Results (Total ms / Grade)

| Matrix | Domain | n | nnz | native_lu_8t (ms) | mkl_pardiso_8t (ms) |
| --- | --- | --- | --- | --- | --- |
| orsirr_1 | cfd | 1030 | 6858 | 6.2 | 4.8 |
| fpga_dcop_01 | circuits | 1220 | 5892 | 0.6 | 2.6 |
| west2021 | chem | 2021 | 7353 | 2.3 | 6.1 |
| swang1 | tcad | 3169 | 20841 | 3.4 | 8.2 |
| sherman5 | cfd | 3312 | 20793 | 6.0 | 10.9 |
| utm5940 | power_em_struct | 5940 | 83842 | 14.5 | 23.3 |
| sinc12 | tcad | 7500 | 294986 | 189.8 | 170.3 |
| lhr10 | chem | 10672 | 232633 | 47.3 | 60.9 |
| circuit_3 | circuits | 12127 | 48137 | 8.4 | 15.4 |
| garon2 | cfd | 13535 | 390607 | 43.3 | 40.5 |
| TSOPF_RS_b39_c7 | power_em_struct | 14098 | 252446 | 13.6 | 29.9 |
| memplus | circuits | 17758 | 126150 | 17.7 | 28.9 |
| bayer04 | chem | 20545 | 159082 | 76.8 | 59.6 |
| hvdc1 | power_em_struct | 24842 | 159981 | 29.6 | 28.6 |
| epb2 | power_em_struct | 25228 | 175027 | 50.4 | 50.6 |
| wang4 | tcad | 26068 | 177196 | 97.4 | 76.1 |
| g7jac100 | chem | 29610 | 384636 | 288.6 | 317.9 |
| ecl32 | tcad | 51993 | 380415 | 283.5 | 232.1 |
| venkat01 | cfd | 62424 | 1717792 | 112.9 | 108.1 |
| circuit_4 | circuits | 80209 | 307604 | 79.9 | 76.9 |
| fpga_trans_01 | circuits | 1220 | 7382 | 0.9 | 3.0 |
| mahindas | chem | 1258 | 7682 | 2.6 | 7.3 |
| add20 | circuits | 2395 | 17319 | 3.0 | 7.6 |
| rdist3a | chem | 2398 | 61896 | 9.3 | 16.5 |
| extr1 | chem | 2837 | 11407 | 4.9 | 9.9 |
| meg1 | circuits | 2904 | 58142 | 7.0 | 23.7 |
| garon1 | cfd | 3175 | 88927 | 7.7 | 18.0 |
| raefsky1 | cfd | 3242 | 294276 | 28.4 | 26.6 |
| ex37 | cfd | 3565 | 67591 | 6.6 | 18.8 |
| lhr04 | chem | 4101 | 82682 | 26.9 | 31.7 [PASS] |
| rdist1 | chem | 4134 | 94408 | 19.3 | 22.1 |
| circuit_2 | circuits | 4510 | 21199 | 4.0 | 10.2 |
| cavity26 | cfd | 4562 | 138187 | 39.8 | 32.4 |
| sherman3 | cfd | 5005 | 20033 | 7.0 | 9.8 |
| hydr1 | chem | 5308 | 23752 | 11.0 | FAIL(berr=7.135e-09) |
| TSOPF_RS_b162_c1 | power_em_struct | 5374 | 205399 | 11.0 | 30.7 |
| Hamrle2 | circuits | 5952 | 22162 | 17.4 | FAIL(berr=8.812e-05) |
| bips98_606 | power_em_struct | 7135 | 34738 | 12.3 | 13.5 |
| goodwin | cfd | 7320 | 324784 | 80.4 | FAIL(berr=3.494e-08) |
| rajat03 | circuits | 7602 | 32653 | 5.8 | 12.9 |
| ex40 | cfd | 7740 | 458012 | 111.7 | 91.7 |
| igbt3 | tcad | 10938 | 234006 | 30.4 | 29.9 |
| coupled | circuits | 11341 | 98523 | 34.9 | 33.0 |
| sinc15 | tcad | 11532 | 568526 | 418.0 | FAIL(berr=1.024e-08) |
| ex19 | cfd | 12005 | 259879 | 35.5 | 26.4 |
| sme3Da | power_em_struct | 12504 | 874887 | 68.1 | 79.0 |
| bips07_1693 | power_em_struct | 13275 | 49044 | 14.5 | 19.2 |
| bayer10 | chem | 13436 | 94926 | 64.4 | 47.3 |
| poisson3Da | cfd | 13514 | 352762 | 78.3 | 89.2 |
| TSOPF_RS_b300_c1 | power_em_struct | 14538 | 1474325 | 106.1 | 245.6 |
| epb1 | power_em_struct | 14734 | 95053 | 24.6 | 23.2 |
| poli_large | chem | 15575 | 33074 | 3.0 | 19.4 |
| e40r0100 | cfd | 17281 | 553562 | 97.4 | 55.2 |
| lhr17 | chem | 17576 | 381975 | 57.7 | 84.7 |
| FEM_3D_thermal1 | power_em_struct | 17880 | 430740 | 75.7 | 57.5 |
| nmos3 | tcad | 18588 | 386594 | 48.3 | 40.3 |
| chipcool0 | circuits | 20082 | 281150 | 97.6 | 82.4 |
| ns3Da | cfd | 20414 | 1679599 | 322.2 | 250.1 |
| rajat27 | circuits | 20640 | 99777 | 55.6 | 31.9 |
| bips07_3078 | power_em_struct | 21128 | 75729 | FAIL(crash) | 25.8 |
| raefsky3 | cfd | 21200 | 1488768 | 79.1 | 75.5 |
| rim | cfd | 22560 | 1014951 | FAIL(crash) | FAIL(berr=1.523e-09) |
| af23560 | cfd | 23560 | 484256 | 110.3 | 102.7 |
| mark3jac060 | chem | 27449 | 170695 | 150.8 | FAIL(berr=4.488e-10) |
| 2D_27628_bjtcai | tcad | 27628 | 442898 | 80.5 | 42.1 |
| 3D_28984_Tetra | tcad | 28984 | 599170 | 268.6 | 125.9 |
| lhr34 | chem | 35152 | 764014 | 165.8 | 159.1 |
| onetone1 | circuits | 36057 | 341088 | 173.5 | 125.5 |
| rajat15 | circuits | 37261 | 443573 | 112.0 | 98.4 |
| bbmat | cfd | 38744 | 1771722 | 454.6 | 579.1 |
| cage11 | cfd | 39082 | 559722 | 1472.4 | 1061.0 |
| rajat22 | circuits | 39899 | 197264 | 47.4 | 53.2 |
| bauru5727 | power_em_struct | 40366 | 145019 | FAIL(crash) | 44.8 [PASS] |
| chem_master1 | chem | 40401 | 201201 | 69.6 | 42.1 |
| av41092 | power_em_struct | 41092 | 1683902 | 1308.6 | FAIL(berr=6.780e-04) |
| sme3Dc | power_em_struct | 42930 | 3148656 | 294.5 | 275.1 |
| rma10 | cfd | 46835 | 2374001 | 239.7 | 227.5 |
| mosfet2 | tcad | 46994 | 1499460 | 1302.0 | 478.8 |
| g7jac160 | chem | 47430 | 656616 | 634.7 | 636.2 |
| xenon1 | tcad | 48600 | 1181120 | 194.2 | 182.8 |
| 2D_54019_highK | tcad | 54019 | 996414 | 137.1 | 90.7 |
| mark3jac120 | chem | 54929 | 342475 | 292.1 | FAIL(berr=1.304e-08) |
| bayer01 | chem | 57735 | 277774 | 182.6 | 103.5 |
| g7jac200 | chem | 59310 | 837936 | 758.7 | 957.6 |
| bcircuit | circuits | 68902 | 375558 | 75.7 | 101.2 |
| lhr71 | chem | 70304 | 1528092 | 283.6 | FAIL(berr=1.788e-10) |
| shyy161 | cfd | 76480 | 329762 | 341.2 | FAIL(berr=2.807e-08) |
| epb3 | power_em_struct | 84617 | 463625 | 132.7 | 99.9 |
| poisson3Db | cfd | 85623 | 2374949 | 744.5 | 692.5 |
| rajat20 | circuits | 86916 | 605045 | 178.7 | 155.4 |
| ASIC_100k | circuits | 99340 | 954163 | 233.9 | 183.1 |
| hcircuit | circuits | 105676 | 513072 | 81.1 | 107.5 |
| lung2 | cfd | 109460 | 492564 | 43.7 | 61.7 |
| barrier2-1 | tcad | 113076 | 3805068 | 1562.3 | 1184.7 |
| torso2 | tcad | 115967 | 1033473 | 207.3 | 152.3 |
| dc1 | circuits | 116835 | 766396 | 145.8 | 132.4 |
| trans4 | circuits | 116835 | 766396 | 142.0 | 132.0 |
| twotone | circuits | 120750 | 1224224 | 501.1 | 625.8 |
| cage12 | cfd | 130228 | 2032536 | FAIL(timeout) | FAIL(timeout) |
| FEM_3D_thermal2 | power_em_struct | 147900 | 3489300 | 672.4 | 465.8 |
| para-4 | tcad | 153226 | 5326228 | 2490.2 | 1916.7 |
| xenon2 | tcad | 157464 | 3866688 | 1019.7 | 809.6 |
| crashbasis | power_em_struct | 160000 | 1750416 | 483.9 | 421.3 |
| scircuit | circuits | 170998 | 958936 | 235.6 | 241.1 |
| transient | circuits | 178866 | 961790 | 189.2 | 221.1 |
| hvdc2 | power_em_struct | 189860 | 1347273 | 210.9 | 192.5 |
| thermomech_dK | power_em_struct | 204316 | 2846228 | 382.6 | 354.2 |
| ss1 | tcad | 205282 | 845089 | 816.9 | 756.3 |
| mac_econ_fwd500 | chem | 206500 | 1273389 | 2646.4 | FAIL(berr=6.893e-07) |
| stomach | cfd | 213360 | 3021648 | 781.3 | 835.1 |
| ASIC_320ks | circuits | 321671 | 1827807 | 492.5 | 768.1 |
| rajat24 | circuits | 358172 | 1948235 | 371.6 | 448.8 |
| rajat21 | circuits | 411676 | 1893370 | 385.6 | 577.7 |
| rajat29 | circuits | 643994 | 4866270 | 1436.0 | 1216.8 |
| pre2 | circuits | 659033 | 5959282 | 5052.9 | 3065.1 |
| tmt_unsym | power_em_struct | 917825 | 4584801 | 1770.5 | 1279.5 |
