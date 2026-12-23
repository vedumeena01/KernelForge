# KernelForge run report

> This report covers the uninstrumented benchmark session only. See the [separate profiling analysis](../../../../docs/T4_RESULTS.md) for subsequent Nsight and Compute Sanitizer results.

Every statistic below was recomputed from raw samples by qa/verify_results.py. A speedup is the median of the matched baseline divided by the median of the variant, within one run, device, shape and scope. CPU and CUDA runs are listed separately and never compared.

Independent numerical check, cuda: **PASS** (245 passed, 0 failed, 0 not run).

## full-cuda: cuda on Tesla T4

| field | value |
| --- | --- |
| run_id | 1798015363425145139-1440431670 |
| backend | cuda |
| device | Tesla T4 |
| os | Linux |
| compiler | GNU 13.3.0 + NVCC 13.0 |
| flags | Release C++17 -O3 -DNDEBUG CUDA_ARCH 75 |
| driver | 13000 |
| toolkit | 13000 |
| compute_capability | 7.5 |
| seed | 1234 |
| case_order | forward |

| op | shape | variant | scope | status | n | median ms | p95 ms | stddev ms | GFLOP/s | effective GB/s | speedup | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matmul | 31x37x17 | naive | kernel | ok | 30 | 0.005872 | 0.007232 | 0.0092413 | 6.6413 |  |  |  |
| matmul | 31x37x17 | naive | h2d | ok | 30 | 0.006528 | 0.008128 | 0.00068205 |  | 0.70833 |  |  |
| matmul | 31x37x17 | naive | d2h | ok | 30 | 0.009936 | 0.017504 | 0.0033353 |  | 0.46176 |  |  |
| matmul | 31x37x17 | naive | end_to_end | ok | 30 | 0.029569 | 0.037452 | 0.010372 | 1.3189 |  |  |  |
| matmul | 31x37x17 | tiled | kernel | ok | 30 | 0.005936 | 0.008224 | 0.00082516 | 6.5697 |  | 0.989x of naive |  |
| matmul | 31x37x17 | tiled | h2d | ok | 30 | 0.006752 | 0.010208 | 0.0012001 |  | 0.68483 |  |  |
| matmul | 31x37x17 | tiled | d2h | ok | 30 | 0.017152 | 0.01808 | 0.0030451 |  | 0.26749 |  |  |
| matmul | 31x37x17 | tiled | end_to_end | ok | 30 | 0.036735 | 0.041431 | 0.0034221 | 1.0616 |  | 0.805x of naive |  |
| matmul | 31x37x17 | tiled32 | kernel | ok | 30 | 0.006944 | 0.008192 | 0.0017818 | 5.6161 |  | 0.846x of naive |  |
| matmul | 31x37x17 | tiled32 | h2d | ok | 30 | 0.006768 | 0.00816 | 0.00062575 |  | 0.68322 |  |  |
| matmul | 31x37x17 | tiled32 | d2h | ok | 30 | 0.016112 | 0.016864 | 0.00067982 |  | 0.28476 |  |  |
| matmul | 31x37x17 | tiled32 | end_to_end | ok | 30 | 0.036657 | 0.040282 | 0.0018837 | 1.0639 |  | 0.807x of naive |  |
| matmul | 256x256x256 | naive | kernel | ok | 30 | 0.06856 | 0.070752 | 0.0026202 | 489.42 |  |  |  |
| matmul | 256x256x256 | naive | h2d | ok | 30 | 0.12958 | 0.16045 | 0.011008 |  | 4.0459 |  |  |
| matmul | 256x256x256 | naive | d2h | ok | 30 | 0.075552 | 0.1017 | 0.0098358 |  | 3.4697 |  |  |
| matmul | 256x256x256 | naive | end_to_end | ok | 30 | 0.28383 | 0.32375 | 0.016222 | 118.22 |  |  |  |
| matmul | 256x256x256 | tiled | kernel | ok | 30 | 0.049168 | 0.050816 | 0.0013971 | 682.44 |  | 1.394x of naive |  |
| matmul | 256x256x256 | tiled | h2d | ok | 30 | 0.12653 | 0.15808 | 0.0091922 |  | 4.1437 |  |  |
| matmul | 256x256x256 | tiled | d2h | ok | 30 | 0.0776 | 0.087744 | 0.0052286 |  | 3.3781 |  |  |
| matmul | 256x256x256 | tiled | end_to_end | ok | 30 | 0.26268 | 0.29565 | 0.010307 | 127.74 |  | 1.081x of naive |  |
| matmul | 256x256x256 | tiled32 | kernel | ok | 30 | 0.05032 | 0.051712 | 0.0011896 | 666.82 |  | 1.362x of naive |  |
| matmul | 256x256x256 | tiled32 | h2d | ok | 30 | 0.12666 | 0.15347 | 0.009022 |  | 4.1395 |  |  |
| matmul | 256x256x256 | tiled32 | d2h | ok | 30 | 0.076992 | 0.08768 | 0.0043897 |  | 3.4048 |  |  |
| matmul | 256x256x256 | tiled32 | end_to_end | ok | 30 | 0.26428 | 0.28622 | 0.010478 | 126.97 |  | 1.074x of naive |  |
| matmul | 511x513x257 | naive | kernel | ok | 30 | 0.18864 | 0.19242 | 0.0022792 | 714.28 |  |  |  |
| matmul | 511x513x257 | naive | h2d | ok | 30 | 0.26656 | 0.34288 | 0.032937 |  | 3.9491 |  |  |
| matmul | 511x513x257 | naive | d2h | ok | 30 | 0.27581 | 0.3175 | 0.019896 |  | 3.8018 |  |  |
| matmul | 511x513x257 | naive | end_to_end | ok | 30 | 0.75187 | 0.82917 | 0.0394 | 179.21 |  |  |  |
| matmul | 511x513x257 | tiled | kernel | ok | 30 | 0.1644 | 0.16611 | 0.0033044 | 819.6 |  | 1.147x of naive |  |
| matmul | 511x513x257 | tiled | h2d | ok | 30 | 0.25005 | 0.25936 | 0.0046074 |  | 4.2099 |  |  |
| matmul | 511x513x257 | tiled | d2h | ok | 30 | 0.2625 | 0.29104 | 0.013078 |  | 3.9946 |  |  |
| matmul | 511x513x257 | tiled | end_to_end | ok | 30 | 0.68674 | 0.7215 | 0.015101 | 196.21 |  | 1.095x of naive |  |
| matmul | 511x513x257 | tiled32 | kernel | ok | 30 | 0.16096 | 0.1664 | 0.0020372 | 837.11 |  | 1.172x of naive |  |
| matmul | 511x513x257 | tiled32 | h2d | ok | 30 | 0.26507 | 0.28653 | 0.014105 |  | 3.9713 |  |  |
| matmul | 511x513x257 | tiled32 | d2h | ok | 30 | 0.28587 | 0.33421 | 0.021479 |  | 3.668 |  |  |
| matmul | 511x513x257 | tiled32 | end_to_end | ok | 30 | 0.72202 | 0.7615 | 0.02896 | 186.62 |  | 1.041x of naive |  |
| transpose | 31x37 | naive | kernel | ok | 30 | 0.00464 | 0.005856 | 0.00063204 |  | 1.9776 |  |  |
| transpose | 31x37 | naive | h2d | ok | 30 | 0.004912 | 0.005792 | 0.00057025 |  | 0.93404 |  |  |
| transpose | 31x37 | naive | d2h | ok | 30 | 0.009904 | 0.01088 | 0.0012317 |  | 0.46325 |  |  |
| transpose | 31x37 | naive | end_to_end | ok | 30 | 0.026792 | 0.033532 | 0.0021685 |  | 0.34248 |  |  |
| transpose | 31x37 | tiled | kernel | ok | 30 | 0.005664 | 0.006144 | 0.00061263 |  | 1.6201 | 0.819x of naive |  |
| transpose | 31x37 | tiled | h2d | ok | 30 | 0.004608 | 0.005792 | 0.00060293 |  | 0.99566 |  |  |
| transpose | 31x37 | tiled | d2h | ok | 30 | 0.01744 | 0.018464 | 0.0017778 |  | 0.26307 |  |  |
| transpose | 31x37 | tiled | end_to_end | ok | 30 | 0.03483 | 0.03989 | 0.0021635 |  | 0.26345 | 0.769x of naive |  |
| transpose | 31x37 | padded | kernel | ok | 30 | 0.004992 | 0.00592 | 0.00057447 |  | 1.8381 | 0.929x of naive |  |
| transpose | 31x37 | padded | h2d | ok | 30 | 0.00472 | 0.005632 | 0.00052417 |  | 0.97203 |  |  |
| transpose | 31x37 | padded | d2h | ok | 30 | 0.00984 | 0.017344 | 0.0023164 |  | 0.46626 |  |  |
| transpose | 31x37 | padded | end_to_end | ok | 30 | 0.0268 | 0.034738 | 0.0022624 |  | 0.34238 | 1.000x of naive |  |
| transpose | 31x37 | tiled16 | kernel | ok | 30 | 0.004496 | 0.005536 | 0.00050658 |  | 2.0409 | 1.032x of naive |  |
| transpose | 31x37 | tiled16 | h2d | ok | 30 | 0.00448 | 0.01024 | 0.0017131 |  | 1.0241 |  |  |
| transpose | 31x37 | tiled16 | d2h | ok | 30 | 0.009904 | 0.0152 | 0.0025068 |  | 0.46325 |  |  |
| transpose | 31x37 | tiled16 | end_to_end | ok | 30 | 0.026402 | 0.034064 | 0.00299 |  | 0.34756 | 1.015x of naive |  |
| transpose | 31x37 | padded16 | kernel | ok | 30 | 0.0044 | 0.005408 | 0.00047062 |  | 2.0855 | 1.055x of naive |  |
| transpose | 31x37 | padded16 | h2d | ok | 30 | 0.004576 | 0.005792 | 0.0006013 |  | 1.0026 |  |  |
| transpose | 31x37 | padded16 | d2h | ok | 30 | 0.01 | 0.01344 | 0.0022423 |  | 0.4588 |  |  |
| transpose | 31x37 | padded16 | end_to_end | ok | 30 | 0.026262 | 0.03056 | 0.0021384 |  | 0.34941 | 1.020x of naive |  |
| transpose | 31x37 | copy | kernel | ok | 30 | 0.004224 | 0.005952 | 0.0043072 |  | 2.1723 |  |  |
| transpose | 31x37 | copy | h2d | ok | 30 | 0.004752 | 0.007968 | 0.0014263 |  | 0.96549 |  |  |
| transpose | 31x37 | copy | d2h | ok | 30 | 0.010112 | 0.012128 | 0.00084222 |  | 0.45372 |  |  |
| transpose | 31x37 | copy | end_to_end | ok | 30 | 0.0265 | 0.032662 | 0.0048408 |  | 0.34626 |  |  |
| transpose | 1024x1024 | naive | kernel | ok | 30 | 0.05688 | 0.06192 | 0.0029916 |  | 147.48 |  |  |
| transpose | 1024x1024 | naive | h2d | ok | 30 | 0.90558 | 0.97341 | 0.037049 |  | 4.6316 |  |  |
| transpose | 1024x1024 | naive | d2h | ok | 30 | 0.83483 | 0.91462 | 0.039319 |  | 5.0241 |  |  |
| transpose | 1024x1024 | naive | end_to_end | ok | 30 | 1.8132 | 1.9907 | 0.066682 |  | 4.6264 |  |  |
| transpose | 1024x1024 | tiled | kernel | ok | 30 | 0.064368 | 0.069728 | 0.0037548 |  | 130.32 | 0.884x of naive |  |
| transpose | 1024x1024 | tiled | h2d | ok | 30 | 0.89355 | 0.94285 | 0.021416 |  | 4.694 |  |  |
| transpose | 1024x1024 | tiled | d2h | ok | 30 | 0.92912 | 1.0117 | 0.046703 |  | 4.5143 |  |  |
| transpose | 1024x1024 | tiled | end_to_end | ok | 30 | 1.9073 | 1.9876 | 0.051644 |  | 4.3982 | 0.951x of naive |  |
| transpose | 1024x1024 | padded | kernel | ok | 30 | 0.045072 | 0.048064 | 0.001494 |  | 186.12 | 1.262x of naive |  |
| transpose | 1024x1024 | padded | h2d | ok | 30 | 0.89189 | 0.97059 | 0.029701 |  | 4.7027 |  |  |
| transpose | 1024x1024 | padded | d2h | ok | 30 | 0.93138 | 0.9889 | 0.023021 |  | 4.5033 |  |  |
| transpose | 1024x1024 | padded | end_to_end | ok | 30 | 1.8853 | 1.9538 | 0.036715 |  | 4.4494 | 0.962x of naive |  |
| transpose | 1024x1024 | tiled16 | kernel | ok | 30 | 0.044192 | 0.045664 | 0.0012618 |  | 189.82 | 1.287x of naive |  |
| transpose | 1024x1024 | tiled16 | h2d | ok | 30 | 0.88859 | 0.94198 | 0.020341 |  | 4.7202 |  |  |
| transpose | 1024x1024 | tiled16 | d2h | ok | 30 | 0.90285 | 1.0103 | 0.03718 |  | 4.6456 |  |  |
| transpose | 1024x1024 | tiled16 | end_to_end | ok | 30 | 1.8496 | 1.9825 | 0.048411 |  | 4.5353 | 0.980x of naive |  |
| transpose | 1024x1024 | padded16 | kernel | ok | 30 | 0.052208 | 0.055936 | 0.0057047 |  | 160.68 | 1.089x of naive |  |
| transpose | 1024x1024 | padded16 | h2d | ok | 30 | 0.89478 | 0.95798 | 0.025562 |  | 4.6875 |  |  |
| transpose | 1024x1024 | padded16 | d2h | ok | 30 | 0.88016 | 0.92886 | 0.029324 |  | 4.7654 |  |  |
| transpose | 1024x1024 | padded16 | end_to_end | ok | 30 | 1.8494 | 1.9126 | 0.043741 |  | 4.5358 | 0.980x of naive |  |
| transpose | 1024x1024 | copy | kernel | ok | 30 | 0.042144 | 0.044672 | 0.0014338 |  | 199.05 |  |  |
| transpose | 1024x1024 | copy | h2d | ok | 30 | 0.9125 | 1.008 | 0.046911 |  | 4.5965 |  |  |
| transpose | 1024x1024 | copy | d2h | ok | 30 | 0.89982 | 1.0386 | 0.068323 |  | 4.6612 |  |  |
| transpose | 1024x1024 | copy | end_to_end | ok | 30 | 1.8697 | 2.0848 | 0.10675 |  | 4.4865 |  |  |
| transpose | 2049x2047 | naive | kernel | ok | 30 | 0.27672 | 0.28272 | 0.0029368 |  | 121.26 |  |  |
| transpose | 2049x2047 | naive | h2d | ok | 30 | 3.566 | 3.6262 | 0.063538 |  | 4.7047 |  |  |
| transpose | 2049x2047 | naive | d2h | ok | 30 | 3.5773 | 3.8215 | 0.12625 |  | 4.6899 |  |  |
| transpose | 2049x2047 | naive | end_to_end | ok | 30 | 7.4091 | 7.6939 | 0.16787 |  | 4.5288 |  |  |
| transpose | 2049x2047 | tiled | kernel | ok | 30 | 0.55334 | 0.55814 | 0.0077617 |  | 60.639 | 0.500x of naive |  |
| transpose | 2049x2047 | tiled | h2d | ok | 30 | 3.5156 | 3.7987 | 0.1047 |  | 4.7722 |  |  |
| transpose | 2049x2047 | tiled | d2h | ok | 30 | 3.9291 | 4.4307 | 0.17314 |  | 4.27 |  |  |
| transpose | 2049x2047 | tiled | end_to_end | ok | 30 | 8.0205 | 8.5107 | 0.2281 |  | 4.1836 | 0.924x of naive |  |
| transpose | 2049x2047 | padded | kernel | ok | 30 | 0.28811 | 0.30371 | 0.0043566 |  | 116.46 | 0.960x of naive |  |
| transpose | 2049x2047 | padded | h2d | ok | 30 | 3.5861 | 3.8754 | 0.15044 |  | 4.6784 |  |  |
| transpose | 2049x2047 | padded | d2h | ok | 30 | 3.9396 | 4.3308 | 0.16816 |  | 4.2587 |  |  |
| transpose | 2049x2047 | padded | end_to_end | ok | 30 | 7.8162 | 8.4527 | 0.27876 |  | 4.2929 | 0.948x of naive |  |
| transpose | 2049x2047 | tiled16 | kernel | ok | 30 | 0.28314 | 0.29062 | 0.0028161 |  | 118.51 | 0.977x of naive |  |
| transpose | 2049x2047 | tiled16 | h2d | ok | 30 | 3.5531 | 3.7428 | 0.1385 |  | 4.7219 |  |  |
| transpose | 2049x2047 | tiled16 | d2h | ok | 30 | 4.029 | 4.2409 | 0.15677 |  | 4.1641 |  |  |
| transpose | 2049x2047 | tiled16 | end_to_end | ok | 30 | 7.8886 | 8.186 | 0.28049 |  | 4.2535 | 0.939x of naive |  |
| transpose | 2049x2047 | padded16 | kernel | ok | 30 | 0.27027 | 0.27629 | 0.0025868 |  | 124.15 | 1.024x of naive |  |
| transpose | 2049x2047 | padded16 | h2d | ok | 30 | 3.5533 | 3.7412 | 0.075982 |  | 4.7216 |  |  |
| transpose | 2049x2047 | padded16 | d2h | ok | 30 | 4.0416 | 4.1857 | 0.087505 |  | 4.1512 |  |  |
| transpose | 2049x2047 | padded16 | end_to_end | ok | 30 | 7.8401 | 8.1222 | 0.11647 |  | 4.2798 | 0.945x of naive |  |
| transpose | 2049x2047 | copy | kernel | ok | 30 | 0.1469 | 0.15235 | 0.0019832 |  | 228.42 |  |  |
| transpose | 2049x2047 | copy | h2d | ok | 30 | 3.6013 | 3.8739 | 0.11469 |  | 4.6587 |  |  |
| transpose | 2049x2047 | copy | d2h | ok | 30 | 4.0842 | 4.5954 | 0.21279 |  | 4.1079 |  |  |
| transpose | 2049x2047 | copy | end_to_end | ok | 30 | 7.831 | 8.5125 | 0.26034 |  | 4.2848 |  |  |
| reduce | 1003 | basic | kernel | ok | 30 | 0.012192 | 0.014368 | 0.0011086 |  | 0.3294 |  |  |
| reduce | 1003 | basic | h2d | ok | 30 | 0.004592 | 0.006176 | 0.0032571 |  | 0.87369 |  |  |
| reduce | 1003 | basic | d2h | ok | 30 | 0.012992 | 0.033216 | 0.0061604 |  | 0.00030788 |  |  |
| reduce | 1003 | basic | end_to_end | ok | 30 | 0.038472 | 0.058905 | 0.0068897 |  | 0.10439 |  |  |
| reduce | 1003 | warp | kernel | ok | 30 | 0.01056 | 0.029568 | 0.012033 |  | 0.3803 | 1.155x of basic |  |
| reduce | 1003 | warp | h2d | ok | 30 | 0.00456 | 0.005952 | 0.00060642 |  | 0.87982 |  |  |
| reduce | 1003 | warp | d2h | ok | 30 | 0.013984 | 0.01728 | 0.0035412 |  | 0.00028604 |  |  |
| reduce | 1003 | warp | end_to_end | ok | 30 | 0.038009 | 0.060752 | 0.01321 |  | 0.10566 | 1.012x of basic |  |
| reduce | 65537 | basic | kernel | ok | 30 | 0.029568 | 0.030752 | 0.0016918 |  | 8.8661 |  |  |
| reduce | 65537 | basic | h2d | ok | 30 | 0.07368 | 0.08208 | 0.0033864 |  | 3.5579 |  |  |
| reduce | 65537 | basic | d2h | ok | 30 | 0.011968 | 0.012512 | 0.00036774 |  | 0.00033422 |  |  |
| reduce | 65537 | basic | end_to_end | ok | 30 | 0.12398 | 0.13259 | 0.0031675 |  | 2.1144 |  |  |
| reduce | 65537 | warp | kernel | ok | 30 | 0.025328 | 0.02672 | 0.0017462 |  | 10.35 | 1.167x of basic |  |
| reduce | 65537 | warp | h2d | ok | 30 | 0.073424 | 0.091744 | 0.0066502 |  | 3.5703 |  |  |
| reduce | 65537 | warp | d2h | ok | 30 | 0.017008 | 0.017696 | 0.00062276 |  | 0.00023518 |  |  |
| reduce | 65537 | warp | end_to_end | ok | 30 | 0.12435 | 0.13758 | 0.0065354 |  | 2.1083 | 0.997x of basic |  |
| reduce | 4194304 | basic | kernel | ok | 30 | 0.39362 | 0.39584 | 0.0024754 |  | 42.623 |  |  |
| reduce | 4194304 | basic | h2d | ok | 30 | 3.3535 | 3.5713 | 0.07552 |  | 5.0028 |  |  |
| reduce | 4194304 | basic | d2h | ok | 30 | 0.016512 | 0.018816 | 0.0022668 |  | 0.00024225 |  |  |
| reduce | 4194304 | basic | end_to_end | ok | 30 | 3.7684 | 3.9869 | 0.075273 |  | 4.4521 |  |  |
| reduce | 4194304 | warp | kernel | ok | 30 | 0.22397 | 0.22672 | 0.0017706 |  | 74.909 | 1.757x of basic |  |
| reduce | 4194304 | warp | h2d | ok | 30 | 3.3721 | 3.6781 | 0.12491 |  | 4.9753 |  |  |
| reduce | 4194304 | warp | d2h | ok | 30 | 0.012096 | 0.015712 | 0.0015164 |  | 0.00033069 |  |  |
| reduce | 4194304 | warp | end_to_end | ok | 30 | 3.6181 | 3.9212 | 0.12527 |  | 4.6371 | 1.042x of basic |  |
| vector | 1003 | unfused | kernel | ok | 30 | 0.010256 | 0.01456 | 0.003938 |  | 1.1736 |  |  |
| vector | 1003 | unfused | h2d | ok | 30 | 0.00776 | 0.027712 | 0.0077042 |  | 1.034 |  |  |
| vector | 1003 | unfused | d2h | ok | 30 | 0.01616 | 0.027008 | 0.0041052 |  | 0.24827 |  |  |
| vector | 1003 | unfused | end_to_end | ok | 30 | 0.043377 | 0.072939 | 0.0099833 |  | 0.27747 |  |  |
| vector | 1003 | fused | kernel | ok | 30 | 0.007472 | 0.02544 | 0.0052607 |  | 1.6108 | 1.373x of unfused |  |
| vector | 1003 | fused | h2d | ok | 30 | 0.008 | 0.022528 | 0.0054099 |  | 1.003 |  |  |
| vector | 1003 | fused | d2h | ok | 30 | 0.018016 | 0.035488 | 0.0068972 |  | 0.22269 |  |  |
| vector | 1003 | fused | end_to_end | ok | 30 | 0.043158 | 0.069213 | 0.01039 |  | 0.27889 | 1.005x of unfused |  |
| vector | 65537 | unfused | kernel | ok | 30 | 0.018096 | 0.020928 | 0.0011132 |  | 43.46 |  |  |
| vector | 65537 | unfused | h2d | ok | 30 | 0.13168 | 0.15178 | 0.0073389 |  | 3.9816 |  |  |
| vector | 65537 | unfused | d2h | ok | 30 | 0.072064 | 0.08944 | 0.0078973 |  | 3.6377 |  |  |
| vector | 65537 | unfused | end_to_end | ok | 30 | 0.23175 | 0.26403 | 0.012505 |  | 3.3936 |  |  |
| vector | 65537 | fused | kernel | ok | 30 | 0.012784 | 0.01536 | 0.000998 |  | 61.518 | 1.416x of unfused |  |
| vector | 65537 | fused | h2d | ok | 30 | 0.1301 | 0.14115 | 0.0044815 |  | 4.0301 |  |  |
| vector | 65537 | fused | d2h | ok | 30 | 0.070608 | 0.083488 | 0.010491 |  | 3.7127 |  |  |
| vector | 65537 | fused | end_to_end | ok | 30 | 0.22315 | 0.24696 | 0.011297 |  | 3.5243 | 1.039x of unfused |  |
| vector | 4194304 | unfused | kernel | ok | 30 | 0.34725 | 0.35005 | 0.0019975 |  | 144.94 |  |  |
| vector | 4194304 | unfused | h2d | ok | 30 | 7.1141 | 8.3796 | 0.50779 |  | 4.7166 |  |  |
| vector | 4194304 | unfused | d2h | ok | 30 | 3.5977 | 4.5106 | 0.35085 |  | 4.6633 |  |  |
| vector | 4194304 | unfused | end_to_end | ok | 30 | 11.118 | 13.25 | 0.84962 |  | 4.5272 |  |  |
| vector | 4194304 | fused | kernel | ok | 30 | 0.19726 | 0.19936 | 0.0016061 |  | 255.15 | 1.760x of unfused |  |
| vector | 4194304 | fused | h2d | ok | 30 | 7.353 | 7.977 | 0.24445 |  | 4.5634 |  |  |
| vector | 4194304 | fused | d2h | ok | 30 | 3.8916 | 5.0291 | 0.37761 |  | 4.3112 |  |  |
| vector | 4194304 | fused | end_to_end | ok | 30 | 11.491 | 12.912 | 0.48527 |  | 4.3799 | 0.967x of unfused |  |

































Slower than the matched baseline: matmul 31x37x17 tiled, matmul 31x37x17 tiled, matmul 31x37x17 tiled32, matmul 31x37x17 tiled32, transpose 31x37 tiled, transpose 31x37 tiled, transpose 31x37 padded, transpose 31x37 padded, transpose 1024x1024 tiled, transpose 1024x1024 tiled, transpose 1024x1024 padded, transpose 1024x1024 tiled16, transpose 1024x1024 padded16, transpose 2049x2047 tiled, transpose 2049x2047 tiled, transpose 2049x2047 padded, transpose 2049x2047 padded, transpose 2049x2047 tiled16, transpose 2049x2047 tiled16, transpose 2049x2047 padded16, reduce 65537 warp, vector 4194304 fused.

- kernel medians below 0.02 ms include launch cost and timer granularity, so do not quote these speedups as kernel gains: rows 4, 8, 40, 44, 48, 52, 112, 136, 144

## full-cuda-reverse: cuda on Tesla T4

| field | value |
| --- | --- |
| run_id | 1798015373110454951-796024524 |
| backend | cuda |
| device | Tesla T4 |
| os | Linux |
| compiler | GNU 13.3.0 + NVCC 13.0 |
| flags | Release C++17 -O3 -DNDEBUG CUDA_ARCH 75 |
| driver | 13000 |
| toolkit | 13000 |
| compute_capability | 7.5 |
| seed | 1234 |
| case_order | reverse |

| op | shape | variant | scope | status | n | median ms | p95 ms | stddev ms | GFLOP/s | effective GB/s | speedup | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vector | 4194304 | fused | kernel | ok | 30 | 0.19469 | 0.19654 | 0.0025377 |  | 258.52 | 1.737x of unfused |  |
| vector | 4194304 | fused | h2d | ok | 30 | 7.3624 | 7.9772 | 0.52356 |  | 4.5576 |  |  |
| vector | 4194304 | fused | d2h | ok | 30 | 3.8915 | 4.3204 | 0.38482 |  | 4.3113 |  |  |
| vector | 4194304 | fused | end_to_end | ok | 30 | 11.427 | 13.908 | 0.76763 |  | 4.4048 | 0.984x of unfused |  |
| vector | 4194304 | unfused | kernel | ok | 30 | 0.33824 | 0.3496 | 0.0082485 |  | 148.8 |  |  |
| vector | 4194304 | unfused | h2d | ok | 30 | 7.1813 | 7.4908 | 0.1738 |  | 4.6725 |  |  |
| vector | 4194304 | unfused | d2h | ok | 30 | 3.7141 | 4.211 | 0.19236 |  | 4.5171 |  |  |
| vector | 4194304 | unfused | end_to_end | ok | 30 | 11.247 | 11.627 | 0.31027 |  | 4.4751 |  |  |
| vector | 65537 | fused | kernel | ok | 30 | 0.014832 | 0.015808 | 0.0013154 |  | 53.023 | 1.323x of unfused |  |
| vector | 65537 | fused | h2d | ok | 30 | 0.13155 | 0.1513 | 0.0095447 |  | 3.9855 |  |  |
| vector | 65537 | fused | d2h | ok | 30 | 0.0728 | 0.096064 | 0.011685 |  | 3.6009 |  |  |
| vector | 65537 | fused | end_to_end | ok | 30 | 0.22931 | 0.28143 | 0.01581 |  | 3.4296 | 1.018x of unfused |  |
| vector | 65537 | unfused | kernel | ok | 30 | 0.019616 | 0.020992 | 0.0025036 |  | 40.092 |  |  |
| vector | 65537 | unfused | h2d | ok | 30 | 0.12944 | 0.17869 | 0.014423 |  | 4.0505 |  |  |
| vector | 65537 | unfused | d2h | ok | 30 | 0.074336 | 0.087264 | 0.005193 |  | 3.5265 |  |  |
| vector | 65537 | unfused | end_to_end | ok | 30 | 0.23349 | 0.28058 | 0.015032 |  | 3.3682 |  |  |
| vector | 1003 | fused | kernel | ok | 30 | 0.006224 | 0.007456 | 0.00046897 |  | 1.9338 | 1.609x of unfused |  |
| vector | 1003 | fused | h2d | ok | 30 | 0.007776 | 0.008416 | 0.00061467 |  | 1.0319 |  |  |
| vector | 1003 | fused | d2h | ok | 30 | 0.017136 | 0.018176 | 0.00055019 |  | 0.23413 |  |  |
| vector | 1003 | fused | end_to_end | ok | 30 | 0.039808 | 0.042618 | 0.0011688 |  | 0.30235 | 1.074x of unfused |  |
| vector | 1003 | unfused | kernel | ok | 30 | 0.010016 | 0.010272 | 0.00056979 |  | 1.2017 |  |  |
| vector | 1003 | unfused | h2d | ok | 30 | 0.007776 | 0.00832 | 0.00064142 |  | 1.0319 |  |  |
| vector | 1003 | unfused | d2h | ok | 30 | 0.016704 | 0.017888 | 0.00060431 |  | 0.24018 |  |  |
| vector | 1003 | unfused | end_to_end | ok | 30 | 0.042751 | 0.045255 | 0.001607 |  | 0.28153 |  |  |
| reduce | 4194304 | warp | kernel | ok | 30 | 0.22238 | 0.22755 | 0.0023817 |  | 75.443 | 1.763x of basic |  |
| reduce | 4194304 | warp | h2d | ok | 30 | 3.3439 | 3.4977 | 0.06576 |  | 5.0172 |  |  |
| reduce | 4194304 | warp | d2h | ok | 30 | 0.012656 | 0.02304 | 0.0032396 |  | 0.00031606 |  |  |
| reduce | 4194304 | warp | end_to_end | ok | 30 | 3.5913 | 3.7439 | 0.065039 |  | 4.6717 | 1.098x of basic |  |
| reduce | 4194304 | basic | kernel | ok | 30 | 0.39208 | 0.39571 | 0.0034249 |  | 42.79 |  |  |
| reduce | 4194304 | basic | h2d | ok | 30 | 3.5263 | 3.7503 | 0.093105 |  | 4.7577 |  |  |
| reduce | 4194304 | basic | d2h | ok | 30 | 0.016096 | 0.020288 | 0.0024172 |  | 0.00024851 |  |  |
| reduce | 4194304 | basic | end_to_end | ok | 30 | 3.942 | 4.1678 | 0.093484 |  | 4.256 |  |  |
| reduce | 65537 | warp | kernel | ok | 30 | 0.019296 | 0.0264 | 0.0030959 |  | 13.586 | 1.490x of basic |  |
| reduce | 65537 | warp | h2d | ok | 30 | 0.07536 | 0.089632 | 0.004814 |  | 3.4786 |  |  |
| reduce | 65537 | warp | d2h | ok | 30 | 0.016736 | 0.018112 | 0.0011005 |  | 0.00023901 |  |  |
| reduce | 65537 | warp | end_to_end | ok | 30 | 0.12206 | 0.13448 | 0.0055539 |  | 2.1477 | 1.042x of basic |  |
| reduce | 65537 | basic | kernel | ok | 30 | 0.028752 | 0.030496 | 0.0020457 |  | 9.1177 |  |  |
| reduce | 65537 | basic | h2d | ok | 30 | 0.07728 | 0.094176 | 0.0065676 |  | 3.3922 |  |  |
| reduce | 65537 | basic | d2h | ok | 30 | 0.012112 | 0.012896 | 0.0020418 |  | 0.00033025 |  |  |
| reduce | 65537 | basic | end_to_end | ok | 30 | 0.12713 | 0.14278 | 0.0067808 |  | 2.062 |  |  |
| reduce | 1003 | warp | kernel | ok | 30 | 0.010832 | 0.014336 | 0.0013267 |  | 0.37075 | 1.134x of basic |  |
| reduce | 1003 | warp | h2d | ok | 30 | 0.004544 | 0.006176 | 0.00072876 |  | 0.88292 |  |  |
| reduce | 1003 | warp | d2h | ok | 30 | 0.016176 | 0.037024 | 0.0058275 |  | 0.00024728 |  |  |
| reduce | 1003 | warp | end_to_end | ok | 30 | 0.040246 | 0.062012 | 0.0062854 |  | 0.099786 | 0.983x of basic |  |
| reduce | 1003 | basic | kernel | ok | 30 | 0.012288 | 0.01296 | 0.0020876 |  | 0.32682 |  |  |
| reduce | 1003 | basic | h2d | ok | 30 | 0.004512 | 0.005472 | 0.00044459 |  | 0.88918 |  |  |
| reduce | 1003 | basic | d2h | ok | 30 | 0.014144 | 0.015424 | 0.00073373 |  | 0.00028281 |  |  |
| reduce | 1003 | basic | end_to_end | ok | 30 | 0.039551 | 0.052928 | 0.0045135 |  | 0.10154 |  |  |
| transpose | 2049x2047 | copy | kernel | ok | 30 | 0.14736 | 0.15302 | 0.0022179 |  | 227.7 |  |  |
| transpose | 2049x2047 | copy | h2d | ok | 30 | 3.5989 | 3.9078 | 0.13098 |  | 4.6618 |  |  |
| transpose | 2049x2047 | copy | d2h | ok | 30 | 3.6658 | 3.8816 | 0.13042 |  | 4.5767 |  |  |
| transpose | 2049x2047 | copy | end_to_end | ok | 30 | 7.4246 | 7.9394 | 0.24263 |  | 4.5193 |  |  |
| transpose | 2049x2047 | padded16 | kernel | ok | 30 | 0.2695 | 0.27469 | 0.0030456 |  | 124.5 | 1.053x of naive |  |
| transpose | 2049x2047 | padded16 | h2d | ok | 30 | 3.5669 | 3.9639 | 0.13753 |  | 4.7036 |  |  |
| transpose | 2049x2047 | padded16 | d2h | ok | 30 | 3.5993 | 3.9849 | 0.13951 |  | 4.6612 |  |  |
| transpose | 2049x2047 | padded16 | end_to_end | ok | 30 | 7.4265 | 8.2894 | 0.26368 |  | 4.5182 | 1.009x of naive |  |
| transpose | 2049x2047 | tiled16 | kernel | ok | 30 | 0.2823 | 0.28794 | 0.0025786 |  | 118.86 | 1.005x of naive |  |
| transpose | 2049x2047 | tiled16 | h2d | ok | 30 | 3.5541 | 3.8495 | 0.10687 |  | 4.7206 |  |  |
| transpose | 2049x2047 | tiled16 | d2h | ok | 30 | 3.6054 | 4.0005 | 0.14686 |  | 4.6533 |  |  |
| transpose | 2049x2047 | tiled16 | end_to_end | ok | 30 | 7.4565 | 8.1376 | 0.22736 |  | 4.5 | 1.004x of naive |  |
| transpose | 2049x2047 | padded | kernel | ok | 30 | 0.28885 | 0.29229 | 0.0019345 |  | 116.17 | 0.982x of naive |  |
| transpose | 2049x2047 | padded | h2d | ok | 30 | 3.6406 | 4.0165 | 0.14858 |  | 4.6083 |  |  |
| transpose | 2049x2047 | padded | d2h | ok | 30 | 3.6727 | 4.3408 | 0.2039 |  | 4.568 |  |  |
| transpose | 2049x2047 | padded | end_to_end | ok | 30 | 7.6019 | 8.3362 | 0.28608 |  | 4.4139 | 0.985x of naive |  |
| transpose | 2049x2047 | tiled | kernel | ok | 30 | 0.55333 | 0.5583 | 0.0032143 |  | 60.641 | 0.513x of naive |  |
| transpose | 2049x2047 | tiled | h2d | ok | 30 | 3.6122 | 3.9168 | 0.11259 |  | 4.6446 |  |  |
| transpose | 2049x2047 | tiled | d2h | ok | 30 | 3.6299 | 3.8004 | 0.10646 |  | 4.6219 |  |  |
| transpose | 2049x2047 | tiled | end_to_end | ok | 30 | 7.7907 | 8.2287 | 0.18085 |  | 4.307 | 0.961x of naive |  |
| transpose | 2049x2047 | naive | kernel | ok | 30 | 0.2837 | 0.28854 | 0.0022858 |  | 118.28 |  |  |
| transpose | 2049x2047 | naive | h2d | ok | 30 | 3.5872 | 3.9176 | 0.12757 |  | 4.6769 |  |  |
| transpose | 2049x2047 | naive | d2h | ok | 30 | 3.5947 | 4.0584 | 0.16948 |  | 4.6672 |  |  |
| transpose | 2049x2047 | naive | end_to_end | ok | 30 | 7.49 | 8.1129 | 0.26463 |  | 4.4799 |  |  |
| transpose | 1024x1024 | copy | kernel | ok | 30 | 0.046688 | 0.048032 | 0.0015366 |  | 179.67 |  |  |
| transpose | 1024x1024 | copy | h2d | ok | 30 | 0.90074 | 0.97293 | 0.029656 |  | 4.6565 |  |  |
| transpose | 1024x1024 | copy | d2h | ok | 30 | 0.86021 | 0.93443 | 0.032614 |  | 4.8759 |  |  |
| transpose | 1024x1024 | copy | end_to_end | ok | 30 | 1.8328 | 1.907 | 0.052164 |  | 4.5769 |  |  |
| transpose | 1024x1024 | padded16 | kernel | ok | 30 | 0.061856 | 0.063296 | 0.0014072 |  | 135.62 | 1.365x of naive |  |
| transpose | 1024x1024 | padded16 | h2d | ok | 30 | 0.90078 | 0.98454 | 0.030271 |  | 4.6563 |  |  |
| transpose | 1024x1024 | padded16 | d2h | ok | 30 | 0.82566 | 0.95114 | 0.044428 |  | 5.0799 |  |  |
| transpose | 1024x1024 | padded16 | end_to_end | ok | 30 | 1.7971 | 1.9985 | 0.070695 |  | 4.6679 | 1.004x of naive |  |
| transpose | 1024x1024 | tiled16 | kernel | ok | 30 | 0.069488 | 0.072 | 0.0015781 |  | 120.72 | 1.215x of naive |  |
| transpose | 1024x1024 | tiled16 | h2d | ok | 30 | 0.90154 | 0.97114 | 0.039258 |  | 4.6524 |  |  |
| transpose | 1024x1024 | tiled16 | d2h | ok | 30 | 0.84258 | 0.8913 | 0.02542 |  | 4.978 |  |  |
| transpose | 1024x1024 | tiled16 | end_to_end | ok | 30 | 1.832 | 1.9374 | 0.050735 |  | 4.5789 | 0.985x of naive |  |
| transpose | 1024x1024 | padded | kernel | ok | 30 | 0.078528 | 0.080768 | 0.0011145 |  | 106.82 | 1.075x of naive |  |
| transpose | 1024x1024 | padded | h2d | ok | 30 | 0.90827 | 1.0027 | 0.039757 |  | 4.6179 |  |  |
| transpose | 1024x1024 | padded | d2h | ok | 30 | 0.83998 | 0.96003 | 0.055541 |  | 4.9933 |  |  |
| transpose | 1024x1024 | padded | end_to_end | ok | 30 | 1.8448 | 2.0528 | 0.08787 |  | 4.5472 | 0.978x of naive |  |
| transpose | 1024x1024 | tiled | kernel | ok | 30 | 0.15035 | 0.15446 | 0.0023729 |  | 55.793 | 0.561x of naive |  |
| transpose | 1024x1024 | tiled | h2d | ok | 30 | 0.90379 | 1.0137 | 0.043862 |  | 4.6408 |  |  |
| transpose | 1024x1024 | tiled | d2h | ok | 30 | 0.83176 | 0.94557 | 0.050764 |  | 5.0427 |  |  |
| transpose | 1024x1024 | tiled | end_to_end | ok | 30 | 1.8988 | 2.0884 | 0.081087 |  | 4.4178 | 0.950x of naive |  |
| transpose | 1024x1024 | naive | kernel | ok | 30 | 0.084416 | 0.087904 | 0.0022641 |  | 99.372 |  |  |
| transpose | 1024x1024 | naive | h2d | ok | 30 | 0.89059 | 0.96131 | 0.024413 |  | 4.7096 |  |  |
| transpose | 1024x1024 | naive | d2h | ok | 30 | 0.81002 | 0.86614 | 0.030605 |  | 5.1781 |  |  |
| transpose | 1024x1024 | naive | end_to_end | ok | 30 | 1.8048 | 1.8681 | 0.044702 |  | 4.648 |  |  |
| transpose | 31x37 | copy | kernel | ok | 30 | 0.006176 | 0.00704 | 0.00045561 |  | 1.4858 |  |  |
| transpose | 31x37 | copy | h2d | ok | 30 | 0.005296 | 0.006048 | 0.00058471 |  | 0.86631 |  |  |
| transpose | 31x37 | copy | d2h | ok | 30 | 0.017808 | 0.025728 | 0.0033461 |  | 0.25764 |  |  |
| transpose | 31x37 | copy | end_to_end | ok | 30 | 0.038145 | 0.045722 | 0.0039902 |  | 0.24055 |  |  |
| transpose | 31x37 | padded16 | kernel | ok | 30 | 0.006432 | 0.008608 | 0.0080238 |  | 1.4266 | 0.988x of naive |  |
| transpose | 31x37 | padded16 | h2d | ok | 30 | 0.005152 | 0.007328 | 0.0021429 |  | 0.89053 |  |  |
| transpose | 31x37 | padded16 | d2h | ok | 30 | 0.017456 | 0.018688 | 0.0023349 |  | 0.26283 |  |  |
| transpose | 31x37 | padded16 | end_to_end | ok | 30 | 0.038044 | 0.072365 | 0.010809 |  | 0.24119 | 0.977x of naive |  |
| transpose | 31x37 | tiled16 | kernel | ok | 30 | 0.006528 | 0.00752 | 0.00046722 |  | 1.4056 | 0.973x of naive |  |
| transpose | 31x37 | tiled16 | h2d | ok | 30 | 0.004944 | 0.005792 | 0.00058544 |  | 0.92799 |  |  |
| transpose | 31x37 | tiled16 | d2h | ok | 30 | 0.016992 | 0.017568 | 0.00081351 |  | 0.27001 |  |  |
| transpose | 31x37 | tiled16 | end_to_end | ok | 30 | 0.037198 | 0.039988 | 0.0023081 |  | 0.24668 | 0.999x of naive |  |
| transpose | 31x37 | padded | kernel | ok | 30 | 0.007616 | 0.01376 | 0.0036487 |  | 1.2048 | 0.834x of naive |  |
| transpose | 31x37 | padded | h2d | ok | 30 | 0.005008 | 0.006112 | 0.00057724 |  | 0.91613 |  |  |
| transpose | 31x37 | padded | d2h | ok | 30 | 0.017088 | 0.018464 | 0.0013893 |  | 0.26849 |  |  |
| transpose | 31x37 | padded | end_to_end | ok | 30 | 0.038626 | 0.045912 | 0.0038709 |  | 0.23756 | 0.962x of naive |  |
| transpose | 31x37 | tiled | kernel | ok | 30 | 0.008704 | 0.010048 | 0.0010256 |  | 1.0542 | 0.730x of naive |  |
| transpose | 31x37 | tiled | h2d | ok | 30 | 0.004784 | 0.005856 | 0.00052106 |  | 0.95903 |  |  |
| transpose | 31x37 | tiled | d2h | ok | 30 | 0.014672 | 0.015392 | 0.00096027 |  | 0.3127 |  |  |
| transpose | 31x37 | tiled | end_to_end | ok | 30 | 0.037028 | 0.037964 | 0.00054553 |  | 0.24781 | 1.004x of naive |  |
| transpose | 31x37 | naive | kernel | ok | 30 | 0.006352 | 0.00752 | 0.0020012 |  | 1.4446 |  |  |
| transpose | 31x37 | naive | h2d | ok | 30 | 0.004992 | 0.006112 | 0.0016113 |  | 0.91907 |  |  |
| transpose | 31x37 | naive | d2h | ok | 30 | 0.017024 | 0.017888 | 0.0037464 |  | 0.2695 |  |  |
| transpose | 31x37 | naive | end_to_end | ok | 30 | 0.037167 | 0.054556 | 0.0053659 |  | 0.24688 |  |  |
| matmul | 511x513x257 | tiled32 | kernel | ok | 30 | 0.42277 | 0.42934 | 0.0022276 | 318.71 |  | 1.165x of naive |  |
| matmul | 511x513x257 | tiled32 | h2d | ok | 30 | 0.24736 | 0.292 | 0.014965 |  | 4.2556 |  |  |
| matmul | 511x513x257 | tiled32 | d2h | ok | 30 | 0.2603 | 0.29373 | 0.013472 |  | 4.0283 |  |  |
| matmul | 511x513x257 | tiled32 | end_to_end | ok | 30 | 0.95363 | 0.99665 | 0.021105 | 141.29 |  | 1.060x of naive |  |
| matmul | 511x513x257 | tiled | kernel | ok | 30 | 0.42067 | 0.42234 | 0.0010553 | 320.3 |  | 1.171x of naive |  |
| matmul | 511x513x257 | tiled | h2d | ok | 30 | 0.24779 | 0.27107 | 0.0091555 |  | 4.2482 |  |  |
| matmul | 511x513x257 | tiled | d2h | ok | 30 | 0.264 | 0.30323 | 0.013342 |  | 3.9719 |  |  |
| matmul | 511x513x257 | tiled | end_to_end | ok | 30 | 0.95121 | 0.98152 | 0.015013 | 141.65 |  | 1.062x of naive |  |
| matmul | 511x513x257 | naive | kernel | ok | 30 | 0.49266 | 0.49706 | 0.001779 | 273.5 |  |  |  |
| matmul | 511x513x257 | naive | h2d | ok | 30 | 0.24648 | 0.2616 | 0.005249 |  | 4.2708 |  |  |
| matmul | 511x513x257 | naive | d2h | ok | 30 | 0.26098 | 0.30003 | 0.014558 |  | 4.0179 |  |  |
| matmul | 511x513x257 | naive | end_to_end | ok | 30 | 1.0105 | 1.0467 | 0.015996 | 133.34 |  |  |  |
| matmul | 256x256x256 | tiled32 | kernel | ok | 30 | 0.11856 | 0.12029 | 0.000903 | 283.02 |  | 1.408x of naive |  |
| matmul | 256x256x256 | tiled32 | h2d | ok | 30 | 0.12707 | 0.14211 | 0.0039869 |  | 4.1259 |  |  |
| matmul | 256x256x256 | tiled32 | d2h | ok | 30 | 0.070784 | 0.076512 | 0.0041354 |  | 3.7034 |  |  |
| matmul | 256x256x256 | tiled32 | end_to_end | ok | 30 | 0.32611 | 0.34175 | 0.0055969 | 102.89 |  | 1.154x of naive |  |
| matmul | 256x256x256 | tiled | kernel | ok | 30 | 0.11494 | 0.1167 | 0.00119 | 291.92 |  | 1.452x of naive |  |
| matmul | 256x256x256 | tiled | h2d | ok | 30 | 0.14317 | 0.16822 | 0.0088213 |  | 3.662 |  |  |
| matmul | 256x256x256 | tiled | d2h | ok | 30 | 0.080336 | 0.091808 | 0.0042529 |  | 3.2631 |  |  |
| matmul | 256x256x256 | tiled | end_to_end | ok | 30 | 0.35046 | 0.37789 | 0.010629 | 95.743 |  | 1.074x of naive |  |
| matmul | 256x256x256 | naive | kernel | ok | 30 | 0.16688 | 0.16912 | 0.0023557 | 201.07 |  |  |  |
| matmul | 256x256x256 | naive | h2d | ok | 30 | 0.12738 | 0.1431 | 0.0058817 |  | 4.1161 |  |  |
| matmul | 256x256x256 | naive | d2h | ok | 30 | 0.072064 | 0.08832 | 0.0078331 |  | 3.6377 |  |  |
| matmul | 256x256x256 | naive | end_to_end | ok | 30 | 0.37649 | 0.39493 | 0.010437 | 89.125 |  |  |  |
| matmul | 31x37x17 | tiled32 | kernel | ok | 30 | 0.012288 | 0.01376 | 0.00056249 | 3.1737 |  | 0.667x of naive |  |
| matmul | 31x37x17 | tiled32 | h2d | ok | 30 | 0.0068 | 0.008064 | 0.00069474 |  | 0.68 |  |  |
| matmul | 31x37x17 | tiled32 | d2h | ok | 30 | 0.011232 | 0.012576 | 0.00069107 |  | 0.40848 |  |  |
| matmul | 31x37x17 | tiled32 | end_to_end | ok | 30 | 0.039453 | 0.043562 | 0.0046352 | 0.98848 |  | 0.984x of naive |  |
| matmul | 31x37x17 | tiled | kernel | ok | 30 | 0.008928 | 0.009856 | 0.00060551 | 4.3681 |  | 0.918x of naive |  |
| matmul | 31x37x17 | tiled | h2d | ok | 30 | 0.006288 | 0.008192 | 0.00054746 |  | 0.73537 |  |  |
| matmul | 31x37x17 | tiled | d2h | ok | 30 | 0.014864 | 0.015808 | 0.00062196 |  | 0.30867 |  |  |
| matmul | 31x37x17 | tiled | end_to_end | ok | 30 | 0.038856 | 0.040598 | 0.0016427 | 1.0037 |  | 0.999x of naive |  |
| matmul | 31x37x17 | naive | kernel | ok | 30 | 0.008192 | 0.010336 | 0.00093211 | 4.7605 |  |  |  |
| matmul | 31x37x17 | naive | h2d | ok | 30 | 0.006576 | 0.008224 | 0.00081234 |  | 0.70316 |  |  |
| matmul | 31x37x17 | naive | d2h | ok | 30 | 0.01512 | 0.01856 | 0.0014754 |  | 0.30344 |  |  |
| matmul | 31x37x17 | naive | end_to_end | ok | 30 | 0.038805 | 0.048165 | 0.0025846 | 1.005 |  |  |  |

































Slower than the matched baseline: vector 4194304 fused, reduce 1003 warp, transpose 2049x2047 padded, transpose 2049x2047 padded, transpose 2049x2047 tiled, transpose 2049x2047 tiled, transpose 1024x1024 tiled16, transpose 1024x1024 padded, transpose 1024x1024 tiled, transpose 1024x1024 tiled, transpose 31x37 padded16, transpose 31x37 padded16, transpose 31x37 tiled16, transpose 31x37 tiled16, transpose 31x37 padded, transpose 31x37 padded, transpose 31x37 tiled, matmul 31x37x17 tiled32, matmul 31x37x17 tiled32, matmul 31x37x17 tiled, matmul 31x37x17 tiled.

- kernel medians below 0.02 ms include launch cost and timer granularity, so do not quote these speedups as kernel gains: rows 8, 16, 32, 40, 100, 104, 108, 112, 144, 148

## Order check: Tesla T4

The same cases ran first to last and last to first. A gain that depends on the order may come from clock or thermal drift rather than from the kernel.

| op | shape | variant | scope | forward | reverse | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| matmul | 31x37x17 | tiled | kernel | 0.989x | 0.918x | agrees within 10% |
| matmul | 31x37x17 | tiled | end_to_end | 0.805x | 0.999x | ORDER SENSITIVE: do not quote |
| matmul | 31x37x17 | tiled32 | kernel | 0.846x | 0.667x | ORDER SENSITIVE: do not quote |
| matmul | 31x37x17 | tiled32 | end_to_end | 0.807x | 0.984x | ORDER SENSITIVE: do not quote |
| matmul | 256x256x256 | tiled | kernel | 1.394x | 1.452x | agrees within 10% |
| matmul | 256x256x256 | tiled | end_to_end | 1.081x | 1.074x | agrees within 10% |
| matmul | 256x256x256 | tiled32 | kernel | 1.362x | 1.408x | agrees within 10% |
| matmul | 256x256x256 | tiled32 | end_to_end | 1.074x | 1.154x | agrees within 10% |
| matmul | 511x513x257 | tiled | kernel | 1.147x | 1.171x | agrees within 10% |
| matmul | 511x513x257 | tiled | end_to_end | 1.095x | 1.062x | agrees within 10% |
| matmul | 511x513x257 | tiled32 | kernel | 1.172x | 1.165x | agrees within 10% |
| matmul | 511x513x257 | tiled32 | end_to_end | 1.041x | 1.060x | agrees within 10% |
| transpose | 31x37 | tiled | kernel | 0.819x | 0.730x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | tiled | end_to_end | 0.769x | 1.004x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | padded | kernel | 0.929x | 0.834x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | padded | end_to_end | 1.000x | 0.962x | agrees within 10% |
| transpose | 31x37 | tiled16 | kernel | 1.032x | 0.973x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | tiled16 | end_to_end | 1.015x | 0.999x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | padded16 | kernel | 1.055x | 0.988x | ORDER SENSITIVE: do not quote |
| transpose | 31x37 | padded16 | end_to_end | 1.020x | 0.977x | ORDER SENSITIVE: do not quote |
| transpose | 1024x1024 | tiled | kernel | 0.884x | 0.561x | ORDER SENSITIVE: do not quote |
| transpose | 1024x1024 | tiled | end_to_end | 0.951x | 0.950x | agrees within 10% |
| transpose | 1024x1024 | padded | kernel | 1.262x | 1.075x | ORDER SENSITIVE: do not quote |
| transpose | 1024x1024 | padded | end_to_end | 0.962x | 0.978x | agrees within 10% |
| transpose | 1024x1024 | tiled16 | kernel | 1.287x | 1.215x | agrees within 10% |
| transpose | 1024x1024 | tiled16 | end_to_end | 0.980x | 0.985x | agrees within 10% |
| transpose | 1024x1024 | padded16 | kernel | 1.089x | 1.365x | ORDER SENSITIVE: do not quote |
| transpose | 1024x1024 | padded16 | end_to_end | 0.980x | 1.004x | ORDER SENSITIVE: do not quote |
| transpose | 2049x2047 | tiled | kernel | 0.500x | 0.513x | agrees within 10% |
| transpose | 2049x2047 | tiled | end_to_end | 0.924x | 0.961x | agrees within 10% |
| transpose | 2049x2047 | padded | kernel | 0.960x | 0.982x | agrees within 10% |
| transpose | 2049x2047 | padded | end_to_end | 0.948x | 0.985x | agrees within 10% |
| transpose | 2049x2047 | tiled16 | kernel | 0.977x | 1.005x | ORDER SENSITIVE: do not quote |
| transpose | 2049x2047 | tiled16 | end_to_end | 0.939x | 1.004x | ORDER SENSITIVE: do not quote |
| transpose | 2049x2047 | padded16 | kernel | 1.024x | 1.053x | agrees within 10% |
| transpose | 2049x2047 | padded16 | end_to_end | 0.945x | 1.009x | ORDER SENSITIVE: do not quote |
| reduce | 1003 | warp | kernel | 1.155x | 1.134x | agrees within 10% |
| reduce | 1003 | warp | end_to_end | 1.012x | 0.983x | ORDER SENSITIVE: do not quote |
| reduce | 65537 | warp | kernel | 1.167x | 1.490x | ORDER SENSITIVE: do not quote |
| reduce | 65537 | warp | end_to_end | 0.997x | 1.042x | ORDER SENSITIVE: do not quote |
| reduce | 4194304 | warp | kernel | 1.757x | 1.763x | agrees within 10% |
| reduce | 4194304 | warp | end_to_end | 1.042x | 1.098x | agrees within 10% |
| vector | 1003 | fused | kernel | 1.373x | 1.609x | ORDER SENSITIVE: do not quote |
| vector | 1003 | fused | end_to_end | 1.005x | 1.074x | agrees within 10% |
| vector | 65537 | fused | kernel | 1.416x | 1.323x | agrees within 10% |
| vector | 65537 | fused | end_to_end | 1.039x | 1.018x | agrees within 10% |
| vector | 4194304 | fused | kernel | 1.760x | 1.737x | agrees within 10% |
| vector | 4194304 | fused | end_to_end | 0.967x | 0.984x | agrees within 10% |

Timings alone do not explain a difference. Causes such as bank conflicts, occupancy or memory traffic need profiler evidence for the same variant and shape.

## Run notes

- Profiling was not requested, so there is no profiler evidence.
