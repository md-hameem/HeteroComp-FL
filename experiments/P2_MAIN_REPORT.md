# Protocol v7 P2 Evidence Report (`block=main`)

- Completed Runs: **240 / 240**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100kbps_tight | track_a | edge_iiot | anycost_rate_map | 5 | 5/5 | 1746.1 [622.5] | 0.0% | 0.4176 | 0.3108 | +0.1096 | 3081.5 | 0.00% | 6.18% | 42.8 | 1.155 |
| 100kbps_tight | track_a | edge_iiot | dense_sign_ef | 5 | 5/5 | 1164.9 [281.5] | 0.0% | 0.4189 | 0.3383 | +0.0822 | 1641.0 | 0.00% | 14.54% | 156.0 | 0.775 |
| 100kbps_tight | track_a | edge_iiot | fedsparq | 5 | 3/5 | Not reached (>7671.8 KB) [3/5] | 0.0% | 0.3844 | 0.2257 | +0.1948 | 7624.1 | 0.00% | 67.62% | 5811.9 | 0.829 |
| 100kbps_tight | track_a | edge_iiot | heterocomp | 5 | 5/5 | 249.1 [45.1] | 100.0% | 0.4222 | 0.4195 | +0.0010 | 358.0 | 0.00% | 0.70% | 2.0 | 0.498 |
| 100kbps_tight | track_a | edge_iiot | stc_best_val | 5 | 5/5 | 290.7 [52.7] | 60.0% | 0.4221 | 0.4016 | +0.0189 | 456.7 | 0.00% | 0.94% | 2.7 | 0.547 |
| 100kbps_tight | track_a | edge_iiot | stc_capped_gr | 5 | 5/5 | 361.9 [75.5] | 0.0% | 0.4193 | 0.3930 | +0.0275 | 679.6 | 0.00% | 1.56% | 6.3 | 0.640 |
| 100kbps_tight | track_a | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 200.6 [54.5] | 100.0% | 0.4211 | 0.4199 | +0.0006 | 350.5 | 0.00% | 0.60% | 1.4 | 0.496 |
| 100kbps_tight | track_a | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 459.3 [57.8] | 0.0% | 0.4196 | 0.3843 | +0.0362 | 768.6 | 0.00% | 1.86% | 8.5 | 0.675 |
| 100kbps_tight | track_a | uci_har | anycost_rate_map | 5 | 5/5 | 928.6 [117.2] | 0.0% | 0.9247 | 0.9348 | +0.0264 | 5173.5 | 0.00% | 8.04% | 102.4 | 1.030 |
| 100kbps_tight | track_a | uci_har | dense_sign_ef | 5 | 5/5 | 698.4 [127.6] | 20.0% | 0.9226 | 0.9373 | +0.0240 | 2769.9 | 0.00% | 17.90% | 339.5 | 0.716 |
| 100kbps_tight | track_a | uci_har | fedsparq | 5 | 5/5 | 4546.8 [1767.4] | 0.0% | 0.9248 | 0.7523 | +0.2090 | 10853.0 | 0.00% | 72.93% | 11021.5 | 0.687 |
| 100kbps_tight | track_a | uci_har | heterocomp | 5 | 5/5 | 156.7 [39.3] | 100.0% | 0.9243 | 0.9552 | +0.0061 | 600.8 | 1.39% | 0.77% | 3.2 | 0.505 |
| 100kbps_tight | track_a | uci_har | stc_best_val | 5 | 5/5 | 175.7 [82.5] | 100.0% | 0.9253 | 0.9558 | +0.0054 | 666.7 | 0.00% | 0.97% | 4.2 | 0.541 |
| 100kbps_tight | track_a | uci_har | stc_capped_gr | 5 | 5/5 | 279.1 [69.3] | 100.0% | 0.9228 | 0.9611 | +0.0002 | 1173.1 | 0.00% | 1.83% | 12.1 | 0.657 |
| 100kbps_tight | track_a | uci_har | stc_capped_gr_02 | 5 | 5/5 | 154.8 [14.2] | 100.0% | 0.9235 | 0.9557 | +0.0056 | 599.1 | 0.00% | 0.84% | 3.4 | 0.521 |
| 100kbps_tight | track_a | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 242.0 [92.4] | 100.0% | 0.9255 | 0.9557 | +0.0056 | 1326.9 | 0.00% | 2.07% | 15.2 | 0.686 |
| 100kbps_tight | track_a | wisdm | anycost_rate_map | 5 | 4/5 | Not reached (>4836.4 KB) [4/5] | 0.0% | 0.6793 | 0.4479 | +0.1151 | 4758.0 | 0.00% | 10.27% | 228.4 | 2.466 |
| 100kbps_tight | track_a | wisdm | dense_sign_ef | 5 | 3/5 | Not reached (>2628.9 KB) [3/5] | 0.0% | 0.6664 | 0.4964 | +0.0666 | 2606.4 | 0.00% | 23.87% | 1296.8 | 2.229 |
| 100kbps_tight | track_a | wisdm | fedsparq | 5 | 0/5 | Not reached (>10362.3 KB) [0/5] | 0.0% | 0.5960 | 0.2507 | +0.3123 | 9978.4 | 0.00% | 63.88% | 11786.9 | 2.351 |
| 100kbps_tight | track_a | wisdm | heterocomp | 5 | 0/5 | Not reached (>647.2 KB) [0/5] | 0.0% | 0.6439 | 0.5595 | +0.0035 | 648.5 | 2.36% | 0.13% | 0.8 | 2.075 |
| 100kbps_tight | track_a | wisdm | stc_best_val | 5 | 2/5 | Not reached (>1186.7 KB) [2/5] | 0.0% | 0.6699 | 0.5419 | +0.0211 | 1189.0 | 0.00% | 1.00% | 5.5 | 2.163 |
| 100kbps_tight | track_a | wisdm | stc_capped_gr | 5 | 2/5 | Not reached (>1186.7 KB) [2/5] | 0.0% | 0.6699 | 0.5419 | +0.0211 | 1189.0 | 0.00% | 1.00% | 5.5 | 2.163 |
| 100kbps_tight | track_a | wisdm | stc_capped_gr_02 | 5 | 0/5 | Not reached (>638.5 KB) [0/5] | 0.0% | 0.6435 | 0.5630 | +0.0000 | 638.1 | 0.00% | 0.85% | 3.9 | 2.075 |
| 100kbps_tight | track_a | wisdm | topk2_capped_gr_05 | 5 | 2/5 | Not reached (>1333.1 KB) [2/5] | 0.0% | 0.6648 | 0.5390 | +0.0240 | 1337.4 | 0.00% | 1.22% | 7.0 | 2.182 |
| 100kbps_tight | track_b | edge_iiot | anycost_rate_map | 5 | 5/5 | 4887.1 [5219.7] | 0.0% | 0.3771 | 0.2814 | +0.0819 | 12394.9 | 0.00% | 6.09% | 188.6 | 0.990 |
| 100kbps_tight | track_b | edge_iiot | dense_sign_ef | 5 | 5/5 | 5034.5 [2858.2] | 0.0% | 0.3583 | 0.3131 | +0.0502 | 6606.7 | 0.00% | 13.97% | 607.0 | 0.664 |
| 100kbps_tight | track_b | edge_iiot | fedsparq | 5 | 5/5 | 17241.9 [9634.8] | 0.0% | 0.3446 | 0.1280 | +0.2352 | 30184.3 | 0.00% | 62.05% | 19291.4 | 0.774 |
| 100kbps_tight | track_b | edge_iiot | heterocomp | 5 | 5/5 | 457.0 [203.0] | 60.0% | 0.3839 | 0.3478 | +0.0155 | 1494.6 | 0.02% | 0.74% | 7.4 | 0.462 |
| 100kbps_tight | track_b | edge_iiot | stc_best_val | 5 | 5/5 | 1331.5 [255.7] | 20.0% | 0.3870 | 0.3367 | +0.0266 | 3092.5 | 0.00% | 1.69% | 29.3 | 0.607 |
| 100kbps_tight | track_b | edge_iiot | stc_capped_gr | 5 | 5/5 | 2073.5 [475.8] | 0.0% | 0.3710 | 0.3267 | +0.0366 | 2729.4 | 0.00% | 1.44% | 22.4 | 0.578 |
| 100kbps_tight | track_b | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 862.8 [495.5] | 100.0% | 0.3714 | 0.3633 | +0.0000 | 1408.0 | 0.00% | 0.69% | 6.5 | 0.454 |
| 100kbps_tight | track_b | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 1331.5 [255.7] | 20.0% | 0.3870 | 0.3367 | +0.0266 | 3092.5 | 0.00% | 1.69% | 29.3 | 0.607 |
| 100kbps_tight | track_b | uci_har | anycost_rate_map | 5 | 5/5 | 5707.9 [1468.7] | 0.0% | 0.9041 | 0.7430 | +0.2051 | 14890.7 | 0.00% | 7.71% | 282.0 | 1.049 |
| 100kbps_tight | track_b | uci_har | dense_sign_ef | 5 | 5/5 | 3189.1 [813.5] | 0.0% | 0.9061 | 0.8153 | +0.1327 | 7989.7 | 0.00% | 17.09% | 927.8 | 0.705 |
| 100kbps_tight | track_b | uci_har | fedsparq | 5 | 3/5 | Not reached (>27015.4 KB) [3/5] | 0.0% | 0.7819 | 0.4234 | +0.5247 | 26765.2 | 0.00% | 60.28% | 23990.3 | 0.704 |
| 100kbps_tight | track_b | uci_har | heterocomp | 5 | 5/5 | 875.9 [273.7] | 80.0% | 0.9064 | 0.9432 | +0.0049 | 1823.5 | 0.70% | 0.85% | 11.7 | 0.492 |
| 100kbps_tight | track_b | uci_har | stc_best_val | 5 | 5/5 | 706.2 [222.6] | 100.0% | 0.9114 | 0.9465 | +0.0016 | 1917.3 | 0.00% | 1.01% | 11.9 | 0.509 |
| 100kbps_tight | track_b | uci_har | stc_capped_gr | 5 | 5/5 | 1198.5 [446.4] | 80.0% | 0.9123 | 0.9296 | +0.0184 | 3374.1 | 0.00% | 1.78% | 33.4 | 0.630 |
| 100kbps_tight | track_b | uci_har | stc_capped_gr_02 | 5 | 5/5 | 782.6 [193.9] | 100.0% | 0.9037 | 0.9426 | +0.0055 | 1723.8 | 0.00% | 0.89% | 9.8 | 0.490 |
| 100kbps_tight | track_b | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 1209.3 [358.1] | 40.0% | 0.9102 | 0.9229 | +0.0252 | 3818.2 | 0.00% | 2.00% | 40.9 | 0.660 |
| 100kbps_tight | track_b | wisdm | anycost_rate_map | 5 | 4/5 | Not reached (>8078.1 KB) [4/5] | 0.0% | 0.4817 | 0.2401 | +0.2110 | 8075.2 | 0.00% | 9.79% | 359.0 | 2.377 |
| 100kbps_tight | track_b | wisdm | dense_sign_ef | 5 | 3/5 | Not reached (>4420.4 KB) [3/5] | 0.0% | 0.4895 | 0.3266 | +0.1246 | 4406.1 | 0.00% | 22.86% | 2056.5 | 2.131 |
| 100kbps_tight | track_b | wisdm | fedsparq | 5 | 0/5 | Not reached (>14909.7 KB) [0/5] | 0.0% | 0.3434 | 0.0988 | +0.3524 | 15085.1 | 0.00% | 45.18% | 8487.1 | 2.331 |
| 100kbps_tight | track_b | wisdm | heterocomp | 5 | 2/5 | Not reached (>1114.2 KB) [2/5] | 0.0% | 0.4856 | 0.4506 | +0.0005 | 1116.0 | 1.67% | 0.17% | 1.7 | 1.970 |
| 100kbps_tight | track_b | wisdm | stc_best_val | 5 | 4/5 | Not reached (>2690.5 KB) [4/5] | 0.0% | 0.5221 | 0.3831 | +0.0681 | 2693.5 | 0.00% | 1.23% | 13.8 | 2.117 |
| 100kbps_tight | track_b | wisdm | stc_capped_gr | 5 | 4/5 | Not reached (>1992.9 KB) [4/5] | 0.0% | 0.5039 | 0.4063 | +0.0448 | 1994.7 | 0.00% | 1.04% | 9.5 | 2.060 |
| 100kbps_tight | track_b | wisdm | stc_capped_gr_02 | 5 | 0/5 | Not reached (>1068.1 KB) [0/5] | 0.0% | 0.4866 | 0.4511 | +0.0000 | 1069.2 | 0.00% | 0.88% | 6.8 | 1.966 |
| 100kbps_tight | track_b | wisdm | topk2_capped_gr_05 | 5 | 4/5 | Not reached (>2245.4 KB) [4/5] | 0.0% | 0.5209 | 0.3999 | +0.0512 | 2246.8 | 0.00% | 1.28% | 12.1 | 2.082 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| anycost_rate_map | 30 | +0.1249 | +0.2284 |
| dense_sign_ef | 30 | +0.0800 | +0.2110 |
| fedsparq | 30 | +0.3047 | +0.6193 |
| heterocomp | 30 | +0.0052 | +0.0280 |
| stc_best_val | 30 | +0.0236 | +0.0845 |
| stc_capped_gr | 30 | +0.0248 | +0.0607 |
| stc_capped_gr_02 | 30 | +0.0019 | +0.0172 |
| topk2_capped_gr_05 | 30 | +0.0281 | +0.0579 |

## 3. Paired 95% CIs (`heterocomp - stc_best_val` Final Test, Bootstrap 10k + Paired t)

| Slice | n | Mean Diff | Bootstrap 95% CI | Paired t 95% CI | p-value |
|---|---:|---:|---|---|---:|
| 100kbps_tight|track_a|edge_iiot | 5 | +0.0001 | [-0.0024, +0.0022] | [-0.0037, +0.0038] | 0.9614 |
| 100kbps_tight|track_a|uci_har | 5 | -0.0010 | [-0.0029, +0.0009] | [-0.0041, +0.0021] | 0.4158 |
| 100kbps_tight|track_a|wisdm | 5 | -0.0260 | [-0.0354, -0.0180] | [-0.0393, -0.0127] | 0.0056 |
| 100kbps_tight|track_b|edge_iiot | 5 | -0.0031 | [-0.0094, +0.0042] | [-0.0140, +0.0078] | 0.4745 |
| 100kbps_tight|track_b|uci_har | 5 | -0.0050 | [-0.0072, -0.0027] | [-0.0087, -0.0012] | 0.0213 |
| 100kbps_tight|track_b|wisdm | 5 | -0.0365 | [-0.0547, -0.0186] | [-0.0657, -0.0073] | 0.0255 |
| POOLED_ALL | 30 | -0.0119 | [-0.0187, -0.0062] | [-0.0185, -0.0053] | 0.0009 |
