# Protocol v7 P2 Evidence Report (`block=alpha05`)

- Completed Runs: **120 / 120**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100kbps_tight | track_b | edge_iiot | anycost_rate_map | 5 | 5/5 | 7746.0 [687.5] | 0.0% | 0.3925 | 0.3029 | +0.0828 | 12395.1 | 0.00% | 6.09% | 188.6 | 0.990 |
| 100kbps_tight | track_b | edge_iiot | dense_sign_ef | 5 | 4/5 | Not reached (>6606.3 KB) [4/5] | 0.0% | 0.3884 | 0.3107 | +0.0749 | 6606.7 | 0.00% | 13.97% | 607.0 | 0.664 |
| 100kbps_tight | track_b | edge_iiot | fedsparq | 5 | 5/5 | 17615.3 [12275.8] | 0.0% | 0.3749 | 0.2298 | +0.1559 | 31773.9 | 0.00% | 69.20% | 25782.6 | 0.712 |
| 100kbps_tight | track_b | edge_iiot | heterocomp | 5 | 5/5 | 1212.5 [271.6] | 40.0% | 0.3906 | 0.3719 | +0.0138 | 1488.2 | 0.01% | 0.71% | 7.1 | 0.463 |
| 100kbps_tight | track_b | edge_iiot | stc_best_val | 5 | 5/5 | 2030.0 [94.0] | 0.0% | 0.3887 | 0.3477 | +0.0380 | 3090.0 | 0.00% | 1.69% | 29.4 | 0.606 |
| 100kbps_tight | track_b | edge_iiot | stc_capped_gr | 5 | 5/5 | 1917.1 [411.8] | 0.0% | 0.3928 | 0.3468 | +0.0389 | 2728.4 | 0.00% | 1.45% | 22.5 | 0.578 |
| 100kbps_tight | track_b | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 911.4 [374.5] | 100.0% | 0.3832 | 0.3857 | +0.0000 | 1407.5 | 0.00% | 0.69% | 6.5 | 0.454 |
| 100kbps_tight | track_b | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 2030.0 [94.0] | 0.0% | 0.3887 | 0.3477 | +0.0380 | 3090.0 | 0.00% | 1.69% | 29.4 | 0.606 |
| 100kbps_tight | track_b | uci_har | anycost_rate_map | 5 | 5/5 | 2595.5 [803.8] | 0.0% | 0.9307 | 0.9176 | +0.0413 | 14890.0 | 0.00% | 7.71% | 282.0 | 1.049 |
| 100kbps_tight | track_b | uci_har | dense_sign_ef | 5 | 5/5 | 1830.8 [172.2] | 60.0% | 0.9328 | 0.9445 | +0.0144 | 7989.7 | 0.00% | 17.09% | 927.8 | 0.705 |
| 100kbps_tight | track_b | uci_har | fedsparq | 5 | 5/5 | 14081.5 [3152.1] | 0.0% | 0.9185 | 0.5628 | +0.3961 | 30342.1 | 0.00% | 70.21% | 30556.1 | 0.683 |
| 100kbps_tight | track_b | uci_har | heterocomp | 5 | 5/5 | 321.0 [51.6] | 80.0% | 0.9312 | 0.9526 | +0.0063 | 1753.4 | 0.74% | 0.80% | 9.7 | 0.484 |
| 100kbps_tight | track_b | uci_har | stc_best_val | 5 | 5/5 | 332.1 [62.6] | 100.0% | 0.9319 | 0.9542 | +0.0047 | 1913.8 | 0.00% | 1.00% | 11.9 | 0.509 |
| 100kbps_tight | track_b | uci_har | stc_capped_gr | 5 | 5/5 | 464.0 [41.6] | 100.0% | 0.9311 | 0.9555 | +0.0034 | 3369.8 | 0.00% | 1.78% | 33.1 | 0.629 |
| 100kbps_tight | track_b | uci_har | stc_capped_gr_02 | 5 | 5/5 | 290.6 [57.0] | 100.0% | 0.9296 | 0.9549 | +0.0040 | 1720.3 | 0.00% | 0.90% | 9.8 | 0.490 |
| 100kbps_tight | track_b | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 660.7 [180.4] | 100.0% | 0.9310 | 0.9561 | +0.0028 | 3813.6 | 0.00% | 1.98% | 40.4 | 0.661 |
| 100kbps_tight | track_b | wisdm | anycost_rate_map | 5 | 4/5 | Not reached (>8077.7 KB) [4/5] | 0.0% | 0.6568 | 0.3879 | +0.1461 | 8074.8 | 0.00% | 9.79% | 359.0 | 2.377 |
| 100kbps_tight | track_b | wisdm | dense_sign_ef | 5 | 3/5 | Not reached (>4420.4 KB) [3/5] | 0.0% | 0.6537 | 0.4764 | +0.0576 | 4406.1 | 0.00% | 22.86% | 2056.5 | 2.131 |
| 100kbps_tight | track_b | wisdm | fedsparq | 5 | 0/5 | Not reached (>17478.8 KB) [0/5] | 0.0% | 0.5966 | 0.1523 | +0.3817 | 17797.1 | 0.00% | 60.82% | 17409.7 | 2.273 |
| 100kbps_tight | track_b | wisdm | heterocomp | 5 | 0/5 | Not reached (>1102.5 KB) [0/5] | 0.0% | 0.6212 | 0.5324 | +0.0016 | 1109.2 | 1.84% | 0.18% | 2.0 | 1.969 |
| 100kbps_tight | track_b | wisdm | stc_best_val | 5 | 2/5 | Not reached (>2685.9 KB) [2/5] | 0.0% | 0.6435 | 0.5047 | +0.0293 | 2689.6 | 0.00% | 1.23% | 13.7 | 2.117 |
| 100kbps_tight | track_b | wisdm | stc_capped_gr | 5 | 2/5 | Not reached (>1991.2 KB) [2/5] | 0.0% | 0.6517 | 0.5244 | +0.0096 | 1992.4 | 0.00% | 1.04% | 9.5 | 2.059 |
| 100kbps_tight | track_b | wisdm | stc_capped_gr_02 | 5 | 0/5 | Not reached (>1066.2 KB) [0/5] | 0.0% | 0.6232 | 0.5339 | +0.0001 | 1067.1 | 0.00% | 0.88% | 6.8 | 1.966 |
| 100kbps_tight | track_b | wisdm | topk2_capped_gr_05 | 5 | 2/5 | Not reached (>2241.8 KB) [2/5] | 0.0% | 0.6473 | 0.5126 | +0.0214 | 2242.9 | 0.00% | 1.27% | 12.1 | 2.081 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| anycost_rate_map | 15 | +0.0901 | +0.1722 |
| dense_sign_ef | 15 | +0.0490 | +0.0868 |
| fedsparq | 15 | +0.3112 | +0.4814 |
| heterocomp | 15 | +0.0072 | +0.0229 |
| stc_best_val | 15 | +0.0240 | +0.0476 |
| stc_capped_gr | 15 | +0.0173 | +0.0485 |
| stc_capped_gr_02 | 15 | +0.0014 | +0.0090 |
| topk2_capped_gr_05 | 15 | +0.0207 | +0.0476 |

## 3. Paired 95% CIs (`heterocomp - stc_best_val` Final Test, Bootstrap 10k + Paired t)

| Slice | n | Mean Diff | Bootstrap 95% CI | Paired t 95% CI | p-value |
|---|---:|---:|---|---|---:|
| 100kbps_tight|track_b|edge_iiot | 5 | +0.0019 | [-0.0040, +0.0093] | [-0.0086, +0.0124] | 0.6463 |
| 100kbps_tight|track_b|uci_har | 5 | -0.0007 | [-0.0019, +0.0006] | [-0.0027, +0.0013] | 0.4018 |
| 100kbps_tight|track_b|wisdm | 5 | -0.0223 | [-0.0313, -0.0150] | [-0.0356, -0.0090] | 0.0095 |
| POOLED_ALL | 15 | -0.0070 | [-0.0138, -0.0007] | [-0.0145, +0.0004] | 0.0617 |
