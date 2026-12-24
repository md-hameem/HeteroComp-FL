# Protocol v7 P2 Evidence Report (`block=radios`)

- Completed Runs: **150 / 150**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250kbps_loose | track_b | edge_iiot | dense_sign_ef | 5 | 5/5 | 5573.3 [3018.4] | 0.0% | 0.3664 | 0.3061 | +0.0547 | 7298.3 | 0.00% | 4.69% | 221.1 | 0.542 |
| 250kbps_loose | track_b | edge_iiot | heterocomp | 5 | 5/5 | 592.8 [390.3] | 20.0% | 0.3754 | 0.3422 | +0.0186 | 1511.4 | 0.00% | 0.24% | 2.9 | 0.359 |
| 250kbps_loose | track_b | edge_iiot | stc_best_val | 5 | 5/5 | 1413.7 [312.1] | 20.0% | 0.3885 | 0.3400 | +0.0208 | 3184.4 | 0.00% | 0.42% | 7.1 | 0.450 |
| 250kbps_loose | track_b | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 841.5 [49.3] | 100.0% | 0.3718 | 0.3608 | +0.0000 | 1422.4 | 0.00% | 0.21% | 2.2 | 0.354 |
| 250kbps_loose | track_b | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 1413.7 [312.1] | 20.0% | 0.3885 | 0.3400 | +0.0208 | 3184.4 | 0.00% | 0.42% | 7.1 | 0.450 |
| 250kbps_loose | track_b | uci_har | dense_sign_ef | 5 | 5/5 | 3675.4 [986.2] | 0.0% | 0.9063 | 0.7904 | +0.1559 | 9048.8 | 0.00% | 5.83% | 336.9 | 0.586 |
| 250kbps_loose | track_b | uci_har | heterocomp | 5 | 5/5 | 686.4 [194.7] | 80.0% | 0.9063 | 0.9373 | +0.0090 | 1846.7 | 0.08% | 0.25% | 3.1 | 0.381 |
| 250kbps_loose | track_b | uci_har | stc_best_val | 5 | 5/5 | 706.2 [213.3] | 100.0% | 0.9090 | 0.9458 | +0.0005 | 1947.9 | 0.00% | 0.29% | 3.7 | 0.389 |
| 250kbps_loose | track_b | uci_har | stc_capped_gr_02 | 5 | 5/5 | 642.1 [314.4] | 80.0% | 0.9078 | 0.9406 | +0.0057 | 1747.8 | 0.00% | 0.25% | 2.9 | 0.377 |
| 250kbps_loose | track_b | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 1416.0 [228.9] | 0.0% | 0.9123 | 0.9201 | +0.0263 | 3956.7 | 0.00% | 0.57% | 12.5 | 0.490 |
| 250kbps_loose | track_b | wisdm | dense_sign_ef | 5 | 4/5 | Not reached (>5086.3 KB) [4/5] | 0.0% | 0.4968 | 0.3145 | +0.1426 | 5094.8 | 0.00% | 10.48% | 1417.1 | 2.023 |
| 250kbps_loose | track_b | wisdm | heterocomp | 5 | 2/5 | Not reached (>1135.6 KB) [2/5] | 0.0% | 0.4885 | 0.4532 | +0.0038 | 1139.5 | 0.69% | 0.03% | 0.4 | 1.889 |
| 250kbps_loose | track_b | wisdm | stc_best_val | 5 | 4/5 | Not reached (>2842.8 KB) [4/5] | 0.0% | 0.5185 | 0.3823 | +0.0747 | 2844.6 | 0.00% | 0.40% | 4.9 | 1.981 |
| 250kbps_loose | track_b | wisdm | stc_capped_gr_02 | 5 | 3/5 | Not reached (>1091.9 KB) [3/5] | 20.0% | 0.4944 | 0.4570 | +0.0000 | 1091.2 | 0.00% | 0.28% | 2.8 | 1.887 |
| 250kbps_loose | track_b | wisdm | topk2_capped_gr_05 | 5 | 4/5 | Not reached (>2345.6 KB) [4/5] | 0.0% | 0.5101 | 0.4035 | +0.0535 | 2347.6 | 0.00% | 0.43% | 4.9 | 1.957 |
| 50kbps_extreme | track_b | edge_iiot | dense_sign_ef | 5 | 5/5 | 4345.6 [2798.8] | 0.0% | 0.3551 | 0.3207 | +0.0411 | 5802.1 | 0.00% | 24.76% | 1035.6 | 0.780 |
| 50kbps_extreme | track_b | edge_iiot | heterocomp | 5 | 5/5 | 456.5 [435.5] | 60.0% | 0.3755 | 0.3498 | +0.0120 | 1472.4 | 0.03% | 1.59% | 15.9 | 0.600 |
| 50kbps_extreme | track_b | edge_iiot | stc_best_val | 5 | 5/5 | 1692.2 [490.2] | 0.0% | 0.3798 | 0.3347 | +0.0271 | 2982.1 | 0.00% | 3.10% | 51.1 | 0.800 |
| 50kbps_extreme | track_b | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 815.5 [387.6] | 100.0% | 0.3751 | 0.3618 | +0.0000 | 1387.8 | 0.00% | 1.42% | 13.1 | 0.590 |
| 50kbps_extreme | track_b | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 1692.2 [490.2] | 0.0% | 0.3798 | 0.3347 | +0.0271 | 2982.1 | 0.00% | 3.10% | 51.1 | 0.800 |
| 50kbps_extreme | track_b | uci_har | dense_sign_ef | 5 | 5/5 | 2876.4 [639.5] | 0.0% | 0.9056 | 0.8147 | +0.1355 | 6843.5 | 0.00% | 29.28% | 1491.3 | 0.804 |
| 50kbps_extreme | track_b | uci_har | heterocomp | 5 | 5/5 | 860.5 [321.3] | 100.0% | 0.9051 | 0.9424 | +0.0078 | 1777.2 | 1.55% | 1.66% | 20.8 | 0.635 |
| 50kbps_extreme | track_b | uci_har | stc_best_val | 5 | 5/5 | 694.3 [236.9] | 100.0% | 0.9042 | 0.9495 | +0.0007 | 1876.3 | 0.00% | 1.97% | 22.1 | 0.663 |
| 50kbps_extreme | track_b | uci_har | stc_capped_gr_02 | 5 | 5/5 | 722.1 [133.2] | 60.0% | 0.9001 | 0.9376 | +0.0126 | 1691.0 | 0.00% | 1.80% | 19.1 | 0.636 |
| 50kbps_extreme | track_b | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 1179.7 [559.3] | 40.0% | 0.9090 | 0.9311 | +0.0192 | 3648.1 | 0.00% | 3.81% | 76.8 | 0.873 |
| 50kbps_extreme | track_b | wisdm | dense_sign_ef | 5 | 1/5 | Not reached (>3644.6 KB) [1/5] | 0.0% | 0.4772 | 0.3221 | +0.1323 | 3655.9 | 0.00% | 36.37% | 2894.6 | 2.235 |
| 50kbps_extreme | track_b | wisdm | heterocomp | 5 | 1/5 | Not reached (>1078.0 KB) [1/5] | 0.0% | 0.4874 | 0.4376 | +0.0169 | 1082.5 | 3.40% | 0.39% | 3.9 | 2.076 |
| 50kbps_extreme | track_b | wisdm | stc_best_val | 5 | 4/5 | Not reached (>2493.7 KB) [4/5] | 0.0% | 0.5028 | 0.3831 | +0.0714 | 2497.3 | 0.00% | 2.51% | 27.2 | 2.282 |
| 50kbps_extreme | track_b | wisdm | stc_capped_gr_02 | 5 | 2/5 | Not reached (>1038.1 KB) [2/5] | 0.0% | 0.4842 | 0.4544 | +0.0000 | 1038.0 | 0.00% | 1.88% | 14.6 | 2.071 |
| 50kbps_extreme | track_b | wisdm | topk2_capped_gr_05 | 5 | 4/5 | Not reached (>2104.4 KB) [4/5] | 0.0% | 0.5023 | 0.3954 | +0.0590 | 2106.1 | 0.00% | 2.62% | 24.7 | 2.233 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| dense_sign_ef | 30 | +0.1103 | +0.2270 |
| heterocomp | 30 | +0.0114 | +0.0376 |
| stc_best_val | 30 | +0.0325 | +0.0886 |
| stc_capped_gr_02 | 30 | +0.0031 | +0.0281 |
| topk2_capped_gr_05 | 30 | +0.0343 | +0.0699 |

## 3. Paired 95% CIs (`heterocomp - stc_best_val` Final Test, Bootstrap 10k + Paired t)

| Slice | n | Mean Diff | Bootstrap 95% CI | Paired t 95% CI | p-value |
|---|---:|---:|---|---|---:|
| 250kbps_loose|track_b|edge_iiot | 5 | -0.0131 | [-0.0307, +0.0032] | [-0.0399, +0.0137] | 0.2463 |
| 250kbps_loose|track_b|uci_har | 5 | -0.0027 | [-0.0103, +0.0027] | [-0.0132, +0.0078] | 0.5136 |
| 250kbps_loose|track_b|wisdm | 5 | -0.0300 | [-0.0418, -0.0191] | [-0.0487, -0.0112] | 0.0113 |
| 50kbps_extreme|track_b|edge_iiot | 5 | -0.0043 | [-0.0222, +0.0083] | [-0.0297, +0.0211] | 0.6630 |
| 50kbps_extreme|track_b|uci_har | 5 | +0.0009 | [-0.0049, +0.0074] | [-0.0094, +0.0112] | 0.8185 |
| 50kbps_extreme|track_b|wisdm | 5 | -0.0154 | [-0.0363, +0.0051] | [-0.0505, +0.0196] | 0.2885 |
| POOLED_ALL | 30 | -0.0108 | [-0.0181, -0.0042] | [-0.0182, -0.0034] | 0.0058 |
