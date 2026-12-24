# Protocol v7 P2 Evidence Report (`block=rc_non_iid`)

- Completed Runs: **60 / 60**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100kbps_tight | rc_non_iid | edge_iiot | heterocomp | 5 | 5/5 | 869.4 [14.2] | 60.0% | 0.3627 | 0.3577 | +0.0005 | 1486.7 | 0.02% | 0.73% | 7.4 | 0.463 |
| 100kbps_tight | rc_non_iid | edge_iiot | stc_best_val | 5 | 5/5 | 1570.9 [489.5] | 20.0% | 0.3693 | 0.3359 | +0.0223 | 3093.0 | 0.00% | 1.69% | 29.4 | 0.606 |
| 100kbps_tight | rc_non_iid | edge_iiot | stc_capped_gr_02 | 5 | 5/5 | 799.7 [59.3] | 80.0% | 0.3654 | 0.3582 | +0.0000 | 1408.5 | 0.00% | 0.68% | 6.4 | 0.454 |
| 100kbps_tight | rc_non_iid | edge_iiot | topk2_capped_gr_05 | 5 | 5/5 | 1570.9 [489.5] | 20.0% | 0.3693 | 0.3359 | +0.0223 | 3093.0 | 0.00% | 1.69% | 29.4 | 0.606 |
| 100kbps_tight | rc_non_iid | uci_har | heterocomp | 5 | 5/5 | 832.3 [332.6] | 100.0% | 0.9209 | 0.9396 | +0.0115 | 1821.7 | 0.69% | 0.85% | 11.2 | 0.491 |
| 100kbps_tight | rc_non_iid | uci_har | stc_best_val | 5 | 5/5 | 789.2 [11.3] | 100.0% | 0.9195 | 0.9438 | +0.0073 | 1917.4 | 0.00% | 1.02% | 12.1 | 0.509 |
| 100kbps_tight | rc_non_iid | uci_har | stc_capped_gr_02 | 5 | 5/5 | 704.9 [126.1] | 80.0% | 0.9211 | 0.9445 | +0.0066 | 1723.6 | 0.00% | 0.89% | 9.7 | 0.491 |
| 100kbps_tight | rc_non_iid | uci_har | topk2_capped_gr_05 | 5 | 5/5 | 1298.9 [139.7] | 60.0% | 0.9251 | 0.9287 | +0.0224 | 3819.3 | 0.00% | 1.99% | 40.8 | 0.660 |
| 100kbps_tight | rc_non_iid | wisdm | heterocomp | 5 | 0/5 | Not reached (>1112.6 KB) [0/5] | 0.0% | 0.5366 | 0.4562 | +0.0071 | 1114.3 | 1.93% | 0.17% | 1.9 | 1.969 |
| 100kbps_tight | rc_non_iid | wisdm | stc_best_val | 5 | 2/5 | Not reached (>2689.6 KB) [2/5] | 0.0% | 0.5579 | 0.4044 | +0.0589 | 2692.3 | 0.00% | 1.23% | 13.7 | 2.117 |
| 100kbps_tight | rc_non_iid | wisdm | stc_capped_gr_02 | 5 | 0/5 | Not reached (>1067.0 KB) [0/5] | 0.0% | 0.5314 | 0.4634 | +0.0000 | 1068.4 | 0.00% | 0.88% | 6.8 | 1.966 |
| 100kbps_tight | rc_non_iid | wisdm | topk2_capped_gr_05 | 5 | 2/5 | Not reached (>2244.0 KB) [2/5] | 0.0% | 0.5586 | 0.4180 | +0.0453 | 2245.7 | 0.00% | 1.28% | 12.1 | 2.082 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| heterocomp | 15 | +0.0064 | +0.0333 |
| stc_best_val | 15 | +0.0295 | +0.0825 |
| stc_capped_gr_02 | 15 | +0.0022 | +0.0251 |
| topk2_capped_gr_05 | 15 | +0.0300 | +0.0703 |

## 3. Paired 95% CIs (`heterocomp - stc_best_val` Final Test, Bootstrap 10k + Paired t)

| Slice | n | Mean Diff | Bootstrap 95% CI | Paired t 95% CI | p-value |
|---|---:|---:|---|---|---:|
| 100kbps_tight|rc_non_iid|edge_iiot | 5 | -0.0066 | [-0.0155, -0.0005] | [-0.0187, +0.0055] | 0.2050 |
| 100kbps_tight|rc_non_iid|uci_har | 5 | +0.0014 | [-0.0016, +0.0043] | [-0.0034, +0.0061] | 0.4699 |
| 100kbps_tight|rc_non_iid|wisdm | 5 | -0.0213 | [-0.0305, -0.0149] | [-0.0338, -0.0088] | 0.0091 |
| POOLED_ALL | 15 | -0.0088 | [-0.0151, -0.0031] | [-0.0157, -0.0020] | 0.0155 |
