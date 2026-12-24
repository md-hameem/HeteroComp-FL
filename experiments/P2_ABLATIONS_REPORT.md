# Protocol v7 P2 Evidence Report (`block=ablations`)

- Completed Runs: **45 / 45**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100kbps_tight | track_b | edge_iiot | greedy_mse_lam0 | 3 | 3/3 | 4023.7 [1451.9] | 0.0% | 0.3759 | 0.2990 | N/A | 10907.2 | 0.00% | 5.32% | 327.2 | 1.055 |
| 100kbps_tight | track_b | edge_iiot | rd_lam10 | 3 | 3/3 | 2225.1 [78.6] | 0.0% | 0.3805 | 0.3195 | N/A | 4177.7 | 0.00% | 2.33% | 75.5 | 0.691 |
| 100kbps_tight | track_b | edge_iiot | rd_lam32_nodecay | 3 | 3/3 | 440.0 [179.3] | 100.0% | 0.3765 | 0.3634 | N/A | 1492.6 | 0.02% | 0.74% | 7.4 | 0.470 |
| 100kbps_tight | track_b | edge_iiot | rd_lam32_noef | 3 | 3/3 | 795.8 [63.9] | 33.3% | 0.3736 | 0.3545 | N/A | 1802.6 | 0.00% | 0.95% | 10.7 | 0.504 |
| 100kbps_tight | track_b | edge_iiot | rd_lam32_noguard | 3 | 3/3 | 432.0 [113.8] | 66.7% | 0.3851 | 0.3587 | N/A | 1493.7 | 0.00% | 0.73% | 7.1 | 0.471 |
| 100kbps_tight | track_b | uci_har | greedy_mse_lam0 | 3 | 3/3 | 4229.7 [785.1] | 0.0% | 0.8940 | 0.7736 | N/A | 13389.6 | 0.01% | 6.35% | 468.1 | 1.159 |
| 100kbps_tight | track_b | uci_har | rd_lam10 | 3 | 3/3 | 1905.9 [494.4] | 0.0% | 0.8940 | 0.8877 | N/A | 6803.0 | 0.00% | 3.91% | 182.4 | 0.852 |
| 100kbps_tight | track_b | uci_har | rd_lam32_nodecay | 3 | 3/3 | 819.9 [208.6] | 100.0% | 0.8972 | 0.9469 | N/A | 1813.8 | 0.78% | 0.80% | 10.2 | 0.499 |
| 100kbps_tight | track_b | uci_har | rd_lam32_noef | 3 | 3/3 | 602.5 [456.5] | 66.7% | 0.9017 | 0.9227 | N/A | 2207.5 | 0.00% | 1.14% | 15.6 | 0.543 |
| 100kbps_tight | track_b | uci_har | rd_lam32_noguard | 3 | 3/3 | 937.0 [203.8] | 100.0% | 0.8945 | 0.9390 | N/A | 1811.7 | 0.00% | 0.97% | 11.5 | 0.510 |
| 100kbps_tight | track_b | wisdm | greedy_mse_lam0 | 3 | 2/3 | Not reached (>7287.9 KB) [2/3] | 0.0% | 0.5252 | 0.2623 | N/A | 7278.1 | 0.78% | 1.63% | 81.9 | 2.406 |
| 100kbps_tight | track_b | wisdm | rd_lam10 | 3 | 3/3 | 2616.1 [71.3] | 0.0% | 0.5319 | 0.3821 | N/A | 3391.7 | 0.91% | 0.81% | 22.7 | 2.148 |
| 100kbps_tight | track_b | wisdm | rd_lam32_nodecay | 3 | 1/3 | Not reached (>1113.5 KB) [1/3] | 0.0% | 0.4785 | 0.4486 | N/A | 1118.6 | 1.68% | 0.17% | 1.8 | 1.946 |
| 100kbps_tight | track_b | wisdm | rd_lam32_noef | 3 | 0/3 | Not reached (>1240.8 KB) [0/3] | 0.0% | 0.4675 | 0.4277 | N/A | 1238.4 | 0.78% | 0.20% | 2.1 | 1.963 |
| 100kbps_tight | track_b | wisdm | rd_lam32_noguard | 3 | 0/3 | Not reached (>1115.2 KB) [0/3] | 33.3% | 0.4958 | 0.4639 | N/A | 1121.2 | 0.68% | 0.17% | 1.7 | 1.947 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| greedy_mse_lam0 | 9 | N/A | N/A |
| rd_lam10 | 9 | N/A | N/A |
| rd_lam32_nodecay | 9 | N/A | N/A |
| rd_lam32_noef | 9 | N/A | N/A |
| rd_lam32_noguard | 9 | N/A | N/A |
