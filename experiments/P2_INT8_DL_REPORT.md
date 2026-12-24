# Protocol v7 P2 Evidence Report (`block=int8_dl`)

- Completed Runs: **18 / 18**

## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)

| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100kbps_tight | track_b | edge_iiot | heterocomp_int8dl | 3 | 3/3 | 431.5 [199.3] | 100.0% | 0.3922 | 0.3670 | N/A | 1494.8 | 0.03% | 0.72% | 7.0 | 0.470 |
| 100kbps_tight | track_b | edge_iiot | stc_best_val_int8dl | 3 | 3/3 | 1679.7 [389.8] | 0.0% | 0.3851 | 0.3300 | N/A | 3096.2 | 0.00% | 1.57% | 26.7 | 0.627 |
| 100kbps_tight | track_b | uci_har | heterocomp_int8dl | 3 | 3/3 | 888.8 [193.5] | 66.7% | 0.8932 | 0.9321 | N/A | 1810.9 | 0.76% | 0.84% | 10.4 | 0.496 |
| 100kbps_tight | track_b | uci_har | stc_best_val_int8dl | 3 | 3/3 | 656.5 [175.2] | 100.0% | 0.8944 | 0.9441 | N/A | 1917.5 | 0.00% | 1.00% | 11.6 | 0.520 |
| 100kbps_tight | track_b | wisdm | heterocomp_int8dl | 3 | 0/3 | Not reached (>1109.6 KB) [0/3] | 0.0% | 0.4882 | 0.4480 | N/A | 1119.2 | 1.64% | 0.17% | 1.8 | 1.945 |
| 100kbps_tight | track_b | wisdm | stc_best_val_int8dl | 3 | 2/3 | Not reached (>2700.4 KB) [2/3] | 0.0% | 0.5216 | 0.3943 | N/A | 2699.9 | 0.00% | 1.21% | 13.8 | 2.106 |

## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)

_Note:_ mean_regret/max_regret are null (N/A) when no static reference comparators are present.

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| heterocomp_int8dl | 9 | N/A | N/A |
| stc_best_val_int8dl | 9 | N/A | N/A |
