# Protocol v7 Offline Preflight Audit

Audited `144` non-anchor Pilot v6 runs (`seed=13`, `100kbps_tight`, `200` rounds).

## 1. Counterfactual Energy-Cap Binding Audit (`enforce_energy_cap=True`, `budget.py` Formula)

Aggregated across all 6 CSI cells per `(dataset, track, method, tier)`:

| Dataset | Track | Method | Tier | Client-Rds | `% b_eng < b_time (True)` | `% b_eng < b_time (Est)` | `% rem_E <= 0` | Mean Comp (s) | Mean `rem_E` (J) | Mean Sim Energy (J) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_iiot` | `track_a` | `heterocomp` | `tier1_esp32s3` | 5430 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.458 |
| `edge_iiot` | `track_a` | `heterocomp` | `tier2_pi_zero_2w` | 570 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.222 |
| `edge_iiot` | `track_a` | `stc_capped_gr` | `tier1_esp32s3` | 5430 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.498 |
| `edge_iiot` | `track_a` | `stc_capped_gr` | `tier2_pi_zero_2w` | 570 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.327 |
| `edge_iiot` | `track_a` | `stc_capped_gr_02` | `tier1_esp32s3` | 5430 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.456 |
| `edge_iiot` | `track_a` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 570 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.218 |
| `edge_iiot` | `track_a` | `topk2_capped_gr_05` | `tier1_esp32s3` | 5430 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.508 |
| `edge_iiot` | `track_a` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 570 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.354 |
| `edge_iiot` | `track_b_alpha0.1` | `heterocomp` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.451 |
| `edge_iiot` | `track_b_alpha0.1` | `heterocomp` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.224 |
| `edge_iiot` | `track_b_alpha0.1` | `heterocomp` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0037 | 24.970 | 1.353 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.487 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.330 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0037 | 24.970 | 1.978 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.447 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.216 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0037 | 24.970 | 1.315 |
| `edge_iiot` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7488 | 2.626 | 0.496 |
| `edge_iiot` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0250 | 7.970 | 0.352 |
| `edge_iiot` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0037 | 24.970 | 2.103 |
| `uci_har` | `track_a` | `heterocomp` | `tier1_esp32s3` | 6480 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.460 |
| `uci_har` | `track_a` | `heterocomp` | `tier2_pi_zero_2w` | 1920 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.248 |
| `uci_har` | `track_a` | `stc_capped_gr` | `tier1_esp32s3` | 6480 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.511 |
| `uci_har` | `track_a` | `stc_capped_gr` | `tier2_pi_zero_2w` | 1920 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.409 |
| `uci_har` | `track_a` | `stc_capped_gr_02` | `tier1_esp32s3` | 6480 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.465 |
| `uci_har` | `track_a` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 1920 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.267 |
| `uci_har` | `track_a` | `topk2_capped_gr_05` | `tier1_esp32s3` | 6480 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.523 |
| `uci_har` | `track_a` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 1920 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.434 |
| `uci_har` | `track_b_alpha0.1` | `heterocomp` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.460 |
| `uci_har` | `track_b_alpha0.1` | `heterocomp` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.244 |
| `uci_har` | `track_b_alpha0.1` | `heterocomp` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0038 | 24.970 | 1.459 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.509 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.370 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0038 | 24.970 | 2.181 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.462 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.243 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0038 | 24.970 | 1.515 |
| `uci_har` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier1_esp32s3` | 15090 | 0.00% | 0.00% | 0.00% | 0.7584 | 2.621 | 0.519 |
| `uci_har` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.0253 | 7.970 | 0.401 |
| `uci_har` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0038 | 24.970 | 2.374 |
| `wisdm` | `track_a` | `heterocomp` | `tier1_esp32s3` | 8682 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.850 |
| `wisdm` | `track_a` | `heterocomp` | `tier2_pi_zero_2w` | 5718 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.390 |
| `wisdm` | `track_a` | `stc_capped_gr` | `tier1_esp32s3` | 8682 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.881 |
| `wisdm` | `track_a` | `stc_capped_gr` | `tier2_pi_zero_2w` | 5718 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.489 |
| `wisdm` | `track_a` | `stc_capped_gr_02` | `tier1_esp32s3` | 8682 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.848 |
| `wisdm` | `track_a` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 5718 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.388 |
| `wisdm` | `track_a` | `topk2_capped_gr_05` | `tier1_esp32s3` | 8682 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.890 |
| `wisdm` | `track_a` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 5718 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.515 |
| `wisdm` | `track_b_alpha0.1` | `heterocomp` | `tier1_esp32s3` | 15090 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.852 |
| `wisdm` | `track_b_alpha0.1` | `heterocomp` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.384 |
| `wisdm` | `track_b_alpha0.1` | `heterocomp` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0279 | 24.777 | 1.370 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr` | `tier1_esp32s3` | 15090 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.882 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.469 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0279 | 24.777 | 1.888 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier1_esp32s3` | 15090 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.849 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.376 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr_02` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0279 | 24.777 | 1.325 |
| `wisdm` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier1_esp32s3` | 15090 | 100.00% | 100.00% | 0.00% | 5.5776 | 0.211 | 2.891 |
| `wisdm` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier2_pi_zero_2w` | 7386 | 0.00% | 0.00% | 0.00% | 0.1859 | 7.777 | 0.492 |
| `wisdm` | `track_b_alpha0.1` | `topk2_capped_gr_05` | `tier3_gateway` | 1524 | 0.00% | 0.00% | 0.00% | 0.0279 | 24.777 | 2.008 |

## 2. Abstention vs. Lost-on-Air vs. Wasted-Bytes Split (Pooled across 6 CSI Cells)

- `abstained_pct` = `contraction_infeasible` (controller aborts pre-TX; residual decayed, `0` payload wasted on air; `runner.py` bills `49` B `NO_UPDATE_WIRE_BITS` sentinel).
- `lost_pct` = `deadline_exceeded` (`100%` caused by `est_rate_bps > true_rate_bps` CSI overestimation; physically wastes `true_rate_bps * (deadline - access_delay)` bytes up to deadline cutoff).

| Dataset | Track | Method | Client-Rds | OK % | Abstained % | Lost % | `% Est>True on Lost` | Logged OK KB | Abstain Sentinel KB | Lost Sentinel KB | On-Air Cutoff Wasted KB |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_iiot` | `track_a` | `heterocomp` | 6000 | 98.92% | 0.03% | 1.05% | 100.0% | 2145.6 | 0.1 | 3.0 | 14.3 |
| `edge_iiot` | `track_a` | `stc_capped_gr` | 6000 | 98.17% | 0.00% | 1.83% | 100.0% | 4028.4 | 0.0 | 5.3 | 40.0 |
| `edge_iiot` | `track_a` | `stc_capped_gr_02` | 6000 | 99.02% | 0.00% | 0.98% | 100.0% | 2085.8 | 0.0 | 2.8 | 12.4 |
| `edge_iiot` | `track_a` | `topk2_capped_gr_05` | 6000 | 97.97% | 0.00% | 2.03% | 100.0% | 4556.7 | 0.0 | 5.8 | 48.5 |
| `edge_iiot` | `track_b_alpha0.1` | `heterocomp` | 24000 | 99.31% | 0.00% | 0.69% | 100.0% | 9030.4 | 0.0 | 7.9 | 40.6 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr` | 24000 | 98.72% | 0.00% | 1.28% | 100.0% | 16358.8 | 0.0 | 14.7 | 117.0 |
| `edge_iiot` | `track_b_alpha0.1` | `stc_capped_gr_02` | 24000 | 99.38% | 0.00% | 0.62% | 100.0% | 8438.4 | 0.0 | 7.1 | 33.8 |
| `edge_iiot` | `track_b_alpha0.1` | `topk2_capped_gr_05` | 24000 | 98.46% | 0.00% | 1.54% | 100.0% | 18529.3 | 0.0 | 17.7 | 161.3 |
| `uci_har` | `track_a` | `heterocomp` | 8400 | 97.96% | 1.37% | 0.67% | 100.0% | 3599.4 | 5.5 | 2.7 | 14.7 |
| `uci_har` | `track_a` | `stc_capped_gr` | 8400 | 98.37% | 0.00% | 1.63% | 100.0% | 7016.9 | 0.0 | 6.6 | 55.3 |
| `uci_har` | `track_a` | `stc_capped_gr_02` | 8400 | 99.12% | 0.00% | 0.88% | 100.0% | 3581.0 | 0.0 | 3.5 | 17.3 |
| `uci_har` | `track_a` | `topk2_capped_gr_05` | 8400 | 98.19% | 0.00% | 1.81% | 100.0% | 7938.8 | 0.0 | 7.3 | 70.5 |
| `uci_har` | `track_b_alpha0.1` | `heterocomp` | 24000 | 98.39% | 0.88% | 0.72% | 100.0% | 10770.0 | 10.1 | 8.3 | 53.7 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr` | 24000 | 98.35% | 0.00% | 1.65% | 100.0% | 20213.0 | 0.0 | 19.0 | 184.3 |
| `uci_har` | `track_b_alpha0.1` | `stc_capped_gr_02` | 24000 | 99.19% | 0.00% | 0.81% | 100.0% | 10323.3 | 0.0 | 9.3 | 51.9 |
| `uci_har` | `track_b_alpha0.1` | `topk2_capped_gr_05` | 24000 | 98.17% | 0.00% | 1.82% | 100.0% | 22878.2 | 0.0 | 21.0 | 221.9 |
| `wisdm` | `track_a` | `heterocomp` | 14400 | 99.35% | 0.00% | 0.65% | 100.0% | 4028.0 | 0.0 | 4.5 | 20.9 |
| `wisdm` | `track_a` | `stc_capped_gr` | 14400 | 98.99% | 0.00% | 1.01% | 100.0% | 7453.3 | 0.0 | 7.0 | 43.9 |
| `wisdm` | `track_a` | `stc_capped_gr_02` | 14400 | 99.37% | 0.00% | 0.63% | 100.0% | 3913.5 | 0.0 | 4.4 | 19.8 |
| `wisdm` | `track_a` | `topk2_capped_gr_05` | 14400 | 98.90% | 0.00% | 1.10% | 100.0% | 8436.7 | 0.0 | 7.6 | 50.5 |
| `wisdm` | `track_b_alpha0.1` | `heterocomp` | 24000 | 99.45% | 0.00% | 0.55% | 100.0% | 7015.3 | 0.0 | 6.3 | 29.7 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr` | 24000 | 99.00% | 0.00% | 1.00% | 100.0% | 12443.4 | 0.0 | 11.5 | 74.3 |
| `wisdm` | `track_b_alpha0.1` | `stc_capped_gr_02` | 24000 | 99.49% | 0.00% | 0.51% | 100.0% | 6559.4 | 0.0 | 5.8 | 25.3 |
| `wisdm` | `track_b_alpha0.1` | `topk2_capped_gr_05` | 24000 | 98.87% | 0.00% | 1.13% | 100.0% | 14098.0 | 0.0 | 13.0 | 90.4 |

## 3. P2 Baseline Availability Matrix

| Baseline | In `BASELINE_SPECS` | In `BAKEOFF_METHODS` | In `runner.py` | In `tests/` | Audit Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fedavg_ref` | False | False | True | True | Zero-miss FP32 anchor oracle in runner.py (unconstrained reference) |
| `dense_sign_ef` | False | True | True | True | Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract) |
| `stc_capped_gr` | False | True | True | True | Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract) |
| `stc_capped_gr_02` | False | True | True | True | Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract) |
| `topk2_capped_gr_05` | False | True | True | True | Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract) |
| `anycost_rate_map` | False | True | True | True | Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract) |
| `fedsparq` | True | False | True | True | Dispatched directly in runner.py + registered in BASELINE_SPECS |
| `fl_cate` | True | False | True | True | Dispatched directly in runner.py + registered in BASELINE_SPECS |
| `qsgd` | True | False | True | True | Registered & tested, but runner.py calls deterministic uniform_quantize_sparse (cfg stochastic=true ignored) |
| `fedadaptq` | True | False | True | True | Dispatched directly in runner.py + registered in BASELINE_SPECS |

## 4. Seed Independence Verification (`seed=13` vs `seed=29`)

- **(a) Track B Dirichlet partition differs by seed:** `True`
- **(b) Initial global model weights differ by seed:** `True`
- **(c) Wireless channel & CSI draws differ by seed:** `True`
- **Split-stream note:** load_uci_har, load_wisdm, and load_edge_iiot also permute subjects/chunks using seed (so val/test subjects/chunks change with seed, not just train clients).

## 5. Centralized Non-FL Reference Check (Train + Val ONLY)

| Dataset | Model | Params | Optimizer | Train/Val N | Final Train | Best Val | Final Val | Status |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | :--- |
| `uci_har` | - | - | - | - | - | - | - | `missing_dataset` |
| `wisdm` | - | - | - | - | - | - | - | `missing_dataset` |
| `edge_iiot` | - | - | - | - | - | - | - | `missing_dataset` |

## 6. `stc_best_val` Zero-Leakage Validation Selector Proposal

- **Split:** validation_only (skip_test_eval=True, seed=13, 100kbps_tight, sigma=0.20, beta=0.90)
- **Grid:** `ratios=[0.01, 0.02, 0.03, 0.05]` × `bits=[1, 2, 4]` (`12` configs)
- **Rule:** Highest validation final EMA (tie-break: lowest total_sim_bytes) frozen per (dataset, track) BEFORE any Test run.

1. In unified.py `compress_bakeoff_compressor`, generalize capped static branch via `(method == 'stc_best_val' or ...)` accepting `(capped_ratio, static_bit_width)` (pass `capped_bit_width` via `cfg['compression']['stc_best_val'][dataset][track]`), requiring ~10 lines in `unified.py`/`runner.py`.
2. Add `scripts/select_stc_best_val.py` to sweep the 12 static `(r, b)` arms on Validation (`seed=13`), write `experiments/stc_best_val_frozen.json`, and inject the frozen `(ratio, bit_width)` into P2 Test configs without touching `lambda_rd=32.0`.
