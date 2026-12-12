# Reproducibility & Artifact Evaluation Checklist

This document summarizes the experimental guarantees enforced by `HeteroComp-FL` (Spec v3.0) in alignment with IEEE artifact evaluation and open-science standards.

## 1. Software & Determinism
- **Pinned FL Framework:** `flwr==1.45.0`
- **Tensor Precision:** `torch.float32` (`project.deterministic: true`)
- **Fixed Seeds:** `[13, 29, 47, 71, 101]` across all main comparisons
- **Config Validation:** `src/heterocomp/config.py` validates `spec_version == "v3.0"`, $\le 25,000$ model parameters (`22,302` UCI-HAR / `24,534` WISDM-W / `15,247` Edge-IIoTset), `tier_mixture` sum $= 1.0$, `bit_set == [2, 4, 8]`, `delta_min` $\in (0, 1)$, and separate `sim_*` / `host_*` logging before any experiment executes (verified by `25/25` tests in `pytest -q`).

## 2. Telemetry Separation (`sim_*` vs. `host_*`)
Simulated IoT hardware/network costs and host Flower runtime overheads are never conflated:
- **Simulated IoT Metrics (`sim_*`):** `sim_comp_time_s`, `sim_tx_time_s`, `sim_energy_j`, `sim_tx_bytes`, `sim_deadline_miss`
- **Host Execution Metrics (`host_*`):** `host_controller_time_ms`, `host_topk_time_ms`, `host_round_wall_clock_s`

## 3. Hardware & Radio Calibration
All clients train identical $\le 25\text{k}$-parameter models (`local_steps_S = 15`, `batch_size = 32`) across a fixed mixture:
- **60% Tier 1 (ESP32-S3):** 50 MFLOP/s, 0.5 W active power, $E_{\max,1} = 3.0\text{ J}$
- **30% Tier 2 (Raspberry Pi Zero 2 W):** 1.5 GFLOP/s, 1.2 W active power, $E_{\max,2} = 8.0\text{ J}$
- **10% Tier 3 (Jetson-Class Gateway):** 10 GFLOP/s, 8.0 W active power, $E_{\max,3} = 25.0\text{ J}$

Radio links model log-normal shadowing + Rayleigh/Rician fading updated every 100 ms across NB-IoT, LTE-M, and Wi-Fi HaLow, evaluated under both baseline (`100kbps: 7.0s/8.0s`, `500kbps: 1.8s/2.0s`, `2mbps: 0.9s/1.0s`) and Step D2 tight-deadline profiles (`100kbps_tight: 1.5s/2.0s`, `500kbps_tight: 0.8s/1.0s`).

## 4. Target Score, Contraction Guard & Right-Censoring Policy
- **Target Score $\tau_{d,\alpha}$:** Derived from reference FedAvg rounds 191–200 (Pilot v5 used the active run's 100kbps/500kbps `fedavg` final window, while Step D3 introduces a dedicated zero-miss `fedavg_ref` anchor), requiring two consecutive smoothed evaluations (EMA $\rho = 0.7$) $\ge \tau_{d,\alpha}$.
- **Contraction Telemetry:** Client logs (`client_metrics.jsonl`) record `(k_i, b_i)`, `reason_code`, and the exact scalar `alpha_guard` float whenever the $\delta_{\min}=0.05$ contraction guard triggers (`null` otherwise).
- **Right-Censoring:** Seeds that fail to reach $\tau_{d,\alpha}$ within max rounds are **never** dropped or extrapolated. They log `reached_target=False`, `censored_at_round`, `censored_at_bytes`, `best_score`, and `gap_to_target`, and are reported in paper tables as `bytes_to_target` censored-LB Median [IQR].

## 5. Physical Edge SBC Verification
Controller + Top-$k$ + quantizer wall-clock latency (ms) and memory footprint are benchmarked directly on edge hardware via:
```bash
python scripts/profile_sbc.py --dim 24534 --b-max 40000 --iters 50
```
Host single-process verification measured `0.380 ms` on a trained `CNN1DTwoBlock` gradient (`0.548 ms` `b-max 40000` / `0.723 ms` `b-max 800000` Gaussian worst case), while Kaggle Pilot v5 execution measured `1.157–1.826 ms` for the Rate-Distortion controller (`Step D3` targets `< 1.0 ms` via sub-argpartition); physical Raspberry Pi Zero 2 W / Jetson SBC runs remain queued for Gate 2.

## 6. Baseline Parity & Falsification Audit (`G001`)
Per [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md):
- All `11` registered baselines (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`) run under identical $(T_{\max}, E_{\max,i})$ hardware/radio constraints.
- To guard against confirmation bias on `G001`, experiments explicitly test `topk4_fixed`, `topk4_capped` (budget-matched 4-bit rival), `FedSparQ`, `FedAdaptQ`, `FL-CATE`, and `adaMC` across `UCI-HAR`, `WISDM-W` (Watch `20 Hz` 8-ch), and `Edge-IIoTset` (`46` real features).

## 7. Cloud Execution Environment (Kaggle `GPU T4 x2`)
Simulation sweeps executed on Kaggle inherit all Spec v3.0 invariants via [`configs/kaggle.yaml`](../configs/kaggle.yaml) (overriding only directory paths and runtime worker/session caps: `max_workers: 4`, `session_budget_hours: 11.5`, `auto_resume: true`). Dual-GPU sharding (`shard_jobs`) and `TimeBudgetGuard` ensure deterministic, non-overlapping coverage across `CUDA_VISIBLE_DEVICES=0` and `1` without modifying seeds or hyperparameters. See [`docs/KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) and our chronological experiment logs in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md).
