# Reproducibility & Artifact Evaluation Checklist

This document summarizes the experimental guarantees enforced by `HeteroComp-FL` (Spec v3.0) in alignment with IEEE artifact evaluation and open-science standards.

## 1. Software & Determinism
- **Pinned FL Framework:** `flwr==1.45.0`
- **Tensor Precision:** `torch.float32` (`project.deterministic: true`)
- **Fixed Seeds:** `[13, 29, 47, 71, 101]` across all main comparisons
- **Config Validation:** `src/heterocomp/config.py` validates `spec_version == "v3.0"`, $\le 25,000$ model parameters, `tier_mixture` sum $= 1.0$, `bit_set == [2, 4, 8]`, `delta_min` $\in (0, 1)$, and separate `sim_*` / `host_*` logging before any experiment executes.

## 2. Telemetry Separation (`sim_*` vs. `host_*`)
Simulated IoT hardware/network costs and host Flower runtime overheads are never conflated:
- **Simulated IoT Metrics (`sim_*`):** `sim_comp_time_s`, `sim_tx_time_s`, `sim_energy_j`, `sim_tx_bytes`, `sim_deadline_miss`
- **Host Execution Metrics (`host_*`):** `host_controller_time_ms`, `host_topk_time_ms`, `host_round_wall_clock_s`

## 3. Hardware & Radio Calibration
All clients train identical $\le 25\text{k}$-parameter models (`local_steps_S = 15`, `batch_size = 32`) across a fixed mixture:
- **60% Tier 1 (ESP32-S3):** 50 MFLOP/s, 0.5 W active power, $E_{\max,1} = 3.0\text{ J}$
- **30% Tier 2 (Raspberry Pi Zero 2 W):** 1.5 GFLOP/s, 1.2 W active power, $E_{\max,2} = 8.0\text{ J}$
- **10% Tier 3 (Jetson-Class Gateway):** 10 GFLOP/s, 8.0 W active power, $E_{\max,3} = 25.0\text{ J}$

Radio links model log-normal shadowing + Rayleigh/Rician fading updated every 100 ms across NB-IoT, LTE-M, and Wi-Fi HaLow at 100 kbps, 500 kbps, and 2 Mbps medians.

## 4. Target Score & Right-Censoring Policy
- **Target Score $\tau_{d,\alpha}$:** Derived from the 5-seed uncompressed FedAvg reference average over rounds 191–200, requiring two consecutive smoothed evaluations (EMA $\rho = 0.7$) $\ge \tau_{d,\alpha}$.
- **Right-Censoring:** Seeds that fail to reach $\tau_{d,\alpha}$ within 200 rounds are **never** dropped or extrapolated. They log `reached_target=False`, `censored_at_round`, `censored_at_bytes`, `best_score`, and `gap_to_target`, and are reported in paper tables as `"not reached"` with median/IQR across all 5 seeds.

## 5. Physical Edge SBC Verification
Controller + Top-$k$ + quantizer wall-clock latency (ms) and memory footprint are benchmarked directly on edge hardware via:
```bash
python scripts/profile_sbc.py --dim 24302 --b-max 40000 --iters 50
```
Host single-process verification measured `0.380 ms` on a trained `CNN1DTwoBlock` gradient (`0.548 ms` `b-max 40000` / `0.723 ms` `b-max 800000` Gaussian worst case), while 5-seed 2-shard concurrent Kaggle execution in Step D Track A measured `0.987–1.046 ms` on `Edge-IIoTset` (`0.620–0.810 ms` `greedy_mse`) and `1.238–1.395 ms` on `UCI-HAR`/`WISDM-P` (see [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md)); physical edge SBC runs remain queued for Gate 2 completion.

## 6. Baseline Parity & Falsification Audit (`G001`)
Per [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md):
- All compression baselines include error feedback (so gains are not driven artificially by EF alone) and match HeteroComp-FL's average uploaded bytes within $\pm 2\%$.
- To guard against confirmation bias on `G001`, experiments explicitly test `Top-k + fixed 4-bit + EF`, `FedSparQ`, `FedAdaptQ`, `FL-CATE`, and `adaMC` under identical $(T_{\max}, E_{\max,i})$ constraints across `UCI-HAR`, `WISDM-P`, and `Edge-IIoTset`.

## 7. Cloud Execution Environment (Kaggle `GPU T4 x2`)
Simulation sweeps executed on Kaggle inherit all Spec v3.0 invariants via [`configs/kaggle.yaml`](../configs/kaggle.yaml) (overriding only directory paths and runtime worker/session caps: `max_workers: 4`, `session_budget_hours: 11.5`, `auto_resume: true`). Dual-GPU sharding (`shard_jobs`) and `TimeBudgetGuard` ensure deterministic, non-overlapping coverage across `CUDA_VISIBLE_DEVICES=0` and `1` without modifying seeds or hyperparameters. See [`docs/KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) and our chronological experiment logs in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md).
