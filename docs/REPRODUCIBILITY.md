# Reproducibility & Artifact Evaluation Checklist

This document summarizes the experimental guarantees enforced by `HeteroComp-FL` (Spec v3.0+ Hardened) in alignment with IEEE artifact evaluation and open-science standards.

## 1. Software & Determinism
- **FL Simulation Framework:** Native PyTorch (`framework: native-pytorch`; `flwr` removed)
- **Tensor Precision:** `torch.float32` (`project.deterministic: true`)
- **Fixed Seeds:** `[13, 29, 47, 71, 101]` across all main comparisons (`seed=13` for Validation-only bake-offs)
- **Config Validation & Pre-Registered Freeze (`F6`):** `src/heterocomp/config.py` validates `spec_version == "v3.0"`, $\le 25,000$ compact ESP32-S3-feasible model parameters (`19,238` `UCIHarMLP` / `11,218` `DSCNN1D+GN+Stats` / `15,247` `EdgeIIoTMLP`, measured fwd+bwd FLOPs `0.079 / 0.581 / 0.078` MFLOPs/sample), `tier_mixture` sum $= 1.0$, `delta_min` $\in (0, 1)$, boolean `deadlines.enforce_energy_cap`, and separate `sim_*` / `host_*` logging (verified by **`87 passed`** in `pytest -q`). All compression hyperparameters (`lambda_rd = 32.0`, menu `{sp_1b, sp_2b, sp_4b}`, `csi_backoff_factor=0.90` in Protocol v7) are frozen via **Validation-only SHA-256 config hash** (`d0663caeb4aee9a23982cb3d7ec6705d1b1023ed4f60bb03eea9378e827f7f3d`) before any Test-split sweep runs ([`docs/PROTOCOL_V7.md`](PROTOCOL_V7.md)).

## 2. Telemetry Separation (`sim_*` vs. `host_*`)
Simulated IoT hardware/network costs and host PyTorch runtime overheads are never conflated:
- **Simulated IoT Metrics (`sim_*`):** `sim_comp_time_s`, `sim_tx_time_s`, `sim_energy_j`, `sim_tx_bytes`, `sim_deadline_miss` (with `total_sim_downlink_bytes` logged separately and `bytes_to_target` strictly `uplink_only`)
- **Host Execution Metrics (`host_*`):** `host_controller_time_ms`, `host_topk_time_ms`, `host_round_wall_clock_s`
- **Joint Deadline + Energy Enforcement (Protocol v7):** While `configs/base.yaml` defaults to `deadlines.enforce_energy_cap: false` for backward compatibility, all 3 compact models fit inside Tier-1's `3.0 J` cap (`0.380 J` `UCIHarMLP`, `2.789 J` `DSCNN1D+GN+Stats`, `0.377 J` `EdgeIIoTMLP`), so [`configs/p2_evidence.yaml`](../configs/p2_evidence.yaml) locks **`deadlines.enforce_energy_cap: true`**, enforcing `B_i^max = min(b_time, b_energy)` while logging full compute + TX `sim_energy_j` (`765/765` runs complete, [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)).

## 3. Hardware Tiers, CSI Backoff & Wire Codec
All clients train identical $\le 25\text{k}$-parameter models (`local_steps_S = 15`, `batch_size = 32`) across a fixed mixture:
- **60% Tier 1 (ESP32-S3-DevKitC-1 N8R8, 8 MB PSRAM):** 50 MFLOP/s, 0.5 W active power, `T_max = 1.5s` (`100kbps_tight`) / `0.8s` (`500kbps_tight`), `515.12 KB` SRAM peak excl. activations. Primary physical `F10` target profiles `UnifiedRDController` + **`EdgeMLP` on `Edge-IIoTset` only** (*explicitly partial 1-of-3 dataset scope*); CNN compute/energy remain simulated.
- **30% Tier 2 (Raspberry Pi Zero 2 W, 512 MB RAM):** 1.5 GFLOP/s, 1.2 W active power, `T_max = 2.0s` / `1.0s`; simulated in FL sweeps, with borrowed hardware **optional** for separately labeled Python parity (`scripts/profile_sbc.py`) only.
- **10% Tier 3 (Jetson-Class Gateway, 8 GB RAM):** 10 GFLOP/s, 8.0 W active power, `T_max = 2.0s` / `1.0s`.

Radio links model log-normal shadowing + Rayleigh/Rician fading updated every 100 ms across NB-IoT, LTE-M, and Wi-Fi HaLow. Under imperfect CSI (`±15%` rate estimation noise, `F11`), `csi_backoff_factor = 0.85` preserves `0.00%` deadline misses. Every sparse method uses the identical lossless **Golomb-Rice delta-index + bitmask** wire codec (`min(golomb_bits(sorted_idx, d), d) + k*b + header + scale/centroid bits`, optimal $m = 2^{\lfloor \log_2(0.69 \cdot d / k) \rfloor}$, `+32` centroid bits for Dual-Init 2-bit).

## 4. Target Score, Contraction Guard & Right-Censoring Policy
- **Target Score $\tau_{d,\alpha}$:** Anchored strictly on Validation from a dedicated zero-miss **`fedavg_ref`** run, requiring two consecutive smoothed evaluations (EMA $\rho = 0.7$) $\ge \tau_{d,\alpha}$.
- **Contraction Telemetry:** Client logs (`client_metrics.jsonl`) record `(k_i, b_i)`, `reason_code`, `min_realized_delta` (runtime check enforcing $\delta_{\min} = 0.05$ with no active residual norm cap), and `alpha_guard` when triggered.
- **Right-Censoring:** Seeds failing to reach $\tau_{d,\alpha}$ within max rounds are **never** dropped or extrapolated; they report `bytes_to_target` censored-LB Median [IQR].

## 5. Physical Edge Verification (`F10`)
Per Decision #2 ([`docs/network_arch/NOTE.md`](network_arch/NOTE.md)), the primary physical `F10` target is **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + **`EdgeMLP` on `Edge-IIoTset` only** (*explicitly partial 1-of-3 dataset scope*). A borrowed Raspberry Pi Zero 2 W is optional for separately labeled Python parity via:
```bash
python scripts/profile_sbc.py --dim 15247 --b-max 40000 --iters 50
```
Host single-process verification measured `0.380 ms` on a trained `CNN1DTwoBlock` gradient (`0.548 ms` `b-max 40000` / `0.723 ms` `b-max 800000` Gaussian worst case); real `ESP32-S3` `Edge-IIoTset` measurements (`F10`) run in Gate 2 before manuscript freeze.

## 6. Baseline Parity & Falsification Audit (`G001`)
Per [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md) (including Section 7 External Audit Addendum):
- Both original `11` registered baselines (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`) and the Golomb-Rice bake-off competitors (`stc_golomb_ef`, `stc_capped_gr`, `topk2_capped_gr`, `topk4_capped_gr`, `dense_sign_ef`, `dense_2bit_ef`, `sparse_02_8b_ef`, `anycost_rate_map`, `fedavg_ref`) are evaluated under identical deadline rules and exact lossless wire byte accounting on `UCI-HAR`, `WISDM-W`, and leak-free `Edge-IIoTset` (`F5`).

## 7. Cloud Execution Environment (Kaggle `GPU T4 x2`)
Simulation sweeps executed on Kaggle inherit all Spec v3.0 invariants via [`configs/kaggle.yaml`](../configs/kaggle.yaml) (overriding only directory paths and runtime worker/session caps: `max_workers: 4`, `session_budget_hours: 11.5`, `auto_resume: true`). Dual-GPU sharding (`shard_jobs`) and `TimeBudgetGuard` ensure deterministic, non-overlapping coverage across `CUDA_VISIBLE_DEVICES=0` and `1` without modifying seeds or hyperparameters. See [`docs/KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) and our chronological experiment logs in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md).
