# HeteroComp-FL Protocol v7 Amendment

- **Status:** **EXECUTED & ARCHIVED (`765/765` runs complete; `0` failures)**
- **Effective Date:** 2026-12-19 (archived 2026-12-22)
- **Branch / Config:** [`configs/p2_evidence.yaml`](../configs/p2_evidence.yaml) (`p2_evidence_config_v1`)
- **Frozen `prep_val` Protocol SHA-256:** `d0663caeb4aee9a23982cb3d7ec6705d1b1023ed4f60bb03eea9378e827f7f3d`
- **Target Venue:** *IEEE Internet of Things Journal* (Single-Blind, 8-page limit, \$0 Traditional APC)
- **Frozen References & Final Master Report:**
  - [`experiments/stc_best_val_frozen.json`](../experiments/stc_best_val_frozen.json)
  - [`experiments/p2_val_anchors.json`](../experiments/p2_val_anchors.json)
  - [`experiments/p2_centralized_val_ref.json`](../experiments/p2_centralized_val_ref.json)
  - [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)

Protocol v7 locks all statistical, wire-format, energy-cap, and non-IID evaluation rules **before** unblinding the Test split for the 5-seed **P2 Evidence Campaign**.

---

## 1. Cross-Seed Outer-Split Lock (`data.outer_split_seed = 13`)

Prior runs seeded the outer train/val/test permutation with the sweep `seed`. Across 5 seeds `[13, 29, 47, 71, 101]`, a hyperparameter or baseline tuned on seed 13's validation split would overlap with seeds 29–101's test subjects or chunks, leaking Validation decisions into multi-seed Test metrics.

Protocol v7 introduces `data.outer_split_seed` (default `null` in `configs/base.yaml` for backward compatibility, locked to **`13`** in `configs/p2_evidence.yaml`):
- **Locked across all 5 seeds:** Outer disjoint splits (`21/4/5` subjects on `UCI-HAR`, `35/8/8` smartwatch subjects on `WISDM-W`, `10/2/3` contiguous deduplicated session chunks on `Edge-IIoTset`). Zero Validation samples ever appear in Test across any seed.
- **Independent across seeds `s in {13, 29, 47, 71, 101}`:** Track B / `rc_non_iid` client shards, PyTorch model weight initialization, client SGD batch sampling, and split-stream `RunRngs(s, mode="split")` client tier assignments, client selection, Rayleigh channel draws, and Gaussian/log-normal CSI noise.

---

## 2. Joint Deadline + Energy Budget Enforcement (`enforce_energy_cap: true`)

After the compact 3-of-3 model reset (`UCIHarMLP`: `0.079` MFLOP/sample = `0.380 J` Tier-1 compute; `DSCNN1D+GN+Stats`: `0.581` MFLOP/sample = `2.789 J`; `EdgeIIoTMLP`: `0.078` MFLOP/sample = `0.377 J`), all three datasets fit inside Tier-1 (`ESP32-S3-DevKitC-1 N8R8`) `E_max = 3.0 J`.

Protocol v7 sets `deadlines.enforce_energy_cap: true` in `configs/p2_evidence.yaml`, enforcing the physical bit cap `B_i^max = min(b_time, b_energy)` for every method while logging full compute + TX energy `sim_energy_j`.

---

## 3. Damped Error-Feedback Stability & Convergence Positioning

When an uplink frame fails the contraction guard (`delta_realized < delta_min = 0.05`) or exceeds its channel budget, the sender does not transmit weight updates and decays its local error accumulator:

$$e_{i}^{t+1} = \gamma e_{i}^{t}, \qquad \gamma = 0.9 \text{ (`residual\_staleness\_decay`)}.$$

- No active heuristic residual norm clipping is applied in `UnifiedRDController` or bake-off compressors.
- Whenever a single-step staleness decay occurs, the discarded residual delta is $(1 - \gamma) e_i^t$ with norm bound $\|(1 - \gamma) e_i^t\|_2 \le 0.1 \|e_i^t\|_2$, preventing stale gradient explosions under prolonged non-IID deep fades without breaking bounded-bias error-feedback assumptions.
- Non-convex convergence under partial participation follows `Fed-EF` (Li & Li, `arXiv:2211.14292`) coupled with Dual-Init 2-bit Proposition 1 contraction preservation (`dual_init_2bit_quantize_np` with unclipped `M = max(|v|)`).

---

## 4. Abstention vs. Transmission-Loss Taxonomy (`runner.py`)

No-update events are decomposed into two distinct physical mechanisms in `summary.json`:

1. **Sender-Side Contraction Abstention (`abstained_pct`, `contraction_infeasible`):** Under severe channel fades or high `lambda_rd`, the controller certifies that no candidate fits `B_i^max` with `realized_delta >= 0.05`. The client abstains **before** transmitting model payload (control-only `49 B` frame; residual preserved with $\gamma = 0.9$ decay; `0` wasted on-air payload bytes).
2. **In-Flight Deadline Cutoff (`lost_pct`, `deadline_exceeded`):** Under CSI overestimation (`est_rate_bps > true_rate_bps`) or non-adaptive fixed-budget compressors, the client transmits but misses `deadline_s`. All transmitted bits before cutoff are lost on the air:

$$\text{on\_air\_cutoff\_wasted\_bytes} = \sum_{\text{deadline\_exceeded}} \left\lfloor \frac{r_{\text{true}} \cdot \max(0,\, T_{\max} - T_{\text{access}})}{8} \right\rfloor.$$

---

## 5. Pre-Test Validation-Only `stc_best_val` Selector

To compare against the strongest hindsight-free static Golomb-Rice compressor, `scripts/select_stc_best_val.py` sweeps all 12 static arms in `{1%, 2%, 3%, 5%} x {1-bit, 2-bit, 4-bit}` strictly on Validation (`skip_test_eval=True`, `seed=13`, `100kbps_tight`, `sigma=0.20`, `backoff=0.90`, `200` rounds). For each `(dataset, track)` stratum, it selects the single arm maximizing `final_val_score` (tie-breaking on lowest `total_sim_bytes`) and writes `experiments/stc_best_val_frozen.json`. `scripts/run_p2_evidence.py` hard-blocks all Test-split runs until that frozen JSON is verified.

---

## 6. `anycost_rate_map` Ladder & Minimax Regret Claim

- **`anycost_rate_map` Ladder (`unified.py`):** Selects the highest-rate arm fitting `total_bit_budget` from the 11-rung offline ladder:
  `dense_2b` -> `dense_1b` -> `sp_4b(25%)` -> `sp_2b(25%)` -> `sp_4b(10%)` -> `sp_2b(10%)` -> `sp_4b(5%)` -> `sp_8b(2%)` -> `sp_2b(5%)` -> `sp_4b(2%)` -> `sp_2b(2%)`.
- **Minimax Regret Metric (`scripts/eval_p2_report.py`):** Over static baseline suite $\mathcal{S} = \{\text{dense\_sign\_ef}, \text{stc\_capped\_gr}, \text{stc\_capped\_gr\_02}, \text{topk2\_capped\_gr\_05}, \text{stc\_best\_val}\}$, regret at matched cumulative uplink budget $B_{\text{ref}}$ is:

$$\text{regret}(m, r) = \max_{s \in \mathcal{S}} \text{score}(s, r) - \text{score}(m, r).$$

- **Confidence Intervals:** Paired bootstrap (`10,000` resamples) 95% CIs and Student paired $t$-CIs are reported on per-dataset `n = 5` pairs and pooled `n = 15` pairs (`3 datasets x 5 seeds`). Wilcoxon signed-rank is explicitly excluded on `n = 5` (minimum two-sided $p = 0.0625 > 0.05$).

---

## 7. Protocol Extensions & P2 Sweep Matrix

- **New Radio Regimes (`configs/base.yaml` + `runner.py`):**
  - `50kbps_extreme` (`nb_iot`, `50_000 bps` median, deadlines `1.5s / 2.0s / 2.0s`)
  - `250kbps_loose` (`lte_m`, `250_000 bps` median, deadlines `2.0s / 2.5s / 2.5s`)
- **Resource-Correlated Non-IID (`rc_non_iid`):** `rc_non_iid_partition` assigns Tier-1 (`ESP32-S3`) clients higher Dirichlet concentration (`alpha * tier1_skew_power`, `tier1_skew_power = 3.0`) on the rarer half of classes and `alpha / tier1_skew_power` on majority classes (inverted on Tier 2/3).
- **Symmetric Int8 Downlink (`compression.downlink_int8`):** Opt-in per-tensor symmetric 8-bit model broadcast (`d * 8 + 32` bits/round), logging `total_sim_downlink_bytes` and `total_sim_up_plus_down_bytes`.
- **Total P2 Job Matrix:**
  - `prep_val` (Val-only): `60` `fedavg_ref` anchors + `72` `stc_best_val` grid = **132 Val runs**
  - `main`: `8` methods × `3` datasets × `2` tracks × `5` seeds = **240 Test runs**
  - `alpha05`: `8` × `3` × `1` × `5` = **120 Test runs**
  - `rc_non_iid`: `4` × `3` × `1` × `5` = **60 Test runs**
  - `radios`: `5` × `3` × `2` radios × `5` = **150 Test runs**
  - `ablations`: `5` variants (`greedy_mse_lam0`, `rd_lam10`, `rd_lam32_nodecay`, `rd_lam32_noguard`, `rd_lam32_noef`) × `3` datasets × `3` seeds (`[13, 29, 47]`) = **45 Test runs** ([`P2_ABLATIONS_REPORT.md`](../experiments/P2_ABLATIONS_REPORT.md))
  - `int8_dl`: `2` methods × `3` × `3` seeds (`[13, 29, 47]`) = **18 Test runs** ([`P2_INT8_DL_REPORT.md`](../experiments/P2_INT8_DL_REPORT.md))
  - **Grand Total:** **765 runs** (`132` Val-only + `633` Test runs — all archived in [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)).
