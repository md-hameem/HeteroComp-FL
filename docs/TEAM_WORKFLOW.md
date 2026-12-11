# 3-Person Team Workflow & Integration Plan

This guide keeps all three contributors productive in parallel without breaking Spec v3.0 (`docs/specs/heterocomp-fl-blueprint-v3.0.md`) or the locked research positioning (`docs/LITERATURE_EVIDENCE_REVIEW.md`).

---

## 1. Division of Ownership

### Track 1 — Systems, Wireless, Hardware & Flower Runtime
- **Modules:** `src/heterocomp/systems/`, `src/heterocomp/fl/`, `scripts/profile_sbc.py`
- **Deliverables:**
  1. Hardware tier definitions (`ESP32-S3`, `Pi Zero 2 W`, `Jetson`) and local compute/energy models.
  2. Radio profiles (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow`) with 100 ms log-normal shadowing + Rayleigh/Rician fading traces.
  3. Exact payload bit budget solver $B_i^{\max}$ (Eqs. 5.1) accounting for 448 reserved bits.
  4. Flower `1.45.0` `ClientApp` / `ServerApp` implementing unbiased active-set aggregation, `no_update` protocol (385 bits), and strict `sim_*` vs. `host_*` telemetry.
  5. Real edge SBC profiling (controller + Top-$k$ + quantizer wall-clock ms, peak RSS MB).

### Track 2 — Compression Algorithm, Theory & Baselines
- **Modules:** `src/heterocomp/compression/`, `src/heterocomp/baselines/`
- **Deliverables:**
  1. Exact wire-bit formulas (`wire_bits.py`): $\min(k w_{\text{idx}}, d) + k b$ and $k_i^{\max}(b)$ for $b \in \{2, 4, 8\}$.
  2. Joint $(k_i, b_i)$ exact-empirical-MSE selector with 99.9th-percentile clipping, $\delta_{\min}=0.05$ contraction guard, clamped $\alpha_i^* \in [0, 1.0]$, staleness decay $\rho_{\text{stale}}=0.9$, and residual norm cap $5.0 \|g_i^t\|_2$.
  3. Toggleable `use_snr_threshold` ablation hook.
  4. All 7 core baselines (`FedAvg`, `FedProx`, `SCAFFOLD`, `Top-k+EF`, `QSGD+EF`, `FedSparQ`, `adaMC`) plus `G001` decisive literature competitors (`FL-CATE`, `FedAdaptQ`) tuned to match HeteroComp-FL average uploaded bytes within $\pm 2\%$.

### Track 3 — Datasets, Models, Evaluation & Paper
- **Modules:** `src/heterocomp/data/`, `src/heterocomp/models/`, `src/heterocomp/eval/`, `experiments/`, `paper/`
- **Deliverables:**
  1. Leakage-free subject splits (`UCI-HAR` 21/4/5, `WISDM-P` 35/8/8) and `Edge-IIoTset` pre-split column/ordering check (`10/2/3` stratified capture chunks if sorted).
  2. Track A (natural) & Track B ($N_{\text{train}}=100, K=20$, Dirichlet $\alpha \in \{0.1, 0.5\}$) partitioners.
  3. $\le 25\text{k}$-parameter models (`cnn1d_two_block`, `mlp_61_128_64`) verified against exact parameter & FLOP budgets.
  4. Target score $\tau_{d,\alpha}$ computation (5-seed FedAvg rounds 191–200), EMA ($\rho=0.7$, 2 evals), right-censoring aggregator, and IEEE IoT-J figures/LaTeX.
  5. **Paper Alignment Guardrails:** Frame Related Work & Intro around locked gaps `G001` (Primary) and `G003` (Secondary) in `docs/LITERATURE_EVIDENCE_REVIEW.md`, citing 2024–2026 precedents (`FL-CATE`, `FedAdaptQ`, `Wang et al. ICCC 2024`, `LAQ-HC`, `BiPruneFL`, `FedAQ`, `FedRIC`, `ANC`, `adaMC`, `FedSparQ`); do **not** revive rejected `G004` ($\sum p_i \gamma_i^t$ server normalization).

---

## 2. Shared Interface Contract (`src/heterocomp/types.py`)

All cross-track calls exchange typed dataclasses defined in `src/heterocomp/types.py`:
- `HardwareTier` (Systems $\rightarrow$ FL/Compression)
- `ChannelSample` (Systems $\rightarrow$ Compression)
- `CompressionResult` (Compression $\rightarrow$ FL/Eval)
- `RoundTelemetry` (FL $\rightarrow$ Eval, enforcing `sim_*` vs `host_*` separation)

If a track needs to change a field in `types.py` or `configs/base.yaml`, open a tiny dedicated PR and tag both other owners.

---

## 3. Synchronized Milestone Gates

1. **Gate 0 (Step 0 Sanity — Done):**
   - Verified `pytest -q` (`21 passed`), $\le 25\text{k}$ models (`22,302` / `24,302` / `17,167`), all 3 dataset downloads/mount loaders, and 50-round 1-seed `FedAvg` sanity checks.
2. **Gate 1 (6 Pilot Pass/Fail Gates — Pilot v4 Verified; Ready for Step D):**
   - Pilot v4 (`seed=13`, `track_a`, `500kbps` + `100kbps`) confirmed **`#1` lowest uploaded bytes on 6/6 settings**, **`#1` `WISDM-P` test accuracy on both radios (`0.2945` / `0.2632`)**, `0.00%–0.29%` deadline misses, `0.00%–0.43%` guard rate, and `< 1.0 ms` dual-shard Kaggle controller on `Edge-IIoTset` (`0.933–0.940 ms`; `1.111–1.249 ms` on `UCI-HAR`/`WISDM` vs. `0.380 ms` local single-process).
   - `G001` falsification baselines (`topk4_ef`, `fl_cate`, `fedadaptq`) and ablation YAMLs (`no_ef`, `greedy_mse`, `no_staleness_decay`, `snr_threshold`) are ready for Gate 2 sweeps. See [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md).
3. **Gate 2 (Full 5-Seed Sweeps & Physical SBC Benchmark — Queued after Gate 1):**
   - Run Track A + Track B sweeps on Kaggle `GPU T4 x2` (`configs/kaggle.yaml`, `notebooks/kaggle_runner.ipynb`, dual-GPU sharding via `scripts/run_kaggle_sweep.py`) across all 3 datasets, baselines, and ablations; collect real Pi Zero 2 W / Jetson profiling table (`scripts/profile_sbc.py`).
4. **Gate 3 (8-Page IEEE IoT-J Manuscript Freeze — Weeks 6–8):**
   - Strict 8-page two-column IEEEtran PDF, $\le 30$ references, right-censored tables verified against `runs/` logs.
