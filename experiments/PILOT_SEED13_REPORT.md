> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../docs/PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Kaggle Pilot Report — `track_a`, Seed `13` (`500kbps`)

**Source Artifacts:** `notebooks/archive/pilot_seed13_executed.ipynb` and `experiments/pilot_seed13_summary.csv` (extracted from `heterocomp_artifacts.tar.gz`, executed on Kaggle `2 × Tesla T4`, `4 vCPUs`, `31.3 GB RAM`, PyTorch `2.11.0+cu130`).

---

## 1. Observed Quantitative Summary (`track_a`, `seed=13`, `500kbps`)

| Dataset (Metric) | Method | Test Score | Val EMA | Total Uploaded (KB) | Deadline Miss (%) | Ctrl (ms) | Mean Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`Acc`) | **heterocomp** | **0.8014** | **0.8035** | 25,471.2 | **0.00%** | 2.459 | 2.170 |
| UCI-HAR | qsgd (4-bit) | 0.7957 | 0.8013 | 11,423.2 | 12.21% | 0.597 | 1.177 |
| UCI-HAR | adamc* | 0.7923 | 0.7934 | 48,460.9 | 54.64% | 0.188 | 1.309 |
| UCI-HAR | fedsparq | 0.7821 | 0.7971 | 32,471.5 | 36.07% | 0.325 | 1.399 |
| UCI-HAR | topk (10%) | 0.7804 | 0.7885 | 11,919.4 | 12.71% | 0.188 | 1.188 |
| UCI-HAR | fedavg | 0.7736 | 0.7775 | 47,878.6 | 53.79% | 0.008 | 1.320 |
| UCI-HAR | fedprox | 0.7600 | 0.7681 | 47,878.6 | 53.79% | 0.009 | 1.320 |
| UCI-HAR | scaffold* | 0.1590 | 0.1549 | 47,878.6 | 53.79% | 0.008 | 1.320 |
| **WISDM-P** (`Acc`) | topk (10%) | **0.2736** | **0.2668** | 22,084.6 | 11.25% | 0.292 | 1.185 |
| WISDM-P | qsgd (4-bit) | 0.2641 | 0.2397 | 21,178.0 | 10.67% | 0.606 | 1.176 |
| WISDM-P | fedavg | 0.2523 | 0.2449 | 90,312.4 | 52.17% | 0.008 | 1.394 |
| WISDM-P | adamc* | 0.2397 | 0.2536 | 91,434.9 | 53.04% | 0.285 | 1.402 |
| WISDM-P | **heterocomp** | 0.2375 | 0.2558 | 46,924.2 | **0.00%** | 2.589 | 2.181 |
| WISDM-P | fedprox | 0.2363 | 0.2658 | 90,312.4 | 52.17% | 0.009 | 1.394 |
| WISDM-P | fedsparq | 0.2352 | 0.2528 | 59,336.5 | 32.17% | 0.331 | 1.483 |
| WISDM-P | scaffold* | 0.0559 | 0.0565 | 90,312.4 | 52.17% | 0.008 | 1.394 |
| **Edge-IIoTset** (`F1`) | qsgd (4-bit) | **0.5686** | 0.5255 | 7,444.1 | 11.80% | 0.580 | 0.892 |
| Edge-IIoTset | **heterocomp** | 0.5670 | **0.5287** | 16,649.2 | **0.00%** | 2.533 | 2.276 |
| Edge-IIoTset | fedavg | 0.5533 | 0.5258 | 36,326.0 | 45.90% | 0.007 | 1.470 |
| Edge-IIoTset | topk (10%) | 0.5523 | 0.5228 | 7,775.8 | 12.20% | 0.174 | 0.922 |
| Edge-IIoTset | fedprox | 0.5499 | 0.5252 | 36,326.0 | 45.90% | 0.006 | 1.470 |
| Edge-IIoTset | adamc* | 0.5499 | 0.5276 | 37,047.0 | 46.50% | 0.178 | 1.487 |
| Edge-IIoTset | fedsparq | 0.5457 | 0.5249 | 19,019.9 | 26.10% | 0.311 | 1.290 |
| Edge-IIoTset | scaffold* | 0.0015 | 0.0015 | 36,326.0 | 45.90% | 0.007 | 1.470 |

*\*Known pilot bugs flagged for immediate fix before 5-seed sweeps:* `scaffold` diverged due to `momentum=0.9` amplifying `delta_flat`; `adamc` sent `33` bits/param (dense + bitmask) exceeding uncompressed `FedAvg`.

---

## 2. Spec v3.0 Pilot Gate Findings

| Gate | UCI-HAR | WISDM-P | Edge-IIoTset | Status & Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| **Controller `< 1.0 ms`** | `2.459 ms` | `2.589 ms` | `2.533 ms` | **WARN:** `torch.quantile()` called 3× per client + CUDA syncs |
| **Contraction guard `< 5%`** | `0.00%` | `0.00%` | `0.00%` | **PASS** |
| **>=10% byte / >=2pp miss drop vs FedAvg** | `+46.8% / +53.8 pp` | `+48.0% / +52.2 pp` | `+54.2% / +45.9 pp` | **PASS** |
| **FedAvg miss calibrated (15%–35%)** | `53.8%` | `52.2%` | `45.9%` | **HIGH:** Ray-fading at `500kbps` exceeds 15%–35% band |
| **Bit-width diversity (`2/4/8-bit`)** | `0 / 22 / 1378` | `0 / 31 / 2369` | `0 / 25 / 975` | **98% 8-bit saturation:** `B_max` too loose at `500kbps` for $\le 25\text{k}$ models |
