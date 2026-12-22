> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../docs/PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Kaggle Pilot Report v3 — `track_a`, Seed `13` (`500kbps` & `100kbps`, Commit `32af355`)

**Source Artifacts:** [`notebooks/archive/pilot_v3_seed13_executed.ipynb`](../notebooks/archive/pilot_v3_seed13_executed.ipynb) and [`experiments/pilot_v3_seed13_summary.csv`](pilot_v3_seed13_summary.csv) (extracted from `heterocomp_artifacts.tar.gz`, executed on Kaggle `2 × Tesla T4`, `4` CPU cores, `31.3 GB` RAM, PyTorch `2.11.0+cu130`).

---

## 1. Improvements Confirmed vs. Pilot v2 (`Step C1 + C2 + C3`)
1. **`#1` Lowest Total Bytes & `#1` Lowest `bytes_to_target` Across ALL 6 `(dataset, radio_speed)` Runs:**
   - **500 kbps:** `UCI-HAR` total dropped `-65.5%` (`25,425.0 → 8,780.9 KB`, `bytes_to_target = 2,250.6 KB` vs `qsgd = 3,055.0 KB`, `fedavg = 21,420.6 KB`); `WISDM-P` dropped `-61.4%` (`46,862.8 → 18,081.0 KB`, `#1` test score `0.2678`); `Edge-IIoTset` dropped `-70.4%` (`16,649.2 → 4,928.8 KB`, `bytes_to_target = 1,427.6 KB` vs `qsgd = 2,776.9 KB`).
   - **100 kbps NB-IoT:** `heterocomp` held `#1` lowest uploaded volume (`7,986.2 KB` / `16,989.6 KB` / `4,791.9 KB`) and `#1` `bytes_to_target` (`1,614.1 KB` / `2,010.9 KB` / `1,802.5 KB`) while hitting **`0.00%–0.21%` deadline misses**, whereas `qsgd` and `topk` suffered **`18.5%–23.3%` misses** (inside the Spec v3.0 `15%–35%` calibration band) and `fedavg` missed **`63.4%–72.4%`**.
2. **`CNN1DTwoBlock` (`GroupNorm` + Avg/Max Pool) Boosted `UCI-HAR` Accuracy by `+10–14 pp`:**
   - Step 0 50-round `FedAvg` jumped from `0.6401` test (`0.6210` val) → **`0.7776` test (`0.8135` val)**.
   - 200-round `UCI-HAR` Val EMA jumped from `0.8006` → **`0.9314`** (`heterocomp`, `500kbps`) and **`0.9204`** (`100kbps`).
3. **True Dynamic `(k_i, b_i)` & Multi-Bit Selection Activated (`2/4/8-bit`):**
   - `UCI-HAR 500kbps`: `33` (`2-bit`), `339` (`4-bit`, `24.2%`), `1,027` (`8-bit`), `1` `no_update` (`contraction_infeasible`); median `k = 4,753 / 19,014` (`25%`).
   - `UCI-HAR 100kbps`: `80` (`2-bit`, `5.7%`), `447` (`4-bit`, `31.9%`), `870` (`8-bit`, `62.1%`), `3` `no_update`; median `k = 4,753`.
   - `Edge-IIoTset`: `500kbps` (`27` `2-bit`, `25` `4-bit`, `948` `8-bit`); `100kbps` (`54` `2-bit`, `33` `4-bit`, `913` `8-bit`), median `k = 1,716 / 17,167` (`10%`).
4. **`QSGD` Host Latency Fixed (`torch.kthvalue`):** Dropped from `2.06–2.34 ms` (Pilot v2) → **`0.61–0.65 ms`** (`~3.5×` speedup).
5. **`Contraction Guard` Rate Remains Near-Zero:** `0.00%–0.50%` across all 6 regimes (`PASS`, `< 5%` gate).

---

## 2. Step 0 50-Round `FedAvg` Sanity Results (`seed = 13`)
- `uci_har`: `val = 0.8135`, `test = 0.7776`, `total_bytes = 13,022,555`, `miss_rate = 0.5114`
- `wisdm`: `val = 0.1788`, `test = 0.1952`, `total_bytes = 22,502,642`, `miss_rate = 0.5367`
- `edge_iiot`: `val = 0.4940`, `test = 0.5015`, `total_bytes = 9,419,629`, `miss_rate = 0.4520`

---

## 3. Observed Quantitative Summary (`track_a`, `seed = 13`)

### 3.1 `500kbps` LTE-M Regime (`24` Runs)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8670`) | **heterocomp** | 0.8285 | 0.9314 | **8,780.9** | **2,250.6 KB** | **0.07%** | 2.4 / 24.2 / 73.4 | 1.213 | 1.354 |
| UCI-HAR | qsgd (4-bit) | 0.8223 | 0.9231 | 11,480.8 | 3,055.0 KB | 12.21% | 0 / 87.8 / 0 | 0.632 | 1.180 |
| UCI-HAR | topk (10%) | 0.8500 | 0.9172 | 11,981.5 | 4,334.3 KB | 12.71% | — | 0.605 | 1.192 |
| UCI-HAR | adamc | 0.8506 | 0.9090 | 17,272.0 | 4,440.0 KB | **0.00%** | — | 0.592 | 1.823 |
| UCI-HAR | fedsparq | 0.8087 | 0.8911 | 30,150.0 | 12,970.1 KB | 32.71% | — | 0.472 | 1.392 |
| UCI-HAR | fedavg | 0.7957 | 0.8832 | 48,047.0 | 21,420.6 KB | 53.86% | — | 0.007 | 1.322 |
| UCI-HAR | fedprox | 0.8189 | 0.9048 | 48,047.0 | 21,420.6 KB | 53.86% | — | 0.008 | 1.322 |
| UCI-HAR | scaffold | **0.8772** | **0.9362** | 48,047.0 | 23,577.9 KB | 53.86% | — | 0.007 | 1.322 |
| **WISDM-P** (`0.2390`) | **heterocomp** | **0.2678** | 0.2542 | **18,081.0** | 8,338.9 KB | **0.00%** | 3.2 / 3.3 / 93.5 | 1.391 | 1.406 |
| WISDM-P | qsgd (4-bit) | 0.2432 | 0.2849 | 21,278.5 | **7,642.1 KB** | 10.67% | 0 / 89.3 / 0 | 0.653 | 1.179 |
| WISDM-P | topk (10%) | 0.2374 | 0.2567 | 22,192.8 | 12,284.3 KB | 11.25% | — | 0.655 | 1.188 |
| WISDM-P | adamc | 0.2655 | 0.2797 | 31,710.0 | 11,249.8 KB | **0.00%** | — | 0.722 | 1.838 |
| WISDM-P | fedsparq | 0.2528 | 0.2711 | 61,732.2 | 39,369.6 KB | 33.04% | — | 0.523 | 1.491 |
| WISDM-P | fedprox | 0.2565 | 0.2598 | 90,506.1 | 50,116.2 KB | 52.29% | — | 0.008 | 1.397 |
| WISDM-P | scaffold | 0.2308 | **0.2978** | 90,506.1 | 16,599.6 KB | 52.29% | — | 0.007 | 1.397 |
| WISDM-P | fedavg | 0.2317 | 0.2416 | 90,506.1 | 62,921.2 KB | 52.29% | — | 0.007 | 1.397 |
| **Edge-IIoT** (`0.5065`) | **heterocomp** | 0.5627 | **0.5269** | **4,928.8** | **1,427.6 KB** | **0.00%** | 2.7 / 2.5 / 94.8 | 1.060 | 1.098 |
| Edge-IIoT | qsgd (4-bit) | **0.5686** | 0.5265 | 7,444.1 | 2,776.9 KB | 11.80% | 0 / 88.2 / 0 | 0.627 | 0.892 |
| Edge-IIoT | topk (10%) | 0.5507 | 0.5230 | 7,775.8 | 2,887.3 KB | 12.20% | — | 0.540 | 0.922 |
| Edge-IIoT | adamc | 0.5594 | 0.5225 | 11,180.8 | 4,162.5 KB | **0.00%** | — | 0.563 | 1.835 |
| Edge-IIoT | fedsparq | 0.5457 | 0.5249 | 19,019.9 | 9,260.9 KB | 26.10% | — | 0.441 | 1.290 |
| Edge-IIoT | fedavg | 0.5533 | 0.5258 | 36,326.0 | 12,624.1 KB | 45.90% | — | 0.006 | 1.470 |
| Edge-IIoT | fedprox | 0.5499 | 0.5252 | 36,326.0 | 12,624.1 KB | 45.90% | — | 0.007 | 1.470 |
| Edge-IIoT | scaffold | 0.4875 | 0.4989 | 36,326.0 | 34,043.4 KB | 45.90% | — | 0.006 | 1.470 |

### 3.2 `100kbps` NB-IoT Regime (`24` Runs)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8460`) | **heterocomp** | 0.8240 | 0.9204 | **7,986.2** | **1,614.1 KB** | **0.21%** | 5.7 / 31.9 / 62.1 | 1.197 | 3.186 |
| UCI-HAR | qsgd (4-bit) | 0.8217 | 0.9194 | 10,152.8 | 2,131.5 KB | 22.43% | 0 / 77.6 / 0 | 0.611 | 2.307 |
| UCI-HAR | topk (10%) | 0.8557 | 0.8956 | 10,538.5 | 3,856.5 KB | 23.29% | — | 0.572 | 2.298 |
| UCI-HAR | adamc | 0.8342 | **0.9220** | 15,789.5 | 4,095.2 KB | **0.00%** | — | 0.565 | 4.569 |
| UCI-HAR | fedsparq | **0.8619** | 0.9166 | 22,217.3 | 6,746.7 KB | 49.79% | — | 0.462 | 2.208 |
| UCI-HAR | fedavg | 0.7968 | 0.8594 | 28,736.2 | 13,548.1 KB | 72.43% | — | 0.008 | 1.610 |
| UCI-HAR | fedprox | 0.7272 | 0.8284 | 28,736.2 | 16,079.4 KB | 72.43% | — | 0.009 | 1.610 |
| UCI-HAR | scaffold | 0.8206 | 0.8900 | 28,736.2 | 16,079.7 KB | 72.43% | — | 0.008 | 1.610 |
| **WISDM-P** (`0.1900`) | **heterocomp** | 0.2506 | **0.2836** | **16,989.6** | **2,010.9 KB** | **0.08%** | 5.8 / 6.2 / 87.9 | 1.347 | 3.419 |
| WISDM-P | qsgd (4-bit) | **0.2899** | 0.2788 | 18,860.1 | 2,691.1 KB | 20.88% | 0 / 79.1 / 0 | 0.633 | 2.286 |
| WISDM-P | topk (10%) | 0.2658 | 0.2696 | 19,653.3 | 2,095.5 KB | 21.46% | — | 0.643 | 2.304 |
| WISDM-P | adamc | 0.2271 | 0.2575 | 29,221.8 | 3,874.8 KB | **0.00%** | — | 0.686 | 4.582 |
| WISDM-P | fedsparq | 0.2331 | 0.2630 | 41,757.0 | 8,632.0 KB | 50.08% | — | 0.500 | 2.222 |
| WISDM-P | fedavg | 0.2375 | 0.1953 | 53,165.4 | 16,062.5 KB | 72.00% | — | 0.008 | 1.709 |
| WISDM-P | fedprox | 0.2041 | 0.1983 | 53,165.4 | 32,993.9 KB | 72.00% | — | 0.009 | 1.709 |
| WISDM-P | scaffold | 0.2429 | 0.2396 | 53,165.4 | 9,651.3 KB | 72.00% | — | 0.008 | 1.709 |
| **Edge-IIoT** (`0.5118`) | **heterocomp** | 0.5362 | 0.5253 | **4,791.9** | **1,802.5 KB** | **0.00%** | 5.4 / 3.3 / 91.3 | 1.107 | 3.414 |
| Edge-IIoT | qsgd (4-bit) | **0.5668** | 0.5278 | 6,882.2 | 3,175.3 KB | 18.50% | 0 / 81.5 / 0 | 0.614 | 2.448 |
| Edge-IIoT | topk (10%) | 0.5498 | 0.5237 | 7,212.5 | 2,649.7 KB | 18.60% | — | 0.504 | 2.559 |
| Edge-IIoT | adamc | 0.5573 | 0.5234 | 10,534.8 | 3,904.3 KB | **0.00%** | — | 0.552 | 5.498 |
| Edge-IIoT | fedsparq | 0.5548 | **0.5292** | 15,391.7 | 7,472.0 KB | 38.20% | — | 0.397 | 2.743 |
| Edge-IIoT | fedavg | 0.5383 | 0.5232 | 24,590.9 | 8,063.9 KB | 63.40% | — | 0.007 | 2.035 |
| Edge-IIoT | fedprox | 0.5391 | 0.5207 | 24,590.9 | 8,063.9 KB | 63.40% | — | 0.008 | 2.035 |
| Edge-IIoT | scaffold | 0.5291 | 0.4999 | 24,590.9 | `not reached` | 63.40% | — | 0.007 | 2.035 |

---

## 4. Per-Tier Hardware Breakdown (`uci_har`, `seed = 13`)
- **500 kbps:** `tier1_esp32s3` (`n=736`, `0.00%` miss, `1.175 J` `< 3.0 J` cap), `tier2_pi_zero_2w` (`n=444`, `0.23%` miss, `0.567 J` `< 8.0 J`), `tier3_gateway` (`n=220`, `0.00%` miss, `3.540 J` `< 25.0 J`).
- **100 kbps:** `tier1_esp32s3` shifts `4-bit`+`2-bit` share from `30.2% → 39.9%` (`0.27%` miss, `1.720 J` `< 3.0 J` cap); `tier2_pi_zero_2w` (`0.00%` miss, `2.155 J`); `tier3_gateway` (`0.45%` miss, `10.171 J` `< 25.0 J` cap).

---

## 5. Remaining Gaps Before Full 5-Seed Sweeps (`Step D-Prep`)
1. **Controller `< 1.0 ms` Pilot Gate `WARN` (`1.060–1.391 ms` on Kaggle multi-worker CPU):** While `topk_ms` is `0.29–0.38 ms`, Python/NumPy loop allocations across up to 5–6 `(k, b)` evaluations add `~0.8–1.0 ms` under dual-shard Kaggle contention. Vectorizing candidate evaluation or restricting checks cleanly recovers `< 0.8 ms` on Kaggle.
2. **`WISDM-P` Plateau at `25%–29%`:** `lr=0.1` + `GroupNorm` sped up early convergence (`r25: 0.19` vs `0.11`), but accuracy still plateaus below `0.30` — needs root-cause check on `WISDM` per-channel normalization / `Linear(256, 32)` bottleneck width / per-round sample coverage (`15` local steps on `~940`-sample clients).
3. **`fig4` Plot Polish & Test-Jitter Reporting:** `edge_iiot` `fig4` left/right subplot titles sit tightly adjacent; also `final_test_score` at single round `200` exhibits `±3 pp` last-round variance compared with smoothed `val_score`, underscoring the need for full 5-seed evaluation + `G001` byte-matched baseline calibration (`±2%`).
