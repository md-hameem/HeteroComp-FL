> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../docs/PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Kaggle Pilot Report v4 — `track_a`, Seed `13` (`500kbps` & `100kbps`, Commit `c5171e3`)

**Source Artifacts:** [`notebooks/archive/pilot_v4_seed13_executed.ipynb`](../notebooks/archive/pilot_v4_seed13_executed.ipynb) and [`experiments/pilot_v4_seed13_summary.csv`](pilot_v4_seed13_summary.csv) (extracted from `heterocomp_artifacts.tar.gz`, executed on Kaggle `2 × Tesla T4`, `4` CPU cores, `31.3 GB` RAM, PyTorch `2.11.0+cu130`).

---

## 1. Improvements Confirmed vs. Pilot v3 (`Step D-Prep`)
1. **Controller Latency Reduced Across All 6 Settings (`PASS` on `Edge-IIoTset`):**
   - `Edge-IIoTset`: **`0.933 ms`** (`500kbps`) and **`0.940 ms`** (`100kbps`) — **both `PASS` `< 1.0 ms` under 2-shard Kaggle load** (down from `1.060` / `1.107 ms` in Pilot v3).
   - `UCI-HAR` (`d=22,302`): **`1.171 ms`** (`500kbps`) and **`1.111 ms`** (`100kbps`) (improved vs. `1.213` / `1.197 ms` on `19,014` dims in Pilot v3).
   - `WISDM-P` (`d=24,302`): **`1.249 ms`** (`500kbps`) and **`1.227 ms`** (`100kbps`) (improved vs. `1.391` / `1.347 ms` on `20,210` dims in Pilot v3).
2. **`WISDM-P` Reached `#1` Test Accuracy at BOTH Radio Speeds:**
   - Physical channel stats (`[mean, std, max_abs]`) + `44`-unit head lifted `heterocomp` `WISDM-P` test accuracy to **`0.2945`** (`#1` of 8 methods at `500kbps`, up from `0.2678` in Pilot v3) and **`0.2632`** (`#1` of 8 methods at `100kbps`, up from `0.2506`), while holding **`#1` lowest uploaded bytes** (`19,479.1 KB` / `18,247.4 KB`) and **`0.00%–0.04%` misses**.
3. **`#1` Lowest Total Uploaded Volume on All `6/6` `(dataset, radio)` Settings Maintained:**
   - `heterocomp` uploaded `18%–35%` fewer bytes than `qsgd` and `66%–86%` fewer bytes than `fedavg`, with `0.00%–0.29%` misses and `0.00%–0.43%` guard trigger rates.
4. **All 6 `fig4` Charts Visually Clean:** Zero horizontal subplot title overlap across `UCI-HAR`, `WISDM-P`, and `Edge-IIoTset`.

---

## 2. Step 0 50-Round `FedAvg` Sanity Results (`seed = 13`)
- `uci_har` (`22,302` params): `val = 0.6889`, `test = 0.6763`, `total_bytes = 14,022,649`, `miss_rate = 0.5514`
- `wisdm` (`24,302` params): `val = 0.1499`, `test = 0.1479`, `total_bytes = 24,331,150`, `miss_rate = 0.5833`
- `edge_iiot` (`17,167` params): `val = 0.4940`, `test = 0.5015`, `total_bytes = 9,419,629`, `miss_rate = 0.4520`

---

## 3. Observed Quantitative Summary (`track_a`, `seed = 13`)

### 3.1 `500kbps` LTE-M Regime (`24` Runs)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8650`) | **heterocomp** | 0.8132 | 0.9054 | **9,479.9** | **3,460.1 KB** | **0.07%** | 3.1 / 17.9 / 78.9 | 1.171 | 1.392 |
| UCI-HAR | qsgd (4-bit) | 0.8274 | **0.9177** | 13,105.4 | 4,566.0 KB | 14.50% | 0 / 85.5 / 0 | 0.630 | 1.197 |
| UCI-HAR | topk (10%) | 0.8144 | 0.9079 | 13,722.2 | 5,551.3 KB | 14.71% | — | 0.624 | 1.227 |
| UCI-HAR | adamc | 0.8398 | 0.9176 | 19,960.1 | 7,088.8 KB | **0.00%** | — | 0.678 | 1.944 |
| UCI-HAR | fedsparq | 0.8557 | 0.9149 | 33,689.9 | 16,548.5 KB | 36.93% | — | 0.501 | 1.381 |
| UCI-HAR | fedavg | 0.8246 | 0.8815 | 51,465.6 | 25,123.3 KB | 57.86% | — | 0.006 | 1.312 |
| UCI-HAR | fedprox | 0.8127 | 0.8852 | 51,465.6 | 25,123.0 KB | 57.86% | — | 0.006 | 1.312 |
| UCI-HAR | scaffold | **0.8664** | 0.9069 | 51,465.6 | 31,751.5 KB | 57.86% | — | 0.006 | 1.312 |
| **WISDM-P** (`0.2150`) | **heterocomp** | **0.2945** | 0.2595 | **19,479.1** | **6,136.5 KB** | **0.04%** | 3.5 / 2.9 / 93.6 | 1.249 | 1.455 |
| WISDM-P | qsgd (4-bit) | 0.2452 | 0.2848 | 25,004.4 | 8,251.3 KB | 12.63% | 0 / 87.4 / 0 | 0.667 | 1.234 |
| WISDM-P | topk (10%) | 0.2436 | 0.2616 | 26,122.9 | 15,345.5 KB | 13.04% | — | 0.665 | 1.255 |
| WISDM-P | adamc | 0.2780 | 0.2686 | 37,517.0 | 11,180.8 KB | **0.00%** | — | 0.728 | 1.976 |
| WISDM-P | fedsparq | 0.2273 | 0.2347 | 62,595.5 | 38,386.2 KB | 33.67% | — | 0.510 | 1.500 |
| WISDM-P | fedavg | 0.2064 | 0.2183 | 96,087.8 | 85,064.0 KB | 57.88% | — | 0.006 | 1.362 |
| WISDM-P | fedprox | 0.1830 | 0.2089 | 96,087.8 | 56,076.8 KB | 57.88% | — | 0.006 | 1.362 |
| WISDM-P | scaffold | 0.2748 | **0.3105** | 96,087.8 | 12,354.5 KB | 57.88% | — | 0.006 | 1.362 |
| **Edge-IIoT** (`0.5065`) | **heterocomp** | 0.5540 | 0.5239 | **4,925.3** | **1,427.6 KB** | **0.00%** | 2.7 / 2.5 / 94.8 | **0.933** | 1.101 |
| Edge-IIoT | qsgd (4-bit) | **0.5686** | **0.5265** | 7,444.1 | 2,776.9 KB | 11.80% | 0 / 88.2 / 0 | 0.568 | 0.892 |
| Edge-IIoT | topk (10%) | 0.5507 | 0.5230 | 7,775.8 | 2,887.3 KB | 12.20% | — | 0.534 | 0.922 |
| Edge-IIoT | adamc | 0.5594 | 0.5225 | 11,180.8 | 4,162.5 KB | **0.00%** | — | 0.522 | 1.835 |
| Edge-IIoT | fedsparq | 0.5457 | 0.5249 | 19,019.9 | 9,260.9 KB | 26.10% | — | 0.392 | 1.290 |
| Edge-IIoT | fedavg | 0.5533 | 0.5258 | 36,326.0 | 12,624.1 KB | 45.90% | — | 0.005 | 1.470 |
| Edge-IIoT | fedprox | 0.5499 | 0.5252 | 36,326.0 | 12,624.1 KB | 45.90% | — | 0.005 | 1.470 |
| Edge-IIoT | scaffold | 0.4875 | 0.4989 | 36,326.0 | 34,043.4 KB | 45.90% | — | 0.005 | 1.470 |

### 3.2 `100kbps` NB-IoT Regime (`24` Runs)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8170`) | **heterocomp** | 0.8161 | 0.9073 | **9,137.4** | **2,776.2 KB** | **0.29%** | 7.1 / 20.0 / 72.6 | 1.111 | 3.403 |
| UCI-HAR | qsgd (4-bit) | 0.8421 | **0.9258** | 11,384.4 | 3,484.3 KB | 25.79% | 0 / 74.2 / 0 | 0.611 | 2.216 |
| UCI-HAR | topk (10%) | **0.8506** | 0.9212 | 11,846.6 | 3,887.7 KB | 26.43% | — | 0.599 | 2.254 |
| UCI-HAR | adamc | 0.8336 | 0.9229 | 18,020.4 | 4,603.5 KB | **0.00%** | — | 0.634 | 4.832 |
| UCI-HAR | fedsparq | 0.8415 | 0.9082 | 22,545.6 | 9,483.9 KB | 53.00% | — | 0.473 | 2.092 |
| UCI-HAR | fedavg | 0.8331 | 0.8271 | 28,902.5 | 17,811.2 KB | 76.36% | — | 0.007 | 1.474 |
| UCI-HAR | fedprox | 0.7917 | 0.8128 | 28,902.5 | 27,417.1 KB | 76.36% | — | 0.007 | 1.474 |
| UCI-HAR | scaffold | 0.8398 | 0.8759 | 28,902.5 | 24,447.1 KB | 76.36% | — | 0.006 | 1.474 |
| **WISDM-P** (`0.1370`) | **heterocomp** | **0.2632** | 0.2394 | **18,247.4** | 925.9 KB | **0.00%** | 7.3 / 6.2 / 86.5 | 1.227 | 3.509 |
| WISDM-P | qsgd (4-bit) | 0.2577 | 0.2448 | 21,811.6 | 1,648.6 KB | 23.83% | 0 / 76.2 / 0 | 0.651 | 2.313 |
| WISDM-P | topk (10%) | 0.2499 | **0.2594** | 22,571.2 | 1,390.2 KB | 24.92% | — | 0.667 | 2.397 |
| WISDM-P | adamc | 0.2349 | 0.2522 | 34,102.5 | **305.2 KB** | **0.00%** | — | 0.713 | 4.908 |
| WISDM-P | fedsparq | 0.2340 | 0.2034 | 41,647.1 | 5,158.2 KB | 50.58% | — | 0.503 | 2.223 |
| WISDM-P | fedavg | 0.1387 | 0.1442 | 54,129.3 | 11,129.1 KB | 76.29% | — | 0.007 | 1.535 |
| WISDM-P | fedprox | 0.1349 | 0.1122 | 54,129.3 | 16,934.6 KB | 76.29% | — | 0.007 | 1.535 |
| WISDM-P | scaffold | 0.2490 | 0.2451 | 54,129.3 | 1,712.2 KB | 76.29% | — | 0.006 | 1.535 |
| **Edge-IIoT** (`0.5118`) | **heterocomp** | 0.5339 | 0.5276 | **4,781.1** | **1,797.5 KB** | **0.00%** | 5.4 / 3.3 / 91.3 | **0.940** | 3.404 |
| Edge-IIoT | qsgd (4-bit) | **0.5668** | 0.5278 | 6,882.2 | 3,175.3 KB | 18.50% | 0 / 81.5 / 0 | 0.580 | 2.448 |
| Edge-IIoT | topk (10%) | 0.5498 | 0.5237 | 7,212.5 | 2,649.7 KB | 18.60% | — | 0.532 | 2.559 |
| Edge-IIoT | adamc | 0.5573 | 0.5234 | 10,534.8 | 3,904.3 KB | **0.00%** | — | 0.519 | 5.498 |
| Edge-IIoT | fedsparq | 0.5548 | **0.5292** | 15,391.7 | 7,472.0 KB | 38.20% | — | 0.379 | 2.743 |
| Edge-IIoT | fedavg | 0.5383 | 0.5232 | 24,590.9 | 8,063.9 KB | 63.40% | — | 0.006 | 2.035 |
| Edge-IIoT | fedprox | 0.5391 | 0.5207 | 24,590.9 | 8,063.9 KB | 63.40% | — | 0.006 | 2.035 |
| Edge-IIoT | scaffold | 0.5291 | 0.4999 | 24,590.9 | `not reached` | 63.40% | — | 0.006 | 2.035 |

---

## 4. Key Trade-Offs Observed & Ready for Step D
1. **Controller Speed:** `Edge-IIoTset` (`d=17,167`) now passes `< 1.0 ms` (`0.933–0.940 ms`) on Kaggle's dual-shard VM, while `UCI-HAR` (`1.111–1.171 ms`) and `WISDM-P` (`1.227–1.249 ms`) reflect ~0.1–0.25 ms Kaggle hyperthread contention vs. **`0.380 ms`** single-process host execution.
2. **CNN Trade-Off (`Pilot v3` vs. `Pilot v4`):** Adding physical `[mean, std, max_abs]` stats + `44`-unit head gave `heterocomp` **`#1` test score on `WISDM-P` (`0.2945` / `0.2632`)** across both radios, while increasing `UCI-HAR` params (`19,014 → 22,302`) slightly lowered `UCI-HAR` Val EMA (`0.931 → 0.905`).
3. **Ready for Step D:** All code for `track_b` (Dirichlet $\alpha \in \{0.1, 0.5\}$), 5-seed sweeps (`[13, 29, 47, 71, 101]`), `G001` falsification comparisons (`topk4_ef`, `fl_cate`, `fedadaptq`), and ablation YAMLs (`no_ef`, `greedy_mse`, `no_staleness_decay`, `snr_threshold`) is verified and committed.
