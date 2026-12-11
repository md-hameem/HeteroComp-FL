# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Bishal Poudel, Vaskar Biswas  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed on Kaggle `2 × Tesla T4` before launching full 5-seed paper sweeps. Every number in this log traces directly to archived logs in `experiments/` and `notebooks/archive/`.

---

## 1. Chronology of Work Completed

| Phase | Key Commits | What Was Built & Verified |
| :--- | :--- | :--- |
| **1. Spec v3.0 & Team Repo** | `bd6df86`–`c6f3026` | Organized 3-track repo (`systems/`, `fl/`, `compression/`, `baselines/`, `data/`, `models/`, `eval/`), froze [`configs/base.yaml`](../configs/base.yaml), added `LICENSE`, `CITATION.cff`, `CODEOWNERS`, CI (`ruff`, `mypy`, `pytest`), and verified MiKTeX IEEEtran build (`2b8c69e`). |
| **2. 122-Paper Audit** | `2aee3ca` | Reconciled 122 literature records in [`LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md), locked primary gap `G001` & evaluation gap `G003`, refuted `G004`, and defined decisive falsification baselines (`FL-CATE`, `FedAdaptQ`, `FedSparQ`, `adaMC`, `Top-k + 4-bit + EF`). |
| **3. Kaggle T4 x2 Pipeline** | `d6d09b9`–`9f6af50` | Built [`configs/kaggle.yaml`](../configs/kaggle.yaml), leakage-free loaders for `UCI-HAR`, `WISDM-P`, and nested `Edge-IIoTset` CSVs, [`runner.py`](../src/heterocomp/fl/runner.py), dual-GPU sharding, `11.5h` timeout guard, auto-resume, and [`kaggle_runner.ipynb`](../notebooks/kaggle_runner.ipynb). |
| **4. Pilot v1 (`seed=13`)** | `3d07cd2` | Executed 24 `track_a` runs + Step 0 on Kaggle `2 × T4` ([`PILOT_SEED13_REPORT.md`](../experiments/PILOT_SEED13_REPORT.md)). Verified `heterocomp` achieved **`0.00%` deadline misses** and `#1` `UCI-HAR` accuracy (`0.8014`), while surfacing 5 bugs/bottlenecks. |
| **5. Steps A + B Fixes** | `565cabc` | Optimized controller to `< 1.0 ms` (`O(d)` `np.argpartition` + `O(1)` sorted clipping + algebraic MSE), added `sufficient_contraction_delta=0.90`, fixed `SCAFFOLD` (`momentum=0.0`), fixed `adamc` dense-bitmask inflation, isolated `step0_sanity` (50 rounds), and added automatic $\tau_{d,\alpha}$ / right-censoring in `summarize_runs()`. |
| **6. Pilot v2 (`seed=13`)** | `867573e` | Re-ran clean 24-job sweep + 50-round Step 0 on Kaggle `2 × T4` ([`PILOT_V2_SEED13_REPORT.md`](../experiments/PILOT_V2_SEED13_REPORT.md)). Verified `< 1 ms` controller (`0.78–0.86 ms`), `SCAFFOLD`/`adamc` fixes, and uncovered the mid-riser quantization root cause behind 98% `8-bit` selection. |

---

## 2. Dataset Inspection & Non-IID Visual Audit (`G003`)

All three datasets were loaded and partitioned strictly without subject/session leakage using train-only normalization:

| Dataset | Clients (Train / Val / Test) | Samples (Train / Val / Test) | Classes | Primary Metric | Model ($\le 25\text{k}$ Params) |
| :--- | :---: | :---: | ---: | :--- | :--- |
| **UCI-HAR** | 21 / 4 / 5 subjects | 7,234 / 1,298 / 1,767 | 6 | `accuracy` | `CNN1DTwoBlock` (`18,918`) |
| **WISDM-P** | 35 / 8 / 8 subjects | 32,933 / 6,935 / 6,547 | 18 | `accuracy` | `CNN1DTwoBlock` (`20,114`) |
| **Edge-IIoTset** | 10 / 2 / 3 stratified chunks | 19,991 / 4,001 / 6,003 | 15 | `macro_f1` | `EdgeIIoTMLP` (`17,167`) |

### Visual Data Overviews (Kaggle Cell 4 Outputs)

![UCI-HAR Non-IID Client and Class Distribution](figures/uci_har_data_overview.png)
* **UCI-HAR Observation:** Clean subject-wise partition (~40–95 samples per client×class cell) and balanced class totals (~1,000–1,350 samples/class).

![WISDM-P Non-IID Client and Class Distribution](figures/wisdm_data_overview.png)
* **WISDM-P Observation:** Globally balanced (~1,600–2,000 samples/class across 18 classes) with real natural per-subject label skew (e.g., Client 10 missing classes `1` and `5`).

![Edge-IIoTset Client and Class Distribution](figures/edge_iiot_data_overview.png)
* **Edge-IIoTset Observation:** Severe natural class imbalance—Class `7` (`Normal`) accounts for ~14,500 training rows (~73%), while minority attack classes (`5`, `6`) have very small counts. Stratified chunking leaves all 10 Track A chunks nearly uniform, confirming **Track B (Dirichlet $\alpha \in \{0.1, 0.5\}$)** is required to stress non-IID Edge-IIoTset.

---

## 3. Pilot v1 vs. Pilot v2 Quantitative Comparison (`track_a`, `seed=13`, `500kbps`)

### 3.1 Step 0 50-Round Sanity Checks (Pilot v2)
- `uci_har` (`FedAvg`, 50 rounds): `val=0.6210`, `test=0.6401`, `miss_rate=0.511`
- `wisdm` (`FedAvg`, 50 rounds): `val=0.1820`, `test=0.1951`, `miss_rate=0.535`
- `edge_iiot` (`FedAvg`, 50 rounds): `val=0.4940`, `test=0.5015`, `miss_rate=0.452`

### 3.2 Pilot v2 Full Results (`200` Rounds, `track_a`, `seed=13`, `500kbps`)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Ctrl (ms) | Mean Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.7560`) | **heterocomp** | **0.7929** | **0.8006** | 25,425.0 | 20,899.5 KB | **0.00%** | 0.815 | 2.169 |
| UCI-HAR | qsgd (4-bit) | 0.7816 | 0.7954 | 11,423.2 | **9,406.1 KB** | 12.21% | 2.246 | 1.177 |
| UCI-HAR | fedsparq | 0.7810 | 0.7886 | 32,443.8 | 27,593.8 KB | 36.07% | 0.420 | 1.398 |
| UCI-HAR | fedavg | 0.7793 | 0.7774 | 47,878.6 | 45,954.6 KB | 53.79% | 0.006 | 1.320 |
| UCI-HAR | adamc | 0.7748 | 0.7936 | 17,189.8 | 14,400.2 KB | **0.00%** | 0.539 | 1.820 |
| UCI-HAR | fedprox | 0.7736 | 0.7612 | 47,878.6 | `not reached` | 53.79% | 0.006 | 1.320 |
| UCI-HAR | topk (10%) | 0.7736 | 0.7831 | 11,919.4 | 9,978.2 KB | 12.71% | 0.565 | 1.188 |
| UCI-HAR | scaffold | 0.7193 | 0.6967 | 47,878.6 | `not reached` | 53.79% | 0.006 | 1.320 |
| **WISDM-P** (`0.2460`) | qsgd (4-bit) | **0.2681** | 0.2554 | 21,178.0 | **9,937.1 KB** | 10.67% | 2.338 | 1.176 |
| WISDM-P | topk (10%) | 0.2650 | 0.2503 | 22,084.6 | 12,110.4 KB | 11.25% | 0.603 | 1.185 |
| WISDM-P | adamc | 0.2613 | 0.2674 | 31,574.5 | 17,140.4 KB | **0.00%** | 0.656 | 1.834 |
| WISDM-P | **heterocomp** | 0.2494 | **0.2735** | 46,862.8 | 22,221.6 KB | **0.00%** | 0.858 | 2.181 |
| WISDM-P | fedsparq | 0.2403 | 0.2431 | 59,631.7 | 42,075.4 KB | 32.63% | 0.484 | 1.467 |
| WISDM-P | fedprox | 0.2338 | 0.2497 | 90,312.4 | 62,701.3 KB | 52.17% | 0.006 | 1.394 |
| WISDM-P | fedavg | 0.2216 | 0.2489 | 90,312.4 | 58,924.8 KB | 52.17% | 0.006 | 1.394 |
| WISDM-P | scaffold | 0.2175 | 0.2513 | 90,312.4 | 63,094.7 KB | 52.17% | 0.006 | 1.394 |
| **Edge-IIoTset** (`0.5065`) | qsgd (4-bit) | **0.5680** | 0.5259 | 7,444.1 | **2,776.9 KB** | 11.80% | 2.056 | 0.892 |
| Edge-IIoTset | **heterocomp** | 0.5654 | **0.5286** | 16,649.2 | 6,177.0 KB | **0.00%** | 0.779 | 2.276 |
| Edge-IIoTset | adamc | 0.5594 | 0.5225 | 11,180.8 | 4,162.5 KB | **0.00%** | 0.542 | 1.835 |
| Edge-IIoTset | fedavg | 0.5533 | 0.5258 | 36,326.0 | 12,624.1 KB | 45.90% | 0.005 | 1.470 |
| Edge-IIoTset | topk (10%) | 0.5507 | 0.5230 | 7,775.8 | 2,887.3 KB | 12.20% | 0.543 | 0.922 |
| Edge-IIoTset | fedprox | 0.5499 | 0.5252 | 36,326.0 | 12,624.1 KB | 45.90% | 0.005 | 1.470 |
| Edge-IIoTset | fedsparq | 0.5457 | 0.5249 | 19,019.9 | 9,260.9 KB | 26.10% | 0.397 | 1.290 |
| Edge-IIoTset | scaffold | 0.4875 | 0.4989 | 36,326.0 | 34,043.4 KB | 45.90% | 0.005 | 1.470 |

---

## 4. Visual Results & Plot Audit (`fig3` & `fig4`)

### 4.1 UCI-HAR (`track_a`, `seed=13`)
![UCI-HAR Convergence and Uploaded Volume](figures/uci_har_track_a_fig3.png)
![UCI-HAR Deadline Miss Rate and Bit-Width Selection](figures/uci_har_track_a_fig4.png)

### 4.2 WISDM-P (`track_a`, `seed=13`)
![WISDM-P Convergence and Uploaded Volume](figures/wisdm_track_a_fig3.png)
![WISDM-P Deadline Miss Rate and Bit-Width Selection](figures/wisdm_track_a_fig4.png)

### 4.3 Edge-IIoTset (`track_a`, `seed=13`)
![Edge-IIoTset Convergence and Uploaded Volume](figures/edge_iiot_track_a_fig3.png)
![Edge-IIoTset Deadline Miss Rate and Bit-Width Selection](figures/edge_iiot_track_a_fig4.png)

---

## 5. Key Scientific & Engineering Findings

### 5.1 What Pilot v2 Proved
1. **Controller Speed `< 1.0 ms` Achieved:** Switching `JointCompressionController` to $O(d)$ `np.argpartition` + $O(1)$ percentile indexing cut controller latency from **`2.46–2.59 ms`** (Pilot v1) down to **`0.779–0.858 ms`** on Kaggle (and **`0.425–0.575 ms`** locally).
2. **`0.00%` Deadline Misses Across All Datasets:** `heterocomp` never missed a deadline (`0.00%` across `4,800` client-round decisions) while `FedAvg`/`FedProx`/`SCAFFOLD` missed `45.9%–53.8%` and `FedSparQ` missed `26.1%–36.1%`.
3. **`SCAFFOLD` & `adamc` Bugs Resolved:** Removing momentum from `SCAFFOLD` eliminated divergence (`0.159 → 0.719` on `uci_har`), and removing `adamc`'s dense 33-bit bitmask cut its uploaded volume by `63%–69%`.

### 5.2 Critical Bottlenecks Still Blocking 5-Seed Paper Sweeps
1. **Mid-Riser Quantization Bug Caused `98%` `8-bit` Saturation (Empirical Proof!):**
   - In Pilot v2, `heterocomp` selected `8-bit` (`1370/1400`, `2362/2400`, `978/1000`) and `2-bit` **0 times**, using ~`2×` more bytes than `qsgd` (`25.4 MB` vs `11.4 MB` on `uci_har`).
   - Testing directly on a real `CNN1DTwoBlock` gradient revealed why: symmetric `(2^b - 1)` mid-riser levels (`{-A, -A/3, +A/3, +A}` for `2-bit`) **omit `0.0`**, adding $\pm A/3$ noise to every near-zero weight and blowing up `2-bit` MSE to **`10.131 × ||r||^2`** (`contraction = -9.13`) and `4-bit` MSE to **`0.369 × ||r||^2`** (`contraction = 0.631 < 0.90`).
   - Replacing mid-riser levels with **zero-centered mid-tread quantization** (`half_levels = 2^(b-1) - 1`, exact `0.0` level) on the identical gradient drops `2-bit` MSE **`16.5×`** to **`0.613`** (`+0.387` contraction) and `4-bit` MSE **`2.8×`** to **`0.130`** (`0.870` contraction), unlocking genuine `4-bit`/`2-bit` efficiency at `sufficient_contraction_delta = 0.85`.
2. **`WISDM-P` Under-Converged (`22%–27%`):** Validation EMA rises almost linearly through round 200 without plateauing; `CNN1DTwoBlock` lacks `GroupNorm` and needs LR tuning (`[0.05, 0.1]`).
3. **`QSGD` Host Latency (`2.06–2.34 ms`):** `qsgd` still calls `torch.quantile` in `runner.py` instead of $O(1)$/`np.partition`.
4. **Tight NB-IoT Regime (`100kbps`) Untested Yet:** At `500kbps`, `b_max` fits dense updates; testing `100kbps` is required to exercise dynamic `(k_i, b_i)` sparsity + bit-width adaptation and verify `15%–35%` `FedAvg` miss calibration.

---

## 6. Next-Step Roadmap
1. **Step C1:** Implement zero-centered mid-tread quantization + `sufficient_contraction_delta = 0.85` + fast `qsgd` clipping.
2. **Step C2:** Add `GroupNorm` to `CNN1DTwoBlock` ($\le 25\text{k}$ params) and tune `lr` for `WISDM-P`.
3. **Step C3:** Re-run Pilot v3 on Kaggle (`seed=13`, both `500kbps` and `100kbps`) to verify `2/4/8-bit` selection, byte parity vs. `QSGD`/`adamc`, and `WISDM-P` convergence.
4. **Step D:** Execute full **5-seed (`[13, 29, 47, 71, 101]`)** `Track A` + `Track B` sweeps, `G001`/`G002` ablations, and physical Raspberry Pi Zero 2 W / Jetson profiling (`scripts/profile_sbc.py`).
