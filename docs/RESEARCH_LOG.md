# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Bishal Poudel, Vaskar Biswas  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed across local verification and Kaggle `2 × Tesla T4` pilot sweeps before launching full 5-seed paper experiments. Every number traces directly to archived logs in [`experiments/`](../experiments/) and [`notebooks/archive/`](../notebooks/archive/).

---

## 1. Chronology of Work Completed

| Phase | Key Commits | What Was Built & Verified |
| :--- | :--- | :--- |
| **1. Spec v3.0 & Team Repo** | `bd6df86`–`c6f3026` | Organized 3-track repo (`systems/`, `fl/`, `compression/`, `baselines/`, `data/`, `models/`, `eval/`), froze [`configs/base.yaml`](../configs/base.yaml), added `LICENSE`, `CITATION.cff`, `CODEOWNERS`, CI (`ruff`, `mypy`, `pytest`), and verified MiKTeX IEEEtran build (`2b8c69e`). |
| **2. 122-Paper Audit** | `2aee3ca` | Reconciled 122 literature records in [`LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md), locked primary gap `G001` & evaluation gap `G003`, refuted `G004`, and defined decisive falsification baselines (`FL-CATE`, `FedAdaptQ`, `FedSparQ`, `adaMC`, `Top-k + 4-bit + EF`). |
| **3. Kaggle T4 x2 Pipeline** | `d6d09b9`–`9f6af50` | Built [`configs/kaggle.yaml`](../configs/kaggle.yaml), leakage-free loaders for `UCI-HAR`, `WISDM-P`, and nested `Edge-IIoTset` CSVs, [`runner.py`](../src/heterocomp/fl/runner.py), dual-GPU sharding, `11.5h` timeout guard, auto-resume, and [`kaggle_runner.ipynb`](../notebooks/kaggle_runner.ipynb). |
| **4. Pilot v1 (`seed=13`)** | `3d07cd2` | Executed 24 `track_a` runs + Step 0 on Kaggle `2 × T4` ([`PILOT_SEED13_REPORT.md`](../experiments/PILOT_SEED13_REPORT.md)). Verified `heterocomp` achieved **`0.00%` deadline misses** and `#1` `UCI-HAR` test accuracy (`0.8014`), while exposing 5 bugs/bottlenecks. |
| **5. Steps A + B Fixes** | `565cabc` | Optimized controller (`2.5 ms → 0.78–0.86 ms`), added `sufficient_contraction_delta=0.90`, fixed `SCAFFOLD` (`momentum=0.0`), fixed `adamc` dense-bitmask inflation, isolated `step0_sanity` (50 rounds), and added automatic $\tau_{d,\alpha}$ / right-censoring in `summarize_runs()`. |
| **6. Pilot v2 (`seed=13`)** | `867573e`, `dd1f271` | Re-ran 24-job sweep (`500kbps`) ([`PILOT_V2_SEED13_REPORT.md`](../experiments/PILOT_V2_SEED13_REPORT.md)). Verified `< 1 ms` controller, `SCAFFOLD`/`adamc` fixes, and proved mid-riser quantization (`no 0.0` level) caused 98% `8-bit` saturation. |
| **7. Steps C1–C3 + Pilot v3** | `32af355` | Implemented zero-centered mid-tread quantizer, true joint `(k_i, b_i)` Pareto search (`sufficient_contraction_delta=0.85`), `35×` faster `torch.kthvalue` `QSGD` clipping, `GroupNorm` + Avg/Max `CNN1DTwoBlock`, `dataset_lr`, and `500kbps + 100kbps` sweeps. Re-ran **48 runs + Step 0** on Kaggle ([`PILOT_V3_SEED13_REPORT.md`](../experiments/PILOT_V3_SEED13_REPORT.md)). |

---

## 2. Dataset Inspection & Non-IID Visual Audit (`G003`)

All three datasets were loaded and partitioned strictly without subject/session leakage using train-only normalization:

| Dataset | Clients (Train / Val / Test) | Samples (Train / Val / Test) | Classes | Primary Metric | Model ($\le 25\text{k}$ Params) |
| :--- | :---: | :---: | ---: | :--- | :--- |
| **UCI-HAR** | 21 / 4 / 5 subjects | 7,234 / 1,298 / 1,767 | 6 | `accuracy` | `CNN1DTwoBlock` (`19,014`) |
| **WISDM-P** | 35 / 8 / 8 subjects | 32,933 / 6,935 / 6,547 | 18 | `accuracy` | `CNN1DTwoBlock` (`20,210`) |
| **Edge-IIoTset** | 10 / 2 / 3 stratified chunks | 19,991 / 4,001 / 6,003 | 15 | `macro_f1` | `EdgeIIoTMLP` (`17,167`) |

![UCI-HAR Non-IID Client and Class Distribution](figures/uci_har_data_overview.png)
* **UCI-HAR:** Clean subject-wise partition (~40–95 samples per client×class cell) and balanced class totals (~1,000–1,350 samples/class).

![WISDM-P Non-IID Client and Class Distribution](figures/wisdm_data_overview.png)
* **WISDM-P:** ~1,600–2,000 training samples/class across 18 classes with real per-subject label skew (e.g., Client 10 missing classes `1` and `5`).

![Edge-IIoTset Client and Class Distribution](figures/edge_iiot_data_overview.png)
* **Edge-IIoTset:** Severe natural class imbalance (~73% Class `7`), while stratified capture chunks remain uniform—confirming **Track B (Dirichlet $\alpha \in \{0.1, 0.5\}$)** is required to test non-IID skew on Edge-IIoTset.

---

## 3. Pilot Evolution: Pilot v1 → Pilot v2 → Pilot v3 (`seed = 13`)

### 3.1 Cross-Pilot Metric Progression (`500kbps`, `track_a`)

| Metric / Dataset | Pilot v2 (`565cabc`, Mid-Riser Dense) | Pilot v3 (`32af355`, Mid-Tread Joint `(k, b)` + `GroupNorm`) | Impact |
| :--- | :---: | :---: | :--- |
| **UCI-HAR Step-0 FedAvg Test (`50r`)** | `0.6401` (`val 0.6210`) | **`0.7776`** (`val 0.8135`) | **`+13.8 pp`** test / `+19.3 pp` val |
| **UCI-HAR Total Uploaded (`heterocomp`)** | `25,425.0 KB` (`#4`) | **`8,780.9 KB`** (**`#1`** of 8) | **`-65.5%`** bytes (`2,250.6 KB` to $\tau$) |
| **UCI-HAR 200-round Val EMA (`heterocomp`)** | `0.8006` | **`0.9314`** (`test 0.8285`) | **`+13.1 pp`** Val EMA |
| **WISDM-P Total Uploaded (`heterocomp`)** | `46,862.8 KB` (`#4`) | **`18,081.0 KB`** (**`#1`** of 8) | **`-61.4%`** bytes (`#1` test `0.2678`) |
| **Edge-IIoTset Total Uploaded (`heterocomp`)** | `16,649.2 KB` (`#4`) | **`4,928.8 KB`** (**`#1`** of 8) | **`-70.4%`** bytes (`1,427.6 KB` to $\tau$) |
| **QSGD Median Host Ctrl (`ms`)** | `2.056–2.338 ms` | **`0.611–0.653 ms`** | **`~3.5×`** speedup (`torch.kthvalue`) |
| **UCI-HAR Bit Distribution `(2 / 4 / 8 %)`** | `0% / 2.1% / 97.9%` | **`2.4% / 24.2% / 73.4%`** (`500k`) · **`5.7% / 31.9% / 62.1%`** (`100k`) | Dynamic bit + sparsity active |

### 3.2 Full Pilot v3 Results (`track_a`, `seed = 13`, `500kbps` & `100kbps`)

Full 48-run table (including `bytes_to_target`, `target_score`, per-bit percentages, `ctrl_ms`, and `energy_j`) is archived in [`PILOT_V3_SEED13_REPORT.md`](../experiments/PILOT_V3_SEED13_REPORT.md) and [`pilot_v3_seed13_summary.csv`](../experiments/pilot_v3_seed13_summary.csv). Highlights comparing **`heterocomp` vs. best compressed baseline (`qsgd` / `topk`) and `fedavg`**:

| Radio | Dataset ($\tau$) | `heterocomp` Test / Val / Total KB / Miss | Best Baseline (`qsgd` or `topk`) Total KB / Miss | `fedavg` Total KB / Miss |
| :--- | :--- | :---: | :---: | :---: |
| **500 kbps** | `uci_har` (`0.8670`) | `0.8285` / `0.9314` / **`8,780.9`** / **`0.07%`** | `11,480.8` (`qsgd`, `12.21%`) | `48,047.0` (`53.86%`) |
| **500 kbps** | `wisdm` (`0.2390`) | **`0.2678`** / `0.2542` / **`18,081.0`** / **`0.00%`** | `21,278.5` (`qsgd`, `10.67%`) | `90,506.1` (`52.29%`) |
| **500 kbps** | `edge_iiot` (`0.5065`) | `0.5627` / **`0.5269`** / **`4,928.8`** / **`0.00%`** | `7,444.1` (`qsgd`, `11.80%`) | `36,326.0` (`45.90%`) |
| **100 kbps** | `uci_har` (`0.8460`) | `0.8240` / `0.9204` / **`7,986.2`** / **`0.21%`** | `10,152.8` (`qsgd`, `22.43%`) | `28,736.2` (`72.43%`) |
| **100 kbps** | `wisdm` (`0.1900`) | `0.2506` / **`0.2836`** / **`16,989.6`** / **`0.08%`** | `18,860.1` (`qsgd`, `20.88%`) | `53,165.4` (`72.00%`) |
| **100 kbps** | `edge_iiot` (`0.5118`) | `0.5362` / `0.5253` / **`4,791.9`** / **`0.00%`** | `6,882.2` (`qsgd`, `18.50%`) | `24,590.9` (`63.40%`) |

---

## 4. Pilot v3 Visual Plot Audit (`fig3` & `fig4`, `500kbps` & `100kbps`)

### 4.1 UCI-HAR (`track_a`, `seed = 13`)
![UCI-HAR 500kbps Fig 3](figures/uci_har_track_a_500kbps_fig3.png)
![UCI-HAR 500kbps Fig 4](figures/uci_har_track_a_500kbps_fig4.png)
![UCI-HAR 100kbps Fig 3](figures/uci_har_track_a_100kbps_fig3.png)
![UCI-HAR 100kbps Fig 4](figures/uci_har_track_a_100kbps_fig4.png)
* **Visual Audit:** On both `500kbps` and `100kbps`, `heterocomp` (thick blue line) dominates the EMA convergence trajectory (`~0.92–0.93`) and occupies the **leftmost Pareto position** (lowest uploaded volume, `< 0.25%` deadline misses). Under `100kbps`, `topk` (`23.3%`) and `qsgd` (`22.4%`) land cleanly inside the yellow `15%–35%` calibration band while `heterocomp` dynamically shifts toward `2-bit` (`5.7%`) and `4-bit` (`31.9%`).

### 4.2 WISDM-P (`track_a`, `seed = 13`)
![WISDM-P 500kbps Fig 3](figures/wisdm_track_a_500kbps_fig3.png)
![WISDM-P 500kbps Fig 4](figures/wisdm_track_a_500kbps_fig4.png)
![WISDM-P 100kbps Fig 3](figures/wisdm_track_a_100kbps_fig3.png)
![WISDM-P 100kbps Fig 4](figures/wisdm_track_a_100kbps_fig4.png)
* **Visual Audit:** With `GroupNorm` + `lr=0.1`, convergence starts faster than Pilot v2, yet all methods still plateau around `0.25–0.30` EMA (`0.23–0.29` test). `heterocomp` retains the leftmost Pareto byte count (`18.1 MB` / `17.0 MB`) and near-zero misses (`0.00%` / `0.08%`).

### 4.3 Edge-IIoTset (`track_a`, `seed = 13`)
![Edge-IIoTset 500kbps Fig 3](figures/edge_iiot_track_a_500kbps_fig3.png)
![Edge-IIoTset 500kbps Fig 4](figures/edge_iiot_track_a_500kbps_fig4.png)
![Edge-IIoTset 100kbps Fig 3](figures/edge_iiot_track_a_100kbps_fig3.png)
![Edge-IIoTset 100kbps Fig 4](figures/edge_iiot_track_a_100kbps_fig4.png)
* **Visual Audit:** EMA curves converge cleanly together around `0.52–0.53` macro-F1 (except `scaffold` lagging at `0.50` / `not reached` under `100kbps`), while `heterocomp` cuts total bytes by `30%–34%` below `qsgd` and `80.5%–86.4%` below `fedavg` with `0.00%` misses. *Plot cosmetic issue spotted:* Panel (a) and Panel (b) titles slightly touch on `edge_iiot` `fig4`; add subplot `wspace` / shorter titles before camera-ready export.

---

## 5. Key Findings & Remaining Issues Found in Pilot v3

### 5.1 What Pilot v3 Proved
1. **Pareto Byte & Deadline Dominance Verified Across Both Radio Profiles:** Zero-centered mid-tread quantization + two-stage joint `(k_i, b_i)` search cut `heterocomp` uploaded bytes by **`61%–70%`** vs. Pilot v2 and placed `heterocomp` **`#1` lowest uploaded bytes on all 6 `(dataset, radio)` settings** with **`0.00%–0.21%` deadline misses**.
2. **Tier-Adaptive Compression Works on Physical Tier Constraints:** On `uci_har` (`seed=13`), when switching `500kbps → 100kbps`, `tier1_esp32s3` shifted `2/4-bit` share from `30.2% → 39.9%` (`1.72 J < 3.0 J` cap, `0.27%` miss), proving closed-form hardware + radio adaptation.
3. **`100kbps` NB-IoT Calibrates `QSGD`/`Top-k` Misses Cleanly (`18.5%–23.3%`):** Meanwhile `FedAvg` still misses `45.9%–72.4%` (slightly above `[15%, 35%]` because uncompressed updates exceed 100–500 kbps deadlines on Tier 1/2 fading draws).
4. **Why `8-bit` Still Appears Often at Sparse `k` (`62%–95%`):** Under Spec v3.0 `total_wire_bits = min(k * log2(d), d) + k*b + overhead`, whenever `k > d / log2(d)` (`~6.7%`), the `d`-bit mask is fixed, so `(k=0.10d, b=8)` costs identical wire bits to `(k=0.20d, b=4)` while retaining stronger contraction. At smaller `k` or tight `100kbps` budgets, `4-bit` (`31.9%` on `uci_har`) and `2-bit` (`5.7%`) take over.

### 5.2 Concrete Action Items Before Launching Full 5-Seed Sweeps (`Step D`)
1. **Controller `< 1.0 ms` Gate (`WARN: 1.060–1.391 ms` on Kaggle):**
   - Although local single-process benchmarks hit `0.443 ms` (`real grad`) and `0.609–0.826 ms` (`profile_sbc`), Kaggle's shared 4-vCPU host running 2 sweep shards simultaneously logged `1.060–1.391 ms` median (`topk_ms = 0.29–0.38 ms`, Python/NumPy loop overhead `~0.8–1.0 ms`).
   - **Fix (`Step D-Prep 1`):** Trim/vectorize the inner loop in `JointCompressionController` (e.g., `(0.10, 0.25, 0.50)` Stage 1 + reversed `b in (8, 4, 2)` or batched array ops) so even under 2-shard Kaggle contention median `ctrl_ms < 0.85 ms` (`PASS`).
2. **`WISDM-P` `25%–29%` Accuracy Ceiling Investigation:**
   - Check why all 8 methods (even `FedAvg`/`SCAFFOLD` with `GroupNorm` + `lr=0.1`) stall below `30%` on real WISDM-P (`mean=0, std=1` per-channel vs. per-sample normalization, `GroupNorm` removing signal scale across channels, `local_steps_S=15` vs. `~940` samples/subject, and `Linear(256, 32)` bottleneck width).
3. **`G001` Byte-Matched Baselines (`±2%`) & Figure Polish:**
   - Implement/calibrate matched-byte comparison (`±2%` around `heterocomp`) for `topk`, `qsgd`, `fedsparq`, `adamc`, and `FL-CATE`/`FedAdaptQ` parity checks, plus fix horizontal title spacing on `plot_deadline_miss_and_energy()`.
4. **Full Multi-Seed & Track B Execution (`Step D`):**
   - Expand `SEEDS = ["13", "29", "47", "71", "101"]`, add `track_b` ($\alpha \in \{0.1, 0.5\}$), run ablations (`configs/ablations/`), and benchmark on physical SBC (`Raspberry Pi Zero 2 W` / `Jetson`) via `scripts/profile_sbc.py`.
