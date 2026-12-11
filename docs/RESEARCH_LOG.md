# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Bishal Poudel, Vaskar Biswas  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed across local verification and Kaggle `2 × Tesla T4` pilot sweeps ahead of full 5-seed paper runs. Every number traces directly to archived logs in [`experiments/`](../experiments/) and [`notebooks/archive/`](../notebooks/archive/).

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
| **7. Steps C1–C3 + Pilot v3** | `32af355`, `9b4da3b` | Implemented zero-centered mid-tread quantizer, true joint `(k_i, b_i)` Pareto search (`sufficient_contraction_delta=0.85`), `torch.kthvalue` `QSGD` clipping, `GroupNorm` + Avg/Max `CNN1DTwoBlock`, `dataset_lr`, and `500kbps + 100kbps` sweeps. Re-ran **48 runs** ([`PILOT_V3_SEED13_REPORT.md`](../experiments/PILOT_V3_SEED13_REPORT.md)): **`#1` lowest bytes on 6/6** and `+13.1 pp` `UCI-HAR` EMA (`0.9314`). |
| **8. Step D-Prep + Pilot v4** | `d616cc9`–`c5171e3` | Added zero-alloc ufunc controller (`0.380 ms` local grad), dual-shard thread guard, `[mean, std, max_abs]` kinematics branch (`CNN1DTwoBlock`), `fig4` title spacing fix, `G001` baselines (`topk4_ef`, `fl_cate`, `fedadaptq`), and 4 ablation YAMLs. Re-ran **48 runs** ([`PILOT_V4_SEED13_REPORT.md`](../experiments/PILOT_V4_SEED13_REPORT.md)): **`PASS < 1.0 ms`** on `Edge-IIoTset` (`0.933–0.940 ms`) and **`#1` `WISDM-P` test accuracy on both radios (`0.2945` / `0.2632`)**. |

---

## 2. Dataset Inspection & Non-IID Visual Audit (`G003`)

All three datasets were loaded and partitioned strictly without subject/session leakage using train-only normalization:

| Dataset | Clients (Train / Val / Test) | Samples (Train / Val / Test) | Classes | Primary Metric | Model ($\le 25\text{k}$ Params) |
| :--- | :---: | :---: | ---: | :--- | :--- |
| **UCI-HAR** | 21 / 4 / 5 subjects | 7,234 / 1,298 / 1,767 | 6 | `accuracy` | `CNN1DTwoBlock` (`22,302`) |
| **WISDM-P** | 35 / 8 / 8 subjects | 32,933 / 6,935 / 6,547 | 18 | `accuracy` | `CNN1DTwoBlock` (`24,302`) |
| **Edge-IIoTset** | 10 / 2 / 3 stratified chunks | 19,991 / 4,001 / 6,003 | 15 | `macro_f1` | `EdgeIIoTMLP` (`17,167`) |

![UCI-HAR Non-IID Client and Class Distribution](figures/uci_har_data_overview.png)
* **UCI-HAR:** Clean subject-wise partition (~40–95 samples per client×class cell) and balanced class totals (~1,000–1,350 samples/class).

![WISDM-P Non-IID Client and Class Distribution](figures/wisdm_data_overview.png)
* **WISDM-P:** ~1,600–2,000 training samples/class across 18 classes with real natural per-subject label skew (e.g., Client 10 missing classes `1` and `5`).

![Edge-IIoTset Client and Class Distribution](figures/edge_iiot_data_overview.png)
* **Edge-IIoTset:** Severe natural class imbalance (~73% Class `7`), while stratified capture chunks remain uniform—confirming **Track B (Dirichlet $\alpha \in \{0.1, 0.5\}$)** is required to test non-IID skew on Edge-IIoTset.

---

## 3. Pilot Evolution: Pilot v2 → Pilot v3 → Pilot v4 (`seed = 13`)

### 3.1 Cross-Pilot Metric Progression (`track_a`)

| Metric / Dataset | Pilot v2 (`565cabc`) | Pilot v3 (`32af355`) | Pilot v4 (`c5171e3`) | Net Change (v2 → v4) |
| :--- | :---: | :---: | :---: | :--- |
| **Edge-IIoTset Ctrl (`500k` / `100k`)** | `0.779 ms` / — | `1.060` / `1.107 ms` | **`0.933` / `0.940 ms`** (**PASS**) | `< 1.0 ms` cleared on dual-shard Kaggle |
| **UCI-HAR Ctrl (`500k` / `100k`)** | `0.815 ms` / — | `1.213` / `1.197 ms` | `1.171` / `1.111 ms` | `-4% to -7%` vs v3 (`0.380 ms` local grad) |
| **WISDM-P Ctrl (`500k` / `100k`)** | `0.858 ms` / — | `1.391` / `1.347 ms` | `1.249` / `1.227 ms` | `-9% to -10%` vs v3 despite `+20%` params |
| **WISDM-P Test (`heterocomp`, `500k`)** | `0.2494` (`#4`) | `0.2678` (`#1`) | **`0.2945`** (**`#1`** of 8) | **`+4.5 pp`**, `#1` on BOTH `500k` & `100k` (`0.2632`) |
| **UCI-HAR Total Uploaded (`heterocomp`)** | `25,425.0 KB` (`#4`) | `8,780.9 KB` (`#1`) | `9,479.9 KB` (**`#1`** of 8) | **`-62.7%`** bytes (`0.07%` miss) |
| **Edge-IIoTset Total Uploaded (`heterocomp`)** | `16,649.2 KB` (`#4`) | `4,928.8 KB` (`#1`) | **`4,925.3 KB`** (**`#1`** of 8) | **`-70.4%`** bytes (`0.00%` miss) |

### 3.2 Pilot v4 Quantitative Highlights (`track_a`, `seed = 13`, `500kbps` & `100kbps`)

Full 48-run metrics are archived in [`PILOT_V4_SEED13_REPORT.md`](../experiments/PILOT_V4_SEED13_REPORT.md) and [`pilot_v4_seed13_summary.csv`](../experiments/pilot_v4_seed13_summary.csv). Highlights comparing **`heterocomp`** vs. best compressed baseline (`qsgd` / `topk`) and **`fedavg`**:

| Radio | Dataset ($\tau$) | `heterocomp` Test / Val / Total KB / Miss | Best Compressed Baseline Total KB / Miss | `fedavg` Total KB / Miss |
| :--- | :--- | :---: | :---: | :---: |
| **500 kbps** | `uci_har` (`0.8650`) | `0.8132` / `0.9054` / **`9,479.9`** / **`0.07%`** | `13,105.4` (`qsgd`, `14.50%`) | `51,465.6` (`57.86%`) |
| **500 kbps** | `wisdm` (`0.2150`) | **`0.2945`** / `0.2595` / **`19,479.1`** / **`0.04%`** | `25,004.4` (`qsgd`, `12.63%`) | `96,087.8` (`57.88%`) |
| **500 kbps** | `edge_iiot` (`0.5065`) | `0.5540` / `0.5239` / **`4,925.3`** / **`0.00%`** | `7,444.1` (`qsgd`, `11.80%`) | `36,326.0` (`45.90%`) |
| **100 kbps** | `uci_har` (`0.8170`) | `0.8161` / `0.9073` / **`9,137.4`** / **`0.29%`** | `11,384.4` (`qsgd`, `25.79%`) | `28,902.5` (`76.36%`) |
| **100 kbps** | `wisdm` (`0.1370`) | **`0.2632`** / `0.2394` / **`18,247.4`** / **`0.00%`** | `21,811.6` (`qsgd`, `23.83%`) | `54,129.3` (`76.29%`) |
| **100 kbps** | `edge_iiot` (`0.5118`) | `0.5339` / `0.5276` / **`4,781.1`** / **`0.00%`** | `6,882.2` (`qsgd`, `18.50%`) | `24,590.9` (`63.40%`) |

---

## 4. Pilot v4 Visual Plot Audit (`fig3` & `fig4`, `500kbps` & `100kbps`)

### 4.1 UCI-HAR (`track_a`, `seed = 13`)
![UCI-HAR 500kbps Fig 3](figures/uci_har_track_a_500kbps_fig3.png)
![UCI-HAR 500kbps Fig 4](figures/uci_har_track_a_500kbps_fig4.png)
![UCI-HAR 100kbps Fig 3](figures/uci_har_track_a_100kbps_fig3.png)
![UCI-HAR 100kbps Fig 4](figures/uci_har_track_a_100kbps_fig4.png)
* **Visual Audit:** Clean subplot spacing in `fig4`; `heterocomp` maintains the lowest cumulative bytes (`9.5 MB` / `9.1 MB`), near-zero misses (`0.07%` / `0.29%` vs. `14.5%–26.4%` for `topk`/`qsgd`), and shifts bit-widths dynamically (`2-bit` increases from `3.1% → 7.1%` from `500kbps → 100kbps`).

### 4.2 WISDM-P (`track_a`, `seed = 13`)
![WISDM-P 500kbps Fig 3](figures/wisdm_track_a_500kbps_fig3.png)
![WISDM-P 500kbps Fig 4](figures/wisdm_track_a_500kbps_fig4.png)
![WISDM-P 100kbps Fig 3](figures/wisdm_track_a_100kbps_fig3.png)
![WISDM-P 100kbps Fig 4](figures/wisdm_track_a_100kbps_fig4.png)
* **Visual Audit:** On both `500kbps` and `100kbps` `fig3` scatter plots, the blue `heterocomp` star sits clearly at the **extreme top-left Pareto corner** (`#1` test score `0.2945` / `0.2632` AND lowest uploaded bytes `19.5 MB` / `18.2 MB`), while `FedAvg` / `FedProx` lag sharply under `57.9%–76.3%` misses.

### 4.3 Edge-IIoTset (`track_a`, `seed = 13`)
![Edge-IIoTset 500kbps Fig 3](figures/edge_iiot_track_a_500kbps_fig3.png)
![Edge-IIoTset 500kbps Fig 4](figures/edge_iiot_track_a_500kbps_fig4.png)
![Edge-IIoTset 100kbps Fig 3](figures/edge_iiot_track_a_100kbps_fig3.png)
![Edge-IIoTset 100kbps Fig 4](figures/edge_iiot_track_a_100kbps_fig4.png)
* **Visual Audit:** Fixed title margins give crisp publication spacing on both `fig4` plots; `heterocomp` achieves `< 1.0 ms` (`0.933` / `0.940 ms`), `0.00%` misses, and `30%–34%` byte savings below `qsgd` (`86.4%` / `80.6%` below `fedavg`), while matching converged EMA macro-F1 (`~0.524–0.528`).

---

## 5. Key Findings & Next Steps (`Step D` Execution Plan)

### 5.1 Scientific & Engineering Takeaways Through Pilot v4
1. **Pareto Dominance Across Every Tested Setting:** Across all 6 `(dataset, radio)` combinations, `heterocomp` achieves the lowest total uploaded volume (`4.8–19.5 MB`) and virtually zero deadline misses (`0.00%–0.29%`), while baselines suffer `11.8%–26.4%` (`QSGD`/`Top-k`) or `45.9%–76.4%` (`FedAvg`) misses.
2. **Amplitude-Preserving `CNN1DTwoBlock` Worked Where Designed:** Restoring `[mean, std, max_abs]` stats made `heterocomp` `#1` in test accuracy on `WISDM-P` across both `500kbps` (`0.2945`) and `100kbps` (`0.2632`), while per-tier `ESP32-S3` energy remained safely inside its `3.0 J` cap (`1.187 J` at `500kbps`, `1.765 J` at `100kbps`).
3. **Honest Remaining Caveat (`UCI-HAR` / `WISDM` Kaggle vCPU Timing):** Single-process local controller median is `0.380 ms` (`d=20,210`), and Kaggle `Edge-IIoTset` cleared `< 1.0 ms` (`0.933 ms`), whereas Kaggle's shared 4-vCPU VM running 2 concurrent shards still adds `~0.1–0.25 ms` on `d = 22.3k–24.3k` (`1.111–1.249 ms`). Real Raspberry Pi Zero 2 W / Jetson measurements via `scripts/profile_sbc.py` will supply the definitive edge hardware table.

### 5.2 Immediate Step D Roadmap
1. **Step D1 — Full 5-Seed Track A + Track B Core Sweeps (Kaggle `GPU T4 x2`):**
   - Run `SEEDS = ["13", "29", "47", "71", "101"]` across `TRACKS = ["track_a", "track_b"]` ($\alpha \in \{0.1, 0.5\}$), both `500kbps` and `100kbps` (can be split cleanly across Kaggle sessions using `auto_resume: true`).
2. **Step D2 — `G001` Byte-Matched Parity & Ablation Matrix:**
   - Execute `topk4_ef`, `fl_cate`, `fedadaptq` and matched-byte `topk`/`qsgd`/`adamc` alongside [`no_ef.yaml`](../configs/ablations/no_ef.yaml), [`greedy_mse.yaml`](../configs/ablations/greedy_mse.yaml), [`no_staleness_decay.yaml`](../configs/ablations/no_staleness_decay.yaml), and [`snr_threshold.yaml`](../configs/ablations/snr_threshold.yaml).
3. **Step D3 — Physical SBC Profiling & Paper Manuscript Freeze:**
   - Run `python scripts/profile_sbc.py --dim 24302 --iters 50` on Raspberry Pi Zero 2 W / Jetson and populate Tables I–IV + Figures 1–4 in [`paper/main.tex`](../paper/main.tex).
