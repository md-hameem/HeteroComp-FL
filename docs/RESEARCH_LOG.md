# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Bishal Poudel, Vaskar Biswas  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed across local verification and Kaggle `2 × Tesla T4` sweeps. Every number traces directly to archived logs in [`experiments/`](../experiments/) and [`notebooks/archive/`](../notebooks/archive/).

---

## 1. Chronology of Work Completed

| Phase | Key Commits | What Was Built & Verified |
| :--- | :--- | :--- |
| **1. Spec v3.0 & Team Repo** | `bd6df86`–`c6f3026` | Organized 3-track repo (`systems/`, `fl/`, `compression/`, `baselines/`, `data/`, `models/`, `eval/`), froze [`configs/base.yaml`](../configs/base.yaml), added `LICENSE`, `CITATION.cff`, `CODEOWNERS`, CI (`ruff`, `mypy`, `pytest`), and verified MiKTeX IEEEtran build (`2b8c69e`). |
| **2. 122-Paper Audit** | `2aee3ca` | Reconciled 122 literature records in [`LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md), locked primary gap `G001` & evaluation gap `G003`, refuted `G004`, and defined decisive falsification baselines (`FL-CATE`, `FedAdaptQ`, `FedSparQ`, `adaMC`, `Top-k + 4-bit + EF`). |
| **3. Kaggle T4 x2 Pipeline** | `d6d09b9`–`9f6af50` | Built [`configs/kaggle.yaml`](../configs/kaggle.yaml), leakage-free loaders for `UCI-HAR`, `WISDM-P`, and nested `Edge-IIoTset` CSVs, [`runner.py`](../src/heterocomp/fl/runner.py), dual-GPU sharding, `11.5h` timeout guard, auto-resume, and [`kaggle_runner.ipynb`](../notebooks/kaggle_runner.ipynb). |
| **4. Pilot v1 (`seed=13`)** | `3d07cd2` | Executed 24 `track_a` runs + Step 0 on Kaggle `2 × T4` ([`PILOT_SEED13_REPORT.md`](../experiments/PILOT_SEED13_REPORT.md)). Verified `heterocomp` achieved **`0.00%` deadline misses** and `#1` `UCI-HAR` accuracy (`0.8014`), while exposing 5 bugs/bottlenecks. |
| **5. Steps A + B Fixes** | `565cabc` | Optimized controller (`2.5 ms → 0.78–0.86 ms`), added `sufficient_contraction_delta=0.90`, fixed `SCAFFOLD` (`momentum=0.0`), fixed `adamc` dense-bitmask inflation, isolated `step0_sanity` (50 rounds), and added automatic $\tau_{d,\alpha}$ / right-censoring in `summarize_runs()`. |
| **6. Pilot v2 (`seed=13`)** | `867573e`, `dd1f271` | Re-ran 24-job sweep (`500kbps`) ([`PILOT_V2_SEED13_REPORT.md`](../experiments/PILOT_V2_SEED13_REPORT.md)). Verified `< 1 ms` controller, `SCAFFOLD`/`adamc` fixes, and proved mid-riser quantization (`no 0.0` level) caused 98% `8-bit` saturation. |
| **7. Steps C1–C3 + Pilot v3** | `32af355`, `9b4da3b` | Implemented zero-centered mid-tread quantizer, true joint `(k_i, b_i)` Pareto search (`sufficient_contraction_delta=0.85`), `torch.kthvalue` `QSGD` clipping, `GroupNorm` + Avg/Max `CNN1DTwoBlock`, `dataset_lr`, and `500kbps + 100kbps` sweeps. Re-ran **48 runs** ([`PILOT_V3_SEED13_REPORT.md`](../experiments/PILOT_V3_SEED13_REPORT.md)): `#1` lowest bytes on 6/6 and `+13.1 pp` `UCI-HAR` EMA (`0.9314`). |
| **8. Step D-Prep + Pilot v4** | `d616cc9`–`a273802` | Added zero-alloc ufunc controller (`0.380 ms` local grad), dual-shard thread guard, `[mean, std, max_abs]` kinematics branch, `fig4` spacing fix, `G001` baselines (`topk4_ef`, `fl_cate`, `fedadaptq`), and 4 ablation YAMLs ([`PILOT_V4_SEED13_REPORT.md`](../experiments/PILOT_V4_SEED13_REPORT.md)). |
| **9. Step D Track A (5 Seeds + Ablations)** | `b9c8de2` | Executed **453 total runs** (`330` main runs across `5` seeds × `11` methods × `3` datasets × `2` radios + `120` 5-seed ablation runs + `3` Step 0 runs) in [`step_d_track_a_executed.ipynb`](../notebooks/archive/step_d_track_a_executed.ipynb) & [`STEP_D_TRACK_A_REPORT.md`](../experiments/STEP_D_TRACK_A_REPORT.md). Confirmed `< 0.31%` misses & `70%–89%` byte savings vs `FedAvg`, and surfaced the **`topk4_ef` (`0.25d, 4-bit`) falsification finding** + **`greedy_mse` 3× byte validation**. |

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

## 3. Step D Track A 5-Seed Quantitative Summary (`330` Main + `120` Ablation Runs)

Full per-method tables (Mean ± SD, Median [IQR], right-censored `bytes_to_tau` with `(k/5)` reached count, bit distribution, controller latency, and energy) and all 120 ablation rows are archived in [`STEP_D_TRACK_A_REPORT.md`](../experiments/STEP_D_TRACK_A_REPORT.md), [`step_d_track_a_summary.csv`](../experiments/step_d_track_a_summary.csv), and [`step_d_track_a_ablations.csv`](../experiments/step_d_track_a_ablations.csv).

| Radio | Dataset ($\tau_{d}$) | `heterocomp` Test / Val / Total KB / Miss | `topk4_ef` (`G001`) Test / Total KB / Miss | `qsgd` Total KB / Miss | `fedavg` Test / Total KB / Miss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **500 kbps** | `uci_har` (`0.834`) | `0.8332 ± 0.038` / `0.873` / `9,718.7` / `0.07%` | **`0.8496 ± 0.035`** / **`5,280.1`** / `0.00%` | `13,301.5` / `13.21%` | `0.7940` / `53,974.5` / `55.80%` |
| **500 kbps** | `wisdm` (`0.209`) | `0.2353 ± 0.025` / `0.274` / `19,627.0` / `0.04%` | `0.2260 ± 0.037` / **`9,809.6`** / `0.00%` | `24,721.9` / `13.62%` | `0.1996` / `96,904.2` / `57.52%` |
| **500 kbps** | `edge_iiot` (`0.509`) | `0.5420 ± 0.011` / `0.534` / `4,953.4` / `0.04%` | **`0.5514 ± 0.020`** / **`2,921.8`** / `0.00%` | `7,539.7` / `10.66%` | `0.5468` / `35,387.2` / `47.30%` |
| **100 kbps** | `uci_har` (`0.807`) | `0.8430 ± 0.042` / `0.880` / `9,111.0` / `0.31%` | **`0.8551 ± 0.031`** / **`5,136.9`** / `0.00%` | `11,608.8` / `24.31%` | `0.7989` / `31,759.9` / `74.01%` |
| **100 kbps** | `wisdm` (`0.141`) | `0.2341 ± 0.033` / `0.263` / `18,460.2` / `0.04%` | **`0.2493 ± 0.031`** / **`9,537.8`** / `0.00%` | `21,579.0` / `24.65%` | `0.1438` / `54,452.0` / `76.15%` |
| **100 kbps** | `edge_iiot` (`0.505`) | `0.5375 ± 0.012` / `0.535` / `4,843.2` / `0.08%` | **`0.5543 ± 0.022`** / **`2,879.0`** / `0.00%` | `7,018.1` / `16.88%` | `0.5461` / `25,570.0` / `61.94%` |

---

## 4. 5-Seed Visual Plot Audit (`fig3` & `fig4`, `500kbps` & `100kbps`)

### 4.1 UCI-HAR (`track_a`, `5` Seeds)
![UCI-HAR 500kbps Fig 3](figures/uci_har_track_a_500kbps_fig3.png)
![UCI-HAR 500kbps Fig 4](figures/uci_har_track_a_500kbps_fig4.png)
![UCI-HAR 100kbps Fig 3](figures/uci_har_track_a_100kbps_fig3.png)
![UCI-HAR 100kbps Fig 4](figures/uci_har_track_a_100kbps_fig4.png)
* **5-Seed Visual Audit:** `heterocomp` (thick blue EMA curve) converges at the top alongside `topk4_ef`, `qsgd`, and `fedadaptq` (`~0.87–0.88` EMA) with `0.07%–0.31%` misses (`vs. 55.8%–74.0%` `FedAvg`, `39.9%–57.4%` `fl_cate`). In `fig3` scatter plots, the olive **`topk4_ef` (`0.25d, 4-bit`)** circle sits leftmost of `heterocomp` (`~5.1–5.3 MB` vs. `~9.1–9.7 MB`), directly exposing the `delta_suff = 0.85` `8-bit` preference gap.

### 4.2 WISDM-P (`track_a`, `5` Seeds)
![WISDM-P 500kbps Fig 3](figures/wisdm_track_a_500kbps_fig3.png)
![WISDM-P 500kbps Fig 4](figures/wisdm_track_a_500kbps_fig4.png)
![WISDM-P 100kbps Fig 3](figures/wisdm_track_a_100kbps_fig3.png)
![WISDM-P 100kbps Fig 4](figures/wisdm_track_a_100kbps_fig4.png)
* **5-Seed Visual Audit:** On `100kbps`, compressed EF methods (`heterocomp`, `topk4_ef`, `qsgd`, `topk`, `adamc`) beat uncompressed `FedAvg`/`FedProx` (`0.14–0.16` EMA under `76.2%` misses!) by **`> +10 pp` EMA** (`0.26` vs. `0.15`). `heterocomp` shifts `2-bit` usage from `3.8%` (`500k`) to `7.5%` (`100k`), while `topk4_ef` sits further left (`9.5–9.8 MB` vs. `18.5–19.6 MB`).

### 4.3 Edge-IIoTset (`track_a`, `5` Seeds)
![Edge-IIoTset 500kbps Fig 3](figures/edge_iiot_track_a_500kbps_fig3.png)
![Edge-IIoTset 500kbps Fig 4](figures/edge_iiot_track_a_500kbps_fig4.png)
![Edge-IIoTset 100kbps Fig 3](figures/edge_iiot_track_a_100kbps_fig3.png)
![Edge-IIoTset 100kbps Fig 4](figures/edge_iiot_track_a_100kbps_fig4.png)
* **5-Seed Visual Audit:** All compressed methods cluster cleanly near `0.533–0.536` Val EMA while `scaffold` lags at `0.514–0.517` (`2/5` reached at `500kbps`, `4/5` at `100kbps`). `heterocomp` cuts bytes by `31%–34%` vs. `qsgd` and `81%–86%` vs. `fedavg`, with `0.04%–0.08%` misses and `< 1.0 ms` Kaggle controller (`0.987 ms` at `100kbps`), while `topk4_ef` reaches `2.9 MB`.

---

## 5. Deep Scientific Findings & Critical `Step D2` Revisions Needed Before `Track B`

1. **`G001` Falsification Alert — Why `topk4_ef` Beat `heterocomp` (`5.3 MB` vs `9.7 MB`):**
   - Look at `bits_2_4_8` in Section 3: `heterocomp` chose **`8-bit`** in **`71.9%–93.9%`** of client rounds (typically `k = 0.25d`), sending **`3.0 * d` bits**, because **`sufficient_contraction_delta = 0.85`** required `rel_mse <= 0.15`.
   - Meanwhile `(k = 0.25d, 4-bit)` has `rel_mse ~ 0.16–0.21`, just above `0.15`, yet **`topk4_ef` (`0.25d, 4-bit + EF`)** sends **`2.0 * d` bits** (`41%–50%` fewer bytes!), maintains `0.00%` misses, and achieves **equal or higher test accuracy on `5/6` settings**!
   - **Action (`Step D2-Fix 1`):** Calibrate `sufficient_contraction_delta` to **`0.78`** (`rel_mse <= 0.22`) so `heterocomp` selects `(0.25d, 4-bit)` / `(0.10d, 4-bit)` / `(0.25d, 2-bit)` dynamically—cutting `heterocomp` bytes below `topk4_ef` while retaining `8-bit` fallback under extreme `Track B` non-IID tails! Also check a tighter-budget comparison (`32kbps`/`50kbps` NB-IoT edge or `k=0.25d` mismatch when `b_max < 2.0 * d`) where fixed `topk4_ef` suffers contraction collapse or forced `no_update`.
2. **Sufficient Contraction Ablation Validated (`full_heterocomp` vs. `greedy_mse`):**
   - Across all 6 settings, `sufficient_contraction` cuts uploaded bytes **`64%–71%`** vs. `greedy_mse` (`9.7 MB vs. 29.6 MB` on `uci_har`, `19.6 MB vs. 54.9 MB` on `wisdm`, `4.95 MB vs. 16.77 MB` on `edge_iiot`) with virtually identical accuracy (`0.833 vs. 0.838`, `0.235 vs. 0.236`, `0.542 vs. 0.545`).
3. **`no_ef` vs. `full_heterocomp` Subtlety:**
   - `full_heterocomp` beat `no_ef` on Val EMA on **all `6/6` regimes** (`+0.2 pp to +1.6 pp`), yet `no_ef` transmitted fewer bytes (`5.57 MB` vs. `9.72 MB`) because dropping residuals kept `r = g` free of accumulated tails (letting `no_ef` clear `0.85` at `4-bit` more often). Lowering `delta_suff` to `0.78` eliminates that artificial `8-bit` penalty on EF!
4. **Next Execution Sequence (`Step D2 → D3`):**
   - Tune `sufficient_contraction_delta` + verify parity on a fast check, then execute **`Track B` (`α = 0.1` and `α = 0.5`)**, **forced dropout stress (`10%`/`30%`)**, and **physical Raspberry Pi Zero 2 W / Jetson profiling (`scripts/profile_sbc.py`)** before freezing [`paper/main.tex`](../paper/main.tex).
