# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Bishal Poudel, Vaskar Biswas, Nurul Hakim Asif *(provisional order)*  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0+ / Traditional \$0 APC Route, $\le 8$ Pages)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed across local verification and Kaggle `2 × Tesla T4` sweeps. Every number traces directly to archived logs in [`experiments/`](../experiments/) and [`notebooks/`](../notebooks/).

> **Current Pause Point:** Paused cleanly after **Phase 11 (Step D2 + Pilot v5)** for 4-author onboarding (`PROJECT_HANDBOOK.md`), **before** any Step D3 code edits.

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
| **9. Step D Track A (Archived Pre-D2)** | `b9c8de2` | Executed **453 runs** (`330` main + `120` ablations + `3` Step 0) on Kaggle ([`STEP_D_TRACK_A_REPORT.md`](../experiments/STEP_D_TRACK_A_REPORT.md)). Verified `0.04%–0.31%` misses, **`66.10%–86.00%` Total-KB reduction** (**`82.92%–93.15%` `bytes_to_target` reduction**) vs. `FedAvg`, and `64%–71%` byte savings vs. `greedy_mse`; later audited & superseded by Step D2. |
| **10. Kaggle Data & Model Diagnostic** | `e4f3db1` | Audited `WISDM` (`20 Hz` 8-ch Watch vs. Phone) & `Edge-IIoTset` (`46` exact features vs. `61` zero-pad, `20k`-row chunks) in [`kaggle_wisdm_diagnostic.ipynb`](../notebooks/kaggle_wisdm_diagnostic.ipynb). Proved Watch (`WISDM-W`: **`0.7515`**) vs. Phone (`WISDM-P`: `0.2543`), exposing pocket-orientation invariance & tiny chunk instability. |
| **11. Step D2 & Kill-Gate Pilot v5** | `6e5fa49` | Implemented `WISDM-W` (`24,534` params), `Edge-IIoTset` `46`-feat `20k`-chunk (`15,247`), Lagrangian Rate-Distortion controller, `alpha_guard` telemetry, fixed `11` baselines, and tight deadlines (`100kbps_tight`, `500kbps_tight`). Ran **68 `seed=13` Pilot v5 runs** (`Stage A/B/C`) on Kaggle `GPU T4 x2`: verified **`0.735–0.747` `WISDM-W`**, **`0.578–0.579` `Edge-IIoTset` Macro-F1**, and **`60.3%` Track B byte savings** (`5,389.6 KB` vs. `13,585.5 KB` `topk4_capped`). Paused here for 4-author onboarding before Step D3. |

---

## 2. Archived Pre-Step-D2 Dataset Inspection & Visual Audit (`b9c8de2`, Superseded by Step D2)

*(Note: The table and figures below reflect the archived pre-Step-D2 `WISDM-P` 6-ch and `Edge-IIoTset` 61-padded-feature / 2,000-row-chunk configuration used during Pilots v1–v4 and Step D Track A. Step D2 switched `WISDM` to `WISDM-W` 8-ch @ 20 Hz with `24,534` params and `Edge-IIoTset` to exact `46` features / `20,000`-row chunks with `15,247` params; see Sections 5–6 below.)*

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

## 3. Archived Pre-Step-D2 Track A Quantitative Summary (`330` Main + `120` Ablation Runs, `b9c8de2`)

> **Forensic Reconciliation Note:** Pre-Step-D2 Track A is retained here strictly as an archived diagnostic milestone. Re-checking the raw 5-seed summary confirmed `heterocomp` achieved **`66.10%–86.00%` Total-KB reduction** and **`82.92%–93.15%` `bytes_to_target` reduction** vs. `fedavg`. However, forensic code audit (`commit 8644952`) revealed that `topk4_ef` silently used `0.10` ratio and clamped `k <= k_max(b)` without incurring deadline misses, while `WISDM-P` pocket phone signals plateaued near `0.23–0.25` and `Edge-IIoTset` zero-padded `46 -> 61` with tiny `2,000`-row chunks—triggering our Kaggle Data Diagnostic and Step D2 overhaul.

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

## 5. Phase 10 — Kaggle Data & Model Diagnostic (`e4f3db1`, `seed=13`)

Executed via [`notebooks/kaggle_wisdm_diagnostic.ipynb`](../notebooks/kaggle_wisdm_diagnostic.ipynb) and [`scripts/run_data_diagnostic.py`](../scripts/run_data_diagnostic.py) on Kaggle GPU T4 (`30` centralized epochs for WISDM; `50` FL rounds for Edge-IIoTset):

### 5.1 WISDM v2.0 4-Variant Centralized Diagnostic (`35/8/8` Disjoint Subjects)

| Variant | Best Optimizer / LR | Params | Train/Val/Test Windows | Final Train Acc | Best Val Acc | Test Acc @ Best Val | Final Test Acc |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **A: Legacy `WISDM-P` (6ch, `+ch_mean`)** | `Adam lr=1e-3` / `SGD 0.03` | `24,302` | `32,933 / 6,935 / 6,547` | `0.8477` / `0.6502` | `0.3306` / `0.3182` | `0.2510` / `0.2543` | `0.2493` / `0.2500` |
| **B: Orient-Inv `WISDM-P` (20 Hz, 8ch)** | `Adam lr=1e-3` / `SGD 0.01` | `24,534` | `21,253 / 4,830 / 4,828` | `0.7638` / `0.6450` | `0.4663` / `0.4364` | `0.4169` / `0.3855` | `0.4012` / `0.3629` |
| **C: Orient-Inv `WISDM-W` Watch (20 Hz, 8ch)** | `SGD lr=0.03` / `Adam 1e-3` | `24,534` | `21,187 / 4,766 / 4,898` | `0.8542` / `0.9506` | `0.6609` / `0.6563` | **`0.7515`** / `0.7262` | `0.6982` / **`0.7470`** |
| **D: Orient-Inv `WISDM-P` Gross 6c (`A-E,M`)** | `Adam lr=1e-3` / `SGD 0.05` | `23,994` | `7,082 / 1,633 / 1,608` | `0.9825` / `0.9215` | `0.8102` / `0.8316` | `0.8557` / `0.8327` | `0.8520` / `0.8470` |

- **Root Cause & Locked Decision:** 12 of WISDM's 18 activities (eating soup/chips/pasta, typing, writing, brushing teeth, clapping, folding clothes) are wrist/hand gestures undetectable from a phone in the pocket (`Variant A` memorized training subjects at `0.8477` train acc vs. `0.251` test). Resampling to uniform `20 Hz`, mean-centering accel per window, adding `[||a_c||_2, ||g||_2]`, dropping `ch_mean` stats, and using **Watch (`WISDM-W`)** lifted 18-class accuracy **3×** to **`0.7515`**.

### 5.2 Edge-IIoTset Schema & Chunk Audit (`DNN-EdgeIIoT-dataset.csv`)

- **Schema:** `2,219,201` rows × `63` columns; dropping `17` leaky/timestamp/label columns yields **exact `46` numeric features** (previously padded `+15` zeros to `61`).
- **Tiny-Chunk Variance Exposed (`2,000` rows/chunk):** `Fingerprinting` had only `3` test samples and `MITM` had `4` (`0.40` F1 vs. `0.00` F1 on 1 sample swung overall Macro-F1 by `0.0267`). Step D2 increased `session_block_size` to **`20,000` rows** (`300,000` total stratified flows: `Test N=60,000`, `Fingerprinting=27`, `MITM=33`, `XSS=430`).

---

## 6. Phase 11 — Step D2 Upgrades & Kill-Gate Pilot v5 (`6e5fa49`, `seed=13`)

Step D2 updated [`configs/base.yaml`](../configs/base.yaml) and the compression/baseline codebase to:
- **Datasets & Models:** `UCI-HAR` (`22,302` params, `lr=0.05`), `WISDM-W` (`24,534` params, `8` ch @ `20 Hz`, `lr=0.02`), `Edge-IIoTset` (`15,247` params, `46` features, `20k`-row chunks, `lr=0.05`).
- **Lagrangian Rate-Distortion Controller (`selection_mode: rate_distortion`):** Minimizes `rel_mse + lambda_rd * bits(k,b) / (32d)` subject to `bits(k,b) <= B_max` and `rel_mse <= 1 - delta_min` across index-list and bitmask grid ratios, logging exact `alpha_guard` scalars (`[0.634, 0.598, 0.6393, 0.7843]` observed on `WISDM-W 100kbps_tight`).
- **Faithful `11` Baselines + Tight Deadlines:** Split `topk4_fixed` (`25%` 4-bit unconstrained) vs. `topk4_capped` (`min(0.25d, k_max(4))`), implemented vectorized `fl_cate` & `fedadaptq`, and calibrated `100kbps_tight` (`1.5s / 2.0s`) and `500kbps_tight` (`0.8s / 1.0s`).

### 6.1 Pilot v5 Selected Highlights (`68` Runs on Kaggle `GPU T4 x2`, `seed=13`, `150` Rounds)

- **Stage A (`uci_har @ 100kbps_tight`, Val-only $\lambda_{\text{rd}}$ sweep):** Selected $\lambda_{\text{rd}}^* = 2.5$ (`Val EMA 0.8968`, `Total KB 3,591.5`, `b2t 582.2 KB`, `0.0%` misses), whereas `4.0` gave `2,970.9 KB` (`0.8860` EMA) and `6.0` gave `2,513.1 KB` (`0.8850` EMA).
- **Stage B (`Track A`, `48` runs):**
  - `WISDM-W` Test reached **`0.7350–0.7356`** (`heterocomp`) and **`0.7356–0.7468`** (`topk4_capped`) vs. `0.6117–0.6997` (`fedavg`).
  - `Edge-IIoTset` (`N=60,000` test, `500kbps_tight`): `heterocomp` reached **`0.5780` Macro-F1 / `0.9387` Acc** (`MITM 0.6531`, `XSS 0.3333`, `SQL_injection 0.2957`) vs. `fedavg 0.5705` (`XSS 0.1146`, `SQL_injection 0.1598`), `topk4_fixed 0.5792`, `topk4_capped 0.5786`.
  - `heterocomp` maintained **`0.00%–0.06%` misses** and Tier-1 energy well below `3.0 J` (`mean 0.354–1.415 J`, `max 0.630–1.685 J`); `topk4_fixed` hit **`10.0%–30.72%`** misses, `qsgd` **`15.73%–48.61%`**, and `fedavg` **`60.67%–93.44%`**.
- **Stage C (`Track B`, `N=100, K=20, alpha=0.1, 100kbps_tight`, `16` runs):**
  - `fedavg` (`92.43%–93.23%` misses) and `fedsparq` (`50.2%–54.9%` misses) collapsed to **`0.1783 / 0.1930`** (`UCI-HAR`) and **`0.0557 / 0.0555`** (`WISDM-W`).
  - On `UCI-HAR`, `heterocomp` uploaded **`5,389.6 KB` (`-60.3%` vs. `topk4_capped` `13,585.5 KB`)** by switching to `0.02d, 8-bit` index-list payloads, achieving `0.4697` Test (`0.00%` misses).
- **Remaining Gaps Triggering Step D3 (Current Pause Point):**
  1. At `lambda_rd = 2.5`, `heterocomp` still trailed `topk4_capped` Total-KB in 6/6 Stage B runs (`0%–0.2%` `2-bit` selection due to `2-bit` symmetric mid-tread zero-deadzone distortion) and controller runtime sat at `1.157–1.826 ms` (slightly above `1.0 ms` gate).
  2. Deadlocked `fedavg` (`61%–93%` misses) pulled target $\tau_{d,\alpha}$ down (`0.171` Track B `UCI-HAR`, `0.040` Track B `WISDM-W`, `0.609` Stage A), inflating baseline pass rates.
  3. **`fl_cate` degeneracy:** Locked at `k/d = 0.01` on `13,600/13,600` (`100%`) rounds (`-4 to -8 pp` Track A accuracy loss).
  4. **Paused Next Step (Step D3 + Pilot v6):** Implement zero-deadzone 2-bit symmetric 2-centroid quantizer (`+32` header bits), sub-`1.0 ms` no-sort sub-argpartition controller, zero-miss `fedavg_ref` target anchor $\tau_{d,\alpha}$, and single-dataset `uci_har` validation sweep over `lambda_rd in [3.5, 5.0, 6.5, 8.0]` before launching full 5-seed sweeps.
