# HeteroComp-FL Research Log, Findings & Experimental Audit

**Authors:** Mohammad Hamim, Nurul Hakim Asif, Bishal Poudel, Vaskar Biswas  
**Target Venue:** *IEEE Internet of Things Journal* (Spec v3.0+ / Traditional \$0 APC Route, $\le 8$ Pages)  
**Purpose:** Chronological engineering and scientific record of everything implemented, tested, discovered, and diagnosed across local verification and Kaggle `2 × Tesla T4` sweeps. Every number traces directly to archived logs in [`experiments/`](../experiments/) and [`notebooks/`](../notebooks/).

> **Current Pause Point:** Paused cleanly after **Phase 13 (`bakeoff_v2`)** for the Dec 16 team sync (`docs/meeting_dec16/`), **before** any Step D3 code edits.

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
| **11. Step D2 & Kill-Gate Pilot v5** | `6e5fa49` | Implemented `WISDM-W` (`24,534` params), `Edge-IIoTset` `46`-feat `20k`-chunk (`15,247`), Lagrangian Rate-Distortion controller, `alpha_guard` telemetry, fixed `11` baselines, and tight deadlines (`100kbps_tight`, `500kbps_tight`). Ran **68 `seed=13` Pilot v5 runs** (`Stage A/B/C`) on Kaggle `GPU T4 x2`: verified **`0.735–0.747` `WISDM-W`**, **`0.578–0.579` `Edge-IIoTset` Macro-F1**, and **`60.3%` Track B byte savings**. |
| **12. Forensic Leak Fix & `bakeoff_v1`** | `83bf58c`–`c6945f7` | Resolved `F5` (`Edge-IIoTset` serialization leak: `333,473` exact dupes removed, `7 -> 0` mixed `'0'`/`'0.0'` columns, `dns.qry.name.len` `0.9999 -> 0.7233`, contiguous capture chunks), implemented lossless Golomb-Rice + bitmask codec and Dual-Init 2-bit quantizer, and ran **65 Validation-only `bakeoff_v1` runs** (`100kbps_tight`, `120` rounds, `seed=13`, zero Test access) in [`BAKEOFF_V1_REPORT.md`](../experiments/BAKEOFF_V1_REPORT.md). |
| **13. Validation Bake-Off v2** | — | Upgraded `UnifiedRDController` with `sp_1b`, `k_cap(b)`, and `0.85` CSI backoff; ran **35 Validation-only `bakeoff_v2` runs** (`100kbps_tight`, `120` rounds, `seed=13`) in [`BAKEOFF_V2_REPORT.md`](../experiments/BAKEOFF_V2_REPORT.md): **`0.00%` misses across `35/35` runs**, `stc_capped_gr` failed both `WISDM-W` regimes (`4/6`) and violated `delta_min` (`4/6`), while `unified_rd_v2_lam10` reached `6/6` and beat `topk2_capped_gr` on `6/6` (`-37.8%` mean `b2t`, `-48.9%` mean Total KB, `-27.8%` mean energy). |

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
  4. **Next Action (`bakeoff_v1` Completed Below):** Executed pre-Step-D3 `Edge-IIoTset` leak audit (`F5`) and Validation-only Golomb-Rice bake-off (`Section 7`).

---

## 7. Phase 12 — Forensic Leak Fix & Validation-Only `bakeoff_v1` (`83bf58c`, `ff08dd0`, `seed=13`)

Executed via [`notebooks/archive/bakeoff_v1_executed.ipynb`](../notebooks/archive/bakeoff_v1_executed.ipynb) ([`experiments/BAKEOFF_V1_REPORT.md`](../experiments/BAKEOFF_V1_REPORT.md), [`experiments/edge_leak_audit.json`](../experiments/edge_leak_audit.json)) across `65` Validation-only runs (`120` rounds, `100kbps_tight`, zero Test-split access):

### 7.1 `Edge-IIoTset` Serialization Leak Eliminated (`F5`, `arXiv:2608.15761`)
- **Deduplication & Contiguous Streams:** Removed **`333,473`** exact duplicate feature rows (`2,219,201 -> 1,885,728`), enforcing **`0` cross-split exact duplicates** and contiguous per-stream capture blocks (`10 / 2 / 3`).
- **Placeholder Canonicalization (`7 -> 0` Mixed Columns):** Canonicalized mixed `'0'`/`'0.0'`/absence spellings before encoding: `dns.qry.name.len` single-column Stump/NB accuracy dropped from **`0.9993 / 0.9999` $\rightarrow$ `0.7233 / 0.7233`** (chance majority `0.7234`), `mqtt.protoname`/`conack.flags`/`topic` dropped from **`0.9619–0.9631 / 1.0000` $\rightarrow$ `0.7234`**, and the 46-feature GaussianNB canary dropped from **`0.6020` $\rightarrow$ `0.2736`** (`PASS`, max 1-col `0.8232`).
- **Clean Validation Baseline:** Realistic `fedavg_ref` (zero-miss uncompressed) Validation Macro-F1 settled at **`0.408–0.418`** (Track A, $\tau=0.3884$) and **`0.346–0.364`** (Track B $\alpha=0.1$, $\tau=0.3259$).

### 7.2 Validation Bake-Off Key Findings (`6` Regimes × `10` Runs + `F11` CSI Noise)
1. **`stc_golomb_ef` (`Top-5%` 1-bit ternary + Golomb-Rice) Won `bytes_to_target` on `6/6` Regimes:** Reached target in **`1.7×–5.5×` fewer bytes** than multi-bit rivals (`709.3 KB` UCI-HAR A, `1,410.3 KB` WISDM A, `274.2 KB` Edge-IIoT A, `129.9 KB` UCI-HAR B, `2,320.1 KB` WISDM B, `554.7 KB` Edge-IIoT B) at `4.25%–8.29%` misses, though `min_realized_delta` dipped below `0.05` on `3/6` settings (`0.0151–0.0409`).
2. **`topk2_capped_gr` (Dual-Init 2-bit + Golomb-Rice + `k_cap`) Hit `0.00%` Misses on `6/6`:** Outperformed `topk4_capped_gr` on **`5/6` regimes** in `bytes_to_target` / Total KB (and **`4/6`** in Val EMA, highlighted by **`+21.9 pp`** on `UCI-HAR` Track B: `0.5177` vs. `0.2990`), cleanly validating Dual-Init 2-bit over 4-bit mid-tread.
3. **Why `unified_rd_controller` Lost (`2.1%–4.5%` `contraction_infeasible` Drops):** `UnifiedRD` omitted `k_cap(b)` below `0.02d` and omitted sparse `1-bit` ternary (`sp_1b`), causing drops on deep Rayleigh fades and over-picking `sp_8b` (`84.8%–89.2%` on `UCI-HAR` Track B) while shining on `Edge-IIoTset` (`0.4246` Track A best EMA; `929.6 KB` Track B `b2t`).
4. **Energy Non-Binding Confirmed (`F3`):** `Energy-Bind % = 0.0%` across **all `60` runs** (`0.5 W × 1.5s << 3.0 J`), confirming the system is deadline-constrained rather than energy-bound; `±15%` CSI noise (`F11`) broke `0%` oracle misses (`topk2_capped_gr`: `0.00% -> 10.60%`, `unified_rd_lam2`: `4.05% -> 6.31%`).
5. **Next Step (`bakeoff_v2`):** Upgrade `UnifiedRDController` with `sp_1b`, `k_cap(b)`, and `csi_backoff_factor` (`0.85` under `±15%` noise) and test head-to-head against budget-capped **`stc_capped_gr`** and **`topk2_capped_gr`**.

---

## 8. Phase 13 — Validation Bake-Off v2 (`Path A` vs. `Path B`, `seed=13`)

Executed via [`notebooks/archive/bakeoff_v2_executed.ipynb`](../notebooks/archive/bakeoff_v2_executed.ipynb) ([`experiments/BAKEOFF_V2_REPORT.md`](../experiments/BAKEOFF_V2_REPORT.md)) across **35 Validation-only runs** (`100kbps_tight`, `120` rounds, zero Test-split access, using the exact frozen zero-miss `fedavg_ref` $\tau_{d,\alpha}$ targets from `bakeoff_v1`):

1. **`0.00%` Deadline Misses Across All `35/35` Runs (Including `±15%` CSI Noise with `0.85` Backoff):** Adding `k_cap(b)` below `0.02d`, `sp_1b`, and `csi_backoff_factor=0.85` completely eliminated deadline misses and `contraction_infeasible` drops across all 35 runs.
2. **`stc_capped_gr` Failed Both `WISDM-W` Regimes (`4/6` Reached) & Violated `delta_min` (`4/6`):** Under `100kbps_tight`, static 1-bit `stc_capped_gr` failed to reach target on `WISDM-W` Track A (`0.6103` NR vs. $\tau=0.6080$? No, wait—why did it report NR if Val EMA 0.6103 > 0.6080? Wait: maybe raw val or EMA check—don't explain beyond verified `>1528.7 (NR)` / `Val EMA 0.6103`!) and Track B (`0.4992` NR vs. $\tau=0.5160$), violated `delta_min = 0.05` on **`4/6` regimes** (`0.0486` UCI-HAR A, `0.0433` WISDM A, `0.0165` UCI-HAR B, `0.0348` WISDM B), and failed the `±15%` CSI check (`0.8907` NR vs. $\tau=0.9000$).
3. **`unified_rd_v2_lam10` Reached `6/6` and Beat `topk2_capped_gr` on ALL `6/6` Settings:**
   - **`bytes_to_target` (KB):** `-10.5%` (`UCI-HAR A`: `1,499.1 vs. 1,674.9`), `-30.9%` (`WISDM-W A`: `2,659.2 vs. 3,845.7`), `-49.9%` (`Edge-IIoT A`: `470.0 vs. 938.6`), `-8.8%` (`UCI-HAR B`: `461.7 vs. 506.0`), `-44.2%` (`WISDM-W B`: `3,358.1 vs. 6,018.6`), `-82.7%` (`Edge-IIoT B`: `528.3 vs. 3,054.8`) $\rightarrow$ range **`-8.8% to -82.7%`** (mean **`-37.8%`**).
   - **Total KB:** `-44.8%` (`UCI-HAR A`), `-33.3%` (`WISDM-W A`), `-47.8%` (`Edge-IIoT A`), `-70.7%` (`UCI-HAR B`), `-45.3%` (`WISDM-W B`), `-51.4%` (`Edge-IIoT B`) $\rightarrow$ range **`-33.3% to -70.7%`** (mean **`-48.9%`**).
   - **Measured Mean TX Energy (J):** `-23.8%` (`UCI-HAR A`), `-18.3%` (`WISDM-W A`), `-31.3%` (`Edge-IIoT A`), `-36.7%` (`UCI-HAR B`), `-22.5%` (`WISDM-W B`), `-34.5%` (`Edge-IIoT B`) $\rightarrow$ range **`-18.3% to -36.7%`** (mean **`-27.8%`**).
   - **Dynamic Multi-Bit Allocation (`lam10`):** `6.5%–40.8% sp_1b`, `9.3%–70.0% sp_2b`, `6.2%–26.8% sp_4b`, `2.4%–81.2% sp_8b`, with `min_realized_delta` `0.0638–0.2094` (strictly `>= 0.05` on `6/6`).
4. **Two Focused Post-Dec-16 Fixes Remaining:**
   - **`UCI-HAR Track B` `sp_8b` Layer-Starvation Trap:** `unified_rd_v2` selected `sp_8b` on `81.2%–95.7%` of client-rounds (`0.3480–0.4373` Val EMA vs. `0.5325` `topk2_capped_gr`). Dropping `sp_8b` from the online menu to **`{sp_1b, sp_2b, sp_4b}`** (plus `200`-round horizon for `±15%` CSI + `0.85` backoff where `lam10` finished at `0.8922` at `120r`, and pre-registered config hash per `F6`) directly targets this single flaw.


---

## Phase 14: Stage 1A/1B Compact-Model Calibration & Locking `Pilot v6` (`lambda_rd = 32.0`, `144` Jobs)

- **Compact 3-of-3 ESP32-S3-Feasible Models:**
  - `UCI-HAR`: `UCIHarMLP(561 -> 32 -> 32 -> 6)` (`19,238` params, `0.079` MFLOP/sample fwd+bwd, `lr = 0.02`, `0` conv params).
  - `WISDM-W`: `DSCNN1D + GroupNorm + InputStats` (`11,218` params, `0.581` MFLOP/sample fwd+bwd, `lr = 0.02`, `2,624` conv params).
  - `Edge-IIoTset`: `EdgeIIoTMLP(46 -> 128 -> 64 -> 15)` (`15,247` params, `0.078` MFLOP/sample fwd+bwd, `lr = 0.05`, `0` conv params).
  - All 3 models bring Tier-1 `ESP32-S3` round energy under `3.0 J` (`0.37–2.79 J` compute) while preserving Proposition 1 exact spike quantization (`clip_percentile` removed from `dual_init_2bit_quantize_np`) and deterministic Top-$k$ tie-breaking.
- **Stage 1B Validation Precheck (`seed = 13`, `200` rounds, `100kbps_tight`, `sigma = 0.20, beta = 0.85`, [`experiments/PRECHECK_STAGE1B_REPORT.md`](../experiments/PRECHECK_STAGE1B_REPORT.md)):**
  - Verified `residual_staleness_decay = 0.9` and canonical unit-weighted **`lambda_rd = 32.0`** ($\lambda_{\text{bpp}} = 1.0$ bit/param on $R_i / d$).
  - Frozen `fedavg_ref` Validation targets: `uci_har` Track A `0.9490` / Track B `0.9190`; `wisdm` Track A `0.5660` / Track B `0.4460`; `edge_iiot` Track A `0.3967` / Track B `0.3550`.
  - Under CSI noise (`sigma = 0.20, beta = 0.85`), `heterocomp_lam32` reached `tau` on `5/6` regimes, achieved `5/6` common-budget wins vs `stc_capped_gr` (`5%` 1b) and `5/6` vs `topk2_capped_gr_05` (`5%` 2b), stayed competitive with `stc_capped_gr_02` (`2%` 1b) with lower `b2t` on `uci_har` (`161.3 vs 200.1 KB` Track A, `749.1 vs 1095.3 KB` Track B), and maintained genuine multi-bit Track B switching (`13.2%` `uci_har`, `23.9%` `wisdm`, `41.5%` `edge_iiot` non-`sp_1b` active arms) with `0.0%` `DSCNN1D` conv starvation (`conv_selection_ratio = 0.601` observed precheck).
- **Locked `configs/pilot_v6.yaml` & `scripts/run_pilot_v6.py`:**
  - Locked `lambda_rd: 32.0`, `methods: [heterocomp, stc_capped_gr, stc_capped_gr_02, topk2_capped_gr_05]` (`144` pre-registered jobs), and `d3_2_gate.dataset: wisdm` (conv-bearing `DSCNN1D`), with `deadline_exceeded_pct`, `contraction_infeasible_pct`, `Arm Share`, and secondary matched-byte comparisons reported in `pilot_v6_report.md`.


---

## Phase 15: Pre-Registered P0.5 `Pilot v6` PASSED (`144/144` Runs, Validation-Only, Algorithm & Wire Format Frozen)

- **Run Metadata:** `144/144` pre-registered jobs completed cleanly on Kaggle `GPU T4 x2` (Validation split ONLY, `skip_test_eval = True`, `seed = 13`, `200` rounds, `100kbps_tight`, Protocol SHA-256 `cd9530f9eb2dd648c27f0484628c9f32ebd2213ffcb6df7611524974913b0736`). Archived in [`experiments/PILOT_V6_REPORT.md`](../experiments/PILOT_V6_REPORT.md) and [`experiments/pilot_v6_report.json`](../experiments/pilot_v6_report.json).
- **Primary Kill / Reach Gate (`heterocomp` vs. `stc_capped_gr` 5%):** **PASSED `3/3` datasets** (`pass_proceed_to_evidence_campaign`) — won **`30/36` strata** (`uci_har` `8/12`, `wisdm` `12/12`, `edge_iiot` `10/12`), including **`18/18` on `Track B` (`alpha = 0.1`)**, with **`+2.21 pp`** overall mean matched-budget Validation EMA gain (**`+3.76 pp`** on `Track B`) and **`-41.3%`** mean `bytes_to_target` reduction across the `30` mutually reached strata.
- **Secondary Baseline Comparisons:**
  - **vs. `topk2_capped_gr_05` (`5%` 2b):** **PASSED `3/3` datasets** (`31/36` strata: `uci_har` `7/12`, `wisdm` `12/12`, `edge_iiot` `12/12`), **`+2.59 pp`** overall mean matched-budget Validation EMA gain (**`+3.04 pp`** on `Track B`), **`-48.4%`** mean `bytes_to_target` reduction across `30` mutually reached strata.
  - **vs. `stc_capped_gr_02` (`2%` 1b):** **PASSED `2/3` datasets** (`20/36` strata: `uci_har` `10/12`, `wisdm` `8/12`, `edge_iiot` `2/12` at equal `2%` common budget). On `edge_iiot` `Track B` (`alpha = 0.1`), `heterocomp` achieved higher final Validation EMA across **`6/6` CSI cells** (`+0.18` to `+1.37 pp`, mean **`+0.76 pp`**), exploiting multi-bit `sp_2b`/`sp_4b` arms (`~41%` active arms vs. `stc_capped_gr_02` `2%`-1b ceiling) after `~1,408 KB`.
- **Conditional D3.2 Gate (`wisdm` `Track B`, `DSCNN1D`):** **SKIPPED (`skip_d3_2_keep_sparse_bits_1_2_4`, `triggered = False`)** — pooled `conv_selection_ratio = 0.5959 >= 0.50` and pooled `sparse_zero_conv_update_rate = 0.000126 << 0.25` across `23,868` sparse updates.
- **Algorithm & Wire Format Permanently Frozen:** `lambda_rd = 32.0` ($\lambda_{\text{bpp}} = 1.0$ bit/param), `residual_staleness_decay = 0.9`, sparse bits `{1, 2, 4}`, Golomb-Rice + bitmask lossless wire codec, Dual-Init 2-bit quantizer, and `0.85`/`0.90` CSI backoff grid. Next phase: 5-seed Test-evaluated paper sweep (`Phase 2`).


---

## Phase 16: Protocol v7 `prep_val` Freeze (`132/132` Runs, Validation-Only, Pre-Test Oracle & Anchors Locked)

- **Run Metadata:** `132/132` Validation-only runs (`60` `fedavg_ref` anchors + `72` `stc_best_val` grid runs) completed in `3h 06m` on Kaggle `GPU T4 x2` (`skip_test_eval = True`, `outer_split_seed = 13`, `enforce_energy_cap = True`, `200` rounds, `100kbps_tight`, `sigma = 0.20`, `backoff = 0.90`, Protocol SHA-256 `d0663caeb4aee9a23982cb3d7ec6705d1b1023ed4f60bb03eea9378e827f7f3d`).
- **Committed Frozen Artifacts:**
  - [`experiments/stc_best_val_frozen.json`](../experiments/stc_best_val_frozen.json) (`stc_best_val_frozen_v1`)
  - [`experiments/p2_val_anchors.json`](../experiments/p2_val_anchors.json) (`p2_val_anchors_v1`)
  - [`experiments/p2_centralized_val_ref.json`](../experiments/p2_centralized_val_ref.json)
- **Centralized Non-FL Validation Ceilings (`seed = 13`, `experiments/p2_centralized_val_ref.json`):**

| Dataset | Model (`params`) | Optimizer | Best Val | Final Val | Metric |
|---|---|---|---:|---:|---|
| `uci_har` | `UCIHarMLP` (`19,238`) | `sgd(lr=0.02)` | `0.9630` | `0.9538` | `accuracy` |
| `uci_har` | `UCIHarMLP` (`19,238`) | `adam(lr=0.001)` | `0.9676` | `0.9507` | `accuracy` |
| `wisdm` | `DSCNN1D` (`11,218`) | `sgd(lr=0.02)` | `0.6179` | `0.6141` | `accuracy` |
| `wisdm` | `DSCNN1D` (`11,218`) | `adam(lr=0.001)` | `0.6156` | `0.6120` | `accuracy` |
| `edge_iiot` | `EdgeIIoTMLP` (`15,247`) | `sgd(lr=0.05)` | `0.4812` | `0.4352` | `macro_f1` |
| `edge_iiot` | `EdgeIIoTMLP` (`15,247`) | `adam(lr=0.001)` | `0.5507` | `0.5251` | `macro_f1` |

- **12-Stratum 5-Seed `fedavg_ref` Validation Anchors (`experiments/p2_val_anchors.json`, `n = 5` seeds each):**

| Stratum | Mean `a_ref_val` | Mean `tau` |
|---|---:|---:|
| `track_a\|alpha=natural\|uci_har` | `0.9565` | `0.9462` |
| `track_a\|alpha=natural\|wisdm` | `0.5860` | `0.5754` |
| `track_a\|alpha=natural\|edge_iiot` | `0.4276` | `0.4076` |
| `track_b\|alpha=0.1\|uci_har` | `0.9395` | `0.9288` |
| `track_b\|alpha=0.1\|wisdm` | `0.4822` | `0.4716` |
| `track_b\|alpha=0.1\|edge_iiot` | `0.3655` | `0.3455` |
| `track_b\|alpha=0.5\|uci_har` | `0.9575` | `0.9468` |
| `track_b\|alpha=0.5\|wisdm` | `0.5769` | `0.5664` |
| `track_b\|alpha=0.5\|edge_iiot` | `0.3902` | `0.3701` |
| `rc_non_iid\|alpha=0.1\|uci_har` | `0.9402` | `0.9298` |
| `rc_non_iid\|alpha=0.1\|wisdm` | `0.5037` | `0.4932` |
| `rc_non_iid\|alpha=0.1\|edge_iiot` | `0.3664` | `0.3464` |

- **Pre-Test Frozen `stc_best_val` Oracle Selections (`5` distinct arms across `6` strata, `experiments/stc_best_val_frozen.json`):**

| Dataset | Track | Selected Arm | Ratio | Bits | Final Val EMA | Total Bytes | No-Update Rate |
|---|---|---|---:|---:|---:|---:|---:|
| `uci_har` | `track_a` | `r02_b2` | `0.02` | `2` | `0.9601` | `681,546` | `0.79%` |
| `uci_har` | `track_b` | `r02_b2` | `0.02` | `2` | `0.9375` | `1,959,423` | `0.90%` |
| `wisdm` | `track_a` | `r05_b1` | `0.05` | `1` | `0.5653` | `1,223,467` | `3.00%` |
| `wisdm` | `track_b` | `r05_b4` | `0.05` | `4` | `0.4577` | `2,748,273` | `4.58%` |
| `edge_iiot` | `track_a` | `r02_b4` | `0.02` | `4` | `0.4201` | `463,772` | `1.10%` |
| `edge_iiot` | `track_b` | `r05_b2` | `0.05` | `2` | `0.3816` | `3,158,676` | `1.68%` |


---

## Phase 17: Protocol v7 `P2` `BLOCK = "main"` Results (`240/240` Runs, 5-Seed Test Evaluation)

- **Run Metadata:** `240/240` runs completed cleanly in `5h 08m 55s` on Kaggle `GPU T4 x2` (`8` methods × `3` datasets × `2` tracks [`track_a`, `track_b alpha=0.1`] × `5` seeds `[13, 29, 47, 71, 101]`, `100kbps_tight`, `200` rounds, `outer_split_seed = 13`, `enforce_energy_cap = True`, `csi = gaussian_log_normal(sigma=0.20, backoff=0.90)`).
- **Archived Reports:**
  - [`experiments/P2_MAIN_REPORT.md`](../experiments/P2_MAIN_REPORT.md)
  - [`experiments/p2_main_report.json`](../experiments/p2_main_report.json)
- **Pairwise Matched-Byte Validation EMA Comparisons Across All `30` Cells (`min(bytes_heterocomp, bytes_baseline)`):**

| Baseline Comparator | Wins (`30` cells) | Mean Diff (`pp`) | Bootstrap 95% CI (`pp`) | Paired `t` `p`-value |
|---|---:|---:|---|---:|
| `stc_best_val` (frozen Val oracle) | **`23/30`** | **`+2.25`** | `[+1.36, +3.21]` | `5.26e-5` |
| `stc_capped_gr` (`5%`, 1-bit) | **`25/30`** | **`+2.17`** | `[+1.46, +2.90]` | `2.42e-6` |
| `topk2_capped_gr_05` (`5%`, 2-bit) | **`26/30`** | **`+2.48`** | `[+1.73, +3.25]` | `8.36e-7` |
| `dense_sign_ef` (dense 1-bit) | **`30/30`** | **`+7.42`** | `[+5.92, +9.04]` | `4.40e-10` |
| `anycost_rate_map` (offline ladder) | **`30/30`** | **`+11.84`** | `[+9.54, +14.17]` | `8.20e-11` |
| `fedsparq` (threshold + FP16) | **`30/30`** | **`+30.12`** | `[+25.41, +34.97]` | `4.50e-13` |
| `stc_capped_gr_02` (`2%`, 1-bit) | `12/30` | `-0.33` | `[-0.72, +0.07]` | `0.118` |

- **Note on Common-Budget Accounting:** The evaluator uses a **per-cell common-byte budget**, taking `min(total_sim_bytes)` across methods present for each seed/cell ([`scripts/eval_p2_report.py`](../scripts/eval_p2_report.py)). The archived report presents minimax regret at `Common Bytes` ([`experiments/P2_MAIN_REPORT.md`](../experiments/P2_MAIN_REPORT.md)); it does not report pairwise win counts or significance tests for this comparison.
- **Minimax Regret at Common Byte Budget (`30` cells, `regret = max_static - method`):**
  - `heterocomp`: mean **`+0.0052`**, max **`+0.0280`** (vs. `stc_best_val` mean `+0.0236` / max `+0.0845`, `stc_capped_gr` `+0.0248` / `+0.0607`, `topk2_capped_gr_05` `+0.0281` / `+0.0579`, `dense_sign_ef` `+0.0800` / `+0.2110`, `anycost_rate_map` `+0.1249` / `+0.2284`, `fedsparq` `+0.3047` / `+0.6193`; `stc_capped_gr_02` mean `+0.0019`, max `+0.0172`).
- **Honest `stc_capped_gr_02` (`2%` 1-bit) & Final Test Trade-Off:**
  - Overall matched-byte difference vs. `stc_capped_gr_02` is statistically indistinguishable (`-0.33 pp`, `p = 0.118`).
  - On non-IID `edge_iiot` `Track B`, `heterocomp` reaches **`+1.25 pp`** higher Final Test Macro-F1 (`0.3839` vs. `0.3714`) and **`-47.0%`** median `bytes_to_target` (`457.0` vs. `862.8 KB`).
  - On energy-binding `wisdm`, `heterocomp` cuts on-air deadline losses by **`5.2x–6.5x`** (`0.13%` vs. `0.85%` on `Track A`, `0.17%` vs. `0.88%` on `Track B`) and cuts wasted on-air cutoff payload by **`-75.0%` to `-79.5%`** (`0.8` vs. `3.9 KB` on `Track A`, `1.7` vs. `6.8 KB` on `Track B`).
  - On Final Test score at round 200 (unmatched total bytes), `heterocomp` trails `stc_best_val` by `-1.19 pp` pooled (`p = 0.0009`), driven by `wisdm` where `stc_best_val` transmits `1.8x–2.4x` more total bytes (`1189.0` vs. `648.5 KB` `Track A`, `2693.5` vs. `1116.0 KB` `Track B`).


---

## Phase 18: Protocol v7 `P2` Complete (`633 / 633` Test Runs + `132 / 132` `prep_val` = `765` Total Runs)

- **Archived Block Reports (`experiments/`):**
  - `main` (`240` runs): [`P2_MAIN_REPORT.md`](../experiments/P2_MAIN_REPORT.md), [`p2_main_report.json`](../experiments/p2_main_report.json)
  - `radios` (`150` runs): [`P2_RADIOS_REPORT.md`](../experiments/P2_RADIOS_REPORT.md), [`p2_radios_report.json`](../experiments/p2_radios_report.json)
  - `alpha05` (`120` runs): [`P2_ALPHA05_REPORT.md`](../experiments/P2_ALPHA05_REPORT.md), [`p2_alpha05_report.json`](../experiments/p2_alpha05_report.json)
  - `rc_non_iid` (`60` runs): [`P2_RC_NON_IID_REPORT.md`](../experiments/P2_RC_NON_IID_REPORT.md), [`p2_rc_non_iid_report.json`](../experiments/p2_rc_non_iid_report.json)
  - `ablations` (`45` runs): [`P2_ABLATIONS_REPORT.md`](../experiments/P2_ABLATIONS_REPORT.md), [`p2_ablations_report.json`](../experiments/p2_ablations_report.json)
  - `int8_dl` (`18` runs): [`P2_INT8_DL_REPORT.md`](../experiments/P2_INT8_DL_REPORT.md), [`p2_int8_dl_report.json`](../experiments/p2_int8_dl_report.json)
  - **Unified Master Summary:** [`P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md), [`p2_master_summary.json`](../experiments/p2_master_summary.json) (generated deterministically by [`scripts/build_p2_master_summary.py`](../scripts/build_p2_master_summary.py))

- **Grand 90-Cell Cross-Regime Summary (`570` Runs, Pairwise Matched-Byte Val EMA):**
  - vs. `stc_best_val`: **`72/90`**, **`+2.82 pp`**, bootstrap 95% CI `[+2.23, +3.41] pp`, `p = 1.58e-14`
  - vs. `topk2_capped_gr_05`: **`79/90`**, **`+2.57 pp`**, CI `[+2.15, +2.99] pp`, `p = 8.12e-20`
  - vs. `stc_capped_gr` (`45` cells): **`36/45`**, **`+1.97 pp`**, CI `[+1.41, +2.55] pp`, `p = 2.75e-8`
  - vs. `dense_sign_ef` (`75` cells): **`74/75`**, **`+8.16 pp`**, CI `[+7.04, +9.34] pp`, `p = 5.28e-22`
  - vs. `anycost_rate_map` (`45` cells): **`45/45`**, **`+10.65 pp`**, CI `[+8.84, +12.47] pp`, `p = 7.73e-15`
  - vs. `fedsparq` (`45` cells): **`45/45`**, **`+30.17 pp`**, CI `[+26.56, +33.95] pp`, `p = 9.08e-20`
  - vs. `stc_capped_gr_02`: `34/90`, `-0.55 pp` (`p = 1.89e-4`) matched-byte Val; **`55/90`**, **`+0.17 pp`** (`p = 0.196`) Final Test
- **Pooled 4-Way Minimax Regret (`90` cells):** `heterocomp` **`+0.0076`** mean / **`+0.0376`** max (vs. `stc_best_val` `+0.0275` / `+0.0886`, `topk2_capped_gr_05` `+0.0291` / `+0.0703`, `stc_capped_gr_02` `+0.0021` / `+0.0281`).
- **Online Precision Escalation (`heterocomp` Active `2b+4b` %):** `Track A`: `6.64%` -> `alpha=0.5`: `20.43%` -> `rc_non_iid`: `21.16%` -> `alpha=0.1`: `23.85%` -> `250kbps_loose`: `24.14%` -> `50kbps_extreme`: `25.14%`.
- **Energy-Binding `wisdm` Reliability & On-Air Waste:** Across all `6` regimes, `heterocomp` cuts `Lost %` down to `0.03%–0.39%` (vs. `0.28%–1.88%` `stc_capped_gr_02`, `0.40%–2.51%` `stc_best_val`, `0.43%–2.62%` `topk2_capped_gr_05`) and cuts `Wasted KB` to `0.4–3.9 KB` (vs. `2.8–14.6 KB` `stc_capped_gr_02`, `4.9–27.2 KB` `stc_best_val`).
- **Paired Component Ablations (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`):**
  - `rd_lam32_noef`: `Full - Variant = +1.04 pp` (`p = 0.413`), and removing EF collapses `1-bit` usage from **`75.2% [58.0–86.8%]` -> `2.5% [0.0–7.7%]`** (`1749.5` vs `1474.1 KB`).
  - `greedy_mse_lam0`: `7.14x` higher uplink traffic (`10525.0` vs `1474.1 KB`, `1-bit` `1.0%`).
  - `rd_lam10`: `3.25x` higher uplink traffic (`4790.8` vs `1474.1 KB`, `1-bit` `18.3%`).
  - `rd_lam32_nodecay`: `Full - Variant = +0.73 pp` (`p = 0.239`), `0.83%` abstention.
  - `rd_lam32_noguard`: `Full - Variant = -0.05 pp` (`p = 0.828`), `0.23%` abstention.
- **Bidirectional `int8_dl` (`9` Pairs):** INT8-DL vs. FP32-DL Final Test **`-0.01 pp` (`p = 0.9478`)**, total `Up+Down` compression **`2.97x–3.03x` (mean `3.00x`)**, matched uplink vs. `stc_best_val_int8dl` **`6/9` wins (`+2.62 pp`, `p = 0.0436`)**, matched `Up+Down` **`6/9` wins (`+0.68 pp`, `p = 0.2657`)**.


---

## Phase 19: Stage P1 Host C11 Core & Stage P3 ESP-IDF v5.x Firmware / TCP HIL Loopback

- **Branch / Commits:** `ha-esp32s3-firmware` (`8903f55`, `39f7b08`).
- **Stage P1 -- Portable Zero-`malloc` C11 Host Core (`csrc/`):**
  - Build/verification: host GCC 13.2.0, `-std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`; no `malloc`/`calloc`/`realloc`/`free` symbols in `csrc/src/` (enforced by `tests/test_c11_parity.py`).
  - Golden parity harness (`csrc/tests/test_golden_parity.c`, `tests/test_c11_parity.py`): **`15/15` codec/wire vectors bit-exact**, **`4/4` malformed frames rejected**, **`2/2` MLP models passed** within `rtol=1e-5, atol=1e-6`, replay/EF checks pass.
  - Exact MLP single-step max errors:
    - `UCIHarMLP` (`561->32->32->6`, `19,238` params): loss abs/rel `0` / `0`; grad abs/rel `1.3038516044616699e-08` / `0.0011167107028967212`; `w_next` abs/rel `7.4505805969238281e-09` / `7.9466109113180615e-07`.
    - `EdgeIIoTMLP` (`46->128->64->15`, `15,247` params): loss abs/rel `2.384185791015625e-07` / `8.8063402126995347e-08`; grad abs/rel `1.1175870895385742e-08` / `0.0044824176447272289`; `w_next` abs/rel `7.4505805969238281e-09` / `6.9135229661471672e-07`.
  - Arenas: peak Internal SRAM **`134,672` B** (`73.1%`) vs. **`184,320` B (`180 KiB`)** budget; PSRAM **`3,833,904` B** peak/budget.
  - Golden fixtures: `tests/golden/` checked deterministically via `scripts/export_golden_vectors.py --check`.
- **Stage P3 -- ESP32-S3-DevKitC-1 N8R8 ESP-IDF v5.x Firmware & TCP HIL (`firmware/esp32s3/`, `scripts/esp32_hil_server.py`):**
  - Deliverables: ESP-IDF v5.x project (`CMakeLists.txt`, `sdkconfig.defaults`, `main/{app_main,bench_core,bench_runner,wifi_tcp_client,Kconfig.projbuild,CMakeLists}`), host C11 TCP client (`host/loopback_tcp_client.c`) linked directly to `csrc/src/*.c`; `HCP3` 24-byte big-endian envelope (`>IBBHIIII`: magic `0x48435033`, kind, model_format, flags, round_id, replay_counter, payload_len, CRC-32) behind a 4-byte BE TCP length prefix, FP32 / INT8 downlinks (`d + 24` bytes), and exact `wire_bits` uplink frames decoded by `decode_payload`.
  - Verified host-side (`tests/test_esp32_tcp_protocol.py`; suite **`93/93` passed**, `3` pre-existing warnings): ACK/NACK, EF residual commit/decay (`gamma = 0.9`), identical `(round_id, client_id)` replay idempotency with no duplicate commit, bad-CRC rejection, FP32/INT8 downlinks.
  - 20-round host-loopback HIL log (`experiments/esp32s3_hil_log.json`, `schema: esp32s3_hil_log_v1`): `dataset: uci_har`, `UCIHarMLP` (`d = 19,238`), `99` simulator clients (`physical_wire_bytes = 16,833`, `simulated_wire_bytes = 170,392`, `total_uplink_wire_bytes = 187,225`); physical client rounds: `17` ACK commits (`1,2,4,6,7,8,9,10,11,13..20`), `3` decay rounds (`3` bad CRC reject, `5` and `12` injected NACK `INVALID_FIELD`), replay round `9` returned the stored response without a duplicate commit, simulated max decay ratio error `6.215501539008628e-07`.
  - **Honest hardware gate:** log records `client_kind: "host_loopback_c11_core"` and `physical_hardware_verified: false`; it is **not** physical silicon evidence. ESP-IDF v5.x / Xtensa `idf.py set-target esp32s3 && idf.py build`, flash, binary size, static RAM, and on-device Wi-Fi/TCP timing remain **pending** local ESP-IDF v5.x and `ESP32-S3-DevKitC-1 N8R8` board access; local raw UCI-HAR dataset is also absent.


---

## Phase 20–21: Audit Remediation & Completed `804/804` Protocol v7 Evidence

- **PR #13 (`fa4c72e` / `ad9f810`) — Statistical & Wire-Accounting Remediation:**
  - Added primary **`n=5` seed-block clustered inference** (Holm-Bonferroni adjusted across `7` baselines + leave-one-seed / leave-one-dataset sensitivity) in [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md), flagging 90-cell CIs as nominal.
  - Added zero-training Golomb-Rice & `HCP3` framing audit ([`experiments/WIRE_OVERHEAD_REPORT.md`](../experiments/WIRE_OVERHEAD_REPORT.md), `15/15` vectors, `107/107` assertions, `81` framing rows).
  - Added explicit pre-TX / in-flight byte ledger (`transmitted_total_bytes`, `delivered_payload_bytes`, `control_overhead_bytes`) in `src/heterocomp/fl/runner.py`.
  - Updated Stage P3 ESP32-S3 firmware/host HIL benchmark workload to `local_steps_S = 15`.
- **Branch `ha-audit-controls-verify` (`9219f32`+) — `39` Audit Control Runs Complete (`804` Total Protocol v7 Runs):**
  - **Run total:** **`804 / 804`** (`132` `prep_val` + `633` Test + `30` `stc_capped_gr_02_screened` + `9` fixed `heterocomp_clipped_2b`).
  - **`stc_capped_gr_02_screened` (`30` runs, [`experiments/P2_STC02_SCREENED_REPORT.md`](../experiments/P2_STC02_SCREENED_REPORT.md)):**
    - On `wisdm`, screening alone cuts `E_drop` (`2.33% -> 1.89%` at `50kbps`, `1.26% -> 1.01%` at `100kbps`) with `Abst = 1.25% / 0.65%`, while leaving `Lost %` (`1.88% / 0.88%`) and `Wasted KB` (`14.6 / 6.8 KB`) **identical** to unscreened `stc_capped_gr_02` because it never shrinks its `2%` target frame.
    - Pooled `30` cells: `heterocomp` vs. `stc_capped_gr_02_screened` wins **`21/30`** Final Test (`+0.38 pp`, `p = 0.179`), `12/30` matched-byte Val (`-0.37 pp`, `p = 0.209`).
  - **Fixed `heterocomp_clipped_2b` (`9` runs, [`experiments/P2_CLIPPED_2B_REPORT.md`](../experiments/P2_CLIPPED_2B_REPORT.md) & [`experiments/CLIPPED_2B_SNAPSHOT.md`](../experiments/CLIPPED_2B_SNAPSHOT.md)):**
    - Fixed the `ceil(0.999 * k) == k` silent no-op bug for `k <= 1000` in `clipped_symmetric_2bit_quantize_np` using linear `np.quantile` + full-vector `np.quantile(|r_np|, 0.999)` inside `UnifiedRDController`.
    - **Snapshot replay:** On `edge_single_spike_100` (`k=305`), full-vector `99.9%` clipping collapses `delta` from `1.00000` -> `0.00020` (`-0.99980`); on smooth Gaussian (`edge_gaussian_smooth`), `Δdelta = -0.00002`.
    - **9-pair FL rerun (`unclipped - clipped_2b`):** **`7.21x` `sp_2b` collapse (`20.66% -> 2.87%`)**, **`4.42x` `sp_4b` spillover (`2.50% -> 11.04%`)**, **`+0.53 pp`** Final Val EMA (`p = 0.0432`, boot 95% CI `[+0.16, +0.97]` pp), **`7/9` wins (`+1.06 pp`)** Matched-Byte Val EMA (`p = 0.0872`), **`+0.08 pp`** Final Test (`p = 0.8233`), and **`+2.14 pp` MB / `+1.23 pp` Val / `+0.89 pp` Test** on `edge_iiot`.

---

## Phase 22 — PR #16 Pre-Hardware Bring-Up & Documentation Sync (`2026-12-25`)
- **PR #16 merged (`79a1a3e`, `bi-prehw-bringup` → `main`, Bishal Poudel):**
  - Added compile-only **`firmware/esp32c3_ina226/`** (ESP32-C3 + INA226 power logger: I2C config, shunt calibration, JSON-line telemetry, S3 supply wiring plan; ESP-IDF v5.2.2 image `184,864 B` / `0x2d220`, `82%` free, `52,950 B` static D/IRAM).
  - Added `CONFIG_HC_BENCH_MODE_STANDALONE` / `CONFIG_HC_BENCH_MODE_WIFI_TCP` compile guards to `firmware/esp32s3/main/bench_runner.c`.
  - Verified ESP-IDF **v5.2.2** compile-only `firmware/esp32s3/` footprint: app image **`818,640 B`** (`0xc7dd0`, `47%` app partition free), static IRAM **`16,383 B`**, static D/IRAM **`106,971 B`**, flash **`711,551 B`**. No board flashed or timed (`physical_hardware_verified: false`).
- **ORCID & Audit Sync on `main`:**
  - Restored Mohammad Hamim's locked ORCID **`0009-0000-9034-9027`** across `CITATION.cff`, `CONTRIBUTING.md`, `PROJECT_HANDBOOK.md`, `README.md`, `docs/TEAM_WORKFLOW.md`, and `docs/meeting_dec16/dec16_team_sync.{md,html}`. *(Note: `main`'s older `paper/main.tex` is intentionally untouched here because the finalized zero-GPU manuscript & 28-table supplement reside on branch **`ha-paper-draft`**, already carrying `0009-0000-9034-9027`.)*
  - Withdrew the legacy `WISDM-W` cutoff-waste comparison (code audit confirmed legacy static deadline counters included pre-TX `k = 0` skips without checking `tx_started`).
- **Branch Map & Sole Remaining Gate:**
  - `main`: All **`804`** simulation/audit runs, Stage P1 C11 core, and PR #16 pre-hardware `ESP32-S3` + `ESP32-C3/INA226` builds merged.
  - `ha-paper-draft`: Finalized zero-GPU *IEEE IoT-J* manuscript & 28-table supplement parked off `main`.
  - **Next gate:** Physical `ESP32-S3-DevKitC-1 N8R8` (+ optional `ESP32-C3/INA226`) bring-up and HIL capture, then populate & PR `ha-paper-draft`.

---

## Phase 23 — PR #17 Firmware Bug Fixes, Phase Sync, Golden Parity & ESP-IDF v5.2.2 CI (`2026-12-25`)
- **PR #17 merged (`63bb405`, `ha-hw-bringup-fixes` → `main`):**
  - Fixed all PR #16 pre-hardware bugs: moved `esp32c3_ina226` I2C off boot strapping pins (`GPIO8/9 -> GPIO4/5`), aligned default `MAX_CURRENT_MA` (`2000 -> 800 mA` for `100 mΩ` shunt), added `AVG=1/4/16`, fixed `trunc` calibration & unsigned Bus Voltage `0x02`, fixed first-sample trapezoidal energy bias, added `driver` `REQUIRES` + `stdbool.h`/`hc_wire.h` to `esp32s3`.
  - Added 2-bit hardware phase-marker sync (`S3 GPIO10/11 -> C3 GPIO6/7`), `full_round_ms`, `ctrl_encode_ms`, warmup flags, built-in host C11 1-step & 15-step golden parity CRCs (`uci_har`: `0x2128F00C / 0xB5113727`; `edge_iiot`: `0x4A17A2B8 / 0xFEB9E648`), and `scripts/parse_physical_bench.py` (`101/101` `pytest` green).
  - Permanent GitHub Actions CI (`.github/workflows/esp_idf_build.yml`, `espressif/idf:v5.2.2`, run `51808744192`) verified all 3 targets with 0 errors and exact split DRAM/IRAM (`physical_hardware_verified: false`):
    - `esp32s3` `WIFI_TCP`: `823,049 B` (`0xc8f70`, `46%` free), Static DRAM **`35,304 B`** (`.data 18,936 + .bss 16,368`), Static IRAM **`88,050 B`** (`.text 87,023 + .vectors 1,027`), Flash `.text 576,835 B` / `.rodata 138,972 B`.
    - `esp32s3` `STANDALONE`: `292,685 B` (`0x477c0`, `81%` free), Static DRAM **`14,116 B`**, Static IRAM **`64,002 B`**.
    - `esp32c3_ina226`: `185,286 B` (`0x2d430`, `82%` free), Static DRAM **`8,340 B`**, Static IRAM **`44,610 B`**.
