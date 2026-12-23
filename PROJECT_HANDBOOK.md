# HeteroComp-FL — Project Handbook & Co-Author Onboarding Guide

> **Current Status (2026-12-22):** Protocol v7 **P2 Evidence Sweep is 100% Complete (`765/765` runs = `132` `prep_val` + `633` Test runs; `87/87` `pytest` passing, `31` `mypy`-clean files).** See [`docs/PROTOCOL_V7.md`](docs/PROTOCOL_V7.md) and [`experiments/P2_MASTER_SUMMARY.md`](experiments/P2_MASTER_SUMMARY.md). Next active stage: portable C11 core + physical `ESP32-S3-DevKitC-1 N8R8` firmware validation (`P1 -> P3`) and *IEEE IoT-J* manuscript assembly.

> **Purpose of This Document:** Standalone all-in-one reference for the **HeteroComp-FL** team (**Mohammad Hamim, Nurul Hakim Asif, Bishal Poudel, Vaskar Biswas**). Reading this single file gives every co-author the complete research context, architecture, historical progression, and onboarding checklist.

---

## Table of Contents
1. [Project Identity & Quick Facts](#1-project-identity--quick-facts)
2. [Research Problem & Locked Literature Gaps (122-Paper Audit)](#2-research-problem--locked-literature-gaps-122-paper-audit)
3. [HeteroComp-FL Technical Specification (Current Architecture)](#3-heterocomp-fl-technical-specification-current-architecture)
4. [Datasets, Models & Baselines Reference](#4-datasets-models--baselines-reference)
5. [Chronological Progress Log (Verified History Only)](#5-chronological-progress-log-verified-history-only)
6. [Repository Map & How to Run Locally / on Kaggle](#6-repository-map--how-to-run-locally--on-kaggle)
7. [Exact Pause Point & Step-by-Step Roadmap ("Where We Stopped & What We Do Next")](#7-exact-pause-point--step-by-step-roadmap-where-we-stopped--what-we-do-next)
8. [Co-Author Onboarding Checklist](#8-co-author-onboarding-checklist)

---

## 1. Project Identity & Quick Facts

- **Working Title:** *HeteroComp-FL: Deadline-Constrained Mixed-Precision Golomb-Coded Compression for Non-IID Federated IoT*
- **Plain-English Summary:** Federated learning (FL) lets smartwatches, microcontrollers, and IoT intrusion detectors collaboratively train a shared neural network without uploading raw user data. However, real IoT deployments mix slow microcontrollers (`ESP32-S3`) with single-board computers (`Raspberry Pi Zero 2 W`) and edge gateways over fading cellular/sub-GHz wireless links (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow`). Uncompressed updates miss deadlines, while static compression either misses deep fades or stalls under severe non-IID skew. **HeteroComp-FL** runs an online Mixed-Precision Rate-Distortion controller on each IoT client that adapts both Top-$k$ sparsity and coordinate bit-width ($b_i \in \{1, 2, 4\}$) using lossless Golomb-Rice + bitmask wire coding, respecting a hard CSI-backed uplink deadline ($T_{\max}$ with `0.85` CSI safety backoff) and contractive error feedback (`delta_min = 0.05`), while reporting uplink transmission energy (J) as a measured outcome.
- **Target Venue:** *IEEE Internet of Things Journal (IEEE IoT-J)* — **Single-Blind**, **Traditional Subscription (\$0 APC) route**, strict **$\le 8$ two-column IEEEtran pages** (**\$175/page** mandatory overlength charge beyond 8 pages; backup venue: *Elsevier Ad Hoc Networks*).
- **GitHub Repository:** [`https://github.com/md-hameem/HeteroComp-FL`](https://github.com/md-hameem/HeteroComp-FL) (`main` branch, MIT License for code, CC BY 4.0 datasets).
- **Publication Guardrails:** Mandatory **ORCID iD** for all 4 co-authors in ScholarOne & [`paper/main.tex`](paper/main.tex), transparent **IEEE PSPB AI-use disclosure** in Acknowledgments, and zero hallucinated metrics (every number traced to `runs/` & archived reports).

### Co-Author Roster

| Order | Author | Affiliation | Email | GitHub | Primary Track & Ownership | ORCID Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | **Mohammad Hamim** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `3820261041@bit.edu.cn` | [`@md-hameem`](https://github.com/md-hameem) | **Track 1:** Systems, Wireless, PyTorch FL Runner (`fl/runner.py`), Kaggle T4 x2 Runner, Real SBC Profiling | **DONE:** [`0000-0002-2503-4202`](https://orcid.org/0000-0002-2503-4202) |
| **2** | **Nurul Hakim Asif** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `3820261038@bit.edu.cn` | [`@Aatist`](https://github.com/Aatist) | **Track 4:** IEEE IoT-J 8-Page Manuscript, Schematics/Figures, 28–30 BibTeX Audit & Submission Pack | **DONE:** [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) |
| **3** | **Bishal Poudel** | School of Cyberspace Science and Technology, Beijing Institute of Technology, Beijing, China | `bishalpoudel607@gmail.com` | [`@theanxiuser`](https://github.com/theanxiuser) | **Track 2:** Compression Algorithm, Wire-Bit Accounting, RD Controller, Theory (`O(1/sqrt(T))`), Baselines | **DONE:** [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) |
| **4** | **Vaskar Biswas** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `vaskarstudy@gmail.com` | [`@Vaskar71`](https://github.com/Vaskar71) | **Track 3:** Leakage-Free Datasets (`UCI-HAR`, `WISDM-W`, `Edge-IIoTset`), Models (`<=25k`), Eval & Plots | **DONE:** [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) |

---

## 2. Research Problem & Locked Literature Gaps (122-Paper Audit)

Full evidence ledger: [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md).  
We audited a **122-PDF literature corpus** (`12` full-text inspected 2024–2026 papers, `50` analysis digests, `3` cross-refs, `57` unresolved non-inventoried PDFs) and indexed 23 methods (`M001–M023`) and 17 primary benchmarks (`R001–R017`).

### Locked Gaps (Do Not Drift)
- **Primary Gap (`G001` — Locked & Audit-Hardened):** No single-tier digital FL method lets resource-constrained IoT clients select **both** Top-$k$ sparsity $k_i$ and coordinate bit-width $b_i \in \{1, 2, 4\}$ **online on-device** under a lossless **Golomb-Rice + bitmask** wire codec to minimize distortion + wire cost subject to **hard wireless uplink deadlines ($T_{\max}$ with imperfect-CSI backoff)**, paired with runtime-verified contractive error feedback ($\delta_{\min} = 0.05$) and staleness decay under severe non-IID IoT skew (`F3` confirmed round energy is non-binding at `Energy-Bind = 0.0%`, so TX energy is logged strictly as a measured outcome).
- **Secondary Evaluation Gap (`G003` — Locked):** Prior adaptive wireless FL papers (`AnycostFL`, `STC`, `SQFL`, `JointSQ`, `ANC`, `FL-CATE`, `FedSparQ`, `FedAdaptQ`) evaluate predominantly on IID splits, small client counts, fixed bit-widths, or unrealistic byte proxies rather than leak-free multi-domain non-IID IoT sensor/IDS workloads (`UCI-HAR`, `WISDM-W`, `Edge-IIoTset`) under unified deadline-constrained wireless uplinks and physical **`ESP32-S3-DevKitC-1 N8R8` (`Edge-IIoTset`, partial 1-of-3 dataset scope)** hardware profiling (`F10`).
- **Rejected Gap (`G004` — Do Not Revive):** Server-side scalar $\sum p_i \gamma_i^t$ aggregation distortion compensation is already resolved via contractive error feedback (`Fed-EF`/`EF21-P`) + unbiased active-set aggregation.

### Differentiation Against Closest 2024–2026 & Canonical Baselines

| Method (`ID` / Venue) | Compression Scope | Constraint Handling | Error Feedback | Server Solver Needed? | Key Limitation vs. `HeteroComp-FL` |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **STC** (*IEEE TNNLS* 2020) | Fixed `Top-5%` + 1-bit ternary + Golomb-Rice | None natively (drops or caps `k`) | Yes | No | Static `1-bit` stalls on `WISDM-W` (`4/6` reached) & violates $\delta_{\min}$ (`4/6`) under `100kbps_tight` |
| **AnycostFL** (*ACM/IEEE*) | Offline rate-to-level map across discrete levels | Channel rate lookup | Varies | No | Offline rate map ignores online gradient tail vs. quantization sensitivity |
| **SQFL / JointSQ** | Joint sparsity + quantization over idealized wireless | Wireless rate allocation | Varies | Often | Idealized index cost or no Golomb-Rice + Dual-Init 2-bit runtime $\delta_{\min}$ contract |
| **FedRIC** (`M017`, `P059`) | Descending quant $b$ only (O-RAN AGD) | Hard 1 s deadline | No | Yes (O-RAN UA/CBA) | Requires hierarchical O-RAN controller; no sparsification or EF |
| **adaMC** (`M021`, *IEEE IoT-J* 2025) | FP32 sparsification (`L1-FTRL` aux nets) | None ($T_{\max}$ absent) | Auxiliary bias corr. | No | FP32 coordinates only; +2 MB aux-net memory overhead on MCU |
| **ANC** (`M018`, `P060`) | Fixed `10%` Top-$k$ + $n$-ary quant | Wireless delay & energy | Yes | Yes (OFDMA Hungarian) | Fixed `10%` sparsity; requires server-side RB/power allocation; IID-only |
| **Wang et al.** (`M019`, *ICCC* 2024) | Rand-$k$ + **uniform** $b$ | Device energy cap, no $T_{\max}$ | No | Yes (TDMA/DVFS) | Forces identical $b$ across all tiers; centralized solver; IID MNIST |
| **AdapComFL** (`M016`, `P058`) | Elastic Count-Sketch (no quant) | Adaptive BW score | No | No (LSTM BW pred) | Sketch-only, omits EF and exact wire packing; tested on 7 clients |
| **KLMS / FedPM** (`M008`, `P057`) | Binary masks + side-info sampling | Sub-1-bpp bitrate | No | No | Overparameterized ResNet masks; no $T_{\max}$ hard deadlines |
| **FedSparQ** (`M022`, *IEEE FLTA* 2025) | EMA Top-$k$ + fixed **FP16** | None ($T_{\max}$ absent) | Yes | No | Fixed FP16 (6 B/coord); bundles FedProx+mom; small client count |
| **FedAdaptQ** (`M020`, *DCHPC* 2026) | Heuristic var/loss Top-$K$ + `8b`/`4b` | None ($T_{\max}$ absent) | **No** | No | Heuristic threshold, no EF, no deadline cap, weak baseline comparisons |
| **FL-CATE** (`M013`, *IEEE IoT-J* 2025) | Cost-normalized Top-$B$ (**FP32** only) | Unconstrained gain/cost ratio | Yes | No | FP32 coordinates only (no quantization); collapses to tiny $k/d$ under tight cost |
| **LAQ-HC** (`M011`, `P052`) | Adaptive per-client $b_i$ (no sparsity) | Server bandwidth GKP | **No** | Yes (server GKP) | Server knapsack solver; no sparsity, no EF |
| **HeteroComp-FL** (`Ours`) | **Online $(k_i, b_i \in \{1,2,4\})$ + Golomb-Rice/bitmask** | **Hard CSI-backed deadline $B_i^{\max}$ (`0.85` bo)** | **Yes ($\rho_{\text{stale}}=0.9$, Prop. 1)** | **No (100% client-local)** | Drop `sp_8b` (`{sp_1b, sp_2b, sp_4b}`), lock config hash (`F6`), run 5-seed + ESP32-S3 `Edge-IIoTset` `F10` profiling |

---

## 3. HeteroComp-FL Technical Specification (Current Architecture)

Single source of truth: [`configs/base.yaml`](configs/base.yaml) (plus runtime overrides [`configs/kaggle.yaml`](configs/kaggle.yaml) and [`configs/pilot_v5.yaml`](configs/pilot_v5.yaml)).

### 3.1 Heterogeneous Hardware & Wireless Channel Model (`src/heterocomp/systems/`)
Clients are sampled uniformly without replacement across a **60% / 30% / 10%** tier mix:

| Hardware Tier | Share | Device Class | Effective Compute | Active Power | Energy Cap $E_{\max,i}$ | Baseline $T_{\max}$ (`100k` / `500k` / `2M`) | Tight $T_{\max}$ (`100kbps_tight` / `500kbps_tight`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1** | `60%` | `ESP32-S3` (512 KB SRAM / 8 MB PSRAM) | `50 MFLOP/s` | `0.5 W` | `3.0 J` | `7.0s` / `1.8s` / `0.9s` | **`1.5s`** / **`0.8s`** |
| **Tier 2** | `30%` | `Raspberry Pi Zero 2 W` (512 MB RAM) | `1.5 GFLOP/s` | `1.2 W` | `8.0 J` | `8.0s` / `2.0s` / `1.0s` | **`2.0s`** / **`1.0s`** |
| **Tier 3** | `10%` | `Jetson-class gateway` (8 GB RAM) | `10.0 GFLOP/s` | `8.0 W` | `25.0 J` | `8.0s` / `2.0s` / `1.0s` | **`2.0s`** / **`1.0s`** |

- **Wireless Fading & CSI Backoff (`radio.py`):** Models `NB-IoT` (`20–144 kbps`, `0.05 s` access delay), `LTE-M` (`100–500 kbps`, `0.02 s`), and `Wi-Fi HaLow` (`150–2000 kbps`, `0.01 s`) with `100 ms` log-normal shadowing + Rayleigh/Rician fading. Under imperfect CSI (`±15%` rate estimation error, `F11`), `csi_backoff_factor = 0.85` scales the budgeted rate (`0.85 * rate_est`) so misses stay **`0.00%`**.
- **Deadline-Constrained Wire-Bit Budget ($B_i^{\max}$) & Measured Energy Outcome:** After local SGD (`S=15`, `batch_size=32`, momentum `0.9`, weight decay `5e-4`), the client computes maximum transmissible payload bits from its **hard uplink deadline** $T_{\max} - T_i^{\text{access}}$ (`t_max_definition: uplink_after_local_compute`, `deadlines.enforce_energy_cap: false` so Tier-1 CNN local compute energy `84.6 J / 34.8 J > 3.0 J` does not drop Tier-1 clients, while full measured-FLOP compute + TX `sim_energy_j` continues to be logged as a secondary outcome per `F3`). Subtract **`448` reserved header bits** (`48` header bytes + `32`-bit scale + `32`-bit metadata; `+32` centroid bits for Dual-Init 2-bit). Notice `bytes_to_target` is strictly **`uplink_only`** (`downlink_included_in_bytes_to_target: false`), with `total_sim_downlink_bytes` logged separately. All simulation runs execute natively in PyTorch (`framework: native-pytorch`, `flwr` removed).

### 3.2 Lossless Golomb-Rice + Bitmask Wire Codec (`src/heterocomp/compression/wire_bits.py`)
For gradient dimension $d$, selected coordinates $k \le d$, and bit-width $b \in \{1, 2, 4, 8\}$ (final paper menu `{1, 2, 4}`):
$$\text{index\_bits}(k, d) = \min\!\left(\text{golomb\_rice\_bits}(\text{sorted\_idx}, d),\; d\right), \qquad \text{total\_bits}(k, b, d) = H + S_b + \text{index\_bits}(k, d) + k b$$
where $\text{golomb\_rice\_bits}$ encodes exact gap-deltas using $m = 2^{\lfloor \log_2(0.69 \cdot d / k) \rfloor}$ and $S_b$ counts scale/centroid metadata (`32` bits for 1b/4b/8b, `64` bits for Dual-Init 2-bit). Every sparse baseline (`stc_capped_gr`, `topk2_capped_gr`, `topk4_capped_gr`, `unified_rd`) uses this exact same lossless codec.

### 3.3 Online Mixed-Precision RD Controller, Dual-Init 2-Bit (Prop. 1) & Contractive EF
1. **Error Accumulation & Clipping (No Active Norm Cap):** Form residual $r_i^t = g_i^t + e_i^{t-1}$ and clip magnitudes at the `99.9`th percentile (removing active-round residual norm capping; staleness decay $\rho_{\text{stale}} = 0.9$ applies on `no_update` rounds).
2. **Dual-Init 1-Step Lloyd-Max 2-Bit (Proposition 1):** Signed symmetric centroids $(\pm c_1, \pm c_2)$ initialized cleanly without a zero deadzone and refined in one exact Lloyd-Max pass guarantee self-calibrated scale/centroids and strict contraction over zero-deadzone symmetric 2-bit quantization (`+21.9 pp` EMA on `UCI-HAR` Track B vs. 4-bit mid-tread in `bakeoff_v1`).
3. **Online Rate-Distortion Grid Search & `k_cap(b)` Fallback:** Evaluates `sp_1b` (1-bit ternary + Golomb-Rice), `sp_2b` (Dual-Init 2-bit), `sp_4b` (post-Dec-16 menu drops `sp_8b` to prevent `UCI-HAR Track B` layer starvation) across $\{0.02, 0.05, 0.10, 0.25\} \cup \{k_i^{\max}(b)/d\}$ plus `{dense_1b, dense_2b}`:
   $$\min_{(k, b) \text{ feasible}} \;\; \frac{\|r_i^t - \hat{g}_i(k,b)\|_2^2}{\|r_i^t\|_2^2 + \epsilon} + \lambda_{\text{rd}} \frac{\text{total\_bits}(k, b, d)}{32d} \qquad \text{s.t. } \frac{\|r_i^t - \hat{g}_i(k,b)\|_2^2}{\|r_i^t\|_2^2 + \epsilon} \le 1 - \delta_{\min}$$
   where $\delta_{\min} = 0.05$ is verified explicitly at runtime. Partial-participation non-convex convergence follows **`Fed-EF`** directly under contractive compression ($\delta_{\min} > 0$) and bounded staleness (dropping the vacuous full-participation Theorem 1 draft and "closed-form" phrasing). If even scaled fallback fails contraction, the client emits a **385-bit `no_update`** signal with explicit `reason_code` (`deadline_exceeded`, `contraction_failed`, `zero_residual`).

---

## 4. Datasets, Models & Baselines Reference

### 4.1 Verified Benchmark Suite (Current Step D2 Configuration)

| Dataset (CC BY 4.0) | Model Architecture ($\le 25\text{k}$) | Exact Params / FLOPs | Split Protocol (Train-Only Norm) | LR (`SGD`) | Track A ($N, K$) | Track B ($N, K$, $\alpha$) | Target Metric |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **UCI-HAR** | `UCIHarMLP(561 -> 32 -> 32 -> 6)` | **`19,238`** / `0.079 MFLOPs` (fwd+bwd/sample) | Subject-disjoint: `21 / 4 / 5` (`30` subjects, `561` features) | `0.02` | `N=21, K=7` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `accuracy` |
| **WISDM v2.0 (`WISDM-W`)** | `DSCNN1D+GN+Stats(in=8, C=18)` | **`11,218`** / `0.581 MFLOPs` (fwd+bwd/sample) | `watch/accel`+`gyro` resampled **20 Hz**, per-window centered accel + `[||a_c||_2, ||g||_2]`, `35 / 8 / 8` subjects | `0.02` | `N=35, K=12` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `accuracy` |
| **Edge-IIoTset** *(Leak-Free `F5`)* | `EdgeIIoTMLP(46 -> 128 -> 64 -> 15)` | **`15,247`** / `0.078 MFLOPs` (fwd+bwd/sample) | Exact **`46`** features, `'0'`/`'0.0'` canonicalized, `333,473` dupes removed (`1,885,728` clean rows), `0` cross-split dupes, `10 / 2 / 3` contiguous blocks | `0.05` | `N=10, K=5` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `macro_f1` |

### 4.2 Registered Baselines & Golomb-Rice Bake-Off Competitors
Alongside the `11` registered baselines in `src/heterocomp/baselines/registry.py` (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`), `bakeoff_v1` and `bakeoff_v2` implemented and tested the tightened lossless Golomb-Rice head-to-head competitors:
1. **`fedavg_ref`** — Zero-miss uncompressed FP32 oracle used solely to anchor $\tau_{d,\alpha}$ without deadline-deadlock bias.
2. **`dense_sign_ef` & `dense_2bit_ef`** — Dense 1-bit sign + EF (`1.0d + H`) and Dual-Init 2-bit + EF (`2.0d + H + 32`).
3. **`stc_golomb_ef` & `stc_capped_gr`** — Sparse Ternary Compression (`Top-5%` 1-bit + Golomb-Rice + EF), unconstrained vs. budget-capped to `k_cap(1)` for `0%` misses.
4. **`topk2_capped_gr` & `topk4_capped_gr`** — Budget-capped `min(0.25d, k_cap(b))` + Golomb-Rice + EF (Dual-Init 2-bit vs. 4-bit mid-tread).
5. **`anycost_rate_map`** — AnycostFL-style offline rate-to-level map (`B_max` lookup without gradient-tail inspection).

### 4.3 Primary Evaluation Protocol & Right-Censoring
- **Co-Primary Metrics:** `bytes_to_target` (**strictly `uplink_only` censored-LB Median [IQR]**, `total_sim_downlink_bytes` logged separately) and `deadline_miss_rate`.
- **Reaching Target $\tau_{d,\alpha}$:** Requires `2` consecutive EMA-smoothed ($\rho = 0.7$) evaluations $\ge \tau_{d,\alpha}$. Runs failing within `200` rounds log `reached_target=False` with `censored_at_bytes` lower bounds—never dropped or imputed.
- **Telemetry Separation:** `sim_*` (IoT latency, bytes, energy, deadline misses) vs. `host_*` (Kaggle/SBC controller ms, wall-clock seconds) are logged independently.

---

## 5. Chronological Progress Log (Verified History Only)

| Milestone / Phase | Key Commits | What Happened & Verified Findings |
| :--- | :--- | :--- |
| **Phases 1–3: Spec v3.0 & Literature Audit** | `bd6df86`–`9f6af50` | Reconciled 122 papers (`LITERATURE_EVIDENCE_REVIEW.md`), locked `G001`/`G003`, built modular 3-track repo + PyTorch FL runner + Kaggle dual-T4 sweep infra. |
| **Phases 4–8: Pilots v1–v4 (`seed=13`)** | `3d07cd2`–`a273802` | Fixed controller latency (`2.5 ms → 0.38–0.86 ms`), `SCAFFOLD`/`adamc` bugs, mid-riser zero-deadzone (`2-bit MSE 10.13 → 0.61` mid-tread), `GroupNorm` CNNs, & `QSGD` speed (`3.5×`). |
| **Phase 9: Archived Track A + Forensic Audit** | `b9c8de2` → `8644952` | Ran 453 pre-D2 runs (`66.10%–86.00%` Total-KB / `82.92%–93.15%` `bytes_to_target` savings vs. `FedAvg`; `64%–71%` byte reduction vs. `greedy_mse`). **Forensic audit** exposed: (i) `topk4_ef` silently used `0.10` + `b_max` clamping, (ii) `sufficient_contraction_delta=0.85` over-picked `8-bit` (`72%–94%`), (iii) `WISDM-P` plateaued at `~0.23–0.25`, and (iv) `Edge-IIoTset` zero-padded `46 -> 61` on tiny `2,000`-row chunks. |
| **Phases 10–11: Diagnostic & Pilot v5** | `e4f3db1`–`6e5fa49` | `kaggle_wisdm_diagnostic.ipynb` solved `WISDM-P -> WISDM-W` (`0.251 -> 0.7515`); Pilot v5 (`68` runs) verified `WISDM-W` (`0.735–0.747`) and Track B `60.3%` byte advantage. |
| **Phase 12: Leak Fix & `bakeoff_v1`** | `83bf58c`–`c6945f7` | Eliminated `F5` `Edge-IIoTset` serialization leak (`333,473` exact dupes removed, `7 -> 0` mixed `'0'`/`'0.0'` columns, `dns.qry.name.len` `0.9999 -> 0.7233`, realistic `fedavg_ref` Val `0.408–0.418` Track A / `0.346–0.364` Track B), implemented real Golomb-Rice + Dual-Init 2-bit codec, and ran `65` Validation-only `bakeoff_v1` runs ([`BAKEOFF_V1_REPORT.md`](experiments/BAKEOFF_V1_REPORT.md)). |
| **Phase 13: Validation `bakeoff_v2`** | — | Upgraded `UnifiedRDv2` (`sp_1b`, `k_cap(b)`, `0.85` CSI backoff) and ran `35` Validation-only runs ([`BAKEOFF_V2_REPORT.md`](experiments/BAKEOFF_V2_REPORT.md)): **`0.00%` misses (`35/35`)**, `stc_capped_gr` failed `WISDM-W` (`4/6`) & violated $\delta_{\min}$ (`4/6`), while `unified_rd_v2_lam10` reached `6/6` and beat `topk2_capped_gr` on `6/6` (`-37.8%` mean `b2t`, `-48.9%` mean Total KB, `-27.8%` mean energy). |
| **Phase 14: Stage 1A/1B Compact Reset & `Pilot v6` Lock** | `51fd0b7` (`#4`) | Replaced oversized CNNs with 3-of-3 Tier-1 `< 3.0 J` compact models (`UCIHarMLP 19,238`, `DSCNN1D+GN+stats 11,218`, `EdgeIIoTMLP 15,247`), verified canonical **`lambda_rd = 32.0`** ($\lambda_{\text{bpp}} = 1.0$) in Stage 1B ([`PRECHECK_STAGE1B_REPORT.md`](experiments/PRECHECK_STAGE1B_REPORT.md); `5/6` reached, `5/6` wins vs `stc_capped_gr` & `topk2_capped_gr_05`, `0.0%` `DSCNN1D` conv starvation), and locked the `144`-job [`configs/pilot_v6.yaml`](configs/pilot_v6.yaml). |
| **Phase 15: P0.5 `Pilot v6` COMPLETE (PASSED)** | `ha-pilot-v6-results` | **`144/144` Validation-only runs** completed on Kaggle `GPU T4 x2` ([`PILOT_V6_REPORT.md`](experiments/PILOT_V6_REPORT.md); SHA-256 `cd9530f9...`). **Kill Gate PASSED `3/3`** vs. `stc_capped_gr` (`30/36` strata, **`18/18` Track B**, `+2.21 pp` overall / `+3.76 pp` Track B, `-41.3%` mean `b2t`); beat `topk2_capped_gr_05` **`3/3`** (`31/36`, `+2.59 pp`, `-48.4%` `b2t`) and `stc_capped_gr_02` **`2/3`** (`20/36`, `+0.76 pp` final EMA on `edge_iiot` Track B across `6/6` CSI cells). **D3.2 Gate SKIPPED** (`conv_selection_ratio = 0.5959 >= 0.50`, `zero_conv_rate = 0.000126`). **Algorithm & wire format permanently frozen.** |

### Verified Validation-Only `bakeoff_v1` & `bakeoff_v2` Findings (`100kbps_tight`, `120` Rounds, `seed=13`, Zero Test Access)
- **`stc_capped_gr` Failed Under Tight Deadlines (`bakeoff_v2`):** Budget-capped static 1-bit ternary failed both `WISDM-W` regimes (`4/6` reached: `0.6103` NR Track A, `0.4992` NR Track B), violated $\delta_{\min} = 0.05$ on **`4/6` regimes** (`0.0165–0.0486`), and failed the `±15%` CSI check (`0.8907` NR).
- **`topk2_capped_gr` (`Dual-Init 2-bit`):** Hit `0.00%` misses on `6/6`, beat `topk4_capped_gr` on `5/6` regimes (`+21.9 pp` on `UCI-HAR` Track B in `bakeoff_v1`), and was the only method reaching $\tau=0.9000$ within 120 rounds under `±15%` CSI + `0.85` backoff (`0.9251`).
- **`unified_rd_v2_lam10` Reached `6/6` and Beat `topk2_capped_gr` on ALL `6/6` Settings:** **`0.00%` misses (`35/35` across `bakeoff_v2`)**, `-8.8% to -82.7%` `bytes_to_target` (**mean `-37.8%`**), `-33.3% to -70.7%` Total KB (**mean `-48.9%`**), and `-18.3% to -36.7%` measured TX energy (**mean `-27.8%`**), dynamically shifting `sp_1b` (`6.5%–40.8%`), `sp_2b` (`9.3%–70.0%`), `sp_4b` (`6.2%–26.8%`), `sp_8b` (`2.4%–81.2%`) with `min_realized_delta` `0.0638–0.2094`.
- **Single Remaining Flaw Found (`UCI-HAR Track B`):** `unified_rd_v2` over-selected `sp_8b` (`81.2%–95.7%`), stalling Track B Val EMA at `0.3480–0.4373` vs. `0.5325` (`topk2_capped_gr`). Dropping `sp_8b` to `{sp_1b, sp_2b, sp_4b}` directly addresses this after Dec 16 sign-off.
- **Energy & CSI Audits (`F3`, `F11`):** `Energy-Bind % = 0.0%` across all `60` runs (`0.5 W × 1.5s << 3.0 J`); `0.85` CSI backoff preserved `0.00%` misses across all `5/5` methods under `±15%` CSI estimation error.

---

## 6. Repository Map & How to Run Locally / on Kaggle

### Repository Tree
```text
HeteroComp-FL/
├── PROJECT_HANDBOOK.md             # THIS FILE (all-in-one onboarding guide)
├── README.md                       # Public overview, datasets, architecture, citation
├── CITATION.cff / pyproject.toml   # 4-author metadata, deps, pytest/ruff/mypy config
├── CODEOWNERS / CONTRIBUTING.md    # 4-author PR review ownership & rules
├── configs/
│   ├── base.yaml                   # Spec v3.0+ single source of truth
│   ├── kaggle.yaml                 # Kaggle paths, 4-worker cap, 11.5h budget guard
│   ├── pilot_v6.yaml               # Frozen 144-job, 200r Pilot v6 config (lambda_rd=32.0)
│   ├── pilot_v5.yaml               # 1-seed, 150r Pilot v5 override
│   ├── step0_sanity.yaml           # 50r dataset/model pre-flight override
│   └── ablations/                  # 4 Spec v3.0 ablation YAMLs (incl. greedy_mse)
├── data/                           # Data guide (raw datasets gitignored)
├── docs/
│   ├── LITERATURE_EVIDENCE_REVIEW.md
│   ├── RESEARCH_LOG.md             # Full chronological phases 1–15
│   ├── TEAM_WORKFLOW.md            # 4-author ownership matrix & IEEE IoT-J rules
│   ├── REPRODUCIBILITY.md          # Determinism, censoring & hardware checks
│   ├── KAGGLE_GUIDE.md             # Dual-T4 sharding & resume guide
│   ├── meeting_dec16/              # Dec 16 team sync slides + hardened SVG/PNG diagrams
│   └── figures/ & specs/           # Tracked PNG figures & Spec v3.0 blueprint
├── experiments/                    # `PILOT_V6_REPORT.md`, `pilot_v6_report.json`, `BAKEOFF_V1/V2_REPORT.md`, `edge_leak_audit.json`, Pilot v1–v4 CSVs
├── notebooks/
│   ├── kaggle_pilot_v6.ipynb       # P0.5 144-job Pilot v6 sweep notebook
│   ├── kaggle_bakeoff_v1.ipynb     # Leak-audit & Golomb-Rice bakeoff v1 notebook
│   ├── kaggle_bakeoff_v2.ipynb     # Path A vs B validation bakeoff v2 notebook
│   ├── kaggle_pilot_v5.ipynb       # Pilot v5 (Stages A, B, C) notebook
│   ├── kaggle_wisdm_diagnostic.ipynb # Data & Edge-IIoTset F1 diagnostic notebook
│   ├── kaggle_runner.ipynb         # Multi-seed sweep template
│   └── archive/                    # Executed notebooks (`bakeoff_v1_executed.ipynb`, `bakeoff_v2_executed.ipynb`, etc.)
├── paper/                          # IEEEtran manuscript skeleton (`main.tex`, `.bib`)
├── scripts/                        # `run_pilot_v6.py`, `run_precheck.py`, `run_validation_bakeoff.py`, `run_bakeoff_v2.py`, `profile_sbc.py`, etc.
├── src/heterocomp/                 # Core package (`systems`, `fl`, `compression`, `baselines`, `data`, `models`, `eval`, `runtime`)
└── tests/                          # Unit & contract suite (`79` tests)
```

### Local Verification Commands
```bash
git clone https://github.com/md-hameem/HeteroComp-FL.git
cd HeteroComp-FL
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e . --no-deps

ruff check src tests scripts
mypy src
pytest -q
python scripts/profile_sbc.py --dim 24534 --b-max 40000 --iters 50
```

### Running on Kaggle (`GPU T4 x2`)
1. Open Kaggle → **Create → New Notebook → File → Import Notebook → GitHub** (`md-hameem/HeteroComp-FL`).
2. Attach private dataset bundle **`heterocomp-fl-datasets`** (`uci_har/`, `wisdm/`, `edge_iiot/`).
3. Sidebar settings: **Accelerator: `GPU T4 x2`**, **Internet: `On`**.
4. Click **Save Version → Save & Run All (Commit)** so Kaggle runs non-interactively (up to `12h`, auto-guarded at `11.5h`) and saves outputs to `/kaggle/working/`. See [`docs/KAGGLE_GUIDE.md`](docs/KAGGLE_GUIDE.md).

---

## 7. Exact Pause Point & Step-by-Step Roadmap ("Where We Stopped & What We Do Next")

- **CURRENT STATUS (`P0.5 Pilot v6` COMPLETE [PASSED] → Ready for Phase 2 Multi-Seed Sweeps):** All `144/144` P0.5 Pilot v6 Validation runs passed ([`experiments/PILOT_V6_REPORT.md`](experiments/PILOT_V6_REPORT.md)), the Primary Kill Gate passed `3/3`, Conditional D3.2 was skipped (`conv_selection_ratio = 0.5959`), and the algorithm & Golomb-Rice wire format are permanently frozen.

### Phase 1 — P0.5 Pilot v6 Validation Gate & Algorithm Freeze *(COMPLETE — PASSED)*
1. **Compact 3-of-3 Models & Pre-Flight (`#4`):** Locked `{sp_1b, sp_2b, sp_4b}` sparse menu, deterministic tie-breaking, Proposition 1 exact spike preservation, `deadlines.enforce_energy_cap: false`, and compact Tier-1 `< 3.0 J` models (`UCIHarMLP 19,238`, `DSCNN1D+GN+Stats 11,218`, `EdgeIIoTMLP 15,247`).
2. **P0.5 `Pilot v6` (`144/144` Passed, Protocol SHA-256 `cd9530f9...`):** Passed Primary Kill Gate `3/3` vs `stc_capped_gr` (`30/36` strata, `18/18` Track B, `+2.21 pp` overall / `+3.76 pp` Track B, `-41.3%` `b2t`), beat `topk2_capped_gr_05` `3/3` (`31/36`), beat `stc_capped_gr_02` `2/3` (`20/36`), and skipped D3.2 (`conv_selection_ratio = 0.5959`). **`lambda_rd = 32.0`, `residual_staleness_decay = 0.9`, and `{sp_1b, sp_2b, sp_4b}` are permanently frozen.**

### Phase 2 — Full 5-Seed Paper Sweeps (`Track A`, `Track B`, `rc-non-iid` & Core Ablations) *(Active Next Step)*
Run across frozen seeds `[13, 29, 47, 71, 101]` on Kaggle `GPU T4 x2`:
- **Track A (`natural`) & Track B (`N = 100, K = 20`, $\alpha \in \{0.1, 0.5\}$):** Clean `UCI-HAR`, `WISDM-W`, leak-free `Edge-IIoTset` across tight deadlines with `0.85` CSI backoff.
- **Compact 8-Page Ablation & Swap Budget:** `4` core ablations (`lambda_rd=0`, no Dual-Init 2b, no `sp_1b`, no staleness decay) + **`rc-non-iid` swap control** + forced dropout stress tests (`10%`/`30%`).

### Phase 3 — Physical `ESP32-S3` Edge Profiling (`F10`) & Hardened Theory
- **Edge Hardware Benchmark (`F10`, Updated from 1-of-3 to 2-of-3 MLP / 3-of-3 Compact):** Primary physical target is **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + shared Linear+ReLU MLP training kernels on **2-of-3 MLP datasets (`EdgeIIoTMLP 15,247` + `UCIHarMLP 19,238`)**, with compact `DSCNN1D` (`11,218` params, `0.581` MFLOPs) making **3-of-3 compact models feasible (`< 3.0 J` on Tier-1 ESP32-S3)**. A borrowed Raspberry Pi Zero 2 W is optional for separately labeled Python parity (`scripts/profile_sbc.py`) only.
- **Hardened Theory:** Present **Proposition 1** (Dual-Init 2-bit self-calibration & contraction) and cite **`Fed-EF`** directly for partial-participation non-convex convergence (dropping the old full-participation Theorem 1).

### Phase 4 — 8-Page IEEE IoT-J Manuscript & Submission
- Populate [`paper/main.tex`](paper/main.tex) strictly within **$\le 8$ IEEEtran two-column pages** (Single-Blind, **\$0 APC Traditional route**, **\$175/page** above 8 pages; backup *Elsevier Ad Hoc Networks*).
- Audit [`paper/references.bib`](paper/references.bib) (`28–30` verified refs including `AnycostFL`, `STC`, `SQFL`, `JointSQ`, `FL-CATE`, `adaMC`, `FedSparQ` *IEEE FLTA* 2025, `FedAdaptQ`, `Fed-EF`).
- Verify all **4 ORCIDs** (`Hamim -> Asif -> Poudel -> Biswas`) and schools in [`paper/main.tex`](paper/main.tex) and [`CITATION.cff`](CITATION.cff), include **IEEE PSPB AI disclosure**, and submit.

---

## 8. Co-Author Onboarding Checklist

Before we start Step D3 edits, every co-author should complete these quick actions:
1. **Clone & Run Checks Locally:** Clone `https://github.com/md-hameem/HeteroComp-FL`, install `requirements-dev.txt`, and verify `ruff check src tests scripts`, `mypy src`, and `pytest -q` pass locally.
2. **Read Core Anchors:** Read this `PROJECT_HANDBOOK.md`, skim [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md) and [`configs/base.yaml`](configs/base.yaml), and inspect [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md) Sections 4C & 5.
3. **Profile Details, Schools & ORCIDs (`DONE — 4/4 Verified`):** Exact author order (`1. Mohammad Hamim`, `2. Nurul Hakim Asif`, `3. Bishal Poudel`, `4. Vaskar Biswas`), BIT school affiliations (`School of Computer Science and Technology` for Hamim, Asif, Biswas; `School of Cyberspace Science and Technology` for Poudel), emails, and all 4 ORCID iDs are updated in [`paper/main.tex`](paper/main.tex) and [`CITATION.cff`](CITATION.cff).
4. **GitHub Access (`CODEOWNERS`):** Confirm all 4 handles (`@md-hameem`, `@Aatist`, `@theanxiuser`, `@Vaskar71`) have repo collaborator permissions.
5. **Review Step D3 Design:** Check Section 7 Phase 1 above and [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) Section 6 so the whole team agrees on Step D3 before launching 5-seed sweeps.
