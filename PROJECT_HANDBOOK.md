# HeteroComp-FL — Project Handbook & Co-Author Onboarding Guide

> **Purpose of This Document:** Standalone all-in-one reference for the **HeteroComp-FL** team (**Mohammad Hamim, Nurul Hakim Asif, Bishal Poudel, Vaskar Biswas**). Reading this single file gives every co-author the complete research context, exact technical architecture, verified experiment numbers through **Kill-Gate Pilot v5**, our exact pause point, and the step-by-step plan from **Step D3 → 5-Seed Sweeps → IEEE IoT-J Submission**.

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

- **Working Title:** *HeteroComp-FL: Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT*
- **Plain-English Summary:** Federated learning (FL) lets smartwatches, microcontrollers, and IoT intrusion detectors collaboratively train a shared neural network without uploading raw user data. However, real IoT deployments mix slow microcontrollers (`ESP32-S3`) with single-board computers (`Raspberry Pi Zero 2 W`) and edge gateways over fading cellular/sub-GHz wireless links (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow`). Uncompressed updates miss deadlines and drain batteries, while static compression wastes bits on easy rounds or stalls under severe non-IID skew. **HeteroComp-FL** puts a lightweight (< 1–2 ms) Rate-Distortion controller on each IoT device that jointly picks how many gradient coordinates (`k_i`) and how many bits per coordinate (`b_i in {2, 4, 8}`) to send—respecting exact wire-bit packing, a hard uplink deadline (`T_max`), and a per-round energy budget (`E_max,i`) with contractive error feedback (`delta_min = 0.05`).
- **Target Venue:** *IEEE Internet of Things Journal (IEEE IoT-J)* — **Traditional Subscription ($0 APC) route**, strict **$\le 8$ two-column IEEEtran pages** (excess page charges apply above 8 pages; backup venue: *Elsevier Ad Hoc Networks*).
- **GitHub Repository:** [`https://github.com/md-hameem/HeteroComp-FL`](https://github.com/md-hameem/HeteroComp-FL) (`main` branch, MIT License for code, CC BY 4.0 datasets).
- **Publication Guardrails:** Mandatory **ORCID iD** for all 4 co-authors in ScholarOne & [`paper/main.tex`](paper/main.tex), transparent **IEEE PSPB AI-use disclosure** in Acknowledgments, and zero hallucinated metrics (every number traced to `runs/` & archived reports).

### Co-Author Roster

| Order | Author | Affiliation | Email | GitHub | Primary Track & Ownership | ORCID Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | **Mohammad Hamim** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `3820261041@bit.edu.cn` | [`@md-hameem`](https://github.com/md-hameem) | **Track 1:** Systems, Wireless, Flower `1.45.0` Runtime, Kaggle T4 x2 Runner, Real SBC Profiling | **DONE:** [`0000-0002-2503-4202`](https://orcid.org/0000-0002-2503-4202) |
| **2** | **Nurul Hakim Asif** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `3820261038@bit.edu.cn` | [`@Aatist`](https://github.com/Aatist) | **Track 4:** IEEE IoT-J 8-Page Manuscript, Schematics/Figures, 28–30 BibTeX Audit & Submission Pack | **DONE:** [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) |
| **3** | **Bishal Poudel** | School of Cyberspace Science and Technology, Beijing Institute of Technology, Beijing, China | `bishalpoudel607@gmail.com` | [`@theanxiuser`](https://github.com/theanxiuser) | **Track 2:** Compression Algorithm, Wire-Bit Accounting, RD Controller, Theory (`O(1/sqrt(T))`), Baselines | **DONE:** [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) |
| **4** | **Vaskar Biswas** | School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China | `vaskarstudy@gmail.com` | [`@Vaskar71`](https://github.com/Vaskar71) | **Track 3:** Leakage-Free Datasets (`UCI-HAR`, `WISDM-W`, `Edge-IIoTset`), Models (`<=25k`), Eval & Plots | **DONE:** [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) |

---

## 2. Research Problem & Locked Literature Gaps (122-Paper Audit)

Full evidence ledger: [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md).  
We audited a **122-PDF literature corpus** (`12` full-text inspected 2024–2026 papers, `50` analysis digests, `3` cross-refs, `57` unresolved non-inventoried PDFs) and indexed 23 methods (`M001–M023`) and 17 primary benchmarks (`R001–R017`).

### Locked Gaps (Do Not Drift)
- **Primary Gap (`G001` — Locked):** No single-tier digital FL method lets resource-constrained IoT clients select **both** per-client Top-$k$ sparsity $k_i$ and quantization bit-width $b_i \in \{2, 4, 8\}$ **on-device in closed form** to minimize wire-bit compression distortion under **simultaneous hard per-round deadline ($T_{\max}$) and device energy ($E_{\max,i}$) budgets**, paired with staleness-aware contractive error feedback under non-IID IoT splits.
- **Secondary Evaluation Gap (`G003` — Locked):** Prior adaptive wireless FL papers (`ANC`, `Wang et al.`, `FL-CATE`, `FedSparQ`, `FedAQ`) evaluate predominantly on IID splits, 3–15 clients, or vision benchmarks rather than multi-domain non-IID IoT sensor/IDS workloads (`UCI-HAR`, `WISDM-W`, `Edge-IIoTset`) under unified $(T_{\max}, E_{\max,i})$ deadlines.
- **Rejected Gap (`G004` — Do Not Revive):** Server-side scalar $\sum p_i \gamma_i^t$ aggregation distortion compensation is already resolved via contractive error feedback (`EF21-P`/`MEM-SGD`) + unbiased active-set aggregation.

### Differentiation Against Closest 2024–2026 Baselines

| Method (`ID` / Venue) | Compression Scope | Constraint Handling | Error Feedback | Server Solver Needed? | Key Limitation vs. `HeteroComp-FL` |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **FedRIC** (`M017`, `P059`) | Descending quant $b$ only (O-RAN AGD) | Hard 1 s deadline, no $E_{\max}$ | No | Yes (O-RAN UA/CBA) | Requires hierarchical O-RAN controller; no sparsification or EF |
| **adaMC** (`M021`, *IEEE IoT-J* 2025) | FP32 sparsification (`L1-FTRL` aux nets) | None ($(T_{\max}, E_{\max})$ absent) | Auxiliary bias corr. | No | FP32 coordinates only; +2 MB aux-net memory overhead on MCU |
| **ANC** (`M018`, `P060`) | Fixed `10%` Top-$k$ + $n$-ary quant | Wireless delay & energy | Yes | Yes (OFDMA Hungarian) | Fixed `10%` sparsity; requires server-side RB/power allocation; IID-only |
| **Wang et al.** (`M019`, *ICCC* 2024) | Rand-$k$ + **uniform** $b$ | Device energy cap, no $T_{\max}$ | No | Yes (TDMA/DVFS) | Forces identical $b$ across all tiers; centralized solver; IID MNIST |
| **AdapComFL** (`M016`, `P058`) | Elastic Count-Sketch (no quant) | Adaptive BW score, no $E_{\max}$ | No | No (LSTM BW pred) | Sketch-only, omits EF and energy caps; tested on 7 clients |
| **KLMS / FedPM** (`M008`, `P057`) | Binary masks + side-info sampling | Sub-1-bpp bitrate | No | No | Overparameterized ResNet masks; no $(T_{\max}, E_{\max})$ hard deadlines |
| **FedSparQ** (`M022`, `arXiv:2511`) | EMA Top-$k$ + fixed **FP16** | None ($(T_{\max}, E_{\max})$ absent) | Yes | No | Fixed FP16 (6 B/coord); bundles FedProx+mom; 3-client CIFAR-10 |
| **FedAdaptQ** (`M020`, *DCHPC* 2026) | Heuristic var/loss Top-$K$ + `8b`/`4b` | None ($(T_{\max}, E_{\max})$ absent) | **No** | No | Heuristic threshold, no EF, no deadline/energy caps, no strong baselines |
| **FL-CATE** (`M013`, *IEEE IoT-J* 2025) | Cost-normalized Top-$B$ (**FP32** only) | Unconstrained gain/cost ratio | Yes | No | FP32 coordinates only (no quantization); collapses to tiny $k/d$ under tight cost |
| **LAQ-HC** (`M011`, `P052`) | Adaptive per-client $b_i$ (no sparsity) | Server bandwidth GKP | **No** | Yes (server GKP) | Server knapsack solver; no sparsity, no EF, no per-device energy cap |
| **FedHQ** (`M015`, `P056`) | Hybrid PTQ/QAT (`INT8` comm) | Compute/RAM scaling | Local refine | No | Fixed `INT8` communication; targets local training precision, not wire $(k_i,b_i)$ |
| **HeteroComp-FL** (`Ours`) | **Joint client-local $(k_i, b_i \in \{2,4,8\})$** | **Hard $(T_{\max}, E_{\max,i})$ budget $B_i^{\max}$** | **Yes ($\rho_{\text{stale}}=0.9$)** | **No (100% client-local)** | Open-loop `lambda_rd` calibration & 2-bit zero-deadzone fixed in Step D3 |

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

- **Wireless Fading (`radio.py`):** Models `NB-IoT` (`20–144 kbps`, `0.05 s` access delay), `LTE-M` (`100–500 kbps`, `0.02 s`), and `Wi-Fi HaLow` (`150–2000 kbps`, `0.01 s`) with `100 ms` log-normal shadowing + Rayleigh/Rician fading.
- **Unified Wire-Bit Budget ($B_i^{\max}$):** Each round after local training (`S=15` SGD steps, `batch_size=32`, momentum `0.9`, weight decay `5e-4`), the client solves for maximum transmissible payload bits constrained simultaneously by residual uplink time $T_{\max} - T_i^{\text{access}}$ and remaining energy $E_{\max,i} - E_i^{\text{comp}} - \epsilon_E$, subtracting **`448` reserved header/scale bits** (`48` header bytes + `32`-bit scale + `32`-bit metadata; optional `+32` scalar-guard bits when $\alpha_i^*$ triggers).

### 3.2 Exact Wire-Bit Crossover (`src/heterocomp/compression/wire_bits.py`)
For gradient dimension $d$, selected coordinate count $k \le d$, and bit-width $b \in \{2, 4, 8\}$:
$$\text{payload\_bits}(k, b, d) = \min\!\left(k \lceil \log_2 d \rceil,\; d\right) + k b, \qquad \text{total\_bits}(k, b, d) = H + \text{payload\_bits}(k, b, d)$$
This captures the exact crossover $k/d = 1/\lceil \log_2 d \rceil$ (`1/15 = 6.67%` for $d \approx 22\text{k–}25\text{k}$, `1/14 = 7.14%` for $d = 15\text{k}$): sparse **index lists** are cheaper below ~`6.7%` density, while a dense **$d$-bit bitmask** is strictly cheaper above it.

### 3.3 Lagrangian Rate-Distortion Controller & Contractive EF (`controller.py`)
Introduced in **Step D2** (`selection_mode: rate_distortion`), replacing the brittle hard `sufficient_contraction_delta = 0.85` cliff:
1. **Error Accumulation & Clipping:** Form residual $r_i^t = g_i^t + e_i^{t-1}$ (capped at $\|r_i^t\|_2 \le 5.0\|g_i^t\|_2$ after dropout rounds) and clip magnitudes at the `99.9`th percentile.
2. **Vectorized Grid Search:** Evaluate candidates spanning both index-list and bitmask regimes:
   $$\frac{k}{d} \in \{0.02, 0.05, 0.067, 0.10, 0.25, 0.50\} \;\cup\; \{k_i^{\max}(b) / d : b \in \{2, 4, 8\}\}, \quad \text{filtered by } k \le k_i^{\max}(b)$$
   Minimizing the Rate-Distortion objective (`lambda_rd = 2.5` in `base.yaml`, `0.0` for `greedy_mse` ablation):
   $$\min_{(k, b) \text{ feasible}} \;\; \frac{\|r_i^t - \hat{g}_i(k,b)\|_2^2}{\|r_i^t\|_2^2 + \epsilon} + \lambda_{\text{rd}} \frac{\text{total\_bits}(k, b, d)}{32d} \qquad \text{s.t. } \frac{\|r_i^t - \hat{g}_i(k,b)\|_2^2}{\|r_i^t\|_2^2 + \epsilon} \le 1 - \delta_{\min}$$
   where $\delta_{\min} = 0.05$.
3. **Clamped Scalar Guard & `no_update` Contract:** If no candidate clears $1 - \delta_{\min}$ directly, an optimal rescaling scalar $\alpha_i^*$ is computed and **clamped to `[0.0, 1.0]`** (`alpha_guard` float logged in `client_metrics.jsonl`). If still infeasible (`B_i^max` below minimum header/1-coord cost or contraction fails), the client emits a **385-bit `no_update`** signal with explicit `reason_code` (`deadline_exceeded`, `energy_exceeded`, `contraction_failed`, `zero_residual`) and applies staleness decay $e_i^t = 0.9\,e_i^{t-1}$.

---

## 4. Datasets, Models & Baselines Reference

### 4.1 Verified Benchmark Suite (Current Step D2 Configuration)

| Dataset (CC BY 4.0) | Model Architecture ($\le 25\text{k}$) | Exact Params / FLOPs | Split Protocol (Train-Only Norm) | LR (`SGD`) | Track A ($N, K$) | Track B ($N, K$, $\alpha$) | Target Metric |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **UCI-HAR** | `CNN1DTwoBlock(in=1, C=6, +ch_mean)` | **`22,302`** / `0.20 MFLOPs` | Subject-disjoint: `21 / 4 / 5` (`30` subjects, `561` features) | `0.05` | `N=21, K=7` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `accuracy` |
| **WISDM v2.0 (`WISDM-W`)** | `CNN1DTwoBlock(in=8, C=18, no ch_mean)` | **`24,534`** / `0.20 MFLOPs` | `watch/accel`+`gyro` resampled **20 Hz**, per-window centered accel + `[||a_c||_2, ||g||_2]`, `35 / 8 / 8` subjects | `0.02` | `N=35, K=12` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `accuracy` |
| **Edge-IIoTset** | `EdgeIIoTMLP(46 -> 128 -> 64 -> 15)` | **`15,247`** / `0.05 MFLOPs` | Exact **`46`** features (`17` leaky/label cols dropped, `0` padding), `10 / 2 / 3` stratified chunks × **`20,000` rows** (`300k` total; `Test N=60,000`) | `0.05` | `N=10, K=5` | `N=100, K=20`, $\alpha \in \{0.1, 0.5\}$ | `macro_f1` |

### 4.2 Registered Baselines (`11` Total in `src/heterocomp/baselines/registry.py`)
All methods run under identical $(T_{\max}, E_{\max,i})$ deadline and energy checks:
1. **`fedavg`** — Standard uncompressed FP32 local SGD.
2. **`fedprox`** — Uncompressed FP32 with proximal term $\mu$.
3. **`scaffold`** — Uncompressed FP32 with client/server control variates (`momentum=0.0`, no update on `no_update`).
4. **`topk`** — Static `Top-10%` FP32 + EF.
5. **`qsgd`** — Static `4-bit` stochastic dense quantization (`torch.kthvalue` clipping) + EF.
6. **`fedsparq`** — Dynamic EMA threshold + fixed FP16 payload + EF.
7. **`adamc`** — Adaptive magnitude threshold (`max_ratio=0.15`) + EF.
8. **`topk4_fixed`** — Static `Top-25%` + `4-bit` + EF, **not clamped** to $B_i^{\max}$ (drops on `tx_time > deadline_s` or `energy > max_energy_j`).
9. **`topk4_capped`** — Sharpest `G001` rival: `min(0.25d, k_i^max(4))` + `4-bit` + EF (`k_i`-only budget adaptation, fixed 4-bit).
10. **`fl_cate`** (*IEEE IoT-J* 2025) — Vectorized 1D gain/wire-bit ratio $\arg\max_{B \in \mathcal{G}} \frac{\|S_B(r_i)\|^2/\|r_i\|^2}{\text{Cost}_B}$ (`FP32` nonzeros + EF).
11. **`fedadaptq`** (*IEEE DCHPC* 2026) — Variance + loss heuristic $K_i^t \in [0.15, 1.0]$ with `8-bit` Conv / `4-bit` FC, **no EF**.

### 4.3 Primary Evaluation Protocol & Right-Censoring
- **Co-Primary Metrics:** `bytes_to_target` (**censored-LB Median [IQR]**) and `deadline_miss_rate`.
- **Reaching Target $\tau_{d,\alpha}$:** Requires `2` consecutive EMA-smoothed ($\rho = 0.7$) evaluations $\ge \tau_{d,\alpha}$. Runs failing within `200` rounds log `reached_target=False` with `censored_at_bytes` lower bounds—never dropped or imputed.
- **Telemetry Separation:** `sim_*` (IoT latency, bytes, energy, deadline misses) vs. `host_*` (Kaggle/SBC controller ms, wall-clock seconds) are logged independently.

---

## 5. Chronological Progress Log (Verified History Only)

| Milestone / Phase | Key Commits | What Happened & Verified Findings |
| :--- | :--- | :--- |
| **Phases 1–3: Spec v3.0 & Literature Audit** | `bd6df86`–`9f6af50` | Reconciled 122 papers (`LITERATURE_EVIDENCE_REVIEW.md`), locked `G001`/`G003`, built modular 3-track repo + Flower `1.45.0` runner + Kaggle dual-T4 sweep infra. |
| **Phases 4–8: Pilots v1–v4 (`seed=13`)** | `3d07cd2`–`a273802` | Fixed controller latency (`2.5 ms → 0.38–0.86 ms`), `SCAFFOLD`/`adamc` bugs, mid-riser zero-deadzone (`2-bit MSE 10.13 → 0.61` mid-tread), `GroupNorm` CNNs, & `QSGD` speed (`3.5×`). |
| **Phase 9: Archived Track A + Forensic Audit** | `b9c8de2` → `8644952` | Ran 453 pre-D2 runs (`66.10%–86.00%` Total-KB / `82.92%–93.15%` `bytes_to_target` savings vs. `FedAvg`; `64%–71%` byte reduction vs. `greedy_mse`). **Forensic audit** exposed: (i) `topk4_ef` silently used `0.10` + `b_max` clamping, (ii) `sufficient_contraction_delta=0.85` over-picked `8-bit` (`72%–94%`), (iii) `WISDM-P` plateaued at `~0.23–0.25`, and (iv) `Edge-IIoTset` zero-padded `46 -> 61` on tiny `2,000`-row chunks. |
| **Phase 10: Kaggle Data Diagnostic** | `e4f3db1` | Ran `kaggle_wisdm_diagnostic.ipynb` (`GPU T4`): proved `WISDM-P` (`0.251–0.254` Test) failed because 12/18 activities are wrist gestures unrecognizable from a pocket phone; switching to **`WISDM-W` Watch (`20 Hz`, `8ch`, orient-invariant)** jumped accuracy 3× to **`0.7515`** (`SGD 0.03`) / **`0.7470`** (`Adam`). Audited `Edge-IIoTset` (`2,219,201 × 63`, exact `46` features, `Fingerprinting N=3` / `MITM N=4` tiny-chunk instability). |
| **Phase 11: Step D2 & Kill-Gate Pilot v5** | `6e5fa49` | Implemented `WISDM-W`, `Edge-IIoTset` `46`-feat `20k`-chunk, Lagrangian RD controller, fixed `11` baselines, `alpha_guard` logging, and `100kbps_tight` / `500kbps_tight` deadlines. Executed **68 `seed=13` runs** across Stages A, B (`Track A 150r`), and C (`Track B alpha=0.1, N=100, K=20`). |

### Verified Pilot v5 Highlights (`seed=13`, `150` Rounds, `lambda_rd* = 2.5`)

- **Stage A (`uci_har @ 100kbps_tight`, 100r, $\tau_d = 0.609$):** `lambda_rd = 2.5` picked automatically (`Val EMA 0.8968`, `3,591.5 KB`, `b2t 582.2 KB`, `0.0%` miss); higher `4.0` / `6.0` cut Total KB to `2,970.9 KB` / `2,513.1 KB` (`Val EMA 0.886` / `0.885`).
- **Stage B (`Track A` Tight Deadlines, 48 runs):**
  - **`WISDM-W` Fixed!** `heterocomp` hit **`0.7350`** (`100k_tight`) / **`0.7356`** (`500k_tight`) Test Accuracy (`topk4_capped 0.7356 / 0.7468`, vs. `fedavg 0.6117 / 0.6997`).
  - **`Edge-IIoTset` Improved!** (`Test N=60,000`, `46` exact features @ `500k_tight`): `heterocomp` reached **`0.5780` Macro-F1 / `0.9387` Acc** (`MITM 0.6531`, `XSS 0.3333`, `SQL_injection 0.2957`) vs. `fedavg 0.5705` (`XSS 0.1146`), `topk4_fixed 0.5792`, `topk4_capped 0.5786` (`Fingerprinting N=27` stayed `0.0000`).
  - **Deadline & Energy Safety:** `heterocomp` had **`0.00%–0.06%`** misses and Tier-1 energy **`mean 0.354–1.415 J / max 0.630–1.685 J`** (`< 3.0 J` cap), vs. `topk4_fixed` **`10.0%–30.72%`** misses, `qsgd` **`15.73%–48.61%`**, and `fedavg` **`60.67%–93.44%`**.
  - **Telemetry & Runtime:** `alpha_guard` logged scalar triggers on `WISDM-W 100k_tight` (`[0.634, 0.598, 0.6393, 0.7843]`); host controller time was `1.157–1.826 ms`.
- **Stage C (`Track B` `N=100, K=20, alpha=0.1, 100kbps_tight`):**
  - `fedavg` (`92.4%–93.2%` misses) and `fedsparq` (`50.2%–54.9%` misses) collapsed (`0.1783 / 0.1930` on `UCI-HAR`, `0.0557 / 0.0555` on `WISDM-W`).
  - On `UCI-HAR`, `heterocomp` uploaded **`5,389.6 KB` (`-60.3%` vs. `topk4_capped` `13,585.5 KB`)** by switching dynamically to sparse `0.02d, 8-bit` index-lists (`0.4697` Test, `0.00%` misses).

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
│   ├── pilot_v5.yaml               # 1-seed, 150r Pilot v5 override
│   ├── step0_sanity.yaml           # 50r dataset/model pre-flight override
│   └── ablations/                  # 4 Spec v3.0 ablation YAMLs (incl. greedy_mse)
├── data/                           # Data guide (raw datasets gitignored)
├── docs/
│   ├── LITERATURE_EVIDENCE_REVIEW.md
│   ├── RESEARCH_LOG.md             # Full chronological phases 1–11
│   ├── TEAM_WORKFLOW.md            # 4-author ownership matrix & IEEE IoT-J rules
│   ├── REPRODUCIBILITY.md          # Determinism, censoring & hardware checks
│   ├── KAGGLE_GUIDE.md             # Dual-T4 sharding & resume guide
│   └── figures/ & specs/           # Tracked PNG figures & Spec v3.0 blueprint
├── experiments/                    # Pilot v1–v4 & archived Track A CSVs/reports
├── notebooks/
│   ├── kaggle_pilot_v5.ipynb       # Pilot v5 (Stages A, B, C) notebook
│   ├── kaggle_wisdm_diagnostic.ipynb # Data & Edge-IIoTset F1 diagnostic notebook
│   ├── kaggle_runner.ipynb         # Multi-seed sweep template
│   └── archive/                    # Executed notebooks archived for audit
├── paper/                          # IEEEtran manuscript skeleton (`main.tex`, `.bib`)
├── scripts/                        # `run_pilot_v5.py`, `run_kaggle_sweep.py`, `profile_sbc.py`, etc.
├── src/heterocomp/                 # Core package (`systems`, `fl`, `compression`, `baselines`, `data`, `models`, `eval`, `runtime`)
└── tests/                          # Unit & contract suite (`25` tests)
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

- **CURRENT PAUSE POINT:** The repository is paused cleanly right after **Step D2 + Pilot v5 (`commit 6e5fa49`)**, **BEFORE** any Step D3 edits to `src/` or `configs/`. All four co-authors are reviewing this handbook and aligning roles first.

### Phase 1 — Step D3 & Pilot v6 *(Immediate Next Engineering Step)*
Four targeted fixes directly diagnosed from Pilot v5 (`seed=13`):
1. **Zero-Deadzone 2-Bit Symmetric 2-Centroid Quantizer (`+32` header bits):** Eliminates the zero-bucket deadzone in symmetric `2-bit` mid-tread quantization (`0%–0.2%` usage in Pilot v5) so dense/semi-dense updates can use `2-bit` cleanly.
2. **Sub-`1.0 ms` Sub-Argpartition Controller:** Replace full sort in the RD controller to push Kaggle host controller latency from `1.16–1.83 ms` back strictly `< 1.0 ms`.
3. **Zero-Miss `fedavg_ref` Target Anchor ($\tau_{d,\alpha}$):** Compute $\tau_{d,\alpha}$ from an unconstrained/zero-miss reference `FedAvg` run instead of deadline-starved `fedavg` (`61%–93%` misses collapsed Track B `tau_d` to `0.171` / `0.040`). Also fix `fl_cate`'s `0.01d` degeneracy diagnosis/fairness reporting.
4. **Strict Single-Dataset Validation Calibration + Pilot v6:** Tune `lambda_rd in [3.5, 5.0, 6.5, 8.0]` strictly on **`uci_har` Val EMA**, freeze `lambda_rd*`, and pass a **1-seed Kill-Gate Pilot v6** on Kaggle `GPU T4 x2` confirming `heterocomp` beats `topk4_capped` / `topk4_fixed` on `bytes_to_target`, `Total KB`, and `deadline_miss_rate`.

### Phase 2 — Full 5-Seed Paper Sweeps
Run across frozen seeds `[13, 29, 47, 71, 101]` on Kaggle `GPU T4 x2`:
- **Track A (`natural` splits):** `UCI-HAR`, `WISDM-W`, `Edge-IIoTset` across `100kbps_tight`, `500kbps_tight` (plus baseline regimes).
- **Track B (`dirichlet` splits):** `N = 100, K = 20`, $\alpha \in \{0.1, 0.5\}$ across datasets.
- **Ablations & Stress Tests:** Full Spec v3.0 ablations (`greedy_mse` with `lambda_rd=0`, `no_ef`, `no_staleness_decay`, `use_snr_threshold`, bitmask vs. index-list `G002`, etc.) + **forced `10%` and `30%` dropout stress tests** (to exercise `rho_stale = 0.9` & `5.0 ||g||` residual cap).

### Phase 3 — Physical Edge Profiling & Formal Convergence Proof
- **Edge Hardware Benchmark:** Run `scripts/profile_sbc.py` on real **Raspberry Pi Zero 2 W** and **Jetson** hardware to measure actual ARM controller + quantizer wall-clock time (ms) and peak RSS memory (MB).
- **Convergence Theory:** Complete and verify the non-convex $O(1/\sqrt{T})$ convergence theorem for `HeteroComp-FL` under $\delta_{\min}$ contraction, clamped $\alpha_i^* \in [0, 1]$, staleness decay $\rho_{\text{stale}}$, and heterogeneous active-set participation.

### Phase 4 — 8-Page IEEE IoT-J Manuscript & Submission
- Populate [`paper/main.tex`](paper/main.tex) strictly within **$\le 8$ IEEEtran two-column pages** (Tables I–IV, Figs. 1–4, zero unverified metrics).
- Audit [`paper/references.bib`](paper/references.bib) (`28–30` verified, non-hallucinated references aligned with `LITERATURE_EVIDENCE_REVIEW.md`).
- Author order (`Hamim -> Asif -> Poudel -> Biswas`) and all **4 ORCIDs** verified in [`paper/main.tex`](paper/main.tex) and [`CITATION.cff`](CITATION.cff); include **IEEE PSPB AI disclosure** in Acknowledgments, run final Artifact Evaluation check, and submit via **Traditional ($0 APC)** route.

---

## 8. Co-Author Onboarding Checklist

Before we start Step D3 edits, every co-author should complete these quick actions:
1. **Clone & Run Checks Locally:** Clone `https://github.com/md-hameem/HeteroComp-FL`, install `requirements-dev.txt`, and verify `ruff check src tests scripts`, `mypy src`, and `pytest -q` pass locally.
2. **Read Core Anchors:** Read this `PROJECT_HANDBOOK.md`, skim [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md) and [`configs/base.yaml`](configs/base.yaml), and inspect [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md) Sections 4C & 5.
3. **Profile Details, Schools & ORCIDs (`DONE — 4/4 Verified`):** Exact author order (`1. Mohammad Hamim`, `2. Nurul Hakim Asif`, `3. Bishal Poudel`, `4. Vaskar Biswas`), BIT school affiliations (`School of Computer Science and Technology` for Hamim, Asif, Biswas; `School of Cyberspace Science and Technology` for Poudel), emails, and all 4 ORCID iDs are updated in [`paper/main.tex`](paper/main.tex) and [`CITATION.cff`](CITATION.cff).
4. **GitHub Access (`CODEOWNERS`):** Confirm all 4 handles (`@md-hameem`, `@Aatist`, `@theanxiuser`, `@Vaskar71`) have repo collaborator permissions.
5. **Review Step D3 Design:** Check Section 7 Phase 1 above and [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) Section 6 so the whole team agrees on Step D3 before launching 5-seed sweeps.
