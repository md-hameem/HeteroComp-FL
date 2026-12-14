# 4-Person Team Workflow & Integration Plan

This guide keeps all four co-authors productive in parallel without breaking Spec v3.0+ ([`configs/base.yaml`](../configs/base.yaml)), our locked research positioning ([`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md)), or [`PROJECT_HANDBOOK.md`](../PROJECT_HANDBOOK.md).

---

## 1. Co-Author Roster & Ownership Matrix

**Author Roster** (`Hamim -> Asif -> Poudel -> Biswas`):

| Track / Role | Owner (Order) | Email, ORCID & GitHub | Primary Modules | Core Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1 — Systems, Runtime & Edge Hardware** | **1. Mohammad Hamim** *(CS, BIT)* | `3820261041@bit.edu.cn` • [`0000-0002-2503-4202`](https://orcid.org/0000-0002-2503-4202) • [`@md-hameem`](https://github.com/md-hameem) | `src/heterocomp/systems/`, `fl/`, `runtime/`, `scripts/`, `configs/` | Hardware tiers, wireless fading traces, exact $B_i^{\max}$ solver, Flower `1.45.0` orchestration, Kaggle dual-T4 runner, real Raspberry Pi Zero 2 W / Jetson SBC profiling (`profile_sbc.py`). |
| **Track 4 — Writing, Figures & IEEE IoT-J Package** | **2. Nurul Hakim Asif** *(CS, BIT)* | `3820261038@bit.edu.cn` • [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) • [`@Aatist`](https://github.com/Aatist) | `paper/`, `docs/`, `experiments/` | IEEE IoT-J 8-page LaTeX drafting/tightening, architecture schematics & figure polish, 28–30 BibTeX verification, ablation & artifact packaging, pre-submission audit. |
| **Track 2 — Compression, Theory & Baselines** | **3. Bishal Poudel** *(Cyberspace, BIT)* | `bishalpoudel607@gmail.com` • [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) • [`@theanxiuser`](https://github.com/theanxiuser) | `src/heterocomp/compression/`, `baselines/` | Wire-bit accounting, Lagrangian Rate-Distortion controller, zero-deadzone 2-bit quantizer, contractive EF + non-convex $O(1/\sqrt{T})$ proof, baselines & parity checks. |
| **Track 3 — Data, Models, Eval & Manuscript** | **4. Vaskar Biswas** *(CS, BIT)* | `vaskarstudy@gmail.com` • [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) • [`@Vaskar71`](https://github.com/Vaskar71) | `src/heterocomp/data/`, `models/`, `eval/`, `experiments/` | Leakage-free `UCI-HAR` / `WISDM-W` / `Edge-IIoTset` loaders, Track A/B splits, $\le 25\text{k}$ models, right-censoring & target $\tau_{d,\alpha}$, publication plots & tables. |

*(Affiliations: Hamim, Asif, and Biswas — **School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China**; Poudel — **School of Cyberspace Science and Technology, Beijing Institute of Technology, Beijing, China**.)*

### IEEE Internet of Things Journal (IoT-J) Submission Guardrails
- **Target Route:** **Traditional Subscription ($0 APC)** submission (backup venue: *Elsevier Ad Hoc Networks*).
- **Strict Page Budget:** **$\le 8$ pages** in two-column IEEEtran format (excess page charges apply beyond 8 pages).
- **Author ORCIDs (`DONE — 4/4 Verified`):** All 4 verified ORCIDs and distinct BIT school affiliations are embedded in [`paper/main.tex`](../paper/main.tex) and [`CITATION.cff`](../CITATION.cff).
- **IEEE PSPB AI Disclosure:** Any AI-assisted coding/editing assistance must be disclosed transparently in the manuscript Acknowledgments per IEEE PSPB policy.

### Module Deliverables by Track

#### Track 1 — Systems, Wireless, Hardware & Flower Runtime
- `hardware.py` (`ESP32-S3`, `Pi Zero 2 W`, `Jetson`), `radio.py` (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow` 100 ms fading), and tight-deadline profiles (`100kbps_tight: 1.5s/2.0s`, `500kbps_tight: 0.8s/1.0s`).
- Exact payload bit budget solver $B_i^{\max}$ accounting for 448 reserved header/scale bits (and `+32` bits when `scalar_guard_extra_bits` applies).
- Flower `1.45.0` `ClientApp` / `ServerApp` with unbiased active-set aggregation, 385-bit `no_update` signaling, `alpha_guard` telemetry, and `sim_*` vs. `host_*` separation.
- Physical edge SBC profiling via `scripts/profile_sbc.py`.

#### Track 2 — Compression Algorithm, Theory & Baselines
- Exact wire-bit formulas (`wire_bits.py`): $\min(k w_{\text{idx}}, d) + k b$ and $k_i^{\max}(b)$ for $b \in \{2, 4, 8\}$.
- Lagrangian Rate-Distortion selector (`selection_mode: rate_distortion`) spanning index-list and dense-bitmask crossover grids, 99.9th-percentile clipping, $\delta_{\min}=0.05$, clamped $\alpha_i^* \in [0, 1.0]$, staleness decay $\rho_{\text{stale}}=0.9$, residual cap $5.0 \|g_i^t\|_2$, and `greedy_mse` (`lambda_rd=0.0`) / `use_snr_threshold` hooks.
- All 11 registered baselines (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`) audited against exact literature semantics.
- Step D3 & Theory: Zero-deadzone 2-bit symmetric 2-centroid quantizer (`+32` header bits), sub-`1.0 ms` sub-argpartition controller, and complete non-convex $O(1/\sqrt{T})$ proof.

#### Track 3 — Datasets, Models, Evaluation & Experiments
- Leakage-free splits: `UCI-HAR` (`21/4/5`, `CNN1DTwoBlock` `22,302` params, `lr=0.05`), `WISDM-W` Watch (`35/8/8`, `20 Hz`, `8` orientation-invariant channels, `CNN1DTwoBlock` no-mean-stat `24,534` params, `lr=0.02`), `Edge-IIoTset` (`10/2/3` stratified chunks of `20,000` flows, exact `46` features, `EdgeIIoTMLP` `15,247` params, `lr=0.05`).
- Track A (natural) & Track B ($N_{\text{train}}=100, K=20$, Dirichlet $\alpha \in \{0.1, 0.5\}$) partitioners.
- Target score $\tau_{d,\alpha}$, EMA ($\rho=0.7$, 2 consecutive evals), right-censoring aggregator (`bytes_to_target` censored-LB Median [IQR]), and per-class F1 tables.

#### Track 4 — IEEE IoT-J Writing, Figures & Paper Alignment
- Frame Intro & Related Work around locked gaps `G001` (Primary) and `G003` (Secondary) in [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md), citing verified 2024–2026 precedents (`FL-CATE`, `FedAdaptQ`, `Wang et al. ICCC 2024`, `LAQ-HC`, `BiPruneFL`, `FedAQ`, `FedRIC`, `ANC`, `adaMC`, `FedSparQ`); do **not** revive rejected `G004`.
- Maintain [`paper/main.tex`](../paper/main.tex) and [`paper/references.bib`](../paper/references.bib) (`<= 30` verified citations, `<= 8` pages, zero hallucinated numbers).

---

## 2. Shared Interface Contract (`src/heterocomp/types.py`)

All cross-track calls exchange typed dataclasses defined in `src/heterocomp/types.py`:
- `HardwareTier` (Systems $\rightarrow$ FL/Compression)
- `ChannelSample` (Systems $\rightarrow$ Compression)
- `CompressionResult` (Compression $\rightarrow$ FL/Eval)
- `RoundTelemetry` (FL $\rightarrow$ Eval, enforcing `sim_*` vs `host_*` separation)

If a track needs to change a field in `types.py` or `configs/base.yaml`, open a tiny dedicated PR and tag all co-authors.

---

## 3. Synchronized Milestone Gates

1. **Gate 0 (Step 0 Sanity — Done):**
   - Verified `pytest -q`, $\le 25\text{k}$ models (`UCI-HAR` `22,302` / `WISDM-W` `24,534` / `Edge-IIoTset` `15,247`), dataset mount loaders, and 50-round 1-seed sanity checks.
2. **Gate 1 (Data Diagnostic & Step D2 Pilot v5 — Done; Paused Before Step D3):**
   - Kaggle Data Diagnostic (`e4f3db1`) solved `WISDM` (`0.251` Phone $\rightarrow$ `0.7515` Watch) & `Edge-IIoTset` (`46` real features, `20k` chunks).
   - Kill-Gate Pilot v5 (`6e5fa49`, `seed=13`, `68` runs) verified `WISDM-W` (`0.735–0.747`), `Edge-IIoTset` (`0.578–0.579` Macro-F1), Lagrangian `rate_distortion` (`0.00%–0.06%` misses), and `Track B` `60.3%` byte advantage (`5,389.6 KB` vs. `13,585.5 KB` `topk4_capped`), while identifying Step D3 fixes (2-bit symmetric 2-centroid quantizer, `< 1.0 ms` sub-argpartition controller, zero-miss `fedavg_ref` target anchor, single-dataset `uci_har` `lambda_rd` calibration).
3. **Gate 2 (Step D3 Pilot v6 + Full 5-Seed Sweeps & Physical SBC Benchmark — Next After Onboarding):**
   - Land Step D3 + pass Pilot v6 kill-gate, then execute full 5-seed `Track A`, `Track B` ($\alpha \in \{0.1, 0.5\}$), 9 ablations, forced dropout stress (`10%`/`30%`), and real Raspberry Pi Zero 2 W / Jetson profiling (`scripts/profile_sbc.py`).
4. **Gate 3 (8-Page IEEE IoT-J Manuscript Freeze & Submission):**
   - Complete non-convex $O(1/\sqrt{T})$ proof, build $\le 8$-page two-column IEEEtran PDF (all 4 author ORCIDs & BIT schools already verified in `paper/main.tex`) with $\le 30$ verified BibTeX references, and submit via Traditional ($0 APC) route.
