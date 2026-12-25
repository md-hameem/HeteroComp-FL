# 4-Person Team Workflow & Integration Plan

This guide keeps all four co-authors productive in parallel without breaking Spec v3.0+ ([`configs/base.yaml`](../configs/base.yaml)), our locked research positioning ([`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md)), or [`PROJECT_HANDBOOK.md`](../PROJECT_HANDBOOK.md).

---

## 1. Co-Author Roster & Ownership Matrix

**Author Roster** (`Hamim -> Asif -> Poudel -> Biswas`):

| Track / Role | Owner (Order) | Email, ORCID & GitHub | Primary Modules | Core Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1 — Systems, Runtime & Edge Hardware** | **1. Mohammad Hamim** *(CS, BIT)* | `3820261041@bit.edu.cn` • [`0009-0000-9034-9027`](https://orcid.org/0009-0000-9034-9027) • [`@md-hameem`](https://github.com/md-hameem) | `src/heterocomp/systems/`, `fl/`, `runtime/`, `scripts/`, `configs/`, `csrc/`, `firmware/esp32s3/`, `firmware/esp32c3_ina226/` | Hardware tiers, wireless fading traces, exact $B_i^{\max}$ solver, native PyTorch runner (`flwr` removed), Kaggle dual-T4 runner, Stage P1 zero-`malloc` C11 core, Stage P3 ESP32-S3 firmware + compile-only ESP32-C3 INA226 logger (PR #16), host TCP HIL server, primary `F10` `ESP32-S3-DevKitC-1 N8R8` profiling (2-of-3 MLP / 3-of-3 compact `< 3.0 J`) & optional Pi Zero 2 W parity (`profile_sbc.py`). |
| **Track 4 — Writing, Figures & IEEE IoT-J Package** | **2. Nurul Hakim Asif** *(CS, BIT)* | `3820261038@bit.edu.cn` • [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) • [`@Aatist`](https://github.com/Aatist) | `paper/`, `docs/`, `experiments/` | IEEE IoT-J 8-page LaTeX drafting/tightening, architecture schematics & figure polish, 28–30 BibTeX verification, ablation & artifact packaging, pre-submission audit. |
| **Track 2 — Compression, Theory & Baselines** | **3. Bishal Poudel** *(Cyberspace, BIT)* | `bishalpoudel607@gmail.com` • [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) • [`@theanxiuser`](https://github.com/theanxiuser) | `src/heterocomp/compression/`, `baselines/` | Wire-bit accounting, Lagrangian Rate-Distortion controller, zero-deadzone 2-bit quantizer, contractive EF + non-convex $O(1/\sqrt{T})$ proof, baselines & parity checks. |
| **Track 3 — Data, Models, Eval & Manuscript** | **4. Vaskar Biswas** *(CS, BIT)* | `vaskarstudy@gmail.com` • [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) • [`@Vaskar71`](https://github.com/Vaskar71) | `src/heterocomp/data/`, `models/`, `eval/`, `experiments/` | Leakage-free `UCI-HAR` / `WISDM-W` / `Edge-IIoTset` loaders, Track A/B splits, $\le 25\text{k}$ models, right-censoring & target $\tau_{d,\alpha}$, publication plots & tables. |

*(Affiliations: Hamim, Asif, and Biswas — **School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China**; Poudel — **School of Cyberspace Science and Technology, Beijing Institute of Technology, Beijing, China**.)*

### IEEE Internet of Things Journal (IoT-J) Submission Guardrails
- **Target Route & Review:** **Single-Blind** peer review, **Traditional Subscription (\$0 APC)** route (backup venue: *Elsevier Ad Hoc Networks*).
- **Strict Page & Cost Budget:** **$\le 8$ pages** in two-column IEEEtran format (**\$175/published page** mandatory overlength charge beyond 8 pages).
- **Abstract & Author Compliance (`DONE — 4/4 Verified`):** `150–250` word single-paragraph abstract; all 4 verified ORCIDs and distinct BIT school affiliations embedded in [`paper/main.tex`](../paper/main.tex) and [`CITATION.cff`](../CITATION.cff).
- **IEEE PSPB AI Disclosure:** Any AI-assisted coding/editing assistance must be disclosed transparently in the manuscript Acknowledgments per IEEE PSPB policy.

### Module Deliverables by Track

#### Track 1 — Systems, Wireless, Hardware & Native PyTorch Runtime
- `hardware.py` (`ESP32-S3`, `Pi Zero 2 W`, `Jetson`), `radio.py` (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow` 100 ms fading), and tight-deadline profiles (`100kbps_tight: 1.5s/2.0s`, `500kbps_tight: 0.8s/1.0s`).
- Joint deadline + energy uplink bit budget $B_i^{\max}$ (`configs/p2_evidence.yaml` sets `deadlines.enforce_energy_cap: true` with `csi_backoff_factor: 0.90`, `sigma: 0.20`, `outer_split_seed: 13`, and `448` reserved header bits; compact measured fwd+bwd FLOPs `0.079 / 0.581 / 0.078` MFLOPs/sample drive `sim_comp_time_s` & `sim_energy_j`). `bytes_to_target` is strictly **`uplink_only`** (`total_sim_downlink_bytes` logged separately, plus opt-in `downlink_int8`).
- Native PyTorch FL simulation runner (`src/heterocomp/fl/runner.py`, `framework: native-pytorch`, `flwr` removed) with unbiased active-set aggregation (`Fed-EF`), 385-bit `no_update` signaling, `alpha_guard` telemetry, and `sim_*` vs. `host_*` separation.
- **Physical Edge Verification (`F10` — Decision #2, `docs/network_arch/NOTE.md`):** Primary physical target is **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + shared Linear+ReLU MLP kernels on **2-of-3 MLP (`EdgeIIoTMLP` + `UCIHarMLP`)** and **3-of-3 compact `< 3.0 J` models** (`DSCNN1D`); a borrowed Raspberry Pi Zero 2 W is optional for separately labeled Python parity (`scripts/profile_sbc.py`) only. Stage P1 C11 host parity and Stage P3 host-loopback TCP HIL (`physical_hardware_verified: false`) are verified; physical ESP-IDF v5.x build/flash/benchmark remains pending.

#### Track 2 — Compression Algorithm, Theory & Baselines
- Lossless **Golomb-Rice delta-index + bitmask** wire codec (`wire_bits.py`): $\min(\text{golomb\_bits}, d) + kb$ + header (`m = 2^floor(log2(0.69*d/k))`), shared identically across sparse baselines (`stc_golomb_ef`, `stc_capped_gr`, `topk2_capped_gr`, `topk4_capped_gr`, `unified_rd`).
- Online Mixed-Precision Lagrangian Rate-Distortion selector (`selection_mode: rate_distortion`) over post-Dec-16 menu **`{sp_1b, sp_2b, sp_4b}`** $\cup$ `{dense_1b, dense_2b}` (dropping `sp_8b` to eliminate `UCI-HAR Track B` layer starvation) + **`k_cap(b)`** fade fallback, `99.9`th-percentile clipping, runtime $\delta_{\min}=0.05$ check, staleness decay $\rho_{\text{stale}}=0.9$, and no active-round residual norm cap.
- Theory & Baselines (`F2`/`F4`): Formalize **Proposition 1** (Dual-Init 1-step 2-bit calibration & contraction), cite **`Fed-EF`** for partial-participation non-convex convergence (replacing full-participation Theorem 1), and maintain parity across all registered baselines (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`, `stc_capped_gr`, `topk2_capped_gr`, `anycost_rate_map`).

#### Track 3 — Datasets, Models, Evaluation & Experiments
- Leak-free splits (Protocol v7 `outer_split_seed = 13`): `UCI-HAR` (`21/4/5`, `UCIHarMLP` `19,238` params, `w_idx=15`, `lr=0.02`), `WISDM-W` Watch (`35/8/8`, `20 Hz`, `8` orientation-invariant channels, `DSCNN1D+GN+Stats` `11,218` params, `w_idx=14`, `lr=0.02`), leak-free **`Edge-IIoTset` (`F5`)** (`1,885,728` unique rows after `333,473` exact dupes cut, `'0'`/`'0.0'` canonicalized, `0` cross-split dupes, contiguous capture chunks `10/2/3`, exact `46` features, `EdgeIIoTMLP` `15,247` params, `w_idx=14`, `lr=0.05`). All **`765/765`** Protocol v7 P2 runs are complete ([`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)).
- Track A (natural) & Track B ($N_{\text{train}}=100, K=20$, synthetic Dirichlet shards $\alpha \in \{0.1, 0.5\}$), plus **`rc-non-iid` swap control** & `10%`/`30%` forced dropouts.
- Validation-only zero-miss `fedavg_ref` target $\tau_{d,\alpha}$, EMA ($\rho=0.7$, 2 consecutive evals), right-censoring aggregator (`bytes_to_target` censored-LB Median [IQR]), and pre-registered **SHA-256 config hash (`F6`)** before Test runs.

#### Track 4 — IEEE IoT-J Writing, Figures & Paper Alignment
- Frame Intro & Related Work around **Path A Hardened** (`Online Mixed-Precision Top-k + Golomb-Rice for Deadline-Constrained Non-IID IoT FL`, [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md) Section 7 & [`docs/meeting_dec16/dec16_team_sync.md`](meeting_dec16/dec16_team_sync.md)), positioning explicitly against `AnycostFL`, `STC`, `Fed-EF`, `SQFL`, `JointSQ`, `GRACE-FL`, `EFSkip`, `FL-CATE`, `FedAdaptQ`, `FedSparQ` (*IEEE FLTA* 2025), and `adaMC`.
- Maintain [`paper/main.tex`](../paper/main.tex) and [`paper/references.bib`](../paper/references.bib) (`28–30` verified citations, `<= 8` pages, zero hallucinated numbers).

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
2. **Gate 1 (Data Diagnostic, Step D2 Pilot v5 & Validation Bake-Offs `v1`/`v2` — Done; Paused at Dec 16 Sync):**
   - Kaggle Data Diagnostic (`e4f3db1`) solved `WISDM` (`0.251` Phone $\rightarrow$ `0.7515` Watch) & `Edge-IIoTset` (`46` real features, `20k` chunks); `F5` leak fix (`83bf58c`) removed `333,473` exact duplicates and canonicalized mixed `'0'`/`'0.0'` spellings (`PASS`).
   - Validation-only `bakeoff_v1` (`65` runs) & `bakeoff_v2` (`35` runs, `0.00%` misses `35/35`) proved `stc_capped_gr` fails `WISDM-W` (`4/6`) and breaks $\delta_{\min}$ (`4/6`), while `unified_rd_v2_lam10` beats `topk2_capped_gr` on `6/6` settings (`-37.8%` mean `b2t`, `-48.9%` mean Total KB, `-27.8%` mean energy).
3. **Gate 2 (Pilot v6 Preflight, Protocol v7 P2 Sweeps & Stage P1/P3 Host Verification — Complete; Physical `F10` Profile Pending):**
   - Completed: locked `{sp_1b, sp_2b, sp_4b}` + Protocol v7 (`outer_split_seed: 13`, `csi_backoff_factor: 0.90`, `deadlines.enforce_energy_cap: true`, `200r`), `144/144` Pilot v6 (`PASSED 3/3`), `132/132` `prep_val` freeze, and `633/633` Test runs across `main`, `radios`, `alpha05`, `rc_non_iid`, `ablations`, `int8_dl` = **`765/765`** total (`0` failures; [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)).
   - Stage P1 zero-`malloc` C11 host core (`15/15` bit-exact codec/wire, `4/4` malformed rejected, `2/2` MLP parity, peak SRAM `134,672` B / `180 KiB`) and Stage P3 ESP32-S3 firmware + `HCP3` TCP HIL host loopback (`93/93` `pytest`, `physical_hardware_verified: false`) are verified ([`csrc/README.md`](../csrc/README.md), [`firmware/esp32s3/README.md`](../firmware/esp32s3/README.md)).
   - **Pending physical gate:** collect primary **`ESP32-S3-DevKitC-1 N8R8` (`UnifiedRDController` + 2-of-3 MLP `EdgeIIoTMLP`/`UCIHarMLP`, 3-of-3 compact `< 3.0 J` models)** hardware measurements after ESP-IDF v5.x `idf.py build` and flash (with optional Pi Zero 2 W Python parity via `scripts/profile_sbc.py`).
4. **Gate 3 (8-Page Single-Blind IEEE IoT-J Manuscript Freeze & Submission):**
   - Finalize **Proposition 1** + `Fed-EF` partial-participation convergence section, compile $\le 8$-page two-column IEEEtran PDF (single-blind, `$0` APC Traditional, `$175`/page beyond 8 pages; all 4 verified ORCIDs & BIT schools in `paper/main.tex` + `CITATION.cff`) with `28–30` verified BibTeX references & PSPB AI disclosure.
