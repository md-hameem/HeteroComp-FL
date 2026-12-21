# HeteroComp-FL: handover of Vaskar's (Claude-assisted) experiment track, Dec 16–21, 2026

Written 2026-12-21 for the team (Hamim, Nurul, Bishal) and their coding agents.
Author of the experiments: Vaskar, with Claude in the project thread "Find a real innovation for a Q1 paper" and earlier threads.

**How to read this file (for agents):** every number here is copied from a result file named next to it. Section 9 explains where the files are. Labels: **[F]** fact from a result file or paper; **[I]** inference; **[G]** guess. Everything is **simulated** with the team simulator. **No hardware measurement exists.** All runs used the **validation split only**: we never touched the test split.

---

## 0. Summary (read this if nothing else)

1. **The repo's adaptive (k, b) controller (UnifiedRD) does not beat a well-tuned static STC.** [F] On UCI-HAR, STC at k=1% beats RD λ=100 on both tracks, 3/3 seeds. Every earlier "RD win" came from RD using a smaller k than the STC 5% baseline. Binding deadlines do not change this (§2, E03–E04).
2. **Published adaptive quantization schedules also lose to a tuned fixed setting.** [F] AdaQuantFL, FedDQ and DAdaQuant need 15% (Track A) and 32% (Track B) more uplink bytes-to-target than the best fixed quantizer. This is a pre-registered negative result (E13).
3. **Confirmed on fresh seeds (pre-registered) [F]:**
   - **CONF-1:** a relay downlink (the server forwards only the accepted uplink messages a client missed) cuts device energy-to-target by **1.29–4.72×** compared with a dense model download, in 6/6 dataset×track regimes.
   - **CONF-3:** with a dense downlink, the energy-optimal sparsity is **k = 5–10%** in 6/6 regimes.
   - **CONF-2 failed:** "the bytes-optimal k is not energy-optimal" held in only 3/6.
4. **Catch-up downlink (CU, the only energy-saving result) [F]:** when a client returns after missing rounds, it receives only the top-5% of the difference between the current global model and its own last copy. Device energy saving vs the best exact downlink on fresh seeds: **UCI 36% / 80%, WISDM 16% / 53%, Edge 33% / 83%** (Track A / Track B). Rounds rise 4–25%.
   - **BUT [F]:** most of that saving comes from the simulator's radio model. With an 8 W → 1 W gateway radio and each client at its median rate, the savings drop to **15% / 56%, −12% / 8%, 10% / 55%**. Only Track B (100 clients) keeps a large effect (~55%).
   - **AND [F]:** the mechanism is already published: ResFed (IEEE IoT-J 2024); same problem in DoCoFL (ICML 2023) and GlueFL (MLSys 2023).
5. **Under a realistic radio model, device energy is dominated by compute [F]:** 67–72% (UCI/Edge) and 96% (WISDM). Downlink is 1–12% and uplink 1–8%. So communication compression alone can save only a small part of total device energy.
6. **Idea search:** 13 early entries (6 on Dec 17, 7 on Dec 19, partly overlapping) plus 33 screened candidates (C1–C33, Dec 21). **None passed a top-tier novelty screen** (§5). Claude's guess for a top-tier method by Dec 26: ~2–3% [G].
7. **What a paper can honestly claim now [I, medium confidence]:** an evaluation paper (called "paper E" in our notes) built on CONF-1, CONF-3 and Track-B catch-up, with a radio-model sensitivity table. Venue: a Q1 journal of the Ad Hoc Networks type, not IoT-J/TMC.

---

## 1. Ground rules we followed (so you can trust or reproduce the numbers)

| item | value |
|---|---|
| Code | Team repo `md-hameem/HeteroComp-FL`. Early runs (E01–E06) on main **2dec8be**. Everything from KT2 on (E07–E13) on main **51fd0b7**, in a separate clone `D:\HeteroCompFL\runs\claude_exp\main_51fd0b7` on Vaskar's laptop. No code from these experiments is in the team repo. |
| Laptop | Lenovo Legion 7 (Ryzen 9 5900HX, 32 GB RAM, RTX 3080 16 GB). One worker only (3 workers ran out of memory on the Edge-IIoT CSV). Laptop sleep kills runs; relaunching the same command resumes. |
| Split | Validation only. Test split never used. (The team's P2 block on ad5cd1b did use Test; see §8.) |
| Seeds | **Tuning:** 13 / 29 / 47 (all design and debugging). **Fresh, now USED:** 211 / 307 / 401 / 503 / 601 (CONF, DL-PP confirmation). **Reserved, untouched:** 701 / 809 / 907 / 1009 / 1103, for a genuinely new method only, after its own pre-registration. Never confirm a claim on tuning seeds. |
| Pre-registration | For every confirmatory test: write the rule, the scripts and their SHA256 first; run the analysis once; never edit frozen files afterwards. Exploratory analyses are marked as such. |
| Optimizer | Client SGD, 15 local steps, batch 32. **E02–E04 used client momentum 0** (UCI-HAR only). **E07–E13 used the team defaults on 51fd0b7: lr 0.02 (UCI), client momentum 0.9.** |
| Datasets / tracks | UCI-HAR, WISDM (watch, "WISDM-W"), Edge-IIoTset. Track A: 21 clients, 7 per round. Track B: 100 clients, 20 per round, Dirichlet α=0.1. |
| Targets | Mostly "0.90 × per-seed best EMA of `fedavg_ref` over the first 200 rounds, reached when the EMA stays above it for 2 rounds". R1 used 0.97 × the KT2 fedavg_ref best EMA. |
| Energy ledgers | **L0:** no downlink. **L1:** downlink at 10× the uplink rate, RX power = TX power (ρ=1). **L2:** downlink at the uplink rate, scaled by ρ = RX/TX (primary ρ = 0.25; NB-IoT datasheets give ρ ≈ 0.21–0.27). |
| Energy accounting | Energy numbers are computed **after the run** from the logs by our ledger scripts (compute + uplink + access + downlink, tier powers from the team hardware tiers). The runner itself did not enforce an energy cap in these runs (`enforce_energy_cap` false on 51fd0b7), so energy never removed a client from training. |
| Downlink designs | **D0:** dense model download. **D1:** lossless relay of missed accepted uplink messages (D1s = the same with a seeded initial model, so no first dense download). **D2:** D1 plus shared-history index coding (extrapolated, never run). **CU:** catch-up, top-q of (x_t − client's last copy), per-client state kept on the server (= ResFed with a stationary predictor). |

---

## 2. Experiments, in order

Each entry: question → setup → result → verdict → files. "Pre-reg" means the rule was frozen before the run.

### E01 — Track-B reference and first RD vs STC (T1, T2), Dec 16
- **Question:** why is UCI Track B's `fedavg_ref` so weak (τ_B = 0.319)? Can RD beat STC?
- **Setup:** laptop, main 2dec8be, seed 13, legacy RNG, 120 rounds, `100kbps_tight`, validation.
- **Result [F]:**
  - T1 fedavg_ref final EMA on UCI Track B: lr 0.05 + momentum 0.9 (bake-off setting) = **0.338**; lr 0.01 = 0.573; **lr 0.05 + momentum 0 = 0.622**.
  - T2: RD λ30/100 used ~47% fewer KB than STC 5% on UCI-A (422–436 vs 822 KB) but ended 0.013 lower and missed τ = 0.90.
- **Verdict:** **client momentum 0.9 at lr 0.05 breaks the 2dec8be Track B reference**; τ_B should be ~0.60. Note: team `configs/base.yaml` still has client momentum 0.9 on 51fd0b7 and on main ad5cd1b; with the compact models and lr 0.02 the Track B reference is healthy again (KT2 targets ~0.83–0.87 on UCI B).
- **Files:** `problems-audit-2026-12-16/PROBLEMS_REAUDIT_2026-12-16.md` (Addendum), `checks/t1_trackb_lr_laptop.py`.

### E02 — RD λ100 vs STC 5% at momentum 0 (T3, T4, T5), Dec 17
- **Setup:** momentum 0, seeds 13/29/47, split RNG, `sparse_bits [1,2,4]`, 200 rounds (T3), then RD 400 rounds (T4) and STC 400 rounds (T5).
- **Result [F]:** at equal uplink bytes RD sits above STC 5% (e.g. A @400 KB 0.769 vs 0.702; B @200 KB 0.498 vs 0.399). At equal rounds STC wins (B round 400 best EMA 0.839 vs 0.779); RD needs 1.2–2× more rounds.
- **Verdict:** looked like a byte-efficiency win, **but E03 showed it is only "k=2% beats k=5%"**.
- **Files:** same re-audit doc, Addenda 2–4.

### E03 — G0 gate: RD vs tuned STC k-frontier (pre-reg), Dec 17
- **Setup:** UCI-HAR, tuning seeds, STC k ∈ {1, 2, 5, 10}% vs RD λ100, at-budget AUC over log2 KB.
- **Result [F]:** RD − STC k1% = **−0.024** (A, CI [−0.035, −0.013]) and **−0.033** (B, CI [−0.043, −0.022]), 0/3 seeds positive each. RD − STC k2% ≈ 0 (+0.0007 / −0.0055). STC improves monotonically as k shrinks 10% → 1%. RD's grid cannot pick k < 2%.
- **Verdict:** **NO-GO.** Fresh-seed step not run (as pre-registered).
- **Files:** `validation-plan-2026-12-17/VALIDATION_PLAN_2026-12-17.md`, `results/G0_NOGO_MEMO_2026-12-17.md`, `cx/cx_run.py`, `cx_jobs.py`, `cx_analyze.py`, `PREREG_SHA256.txt`.

### E04 — P1 / P1b: does adaptivity help when deadlines bind? (exploratory), Dec 17
- **Setup:** deadlines 0.5 s and 0.2 s, RD grid extended down to k = 0.5% ("rdg1"), vs STC k1% and a static STC k0.5% (600 rounds).
- **Result [F]:**
  - rdg1 beats STC k1% by the same margin with or without deadlines (+0.011 to +0.022); it picks k ≤ 1% in >98% of uploads.
  - The static STC k0.5% is ≥ rdg1 in all 4 cells (−0.002 to −0.011).
  - RD's contraction guard skips 11–14% of uploads at D = 0.2 s, vs 4% for STC.
- **Verdict:** **the adaptive controller adds nothing over static 1-bit STC with a well-chosen k**, with or without binding deadlines. Sparser wins per byte, slower per round.
- **Files:** `validation-plan-2026-12-17/results/P1_STRESS_RESULTS_2026-12-17.md`, `cx/cx_p1.py`, `cx_p1b.py`, `cx_run_p1.py`.

### E05 — Cost flip under a device-energy ledger (model-based analysis), Dec 17
- **Question:** does the "best k" change if we count device energy instead of uplink bytes?
- **Result [F, from 2dec8be runs; model-based]:**
  - UCI-A rounds to τ 0.80: k0.5% 242, k1% 196, k2% 148, k5% 105, k10% 79, dense 74.
  - Uplink bytes favour k0.5%; with compute + dense downlink in the ledger, k5–10% is best and k0.5% costs 1.6–3× more energy.
  - Proposed "fixed-cost law" k* ≈ (F/c)^(1/(1+β)) [I]. Later found not identifiable (E07).
- **Files:** `innovation-2026-12-17/INNOVATION_REPORT_2026-12-17.md` (Bangla), `analysis/cost_flip*.py`, `cost_flip_final.md`.

### E06 — KT1: shared-history index coding and relay size, Dec 17
- **Setup:** laptop, seed 13, STC logs with per-client supports; offline exact code lengths (`analysis/kt1_analyze.py`, selftest PASS); determinism 3/3.
- **Result [F]:** the best predictor (global frequency over the last 10 rounds) saves **12–23% of index bits = 9–17% of uplink**. A client's own last support saves only 2–6% (hit@4m ≤ 39%). The lossless relay downlink per participation is 3.1× (UCI-B) to 26.4× (Edge-A) smaller than dense.
- **Verdict:** too small as a standalone idea; close to known side-information coding (TCS ~12%).
- **Files:** `results/KT1_stdout_2026-12-17.txt`, `laptop/innov_log.py`, `analysis/kt1_analyze.py`.

### E07 — KT2 / KT3: k-frontier under energy ledgers (pre-reg), Dec 19
- **Setup:** run by a separate Claude thread ("Run Phase 1 innovation experiments"). Main 51fd0b7, tuning seeds, 108 runs + repeat (47,800 rounds), STC k ∈ {0.5, 1, 2, 5, 10}% + fedavg_ref, 3 datasets × 2 tracks, ledgers L0/L1/L2, designs D0/D1/D2.
- **Result [F]:**
  - **KT2 FAIL:** 4/6 regimes passed at 0.90×, 5 needed. UCI A failed at 1.48 against the 1.5 threshold.
  - **KT3 PASS, but weak:** 29/30 within one grid step, but fit and prediction on the same data; β hits its bounds; "always k2%" already gets 20/30.
  - Relay D1 beats dense D0 by 1.3–5× (L1) in 6/6. Under relay, the bytes-best k costs ≤ 7% extra in 5/6 (WISDM A 1.42×).
- **Verdict:** the "cost flip" headline only holds with a wasteful dense downlink; dead as a method claim.
- **Files:** `/mnt/project-files/KT2_report_2026-12-19.md`, `KT2_results_2026-12-19.json`, `KT2_stdout_2026-12-19.txt`; check in `innovation-2026-12-17/results/KT2_VERDICT_2026-12-19.md`; scripts `ledger/kt2_ledger.py`, `kt2_jobs.py`, `kt2_gate.py` (`ledger/SHA256SUMS.txt`); guide `IMPLEMENTATION_GUIDE.md`, `AUDIT_2026-12-19.md`.

### E08 — Fresh-seed confirmation of CONF-1/2/3 (pre-reg), Dec 19–20
- **Setup:** main 51fd0b7, **fresh seeds 211–601**, 180 runs (79,500 rounds), STC k ∈ {0.5, 1, 2, 5, 10}% + fedavg_ref, 3 datasets × 2 tracks. Primary target 0.90×, ledger L1. (In the source files these claims are called C1/C2/C3; they are **not** the search candidates C1–C33 of §5.)
- **Result [F]:**

| regime | CONF-1 relay gain (≥1.2) | CONF-2 penalty (≤1.10) | CONF-3 best k under D0 |
|---|---|---|---|
| UCI A | 2.84× | 1.14 fail | k5% |
| UCI B | 2.46× | 1.00 | k5% |
| WISDM A | 1.31× | 1.48 fail | k10% |
| WISDM B | 1.29× | 1.47 fail | k5% |
| Edge A | 4.72× | 1.06 | k5% |
| Edge B | 2.34× | 1.00 | k5% |

- **Verdict:** **CONF-1 CONFIRMED 6/6, CONF-3 CONFIRMED 6/6, CONF-2 NOT CONFIRMED 3/6.** At ρ = 0.25 the relay gain shrinks to 1.08–2.27× but stays > 1 everywhere.
- **Files:** `CONFIRMATION_PREREG_2026-12-19.md`, `CONF_RUNLOG_2026-12-20.md`, `ledger/conf_jobs.py`, `conf_claims.py` (`ledger/SHA256SUMS_conf.txt`), `results/CONF_report_2026-12-20.md`, `results/CONF_kt2_report_2026-12-20.md`. The exact `conf_results.json` is only on the laptop.

### E09 — DL-PP: catch-up downlink under partial participation, tuning seeds (pre-reg), Dec 20–21
- **Setup:** 72 runs, tuning seeds, CU at k1% uplink, q ∈ {1, 2, 5, 10}%. One q for all regimes. Rules (a)–(d): energy ratio CU / best exact downlink at L2 ρ 0.25 and L1 ρ 1, plus a rounds limit (≤ 1.5×).
- **Result [F]:** q1% FAIL, q2% FAIL, **q5% PASS** (a 3, b 3, c 6, d 6), q10% PASS (Edge A ratio 1.01). With q1% rounds explode (UCI A 14 → 40).
- **Files:** `dl_pp/PREREG_DLPP_2026-12-19.md`, `cu_patch.py`, `cu_run.py`, `cu_jobs.py`, `cu_ledger.py` (`SHA256SUMS_dlpp.txt`), `DLPP_RUNNOTE_2026-12-20.md`, `results/DLPP_report_2026-12-21.md` (+ `_results.json`, `_stdout.txt`, `_gate.txt`).

### E10 — DL-PP confirmation on fresh seeds (pre-reg), Dec 21
- **Setup:** 30 CU runs (q 5%), seeds 211–601; reuses E08's baselines and targets.
- **Result [F]:** **CONFIRMED** (a 5, b 5, c 6, d 6).

| regime | rounds exact → CU | CU / best exact, L2 ρ0.25 | saving | L1 ρ1 |
|---|---|---|---|---|
| UCI A | 15 → 16 | 0.64 | 36% | 0.76 |
| UCI B | 54 → 62 | 0.20 | 80% | 0.33 |
| WISDM A | 100 → 125 | 0.84 | 16% | 0.98 |
| WISDM B | 198 → 222 | 0.47 | 53% | 0.71 |
| Edge A | 98 → 102 | 0.67 | 33% | 0.79 |
| Edge B | 144 → 153 | 0.17 | 83% | 0.29 |

- **Caveat:** see E12. These numbers depend strongly on the simulator radio model.
- **Files:** `dl_pp/PREREG_DLPPCONF_2026-12-21.md`, `cu_conf.py` (`SHA256SUMS_dlppconf.txt`), `results/DLPPCONF_report_2026-12-21.md` (+ `_results.json`, `_stdout.txt`, `_gate.txt`).

### E11 — Where does device energy go? (exploratory), Dec 21
- **Setup:** fresh-seed logs of E08 + E10, medians over 5 seeds, primary cell L2 ρ 0.25.
- **Result [F] (CU q5 k1%):**
  - UCI/Edge: compute 28–34%, uplink 22–26%, access 7–10%, downlink 33–40%. WISDM: compute 82–83%, downlink 8%.
  - The tier-3 gateway radio alone is 35–43% of all energy (UCI/Edge).
  - 62–75% of downlink energy comes from the slowest 10% of client-round rates.
- **Files:** `search2/energy_breakdown.py` (sha 7d203cae…), `search2/results/energy_breakdown_2026-12-21.md`.

### E12 — Radio-model sensitivity: is the energy saving an artifact? (exploratory), Dec 21
- **Why:** the simulator (`src/heterocomp/systems/radio.py`, `sample_rayleigh_rate_bps`) redraws both shadowing and Rayleigh fading on every call with a 1 kbps floor, and gives the tier-3 gateway radio 8 W. E[1/rate] has no finite mean without the floor, so energy is set by floor-clipped deep fades.
- **Models:** M0 as logged; M1 gateway radio 1 W; M2 battery tiers only; M3 = M1 + each client at its median rate.
- **Result [F] (CU q5 k1%, L2 ρ0.25):**
  - Under M3, compute = 67–72% (UCI/Edge) and 96% (WISDM); downlink 10–12% / 1%; uplink 7–8% / 1%.
  - CU / best exact under M3: 0.85, 0.44, 1.12, 0.92, 0.90, 0.45 (UCI A, UCI B, WISDM A, WISDM B, Edge A, Edge B) = savings **15%, 56%, −12%, 8%, 10%, 55%**.
  - The relay gain at k1% stays > 1 in all models (M3: 5.2, 2.4, 1.5, 1.3, 4.5, 2.1).
  - The energy-optimal k under D0 is 5–10% in every model.
- **Verdict:** CONF-1 and CONF-3 are robust. The catch-up saving is robust **only in Track B of UCI and Edge (~2.2×)**. [I] A static node with persistent shadowing would sit between M0 and M3.
- **Files:** `search2/energy_sensitivity.py` (sha dd829ded…), `search2/results/energy_sensitivity_2026-12-21.md`.

### E13 — R1: adaptive quantization schedules vs a tuned fixed grid (pre-reg, Stage 1), Dec 21
- **Hypothesis H-R1:** once the fixed setting of the same quantizer is tuned on a fine grid, the best published adaptive schedule saves less than 10%.
- **Setup:**
  - UCI-HAR, tuning seeds, Track A 200 / Track B 400 rounds, 138 runs (41,400 rounds), no error feedback, deadline off.
  - 23 configs: 12 fixed (bucketed QSGD s = 1…255, every bit width 2–9, bucket 512; range quantizer b 2/3/4/6) and 11 adaptive (AdaQuantFL, FedDQ, DAdaQuant variants).
  - Metric: uplink bytes to 0.97 × fedavg_ref best EMA, 2-round streak.
  - Rule: KILL if best-adaptive / best-fixed ≤ 0.85 in both tracks; PASS if ≥ 0.90 in both.
- **Result [F]:** **H-R1 PASS.**
  - Ratio at 0.97: **1.150** (A, da_q15 vs rg_b2) and **1.323** (B, aq_s02 vs rg_b3). At 0.90: 1.029 / 1.351.
  - Against a coarse literature-style grid {s3, s15, s255}: AdaQuantFL 1.04 / 1.24, FedDQ 1.17 / 1.30, DAdaQuant 0.755 (A) / 1.35 (B).
  - DAdaQuant arms were identical to s=1 up to the target. Not a bug: the level only grew after the target (first growth at round 106–167 on A, 46–118 on B).
- **Verdict:** a negative reproduction, not an IoT-J method. Vaskar chose (Dec 21) to drop R1: no Stage 2, reserved seeds untouched.
- **Files:** `search2/PREREG_R1_2026-12-21.md`, `DELTA_R1_2026-12-21.md`, `r1/r1_patch.py`, `r1_jobs.py`, `r1_run.py`, `r1_gate.py`, `r1_analyze.py` (`SHA256SUMS_r1.txt`), `search2/results/R1_stage1_summary_2026-12-21.md`. Full report on the laptop: `...\main_51fd0b7\runs\claude_exp\search2\r1\analysis\R1_stage1_report.md` (sha 4E5DEEDD…).

---

## 3. What stands, what died

| claim | status | evidence |
|---|---|---|
| Adaptive (k, b) controller beats tuned static STC | **dead** | E03, E04 |
| Published adaptive quantization schedules beat a tuned fixed quantizer | **dead** (in our setting: UCI-HAR, Stage 1 only) | E13 |
| Bytes-optimal k is not energy-optimal ("cost flip") | **weak**: 3/6 on fresh seeds; holds mainly with a dense downlink | E07, E08 |
| Relay downlink beats dense downlink in device energy | **confirmed**, robust to the radio model | E08, E12 |
| With a dense downlink, the energy-optimal k is 5–10% | **confirmed**, robust | E08, E12 |
| Catch-up downlink saves device energy | **confirmed in the simulator**; robust only in Track B (UCI/Edge ~55%) under a realistic radio; method = ResFed | E10, E12 |
| Shared-history index coding is a big win | **dead** (9–17% of uplink) | E06 |
| A general "fixed-cost law" for k* | **not supported** (β not identifiable) | E07 |
| Under a realistic radio, compute dominates device energy | **supported** (67–96%) | E12 |

### Corrections we made along the way (so nobody repeats them)
- The KT2 verdict "the cost flip dies under relay" was **wrong**. Fresh seeds gave 3/6, not 0/6.
- "First energy measurement under partial participation" was **overstated**. DoCoFL, GlueFL and FedFetch already study downlink under partial participation (bandwidth/time), and FedAQ counts RX energy.
- DoCoFL is not "bandwidth only": it proves nonconvex convergence under partial participation with stale exact anchors plus a compressed correction. DoCoFL keeps no state on the client; per-client state is ResFed.
- The DL-PP savings of 16–83% were reported before E12. Under a realistic radio they are −12% to 56%.
- DAdaQuant "never grew its level" was wrong: it grew only after the target.
- "Every mechanism is already published" overstated what we had screened (22 candidates at that point).

---

## 4. Simulator facts that distort results (please check before trusting any energy number)
1. Radio power = tier power, so the tier-3 gateway radio costs 8 W, 16× an ESP32 (`ledger/kt2_ledger.py` P_TIER, from the team hardware tiers).
2. Rate = median × 10^(N(0, 4 dB)/10) × Exp(1), floored at 1 kbps; shadowing and fading are redrawn every call; nothing persists per client (`radio.py`).
3. Missed uploads are logged as header-only bytes.
4. Under the old `100kbps_tight` deadlines, nothing binds (0% drops), so deadline-adaptivity has no job.
5. On 2dec8be the config understated CNN training FLOPs (88× UCI, 36× WISDM), so energy could never bind. With measured FLOPs (main a0b43c9) Tier 1 became energy-infeasible (84.6 J / 34.8 J vs a 3 J cap). Main 51fd0b7 switched to compact models (Tier-1 compute 0.37–2.79 J per round).
6. Client momentum 0.9 broke the Track B reference (E01).

---

## 5. Ideas considered (46 entries over three rounds; some ideas repeat across rounds)

### 5.1 Dec 17 report (`INNOVATION_REPORT_2026-12-17.md`)
| id | idea | verdict |
|---|---|---|
| A | Ledger-first paper: device energy objective + fixed-cost law + relay downlink + shared-history coding | recommended then; later weakened by KT2 (E07) |
| B | Tier-1 MCUs send forward-only class statistics instead of gradients | optional; later dropped (premise weak after compact models; CCVR, FedCMK prior art) |
| C | Side-information index coding alone | dropped (E06; KLMS, TCS prior art) |
| D | Per-round adaptive (k, b) (the repo's method) | dead (E03/E04); keep as a negative result |
| E | Hybrid zeroth-order / first-order for MCUs | dropped (HO-FL, DeComFL; negligible contribution) |
| F | LoRaWAN pivot | not now (needs a new system model) |

### 5.2 Dec 19 search (`search/CANDIDATES_2026-12-19.md`)
| id | idea | verdict |
|---|---|---|
| A | Cost flip | dead (KT2) |
| G | Per-client stateful sparse catch-up downlink | mechanism already published (ResFed, IoT-J 2024) → measured as DL-PP (E09/E10) |
| X | Let a device skip downloads | folded into G; arXiv 2610.14268 |
| B | Tier-1 forward statistics | dropped |
| I | Broadcast one merged catch-up | dropped (device RX energy unchanged) |
| F | LoRaWAN pivot | application section only |
| E | Empirical paper on where device energy goes | strongest path ("paper E") |

### 5.3 Dec 21 search, C1–C33 (`search2/CANDIDATES2.md`; kinds: A algorithm, T theory, S system, M measurement)
| id | idea (short) | verdict |
|---|---|---|
| C1 | Gap-aware predictive catch-up | ResFed linear predictor + gap scaling; ceiling 12–23% energy (M3); demoted |
| C2 | Sensitivity-weighted catch-up selection | tuning-level; dead |
| C3 | Server compensation of the stale start | DC-ASGD relabel; dead |
| C4 | Tier-aware local work | big effect, published (FedNova, HeteroFL, FjORD, FedRolex); dead |
| C5 | Energy-cost-aware unbiased client sampling | relabel of time-cost sampling; dead |
| C6 | Client subtracts its own last contribution | < 3%; dead |
| C7 | Server optimizer (FedAvgM/FedAdam) + CU | not novel, but a **missing baseline that a reviewer will ask for** |
| C8 | Convergence with per-client stateful downlink under PP | mostly covered by DoCoFL; paper-E section at best |
| C9 | Energy lower bound | infeasible by Dec 26; dead |
| C10 | Gap-adaptive q | 0–5%; small |
| C11 | Channel-aware deferral | exploits the simulator artifact; dead |
| C12 | Multicast catch-up | device energy unchanged; dead |
| C13 | NB-IoT PSM/eDRX-aware scheduling | needs hardware; dead for now |
| C14 | Closed-form design rule (DL design, q, k) | paper-E content, not a method |
| C15 | Joint E, K, k for energy-to-target | published (Luo et al. 2012.08336, AnycostFL, TALLOP) |
| C16 | Cost-aware sampling (restated) | relabel (Luo et al. 2112.11256); dead |
| C17 | Tier 1 trains on high-loss samples | FedBalancer; dead |
| C18 | Partial training on tier 1 | published; dead |
| C19 | Server optimizer / extrapolation | not novel; mandatory baseline |
| C20 | Offload tier-1 training to gateway | published; changes threat model; dead |
| C21 | Regime map: when compression pays | evaluation-level (Qiu JMLR 2023, Agarwal MLSys 2022); paper-E content |
| C22 | Critique: i.i.d. Rayleigh + 1/rate energy is set by an arbitrary floor | paper-E content |
| C23 (R1) | Adaptive schedules vs tuned fixed grid | tested (E13): negative result; dropped |
| C24 | Audit of fixed baselines in adaptive papers | done: 0 of 9 papers tune a fine fixed grid (`DELTA_R1`) |
| C25 | Theory for catch-up threshold q*(gap) | known form; downlink ≤ 12% of energy; dead |
| C26 | = C3 re-opened | DC-ASGD; dead |
| C27 | Unifying explanation of ascending vs descending schedules | explanation inside R1 only |
| C28 | Tuning-free fixed rule via short pilots | known HPO (Hyperband); practical note only |
| C29 | Mains-powered gateways do more local work | published (FedNova family); dead |
| C30 | Battery-lifetime metric | crowded; dead for this deadline |
| C31 | Seed/ranking stability of FL compression benchmarks | methodology paper (TMLR-type), low priority |
| C32 | Scale granularity vs bit width | known (QSGD bucketing); dead |
| C33 | "Early-target regime" collapses schedules | observation only |

A bias audit of the search process (B1–B7: metric lock-in, generator bias, asymmetric evidence, self-anchoring, etc.) is in `search2/BIAS_AUDIT_2026-12-21.md`. The full evidence ledger (F1–F21, I1–I7) is in `search2/EVIDENCE_LEDGER.md`.

---

## 6. Prior art we checked (closest works)
- **Catch-up / downlink under partial participation:** ResFed (Song et al., IEEE IoT-J 11(6):9458–9472, 2024; arXiv 2212.05602; full participation only); DoCoFL (arXiv 2302.00543, ICML 2023); GlueFL (arXiv 2212.01523, MLSys 2023); FedFetch (arXiv 2504.15366, INFOCOM 2025); PAO-Fed (IoT-J 2023); Artemis (2006.14591); EF21-P/PP/BC (2110.03294); MCM (2102.12528); FedAQ (2406.18156, counts RX energy).
- **Joint sparsity + quantization + resources:** Chen 2024 IoT-J; Su 2023 SPAWC; Yun 2024 TCCN; FedDamQu 2025 IoT-J; TALLOP (2610.22996); Han 2020 (2001.04756); FedLamp; CWMP (2603.22465).
- **Adaptive quantization schedules:** AdaQuantFL (2102.04487); FedDQ (2110.02291); DAdaQuant (2111.00465); Mitchell et al. (2201.02664); AdapTop-K (2210.13532).
- **Compute / rounds levers:** Luo et al. (2012.08336, 2112.11256); AnycostFL (2301.03062); FedBalancer (2201.01601); FedNova; HeteroFL; FjORD; FedRolex; FedAvgM (Hsu 2019); FedAdam (Reddi 2021); FedExP (2301.09604).
- **Still unread in full:** 2611.09935, 2611.15499, 2607.13119, 2201.03172, 2410.02478, TALLOP full text, 2409.04022.

---

## 7. Open items and suggested next steps
1. **If paper E goes ahead (3–5 weeks [G]):**
   - DoCoFL- and GlueFL-style baselines under the same energy ledger and seeds.
   - FedAvgM/FedAdam server-optimizer baselines (C7/C19).
   - A datasheet-calibrated NB-IoT/LTE-M radio model (fix §4.1–4.2) and the M0–M3 sensitivity table.
   - One locked test-split run after the protocol lock.
   - Honest framing: an evaluation paper, crediting ResFed.
2. **Re-run on the current main (ad5cd1b) before reusing anything.** `runner.py` changed by +109/−23 lines since 51fd0b7, so the patch scripts (`cu_patch.py`, `r1_patch.py`) insert code at text anchors that are untested there.
3. **WISDM:** catch-up gives no saving under realistic radio; compute is 96% of energy. Any WISDM energy claim must target compute or rounds.
4. **Not done:** R1 Stage 2 (WISDM, Edge, reserved seeds); KT-B (Tier-1 forward stats); hardware measurement.
5. **Search deadline:** Dec 26, 23:59 Dhaka. A final report and decision will follow.

---

## 8. Relation to the team's own results (main ad5cd1b, read on Dec 21)
- Protocol v7 (`docs/PROTOCOL_V7.md`): outer split seed 13, energy cap on in `configs/p2_evidence.yaml`, `stc_best_val` frozen before Test.
- P2 main block, 240 Test runs (`experiments/P2_MAIN_REPORT.md`): heterocomp − stc_best_val final test score **−0.0119** pooled (CI [−0.0187, −0.0062], p = 0.0009), driven by WISDM (−0.026 A, −0.037 B). Static `stc_capped_gr_02` has the smaller mean regret (0.0019 vs 0.0052). WISDM A: heterocomp reached the target in 0/5 seeds.
- Earlier team validation bake-offs (Dec 15, seed 13, legacy RNG): RD λ10 beat topk2 6/6 on bytes-to-target, but STC sent fewer bytes in 3/6; our G0 (E03) later showed the comparison baseline (STC 5%) was too weak.
- [I] This agrees with E03/E04/E13: tuned static compression is as good as or better than adaptive control in this simulator.
- Vaskar's laptop checkout `D:\HeteroCompFL` was fast-forwarded to ad5cd1b on Dec 21. The experiment clone `runs\claude_exp\main_51fd0b7` stays at 51fd0b7.

---

## 9. Where the files are
- **Claude project folder** (not in the team repo): `heterocomp-fl/` with subfolders:
  - `problems-audit-2026-12-16/` (E01–E02)
  - `validation-plan-2026-12-17/` (E03–E04)
  - `innovation-2026-12-17/` (E05–E13): `analysis/`, `laptop/`, `ledger/`, `dl_pp/`, `results/`, `search/`, `search2/` (incl. `r1/`, `results/`)
  - `audit-2026-12-15/` (earlier code audit; its RNG-split fix was merged as PR #2)
  - KT2 outputs one level above `heterocomp-fl/` (project-files root): `KT2_report_2026-12-19.md`, `KT2_results_2026-12-19.json`, `KT2_stdout_2026-12-19.txt`.
- **Laptop** (raw run folders, logs, some JSONs): `D:\HeteroCompFL\runs\claude_exp\` (folders `cx`, `innov`, `main_51fd0b7\runs\claude_exp\{ledger, dlpp, search2}`). `runs/` is git-ignored.
- **Notion** (Vaskar's workspace): final search report (Decision) and paper-E outline.

### Script hashes (SHA256, frozen)
| file | sha256 |
|---|---|
| validation-plan `VALIDATION_PLAN_2026-12-17.md` | 5077665b… |
| `cx/cx_run.py` / `cx_jobs.py` / `cx_analyze.py` | 410ce687… / 7d4a378d… / d4297e77… |
| `ledger/kt2_ledger.py` / `kt2_jobs.py` / `kt2_gate.py` | bd002938… / eba1b479… / e499970f… |
| `ledger/conf_jobs.py` / `conf_claims.py` | 9f7cc186… / a1ba1d72… |
| `dl_pp/cu_patch.py` / `cu_run.py` / `cu_jobs.py` / `cu_ledger.py` | 3377e70a… / bb1d9904… / 93bd97ea… / 739ffea4… |
| `dl_pp/cu_conf.py` | 8d3c2fdd… |
| `search2/energy_breakdown.py` / `energy_sensitivity.py` | 7d203cae… / dd829ded… |
| `search2/r1/r1_patch.py` / `r1_jobs.py` / `r1_run.py` / `r1_gate.py` / `r1_analyze.py` | 87af33e7… / aed47055… / ea5b7c16… / fefc2043… / d5f3d171… |
| `search2/PREREG_R1_2026-12-21.md` | 47a0fc98… |

Full hashes are in the `SHA256SUMS*.txt` files next to each script.
