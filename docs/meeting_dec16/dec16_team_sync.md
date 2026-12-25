> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# HeteroComp-FL — Dec 16 Team Sync & Architecture Sign-Off

> **Protocol Note:** All bake-off numbers below (`bakeoff_v1`, `bakeoff_v2`) are **strictly Validation-split only (`seed=13`, `120` rounds, `100kbps_tight`, zero Test-split access)** and were reconciled with **PR #1 ([`audit_brief/AUDIT.md`](audit_brief/AUDIT.md) & [`DEC16_BRIEFING.md`](audit_brief/DEC16_BRIEFING.md))** and **PR #2 (`431c7b2`, measurement integrity fixes)**. Source reports: [`BAKEOFF_V1_REPORT.md`](../../experiments/BAKEOFF_V1_REPORT.md), [`BAKEOFF_V2_REPORT.md`](../../experiments/BAKEOFF_V2_REPORT.md), [`edge_leak_audit.json`](../../experiments/edge_leak_audit.json).

Interactive browser deck: [`dec16_team_sync.html`](dec16_team_sync.html) *(note: `.pptx` omitted because `python-pptx` is not installed; open `.html` in Edge/Chrome or append `#slide=1..10`)*.

---

## Slide 1 — Title, Verified 4-Author Roster & Target Venue

### *HeteroComp-FL: Deadline-Constrained Mixed-Precision Golomb-Coded Compression for Non-IID Federated IoT*

| Order | Author | Verified ORCID iD | Email | Affiliation (BIT, Beijing, China) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Mohammad Hamim** | [`0009-0000-9034-9027`](https://orcid.org/0009-0000-9034-9027) | `3820261041@bit.edu.cn` | School of Computer Science and Technology |
| **2** | **Nurul Hakim Asif** | [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) | `3820261038@bit.edu.cn` | School of Computer Science and Technology |
| **3** | **Bishal Poudel** | [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) | `bishalpoudel607@gmail.com` | **School of Cyberspace Science and Technology** |
| **4** | **Vaskar Biswas** | [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) | `vaskarstudy@gmail.com` | School of Computer Science and Technology |

- **Primary Target:** *IEEE Internet of Things Journal (IEEE IoT-J)* — **Single-Blind**, **Traditional Subscription (\$0 APC)**, strict **$\le 8$ IEEEtran two-column pages** (**\$175/page** > 8 pages; backup: *Elsevier Ad Hoc Networks*).
- **Verified Repo Baseline (`ha-pilot-v6-preflight`, post-PR #3):** **`73` passing `pytest` tests**, **`31` `mypy`-clean source files**, **`ruff` clean**, `flwr` removed (`framework: native-pytorch`), `deadlines.enforce_energy_cap: false`, measured fwd+bwd FLOPs (`17.632 / 7.245 / 0.078` MFLOPs/sample), `uplink_only` `bytes_to_target` (+ separate downlink logging), and all `4` ORCIDs & BIT schools synced.

> **Speaker Notes:** Since PR #1 (`c7c008c`), PR #2 (`431c7b2`), and PR #3 (`D3.1` unification), we resolved pre-Pilot-v6 blockers (`enforce_energy_cap: false`, Windows `profile_sbc.py`) and aligned `F10` physical profiling on `ESP32-S3-DevKitC-1 N8R8` + `EdgeMLP` (`Edge-IIoTset`, partial 1-of-3 dataset scope). All 73 tests, 31 mypy source files, and ruff checks pass cleanly.

---

## Slide 2 — External Audit (`PR #1`) & Measurement Fixes Landed (`PR #2`)

### 6 Audit Flaws Addressed Before Test Sweeps (`PR #1` Findings → `PR #2` Code)
1. **`F5` — `Edge-IIoTset` Serialization Leak (Done):** Canonicalized mixed `'0'`/`'0.0'` columns (`7 -> 0`), removed `333,473` exact dupes (`PASS` canary).
2. **`F3` — Energy Claim Reframed (Done):** `Energy-Bind % = 0.0%` (`60/60` runs); framed strictly as **Deadline-Constrained IoT Uplinks**, logging TX energy (J) as a measured outcome.
3. **`F6` / RNG / Channel / Streak Fixes — LANDED IN PR #2 (`431c7b2`):**
   - **DONE (`repro.py`):** Pre-registered **`protocol_sha256` / `run_config_sha256`** fingerprinting + `RunRngs` **split-stream Common Random Numbers** (`tiers`, `selection`, `channel`, `csi`, `batches(cid)`).
   - **DONE (`runner.py`):** Unified **`_true_channel_check`** across all paths, **`_next_baseline_residual`** (missed updates never drain EF memory), & config-driven `sparse_bits`/`capped_ratios`.
   - **DONE (`metrics.py`):** **`target_streak_stats()`** (`rounds_at_or_above_target`, `longest_streak`, `first_round`).
4. **`F11` — CSI Noise Honesty (Queued in D3.1):** `bakeoff_v2`'s `±15%` uniform noise × `0.85` backoff (`1.15 × 0.85 = 0.9775 < 1`) guaranteed `0%` misses by construction while failing $\tau$ at `120r`. D3.1 upgrades `F11` to **Gaussian/log-normal CSI error ($\sigma \in \{10\%, 20\%\}$)** across backoff $\beta \in \{1.0, 0.90, 0.85\}$ over `200r`.

> **Speaker Notes:** Highlight PR #2 explicitly: SHA-256 config hashing, RNG stream isolation, unified physical deadline/EF checks across legacy baselines, and streak telemetry are already live and tested on `main` (`test_measurement_integrity.py`).

---

## Slide 3 — Data Integrity Breakthroughs (`WISDM-W` & Leak-Free `Edge-IIoTset`)

### 1. `WISDM v2.0`: Pocket Phone (`WISDM-P`) → Dominant Wrist (`WISDM-W`)
- **Root Cause (`Diagnostic`):** `12/18` WISDM activities are wrist/hand gestures invisible to a pocket phone (`Variant A`: `0.8477` train acc vs. `0.2510` Test @ Best Val; `0.2543` SGD).
- **Fix Verified (`Variant C`):** Switched to `watch/accel` + `watch/gyro` resampled to **`20 Hz`**, per-window centered accel + `[||a_c||_2, ||g||_2]` (**`8` ch**), dropped `ch_mean` (`24,534` params): centralized accuracy jumped **3×** to **`0.7515`** (SGD `0.03`) / **`0.7470`** (Adam `1e-3`).

### 2. `Edge-IIoTset`: Eliminating the `F5` Serialization Leak (`PASS`)
- Removed **`333,473`** exact duplicates (`2,219,201 -> 1,885,728` unique rows), **`0`** cross-split duplicates across `10 / 2 / 3` contiguous blocks, mixed absence columns **`7 -> 0`**:

| Audited Canary Metric (`Normal` vs. `Attack`, Held-Out Val) | BEFORE Fix | AFTER Fix | Notes |
| :--- | ---: | ---: | :--- |
| `dns.qry.name.len` (Stump / Gaussian NB) | `0.9993 / 0.9999` | **`0.7233 / 0.7233`** | Collapses to chance majority (`0.7234`) |
| `mqtt.protoname` / `conack.flags` / `topic` (NB) | `1.0000` | **`0.3330–0.3331`** | Mixed `'0'`/`'0.0'` artifact eliminated |
| `46`-Feature Gaussian NB Canary | `0.6020` | **`0.2736`** | Max 1-col accuracy `0.8232` (**Verdict: `PASS`**) |
| Zero-Miss `fedavg_ref` Validation Macro-F1 (`120r`) | Inflated (`~0.58`) | **`0.408–0.418`** (A) / **`0.346–0.364`** (B) | Realistic 15-class IoT IDS difficulty |

> **Speaker Notes:** PR #1 independently verified that all dataset hygiene—subject-disjoint splits, train-only normalization, and Edge-IIoTset dedup-before-split—is clean with zero leakage.

---

## Slide 4 — Hardened Architecture (`UnifiedRD` Target State) & Golomb-Rice Wire Coding

![Hardened Architecture](fig_architecture_hardened.png)

- **Three IoT Tiers (`60% / 30% / 10%`):** `ESP32-S3-DevKitC-1 N8R8` (`0.5 W`, `1.5s`; primary `F10` physical target on `EdgeMLP` / `Edge-IIoTset` only, partial 1-of-3 scope), `Pi Zero 2 W` (`1.2 W`, `2.0s`; simulated Tier 2, optional Python parity), `Jetson` (`8 W`, `2.0s`) over fading links. (`D3.1` unified controller + `Budget`; `deadlines.enforce_energy_cap: false`, measured fwd+bwd FLOPs `17.632 / 7.245 / 0.078`, `uplink_only` `bytes_to_target` + separate downlink log.)
- **Exact Lossless Wire Codec:** $\text{index\_bits} = \min(\text{golomb\_rice\_bits}(\text{sorted\_idx}, d), d)$ with $m = 2^{\lfloor \log_2(0.69 d / k) \rfloor}$ + `448b` header (`+32b` Dual-Init centroids).
- **Online Mixed-Precision RD Controller & Contractive EF:** Target menu **`{sp_1b, sp_2b, sp_4b}`** (config-wired via PR #2, zero-deadzone Dual-Init 2-bit **Prop. 1**, **`k_cap(b)`** fade fallback, runtime $\delta_{\min}=0.05$ check, `Fed-EF` unbiased active-set aggregation).

> **Speaker Notes:** Be transparent with the team: in `431c7b2`, the proposed `{sp_1b, sp_2b, sp_4b}` menu is now config-wired (`compression.unified.sparse_bits`), while unifying legacy `JointCompressionController` and the single 448-bit `Budget` reserve is D3.1's first deliverable.

---

## Slide 5 — Bake-Off v1 & v2 Validation Evidence (`seed=13`, `100kbps_tight`, Val ONLY)

### Method Precision & `stc_capped_gr` Findings
- **`stc_capped_gr` (Exact Semantics):** **1-bit scaled-sign on Top-$k$** (reconstructing **3-level sparse ternary `{-μ, 0, +μ}` in $\mathbb{R}^d$**, matching Sattler et al. STC). Notice STC does **not** claim or enforce $\delta_{\min}$, so `min_delta` is reported only as a structural property of our `UnifiedRD` controller—not a baseline disqualifier.
- **`bakeoff_v1` (`65` runs):** `topk2_capped_gr` (Dual-Init 2-bit) hit `0.00%` misses `6/6` and beat `topk4_capped_gr` on `5/6` (`+21.9 pp` Val EMA on `UCI-HAR` Track B: `0.5177` vs. `0.2990`).
- **`bakeoff_v2` (`35` runs, `±15%` uniform CSI noise w/ `0.85` backoff):**
  - `0.00%` misses (`35/35`)—expected by construction under bounded `±15%` × `0.85` (`0.9775 < 1`).
  - Under CSI noise at `120r`, **`topk2_capped_gr` reached $\tau=0.9000$ (`0.9251`)**, while **`unified_rd_v2`** ended below $\tau$ (`0.8973 / 0.8799 / 0.8922` for `lam2/5/10`) and **`stc_capped_gr`** reached `0.8907` (`NR`).

| Method (`100kbps_tight`, `120r`, Oracle CSI) | Reached (`6` regimes) | `0%` Misses | `WISDM` Behavior (`v2`) | Validation Status |
| :--- | :---: | :---: | :--- | :--- |
| **`stc_capped_gr`** (`1b` scaled-sign on Top-$k$) | `4/6` (plus `WISDM-A` streak-1) | `6/6` | `A`: `0.6103 > 0.6080` (`streak=1`, `NR`); `B`: `0.4992 < 0.5160` (true stall) | Strongest byte rival (`3/4` `b2t`, `5/6` KB) |
| **`topk2_capped_gr`** (`2b` Dual-Init static) | `6/6` | `6/6` | Reaches `A` (`0.6165`) & `B` (`0.5486`); only CSI `τ`-reach at `120r` | Strong multi-bit baseline |
| **`unified_rd_v2_lam10`** (`{1,2,4,8}b` online) | **`6/6`** | **`6/6`** | Reaches `6/6`; beats `topk2` bytes `6/6`, loses `3/4` `b2t` vs `stc_capped_gr` | Needs `sp_8b` drop + `200r` + Gaussian CSI |

> **Speaker Notes:** PR #1 caught two subtle distortions we fixed right here: first, `stc_capped_gr` really does reconstruct 3-level `{-μ, 0, +μ}` in R^d, so we must take its byte competitiveness seriously rather than dismissing it via `delta_min`; second, `WISDM-A` actually hit `0.6103 > 0.6080` once at round 120 (`longest_streak=1`), while `WISDM-B` genuinely stalled at `0.4992 < 0.5160`.

---

## Slide 6 — Complete 3-Way Validation Table (`stc_capped_gr` vs `topk2` vs `unified_rd_v2_lam10`)

All `6` settings (`100kbps_tight`, `120r`, `seed=13`, Validation ONLY) with **`stc_capped_gr`** side-by-side:

| Regime ($\tau_{\text{val}}$) | `stc_capped_gr` (`b2t` / KB / EMA) | `topk2_capped_gr` (`b2t` / KB / EMA) | `unified_rd_v2_lam10` (`b2t` / KB / EMA) | `lam10` vs `topk2` (`b2t` / KB / J) | `lam10` vs `stc` Winner (`b2t`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `UCI-HAR A` (`0.9000`) | **`683.2` / `822.3`** / `0.9175` | `1674.9 / 2717.2` / `0.9295` | `1499.1 / 1499.1` / `0.9078` | `-10.5% / -44.8% / -23.8%` | **`stc`** (`2.19×` fewer `b2t`) |
| `WISDM-W A` (`0.6080`) | `NR*` / **`1528.7`** / `0.6103*` | `3845.7 / 5128.8` / `0.6165` | **`2659.2`** / `3418.6` / `0.6135` | `-30.9% / -33.3% / -18.3%` | **`lam10`** (`stc` `streak=1` `NR*`) |
| `Edge-IIoT A` (`0.3884`) | **`282.0` / `413.1`** / `0.4135` | `938.6 / 1375.1` / `0.4148` | `470.0 / 718.0` / `0.4160` | `-49.9% / -47.8% / -31.3%` | **`stc`** (`1.67×` fewer `b2t`) |
| `UCI-HAR B` (`0.3190`) | **`157.5`** / `2344.5` / `0.5870` | `506.0 / 7732.4` / `0.5325` | `461.7` / **`2267.1`** / `0.3480` | `-8.8% / -70.7% / -36.7%` | **`stc`** (`2.93×` fewer `b2t` + higher EMA) |
| `WISDM-W B` (`0.5160`) | `NR` / `2556.3` / `0.4992` | `6018.6 / 8482.2` / `0.5486` | **`3358.1`** / `4635.6` / `0.5393` | `-44.2% / -45.3% / -22.5%` | **`lam10`** (`stc` fails `0.4992 < τ`) |
| `Edge-IIoT B` (`0.3259`) | `653.4` / **`1664.9`** / `0.3444` | `3054.8 / 5626.3` / `0.3569` | **`528.3`** / `2734.0` / `0.3523` | `-82.7% / -51.4% / -34.5%` | **`lam10`** (`-19.1%` vs `stc` `b2t`) |

- *`WISDM-W A` note:* `stc_capped_gr` ended at Val EMA `0.6103 > τ=0.6080` (`longest_streak = 1` under the 2-consecutive-round rule), whereas `WISDM-W B` is a clear failure (`0.4992 < 0.5160`).
- **Honest Summary:** Against `topk2_capped_gr`, `unified_rd_v2_lam10` wins **`6/6`** (`-37.8%` mean `b2t`, `-48.9%` mean Total KB, `-27.8%` TX energy). Against `stc_capped_gr`, static 1-bit wins `3/4` mutually reached `b2t` settings and `5/6` Total KB—proving why **Step D3.1–D3.2** must close both the `sp_8b` trap and full Pareto efficiency vs. STC.

> **Speaker Notes:** Putting `stc_capped_gr` directly into Slide 6 keeps us intellectually honest. The story is crystal clear: `unified` already dominates fixed 2-bit Top-k on 6/6, and beats STC on WISDM-W and Edge-IIoT Track B, while STC remains cheaper in bytes on easy regimes—which motivates Step D3 cleanly.

---

## Slide 7 — Honest Flaws & Gated Step D3.1 / D3.2 Plan

### Remaining Gaps Diagnosed in `bakeoff_v2` & `PR #1`
1. **Architecture & Budget Split (`PR #1 C1/C6`):** Legacy `heterocomp` (`JointCompressionController`) vs. `BAKEOFF_METHODS` (`UnifiedRDController`) reserve 448 header bits inconsistently; `flwr==1.45.0` is unused in active simulation (`fl/runner.py` is native PyTorch).
2. **`UCI-HAR Track B` `sp_8b` Trap (`81.2%–95.7% sp_8b`):** `unified_rd_v2` stalled at `0.3480–0.4373` vs. `topk2` (`0.5325`) & `stc` (`0.5870`).
3. **CSI Honesty (`F11`):** `±15%` bounded noise + `0.85` backoff guarantees `0%` misses by math while failing `τ` at `120r`.

### Step D3.1 — Unification & Pre-Registered Validation Gate *(Immediate)*
- **Single Pipeline & Single `Budget` Object:** Promote `UnifiedRDController` as canonical `heterocomp` (archive legacy `JointCompressionController`), fix the 448-bit reserve once, verify byte parity, and drop unused `flwr` simulator claims.
- **Trim & Pre-Register (`configs/base.yaml` + `protocol_sha256`):** Freeze `sparse_bits: [1, 2, 4]`, pre-registered **`200`-round horizon** (re-anchoring `τ`), and upgrade `F11` to **Gaussian/log-normal CSI error ($\sigma \in \{10\%, 20\%\}$)** across $\beta \in \{1.0, 0.90, 0.85\}$ using PR #2's split-stream CRN.
- **Conditional Step D3.2 Gate:** **Only add per-tensor Top-$k$ if `sparse_bits: [1, 2, 4]` at `200r` still shows conv-layer starvation on `UCI-HAR Track B`** (keeping complexity disciplined for the 8-page budget).

> **Speaker Notes:** Notice the clean scope discipline: D3.1 unifies the codebase cleanly first and tests `[1, 2, 4]` at a pre-registered 200-round horizon with realistic unbounded CSI noise. Per-tensor Top-k (D3.2) triggers only if UCI-HAR Track B still exhibits layer starvation.

---

## Slide 8 — Sharpened Contribution & Literature Positioning

### Claims Tightened to What Evidence Actually Supports
- **Claim Scope (Post-Audit):** Client-local online mixed-precision compression (`{1b, 2b, 4b}` + Golomb-Rice/bitmask) under hard wireless deadlines (`F11` Gaussian CSI backoff + runtime $\delta_{\min}=0.05$ check, `enforce_energy_cap: false`, `uplink_only` `bytes_to_target` + separate downlink logging, native PyTorch without `flwr`), **Proposition 1** (Dual-Init 2-bit calibration/contraction), **`Fed-EF`** citation for partial participation, and primary physical **`ESP32-S3-DevKitC-1 N8R8` (`EdgeMLP` on `Edge-IIoTset` only, partial 1-of-3 scope)** verification (`F10`; optional Pi Zero 2 W parity).
- **Metrics Integrity (PR #2):** Report full **accuracy-vs-cumulative-bytes Pareto curves** (with 5-seed 95% CIs / bootstrap), `bytes_to_target` at frozen $\tau$, plus `target_streak_stats()` (`best_ema`, `longest_streak`)—never claiming "beats all baselines unconditionally."

| Baseline | Online Sparsity + Bit-Width | Wire Parity | Contractive EF / Robustness | Differentiation vs. `HeteroComp-FL` |
| :--- | :---: | :---: | :---: | :--- |
| **`STC`** (*IEEE TNNLS* 2020) | Static `1b` (`{-μ,0,+μ}`) | Golomb-Rice | No $\delta_{\min}$ claim | Fails `WISDM-B` (`0.4992`); `HeteroComp` adds `2b/4b` adaptation |
| **`AnycostFL`** (*INFOCOM* 2023) | Offline rate map | No | Heuristic (`5%–8%` drops) | Tail-aware distortion + runtime $\delta_{\min}$ + `fed_ef` framing |
| **`SQFL` / `JointSQ`** (2024) | Joint $(k,b)$ | Idealized | Channel-allocation dep. | Lossless Golomb/bitmask + Dual-Init 2b + `ESP32-S3` `Edge-IIoTset` HW |
| **`FL-CATE`** (*IEEE IoT-J* 2025) | FP32 Top-$B$ only | Packet FP32 | Yes | Collapses to `k/d=0.01`; quantized `{1b,2b,4b}` stays feasible |
| **`adaMC` / `GRACE-FL` / `EFSkip`** (2025) | FP32 / skip / single | No | Aux nets / skip | Zero +2 MB aux-net MCU RAM; intra-round deadline adaptation |
| **`FedSparQ`** (*IEEE FLTA* 2025) | EMA Top-$k$ + FP16 | FP16 | Yes (`50%+` misses) | `8×–16×` denser bit-widths under tight fading uplinks |
| **`FedAdaptQ`** (*DCHPC* 2026) | Heuristic `8b`/`4b` | No | **No EF** | Adds contractive EF + lossless wire coding |

> **Speaker Notes:** Narrowing the paper claim from "beats all baselines" to exact empirical dominance over `topk2`/fixed-precision methods while reporting full Pareto curves vs. STC makes our positioning virtually immune to Reviewer 1/2 attacks.

---

## Slide 9 — End-to-End Gated Roadmap & Compact 8-Page Experimental Plan

![Publication Roadmap](fig_publication_roadmap.png)

*(See also PR #1's detailed gate timeline in [`audit_brief/fig_d3_to_journal_roadmap.svg`](audit_brief/fig_d3_to_journal_roadmap.svg).)*

1. **D3.1 Unification & Pilot v6 Kill Gate (Code Ready on Preflight):** Unified `CompressionPipeline` + single `Budget`, `UnifiedRD` promoted to `heterocomp`, `flwr` removed (`native-pytorch`), `deadlines.enforce_energy_cap: false` (FLOPs `17.632 / 7.245 / 0.078`, `uplink_only` `bytes_to_target` + separate downlink log), `sparse_bits: [1, 2, 4]`, `200r` + Gaussian `F11` CSI. **Conditional D3.2:** Trigger per-tensor Top-$k$ *only* if `UCI-HAR Track B` still shows conv-layer starvation.
2. **5-Seed Evidence Campaign (`{13, 29, 47, 71, 101}`):** `UCI-HAR`, `WISDM-W`, leak-free `Edge-IIoTset` across Track A + Track B ($\alpha \in \{0.1, 0.5\}$), **`rc-non-iid` swap control**, `4` core ablations (`lambda_rd=0`, no Dual-Init 2b, no `sp_1b`, no staleness decay) + dropout stress (`10%`, `30%`), full Pareto curves + 95% CIs (`protocol_sha256` & `runs/` JSONLs deposited).
3. **Physical `ESP32-S3` Profiling (`F10`) & 8-Page Manuscript:** Primary target **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + **`EdgeMLP` on `Edge-IIoTset` only** *(explicitly partial 1-of-3 dataset scope)*; borrowed Pi Zero 2 W optional for separately labeled Python parity only. Finalize Proposition 1 + `Fed-EF` section, submit **$\le 8$ pages** to *IEEE IoT-J* (**Traditional `$0` APC**; `$175`/page > 8 pp).

> **Speaker Notes:** Highlight how clean the D3.1 -> Conditional D3.2 -> Pilot v6 -> 5-Seed -> Pi Zero 2 W -> 8-page IoT-J submission pipeline is, and point out `audit_brief/fig_d3_to_journal_roadmap.svg` for the date-by-date schedule.

---

## Slide 10 — 4-Author Workstream Ownership & Dec 16 Decisions to Lock

| Author | Track & Modules Owned | Dec 16 → Submission Deliverables |
| :--- | :--- | :--- |
| **Mohammad Hamim** (`@md-hameem`) | **Track 1 — Systems & Edge HW** (`systems/`, `fl/`, Kaggle T4 x2, ESP32-S3) | Preflight + Pilot v6 + 5-seed Kaggle sweeps, primary `F10` **1× `ESP32-S3-DevKitC-1 N8R8`** (`EdgeMLP` / `Edge-IIoTset`, partial 1-of-3 scope) + optional Pi Zero 2 W parity |
| **Nurul Hakim Asif** (`@Aatist`) | **Track 4 — IEEE IoT-J Manuscript** (`paper/main.tex`, figures, `references.bib`) | Draft 8-page two-column IEEEtran manuscript, vector Pareto figs/tables, audit 28–30 BibTeX entries, prepare Traditional `$0` APC & PSPB AI disclosure |
| **Bishal Poudel** (`@theanxiuser`) | **Track 2 — Compression & Theory** (`compression/`, `baselines/`) | Execute D3.1 single `CompressionPipeline` (`{1b,2b,4b}`), conditional D3.2 per-tensor gate, STC / Gaussian CSI parity, Proposition 1 + `Fed-EF` section |
| **Vaskar Biswas** (`@Vaskar71`) | **Track 3 — Data & Evaluation** (`data/`, `models/`, `eval/`) | Deposit `runs/` + 5-seed bootstrap CIs / Pareto curves, verify `target_streak_stats()`, `rc-non-iid` swap control, and ablation plots |

### 5 Decisions to Lock Today (Dec 16)
1. **Method of Record:** Promote `UnifiedRDController` as canonical `heterocomp`; execute **Step D3.1** unification (single `Budget`, drop unused `flwr` claims, remove legacy duplicate branch).
2. **Menu, Horizon & CSI Protocol:** Lock `sparse_bits: [1, 2, 4]` + `200r` pre-registered horizon (re-anchor $\tau$) + Gaussian/log-normal `F11` CSI ($\sigma \in \{10\%, 20\%\}$); trigger D3.2 per-tensor *only* if `UCI-HAR-B` conv starvation persists.
3. **Evaluation Metrics Policy:** Primary = Pareto accuracy vs. cumulative wire bytes (95% CIs); include `stc_capped_gr` (`1b` scaled-sign Top-$k$) alongside `topk2` and `target_streak_stats()`.
4. **Config Lock & Artifacts:** Freeze `protocol_sha256` (`repro.py` landed in PR #2) and commit/archive full `summary.json` + JSONL logs before running Test sweeps.
5. **Lock `F10` Physical Scope (`ESP32-S3-DevKitC-1 N8R8` + `EdgeMLP` on `Edge-IIoTset` only, optional Pi Zero 2 W parity), Author Order (`Hamim -> Asif -> Poudel -> Biswas`) & Owner.**

---

## Q&A Backup Notes (Anticipated Questions)

- **Q1: Did PR #2 change any historical `bakeoff_v1`/`v2` report numbers?**
  - **No.** PR #2 added split-stream RNG (`rng_streams: split`, while keeping `legacy` mode for pre-Dec-15 exact bit-for-bit replay), `_true_channel_check`, `_next_baseline_residual`, `target_streak_stats()`, `protocol_sha256`, and `sparse_bits` config validation—tested across `42` passing `pytest` tests (`431c7b2`). `BAKEOFF_V1_REPORT.md` and `BAKEOFF_V2_REPORT.md` remain untouched historical archives.
- **Q2: Why call `stc_capped_gr` "1-bit scaled-sign on Top-$k$" instead of saying it isn't STC?**
  - Applying `±μ` on the Top-$k$ selected coordinates and zero elsewhere reconstructs the exact 3-level `{-μ, 0, +μ}` sparse ternary vector in $\mathbb{R}^d$ matching Sattler et al.'s STC payload format (Golomb-Rice indices + 1 float32 `μ`).
- **Q3: Why gate D3.2 per-tensor Top-$k$ instead of jumping straight into it?**
  - Simply removing `sp_8b` (`[1, 2, 4]`) + extending to `200r` may already resolve `UCI-HAR Track B` cleanly without adding extra algorithm complexity to an 8-page paper; gating avoids over-engineering unless validated data proves conv starvation remains.
