# HeteroComp-FL — Dec 16 Team Sync & Architecture Sign-Off

> **Protocol Note:** All bake-off numbers below (`bakeoff_v1`, `bakeoff_v2`) are **strictly Validation-split only (`seed=13`, `120` rounds, `100kbps_tight`, zero Test-split access)**. All numbers trace directly to [`experiments/BAKEOFF_V1_REPORT.md`](../../experiments/BAKEOFF_V1_REPORT.md), [`experiments/BAKEOFF_V2_REPORT.md`](../../experiments/BAKEOFF_V2_REPORT.md), [`experiments/edge_leak_audit.json`](../../experiments/edge_leak_audit.json), and [`docs/RESEARCH_LOG.md`](../RESEARCH_LOG.md).

Interactive browser deck: [`dec16_team_sync.html`](dec16_team_sync.html) *(note: `.pptx` omitted because `python-pptx` is not installed in the local Python environment; open the standalone `.html` deck in Edge/Chrome or present directly from this Markdown guide).*

---

## Slide 1 — Title, Verified 4-Author Roster & Target Venue

### *HeteroComp-FL: Deadline-Constrained Mixed-Precision Golomb-Coded Compression for Non-IID Federated IoT*

| Order | Author | Verified ORCID iD | Email | Affiliation (BIT, Beijing, China) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Mohammad Hamim** | [`0000-0002-2503-4202`](https://orcid.org/0000-0002-2503-4202) | `3820261041@bit.edu.cn` | School of Computer Science and Technology |
| **2** | **Nurul Hakim Asif** | [`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716) | `3820261038@bit.edu.cn` | School of Computer Science and Technology |
| **3** | **Bishal Poudel** | [`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604) | `bishalpoudel607@gmail.com` | **School of Cyberspace Science and Technology** |
| **4** | **Vaskar Biswas** | [`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663) | `vaskarstudy@gmail.com` | School of Computer Science and Technology |

- **Primary Target:** *IEEE Internet of Things Journal (IEEE IoT-J)* — **Single-Blind**, **Traditional Subscription (\$0 APC)**, strict **$\le 8$ IEEEtran two-column pages** (**\$175/page** mandatory overlength charge beyond 8 pages).
- **Backup Target:** *Elsevier Ad Hoc Networks*.
- **Artifact & Verification Baseline:** `pytest`, `mypy src`, `ruff`, `CITATION.cff`, and [`paper/main.tex`](../../paper/main.tex) synced across all 4 ORCIDs and BIT schools.

> **Speaker Notes:** Welcome everyone to the Dec 16 sync. We paused deliberately after our two validation bake-offs (`bakeoff_v1` and `bakeoff_v2`) so the whole team signs off on the final hardened design before we burn Kaggle T4 hours on 5-seed Test sweeps. All 4 ORCIDs and BIT school affiliations—specifically distinguishing Bishal's School of Cyberspace Science and Technology—are already verified in `CITATION.cff`, `pyproject.toml`, and `paper/main.tex`.

---

## Slide 2 — Why We Audited Hard Before 5-Seed Sweeps (`F1`–`F6`)

Running 5-seed sweeps too early would have invalidated our manuscript. An external audit flagged **6 blocking flaws (`F1`–`F6`)**, all addressed **before** Test evaluation:

1. **`F5` — `Edge-IIoTset` Serialization Leak (`arXiv:2608.15761`):** Mixed `'0'` vs. `'0.0'` absence spellings leaked attack vs. normal labels at up to `0.9999` single-column accuracy, alongside `333,473` exact duplicate rows.
2. **`F3` — Vacuous "Energy-Aware" Constraint Claim:** Across all `60` validation runs in `bakeoff_v1`, **`Energy-Bind % = 0.0%`** (`0.5 W * 1.5s << 3.0 J`). We dropped the energy-constraint claim and reframed strictly to **Deadline-Constrained Non-IID IoT Uplinks**, logging TX energy (J) as a measured outcome.
3. **`F1 / F7` — Real Lossless Wire Coding & Missing Dense/STC Baselines:** Replaced idealized `k*ceil(log2 d)` bit proxies with lossless **Golomb-Rice + bitmask** wire coding and added `stc_golomb_ef`, `stc_capped_gr`, `topk2_capped_gr`, `dense_sign_ef`, `dense_2bit_ef`, and `anycost_rate_map`.
4. **`F2 / F4` — Theory & Closed-Form Overclaiming:** Dropped the "closed-form" claim and vacuous full-participation Theorem 1; replaced with **`Fed-EF`** citation for partial-participation non-convex convergence + concise **Proposition 1** (Dual-Init 2-bit calibration/contraction).
5. **`F11` — Imperfect CSI Breaks Naive `0%` Misses:** Added **`csi_backoff_factor = 0.85`** under `±15%` channel rate noise (`0.00%` misses restored in `bakeoff_v2`).
6. **`F6` — Pre-Registered Config Hash:** Freeze exact hyperparameter/menu SHA-256 hash on Validation **before** unlocking Test runs.

> **Speaker Notes:** Every hour spent auditing pre-Test saved months of reviewer rejections. Instead of defending a vacuous energy bound (`0.0%` binding) or an `Edge-IIoTset` serialization artifact that makes any MLP look suspiciously good, we confronted all six flaws cleanly on the Validation split alone.

---

## Slide 3 — Data Integrity Breakthroughs (`WISDM-W` & Leak-Free `Edge-IIoTset`)

### 1. `WISDM v2.0`: Pocket Phone (`WISDM-P`) → Dominant Wrist (`WISDM-W`)
- **Root Cause (`Diagnostic`):** `12/18` WISDM activities are hand/wrist gestures invisible to a pocket phone (`Variant A`: `0.8477` train acc vs. `0.2510` Test @ Best Val; `0.2543` SGD).
- **Fix Verified (`Variant C`):** Switched to `watch/accel` + `watch/gyro` resampled to uniform **`20 Hz`**, per-window mean-centered accel + `[||a_c||_2, ||g||_2]` (**`8` channels**), dropped raw `ch_mean` (`24,534` params): centralized accuracy jumped **3×** to **`0.7515`** (SGD `0.03`) / **`0.7470`** (Adam `1e-3`).

### 2. `Edge-IIoTset`: Eliminating the `F5` Serialization Leak (`PASS`)
- **Deduplication & Contiguous Streams:** Removed **`333,473`** exact feature duplicates (`2,219,201 -> 1,885,728` rows), leaving **`0`** cross-split duplicates across `10 / 2 / 3` contiguous stream chunks.
- **Placeholder Canonicalization:** Mixed absence columns dropped from **`7 -> 0`**:

| Audited Canary Metric (`Normal` vs. `Attack`, Held-Out Val) | BEFORE Fix | AFTER Fix | Notes |
| :--- | ---: | ---: | :--- |
| `dns.qry.name.len` (Stump / Gaussian NB) | `0.9993 / 0.9999` | **`0.7233 / 0.7233`** | Collapses to chance majority (`0.7234`) |
| `mqtt.protoname` / `conack.flags` / `topic` (NB) | `1.0000` | **`0.3330–0.3331`** | Mixed `'0'`/`'0.0'` artifact eliminated |
| `46`-Feature Gaussian NB Canary | `0.6020` | **`0.2736`** | Max 1-col accuracy `0.8232` (**Verdict: `PASS`**) |
| Zero-Miss `fedavg_ref` Validation Macro-F1 (`120r`) | Inflated (`~0.58`) | **`0.408–0.418`** (A) / **`0.346–0.364`** (B) | Realistic 15-class IoT IDS difficulty |

> **Speaker Notes:** Look at the before-and-after numbers on `Edge-IIoTset`: `dns.qry.name.len` had 99.99% NB accuracy purely because missing values were encoded inconsistently as `'0'` vs `'0.0'` across traffic captures! Fixing that + removing 333,473 exact duplicates gave a genuine, defensible IDS benchmark.

---

## Slide 4 — Hardened System Architecture & Golomb-Rice Wire Coding

![Hardened Architecture](fig_architecture_hardened.png)

- **Three IoT Tiers (`60% / 30% / 10%`):** `ESP32-S3` (`0.5 W`, `1.5s`), `Pi Zero 2 W` (`1.2 W`, `2.0s`), `Jetson` (`8 W`, `2.0s`) over fading `NB-IoT / LTE-M / HaLow` with **`0.85` CSI backoff** (`r_safe = 0.85 * rate_est`).
- **Exact Lossless Wire Codec:** $\text{index\_bits} = \min(\text{golomb\_rice\_bits}(\text{sorted\_idx}, d), d)$ with $m = 2^{\lfloor \log_2(0.69 d / k) \rfloor}$ + `448b` header (`+32b` Dual-Init centroids). Identical byte accounting for all baselines.
- **Online Mixed-Precision RD Controller & Contractive EF:** Selects $(k_i, b_i)$ minimizing $\text{rel\_mse} + \lambda_{\text{rd}} \frac{\text{bits}}{32d}$ over **`{sp_1b, sp_2b, sp_4b}`** $\cup$ dense modes, using **Dual-Init 1-step 2-bit (Prop. 1)**, **`k_cap(b)`** fade fallback (`0.00%` misses), **no active norm cap**, runtime **$\delta_{\min} = 0.05$ check**, and `Fed-EF` server aggregation.

> **Speaker Notes:** Everything inside the coral focal box (`Online RD Selector`) is strictly client-local and requires zero server optimization solver. Notice how `TX Energy (J)` flows only into telemetry as a measured secondary outcome rather than a vacuous hard constraint.

---

## Slide 5 — Bake-Off v1 & v2 Validation Evidence (`seed=13`, `100kbps_tight`, Val ONLY)

### 1. Why Naive Baselines & `stc_capped_gr` Break Under Tight Deadlines
- **`bakeoff_v1` (`65` runs):**
  - Uncapped **`stc_golomb_ef`** (`Top-5%`, `1b`) won `bytes_to_target` on `6/6` via `4.25%–8.29%` drops, violating `delta_min = 0.05` on `3/6` (`0.0151–0.0409`).
  - **`topk2_capped_gr`** (**Dual-Init 2-bit**) hit **`0.00%` misses on `6/6`** and beat `topk4_capped_gr` on **`5/6`** (`+21.9 pp` Val EMA on `UCI-HAR` Track B: `0.5177` vs. `0.2990`).
  - **`unified_rd_v1`** omitted `sp_1b` and `k_cap(b)`, suffering `2.1%–4.5%` `contraction_infeasible` drops.
- **`bakeoff_v2` (`35` runs, added `sp_1b`, `k_cap(b)`, `0.85` CSI backoff):**
  - **`0.00%` deadline misses across ALL `35/35` runs** (including all `5` methods under `±15%` CSI noise with `0.85` backoff).
  - Budget-capped **`stc_capped_gr`** **failed both `WISDM-W` regimes** (`4/6` reached: `0.6103 NR` Track A, `0.4992 NR` Track B), **violated `delta_min = 0.05` on `4/6`** (`0.0165–0.0486`), and **failed `±15%` CSI** (`0.8907 NR`).

| Method (`100kbps_tight`, `120r`) | Reached (`6` regimes) | `0%` Misses | `min_delta >= 0.05` | `±15%` CSI (`bo=0.85`, `120r`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`stc_capped_gr`** | `4/6` (fails `WISDM-W` A & B) | `6/6` | `2/6` (**violates on `4/6`**) | `N` (`0.8907`, `0.0381` $\delta$) | Static 1-bit stalls |
| **`topk2_capped_gr`** | `6/6` | `6/6` | `6/6` (`0.0799–0.2584`) | **`Y`** (`0.9251`, `1,907.8 KB`) | Strong fixed-2b baseline |
| **`unified_rd_v2_lam10`** | **`6/6`** | **`6/6`** | **`6/6` (`0.0638–0.2094`)** | `N` (`0.8922`, `1,464.4 KB` at `120r`) | Beats `topk2` bytes `6/6` |

> **Speaker Notes:** `bakeoff_v2` gave us the decisive empirical proof against Reviewer 2's expected question: "Why not just cap STC's $k$?" When we cap STC fairly so it has 0% misses (`stc_capped_gr`), static 1-bit fails to converge on both `WISDM-W` Track A and Track B and breaks the contraction floor on 4/6 regimes. Multi-bit switching is genuinely necessary.

---

## Slide 6 — Why Online Multi-Bit Switching Wins (`unified_rd_v2_lam10` vs. `topk2_capped_gr`)

Head-to-head Validation comparison across all `6` `(Dataset, Track)` settings (`100kbps_tight`, `120r`, `seed=13`):

| Regime ($\tau_{\text{val}}$) | `topk2_capped_gr` `b2t` / Total KB / J | `unified_rd_v2_lam10` `b2t` / Total KB / J | `b2t` Delta | Total KB Delta | Energy Delta | `lam10` Arm Mix (`sp1/sp2/sp4/sp8`) |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `UCI-HAR A` (`0.9000`) | `1674.9 / 2717.2 / 2.032` | **`1499.1 / 1499.1 / 1.549`** | **`-10.5%`** | **`-44.8%`** | **`-23.8%`** | `6.5 / 70.0 / 11.9 / 11.5` |
| `WISDM-W A` (`0.6080`) | `3845.7 / 5128.8 / 2.079` | **`2659.2 / 3418.6 / 1.698`** | **`-30.9%`** | **`-33.3%`** | **`-18.3%`** | `40.8 / 49.6 / 7.2 / 2.4` |
| `Edge-IIoT A` (`0.3884`) | `938.6 / 1375.1 / 1.881` | **`470.0 / 718.0 / 1.293`** | **`-49.9%`** | **`-47.8%`** | **`-31.3%`** | `12.3 / 55.3 / 26.8 / 5.5` |
| `UCI-HAR B` (`0.3190`) | `506.0 / 7732.4 / 1.963` | **`461.7 / 2267.1 / 1.243`** | **`-8.8%`** | **`-70.7%`** | **`-36.7%`** | `0.5 / 9.3 / 9.0 / 81.2` |
| `WISDM-W B` (`0.5160`) | `6018.6 / 8482.2 / 1.951` | **`3358.1 / 4635.6 / 1.513`** | **`-44.2%`** | **`-45.3%`** | **`-22.5%`** | `16.2 / 47.3 / 6.2 / 30.3` |
| `Edge-IIoT B` (`0.3259`) | `3054.8 / 5626.3 / 1.207` | **`528.3 / 2734.0 / 0.790`** | **`-82.7%`** | **`-51.4%`** | **`-34.5%`** | `9.5 / 43.4 / 22.6 / 24.5` |

- **Mean Savings Across All `6` Regimes:** **`-37.8%` `bytes_to_target`** (`-8.8%` to `-82.7%`), **`-48.9%` Total KB** (`-33.3%` to `-70.7%`), **`-27.8%` measured TX energy** (`-18.3%` to `-36.7%`).
- **Genuine Adaptive Physics:** Uses `40.8%` `sp_1b` on smooth `WISDM-W A` rounds, shifts to `55.3%` `sp_2b` + `26.8%` `sp_4b` on noisy `Edge-IIoTset`, never drops a single deadline (`0.00%`), and stays above $\delta_{\min}=0.05$ (`0.0638–0.2094`).

> **Speaker Notes:** `unified_rd_v2_lam10` outperforms our strongest multi-bit baseline `topk2_capped_gr` on every single regime in time-to-target bytes, total uploaded traffic, and measured radio energy—while automatically discovering dataset-appropriate precision mixes.

---

## Slide 7 — Honest Remaining Flaw & Exact Fix (`UCI-HAR Track B` `sp_8b` Trap)

### What We Spotted on `UCI-HAR Track B` ($\alpha=0.1$)
- On severe non-IID `UCI-HAR Track B`, `unified_rd_v2` picked **`sp_8b` (`81.2%–95.7%`)**:
  - `lam2` (`95.7% sp_8b`): Val EMA stalled at **`0.3588`**
  - `lam5` (`91.0% sp_8b`): Val EMA **`0.4373`**
  - `lam10` (`81.2% sp_8b`): Val EMA **`0.3480`** vs. `topk2_capped_gr` **`0.5325`**!
- **Why?** Because `8-bit` wastes bits on precision (`8b/coord`), under a tight byte budget `k_cap(8)` shrinks too drastically—starving smaller/output layers on extreme Dirichlet skew while early-round greedy MSE rewards `8-bit` slightly over `2-bit`/`4-bit`.
- Also under `±15%` CSI noise + `0.85` backoff on `UCI-HAR A`, `lam10` reached `0.8922` at round `120` (just `0.0078` below $\tau=0.9000$).

### Exact Post-Dec-16 Fix Proposal (Before 5-Seed Sweeps)
1. **Drop `sp_8b` from the online candidate menu → `{sp_1b, sp_2b, sp_4b}`** (keeps 1-bit ternary, Dual-Init 2-bit, and 4-bit where `k_cap` stays healthy).
2. **Use standard `200`-round horizon** (`bakeoff` stopped early at `120r`, truncating `lam10` at `0.8922` under `0.85` CSI backoff).
3. **Lazy `k_cap` pruning & SHA-256 config hash freeze (`F6`):** Verify in one fast ~15-min Validation check (`UCI-HAR` Track B + `±15%` CSI), lock the SHA-256 hash, then open 5-seed sweeps.

> **Speaker Notes:** Notice `sp_8b` was never helping our byte efficiency anyway, and on `UCI-HAR Track B` it actively hurt accuracy by squeezing `k`. Dropping `sp_8b` and running our standard 200-round budget fixes both remaining Validation imperfections in one clean step.

---

## Slide 8 — Sharpened Contribution & Literature Positioning

### Core Paper Claims (Audit-Hardened)
1. **Algorithm:** Online client-local **Mixed-Precision Rate-Distortion** compression (`{sp_1b, sp_2b, sp_4b}` $\cup$ dense) under a unified lossless **Golomb-Rice + bitmask** wire codec and hard **CSI-backed wireless deadlines** (`0.85` backoff $\rightarrow$ `0.00%` misses).
2. **Theory & Calibration:** **Proposition 1** (Dual-Init 1-step 2-bit self-calibration & strict contraction vs. zero-deadzone 4-bit/1-bit) + runtime **$\delta_{\min}=0.05$** verification + **`Fed-EF`** citation for partial-participation convergence.
3. **Empirical Rigor:** Leak-free `WISDM-W` + `Edge-IIoTset` (`F5` canonicalized), exact Golomb-Rice wire parity across all baselines, right-censored `bytes_to_target` IQR, and physical **Raspberry Pi Zero 2 W** verification.

| Baseline | Online Sparsity + Bit-Width | Golomb-Rice + Bitmask Parity | Contractive EF ($\delta_{\min}$) | Deadline CSI Backoff (`0%` Miss) | Why `HeteroComp-FL` Improves It |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`STC`** (*IEEE TNNLS* 2020) | Static 1-bit | Yes (STC original) | Violates on `4/6` | Drops `4%–8%` (or stalls capped) | Adds online 2b/4b switching (`6/6` reached) |
| **`AnycostFL`** | Offline rate map | No | Heuristic | Drops `5%–8%` | Gradient-tail aware + exact runtime $\delta_{\min}$ |
| **`SQFL` / `JointSQ`** | Joint $(k,b)$ (idealized) | No | Partial | Idealized wireless | Lossless Golomb/bitmask + Dual-Init 2b + Pi HW |
| **`FL-CATE`** (*IEEE IoT-J* 2025) | FP32 Top-$B$ only | No (FP32) | Yes | Ignores deadlines | Unlocks `1b/2b/4b` avoiding `k/d=0.01` collapse |
| **`adaMC`** (*IEEE IoT-J* 2025) | FP32 + aux nets | No | Bias corr. | No | Zero +2 MB aux-net MCU RAM overhead |
| **`FedSparQ`** (*IEEE FLTA* 2025) | EMA Top-$k$ + FP16 | No (FP16) | Yes | No (`50%+` miss) | `8×–16×` denser bits/coord under tight links |
| **`FedAdaptQ`** (*DCHPC* 2026) | Heuristic `8b`/`4b` | No | **No EF** | No | Adds contractive EF + lossless wire packing |

> **Speaker Notes:** Positioning against `AnycostFL`, `STC`, `SQFL`/`JointSQ`, `FL-CATE`, `adaMC`, `FedSparQ` (*IEEE FLTA* 2025), and `FedAdaptQ` directly answers Reviewer 1 & 2 novelty questions without touching vacuous claims.

---

## Slide 9 — End-to-End Gated Roadmap & Compact 8-Page Experimental Plan

![Publication Roadmap](fig_publication_roadmap.png)

- **Compact 8-Page Submission Budget (`<= 8` IEEEtran pp, `$0` APC Traditional, `$175`/page > 8 pp):**
  - **Main Matrix (`5` Seeds `{13, 29, 47, 71, 101}`):** `UCI-HAR`, `WISDM-W`, leak-free `Edge-IIoTset` across Track A (`natural`) + Track B (`alpha in {0.1, 0.5}`), tight deadlines (`100kbps_tight`, `500kbps_tight`), `0.85` CSI backoff.
  - **`4` Core Ablations:** (`A1`) `lambda_rd = 0` (`greedy_mse`), (`A2`) no Dual-Init 2-bit, (`A3`) no `sp_1b`, (`A4`) no staleness decay — plus **`rc-non-iid` swap control** & forced dropout stress (`10%`, `30%`).
  - **Physical Edge Profiling (`F10`):** Real **Raspberry Pi Zero 2 W** end-to-end local SGD + Golomb-Rice/Dual-Init 2-bit compression wall-clock latency (ms) and peak RSS memory (MB).

> **Speaker Notes:** Keeping the ablation matrix focused on 4 core ablations plus the `rc-non-iid` swap control and real Pi Zero 2 W profiling lets every single table and figure fit comfortably inside the strict 8-page IEEE IoT-J budget with zero overlength fees.

---

## Slide 10 — 4-Author Workstream Ownership & Dec 16 Decisions to Lock

| Author | Track & Modules Owned | Dec 16 → Submission Deliverables |
| :--- | :--- | :--- |
| **Mohammad Hamim** (`@md-hameem`) | **Track 1 — Systems & Edge HW** (`systems/`, `fl/`, Kaggle T4 x2, Pi Zero 2 W) | Run 15-min `{sp_1b,2b,4b}` validation check, freeze SHA-256 config hash (`F6`), run 5-seed Kaggle sweeps & Pi Zero 2 W profiling (`F10`) |
| **Nurul Hakim Asif** (`@Aatist`) | **Track 4 — IEEE IoT-J Manuscript** (`paper/main.tex`, figures, `references.bib`) | Draft 8-page two-column IEEEtran manuscript, vector figs/tables, audit 28–30 BibTeX entries, prepare Traditional `$0` APC & PSPB AI disclosure |
| **Bishal Poudel** (`@theanxiuser`) | **Track 2 — Compression & Theory** (`compression/`, `baselines/`) | Implement `{sp_1b, sp_2b, sp_4b}` trim, verify Golomb-Rice/`stc_capped_gr`/`topk2` baseline parity, formalize Proposition 1 & `Fed-EF` proof section |
| **Vaskar Biswas** (`@Vaskar71`) | **Track 3 — Data & Evaluation** (`data/`, `models/`, `eval/`) | Audit leak-free `UCI-HAR`/`WISDM-W`/`Edge-IIoTset` stats, compute 5-seed censored `bytes_to_target` IQRs, `rc-non-iid` & ablation plots |

### 4 Decisions to Lock Today (Dec 16)
1. **Approve Compression Menu Trim:** Drop `sp_8b` $\rightarrow$ **`{sp_1b, sp_2b, sp_4b}`** + `200r` horizon + `0.85` CSI backoff.
2. **Approve Hardened Framing:** Deadline-constrained Non-IID IoT uplinks (TX energy as measured outcome); Proposition 1 + `Fed-EF` citation.
3. **Confirm Final Author Order:** `1. Mohammad Hamim -> 2. Nurul Hakim Asif -> 3. Bishal Poudel -> 4. Vaskar Biswas`.
4. **Assign Pi Zero 2 W Hardware Profiling Owner & Lock SHA-256 Config Hash** before unlocking Test-split runs.

---

## Q&A Backup Notes (Anticipated Questions)

- **Q1: Did we peek at the Test split when dropping `sp_8b` or selecting `lambda_rd`?**
  - **No.** Both `bakeoff_v1` and `bakeoff_v2` executed with `skip_test_eval=True`. Zero Test-split numbers have been evaluated since the external audit.
- **Q2: Why is IEEE IoT-J single-blind and why Traditional vs. Open Access?**
  - *IEEE IoT-J* operates single-blind peer review and charges **\$0 APC** under the Traditional subscription route for papers **$\le 8$ pages** (**\$175/page** mandatory charge beyond 8 pages).
- **Q3: Can `stc_capped_gr` be tuned to beat us?**
  - Under identical `100kbps_tight` Golomb-Rice budgets and `0.00%` misses, static `1-bit` ternary cannot raise its precision on noisy `WISDM-W` gradients—failing both `WISDM-W` Track A & Track B convergence and violating $\delta_{\min}=0.05$ on `4/6` settings.
