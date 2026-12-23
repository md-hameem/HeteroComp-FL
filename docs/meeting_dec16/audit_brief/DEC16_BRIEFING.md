> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Dec 16 Briefing — Deck Comparison and Final Four-Point Response

**Prepared:** 15 Dec 2026  
**Deck reviewed:** `docs/meeting_dec16/dec16_team_sync.md` and `dec16_team_sync.html`  
**Audit reference:** `docs/meeting_dec16/audit_brief/AUDIT.md` (repo @ `d43e291`)  
**Purpose:** reconcile the Dec 16 deck with the code/evidence audit, then state the four answers the team needs: current status, D3 ideas, rejection risks, and the D3 → IoT-J roadmap.

> All bake-off numbers below are Validation-only (`seed=13`, 120 rounds, `100kbps_tight`) as reported in `experiments/BAKEOFF_V1_REPORT.md` and `experiments/BAKEOFF_V2_REPORT.md`, traceable to the executed notebook outputs. Raw per-round JSONL is not in `runs/`; this is a reporting/evidence gap, not a re-execution.

---

## 1. Deck vs. audit: what matches and what conflicts

### 1.1 What matches

- Data hygiene: `Edge-IIoTset` dedup (`333,473` rows), absence canonicalization (`7 → 0` columns), `WISDM-W` diagnostic, and the canary numbers are consistent with `experiments/edge_leak_audit.json`.
- Energy is non-binding (`Energy-Bind % = 0.0%`); the deck correctly drops the energy-constraint claim.
- `stc_capped_gr` genuinely fails WISDM-B (`0.4992 < τ = 0.5160`).
- The UCI-HAR-B `sp_8b` starvation diagnosis is correct: `sp_8b` is selected on `81.2%–95.7%` of client-rounds, and `unified` ends at `0.3480–0.4373` versus `0.5325` for `topk2`.
- The 5-seed/8-page plan and the ownership table are the right shape.
- The deck implicitly chooses the right method of record: `UnifiedRDController` (GR codec, `k_cap`, no residual norm cap), not the legacy `JointCompressionController`.

### 1.2 Conflicts that matter before Dec 16

| Deck claim | Audit finding | Required correction |
| :-- | :-- | :-- |
| Architecture uses `{sp_1b, sp_2b, sp_4b}` | No run used that menu. `UnifiedRDController.sparse_bits` defaults to `{1,2,4,8}`; `configs/base.yaml` says `bit_set: [2,4,8]`; `validate_spec_v3` rejects `[1,2,4]`. | Implement a config-driven menu, rerun, then present it as measured. |
| `sp_1b` is “1-bit ternary” | `scaled_sign_1bit_quantize_np` emits ±μ with no zero state. It is scaled-sign, not ternary. | Rename it or implement true ternary with a zero state. |
| STC failed both WISDM regimes | WISDM-B is genuine. WISDM-A ends at EMA `0.6103 > τ 0.6080` but is marked NR by the two-consecutive-round rule. | Report `best_ema`, `rounds_at_or_above_tau`, and `longest_streak`; do not claim both failed. |
| 200 rounds is “standard”; 120r “truncated” λ10 | τ was anchored at 120r. Extending the horizon only after a CSI failure is goalpost-moving. | Pre-register 200r for all methods and re-anchor τ, or keep 120r for all. |
| `0.00%` misses under CSI proves robustness | `1.15 × 0.85 = 0.9775 < 1` guarantees zero misses by construction. Under noise, `unified` λ2/5/10 all fail τ; only `topk2` reaches. | Report reach and misses; use a backoff that does not dominate the error. |
| “Identical byte accounting for all baselines” | True inside the bake-off comparator set; false for the legacy `heterocomp` path, which double-reserves the 448-bit overhead. | Scope the claim to the bake-off path, or unify the budget object. |
| F6 SHA-256 is “addressed” | No `sha256`/`config_hash` code exists; Slide 10 lists it as a to-do. | Move it to “to lock,” not “done.” |
| Pi Zero 2 W verification | `scripts/profile_sbc.py` profiles the legacy `JointCompressionController`; no Pi artifact exists. | Profile `UnifiedRDController` on real hardware. |
| Head-to-head table vs. `topk2` only | STC beats unified on `bytes_to_target` in 3/4 regimes where STC reaches. Omitting it is selective. | Put STC in the same table. |
| δ_min disqualifies STC on 4/6 | STC never enforces δ_min. Using it as a baseline criterion is a category error. | Drop that column as a disqualifier. |

### 1.3 Bottom line on the deck

The deck is directionally correct but presents the **proposed** `{1,2,4}` architecture as if it were the **measured** one, and it hides the one baseline (STC) that threatens the headline. Those two presentation issues are more urgent than adding another experiment.

---

## 2. How HeteroComp-FL works right now and what is holding it back after Pilot v5

### 2.1 Current loop

1. Subject-disjoint split (`data/loaders.py`); train-only normalization.
2. Build a ≤ 25k-parameter model; run local SGD.
3. Compute the update `Δ`, add the residual (error feedback), and pass it to a controller.
4. The controller selects `(k, b)` under a per-round bit budget derived from `(rate, deadline, energy)`; it may return `no_update`.
5. Code the sorted indices (Golomb–Rice in the bake-off/`UnifiedRD` path; fixed-width `ceil(log2 d)` in the legacy path), pack values, add a 384-bit header and 32-bit scale.
6. Simulate Rayleigh/lognormal fading; check deadline/energy; aggregate active clients with sample weights and a global norm clip.
7. Evaluate on validation; update the EMA (ρ = 0.7); apply the two-consecutive-round target rule.

### 2.2 Two controllers, one name

- **`heterocomp`** → `JointCompressionController`: `{2,4,8}`, fixed-width indices, 5× residual cap. This is what **Pilot v5 ran** (68 runs, 150 rounds, Test split, against `topk4`).
- **`unified_rd_controller`** → `UnifiedRDController`: `{1,2,4,8}` default, GR, `k_cap`, no cap. This is what **`bakeoff_v2` ran** (35 runs, 120 rounds, Validation, against STC/topk2).

Pilot v5 did not run the bake-off winner. The default `run_kaggle_sweep.py` method list includes neither the winner nor STC/topk2.

### 2.3 What is holding it back

1. **No method of record.** The pilot validated a controller that is not the bake-off winner, and the default sweep does not reproduce the bake-off table.
2. **The STC comparison is not honest yet.** STC is not ternary, it is omitted from the head-to-head, and its WISDM-A “failure” is a censoring artifact.
3. **Selection bias.** λ was chosen on the same six regimes; the 200-round horizon was proposed after λ10 failed CSI.
4. **The CSI test is vacuous.** 0.85 backoff guarantees zero misses, while all three unified λ values fail τ under noise.
5. **Evidence is thin.** One seed, no raw `runs/` logs, no confidence intervals.
6. **Config and claims are ahead of the code.** `{1,2,4}` is blocked, SHA-256 is absent, Flower is a stub.
7. **The paper is an outline.** Placeholder abstract, no theorem, no results.

### 2.4 What is not holding it back

Data hygiene is careful; the Golomb–Rice codec is real; the no-update/error-feedback machinery is explicit; `pytest` (29 passed), `ruff`, and `mypy` are clean. The project needs one method and one protocol, not a rewrite.

---

## 3. Top implementation ideas for Step D3 to decisively beat all baselines

“Beat all baselines” is only defensible if the baselines are strong and the metric is fixed. The order is deliberate: make the measurement trustworthy first, then add the algorithm.

1. **Unify the pipeline and byte accounting (prerequisite).** One `CompressionPipeline` owning budget, codec, controller, and true-channel check. One `Budget` object; charge the 448-bit reserve exactly once. Add a byte-parity unit test. Without this, every other result is arguable.
2. **Per-tensor mixed precision with a global Lagrangian budget fill.** Current selection is one `(k,b)` per client per round. Compute per-layer RD curves and solve a single budget fill. This is the highest-expected-gain change: it addresses `sp_8b` starvation and the all-or-nothing arm choice, and it is a mechanism STC cannot express.
3. **Direction-aware / progress-per-bit scoring.** Score candidates by alignment with momentum or the server update, not raw MSE. This directly targets STC’s byte advantage: spend bits only where they change the update direction.
4. **True ternary STC + ratio-tuned topk1/topk2/topk4 + fixed FL-CATE.** A true ternary STC (with an EF variant), plus topk at 5/10/25%, removes the two weakest parts of the baseline matrix. Fix or drop FL-CATE; its current FP32 gain/cost ratio collapses to `0.01d`.
5. **Deadline-aware probabilistic budget.** Replace the fixed 0.85 backoff with `P(tx + access > deadline) ≤ ε` under the CSI error distribution. This turns CSI from a tautology into a contribution.
6. **Systems pass and Pi Zero 2 W profiling.** Precompute GR prefixes, vectorize candidate evaluation, single-pass top-k. Profile `UnifiedRDController` on real hardware (p50/p95 latency, peak RSS).
7. **Server-side correction for Track B.** UCI-HAR-B is the weakest regime (`0.3480` vs `0.5325`). A server-side normalization/momentum correction may improve final accuracy without touching the compressor.

**D3 gate:** on a held-out regime, the new method must beat true STC at matched bytes by a margin whose 95% CI excludes zero. If it does not, the claim is not “beats all baselines.”

---

## 4. Top 3 reviewer rejection risks — and fixes

### Risk 1 — “Incremental, and it loses to a simple 1-bit baseline; one seed.”

- **Why it is likely:** the current table shows STC with fewer bytes in 3/4 reached regimes and 5/6 total-byte wins. The advantage is single-seed time-to-target.
- **Fix:** true ternary STC, ratio-tuned baselines, full Pareto curves, 5 seeds with bootstrap CIs, and a mechanism (per-tensor allocation) that STC cannot express. Narrow the claim to what the data supports.

### Risk 2 — “Simulation-only; modeled hardware/radio; the Flower claim is false.”

- **Why it is likely:** `fl/client.py` is a telemetry stub; `flwr` is declared but never imported; no Pi measurement exists.
- **Fix:** measure the controller on a Pi Zero 2 W; add a radio trace replay or small testbed; either integrate Flower or remove the claim, badge, and unused dependency; label every number `sim_*` or `host_*`.

### Risk 3 — “Target, baseline, and reproducibility integrity.”

- **Why it is likely:** λ tuned on the evaluation set, 200r goalpost-moving, WISDM-A NR, degenerate FL-CATE, empty `runs/`. All five are visible in the repository, and the WISDM-A row is self-contradictory.
- **Fix:** protocol lock with SHA-256; pre-registered λ; report `best_ema` and streak counts; fix or drop FL-CATE; deposit `summary.json` + JSONL; add a reproducibility checklist. Also drop δ_min as a baseline disqualifier.

---

## 5. Clean step-by-step roadmap from D3 to journal acceptance

| Step | Dates | Deliverable | Gate |
| :-- | :-- | :-- | :-- |
| **1. Sign-off** | 16 Dec | Method of record = `UnifiedRD`; `PROTOCOL_LOCK.md`; claim language fixed | No number is quoted until the lock exists. |
| **2. D3.1 Unify** | 17–31 Dec | One pipeline, one budget, config-driven menu, true-channel check everywhere, true STC | Byte-parity test passes; one command reproduces the bake-off table. |
| **3. D3.2 Algorithm** | 1–15 Jan | Per-tensor mixed precision, direction-aware scoring, probabilistic deadline budget | Beats the unified baseline on a held-out regime at matched bytes. |
| **4. Pilot v6 kill gate** | 16–20 Jan | `seed=13`, 3 datasets, 2 tracks, all methods, true STC, 120r | Beats true STC on ≥2/3 datasets at matched bytes; otherwise pivot. |
| **5. Evidence campaign** | 21 Jan–10 Feb | 5 seeds, ablations, CSI/dropout stress, CIs, artifacts | Pre-registered analysis; no post-hoc metric changes. |
| **6. Systems + theory** | 11–20 Feb | Pi Zero 2 W p50/p95/RSS; Proposition 1; artifact freeze | Reviewer can reproduce timing and theorem assumptions. |
| **7. Manuscript** | 21 Feb–10 Mar | ≤8-page IEEEtran draft, 6 figures/tables, 25–30 refs, limitations | Internal red-team review; plagiarism check; ORCID/AI disclosure. |
| **8. Submission** | 15 Mar | IoT-J Traditional ($0 APC) | ≤8 pages; backup *Ad Hoc Networks*. |

**Contingency:** if the kill gate fails, pivot to a measurement/systems paper (“Deadline-aware per-tensor compression for heterogeneous IoT”) with STC as a strong baseline and the negative result reported honestly. That is publishable; a tuned-on-evaluation-set win is not.

---

## 6. Decisions to lock on 16 Dec

1. **Method of record:** `UnifiedRDController`, renamed `heterocomp`; legacy `JointCompressionController` archived.
2. **Primary metric:** accuracy at matched cumulative bytes with 95% CIs; **secondary:** bytes-to-target at a frozen τ, final/best EMA, miss/no-update rates.
3. **Protocol:** one horizon for all methods (120r, or 200r with τ re-anchored); λ selected on a disjoint split or fixed a priori; menu frozen in config; CSI backoff pre-registered.
4. **Baselines:** FedAvg, FedProx, SCAFFOLD, true ternary STC, topk2, topk4, FedSparQ, adaMC, FedAdaptQ, FL-CATE (fixed or dropped).
5. **Artifacts:** `runs/` summaries + JSONL committed or Zenodo-deposited; SHA-256 of the resolved config in every run.
6. **Claims:** no "beats all baselines"; state exactly which method is beaten, on which metric, with which seeds and CIs.
7. **Venue:** IoT-J Traditional, ≤ 8 pages, $0 APC; *Ad Hoc Networks* as backup.

---

## 7. Deck edits to make before the meeting

1. Replace “1-bit ternary” with “scaled-sign 1-bit” unless true ternary is implemented.
2. Remove “STC failed both WISDM regimes” or add the WISDM-A caveat and the streak count.
3. Add STC to the Slide 6 head-to-head table; do not compare only against `topk2`.
4. Change “F6 SHA-256 addressed” to “F6 to lock.”
5. Change “200r standard” to “pre-register 200r for all methods and re-anchor τ.”
6. Scope “identical byte accounting” to the bake-off comparator set.
7. Drop δ_min as a STC disqualifier; it is not a baseline requirement.

---

*End of briefing. No code was modified.*
