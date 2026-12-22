> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# HeteroComp-FL — Independent End-to-End Audit

**Prepared:** 15 Dec 2026  
**Repository:** `/home/bsh/CST_BIT/HeteroComp-FL` @ `d43e291` (`main`)  
**Venue target:** IEEE Internet of Things Journal, Traditional route (US$0 APC), ≤ 8 two-column pages  
**Scope:** `PROJECT_HANDBOOK.md`, `docs/RESEARCH_LOG.md`, `src/heterocomp/`, `configs/`, `scripts/`, `experiments/`, `paper/`, `notebooks/archive/`

**Companion briefing:** `DEC16_BRIEFING.md` (deck comparison and the four-point Dec 16 response).

**Evidence legend used throughout**

| Tag | Meaning |
| :-- | :-- |
| **[E]** | Executed by the auditor in this session; command and result are stated. |
| **[S]** | Static inspection of source/config; file and line are cited. |
| **[R]** | Reported in a repository artifact (report, executed notebook output, or handbook). Traceable, but not re-executed by the auditor. |
| **[U]** | Claimed but no producing artifact or code was found. |

> The audit did **not** re-run any FL experiment. The bake-off tables below are **[R]** and were cross-checked against the printed outputs stored in `notebooks/archive/bakeoff_v2_executed.ipynb`. Raw per-round JSONL is absent (`runs/` contains only `.gitkeep`), so the tables cannot be independently reconstructed from logs.

---

## 0. Executive Summary

1. **The repository currently contains two different compression algorithms under one project name.** The default `heterocomp` path uses `JointCompressionController` (`{2,4,8}` bits, fixed-width index accounting, 5× residual cap). The bake-off winner uses `UnifiedRDController` (`{1,2,4,8}` default, Golomb–Rice indices, `k_cap`, no cap). Pilot v5 ran the former; `bakeoff_v2` ran the latter. The paper has not yet chosen which one it is. **This is the single largest threat to the submission.**
2. **The current evidence does not support "beats all baselines."** The best of three post-hoc λ values (`unified_rd_v2_lam10`) beats `topk2_capped_gr` on bytes-to-target in 6/6 regimes (mean −37.8%), but `stc_capped_gr` uses fewer bytes-to-target in 3 of the 4 regimes where STC reaches, and fewer total bytes in 5/6. STC's two WISDM losses are not equal: WISDM-B is genuine; WISDM-A is reported as NR even though the final EMA is 0.6103 > τ 0.6080. The code's only path to `reached=False` is the two-consecutive-round rule, so this is most likely a horizon/censoring artifact and must be explained, not asserted as a failure.
3. **The headline method was selected on the same six regimes used to claim the win.** λ ∈ {2, 5, 10} was chosen post hoc; λ=5 beats λ=10 on UCI-HAR Track B. The `sp_8b` drop is proposed because `sp_8b` dominates 81–96% of UCI-HAR-B client-rounds. No held-out selection exists. A reviewer will call this tuning on the evaluation set.
4. **The CSI robustness test is close to vacuous by construction.** The 0.85 backoff is larger than the maximum ±15% error (`1.15 × 0.85 = 0.9775 < 1`), so 0% deadline misses are guaranteed, not measured. Under noisy CSI, all three `unified_rd_v2` λ values **fail** τ = 0.9000 on UCI-HAR-A; only `topk2_capped_gr` reaches. The handbook's "0.00% misses across 5/5 methods" is technically true and substantively misleading because it omits the reach failures.
5. **`stc_capped_gr` is not STC.** `scaled_sign_1bit_quantize_np` emits ±μ with no zero (`src/heterocomp/compression/quantizer.py:108-117`). There is no ternary state. The baseline is therefore a scaled-sign quantizer, not the published STC, and the claim "we beat/fail STC" is not supported until a true ternary STC (with optional error feedback) is run.
6. **The legacy `heterocomp` path has no true-channel recheck.** The `BAKEOFF_METHODS` branch rechecks `wire_bits / true_rate + access_delay` against the true channel (`src/heterocomp/fl/runner.py:412-437`); the `heterocomp` branch does not (`runner.py:439-460`). Any deadline-miss or energy number produced through `heterocomp` is optimistic.
7. **Budget accounting is not comparable across branches.** `compute_max_payload_bits` subtracts a 448-bit reserve, the legacy controller adds 384 + 32 bits back, and the bake-off passes a gross budget and subtracts 448 inside the compressor. My microbenchmark shows the resulting `b_max` (net) = 144,552 bits for a 22,302-dim model at 100 kbps / 1.5 s, with full 4-bit dense fitting easily. "Matched-byte" claims need a single budget object before they can be defended.
8. **The reproducibility claims are ahead of the code.** `docs/REPRODUCIBILITY.md:9` claims a frozen SHA-256 config hash and a frozen menu `{sp_1b, sp_2b, sp_4b}`; no SHA-256 code exists, `configs/base.yaml` still says `bit_set: [2,4,8]`, `config.py` hard-rejects `[1,2,4]`, and `UnifiedRDController.sparse_bits` is a code default. `runs/` is empty; bake-off n = 1 seed; no confidence intervals.
9. **What is genuinely solid:** data hygiene is careful (subject-disjoint UCI-HAR/WISDM-W splits, Edge-IIoTset dedup-before-split, train-only normalization, no test leakage found); the Golomb–Rice wire accounting is real; `pytest` (29 passed), `ruff`, and `mypy` are clean **[E]**; the no-update/error-feedback semantics are explicit; and the bake-off reports are internally traceable to executed notebook output.
10. **The paper is an outline, not a draft.** `paper/main.tex` contains a placeholder abstract, no contributions, no Table I, no theorem/proof, no results, and still names `WISDM-P` instead of `WISDM-W`. It cannot be submitted in its current state regardless of D3 results.

---

## 1. Bottom-Line Verdict

**The project is a credible systems/algorithm prototype with good data hygiene and a real codec, but it is not yet a publishable IoT-J paper, and the current evidence does not establish the central claim.**

The honest state of the evidence is:

- The bake-off shows that the **best of three post-hoc λ values** (`unified_rd_v2_lam10`) is a strong time-to-target method against `topk2_capped_gr` across six validation regimes. That is a real, if narrow and selection-biased, result.
- It does **not** show superiority over STC on byte efficiency. STC reaches UCI-HAR-A in 683.2 KB versus 1,499.1 KB for unified, UCI-HAR-B in 157.5 KB versus 461.7 KB, and Edge-IIoT-A in 282.0 KB versus 470.0 KB. Unified wins only Edge-IIoT-B (528.3 versus 653.4 KB).
- STC's apparent 4/6 failure is partly a **reporting artifact**: WISDM-A ends at Val EMA 0.6103 against τ = 0.6080 but is labelled "NR"; given `eval/metrics.py`, the only consistent explanation is that the two-consecutive-round streak was never satisfied before round 120. That needs to be shown, not implied. A reviewer who computes `best_score − τ` will see a negative gap and reject the table.
- The **selection protocol** (λ on the same six regimes, target horizon moved from 120 to 200 rounds after a CSI failure) is not defensible as-is. The fix is procedural, not rhetorical: pre-register the protocol, select on disjoint data, and report sensitivity.
- The **implementation split** means the paper's method section, Pilot v5's numbers, and the bake-off's numbers describe different systems. Until one algorithm is wired end-to-end and re-run, no table in the manuscript can be trusted as "the method."

**Verdict:** Do not write "beats all baselines" or submit the current bake-off as the paper's main result. The defensible near-term claim is: *"Under a fixed per-round deadline, a per-client rate–distortion arm selector reduces bytes-to-target versus fixed 2-bit Top-k on six validation regimes, while remaining competitive with a static 1-bit scheme; the advantage disappears under noisy CSI, which is the open problem D3 must solve."* That claim is narrower, honest, and still publishable if D3 closes the CSI and multi-seed gaps.

---

## 2. What Was Checked, and How

| Check | Result | Tag |
| :-- | :-- | :-- |
| `python -m pytest -q` | 29 passed, 2 sklearn warnings, 36.5 s | **[E]** |
| `ruff check src tests scripts` | All checks passed | **[E]** |
| `mypy src` | No issues in 30 source files | **[E]** |
| Config conflict test (`bit_set: [1,2,4]` override) | `ValueError: Spec v3.0 requires bit_set [2, 4, 8]` | **[E]** |
| Controller latency microbench (d = 22,302, 30 iterations) | Joint p50 0.98 ms / p95 1.58 ms; Unified p50 3.07 ms / p95 4.18 ms | **[E]** |
| Budget microbench (100 kbps, 1.5 s, access 0.05 s) | net `b_max` = 144,552 bits; dense 4-bit = 89,624; dense 2-bit = 45,020; dense 1-bit = 22,718 | **[E]** |
| `runs/` contents | only `.gitkeep`; no `round_metrics.jsonl`, `client_metrics.jsonl`, `summary.json` | **[S]** |
| Bake-off notebook outputs | printed per-method `val_ema`, `kb`, `miss`, `min_delta` match the reports | **[R]** |
| Data split hygiene | subject-disjoint UCI-HAR (21/4/5), WISDM-W (35/8/8); Edge-IIoTset dedup before split; train-only normalization | **[S]** |
| Flower integration | `flwr==1.45.0` is declared in `requirements.txt`/`pyproject.toml`, but no `import flwr` exists in `src/`, `scripts/`, or `tests/`; `fl/client.py` is a telemetry stub | **[S]** |
| SHA-256 config freeze | no `sha256`/`config_hash` implementation in `src/` or `scripts/` | **[S]** |

---

## 3. Findings by Severity

### 3.1 Critical

#### C1. Two algorithms, one name: the pilot, the bake-off, and the paper do not describe the same method

**Evidence**
- `src/heterocomp/fl/runner.py:439` dispatches `method == "heterocomp"` to `JointCompressionController.compress(..., b_max=...)`.
- `src/heterocomp/fl/runner.py:383` dispatches `method in BAKEOFF_METHODS` to `compress_bakeoff_compressor`; `unified_rd_controller` is in that tuple (`src/heterocomp/compression/unified.py:29-39`).
- `scripts/run_pilot_v5.py:239` runs `("fedavg", "heterocomp", "topk4_fixed", "topk4_capped")` — **not** `unified_rd_controller`, `stc_capped_gr`, or `topk2_capped_gr`.
- `scripts/run_kaggle_sweep.py:169` defaults to `["heterocomp", *list_baselines()]`; `list_baselines()` (`src/heterocomp/baselines/registry.py`) does not contain any bake-off method.
- `paper/main.tex` describes a "Joint (k_i, b_i) empirical-MSE controller," which does not match either code path exactly and is closest to the legacy controller's naming.

**Why it threatens the objective**  
A reviewer can ask "which executable produced Table III?" and there is no single answer. The pilot's 0.735–0.747 WISDM numbers (150 rounds, **Test** split) and the bake-off's 0.6135 Val EMA (120 rounds, **Validation** split) are not comparable. Any claim that "Pilot v5 validated the method" is false: Pilot v5 validated a different controller on a different split.

**Fix**  
Pick `UnifiedRDController` as the method of record. Rename it `heterocomp` in the dispatch, archive the legacy controller, and delete the duplicate `BAKEOFF_METHODS` path. Produce one `method → controller` table and one resolved-config dump. Re-run Pilot v6 on that single path before any manuscript numbers are frozen.

---

#### C2. The evidence does not support "beats all baselines"; STC is better on bytes in most regimes

**Evidence [R]** (`experiments/BAKEOFF_V2_REPORT.md:11-45`)

| Regime (τ) | STC b2t KB | topk2 b2t KB | unified λ10 b2t KB | STC reached? |
| :-- | --: | --: | --: | :--: |
| UCI-HAR A (0.9000) | **683.2** | 1,674.9 | 1,499.1 | Y |
| WISDM A (0.6080) | >1,528.7 | 3,845.7 | 2,659.2 | N (artifact, see M8) |
| Edge-IIoT A (0.3884) | **282.0** | 938.6 | 470.0 | Y |
| UCI-HAR B (0.3190) | **157.5** | 506.0 | 461.7 | Y |
| WISDM B (0.5160) | >2,556.3 | 6,018.6 | 3,358.1 | N |
| Edge-IIoT B (0.3259) | 653.4 | 3,054.8 | **528.3** | Y |

Unified λ10 wins **1 of 4** regimes where STC reaches. On total uploaded bytes, STC is lower in **5 of 6** regimes (e.g., UCI-HAR-A 822.3 vs 1,499.1 KB). The claim "beat `topk2_capped_gr` on 6/6" is accurate; the leap to "beats all baselines" is not.

**Why it threatens the objective**  
The obvious reviewer question is: "Why does a static 1-bit scheme need fewer bytes than your adaptive 1/2/4/8-bit scheme to reach the same validation accuracy?" If the answer is "because STC fails on WISDM," the table must show that STC's WISDM-A failure is genuine, and it does not (M8). Otherwise the paper's central efficiency claim collapses to a comparison against a deliberately weak 2-bit baseline.

**Fix**  
Report a full Pareto curve (accuracy vs cumulative bytes) for every method, not only time-to-a-single-τ. Include STC as a first-class baseline, with true ternary quantization and an optional error-feedback variant. Tune the baseline ratios (STC 5/10/20%, topk1/topk2 at 5/10/25%) so the comparison is not an artifact of a fixed 25%-at-2-bit `topk2` setting. State the exact claim in the abstract: "reduces bytes-to-target versus fixed 2-bit Top-k on six regimes; static 1-bit remains more byte-efficient on three of four regimes where it converges."

---

#### C3. λ and the `sp_8b` menu change were selected on the evaluation regimes

**Evidence**
- `scripts/run_bakeoff_v2.py:73-79` sweeps `λ ∈ {2.0, 5.0, 10.0}` and the report selects λ=10 because it wins 5/6 (`BAKEOFF_V2_REPORT.md:13-20, 33-40`).
- λ=5 is better than λ=10 on UCI-HAR B (`337.3` vs `461.7` KB, `0.4373` vs `0.3480` Val EMA), so λ=10 is not uniformly best.
- The proposed `sp_8b` drop is motivated by `sp_8b` being selected on `81.2%–95.7%` of UCI-HAR-B client-rounds (`BAKEOFF_V2_REPORT.md:33-35`; `PROJECT_HANDBOOK.md:138`).
- The same six regimes are used for selection and for the "6/6" claim. There is no nested holdout.

**Why it threatens the objective**  
This is textbook selection on the test/evaluation set. A reviewer will ask for λ selection on a disjoint validation split or a pre-registered rule, and for the sensitivity of the 6/6 claim to λ. Without it, the headline number is not an out-of-sample result.

**Fix**  
Pre-register λ by a rule that does not use the six reported regimes (e.g., λ = 10 fixed a priori from a pilot on a different dataset, or select λ on a held-out partition/seed and freeze it). Report all λ values in an appendix. Do the same for the `{sp_1b, sp_2b, sp_4b}` menu: justify it from a mechanism (8-bit starves layers) and show it on a held-out regime, not on the regime it is meant to fix.

---

#### C4. Target integrity: the horizon and τ were moved after seeing a failure

**Evidence**
- `bakeoff_v1/v2` freeze τ from `fedavg_ref` final-10-round means at **120 rounds** (`BAKEOFF_V1_REPORT.md:76-85`).
- Under ±15% CSI + 0.85 backoff, `unified_rd_v2_lam10` reaches 0.8922 < τ = 0.9000 at 120 rounds (`BAKEOFF_V2_REPORT.md:60`).
- The remedy proposed in `docs/RESEARCH_LOG.md` and the handbook is a **200-round horizon** for the CSI check (`RESEARCH_LOG.md:172`; `PROJECT_HANDBOOK.md:212`).
- UCI-HAR Track B τ is only 0.3190; unified λ10 finishes at 0.3480 while `topk2_capped_gr` finishes at 0.5325 (`BAKEOFF_V2_REPORT.md:31-35`). "Reached faster" is counted as a win even though the final model is substantially worse.

**Why it threatens the objective**  
Extending the horizon only for the method that failed is goalpost-moving. Lowering the bar to a τ that a weak baseline clears in 8 rounds makes "bytes-to-target" a measure of early transient, not convergence. A reviewer will notice both.

**Fix**  
Freeze the horizon (120 rounds) and τ before the CSI run, and apply them to every method. If 200 rounds is the real protocol, re-anchor τ at 200 rounds and re-run every method. Make **accuracy at matched bytes** the primary metric and **b2t** secondary. Report final/best accuracy alongside b2t so a fast-but-worse run cannot masquerade as a win.

---

#### C5. No raw artifacts, one seed, no confidence intervals

**Evidence**
- `runs/` contains only `.gitkeep` in the repository **[S]**; logs may exist in Kaggle working directories, but they are not part of the released artifact. `experiments/README.md` mandates `config_resolved.yaml`, `round_metrics.jsonl`, `client_metrics.jsonl`, and `summary.json` for every run. Only aggregate reports and `experiments/edge_leak_audit.json` are committed.
- `bakeoff_v1` and `bakeoff_v2` are `seed=13` only (`BAKEOFF_V2_REPORT.md:3`; `run_bakeoff_v2.py`).
- `docs/REPRODUCIBILITY.md:9` claims a "Validation-only SHA-256 config hash" but no `sha256`/`config_hash` code exists **[S]**.
- No bootstrap CIs, IQRs, or per-seed variance are reported in the v2 tables.

**Why it threatens the objective**  
IoT-J reviewers increasingly expect artifact availability and error bars. With n=1 and no logs, the 6/6 claim has no uncertainty estimate; a single seed change could flip UCI-HAR-B. The SHA-256 claim is checkable and false, which damages credibility more than the missing artifact itself.

**Fix**  
Run 5 seeds × 3 datasets × 2 tracks × λ/menu variants. Commit `summary.json` and the JSONL logs (or deposit on Zenodo with a DOI). Add bootstrap 95% CIs and per-seed medians/IQR. Either implement the config hash (hash the resolved YAML + git SHA) or remove the claim.

---

### 3.2 Major

#### M1. Budget double-reserve makes byte accounting non-comparable

**Evidence**
- `src/heterocomp/systems/budget.py` defines `RESERVED_OVERHEAD_BITS = 448` and `compute_max_payload_bits` returns the net budget (total minus 448).
- `src/heterocomp/compression/controller.py` calls `total_wire_bits(...)`, which adds `HEADER_BITS` (384) and `SCALE_BITS` (32) again.
- The bake-off path passes `total_bit_budget=est_total_bits` (gross) and `compress_bakeoff_compressor` subtracts the 448 internally (`unified.py`).
- Microbench **[E]**: net `b_max` = 144,552 bits; dense 4-bit = 89,624; dense 2-bit = 45,020; dense 1-bit = 22,718; `max_feasible_k` at 1/2/4 bits = d (k/d = 1.0), at 8 bits = 15,281 (k/d = 0.685).

**Why it matters**  
"Matched-byte" comparisons are only valid if every branch charges the same header and scale bits once. The legacy branch charges the reserve twice relative to the bake-off branch. This can shift `k` and the chosen bit width, especially near the feasibility boundary.

**Fix**  
Introduce a single `Budget` dataclass: `gross_bits`, `reserve_bits`, `payload_bits`, `header_bits`, and a `fits(k, b)` method. Every controller receives the same object. Add a unit test that asserts `wire_bits(payload) + reserve == gross` for all branches.

---

#### M2. The legacy `heterocomp` branch never rechecks the true channel

**Evidence**
- `src/heterocomp/fl/runner.py:412-437` rechecks `wire_bits / rate_bps + access_delay_s` and `true_energy_j` for `BAKEOFF_METHODS`, and converts a failure into `no_update`.
- `src/heterocomp/fl/runner.py:439-460` (the `heterocomp` branch) has no equivalent recheck. It accepts `res.valid_update` from the controller, which was computed against the **estimated** rate.

**Why it matters**  
Under Rayleigh fading the estimated rate can be far above the true rate. The legacy branch will report a valid update that would have missed the deadline. If any manuscript number comes from `heterocomp` (including Pilot v5), its miss rate is understated.

**Fix**  
Factor a `_physical_check(wire_bits, true_channel, tier, sim_comp_s)` helper and call it for **every** branch, including `heterocomp`, `fedavg`, and the baselines. Emit `reason_code=deadline_exceeded` on failure.

---

#### M3. `stc_capped_gr` is not ternary STC

**Evidence**
- `src/heterocomp/compression/quantizer.py:108-117`: `mu = mean(|v|)`; output is `where(v >= 0, +mu, -mu)`. There is no zero state.
- `stc_capped_gr` is built from this quantizer (`unified.py`), so it spends one bit per coordinate on a sign, not a ternary `{−μ, 0, +μ}` code.

**Why it matters**  
The baseline is a scaled-sign quantizer with a 32-bit scale. It is not the STC of the cited paper, and it has no sparsity mechanism beyond the 5% cap. Its poor WISDM accuracy may be an artifact of the missing zero state and the absence of error feedback, not a property of STC. The claim "static 1-bit ternary cannot converge on WISDM" is therefore unsupported.

**Fix**  
Implement true ternary STC: threshold `|v| < θ` to zero (θ from a percentile or the mean), quantize the rest to ±μ, and add an error-feedback variant. Re-run the WISDM regimes. If true STC still fails, the claim becomes defensible; if it passes, the paper's baseline set changes materially.

---

#### M4. The approved `{sp_1b, sp_2b, sp_4b}` trim cannot be expressed in config

**Evidence**
- `configs/base.yaml:118` sets `bit_set: [2, 4, 8]`.
- `src/heterocomp/config.py` `validate_spec_v3` hard-requires `bit_set == [2, 4, 8]`; an override to `[1,2,4]` raises `ValueError` **[E]**.
- `src/heterocomp/compression/unified.py:152` sets `sparse_bits: Sequence[int] = (1, 2, 4, 8)` as a code default.
- `compress_bakeoff_compressor` constructs `UnifiedRDController(...)` without passing `sparse_bits` (`unified.py:383-395`), so the config cannot change the menu.

**Why it matters**  
The "one-line fix" in the handbook is not one line and is not config-driven. A reviewer cannot reproduce the trimmed menu from the released config, and the resolved-config hash (if implemented) would not capture it. It also means the post-Dec-16 experiment is a code change, not a protocol change.

**Fix**  
Add `compression.sparse_bits` to `base.yaml`, pass it through the runner and `compress_bakeoff_compressor`, relax `validate_spec_v3` to accept any subset of `{1,2,4,8}` containing at least one arm, and record the menu in `config_resolved.yaml`.

---

#### M5. The CSI robustness test is safe by construction, and the method still fails to reach

**Evidence**
- `scripts/run_bakeoff_v2.py:115` sets `csi_backoff_factor=0.85` for the noisy run.
- Maximum CSI overestimate is +15%; `1.15 × 0.85 = 0.9775 < 1`, so the estimated rate is always below the true rate. Zero deadline misses is a mathematical consequence, not an empirical finding.
- Under the noisy run, `unified_rd_v2_lam2/5/10` finish at 0.8973 / 0.8799 / 0.8922, all below τ = 0.9000; only `topk2_capped_gr` reaches (0.9251) (`BAKEOFF_V2_REPORT.md:58-60`).
- `PROJECT_HANDBOOK.md:140` states "0.85 CSI backoff preserved 0.00% misses across all 5/5 methods under ±15% CSI estimation error" without mentioning the reach failures.

**Why it matters**  
The sentence reads as evidence of robustness, but the backoff guarantees the miss result and the method fails the accuracy target. A reviewer who understands the arithmetic will treat the whole CSI section as non-evidence.

**Fix**  
Report both misses **and** reach. Use a backoff that does not dominate the error (e.g., 0.95 with a 15% error, or a distributionally robust budget using the CSI error distribution). Add a stress test with ±30% error or a heavy-tailed rate. Rewrite the handbook sentence to say: "0% misses by construction under 0.85 backoff; `topk2` reaches τ, `unified` does not."

---

#### M6. `deadline_miss_rate` conflates deadline misses with all invalid updates, and its denominator is client-rounds, not samples

**Evidence**
- `src/heterocomp/fl/runner.py:642`: `missed = not valid_update`.
- `src/heterocomp/fl/runner.py:644`: `total_samples_seen += 1` once per client-round.
- `src/heterocomp/fl/runner.py:786`: `"deadline_miss_rate": deadline_misses / total_cnt`.
- `valid_update=False` is also set for `contraction_failed` and `zero_residual` (controller paths).

**Why it matters**  
The metric name promises deadline misses; the implementation counts every no-update reason and normalizes by client-rounds. If a method returns `contraction_infeasible`, it looks like a deadline failure. That mislabels algorithmic failures as network failures and makes cross-method comparison ambiguous. It is also a semantic bug in the paper's reported "0.00% deadline misses": the correct statement is "0.00% invalid updates."

**Fix**  
Log `deadline_miss_rate`, `no_update_rate`, and a `reason_histogram` separately. Rename the denominator to `client_rounds_seen`. In the paper, report "no-update rate" and "deadline-miss rate" as distinct columns.

---

#### M7. `fl_cate` collapses to the smallest sparsity by construction

**Evidence**
- `src/heterocomp/fl/runner.py:503-535`: the objective is `gain_B / cost_B`, with `gain_B = ||S_B(r)||² / ||r||²` and `cost_B = total_wire_bits(B, 32, d)`.
- For FP32, `cost_B` is approximately linear in `B` (32B + constant), and `gain_B` is also linear in `B` for a roughly uniform gradient. The ratio is nearly constant, so `argmax` lands on the first grid point, `0.01d`.
- `configs/base.yaml:242` sets `grid_ratios: [0.01, ..., 1.0]`.

**Why it matters**  
A baseline that always picks 1% sparsity is a straw man. Reviewers familiar with FL-CATE will object that the published method uses a different cost model (latency/energy with fixed overhead, or quantized bits). The comparison weakens the paper's empirical contribution.

**Fix**  
Implement the published FL-CATE cost (including fixed per-round overhead and/or energy) or drop FL-CATE and cite it as related work. If kept, report the selected `B` distribution and explain why it collapses.

---

#### M8. The WISDM-A "not reached" label contradicts the reported EMA

**Evidence**
- `experiments/BAKEOFF_V2_REPORT.md:16`: `stc_capped_gr` WISDM-A `Reached = N`, `Val EMA = 0.6103`, τ = 0.6080.
- `src/heterocomp/eval/metrics.py:15-43`: `reached_target` requires **two consecutive** EMA values ≥ τ; otherwise it returns `best_score` and `gap_to_target = τ − best`.
- Here `gap_to_target = 0.6080 − 0.6103 = −0.0023`, which is internally inconsistent with "not reached."
- `docs/RESEARCH_LOG.md:166` contains an unresolved note: *"No, wait—why did it report NR if Val EMA 0.6103 > 0.6080? Wait: maybe raw val or EMA check—don't explain beyond verified `>1528.7 (NR)` / `Val EMA 0.6103`!"*

**Why it matters**  
This is the kind of inconsistency a reviewer finds in minutes. It also underpins the "STC fails both WISDM regimes (4/6)" claim. If WISDM-A is counted as reached, STC is 5/6 and the narrative "STC fails WISDM" reduces to one regime.

**Fix**  
Report `best_ema`, the number of rounds with EMA ≥ τ, and the longest streak. If the streak is 1, say so explicitly and justify the two-consecutive rule (or extend the horizon uniformly). Never print "NR" next to an EMA above τ without an explanation.

---

#### M9. The reproducibility and Flower claims are not implemented

**Evidence**
- `docs/REPRODUCIBILITY.md:9` claims a "Validation-only SHA-256 config hash (F6)" and a frozen menu `{sp_1b, sp_2b, sp_4b}`; no hash code exists, and the config says `[2,4,8]`.
- `src/heterocomp/fl/client.py` is a 29-line telemetry stub; it does not import `flwr`.
- `flwr==1.45.0` is declared in `requirements.txt` and `pyproject.toml` **[S]**, but `grep -rn "import flwr\|from flwr" src scripts tests` returns nothing **[S]**: the dependency is declared and unused.
- `README.md:7` advertises a Flower 1.45.0 badge.

**Why it matters**  
"Implemented in Flower" is a factual claim that artifact evaluators and reviewers can check. A stub plus a badge is a credibility risk, not a feature. The missing hash undermines the pre-registration claim that the paper's protocol depends on.

**Fix**  
Either implement a minimal Flower `ClientApp`/`ServerApp` around the runner and use the declared `flwr` dependency, or remove the Flower claim, the badge, and the unused dependency, and describe the simulator honestly. Implement the SHA-256 freeze (hash the resolved YAML + git commit) or delete the sentence.

---

#### M10. The paper is an outline and still contains placeholder text

**Evidence**
- `paper/main.tex:30`: `Placeholder abstract for HeteroComp-FL (Spec v3.0).`
- No contributions list, no Table I, no theorem statement, no results table, no figure data.
- `paper/main.tex` refers to `WISDM-P`; the code and reports use `WISDM-W`.
- The introduction cites five references, and `references.bib` contains only five entries; an IoT-J paper typically needs 25–30.

**Why it matters**  
An 8-page IoT-J submission needs a complete draft with a theorem, a baseline table, and at least one multi-seed result. The current file cannot be reviewed internally, let alone submitted.

**Fix**  
Freeze the method and protocol first (C1–C5), then write the paper around the frozen results. Set explicit writing milestones (see `DEC16_BRIEFING.md` §5).

---

### 3.3 Minor

| ID | Finding | Evidence | Fix |
| :-- | :-- | :-- | :-- |
| m1 | `runs/` is empty, so no per-round logs are available. | `runs/.gitkeep` only **[S]** | Commit summaries + JSONL or Zenodo deposit. |
| m2 | `RESEARCH_LOG.md:166` contains an unresolved "wait—" note. | quoted in M8 | Resolve or delete; logs must not contain open questions. |
| m3 | Handbook claims "0.00% misses across 5/5 methods" without the reach failures. | `PROJECT_HANDBOOK.md:140` | Add reach column; see M5. |
| m4 | `min_samples_per_class_per_client: 2` is unused; loader uses `min_samples_per_client=1`. | `configs/base.yaml`; `data/loaders.py` | Remove or enforce; document the actual Track B construction. |
| m5 | `scripts/profile_sbc.py` profiles `JointCompressionController`, not the bake-off winner. | `profile_sbc.py:24` | Profile `UnifiedRDController`; report p50/p95 and peak RSS. |
| m6 | The "8 methods" label and the registry's 11 baselines disagree; the default sweep excludes the bake-off methods. | `registry.py`; `run_kaggle_sweep.py:169` | One registry; one sweep definition. |
| m7 | `NO_UPDATE_WIRE_BITS` / `HEADER_BITS + 1` is used for misses, so miss rows contribute near-zero bytes. | `runner.py:381, 425, 635` | Document that total bytes include no-update headers; report separately. |
| m8 | `sample_rayleigh_rate_bps` uses `exponential(1.0)`, whose median is 0.693× the nominal rate; "100 kbps" is therefore ~69 kbps median. | `systems/radio.py:21-29` | State the distribution and median in the paper; do not call it "100 kbps" without qualification. |
| m9 | `paper/main.tex` says "7 matched-byte baselines" and "WISDM-P". | `paper/main.tex` | Reconcile with the final baseline set and `WISDM-W`. |

### 3.4 Implementation bugs vs research-design flaws

This distinction matters for planning: implementation bugs can be fixed in days; research-design flaws require a protocol decision, not a patch.

| Finding | Type | Why |
| :-- | :-- | :-- |
| C1 split-brain | Architecture + research identity | Two code paths and two method definitions; fix by choosing one. |
| C2 STC comparison | Research-design + baseline fidelity | The claim is broader than the data; the baseline is also mis-implemented (M3). |
| C3 λ/menu selection | Research-design | Selection protocol, not code. |
| C4 target/horizon | Research-design | Pre-registration, not code. |
| C5 artifacts/seeds/CIs | Research process | Experimental campaign, not code. |
| M1 double reserve | Implementation bug | Budget arithmetic. |
| M2 missing true-channel check | Implementation bug | Missing physical check in one branch. |
| M3 non-ternary STC | Implementation bug | Quantizer has no zero state. |
| M4 config/menu conflict | Implementation + config bug | Validator and hard-coded default block the approved menu. |
| M5 vacuous CSI test | Research-design + reporting | Backoff dominates the error; reach is omitted. |
| M6 miss-rate semantics | Implementation bug | Metric conflation and wrong denominator. |
| M7 FL-CATE collapse | Implementation bug | Objective degenerates at FP32. |
| M8 WISDM-A NR | Reporting + protocol rule | Two-consecutive rule at the horizon edge; table omits the streak. |
| M9 SHA-256/Flower claims | Documentation vs implementation | Claims have no producing code. |
| M10 paper outline | Writing status | Manuscript not started. |

---

## 4. Prioritized Action Plan

### P0 — Before or at the 16 Dec sign-off (do not start D3 without these)

1. **Choose the method of record.** `UnifiedRDController` (renamed `heterocomp`) is the only candidate with a bake-off trace. Archive `JointCompressionController`. Write a one-page algorithm spec: state, action menu, codec, budget contract, no-update rule.
2. **Freeze the protocol in a file.** Create `docs/PROTOCOL_LOCK.md` containing: rounds (120 or 200, one choice), τ derivation, λ selection rule, menu, CSI model and backoff, seeds, datasets/splits, baseline versions. Hash it (SHA-256) and record the hash in every run.
3. **Fix the two reporting bugs before any new number is quoted.** (a) WISDM-A: print `best_ema`, `rounds_at_or_above_tau`, `longest_streak`; (b) rename `deadline_miss_rate` and add `no_update_rate` + `reason_histogram`.
4. **Put true STC and topk2 in the main registry** and make `run_kaggle_sweep.py` able to produce the paper's table with one command.
5. **Retract the "beats all baselines" language** in the handbook, meeting deck, and README. Replace it with the exact claim in Section 1.

### P1 — D3.1 to D3.3 (17 Dec – mid-Jan)

6. **Unify the pipeline.** One `CompressionPipeline` object that owns budget, codec, controller, and physical check. Delete duplicate dispatch. Unit-test byte parity across all branches.
7. **Per-tensor mixed precision with a global budget fill.** Compute an RD curve per layer (or per tensor block), then solve a single knapsack/Lagrangian fill to `payload_bits`. This is the highest-expected-gain algorithmic change: it addresses the observed `sp_8b` starvation and the all-or-nothing per-client arm choice.
8. **Direction-aware / progress-per-bit scoring.** Score candidates by expected loss decrease per bit (e.g., alignment of the compressed update with momentum or the server update), not only magnitude MSE. This directly targets STC's byte advantage.
9. **True ternary STC + fixed FL-CATE + strong topk2/topk4.** Re-run the baseline matrix.
10. **Deadline-aware arm selection under CSI uncertainty.** Replace the fixed 0.85 backoff with a probabilistic budget: choose `(k,b)` so that `P(tx + access > deadline) ≤ ε` under the CSI error distribution. Report the achieved miss rate and the reach rate.
11. **Systems pass.** Precompute Golomb–Rice prefix tables, vectorize candidate evaluation, single-pass top-k, and profile on a Raspberry Pi Zero 2 W (p50/p95 latency, peak RSS, energy proxy).

### P2 — Evidence campaign (late Jan – Feb)

12. **5 seeds × 3 datasets × 2 tracks × {λ, menu, EF, k_cap} ablations**, with true-channel checks and committed artifacts.
13. **Primary metric:** accuracy at matched cumulative bytes (with 95% bootstrap CIs). **Secondary:** bytes-to-target at a frozen τ, final/best EMA, miss rate, no-update rate.
14. **Kill gate (Pilot v6):** if the unified method does not beat true STC on at least 2 of 3 datasets at matched bytes with non-overlapping CIs, pivot the paper's claim to deadline-aware per-tensor allocation and reposition STC as a strong baseline rather than a defeated one.
15. **Ablations:** no error feedback, fixed λ, no `k_cap`, uniform bits, no per-tensor fill, no CSI robustness. Each ablation must map to a claim in the paper.

---

## Appendix A — Evidence Index

| Claim | Source | Tag |
| :-- | :-- | :-- |
| Tests, lint, types pass | `pytest -q`, `ruff`, `mypy` | **[E]** |
| Config rejects `[1,2,4]` | `config.py` + override test | **[E]** |
| Controller latency | `/tmp` microbench, d = 22,302 | **[E]** |
| Budget arithmetic | `/tmp` microbench, 100 kbps / 1.5 s | **[E]** |
| Split-brain dispatch | `fl/runner.py:383,439`; `run_pilot_v5.py:239`; `run_kaggle_sweep.py:169` | **[S]** |
| No true-channel check in `heterocomp` | `fl/runner.py:412-437` vs `439-460` | **[S]** |
| 1-bit is not ternary | `compression/quantizer.py:108-117` | **[S]** |
| Double reserve | `systems/budget.py`; `compression/controller.py`; `unified.py` | **[S]** |
| Config/menu conflict | `configs/base.yaml:118`; `compression/unified.py:152` | **[S]** |
| λ/horizon selection | `run_bakeoff_v2.py:73-79`; `RESEARCH_LOG.md:172` | **[S]/[R]** |
| CSI arithmetic | `run_bakeoff_v2.py:115`; `BAKEOFF_V2_REPORT.md:58-60` | **[S]/[R]** |
| WISDM-A anomaly | `BAKEOFF_V2_REPORT.md:16`; `RESEARCH_LOG.md:166`; `eval/metrics.py:15-43` | **[R]/[S]** |
| `fl_cate` collapse | `fl/runner.py:503-535` | **[S]** |
| No SHA-256 | `grep -rn "sha256\|config_hash" src scripts` | **[S]** |
| Flower stub | `fl/client.py`; `requirements.txt`; `pyproject.toml` | **[S]** |
| Paper outline | `paper/main.tex:30` | **[S]** |
| Bake-off numbers | `BAKEOFF_V2_REPORT.md`; `notebooks/archive/bakeoff_v2_executed.ipynb` outputs | **[R]** |

## Appendix B — Numbers at a Glance (all **[R]**, `seed=13`, 120 rounds, `100kbps_tight`)

**Bytes-to-target (KB), lower is better; bold = best among methods that reached.**

| Regime | τ | STC | topk2 | unified λ10 |
| :-- | --: | --: | --: | --: |
| UCI-HAR A | 0.9000 | **683.2** | 1,674.9 | 1,499.1 |
| WISDM A | 0.6080 | NR (0.6103) | 3,845.7 | 2,659.2 |
| Edge-IIoT A | 0.3884 | **282.0** | 938.6 | 470.0 |
| UCI-HAR B | 0.3190 | **157.5** | 506.0 | 461.7 |
| WISDM B | 0.5160 | NR (0.4992) | 6,018.6 | 3,358.1 |
| Edge-IIoT B | 0.3259 | 653.4 | 3,054.8 | **528.3** |

**Final Val EMA:** UCI-HAR A: STC 0.9175, topk2 0.9295, unified 0.9078. UCI-HAR B: STC 0.5870, topk2 0.5325, unified 0.3480. WISDM A: STC 0.6103, topk2 0.6165, unified 0.6135. WISDM B: STC 0.4992, topk2 0.5486, unified 0.5393. Edge-IIoT A: STC 0.4135, topk2 0.4148, unified 0.4160. Edge-IIoT B: STC 0.3444, topk2 0.3569, unified 0.3523.

**Under ±15% CSI + 0.85 backoff (UCI-HAR A, τ = 0.9000):** STC 0.8907 NR; topk2 0.9251 reached (1,907.8 KB); unified λ2 0.8973 NR; λ5 0.8799 NR; λ10 0.8922 NR. Deadline misses 0.00% for all five, by construction.

---

*End of audit. No code was modified. The Dec 16 briefing is in the companion file `DEC16_BRIEFING.md`.*
