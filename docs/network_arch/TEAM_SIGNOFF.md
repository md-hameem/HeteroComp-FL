# Team Sign-Off Note — Open Decisions Before Code/Config Changes or Hardware Purchase

**Status:** Open — awaiting team decision  
**Date:** 16 Dec 2026  
**Context:** Companion to [`NETWORK_ARCHITECTURE.md`](NETWORK_ARCHITECTURE.md), proposed on branch `bi-network-architecture`  
**Baseline verified:** commit `2dec8be` (code/config/deck); docs at `d11b76e` plus this correction revision  
**Important:** The corrections committed under `docs/network_arch/` change no source, config, model, dataset, run, or checkpoint file.

## Why this note exists

The network plan proposes an **ESP32-S3-first, resource-minimal** testbed, but five decisions are owned by the whole team, not by the documentation author. This note keeps them in one place so the team can approve or reject each one with the evidence and consequences visible.

**Quick summary:**

| # | Decision | Recommended choice | Blocks until decided |
| --: | :--- | :--- | :--- |
| 1 | Model FLOPs vs `configs/base.yaml` | Pause simulation/final claims; verify convention and update config/spec if confirmed | Final simulation evidence and Tier 1 feasibility claims |
| 2 | F10 device and model scope | Approve **ESP32-S3 profiler + EdgeMLP-only (1 of 3 datasets)** and update all deck/paper references; or borrow a Pi Zero 2 W for separate Pi evidence | Board purchase and deck/paper consistency |
| 3 | Byte accounting policy | Keep `bytes_to_target` explicitly **uplink-only** for now; log downlink separately; decide separately whether the paper metric changes | Network-byte claims and evaluation definition |
| 4 | D3.1 code/config contract | Approve the unification plan (`config.py`, menu, `Budget` ledger, residual miss parity, baseline-fixture treatment) before editing code/config | All D3.1 code/config changes |
| 5 | Protocol contract and gate split | Approve bounded wire/ACK rules; gate **one-board profiling** on host C controller/training parity, and **two-client transport** on serializer/ACK/server parity | Serializer/server implementation and hardware phases |

**No decision is implied by this note.** Check one box per decision in the sign-off table at the end.

---

## Decision 1 — FLOPs assumption vs configured model compute

**Problem found:** `configs/base.yaml:84-96` assumes `flops_per_sample_mflops = 0.20` for UCI-HAR and WISDM CNNs and `0.05` for Edge-IIoT MLP. Measuring the actual models with `torch.utils.flop_counter.FlopCounterMode` gives:

| Model | Params | Forward MFLOP/sample | Forward+backward MFLOP/sample | Config value |
| :--- | --: | --: | --: | --: |
| UCI-HAR `CNN1DTwoBlock` | 22,302 | 5.937 | 17.632 | 0.20 |
| WISDM `CNN1DTwoBlock` | 24,534 | 2.586 | 7.245 | 0.20 |
| Edge-IIoT `EdgeMLP` | 15,247 | 0.030 | 0.078 | 0.05 |

`src/heterocomp/fl/runner.py:299-300,385` computes compute time as `S × batch_size × flops_per_sample / effective_flops`, with no backward multiplier.

**Why it matters:** At Tier 1 ESP32-S3 (`50 MFLOP/s`, `0.5 W`, `E_max = 3 J`), using forward+backward FLOPs gives roughly **169 s and 84.6 J** for UCI-HAR and **69.6 s and 34.8 J** for WISDM per round — every Tier 1 CNN client would hit `energy_exceeded`/no-update. Even forward-only gives UCI-HAR ≈57 s / 28.4 J. On Tier 2 Pi (`1500 MFLOP/s`, `1.2 W`, `E_max = 8 J`), UCI-HAR is ≈5.6 s / 6.8 J. Edge-IIoT MLP still fits Tier 1 at ≈0.75 s / 0.38 J. This can invalidate simulated Tier 1 results and target feasibility.

**Recommended decision:** Confirm the intended FLOPs convention (forward-only vs forward+backward; FLOPs vs MACs), correct the config values through a reviewed PR, update `protocol_sha256`/spec, and re-run affected simulations and target checks. Do not treat current Tier 1 simulation outputs as final before this is resolved.

**Decision options:**
- [ ] **Approve recommended** — audit and update FLOPs convention/config; rerun affected simulations/targets.
- [ ] **Alternative** — keep current config as the frozen simulation assumption; explicitly label the mismatch and restrict claims accordingly.
- [ ] **Reject / defer** — no change; record why.

**If approved, files affected later (separate PR):** `configs/base.yaml` (requires invariant sign-off), `src/heterocomp/fl/runner.py`, relevant tests/spec hashes, and any report/figures using Tier 1 feasibility.

---

## Decision 2 — F10 device and scope (ESP32-S3 proposal vs deck's Pi Zero 2 W)

**Problem found:** The Dec 16 deck names **Pi Zero 2 W** for F10 on **Slides 4, 8, 9, and 10**, including Slide 10 ownership and Decision #5. The proposed plan switches the primary physical device to **one ESP32-S3-DevKitC-1 N8R8** and limits on-device training profiling to **EdgeMLP on Edge-IIoTset — 1 of 3 datasets**. UCI-HAR and WISDM CNN training would remain unported until a larger C port is done.

**Why it matters:** Without team approval, the paper would have a device/scope mismatch with the deck. ESP32-S3 is Tier 1 (60% of the simulated mixture) and cheaper; Pi Zero 2 W can run Python/PyTorch but has only 512 MB RAM and may OOM (an x86 legacy profiler run showed ~545 MB RSS at synthetic `d=1000`, which is not a Pi measurement). TFLite Micro is inference-only and is **not** an on-device training solution.

**Recommended decision:** Approve the proposed scope: **1× ESP32-S3 controller profiler + EdgeMLP training profile**, with the result clearly labeled **partial (1 of 3 datasets)**; update all deck/paper device and scope references accordingly. Keep a borrowed Pi Zero 2 W optional for separate Python parity evidence; do not buy one for the minimum plan.

**Decision options:**
- [ ] **Approve recommended** — ESP32-S3-first, one board, EdgeMLP-only partial F10 scope; update deck Slides 4/8/9/10 and Decision #5 + paper wording.
- [ ] **Alternative A** — keep Pi Zero 2 W as primary F10 device; borrow a Pi and update profiler script instead.
- [ ] **Alternative B** — approve ESP32-S3 only after adding full CNN training port (larger schedule; still needs 1 board).
- [ ] **Reject / defer**.

**If approved:** Update deck/paper references; purchase only after Decision 1/4/5 gates and host C parity pass. No board purchase is authorized by this note alone.

---

## Decision 3 — Byte accounting: uplink-only vs total network traffic

**Problem found:** `configs/base.yaml:221` sets `include_downlink: false`. `src/heterocomp/fl/runner.py:742-773,836-850` counts client uplink `sim_tx_bytes` only. The physical protocol returns the full global model as flat float32 weights each round — about **89 KB** at `d=22,302` and **98 KB** at `d=24,534` — far larger than compressed uplink updates and not included in `bytes_to_target`.

Also, `tc netem` on the laptop/server egress shapes server-to-client downlink and ACKs, not ESP uplink. ESP uplink shaping would need router/gateway ingress or Linux IFB on the laptop; the minimum plan avoids shaping entirely.

**Recommended decision:** For this paper, keep `bytes_to_target` explicitly defined as **cumulative uplink wire bytes** and always state that downlink broadcast is excluded. Log uplink and downlink bytes separately in hardware/software telemetry so totals remain visible. Treat changing the paper metric to include downlink as a separate, later decision because it changes the accounting definition and all reported byte curves.

**Decision options:**
- [ ] **Approve recommended** — keep uplink-only `bytes_to_target`, add separate downlink logging, document exclusion everywhere.
- [ ] **Alternative** — change `bytes_to_target` to total uplink + downlink (requires config/runner/metric changes and re-evaluation of targets).
- [ ] **Reject / defer**.

**If approved:** Code changes remain separate and require explicit implementation approval; only the documentation/telemetry plan is approved here.

---

## Decision 4 — D3.1 code/config unification contract

**Problem found (verified in code):**
- `src/heterocomp/config.py:77-79` requires `compression.bit_set == [2, 4, 8]`. The planned sparse controller menu is `[1, 2, 4]`; removing or changing the legacy `bit_set` validator gate requires explicit config/test changes.
- `src/heterocomp/compression/unified.py:266-276` searches **dense `dense_1b`/`dense_2b` arms plus sparse arms** over ratio grid and budget-capped `k_cap(b)`. Code defaults at `unified.py:152,382` and runner arm/bit counters still include 8-bit paths. Bake-off baseline fixtures also reference 8-bit paths (e.g., `anycost_rate_map`, `sparse_02_8b_ef`) and must be explicitly kept, relabeled, or retired.
- Budgets use two inconsistent ledgers: `src/heterocomp/systems/budget.py:9,41-59` subtracts 448 reserved bits (`compute_max_payload_bits`), while the bake-off path passes gross `est_total_bits` (`runner.py:400-403,464`). Legacy `heterocomp` then compares total `wire_bits` including header against the net budget (double reserve; audit M1).
- Residual/EF miss handling differs: the legacy `heterocomp` path calls `_cap_residual_np` on decayed residuals; unified/bake-off paths do not. D3.1 should freeze one rule before the C port.

**Why it matters:** These are policy/invariant decisions, not just cleanup. Silently changing `configs/base.yaml` or the controller comparison changes simulated trajectories, budget feasibility, and reproduced results.

**Recommended decision:** Approve the D3.1 implementation plan in a separate reviewed PR with one explicit contract: single `Budget` ledger (both paths include or exclude fixed overhead consistently), documented controller menu (dense 1/2-bit arms + sparse `{1,2,4}` unless team chooses differently), explicit treatment of 8-bit baseline fixtures, one residual-decay rule, and updated tests/`protocol_sha256`. Keep `configs/base.yaml` invariants unchanged until that PR is approved.

**Decision options:**
- [ ] **Approve recommended** — implement D3.1 contract in a separate reviewed code/config PR; include menu, validator/`config.py`, single budget ledger, residual miss parity, baseline fixture handling.
- [ ] **Alternative** — keep legacy `bit_set: [2,4,8]`/8-bit menu; document that D3.1 menu lock is deferred.
- [ ] **Reject / defer**.

**No code or config is changed by approving this note.** The separate PR still needs review and test evidence.

---

## Decision 5 — Protocol contract and gate split

**Problem found:**
- The repo has Golomb-Rice index encode/decode and bit-count helpers, but **no complete payload serializer/decoder** for values + scales + 2-bit Dual-Init metadata, and no TCP/ACK server loop.
- `wire_bits` is a logical bit count and is not byte-aligned (e.g., `NO_UPDATE_WIRE_BITS = 385`; dense 1-bit at `d=22,302` is 22,718 bits). Wire bytes must be `ceil(wire_bits / 8)` with defined zero padding.
- The 2-bit Dual-Init arm uses two centroids (`c1`, `c2`); current accounting reserves base 32-bit scale + extra 32 bits, but `CompressionResult` exposes only one `scale_a`.
- `fl/server.py:20-30` implements sample-weighted aggregation `w_(t+1) = w_t − lr_server · clip_scale · agg_t`, `agg_t = Σ n_i δ̂_i / (Σ n_i + ε)`, `clip_scale = min(1, C_max/(‖agg_t‖₂ + ε))`; no accept/reject/ACK or EF commit semantics exist on the wire.
- EF/residual must commit only after an accepted ACK: `r_t = delta_t + e_(t-1)`, accepted update `e_t = r_t − delta_hat_t`; on no-update/reject/timeout `e_t = staleness_decay · e_(t-1)` with decay `0.9`. Current legacy `heterocomp` caps decayed residual while bake-off path does not (see Decision 4).
- A single board for controller/training profiling does **not** need the full TCP payload serializer/server. Two-client transport sanity does.

**Recommended decision:** Approve:
1. The bounded wire contract: fixed 384-bit header layout, explicit 2-bit metadata (`c1` + `c2` or defined packing), logical `wire_bits` + zero-padded byte length, bounds/validation for frame length, `d`, `k`, indices, round/client IDs, finite scales, and explicit `ACCEPT`/`REJECT`/`NO_UPDATE` + reason semantics.
2. EF commit only on accepted ACK; decay old residual on reject/no-update/timeout.
3. Split gates: **one-board profiling** after host C controller/training golden-vector parity; **optional two-client transport** after frozen full serializer + Python/C decode parity + ACK/server round-trip tests.

**Decision options:**
- [ ] **Approve recommended** — approve protocol rules and split gates; implement serializer/server/protocol code in a later reviewed PR.
- [ ] **Alternative** — require full serializer/server before any board purchase (stricter, delays cheap profiling).
- [ ] **Reject / defer**.

**If approved:** No source code is changed by this note; implementation requires the separate code PR and tests.

---

## Sign-off record

Mark one choice per decision above, then record names/roles here. A decision is not approved until its box is checked and dated.

| Decision | Approved choice / notes | Name / role | Date |
| :--- | :--- | :--- | :--- |
| 1 — FLOPs/config | | | |
| 2 — F10 device/scope | | | |
| 3 — Byte accounting | | | |
| 4 — D3.1 code/config contract | | | |
| 5 — Protocol + gate split | | | |

**After sign-off:** open/review the requested separate PRs; do not mix docs corrections with code/config changes; keep raw data, splits, `runs/`, and checkpoints out of Git. Report any changed simulation numbers and deck/paper edits to the whole team.
