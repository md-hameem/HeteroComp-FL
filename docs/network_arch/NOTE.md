> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Approved Decision Note — Network Architecture and Implementation Record

**Status:** PR #3 decisions implemented; updated on **`ha-compact-models-reset`** (Stage 1A/1B complete, **`lambda_rd = 32.0`**, **3-of-3 compact ESP32-S3-feasible models**) — **next stage: P0.5 Pilot v6 (`144` jobs)** (blocked locally by absent raw datasets, ready on Kaggle)  
**Date:** 17 Dec 2026 (decisions proposed 16 Dec 2026)  
**Context:** Companion to [`NETWORK_ARCHITECTURE.md`](NETWORK_ARCHITECTURE.md)  
**Baseline verified:** commit `2dec8be` (original code/config/deck audit); decisions and implementation applied on branch `bi-network-architecture`  
**Scope:** This note records the team's approved choices for the ESP32-S3-first, simulation-first, resource-minimal plan and the code/config fixes now landed on the branch. No raw datasets, splits, `runs/`, checkpoints, or `uv.lock` are committed.

## Why this note exists

The network plan proposed an **ESP32-S3-first, resource-minimal** testbed. Five decisions were owned by the whole team. All five were approved with the choices below, and the corresponding source/config/protocol/accounting changes are now implemented and covered by tests on `bi-network-architecture`. The remaining P0 preregistration work (Gaussian/log-normal CSI estimation error and the pre-registered 200-round Pilot v6 harness) is also complete.

**Decision summary:**

| # | Decision | Approved choice | Implementation status |
| --: | :--- | :--- | :--- |
| 1 | Model FLOPs vs `configs/base.yaml` | Use measured **forward+backward** MFLOP/sample: **17.632 / 7.245 / 0.078** for UCI-HAR / WISDM / Edge-IIoT | Done in `configs/base.yaml`; `protocol_sha256` changes cover it |
| 2 | F10 device and model scope | **ESP32-S3-first**, one board before two, EdgeMLP-only training profile (1 of 3 datasets); borrowed Pi Zero 2 W optional for separate Python parity evidence | Plan/figures updated; no hardware purchase is implied by this note |
| 3 | Byte accounting policy | Keep `bytes_to_target` **uplink-only**; log downlink separately; `deadlines.include_downlink: false` | Done in `runner.py`; summary exposes accounting mode and downlink byte fields |
| 4 | D3.1 code/config contract | Canonical `UnifiedRDController`; single **gross** `Budget` ledger; menus `bit_set: [1, 2, 4]` and `unified.sparse_bits: [1, 2, 4]`; explicit legacy 8-bit baseline fixtures; one residual/EF miss rule | Done in `config.py`, `configs/base.yaml`, `budget.py`, `unified.py`, `controller.py`, `runner.py`, `plotting.py` |
| 5 | Protocol contract and gate split | Bounded wire/ACK protocol; EF commits only on accepted ACK, while reject/timeout/no-update decays old residual by `0.9` **without a norm cap**; one-board profiling gate split from optional two-client transport gate | Done in `wire_bits.py`, `server.py`, `runner.py`, tests; figures updated |

---

## Decision 1 — FLOPs assumption vs configured model compute (approved)

**Finding:** `configs/base.yaml` previously assumed `0.20` MFLOP/sample for both CNNs and `0.05` for Edge-IIoT MLP. Measuring with `torch.utils.flop_counter.FlopCounterMode` gave:

| Model | Params | Forward MFLOP/sample | Forward+backward MFLOP/sample | Old config value |
| :--- | --: | --: | --: | --: |
| UCI-HAR `CNN1DTwoBlock` | 22,302 | 5.937 | **17.632** | 0.20 |
| WISDM `CNN1DTwoBlock` | 24,534 | 2.586 | **7.245** | 0.20 |
| Edge-IIoT `EdgeMLP` | 15,247 | 0.030 | **0.078** | 0.05 |

**Why it matters:** At Tier 1 ESP32-S3 (`50 MFLOP/s`, `0.5 W`, $E_{\max}=3$ J), forward+backward FLOPs make the CNNs energy-infeasible per round (UCI-HAR ≈169 s/84.6 J; WISDM ≈69.6 s/34.8 J), while Edge-IIoT MLP still fits (≈0.75 s/0.38 J). Tier 1 CNN feasibility and affected simulation claims must be interpreted with this convention, not the old 0.20/0.05 assumption.

**Approved decision:** Adopt the measured **forward+backward** convention and update `configs/base.yaml` to `17.632 / 7.245 / 0.078` MFLOP/sample. Schema/config changes flow through `protocol_sha256`; rerun affected simulations/targets before treating old Tier 1 results as final.

- [x] **Approve recommended** — audit and update FLOPs convention/config; rerun affected simulations/targets.
- [ ] **Alternative** — keep old config and label mismatch (not chosen).
- [ ] **Reject / defer** (not chosen).

**Landed files:** `configs/base.yaml`, affected tests, protocol hash via `repro.py`.

---

## Decision 2 — F10 device and scope (approved)

**Finding:** The Dec 16 deck named **Pi Zero 2 W** for F10 on Slides 4, 8, 9, and 10. The approved plan switches the primary physical device to **one ESP32-S3-DevKitC-1 N8R8** and limits on-device training profiling to **EdgeMLP on Edge-IIoTset — 1 of 3 datasets**. UCI-HAR and WISDM CNN training remain unported until a larger C port is done.

**Approved decision:**
- **ESP32-S3-first**, simulation-first, one board before two; buy zero boards until the host C controller/training parity gate passes.
- **1× ESP32-S3** for controller + EdgeMLP training profiling, clearly labelled **partial (1 of 3 datasets)**.
- **Borrowed Pi Zero 2 W optional** for separate Python parity evidence; do not buy one for the minimum plan, and never relabel Pi results as ESP results.
- **Excluded from the plan:** Flower runtime/claims, INA219/PPK2 mandatory metering, 10-client rack, Jetson, switch, SDR, and extra power hardware.
- The second ESP32-S3 is optional and only for two-client transport sanity after frozen serializer/ACK/server parity.
- Deck Slides 4/8/9/10 and Decision #5 plus paper wording must be updated to match the approved ESP32-S3 + EdgeMLP-only scope.

- [x] **Approve recommended** — ESP32-S3-first, one board, EdgeMLP-only partial F10 scope.
- [ ] **Alternative A** — keep Pi Zero 2 W as primary (not chosen).
- [ ] **Alternative B** — approve ESP32-S3 only after full CNN training port (not chosen).
- [ ] **Reject / defer** (not chosen).

**Landed docs:** `NETWORK_ARCHITECTURE.md`, `NOTE.md`, and updated SVG/PNG figures.

---

## Decision 3 — Byte accounting: uplink-only vs total network traffic (approved)

**Finding:** `configs/base.yaml` sets `deadlines.include_downlink: false`. The runner counted client uplink `sim_tx_bytes` only. The physical server returns the full global model as flat float32 weights each round — about **89 KB** at `d=22,302` and **98 KB** at `d=24,534` — far larger than compressed uplink updates and excluded from `bytes_to_target`.

**Approved decision:** Keep `bytes_to_target` explicitly defined as **cumulative uplink wire bytes** and state that downlink broadcast is excluded. Log uplink and downlink bytes separately in runner/telemetry outputs so totals remain visible. Keep `deadlines.include_downlink: false`; changing the paper metric to include downlink is a separate future decision.

- [x] **Approve recommended** — keep uplink-only `bytes_to_target`, add separate downlink logging, document exclusion everywhere.
- [ ] **Alternative** — change `bytes_to_target` to uplink + downlink (not chosen).
- [ ] **Reject / defer** (not chosen).

**Landed files:** `configs/base.yaml`, `src/heterocomp/fl/runner.py` (separate `sim_round_downlink_bytes`, `sim_cum_downlink_bytes`, total downlink, and explicit accounting fields), docs/tests.

---

## Decision 4 — D3.1 code/config unification contract (approved)

**Approved contract and implementation:**
1. **Canonical controller:** `UnifiedRDController` is the canonical `heterocomp` path; `compression/controller.py` is a compatibility shim delegating to it.
2. **Single gross `Budget` ledger:** `systems/budget.py` exposes `compute_client_budget` returning one gross `Budget`; fixed header/scale overhead is charged once inside wire-bit formulas, never subtracted again from channel capacity. `compute_max_payload_bits` remains as a compatibility wrapper returning the gross budget with no 448-bit reserve.
3. **Frozen menus:** `compression.bit_set: [1, 2, 4]` and `compression.unified.sparse_bits: [1, 2, 4]`; `config.py` validates each as a non-empty duplicate-free subset of `[1, 2, 4]`. Controller defaults use `(1, 2, 4)`.
4. **Explicit legacy fixtures:** baseline-only 8-bit paths and fixtures (for example `sparse_02_8b_ef`, `anycost_rate_map`) are kept explicitly and are not part of the default controller menu; `CompressionResult` carries `scale_b` and `selected_indices`, and 2-bit Dual-Init propagates both centroids.
5. **Unified residual/EF rule:** commit on accepted ACK only (`e_t = r_t - delta_hat_t`); on reject/timeout/no-update decay old residual by `0.9` with **no norm cap** across all paths.
6. **Hashes/tests:** schema/config-hash changes flow through `protocol_sha256`; regression coverage updated for config, menu, budget, residual, and fixture handling.

- [x] **Approve recommended** — implement D3.1 contract (menu, validator, single gross budget, residual miss parity, baseline fixture handling).
- [ ] **Alternative** — keep legacy `bit_set: [2,4,8]`/8-bit menu (not chosen).
- [ ] **Reject / defer** (not chosen).

**Landed files:** `configs/base.yaml`, `src/heterocomp/config.py`, `src/heterocomp/types.py`, `src/heterocomp/systems/budget.py`, `src/heterocomp/compression/unified.py`, `src/heterocomp/compression/controller.py`, `src/heterocomp/compression/__init__.py`, `src/heterocomp/fl/runner.py`, `src/heterocomp/eval/plotting.py`, `scripts/profile_sbc.py`, `scripts/run_data_diagnostic.py`, tests.

---

## Decision 5 — Protocol contract and gate split (approved)

**Approved protocol rules and implementation:**
1. **Fixed bounded header:** `PROTOCOL_VERSION = 1`, 48-byte/384-bit header (`>BBHBBBBIHIIII18s`) with version, message type (`UPDATE`/`NO_UPDATE`/`ACCEPT`/`REJECT`), round/client IDs, sample count, flags (index mode/guard), arm, `k`, `b`, logical `wire_bits`, scale/metadata fields, and branch payload.
2. **Byte padding and bounds:** transmitted bytes are `ceil(wire_bits / 8)` with validated zero padding; `wire_bits` remains the logical count. Payloads reject malformed/truncated/oversized frames, non-bytes input, bad version/type, out-of-range dimensions/indices, non-finite scales, wrong padding, and invalid reason codes. UPDATE frames require `sample_count >= 1`; canonical bitmask mode is enforced.
3. **Metadata and codecs:** `encode_payload` / `decode_payload` round-trip values, scales, 2-bit Dual-Init `scale_b`/both centroids, selected indices (Golomb-Rice or bitmask), dense/sparse arms, and zero-padded byte lengths. `NO_UPDATE` is an explicit 385-logical-bit/49-byte frame carrying a reason code; `ACCEPT`/`REJECT` are 384-logical-bit/48-byte frames carrying reject codes.
4. **Server state and ACK semantics:** `FederatedServerState` validates round/client/duplicate/stale/dimension/wire-bit errors and returns explicit `ACCEPT`/`REJECT`/`NO_UPDATE` outcomes; accepted updates are aggregated by active sample counts with global norm clip; an empty active set keeps the model. EF commits only on accepted ACK; rejection/timeout/no-update decays the old residual by `0.9` without a norm cap.
5. **Length-prefixed TCP framing helper:** `fl/server.py` includes framed send/receive helpers and `ProtocolTCPServer` using stdlib sockets/struct; model downlink uses a flat float32 payload codec and is logged separately from uplink accounting.
6. **Gate split preserved:** **one-board profiling** is gated on host C controller/training golden-vector parity; **optional two-client transport** is gated on frozen full serializer + Python/C decode parity + ACK/server round-trip tests. The single board does not require full TCP payload/server parity.

- [x] **Approve recommended** — approve protocol rules and split gates; implement serializer/server/protocol code with tests.
- [ ] **Alternative** — require full serializer/server before any board purchase (not chosen).
- [ ] **Reject / defer** (not chosen).

**Landed files:** `src/heterocomp/compression/wire_bits.py`, `src/heterocomp/fl/server.py`, `src/heterocomp/fl/runner.py`, `scripts/run_data_diagnostic.py`, `scripts/profile_sbc.py`, `tests/test_protocol_and_unified_contracts.py`, plus updated regression tests.

---

## P0 completion — Gaussian/log-normal CSI and Pilot v6 preregistration

**Status:** Implemented and verified on `ha-compact-models-reset`; this completes **P0 + Stage 1A/1B precheck**. **All Pilot v6 code is complete** (CSI model, compact 3-of-3 models, canonical `lambda_rd = 32.0`, config validation, runner telemetry, anchors/jobs/report harness, and tests); **only the empirical 144-run experiment remains** in **P0.5**, blocked locally by absent raw datasets.

**CSI model semantics (pre-registered):** the true channel in `src/heterocomp/systems/radio.py` is log-normal shadowing × Rayleigh exponential gain, so CSI error is multiplicative and modeled as Gaussian in log-rate: `log(raw_est / true_rate) ~ N(0, sigma^2)`, equivalently `raw_est = true_rate * exp(sigma * z)` with `z ~ N(0, 1)` drawn from the isolated `csi` RNG stream. This is a **log-normal** rate estimate (not additive linear Gaussian noise). After applying `backoff_factor`, `est = max(1e3, raw_est * backoff_factor)`. Because the log-normal tail is unbounded above, overestimation remains possible (for example `sigma = 0.10`, `beta = 0.85` still has `P(est > true) ≈ 5.2%`), so misses and overestimation rates must be reported honestly rather than assumed zero. The legacy bounded `uniform` model with `rate_est_error_frac` is retained unchanged for explicit historical callers and tests; zero-error configurations consume no RNG draw, preserving split-stream CRN. The `csi` config block validates model/sigma/backoff/fraction, and CSI policy flows through `protocol_sha256`.

**Pre-registered Pilot v6 harness (Stage 1B Locked):** `configs/pilot_v6.yaml` and `scripts/run_pilot_v6.py` fix a 200-round, validation-only (`skip_test_eval=True`), single-seed (`13`), canonical `lambda_rd = 32.0` (`lambda_bpp = 1.0`) grid over 2 tracks × 3 datasets × 4 methods (`heterocomp`, `stc_capped_gr`, `stc_capped_gr_02`, `topk2_capped_gr_05`) × 6 CSI cells = 144 jobs (`d3_2_gate.dataset: wisdm`):

- CSI grid: `gaussian_log_normal` with `sigma ∈ {0.10, 0.20}` × `backoff_factor ∈ {1.0, 0.90, 0.85}`.
- Methods: candidate `heterocomp` versus `stc_capped_gr` (`5%` 1b) primary kill-gate baseline, plus `stc_capped_gr_02` (`2%` 1b) and `topk2_capped_gr_05` (`5%` 2b) matched-byte comparisons; kill/reach requires winning a strict majority on at least 2 of 3 datasets.
- Targets: frozen before method runs from zero-miss `fedavg_ref` tail windows (10 rounds): `floor((a_ref - 0.01) * 1000) / 1000` for accuracy datasets and `round(a_ref - 0.02, 4)` for Edge-IIoTset; frozen anchors are authoritative and never recomputed post hoc.
- Conditional D3.2: runner emits conv-vs-FC selected/reconstructed parameter statistics and sparse zero-conv update counts; the report triggers D3.2 per-tensor Top-k only if frozen **`wisdm` (`DSCNN1D`) Track B** thresholds show conv starvation at 200 rounds, otherwise D3.2 is skipped.
- Missing datasets, anchors, or runs produce an explicit blocked/incomplete report status and clean failure/skip; no partial anchor file is frozen and no synthetic numbers are substituted.

**Stage statement:** **P0 is finalized/complete.** **Next stage is P0.5** — execute the pre-registered Pilot v6 200-round validation gate on mounted UCI-HAR/WISDM/Edge-IIoTset data, then apply the pre-registered conditional D3.2 decision before freezing the algorithm and wire format for P1. **Blocker:** the raw datasets are not present in this workspace (`data/` contains only README/`.gitkeep`; no `/kaggle/input`), so the empirical P0.5 gate cannot run here; full Pilot v6 results must come from a dataset-mounted/Kaggle run.

---

## Sign-off record

All five decisions are approved and recorded in the implementation on branch `bi-network-architecture`.

| Decision | Approved choice / notes | Name / role | Date |
| :--- | :--- | :--- | :--- |
| 1 — FLOPs/config | Forward+backward measured values `17.632/7.245/0.078` MFLOP/sample adopted in `configs/base.yaml` | Team decision (recorded) | 17 Dec 2026 |
| 2 — F10 device/scope | ESP32-S3-first, one board, EdgeMLP-only (1 of 3 datasets); borrowed Pi optional; Flower/meters/rack/Jetson/SDR excluded | Team decision (recorded) | 17 Dec 2026 |
| 3 — Byte accounting | Uplink-only `bytes_to_target`; separate downlink logging; `include_downlink: false` | Team decision (recorded) | 17 Dec 2026 |
| 4 — D3.1 code/config contract | Canonical `UnifiedRDController`, single gross `Budget`, menus `[1,2,4]`, explicit 8-bit baseline fixtures, unified `0.9` decay without cap | Team decision (recorded) | 17 Dec 2026 |
| 5 — Protocol + gate split | Bounded wire/ACK codec/server; EF commit only on accepted ACK; split one-board and two-client gates | Team decision (recorded) | 17 Dec 2026 |

**Implementation verification on this branch:** **71 tests passing** (including protocol/unified contract tests, Gaussian/log-normal CSI tests, and synthetic-fixture Pilot v6 preregistration/report tests), `ruff` clean, `mypy src` clean (31 files), diagrams valid under `xmllint --noout docs/network_arch/*.svg`, PNGs regenerated.

**Update on `ha-compact-models-reset` (Stage 1A/1B Compact-Model Reset):** Replaced legacy CNNs with ESP32-S3-feasible compact models (`UCIHarMLP 19,238 params / 0.079 MFLOPs`, `DSCNN1D+GN+stats 11,218 params / 0.581 MFLOPs`, `EdgeIIoTMLP 15,247 params / 0.078 MFLOPs` — all `< 3.0 J` on Tier-1 ESP32-S3), upgrading F10 hardware feasibility from **1-of-3 (`EdgeMLP` only) to 2-of-3 shared Linear+ReLU MLP (`EdgeIIoTMLP` + `UCIHarMLP`) / 3-of-3 compact models**, and locking `lambda_rd = 32.0` (`144` Pilot v6 jobs, `d3_2_gate.dataset: wisdm`).

**After sign-off / next steps:** Execute `notebooks/kaggle_pilot_v6.ipynb` (`144` jobs on Kaggle `GPU T4 x2`), record the kill/reach decision (`stc_capped_gr`, plus secondary comparisons vs `stc_capped_gr_02` and `topk2_capped_gr_05`), then decide conditional D3.2 on `wisdm` before freezing algorithm/wire format for P1. Keep raw data, splits, `runs/`, checkpoints, and `uv.lock` out of Git.
