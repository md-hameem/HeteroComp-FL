> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# HeteroComp-FL — Network Architecture, Minimum Testbed, and Pre-Hardware Engineering Plan

**Status:** Approved plan and implementation record — decisions recorded in [`NOTE.md`](NOTE.md); code/config/protocol fixes landed on branch `bi-network-architecture`; **P0 complete**<br>
**Current stage:** **P0 complete** (D3.1 + FLOPs + Gaussian/log-normal CSI preregistration + Pilot v6 harness). **Next stage: P0.5 Pilot v6** 200-round validation-only empirical gate plus conditional D3.2; **blocked locally** because raw UCI-HAR, WISDM, and Edge-IIoTset datasets are absent.<br>
**Date:** 17 Dec 2026 (plan proposed 16 Dec 2026)<br>
**Evidence baseline:** `2dec8be`; docs revisions `d11b76e` and `9f3d41c`; D3.1/protocol/accounting implementation on branch `bi-network-architecture`<br>
**Companion figures:** `fig_min_testbed_network.png`, `fig_min_testbed_dataflow.png`, `fig_esp_software_stack.png`, `fig_hetero10_testbed.png` (deferred target)<br>
**Companion decision note:** [`NOTE.md`](NOTE.md) (approved choices, implementation record, and remaining gates)

> **What changed from the previous draft.** The earlier document described a two-Raspberry-Pi physical FL testbed with a Flower server, mandatory INA219 metering, and a 10-client hardware set. Verification against the Dec 16 deck and the code at `2dec8be` showed that:
> 1. The deck's only physical-evidence gate (F10) is **controller + training profiling on a real device**, not a two-client distributed FL loop or a 10-node rack.
> 2. The codebase has **no distributed Flower runtime**, the deck plans to **drop Flower claims**, and `fl/client.py` is a telemetry stub.
> 3. `profile_sbc.py` previously profiled the **legacy** controller, while the deck requires `UnifiedRDController`; the profiler has now been migrated.
> 4. Measured energy is **not a current paper claim**; the deck reframed the energy claim to simulated TX energy. Mandatory INA219/PPK2 hardware was over-scoped.
> 5. `tc netem` cannot run on an ESP32-S3. Network shaping for ESP clients must happen at the gateway/router ingress or with ingress IFB on the laptop, not by running `tc` on the ESP client or shaping server egress.
> 6. The deck's device for F10 was **Pi Zero 2 W** (Slides 4, 8, 9, 10 and Slide 10 Decision #5). The team approved **ESP32-S3-first, one board, EdgeMLP-only (1 of 3 datasets)** profiling; deck/paper wording still needs to be updated to match.
>
> **Approved corrections now implemented on this branch (audit follow-up):** measured forward+backward FLOPs (`17.632/7.245/0.078` MFLOP/sample), menus `[1, 2, 4]` with explicit legacy 8-bit baseline fixtures, canonical `UnifiedRDController`, single gross `Budget` ledger, unified residual/EF miss rule (accepted-ACK commit; reject/timeout/no-update decay `0.9` without norm cap), uplink-only `bytes_to_target` with separate downlink logging, bounded wire serializer/ACK/server framework, pre-registered Gaussian/log-normal CSI estimator-error model and 200-round validation-only Pilot v6 harness (frozen anchors, kill/reach report, conditional D3.2 conv-starvation telemetry), updated profiler, and updated tests. See [`NOTE.md`](NOTE.md) for the signed-off decisions and implementation status.

---

## Table of Contents

| # | Section | What it answers |
| --: | :--- | :--- |
| 0 | [Executive decision](#0-executive-decision) | What to buy, what not to buy, and the order of work |
| 1 | [Verified baseline and corrections](#1-verified-baseline-and-corrections) | What was audited at `2dec8be`, what changed, and the resolved FLOPs convention |
| 2 | [Claim-to-evidence map](#2-claim-to-evidence-map) | Which claims need simulation, which need hardware |
| 3 | [Approved network architecture](#3-approved-network-architecture) | ESP-first minimal topology, addressing, protocol, emulation limits |
| 4 | [Per-round data flow](#4-per-round-data-flow) | Two ESP client lanes, wire payload, server aggregation, telemetry |
| 5 | [Minimum hardware and BOM](#5-minimum-hardware-and-bom) | 1-board F10 set, optional second board, Pi comparison, costs |
| 6 | [Engineering plan before physical realization](#6-engineering-plan-before-physical-realization) | D3.1 fixes, pre-registered gate, wire format, C core, model training |
| 7 | [Phased execution](#7-phased-execution) | Exact gates from implemented Python code to hardware evidence |
| 8 | [Deferred heterogeneous 10-client target](#8-deferred-heterogeneous-10-client-target) | What the 10-node diagram is and why not to buy it now |
| 9 | [Measurement and logging protocol](#9-measurement-and-logging-protocol) | What to measure, repeat count, censoring, `sim_*`/`host_*` |
| 10 | [Risks and mitigations](#10-risks-and-mitigations) | The real failure modes in an ESP-first plan |
| 11 | [File map and reproducibility](#11-file-map-and-reproducibility) | Files, regeneration, checks |
| A | [Appendix A — Models and memory](#appendix-a--models-and-memory) | Verified parameter counts, budgets, storage feasibility |
| B | [Appendix B — Glossary](#appendix-b--glossary) | Terms |
| C | [Appendix C — Repository anchors](#appendix-c--repository-anchors) | Code and report locations |
| D | [Approved decision note](NOTE.md) | Approved choices, implementation record, and remaining gates |

---

## 0. Executive decision

**Approved decision: ESP32-S3-first, simulation-first, one board before two, zero boards before the host C parity and verification gates pass.**

| Question | Approved answer |
| :--- | :--- |
| What is the minimum hardware to buy now? | **Nothing yet.** The decisions in [`NOTE.md`](NOTE.md) are approved; buy after the Python prerequisites and host C controller/training parity gate pass. |
| What is the minimum physical set for the paper? | **1× ESP32-S3-DevKitC-1 N8R8** for approved F10-equivalent profiling of the UnifiedRD controller and EdgeMLP training (Edge-IIoTset only; 1 of 3 models). |
| When add a second board? | Only for a 2-client transport/aggregation sanity check, after the host C core, frozen payload serializer, acknowledgment protocol, and golden vectors pass. **2× ESP32-S3** total. |
| What about Raspberry Pi Zero 2 W? | **Borrow one** if already available as a Python parity reference; do not buy one for the minimum plan. If used for F10, report it as Pi measurements and do not relabel them as ESP results. |
| What about Flower? | **Do not use it.** Unused Flower dependency/claims are removed; the physical protocol is a small native TCP binary server on the existing laptop. |
| What about INA219/PPK2? | **Not required.** Current paper claims use simulated TX energy; add power meters only if a separate measured-energy claim is added. |
| What about 10 clients / Jetson / switch / SDR? | **Do not buy.** Excluded from the approved plan; deferred future-work target only (Section 8). |
| What about network emulation on ESP? | **Not on the client.** ESP32-S3 has no Linux `tc`. If shaping is ever needed, shape at the router/gateway ingress or with ingress IFB on the laptop; shaping laptop/server egress affects downlink/acks, not ESP uplink. Otherwise report observed Wi-Fi timing only. |
| What must change in the deck? | Slides 4, 8, 9, and 10 (including Decision #5/ownership) still say Pi Zero 2 W for F10. The approved scope is ESP32-S3 + EdgeMLP-only profiling, so those slides and paper wording must be updated to match. |

**Indicative hardware spend for the minimum plan:** one ESP32-S3-DevKitC-1 N8R8 plus a Micro-USB data cable/5 V supply is roughly **US$10–25**; a second identical board brings the set to roughly **US$20–50**. These are rough purchase ranges, not quotes, and exclude the existing laptop and Wi-Fi AP.

---

## 1. Verified baseline and corrections

### 1.1 Repository and deck checks: audited baseline `2dec8be` and current branch

| Check | Audited baseline (`2dec8be`) | Implemented state on `bi-network-architecture` | Evidence |
| :--- | :--- | :--- | :--- |
| Test suite | **42 passed** | **71 passed** (includes protocol/unified contracts, Gaussian/log-normal CSI, and Pilot v6 preregistration/report logic) | `.venv/bin/python -m pytest -q` |
| Lint | clean | clean | `.venv/bin/ruff check src tests scripts` |
| Types | clean (31 files) | clean (31 files) | `.venv/bin/mypy src` |
| Active FL loop | In-process native PyTorch; not distributed | Same in-process native PyTorch runner; canonical `UnifiedRDController` path | `src/heterocomp/fl/runner.py` |
| Flower usage | `flwr==1.45.0` declared; no runtime use; `fl/client.py` telemetry stub | `flwr` dependency/install logic removed; telemetry stub remains | `fl/client.py`, `pyproject.toml`, `scripts/kaggle_setup.py` |
| Physical profiler | `scripts/profile_sbc.py` imported legacy `JointCompressionController` | Migrated to `UnifiedRDController`; records median/p95 latency, RSS, swap, threads, device label | `scripts/profile_sbc.py` |
| Compression config | `compression.bit_set: [2, 4, 8]`; `unified.sparse_bits: [1, 2, 4, 8]` | `compression.bit_set: [1, 2, 4]`; `unified.sparse_bits: [1, 2, 4]` | `configs/base.yaml` |
| CSI estimation error | Runner used bounded uniform `rate_est_error_frac` only | Pre-registered `gaussian_log_normal` CSI (Gaussian in log-rate, multiplicative log-normal error) plus legacy bounded `uniform`; 200-round Pilot v6 grid harness | `src/heterocomp/systems/radio.py`, `src/heterocomp/config.py`, `configs/base.yaml`, `configs/pilot_v6.yaml`, `scripts/run_pilot_v6.py` |
| Config validator | Required `compression.bit_set == [2, 4, 8]` | Validates non-empty duplicate-free subsets of `[1, 2, 4]` for both menus | `src/heterocomp/config.py` |
| Controller menu | Defaults still included 8-bit paths | Defaults `(1, 2, 4)`; explicit legacy 8-bit baseline fixtures retained separately | `src/heterocomp/compression/unified.py` |
| Budget ledger | Two inconsistent ledgers (net 448-bit reserve vs gross) | Single gross `Budget`; compatibility `compute_max_payload_bits` returns gross budget | `src/heterocomp/systems/budget.py` |
| ESP32 client code | **None** in `src/` or `scripts/`; ESP exists only as simulation config | Unchanged — firmware is a later phase | `configs/base.yaml`, `systems/hardware.py` |
| Wire payload serializer | Only Golomb-Rice index codec and bit counters | Bounded encode/decode for UPDATE/NO_UPDATE/ACCEPT/REJECT, payload, model broadcast, and TCP framing | `src/heterocomp/compression/wire_bits.py`, `src/heterocomp/fl/server.py` |
| Local raw datasets | Absent (`data/` contains only README and `.gitkeep`) | Absent; not committed | `data/` |
| Model parameter counts | UCI-HAR CNN **22,302**; WISDM CNN **24,534**; Edge-IIoT MLP **15,247** | Unchanged (all ≤25k) | computed from `models/` |
| Model FLOPs vs config | Mismatch: old config 0.20/0.20/0.05 vs measured fwd+bwd 17.632/7.245/0.078 | **Resolved:** config now uses measured forward+backward values | `configs/base.yaml`, `models/`, `torch.utils.flop_counter` |
| Indicative PyTorch process RSS | ~545 MB RSS on this x86 host (legacy controller `--dim 1000 --iters 3`) | Legacy measurement retained as caveat only; migrated profiler reports its own host metrics | host measurement, not Pi |

### 1.2 Corrections to the earlier draft

| Earlier statement | Corrected statement |
| :--- | :--- |
| "2× Pi Zero 2 W is the minimum physical testbed." | That is the minimum for a **two-client physical FL loop**, which is not the deck's F10 gate. The minimum for the current paper is **one device profiler**; adding the second board is a sanity check. |
| "Laptop runs Flower server on gRPC `:8080`." | The repo has no Flower runtime and the deck drops Flower claims. Use a **native TCP binary server**; if Flower is ever integrated, it is a separate future change. |
| "INA219 is mandatory on each Pi." | **Not mandatory.** Simulated TX energy is the claim. Power meters are optional and only for a measured-energy claim. |
| "`tc netem` shapes each client's egress." | `tc` requires Linux; it cannot run on ESP32-S3. Use gateway/router ingress shaping or ingress IFB on the laptop; server egress shaping affects downlink, not client uplink. Otherwise report observed Wi-Fi timing. |
| "Wire codec is complete." | Full bounded payload serializer/decoder and ACK/server state are now implemented and tested; the 2-bit Dual-Init arm carries both centroid scales (`scale_a`, `scale_b`) and selected indices. Freeze this format with golden vectors before the C port. |
| "Aggregation is `Σ n_i ĝ_i / Σ n_i`." | `fl/server.py` computes `w_{t+1} = w_t − lr_server · clip_scale · Σ n_i δ̂_i/(Σ n_i + ε)` with global norm clip `C_max=10`; an empty active set keeps `w_t`. |
| "Residual is `clip_99.9(g + e)` and EF is committed on send." | All paths now use `r = Δ + e` with no unconditional pre-clip; quantizers clip/calibrate internally at the configured percentile. EF commits only on an **accepted ACK**; rejection/timeout/no-update decays the old residual (`×0.9`) with **no residual norm cap**. |
| "Edge-IIoT shard is ~34.7 MB/client." | The loader scales to 15 chunks of ~20,000 rows target (10 train chunks for 10 clients): ~**3.7 MB/client** float32 features, not 188,573 rows/client. Verify exact counts on mounted data; microSD is not required by shard size. |
| "The network diagram shows the current architecture." | It shows the **approved target**. It must not imply existing Flower/gRPC or existing two-client runtime. The figures are labelled accordingly. |

### 1.3 What the deck actually commits to

From `docs/meeting_dec16/dec16_team_sync.md` (Slides 4, 7–10):

1. **D3.1 unification (implemented):** promote `UnifiedRDController` to canonical `heterocomp`, one gross `Budget` object, drop legacy duplicate branch and unused `flwr` claims, lock `bit_set`/`sparse_bits` to `[1, 2, 4]` with explicit legacy 8-bit baseline fixtures.
2. **Protocol:** pre-register `200`-round horizon, Gaussian/log-normal CSI error ($\sigma \in \{10\%, 20\%\}$) across backoff $\beta \in \{1.0, 0.90, 0.85\}$, and re-anchor targets.
3. **Pilot v6 kill gate then conditional D3.2:** run the pre-registered 200-round pilot after D3.1; add per-tensor Top-$k$ (D3.2) **only if** UCI-HAR Track B still shows convolution-layer starvation after D3.1. Freeze the algorithm/wire format only after this decision.
4. **5-seed simulation campaign:** seeds $\{13, 29, 47, 71, 101\}$, 3 datasets, Track A + Track B, ablations, dropout stress, Pareto curves with CIs. This is the paper's main evidence and needs **no physical clients**.
5. **F10 physical evidence:** benchmark unified controller + training latency (ms) and peak RSS/memory on a real device. The deck named Pi Zero 2 W; the approved plan uses **one ESP32-S3** for controller + EdgeMLP-only training profiling (1 of 3 datasets) and updates the deck/paper wording accordingly. A borrowed Pi may provide separate Python parity evidence.

The deck does **not** require a distributed two-client FL loop, a 10-node testbed, measured energy, real radio, or Jetson hardware. Those were proposed add-ons in the earlier document.

### 1.4 Resolved repository issue — model FLOPs convention and `configs/base.yaml`

Measured on this host with `torch.utils.flop_counter.FlopCounterMode` (batch 32, multiply-add counted as 2 FLOPs; forward-only and forward+backward including the training loss backward):

| Model | Params | Forward MFLOP/sample | Forward+backward MFLOP/sample | Approved `base.yaml` value |
| :--- | --: | --: | --: | --: |
| UCI-HAR `CNN1DTwoBlock` | 22,302 | 5.937 | 17.632 | **17.632** |
| WISDM `CNN1DTwoBlock` | 24,534 | 2.586 | 7.245 | **7.245** |
| Edge-IIoT `EdgeIIoTMLP` | 15,247 | 0.030 | 0.078 | **0.078** |

**Decision recorded:** The team approved the measured **forward+backward** convention (Decision 1 in [`NOTE.md`](NOTE.md)); `configs/base.yaml` now stores `17.632 / 7.245 / 0.078` and the schema/config hash flows through `protocol_sha256`. Rerun affected simulations and targets before treating prior Tier 1 outputs as final.

`runner.py` computes compute time as `S × batch_size × flops_per_sample / effective_flops` with no separate backward multiplier because the configured value already includes forward+backward work. Consequences under the approved values:

- **Tier 1 ESP32-S3 (50 MFLOP/s, 0.5 W, $E_{\max}=3$ J):** UCI-HAR ≈ **169 s/round** and ≈ **84.6 J** compute energy; WISDM ≈ **69.6 s/round** and ≈ **34.8 J**. Every Tier 1 CNN client is energy-infeasible before transmission (`energy_exceeded`/no-update). Even forward-only would still exceed the energy cap.
- **Tier 2 Pi Zero 2 W (1.5 GFLOP/s, 1.2 W, $E_{\max}=8$ J):** UCI-HAR ≈ 5.6 s/≈ 6.8 J compute energy; WISDM ≈ 2.3 s/≈ 2.8 J.
- **Edge-IIoT MLP:** ≈ 0.75 s/≈ 0.38 J on Tier 1 at forward+backward FLOPs; it remains feasible and is the approved on-device training target.

Supporting implications: Tier 1 CNN feasibility and related paper claims must be revisited under the approved convention; EdgeMLP profiling is partial coverage (1 of 3 datasets), not a substitute for CNN measurements.

---

## 2. Claim-to-evidence map

| Claim | Evidence needed | Where it is produced | Hardware needed |
| :--- | :--- | :--- | :--- |
| Compressed updates beat baselines on bytes/accuracy | 5-seed simulation Pareto curves, `bytes_to_target`, CIs | In-process runner on Kaggle/CPU | **None** |
| Method works under Gaussian CSI error and fading deadlines | 200-round pre-registered Pilot v6, then 5-seed campaign | Pre-registered `configs/pilot_v6.yaml` + `scripts/run_pilot_v6.py`; **empirical gate blocked locally by absent raw datasets** | **None** |
| Controller is feasible on target hardware | p50/p95 controller ms, peak memory/RSS | Updated profiler on real device | **1× ESP32-S3** (approved) or 1× borrowed Pi Zero 2 W |
| On-device local training is feasible for a target model | Per-step forward/backward + SGD latency, memory high-water mark | C profiler on real device | **1× ESP32-S3** after C training port; **EdgeMLP only (1 of 3 datasets)** is the minimum target |
| Full training coverage across UCI-HAR/WISDM/Edge-IIoTset models on ESP | C CNN forward/backward + stats/pooling parity and profiling | C profiler on real device | **Not in minimum plan**; requires porting CNN training and team scope decision |
| Two-client upload/aggregate/broadcast works end to end | One round completes with correct wire decode/ack and aggregation | Laptop server + 2 clients | **2× ESP32-S3** (optional sanity check after serializer/server parity) |
| Heterogeneous 3-tier behavior | Per-tier latency/energy/no-update | 10-node physical set or simulation | **Deferred**; requires full C training + wire client |
| Real radio/NB-IoT behavior | RF traces or SDR measurements | None in current plan | **Deferred / separate paper** |
| Measured energy | Power meter traces per client-round | INA219/PPK2 | **Not a current claim** |

**Rules:** never use ESP measurements to support a sentence that says "measured on Raspberry Pi Zero 2 W"; never present simulated Tier 1 numbers as ESP hardware measurements; always state that EdgeMLP-only profiling is partial coverage (1 of 3 datasets), not full-model coverage across all three.

---

## 3. Approved network architecture

### 3.1 Topology

![Minimum resource testbed network](fig_min_testbed_network.png)

**Minimum physical topology (approved ESP32-S3-first plan):**

- **Client #1:** ESP32-S3-DevKitC-1 N8R8 at `192.168.50.31`, C firmware, USB 5 V power, 2.4 GHz Wi-Fi. This one board is sufficient for approved F10-equivalent profiling of the UnifiedRD controller + EdgeMLP training **only** (1 of 3 datasets; partial coverage must be stated).
- **Client #2 (optional):** identical board at `192.168.50.32`, dashed/secondary. Add only for two-client transport sanity after the full serializer/ack server path passes host tests.
- **Access point:** the existing Wi-Fi router/AP at `192.168.50.1`, isolated from the internet, **2.4 GHz** band (ESP32-S3 is 2.4 GHz only).
- **Server:** existing x86_64 laptop at `192.168.50.10`, running the native Python aggregation server, validation, and telemetry logger over a small bounded binary TCP protocol (port `9000/tcp`).
- **Optional Pi:** one borrowed Raspberry Pi Zero 2 W on the same LAN, used only as a Python parity reference. Not purchased for the minimum plan; reporting Pi results requires separate labels.
- **Not present:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson, 10-node rack, SDR.

### 3.2 Addressing and ports

| Device | Address | Protocol / role |
| :--- | :--- | :--- |
| Laptop server | `192.168.50.10/24` | TCP `9000` binary protocol; SSH for admin/logs |
| AP / router | `192.168.50.1/24` | Isolated LAN, no WAN route, 2.4 GHz for ESP32-S3 |
| ESP32-S3 #1 | `192.168.50.31/24` | Tier 1 C client; approved controller/training profile |
| ESP32-S3 #2 (optional) | `192.168.50.32/24` | Tier 1 C client for two-client sanity only |
| Optional Pi | `192.168.50.21/24` | Python parity reference, if borrowed |
| Onboard flash / PSRAM | internal | ESP32-S3 N8R8; Edge-IIoT loader shard ≈3.7 MB/client at prepared scale (verify on mounted data); microSD not required by shard size |

### 3.3 Protocol requirement (no Flower)

The deck drops unused Flower claims, and Flower gRPC/protobuf is too heavy for an ESP32-S3 client. The physical testbed protocol is therefore a small native binary protocol over TCP:

- **Frames are length-prefixed and versioned**, with explicit `UPDATE`, `NO_UPDATE`, and server `ACK`/round-response message types.
- **Header:** fixed 384-bit (48-byte) header (`>BBHBBBBIHIIII18s`): version, message type (`UPDATE`/`NO_UPDATE`/`ACCEPT`/`REJECT`), round number, client ID, sample count, flags (index mode, guard), arm, `k`, `b`, logical `wire_bits`, scale/metadata fields, and branch-specific index payload (Golomb-Rice bitstream or bitmask) followed by quantized value codes.
- **Byte padding rule:** `wire_bits` is a logical bit count, not necessarily a multiple of 8 (e.g., `NO_UPDATE_WIRE_BITS = 385`; dense 1-bit at `d=22,302` is 22,718 bits). Bytes on the wire are `ceil(wire_bits / 8)` with defined zero padding at the end; `wire_bits` is carried/validated separately.
- **2-bit metadata:** the 2-bit Dual-Init arm needs both centroid/scale values; accounting reserves 384 header + 32 base scale + extra 32 bits for that arm, and the serializer carries both `scale_a`/`scale_b` (`c1`, `c2`) alongside selected indices.
- **Bounds and validation:** the codec enforces a maximum frame length; requires `d` to match the frozen model layout, `1 ≤ k ≤ d` for sparse/valid updates, strictly ascending indices in `[0, d)`, `wire_bits ≤ B_max` and `wire_bits ≤ max_frame_bits`, finite scales/α guard values, valid reason codes, canonical bitmask mode, and correct round/client IDs. Malformed, truncated, padded incorrectly, stale-round, or conflicting-duplicate frames are rejected without mutating residual or model state; an identical retransmission of an already-processed key replays the stored response without re-aggregation.
- **Acceptance/acknowledgment semantics:** after verifying and decoding a client frame, the laptop server replies with a round response indicating `ACCEPT` or `REJECT`/`NO_UPDATE` with a reason code, plus round status. A client commits its EF residual **only after an accepted ACK**; on rejection, timeout/no ACK, or `no_update`, it decays the old residual by `0.9` without a norm cap. `no_update` is an explicit 385-logical-bit (49-byte padded) frame carried with a reason code, not silence; the server logs the reason histogram.
- **Lost-ACK replay and round lifecycle:** `FederatedServerState` keeps a bounded replay cache keyed by `(round_id, client_id)` storing the frame digest and response. An identical retransmission returns the stored response without re-aggregating, including after the round closes; a different frame for the same key is rejected as `DUPLICATE_CLIENT`. `finalize_round()` closes the round and clears pending updates (a repeated finalize is a no-op); new keys for a closed round get `ROUND_CLOSED`; a used or closed round cannot be reopened by `start_round()`. If all ACK retries fail, the client receives no accepted ACK and follows the unified rule by decaying its old residual by `0.9` without a norm cap; any update the server already accepted remains aggregated, and the ACK/transport timeout is logged separately from modeled channel misses. Client retry policy and socket timeouts are P4 work.
- **Downlink:** the server response includes the next global model as flat float32 parameter bytes in a frozen layout. This downlink is **not** part of current `bytes_to_target` accounting (`deadlines.include_downlink: false`; the runner only counts client uplink bytes). Log uplink and downlink separately; do not present uplink-only accounting as total network traffic. Changing the accounting policy requires a separate team decision.

**Implementation status:** the bounded wire serializer/decoder, `ACCEPT`/`REJECT`/`NO_UPDATE` outcomes, stateful server validation/aggregation, bounded replay/round-lifecycle state, model payload codec, and length-prefixed TCP framing helpers are implemented in `compression/wire_bits.py` and `fl/server.py`, with round-trip, replay, lifecycle, and malformed-frame tests. The C encoder/decoder and host Python/C parity remain future work before the optional two-client phase; the frozen format and golden vectors must match before firmware.

**`ProtocolTCPServer` scope:** in `fl/server.py` it is only a minimal blocking length-prefixed framing helper around `FederatedServerState`; it serves one connection at a time and does **not** run rounds, broadcast model weights, handle concurrent clients, or enforce socket timeouts/deadlines. Full server runtime work — round orchestration/finalization, model downlink broadcast loop, concurrent client handling, lost-ACK retry/timeout policy, and socket timeouts — is **P4 work**, not part of the current single-board phase.

### 3.4 Network emulation boundary

`tc netem` is a Linux queuing discipline. It cannot run on an ESP32-S3. For the minimum plan:

- **Do not claim** 100 kbps / 1.5 s emulated radio on ESP by running `tc` on the client.
- **For controller/training profiling (F10):** network emulation is unnecessary. The profiler runs locally on the board; only compute time and memory are measured (`host_*`). Channel and deadline performance stay in simulation (`sim_*`).
- **For the optional two-client FL sanity:** measure actual Wi-Fi upload/ack wall-clock time and label it as observed LAN/Wi-Fi timing, not as emulated `100kbps_tight`.
- **If a shaped physical network is later required:** shape on the router/gateway ingress toward the server, or use Linux ingress shaping (e.g., IFB) on the laptop; do **not** expect server egress shaping to limit ESP uplink (server egress shapes the model downlink and ACKs). This adds hardware/config and is outside the minimum plan.

### 3.5 Isolation and security

- Dedicated SSID/VLAN with no WAN route; change default credentials.
- SSH keys for laptop access; no inbound internet-facing ports.
- Only update/global-model control messages and compressed updates cross the LAN; no raw dataset leaves any client.
- No raw datasets, splits, `runs/`, or checkpoints committed to Git.

---

## 4. Per-round data flow

![ESP-first minimum testbed data flow](fig_min_testbed_dataflow.png)

The figure shows two fully parallel ESP32-S3 client lanes (the second lane is optional) merging at one laptop aggregation server. Steps 1–5 run independently on every client; steps 6–8 happen on the laptop.

| Step | Runs on | What happens | Output / telemetry |
| --: | :--- | :--- | :--- |
| 1 | ESP32-S3 | Read the client-local shard from onboard flash/PSRAM (microSD optional only if future data exceeds internal storage). | Feature batch; never leaves the board |
| 2 | ESP32-S3 | Local training: $S=15$ SGD steps, momentum $0.9$, weight decay $5\times10^{-4}$, batch 32, fresh optimizer per client-round. Returns local displacement $\Delta_i^t = w_t - w_i^{t,S}$. | Local delta $\Delta_i^t$, training wall-clock `host_train_step_ms` |
| 3 | ESP32-S3 | Add residual: $r_i^t = \Delta_i^t + e_i^{t-1}$. No unconditional pre-quantization clip; quantizers clip/calibrate internally at the configured 99.9 percentile (4-bit clipping; 8-bit only in explicit legacy baseline fixtures; 2-bit centroid initialization). | Residual-augmented vector |
| 4 | ESP32-S3 | C `UnifiedRDController` selects a dense 1b/2b arm or sparse $\{1b,2b,4b\}$ arm (across ratio grid and budget-capped $k_{\mathrm{cap}}(b)$) minimizing empirical distortion + rate cost under the single gross `Budget` with $\delta_{\min}=0.05$; D3.2 only if Pilot v6 triggers it. | $(k_i^t,b_i^t)$, arm, `wire_bits ≤ B_max`, controller time |
| 5 | ESP32-S3 | Quantize, pack Golomb-Rice indices or bitmask, optional $\alpha$ guard; send `UPDATE` or `NO_UPDATE` frame over Wi-Fi TCP. **Wait for server ACK** before committing local EF residual. | `payload_i`; EF commit on accepted ACK, otherwise `0.9` residual decay without norm cap; `no_update` with reason |
| 6 | Laptop | Decode each frame with matching Python codec; verify header, bounds, round, `wire_bits`, indices/values; mark active set and send ACK/reject. | Decoded update vectors; accepted active set; ACK/reason |
| 7 | Laptop | Aggregate accepted updates by active sample counts with global norm clip; broadcast/return $w_{t+1}$ and round status to clients. | Next global model; active set; uplink bytes; downlink bytes separately |
| 8 | Laptop | Validation + telemetry logging. | Accuracy / macro-F1, `bytes_to_target`, `not_reached`, `sim_*` and `host_*` |

Core equations (verified against `unified.py`, `runner.py`, `server.py`):

$$
\Delta_i^t = w_t - w_i^{t,S}
$$

$$
r_i^t = \Delta_i^t + e_i^{t-1}
$$

$$
(k_i^t,b_i^t) = \arg\min_{k,b} \;
\frac{\|r_i^t - \hat{\Delta}_i^t\|_2^2}{\|r_i^t\|_2^2 + \varepsilon}
+ \lambda_{\mathrm{rd}} \frac{R_i(k,b)}{32d}
\quad \text{s.t. } R_i(k,b) \le B_{\max,i}^t
$$

- $D_i(k,b) = \|r_i^t - \hat{\Delta}_i^t\|_2^2 / (\|r_i^t\|_2^2 + \varepsilon)$ is the empirical squared distortion between residual $r_i^t$ and dequantized reconstruction $\hat{\Delta}_i^t$, normalized by residual energy as in `unified.py` ($\varepsilon = 10^{-12}$); $R_i(k,b)$ is exact wire bits including fixed header/scale (and 2-bit extra metadata when applicable).
- $\delta_{\min}=0.05$ is checked against $r$ (relative squared error $\le (1-\delta_{\min})\|r\|^2$); if violated, the controller may try an $\alpha$ guard clamped to $[0,1]$ if the guard bits fit.

**Error feedback:** on an accepted update only,

$$
e_i^t = r_i^t - \hat{\Delta}_i^t .
$$

On rejected/timeout/no-update,

$$
e_i^t = \gamma\, e_i^{t-1}, \qquad \gamma = 0.9 .
$$

This is the single unified rule across the canonical `heterocomp`/bake-off paths: **no residual norm cap** on decay after rejection, timeout, or no-update. Accepted ACK is the only event that commits the new error residual.

**Server aggregation (verified in `fl/server.py`):**

$$
\mathrm{agg}_t = \frac{\sum_{i\in\mathcal{A}_t} n_i\,\hat{\Delta}_i^t}{\sum_{i\in\mathcal{A}_t} n_i + \varepsilon},
\qquad
\mathrm{clip\_scale} = \min\!\left(1, \frac{C_{\max}}{\|\mathrm{agg}_t\|_2 + \varepsilon}\right)
$$

$$
w_{t+1} = w_t - \eta_{\mathrm{server}}\,\mathrm{clip\_scale}\,\mathrm{agg}_t .
$$

If $\mathcal{A}_t=\varnothing$, keep $w_{t+1}=w_t$. Current code defaults: $\eta_{\mathrm{server}}=1.0$ (`lr_server`), $C_{\max}=10.0$ (`aggregation.norm_clip_global`), $\varepsilon=10^{-8}$ (`aggregation.denominator_epsilon`).

**Controller arms/menu (implemented D3.1 contract):** the canonical `UnifiedRDController` considers dense `dense_1b`/`dense_2b` arms plus sparse arms over `sparse_bits: [1, 2, 4]`, `sparse_ratios` ($0.02, 0.05, 0.10, 0.25$), and exact budget-capped `k_cap(b)` pairs; `compression.bit_set` and `compression.unified.sparse_bits` are both validated as non-empty duplicate-free subsets of `[1, 2, 4]`. `sp_8b` is not in the default controller menu. Legacy 8-bit baseline fixtures (for example `anycost_rate_map` and `sparse_02_8b_ef`) remain explicit baseline-only test fixtures and are not ported into the controller menu or C default path.

**`no_update` path:** if the estimated channel/budget is infeasible, residual is zero, validation bounds fail, or the contraction check cannot be satisfied, the client emits an explicit `NO_UPDATE` frame with a reason code (`energy_exceeded`, `deadline_exceeded`, `contraction_infeasible`, `zero_residual`). Accounting uses `385` logical bits (384-bit header + 1 reason field; `49` bytes padded) for `no_update`; the residual decays by `0.9` without a norm cap unless a later accepted update replaces it, and the reason histogram is logged. A missed/rejected/ACK-timeout upload follows the same decay rule.

---

## 5. Minimum hardware and BOM

### 5.1 Approved minimum BOM (ESP32-S3-first)

| Item | Qty | Minimum specification | Why |
| :--- | --: | :--- | :--- |
| ESP32-S3-DevKitC-1 N8R8 | **1** | 8 MB PSRAM, 512 KB SRAM, 2.4 GHz Wi-Fi, USB | Approved controller + EdgeMLP (1/3 datasets) profiler; verify board revision |
| Micro-USB data cable + 5 V supply | 1 | Data-capable, stable 5 V; standard DevKitC-1 uses Micro-USB (not USB-C; verify board revision) | Flashing and power |
| Existing x86_64 laptop | 1 (existing) | Linux, 8 GB+ RAM, Wi-Fi/LAN | Developer host, aggregation server, telemetry |
| Existing Wi-Fi AP | 1 (existing) | 2.4 GHz, isolated SSID, no WAN | ESP connectivity |
| **Second ESP32-S3 (optional)** | +1 | Identical board | Only for 2-client transport sanity after host C core + full serializer/ACK/server parity |
| Borrowed Pi Zero 2 W (optional) | at most 1 | 512 MB, microSD, 5 V PSU | Only if already available for Python parity/F10 |
| microSD breakout (optional) | at most 1 | SPI microSD + card | Optional only if future data exceeds internal flash; **not required** for Edge-IIoT loader (~3.7 MB/client) |

**Not in the minimum BOM:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson Orin Nano, 10-node set, SDR, extra power banks.

**Indicative spend:** one board + cable ≈ US$10–25; two boards ≈ US$20–50. Verify local availability and prices; hardware estimates are not research results.

### 5.2 Why ESP32-S3-first, honestly (approved)

The user's real-world constraint is availability and cost, and ESP32-S3 is the paper's Tier 1 device (60% of the simulated mixture). It is the right **primary** device under that constraint, but the engineering cost and scope change are real:

| Criterion | Pi Zero 2 W | ESP32-S3 |
| :--- | :--- | :--- |
| Hardware cost / availability | Higher; availability can fluctuate | Lower, widely available; **preferred** |
| Runs current Python/PyTorch | Yes, with 512 MB memory risk | No |
| Needs C port before hardware evidence | No controller port; update profiler script | **Yes: controller + training + wire codec/ACK** |
| Time to first host-tested profiler | Hours after D3.1 | Days–weeks (host C + golden tests) |
| Directly matches deck F10 wording | **Yes** as currently written (deck names Pi Zero 2 W on Slides 4/8/9/10) | Not yet — team approved this scope; deck/paper wording must be updated |
| Matches Tier 1 claim (60% of paper design) | No (Tier 2) | **Yes** |
| Model coverage in F10-equivalent profile | Could run all PyTorch models if memory/swap allows; verify | **EdgeMLP only (1 of 3 datasets)** unless CNN training is ported |
| Memory constraint | 512 MB total; PyTorch process risk (~545 MB x86 group RSS on legacy d=1000 profile—not a Pi measurement) | 512 KB SRAM + 8 MB PSRAM; model/optimizer state + workspace must be designed carefully; measure high-water |
| Dataset storage | microSD/Linux filesystem | UCI-HAR/WISDM shards fit; Edge-IIoT loader ~20k rows/client ≈3.7 MB float32 fits PSRAM with limited headroom; verify mounted data |

**Approved policy:** ESP32-S3 is the primary physical device. If a Pi Zero 2 W is already available at zero cost, run the updated Python profiler too and report Pi results separately; it is useful cross-validation. Do not buy a Pi if none is available; the deck/paper F10 device and scope wording must be updated to ESP32-S3 + EdgeMLP-only profiling.

### 5.3 Walk-away rule

The team decisions in [`NOTE.md`](NOTE.md) are recorded. Do not order even one board until the Python unification checks, host C controller/training core, and golden-vector parity tests pass. For **one-board profiling**, full TCP payload serializer/server parity is not required; it is required before the optional two-client transport phase. A board that cannot talk to a verified protocol should not be used to claim end-to-end results, and buying six boards to display them is never justified.

---

## 6. Engineering plan before physical realization

![Pre-hardware engineering gates](fig_esp_software_stack.png)

This is the core of the plan. Physical realization is the **last** step, not the first.

### 6.1 Gate 0 — Python unification (D3.1)

Files: `configs/base.yaml`, `src/heterocomp/config.py`, `src/heterocomp/fl/runner.py`, `src/heterocomp/compression/unified.py`, `src/heterocomp/compression/controller.py`, `src/heterocomp/compression/wire_bits.py`, `scripts/profile_sbc.py`, `tests/`.

Approved changes and implementation status on this branch:

1. **Single pipeline (done):** `UnifiedRDController` is the canonical `heterocomp` implementation; `compression/controller.py` delegates to it and `runner.py` uses the same path as the bake-off branch. Regression tests verify runner parity.
2. **Single gross `Budget` object (done):** `systems/budget.py` defines one gross `Budget` ledger (`compute_client_budget`), with header/scale charged once in wire-bit formulas. Compatibility `compute_max_payload_bits` returns the gross total with no 448-bit reserve. Recorded in tests and covered by `protocol_sha256` via config/schema changes. (Audit M1 resolved.)
3. **Locked menu with explicit legacy fixtures (done):** `config.py` validates `compression.bit_set` and `compression.unified.sparse_bits` as non-empty duplicate-free subsets of `[1, 2, 4]`; controller defaults are `(1, 2, 4)`. Baseline-only 8-bit fixtures (e.g., `anycost_rate_map`, `sparse_02_8b_ef`) remain explicit fixtures with comments and tests rather than default controller arms. Do not port legacy 8-bit arms into the C controller path.
4. **Protocol preregistration (done — P0 complete):** `systems/radio.py` implements the pre-registered `gaussian_log_normal` CSI estimation-error model (`log(raw_est / true_rate) ~ N(0, sigma^2)`, i.e. Gaussian in log-rate / multiplicative log-normal error, with a dedicated `csi` RNG stream) and retains the legacy bounded `uniform` model for explicit historical callers whenever `rate_est_error_frac > 0`. `configs/pilot_v6.yaml` and `scripts/run_pilot_v6.py` pre-register the 200-round, validation-only, fixed-seed (`13`) grid over $\sigma \in \{0.10, 0.20\}$ and $\beta \in \{1.0, 0.90, 0.85\}$, frozen zero-miss `fedavg_ref` target anchors, the matched-byte STC kill/reach gate, and conditional D3.2 conv-starvation statistics. CSI changes flow through `protocol_sha256`; the empirical **P0.5** Pilot v6 run remains blocked until raw datasets are mounted.
5. **Migrated `profile_sbc.py` (done):** uses `UnifiedRDController`, exposes controller/dimension/budget/warm-up/iteration/thread/device options, enforces at least 50 measured iterations, and reports median/p95 latency, peak/current RSS, swap, torch threads, and device identity. Never imports the legacy controller; label x86/Pi/ESP results separately.
6. **Removed unused Flower dependency/claims (done):** `flwr` removed from `pyproject.toml` and `scripts/kaggle_setup.py`; native protocol server path is clear.
7. **Regression gate (expanded and passing):** 71 tests pass, ruff clean, mypy clean. Added tests cover gross budget and capped-baseline gross-budget caps (UCI-HAR/WISDM/Edge dimensions, tiny/boundary budgets), wire update/no-update/ACK/REJECT round-trips, malformed/padding/bounds rejection, server state/duplicate/lost-ACK replay/closed-round/finalize-idempotence/start-round/stale/dimension/no-update/aggregation, residual commit/decay/no-cap, model payload/TCP framing, runner path parity and sent-update budget fit, downlink accounting, plotting menu columns, profiler schema/CLI floor, protocol-hash sensitivity, Gaussian/log-normal CSI distribution + tail-overestimation/miss honesty, split-stream CRN isolation, backward-compatible uniform CSI, config validation, conv-vs-FC selection telemetry, and synthetic-fixture Pilot v6 anchor/run/report/gate logic.

#### 6.1.1 Pre-registered Pilot v6 gate and conditional D3.2 (before freezing C)

Per the deck's Slide 9 order:

**Pre-registration status (P0 complete):** `configs/pilot_v6.yaml` and `scripts/run_pilot_v6.py` fix the 200-round, validation-only (`skip_test_eval=True`), single-seed (`13`) grid: 2 tracks × 3 datasets × 3 methods × 6 CSI cells = 108 runs, with $\sigma \in \{0.10, 0.20\}$ and $\beta \in \{1.0, 0.90, 0.85\}$ under `gaussian_log_normal` CSI. Targets are frozen before method runs from zero-miss `fedavg_ref` tail windows (`floor((a_ref - 0.01) * 1000) / 1000` for accuracy datasets; `round(a_ref - 0.02, 4)` for Edge-IIoTset). The report schema records frozen anchors, kill/reach at matched bytes versus `stc_capped_gr`, misses and raw/post-backoff CSI overestimation rates (Gaussian CSI is unbounded, so misses remain possible), and conditional D3.2 conv-starvation pooled statistics (`conv_selection_ratio`, `sparse_zero_conv_update_rate`). Missing datasets/anchors/runs produce an explicit blocked/incomplete report and clean exit; no partial anchors are frozen and no results are fabricated.

1. **Next stage (P0.5):** after D3.1 unification/menu/CSI fixes, run the pre-registered 200-round **Pilot v6** on the fixed seed protocol (Gaussian/log-normal CSI; no target chasing). This is currently **blocked locally** because raw UCI-HAR, WISDM, and Edge-IIoTset datasets are absent; run it on mounted data/Kaggle before claiming the empirical gate.
2. Evaluate the kill/reach gate (candidate `heterocomp` versus `stc_capped_gr` at matched bytes, requiring strict dataset majority on ≥2 of 3 datasets). **Only if** UCI-HAR Track B still shows convolution-layer starvation under `sparse_bits: [1, 2, 4]` at 200 rounds, implement conditional **D3.2** per-tensor Top-$k$; otherwise skip D3.2.
3. Record the decision and freeze the final algorithm plus wire format only after this gate. If D3.2 is triggered, its metadata/format requirements must be included before golden vectors and the C wire serializer are frozen.
4. The FLOPs/config discrepancy in §1.4 is resolved and flows through `protocol_sha256`; rerun pilot targets/evidence under the approved convention.

### 6.2 Compression engineering

#### 6.2.1 Freeze the Python source of truth first

After the D3.1/Pilot v6/D3.2 decision, freeze the exact semantics from `UnifiedRDController`: dense 1/2-bit and sparse `{1,2,4}` arms, ratio grid, `k_cap(b)` budget fallback, clipping/calibration percentile behavior, $\delta_{\min}=0.05$, staleness decay, accepted-vs-rejected EF updates, `no_update` reasons, and rejection/ACK rules. Generate golden vectors from that frozen source; the C port must implement exactly this frozen behavior, not an independently redesigned compressor.

#### 6.2.2 C core API and workspace design

Target portable C11 module (kept in repo, built on host x86 first, then cross-compiled with ESP-IDF):

- `wire_bits_*`: exact bit-count functions (header 384, scale 32, optional guard 32, Golomb-Rice or bitmask crossover, $k \cdot b$ value bits, extra 32 bits for 2-bit Dual-Init metadata where applicable).
- `heterocomp_controller_update(state, grad_delta, residual, d, budget_bits, params, output, workspace)`: returns arm, $k$, $b$, `wire_bits`, scale/metadata, quantized update, next residual, reason code; dense and sparse candidates must match the frozen menu.
- `heterocomp_encode_payload(...)` / `heterocomp_decode_payload(...)`: exact bounded binary packet including all scale/centroid fields, logical bit count, byte padding, and round/status/reason fields; Python decoder mirrors it.
- All hot-path buffers preallocated; no `malloc` inside a round.
- Float32 compute plan; integer32/uint32 for indices and bit counts; deterministic reduction order; compile with `-fno-fast-math -ffp-contract=off` (or equivalent).
- Index width: model dimensions are below 65,536 (max verified 24,534), so `uint16_t` indices are sufficient; this reduces workspace versus 32-bit indices.
- Workspace planning must include **model state** (weights, momentum, gradients, activations) as well as controller vectors; at $d=24{,}534$ one float32 vector is ~98 KB, and params+momentum+gradient alone are ~294 KB. PSRAM is mandatory for full training + controller on N8R8; measure actual high-water mark.

#### 6.2.3 Wire serializer and protocol contract (implemented; freeze before C port)

The bounded protocol is now implemented in `compression/wire_bits.py` and `fl/server.py` with regression tests. Before freezing the C format, keep these properties fixed:

1. **Metadata:** `CompressionResult` now carries `scale_b` and `selected_indices`; the serializer carries all reconstruction metadata, including both 2-bit Dual-Init centroids (`scale_a`/`scale_b`, `c1`/`c2`).
2. **Header layout:** fixed 384-bit (48-byte) header, `PROTOCOL_VERSION = 1`: version, message type (`UPDATE`/`NO_UPDATE`/`ACCEPT`/`REJECT`), round, client ID, sample count, arm, `k`, `b`, flags (index mode, guard), logical `wire_bits`, scale fields, and reserved bytes.
3. **Value code mapping:** $b=1$ scaled sign, $b=2$ two-centroid sign/level codes, $b=4$ mid-tread integer codes with clipping/calibration at the configured 99.9 percentile, plus optional $\alpha$ guard values.
4. **Padding rule:** transmitted bytes = `ceil(wire_bits / 8)` with validated zero padding; `wire_bits` remains the logical count (e.g., 385-bit `no_update` → 49 bytes, 22,718-bit dense 1-bit → 2,840 bytes). `decode_payload` rejects nonzero padding.
5. **Bounds/validation:** frame length, `d`, `k`, ascending indices, finite scales/guard values, canonical bitmask mode, reason codes, duplicate/stale/dimension/wire-bit errors, and wrong message types are rejected without mutating model/residual state. `UPDATE` requires `sample_count >= 1`.
6. **Python codec tests:** round-trips verify dequantized reconstruction, exact `wire_bits` vs padded byte length, dense/sparse payloads, 2-bit metadata, model broadcast codec, and rejection of malformed/oversized/padded frames.
7. **Freeze before C:** keep the version tag and share it between C encoder/decoder and Python server; log protocol version and protocol hash. Do not redesign the format independently in C.

#### 6.2.4 Golden-vector parity tests

Generate a small fixed suite (not raw datasets):

- several $d$ values including 15,247, 22,302, 24,534;
- budgets covering dense fit, sparse fit, deep fade, zero residual, infeasible budget, and malformed/oversize boundaries;
- outputs: `valid_update`, `arm_name`, `k`, `b`, `wire_bits`, scale(s) including both 2-bit centroids, alpha guard flag/value, quantized vector (bit-exact codes; float tolerance for dequantized values), next residual, reason/ACK code;
- deterministic weight/delta fixtures from the Python reference;
- explicit near-tie and reduction-order cases.

Parity caveats to freeze before C: Python currently uses float64 in some accumulations (e.g., `unified.py:289` casts `desc_vals_sq` to `np.float64`), mixed scalar math, and first-wins tie-breaking on equal `rd_cost`/`wire_bits` (`unified.py:250`; dense arms before sparse, sorted by $k$ then $b$). C host tests must document deterministic reduction order, float semantics, tie-breaking, and declared tolerance; do not hide mismatch by loosening tolerance after seeing results.

### 6.3 Model training engineering

#### 6.3.1 Models and layout

Verified parameter counts:

| Dataset | Model | Parameters | C training priority |
| :--- | :--- | --: | :--- |
| Edge-IIoTset | MLP 46 → 128 → 64 → 15 | **15,247** | **First** — linear + ReLU + cross-entropy; simplest to port; **only 1 of 3 datasets covered unless CNN port added** |
| UCI-HAR | 2-block 1D CNN, 1 channel, 6 classes | **22,302** | Second (requires Conv1d, GroupNorm, MaxPool, adaptive pooling backward, plus `ch_std`, `ch_peak`, and `ch_mean` statistics) |
| WISDM-W | 2-block 1D CNN, 8 channels, 18 classes, no mean stat | **24,534** | Second/after UCI-HAR (same kernels + `ch_std`/`ch_peak` statistics) |

The model forward computes `ch_std` and `ch_peak` from each input channel, adds `x.mean` only when `include_mean_stat` is true (UCI-HAR), applies AdaptiveAvgPool/AdaptiveMaxPool over GroupNorm features, and concatenates them for the classifier. Any C CNN port must implement those forward statistics and their backward gradients exactly.

**TFLite Micro note:** TFLite Micro is an **inference-only** runtime. It can be discussed only as optional inference tooling, not as a training client or substitute for the required ESP32-S3 C training path.

Freeze a **parameter layout manifest** generated from the Python model: ordered parameter names, shapes, and flat offsets. C uses that exact flat order for weights, momentum buffers, residual vectors, and gradients. Never infer layout independently in C.

#### 6.3.2 Training semantics to match

- Local copy of global model; $S=15$ SGD steps; batch 32; momentum $0.9$; weight decay $5\times10^{-4}$; dataset LR (UCI 0.05, WISDM 0.02, Edge 0.05 from current config).
- Current Python `_local_train_step` creates a **fresh SGD optimizer each client-round**; momentum buffers are reset every round and accumulate only across the 15 local steps. Freeze explicitly whether C mirrors this or changes it; changing it alters trajectories and needs revalidation.
- Returned delta sign is `delta = global_flat − local_flat` (positive descent direction). Server computes `w − lr_server · clip_scale · weighted_delta`; a sign error produces plausible-looking but wrong FL training.
- Sample batch indices must match between Python and C. Porting NumPy's PCG64/shuffle to C is unnecessary: precompute a small per-round batch-index schedule on the laptop/Python side from the run seed and client, and load it into the client (or use an explicitly documented C-friendly RNG for hardware smoke tests). Keep schedules with the run artifacts, not raw data.
- Cross-architecture float32 results will not be bit-identical; compare loss/weights within tolerance and wire codes on identical exported float inputs. Acceptance criteria must be set before running hardware and reported honestly.

#### 6.3.3 ESP32-S3 training path

1. **Port EdgeMLP first.** Implement float32 forward (Linear + ReLU + softmax cross-entropy), backward, SGD+momentum+weight decay, and parameter flattening in C. This covers only the Edge-IIoTset model and is the least risky on-device training proof.
2. **Profile before full CNN.** Run:
   - controller-only profiling on real gradient/delta vectors at $d \in \{22{,}302, 24{,}534\}$ (approved F10-equivalent controller evidence);
   - EdgeMLP local-training profiling on real prepared batches (per-step and per-round latency, heap/PSRAM high-water, stack headroom, binary flash size).
3. **CNN training is a separate port.** Conv1d + GroupNorm + MaxPool + AdaptiveAvg/MaxPool backward plus `ch_std`/`ch_peak`/optional mean statistics for UCI-HAR/WISDM is substantially more code. Do not block the minimum plan on it; if time allows, add it after EdgeMLP passes. Until then, do not claim measured CNN training on ESP and do not label EdgeMLP-only profiling as coverage of all three models.
4. **Use `host_*` log names only for measured ESP values.** Simulated channel/energy/deadline values remain `sim_*` and come from the runner, not from the board.

**Memory alert (verified vectors; estimate not a measurement):** at $d=24{,}534$, one float32 vector is ~98 KB. Model parameters + SGD momentum + gradient buffers alone are ~294 KB (at $d=15{,}247$, ~183 KB); add activations plus controller/residual/quantizer scratch and packet buffers. (The config uses SGD, not Adam, so no Adam moment buffers are counted.) The 512 KB SRAM cannot hold a naive full training + controller workspace; place buffers in PSRAM where appropriate, reuse in place, and measure actual heap/PSRAM/stack high-water on the board before claiming fit.

**Dataset storage reality check (corrected from loader source):**

| Dataset | Shard size indication | ESP32-S3 feasibility |
| :--- | :--- | :--- |
| UCI-HAR Track A | Roughly 7,209 train samples / 21 subjects ≈ 340 samples/client; 561 float32 features ≈ ~0.77 MB/client average (estimate; verify after data prep) | Fits onboard flash/PSRAM with careful layout; CNN training kernel is the harder part |
| WISDM-W Track A | 8 channels × 200 samples × float32 = 6.4 KB/window; total depends on windows/subject | Likely fits PSRAM for a client shard; verify window count and float32 size before claiming |
| Edge-IIoTset Track A | `loaders.py:492-513,747-759`: 15 contiguous chunks scaled per class to a `15 × 20,000 = 300,000`-row target, then permuted 10 train / 2 val / 3 test. Train chunks are ≈20,000 rows/client; × 46 float32 features ≈ **3.68 MB/client** (~3.5 MiB), not 34.7 MB. Verify exact counts when data is mounted. | Fits 8 MB PSRAM with limited headroom for training/controller state; microSD not required by shard size |

Do not silently replace the full shard with a tiny subset and call it the same experiment. If a prepared subset is used for profiling, label it as such; microSD remains optional only if future data exceeds onboard storage.

#### 6.3.4 Pi Zero 2 W path (if borrowed)

Pi needs time, not a C port:

1. `scripts/profile_sbc.py` now uses `UnifiedRDController`; run a lightweight single-client profile without Flower on the borrowed Pi and report Pi measurements separately from ESP or x86 results.
2. Run EdgeMLP first; then UCI-HAR/WISDM CNN if memory permits. Set `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, disable CUDA, avoid loading test/val splits, and log `psutil` peak RSS plus swap.
3. **Memory risk is real but measure it:** a local run of the legacy profiler on this x86 host reported ~545 MB RSS on re-run (535 MB earlier) with `--dim 1000 --iters 3` and no model/training. The Pi Zero 2 W has 512 MB total; that x86 number is not a Pi measurement, and the exact configuration must be reported. Test on the actual board and report OOM/swap honestly. If it cannot fit, that is itself a valid finding; do not silently switch hardware and present it as Pi.
4. Do not install or claim Flower for this profiler; the profile covers local training + controller, matching F10's actual wording. Because no Pi is required for the approved plan, ensure deck/paper wording reflects ESP32-S3 + EdgeMLP-only scope.

### 6.4 Server and logging implementation

- Implemented in `fl/server.py`: length-prefixed TCP framing helpers, `ProtocolTCPServer`, model payload encode/decode, and `FederatedServerState` with bounded frame validation, explicit accept/reject ACK outcomes, bounded replay cache for lost-ACK duplicate retransmissions, closed-round/used-round lifecycle handling, duplicate/stale/dimension/no-update handling, active-sample-weighted aggregation, and residual commit/decay helpers. Accepted updates aggregate with sample counts and global norm clip; empty active sets keep the model.
- **Scope limit:** `ProtocolTCPServer` is only a blocking single-connection framing helper; it does not orchestrate rounds, broadcast model weights, serve concurrent clients, or enforce socket timeouts. Full server runtime (round loop/finalization, model downlink broadcast, concurrent clients, lost-ACK retry/timeout policy, socket deadlines) remains P4 work.
- Log per-client and per-round JSONL with `sim_*` and `host_*` names separate. Include device identity, firmware Git commit, model layout hash, protocol hash, run seed/config hash. Log client uplink bytes and server downlink model bytes separately (`sim_round_downlink_bytes`, `sim_cum_downlink_bytes`, totals) and keep `bytes_to_target` explicitly uplink-only (`bytes_to_target_accounting: uplink_only`, `downlink_included_in_bytes_to_target: false`).
- The approved FLOPs values, menus, and budget/protocol contract are now recorded in [`NOTE.md`](NOTE.md) and covered by `protocol_sha256`; add ablation/test overrides only under `configs/ablations/`. Do not mutate frozen `configs/base.yaml` directly for experiments.

---

## 7. Phased execution

| Phase | Work | Gate to next phase | Hardware spend |
| --: | :--- | :--- | :--- |
| **P0 (complete)** | Team decisions recorded; D3.1 unification implemented: single pipeline + gross `Budget`, menus `[1,2,4]`, FLOPs `17.632/7.245/0.078`, residual parity, migrated `profile_sbc.py`, versioned serializer/ACK/server state; Gaussian/log-normal CSI model, validated config, backward-compatible uniform path, conv-starvation telemetry, pre-registered 200-round Pilot v6 config/runner/report schema, and tests | **All 71 tests + ruff + mypy clean; unified x86 profiler runs; wire/ACK round-trip and bounds tests pass; CSI/config/Pilot v6 checks green (implemented)** | **$0** |
| **P0.5 (next)** | Pre-registered **Pilot v6** 200-round validation-only x86 gate using `configs/pilot_v6.yaml` + `scripts/run_pilot_v6.py`; conditional **D3.2** per-tensor Top-$k$ only if UCI-HAR Track B starvation persists | **Blocked locally: raw UCI-HAR/WISDM/Edge-IIoTset datasets absent.** Run on mounted data/Kaggle: freeze anchors, run 108 validation jobs, record kill/reach decision, decide D3.2, then freeze final algorithm + wire format | **$0** |
| **P1** | Golden vectors + portable C core on x86 + x86 profiler | Bit-exact wire bits/arms/indices/reasons on golden vectors; host tests pass; x86 latency/heap logged; one-board profiling purchase now permitted (not full wire/server parity) | **$0** |
| **P2** | 5-seed simulation campaign (main paper evidence) per deck | Pre-registered protocol + FLOPs/budget decisions finalized; Pareto curves/CIs; no Test access until locked | **$0 compute on Kaggle/CPU** |
| **P3** | ESP-IDF firmware on **1× ESP32-S3**: controller profiler, then EdgeMLP training profile (1 of 3 datasets) | ≥3 repeats; p50/p95 controller/training ms + heap/PSRAM high-water + stack headroom; logs separate from `sim_*`; label partial coverage and no energy claim | **~US$10–25** |
| **P4 (optional)** | Two-client binary FL sanity with **2× ESP32-S3** + laptop server. Server runtime work: round orchestration/finalization, model downlink broadcast loop, concurrent client handling, lost-ACK retry/timeout policy, and socket timeouts. | Requires frozen full serializer/ACK/server parity and P3 board path; one round completes with correct decode/aggregation/ACK; observed Wi-Fi timing logged | **+~US$10–25** |
| **P5** | Finalize 8-page manuscript; update deck/paper F10 device/scope wording and claims to the approved ESP32-S3 + EdgeMLP-only scope | Claims match evidence; acceptance gates in Section 9 pass; no unresolved FLOPs/config mismatch | **$0** |
| **Deferred** | 10-client heterogeneous set, Jetson, measured energy, SDR/real radio | Separate scope/funding and full C training port | Do not buy |

**Why this order:** the approved FLOPs/config convention and D3.1/Pilot v6/D3.2 gate determine whether the C port and simulation results are chasing a moving target. D3.1/unified profiler/serializer/ACK work and the Gaussian/log-normal CSI + Pilot v6 preregistration harness are landed on this branch (**P0 complete**); the next stage is the empirical **P0.5 Pilot v6** gate, currently blocked by absent raw datasets. P1's host core and golden tests gate the cheap one-board profiling purchase; the full serializer/ACK/server parity is required only for the optional P4 transport sanity and must not block the single-board F10-equivalent profile. P2 is the paper's main evidence and must not depend on hardware availability.

---

## 8. Deferred heterogeneous 10-client target

![Deferred heterogeneous 10-client testbed](fig_hetero10_testbed.png)

The 10-client figure is retained only as a **future-work target**, not as a purchase list. It shows the deferred native-server target, with no Flower runtime, no mandatory power meters, and shaping (if ever needed) only on the gateway/laptop ingress side.

- **Mixture:** 6× ESP32-S3 (60%) + 3× Pi Zero 2 W (30%) + 1× Jetson Orin Nano 8 GB (10%), matching `configs/base.yaml`.
- **Why 10:** smallest integer set that exactly realizes 60/30/10; gives all three tiers.
- **What it would require:** a complete C training + wire/ACK client for ESP32-S3 (or a full C training port; **TFLite Micro is inference-only and is not a training substitute**), Pi/Jetson Python clients, a native server, per-tier storage/power/cooling, and a reason to claim heterogeneity that simulation cannot provide.
- **What it would still not prove:** convergence (use 35/100-client simulation), real NB-IoT/LTE-M/HaLow radio behavior, or statistical significance without seeds/repeats.
- **Cost indication:** roughly US$650–1,000 excluding the laptop/AP, before engineering time; exact prices vary. Excluded from the approved current resource envelope.
- **Caveat:** without the ESP C port, the ESP tier remains simulated. Do not buy six boards to display them.

---

## 9. Measurement and logging protocol

### 9.1 Metrics

| Metric | Definition | Prefix / source |
| :--- | :--- | :--- |
| Controller latency | Wall-clock around `UnifiedRDController` call; p50/p95 over ≥50 iterations after warm-up | `host_controller_time_ms` (device timer) |
| Training latency | Wall-clock per local SGD step and per round; p50/p95 | `host_train_step_ms`, `host_round_compute_ms` |
| Memory (Pi) | Peak RSS + swap | `host_peak_rss_mb`, `host_swap_mb` |
| Memory (ESP) | Heap/PSRAM high-water mark, stack headroom, static flash/BSS size | `host_peak_heap_bytes`, `host_peak_psram_bytes`, `host_stack_headroom_bytes` |
| Upload time | Observed wall-clock; do not call it emulated rate | `host_tx_time_obs_s` |
| Upload/downlink bytes | Log separately; `bytes_to_target` uses client uplink wire bytes only (`deadlines.include_downlink: false`) | `host_tx_bytes_uplink`, `host_tx_bytes_downlink`; `sim_round_bytes`, `sim_round_downlink_bytes`, `sim_cum_downlink_bytes`, `total_sim_downlink_bytes` |
| Simulated transmit time / energy / miss | Link/energy/deadline model in runner | `sim_tx_time_s`, `sim_energy_j`, `sim_deadline_miss` |
| Accuracy / macro-F1 | Validation metric; Test only after lock | Server validation |
| `bytes_to_target` | Cumulative **uplink** client wire bytes until target reached; downlink model broadcast excluded and logged separately (`bytes_to_target_accounting: uplink_only`) | Wire accounting |
| `not_reached` | Right-censored outcome at horizon | Evaluation |
| `no_update` rate | Fraction of client-rounds with no accepted update; reason histogram; ACK/reject counts | Client/server logs |
| Active set | Clients contributing accepted updates per round | Server log |

### 9.2 Seeds, repeats, censoring

- Simulation seeds: `[13, 29, 47, 71, 101]` from `configs/base.yaml`.
- Hardware profiling: at least **3 independent repeats** per configuration; report all repeats and median/p95, not one lucky run.
- If a target is not reached by the horizon, record `not_reached`; do not impute a round, drop the seed, or relabel.
- A `no_update` is a valid outcome and must be counted with its reason code. Rejected/malformed frames and missing ACKs are logged separately from modeled channel misses.
- Do not report `0.00%` simulated misses as robustness when a bounded CSI/noise construction makes zero misses tautological; use the pre-registered unbounded Gaussian/log-normal CSI regime in Pilot v6 and report both misses and overestimation rates honestly.
- Keep configuration hashes (`protocol_sha256`, `run_config_sha256`) with every logged result.
- The FLOPs/config convention is resolved (§1.4, approved forward+backward values); rerun affected simulations and do not mix old (0.20/0.20/0.05) and new assumptions in one comparison.

### 9.3 Logging layout

```text
docs/network_arch/                    # committed diagrams + this document + NOTE.md
tests/golden/                         # small frozen parity vectors (not raw data)
runs/                                 # untracked; never commit
  host/<run_id>/
    host_rounds.jsonl
    host_device.json
    config_resolved.yaml
  sim/<run_id>/
    sim_rounds.jsonl
    sim_summary.json
```

### 9.4 What not to claim

- Do not claim convergence from 1, 2, or 10 physical clients; use the 35/100-client simulation with 5 seeds.
- Do not claim measured ESP32-S3 results before the C controller/training path runs on the board.
- Do not report x86 `profile_sbc.py` numbers as Pi or ESP numbers.
- Do not mix `sim_*` and `host_*`; do not substitute simulated energy for measured energy.
- Do not claim `tc netem` radio realism or run-on-ESP shaping.
- Do not claim Pi Zero 2 W training from an ESP measurement, or vice versa.
- Do not call EdgeMLP-only ESP profiling "F10-equivalent" across all three models unless the scope is explicitly stated as partial (approved: 1 of 3 datasets); do not present uplink-only `bytes_to_target` as total network traffic without stating the downlink exclusion.

---

## 10. Risks and mitigations

| Risk | Why it matters | Mitigation |
| :--- | :--- | :--- |
| **Model FLOPs/config mismatch (resolved convention)** | Approved forward+backward values `17.632/7.245/0.078` MFLOP/sample make Tier 1 CNN clients energy-infeasible; older simulations using 0.20/0.20/0.05 must not be mixed with new evidence | Config updated and `protocol_sha256` changed; rerun affected simulations/targets under the approved convention and reinterpret Tier 1 CNN feasibility claims (`NOTE.md` #1) |
| **Deck/paper still say Pi Zero 2 W F10; approved plan uses ESP32-S3 + EdgeMLP only** | Reviewer/advisor sees device/scope mismatch; Pi appears on Slides 4, 8, 9, 10 and Slide 10 Decision #5/ownership; scope is partial (1 of 3 datasets) | Update all deck/paper references to approved ESP32-S3 + explicit 1-of-3 model scope before submission; borrow a Pi only for separately labelled Python parity logs |
| **C port consumes the schedule** | D3.1, Pilot v6, 5-seed campaign, and writing are higher-value paper work | Gate: host C core + golden tests before hardware; port EdgeMLP/controller first; CNN training optional |
| **Wire format / 2-bit metadata / ACK semantics** | Python codec/server now implemented and tested; encoder in C could still disagree; residual must commit only on accepted ACK; malformed frames must not parse unsafely | Keep the frozen bounded serializer/decoder, both centroid fields, padding rule, ACK/reject rules, validation bounds; add Python/C round-trip and golden tests before firmware |
| **Floating-point/determinism parity drift** | Python uses float64 accumulations and first-wins tie-breaks; same algorithm may choose different arms on x86 vs ESP | Freeze reduction order, float semantics, tie-breaking, and tolerances before C; golden vectors include near-ties; compile with deterministic flags |
| **Gating order / moving target** | D3.2 can alter controller/wire format after C port if not sequenced; premature serializer gate delays cheap profiling | Follow D3.1 → Pilot v6 → conditional D3.2 → freeze wire/C → 5-seed; separate one-board profiling purchase from two-client serializer/server gate |
| **ESP memory/PSRAM bandwidth** | Naive workspace exceeds 512 KB SRAM; params+momentum+gradient ~294 KB at d=24,534 plus activations/controller scratch | In-place buffers, `uint16` indices, preallocated workspace, PSRAM placement, measure heap/PSRAM high-water and stack on board |
| **Pi Zero 2 W OOM/swap** | PyTorch process can exceed 512 MB (indicative ~545 MB x86 legacy d=1000 run; not Pi/training measurement) | If used, test on real Pi with RSS/swap logs; EdgeMLP first; report OOM honestly with exact command/config |
| **Edge-IIoT storage/workspace** | Loader shard is ~3.7 MB/client, not 34.7 MB; it fits 8 MB PSRAM only with limited headroom for training/controller state; exact counts depend on mounted data | Verify row count/features on mounted data offline; keep raw data/splits out of Git; budget PSRAM, measure high-water; microSD not required by shard size |
| **Dataset absence in repo** | No local raw data; physical experiments need prepared shards; **P0.5 Pilot v6 empirical gate is blocked until UCI-HAR, WISDM, and Edge-IIoTset are mounted** | Prepare local shards offline (or attach on Kaggle); never commit raw data/splits; `scripts/run_pilot_v6.py` skips missing datasets cleanly or exits blocked without freezing partial anchors or fabricating numbers |
| **Downlink accounting mismatch** | Server broadcasts full float32 model (~89–98 KB/round at d≈22–25k), much larger than compressed uplink; approved `bytes_to_target` excludes it | State uplink-only accounting everywhere; separate downlink fields are now logged; changing the metric requires a separate team decision |
| **Noise/horizon target integrity** | Audit C3/C4/M5: targets moved after failures; bounded noise guarantees zero misses | Follow deck D3.1/Pilot v6 pre-registration; Gaussian/log-normal CSI (unbounded, misses reported); frozen zero-miss `fedavg_ref` anchors; frozen protocol hash; 200-round horizon |
| **Measured energy over-scope** | INA219/PPK2 adds hardware and time with no current claim | Keep simulated TX energy only; add meters only for a new pre-registered claim |
| **TFLite Micro misuse** | TFLite Micro is inference-only; cannot demonstrate on-device training | Remove from training-path wording; use C training port; mention only as optional inference tooling if ever needed |

---

## 11. File map and reproducibility

```text
docs/network_arch/
  NETWORK_ARCHITECTURE.md
  NOTE.md
  fig_min_testbed_network.svg/.png
  fig_min_testbed_dataflow.svg/.png
  fig_esp_software_stack.svg/.png
  fig_hetero10_testbed.svg/.png       # deferred target only
```

Regenerate PNGs:

```bash
rsvg-convert -w 1600 docs/network_arch/fig_min_testbed_network.svg \
  -o docs/network_arch/fig_min_testbed_network.png
rsvg-convert -w 1600 docs/network_arch/fig_min_testbed_dataflow.svg \
  -o docs/network_arch/fig_min_testbed_dataflow.png
rsvg-convert -w 1600 docs/network_arch/fig_esp_software_stack.svg \
  -o docs/network_arch/fig_esp_software_stack.png
rsvg-convert -w 1600 docs/network_arch/fig_hetero10_testbed.svg \
  -o docs/network_arch/fig_hetero10_testbed.png
```

Validate diagrams:

```bash
xmllint --noout docs/network_arch/*.svg
```

Run repository checks on the current branch:

```bash
.venv/bin/python -m pytest -q          # 71 passed
.venv/bin/ruff check src tests scripts # clean
.venv/bin/mypy src                     # 31 files clean
xmllint --noout docs/network_arch/*.svg
```

**Status:** This document, its figures, [`NOTE.md`](NOTE.md), and the approved D3.1/protocol/accounting/CSI preregistration configuration and source changes are committed on branch `bi-network-architecture` (not pushed). **P0 is complete; P0.5 Pilot v6 is the next stage and is blocked by absent raw datasets.** No raw dataset, split, `runs/`, checkpoint, or untracked `uv.lock` files are committed. Do not push unless requested.

---

## Appendix A — Models and memory

| Dataset | Model | Params | Verified via | Notes for C port |
| :--- | :--- | --: | :--- | :--- |
| UCI-HAR | `CNN1DTwoBlock`, 1 ch, 6 classes | 22,302 | `build_model("uci_har")` | Conv1d, GroupNorm, MaxPool, AdaptiveAvg/MaxPool, `ch_std`, `ch_peak`, `ch_mean` stats |
| WISDM-W | `CNN1DTwoBlock`, 8 ch, 18 classes, no mean stat | 24,534 | `build_model("wisdm")` | Same kernels + `ch_std`/`ch_peak`, larger channel count |
| Edge-IIoTset | `EdgeIIoTMLP` 46→128→64→15 | 15,247 | `build_model("edge_iiot")` | Linear+ReLU+CE; first C target; only 1 of 3 models unless CNN port added |

**Budget arithmetic (single gross ledger + `budget.py`, `100kbps_tight`; deadline-limited capacity when compute/energy fits the round):**

| Tier | Deadline $T_{\max}$ | Access delay | Example gross $B_{\max}$ (total wire bits) | Approx bytes |
| :--- | --: | --: | --: | --: |
| Tier 1 ESP32-S3 | 1.5 s | 0.05 s | 145,000 | ~17.7 KiB |
| Tier 2 Pi Zero 2 W | 2.0 s | 0.05 s | 195,000 | ~23.8 KiB |
| Tier 3 gateway | 2.0 s | 0.05 s | 195,000 | ~23.8 KiB |

These are illustrative gross capacities at the configured `100kbps_tight` rate with $T_{\mathrm{access}}=0.05$ s, before energy binding: `compute_client_budget` returns one gross `Budget` total, and controllers compare inclusive `wire_bits` (header/scale included once) against it. `compute_max_payload_bits` is a compatibility wrapper returning that same gross total with no 448-bit reserve (audit M1 resolved). Under the approved forward+backward FLOPs, Tier 1 CNN clients fail the energy check before transmission, so the Tier 1 row applies only to models that fit (e.g., Edge-IIoT MLP); Tier 2 UCI-HAR energy also binds more tightly than its deadline. Rayleigh fading makes the actual per-round budget random; dense updates fit the example fixed-rate capacity but are **not guaranteed** every round.

Dense wire bits at $d=22{,}302$ (using `dense_wire_bits` accounting including header/scale and 32-bit extra 2-bit metadata):

- dense 1-bit: $d + 384 + 32 = 22{,}718$ bits
- dense 2-bit: $2d + 384 + 32 + 32 = 45{,}052$ bits (not 45,020)
- dense 4-bit: $4d + 384 + 32 = 89{,}624$ bits

**ESP memory/workspace alert:** at $d=24{,}534$, one float32 vector is ~98 KB. Parameters + SGD momentum + gradient buffers alone are ~294 KB (at $d=15{,}247$, ~183 KB); add activations, controller residual/scratch/quantizer buffers, and packet buffers. A naive full training + controller workspace can exceed 512 KB SRAM; plan PSRAM placement and in-place operations, then measure actual high-water on the board.

## Appendix B — Glossary

| Term | Meaning |
| :--- | :--- |
| `B_max` | Per-client uplink bit budget for the round (after whatever fixed overhead rule D3.1 freezes) |
| `wire_bits` | Logical packed bit count; padded byte length is `ceil(wire_bits/8)` |
| `no_update` | Explicit client frame with no model update and a reason code |
| `ACK` | Server acceptance/rejection + round response; gates client EF commit |
| `sim_*` | Simulated metric from the runner |
| `host_*` | Measured device/server metric |
| `bytes_to_target` | Cumulative uplink wire bytes until validation target reached; downlink excluded in current config |
| `not_reached` | Right-censored outcome at the horizon |
| RD | Rate–distortion |
| GR | Golomb–Rice coding |
| EF | Error feedback |
| SBC | Single-board computer |
| MCU | Microcontroller unit |
| F10 | Hardware profiling gate in the audit/deck |
| D3.1 | Immediate unification + pre-registered validation step |
| Pilot v6 | Pre-registered 200-round validation/kill gate after D3.1 |
| D3.2 | Conditional per-tensor Top-k only if UCI-HAR Track B stratification persists |
| TFLite Micro | Inference-only microcontroller runtime; not an on-device trainer |

## Appendix C — Repository anchors

- `configs/base.yaml` — hardware tiers, tier mixture, deadlines (`include_downlink: false`), locked compression menus (`bit_set: [1,2,4]`, `unified.sparse_bits: [1,2,4]`), approved FLOPs (`17.632/7.245/0.078` MFLOP/sample; see `NOTE.md` #1), pre-registered CSI block (`gaussian_log_normal`).
- `configs/pilot_v6.yaml` / `scripts/run_pilot_v6.py` — pre-registered 200-round validation-only Pilot v6 grid, frozen `fedavg_ref` target anchors, matched-byte kill/reach report, and conditional D3.2 conv-starvation gate; exits blocked cleanly when raw datasets are missing.
- `src/heterocomp/systems/radio.py` — Rayleigh + log-normal shadowing true channel and CSI estimator-error models (`gaussian_log_normal` Gaussian in log-rate / multiplicative log-normal error; legacy bounded `uniform`).
- `tests/test_pilot_v6_and_csi.py` — CSI distribution/miss-honesty/CRN/config tests and synthetic-fixture Pilot v6 anchor/run/report/gate tests.
- `src/heterocomp/config.py` — spec validator; requires non-empty duplicate-free subsets of `[1,2,4]` for `bit_set` and `unified.sparse_bits`.
- `src/heterocomp/types.py` — `HardwareTier`, `SimMetrics`, `HostMetrics`, `NoUpdateReason`.
- `src/heterocomp/systems/hardware.py`, `budget.py` — compute-time and single gross `Budget` equations; compatibility gross wrapper without 448-bit reserve.
- `src/heterocomp/compression/unified.py` — canonical `UnifiedRDController` (dense 1/2-bit + sparse `[1,2,4]` arms), dual centroids (`scale_a`/`scale_b`), selected indices, residual/quantizer behavior, float64 accumulation detail; explicit legacy 8-bit baseline fixtures.
- `src/heterocomp/compression/controller.py` — compatibility shim delegating to `UnifiedRDController`.
- `src/heterocomp/compression/quantizer.py` — 1-bit scaled sign, Dual-Init 2-bit Lloyd-Max, mid-tread 4/8-bit quantization/clipping.
- `src/heterocomp/compression/wire_bits.py` — bounded protocol codec: bit counts (header 384, scale 32, extra 2-bit 32, guard 32), Golomb-Rice/bitmask index codec, encode/decode payload, no-update, ACK/REJECT, validation/padding checks.
- `src/heterocomp/fl/runner.py` — in-process PyTorch FL runner; local delta training, single gross budget, deadline, unified EF/miss handling (0.9 decay, no norm cap), uplink-only `bytes_to_target` plus separate downlink logging.
- `src/heterocomp/fl/server.py` — active-set aggregation `w − clip_scale·lr·agg`, model payload codec, `FederatedServerState` validation/ACK outcomes, residual commit/decay, length-prefixed TCP framing helpers.
- `src/heterocomp/fl/client.py` — telemetry stub (not a Flower runtime).
- `src/heterocomp/data/loaders.py` — Edge-IIoT 15-chunk scaled loader (10 train chunks ≈20k rows each).
- `src/heterocomp/models/cnn1d.py`, `mlp.py` — parameter counts and forward statistics.
- `scripts/profile_sbc.py` — migrated `UnifiedRDController` profiler with median/p95 latency, RSS/swap, thread/device fields and ≥50-iteration default; x86 legacy RSS number retained only as a caveat.
- `docs/meeting_dec16/dec16_team_sync.md` — Dec 16 deck and decisions; Slides 4, 7–10 define gates and Pi wording/ownership.
- `docs/meeting_dec16/audit_brief/AUDIT.md` — independent audit findings (C1–C5, M1–M10).
- `experiments/BAKEOFF_V1_REPORT.md`, `experiments/BAKEOFF_V2_REPORT.md` — validation bake-off evidence.
- `docs/network_arch/NOTE.md` — approved decisions, implementation record, and remaining gates.
