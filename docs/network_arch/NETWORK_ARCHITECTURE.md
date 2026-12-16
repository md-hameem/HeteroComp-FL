# HeteroComp-FL — Network Architecture, Minimum Testbed, and Pre-Hardware Engineering Plan

**Status:** Proposed plan — pending team sign-off (see [`TEAM_SIGNOFF.md`](TEAM_SIGNOFF.md))<br>
**Date:** 16 Dec 2026<br>
**Evidence baseline:** `2dec8be`; initial committed revision on branch `bi-network-architecture` was `d11b76e`; this corrected revision is committed on the same branch.<br>
**Companion figures:** `fig_min_testbed_network.png`, `fig_min_testbed_dataflow.png`, `fig_esp_software_stack.png`, `fig_hetero10_testbed.png` (deferred target)<br>
**Companion decision note:** `TEAM_SIGNOFF.md` (open decisions requiring team approval before code/config changes or hardware purchase)

> **What changed from the previous draft.** The earlier document described a two-Raspberry-Pi physical FL testbed with a Flower server, mandatory INA219 metering, and a 10-client hardware set. Verification against the Dec 16 deck and the code at `2dec8be` showed that:
> 1. The deck's only physical-evidence gate (F10) is **controller + training profiling on a real device**, not a two-client distributed FL loop or a 10-node rack.
> 2. The codebase has **no distributed Flower runtime**, the deck plans to **drop Flower claims**, and `fl/client.py` is a telemetry stub.
> 3. `profile_sbc.py` still profiles the **legacy** controller, while the deck requires `UnifiedRDController`.
> 4. Measured energy is **not a current paper claim**; the deck reframed the energy claim to simulated TX energy. Mandatory INA219/PPK2 hardware was over-scoped.
> 5. `tc netem` cannot run on an ESP32-S3. Network shaping for ESP clients must happen at the gateway/router ingress or with ingress IFB on the laptop, not by running `tc` on the ESP client or shaping server egress.
> 6. The deck's device for F10 is **Pi Zero 2 W** (Slides 4, 8, 9, 10 and Slide 10 Decision #5). Choosing ESP32-S3 as the primary hardware requires team sign-off and corresponding deck/paper updates. Also, the proposed on-device training profile covers **EdgeMLP only (1 of 3 datasets)** unless CNN training is also ported and profiled.
>
> **Further corrections in this revision (audit follow-up):** server aggregation equation, residual/EF acknowledgment semantics, source-confirmed Edge-IIoT shard size, protocol byte padding/bounds, dense+sparse controller arms, FLOPs-vs-config discrepancy, uplink-only byte accounting, and duplicated/missing gates. See `TEAM_SIGNOFF.md` for decisions that require team approval before touching code or `configs/base.yaml`.

---

## Table of Contents

| # | Section | What it answers |
| --: | :--- | :--- |
| 0 | [Executive decision](#0-executive-decision) | What to buy, what not to buy, and the order of work |
| 1 | [Verified baseline and corrections](#1-verified-baseline-and-corrections) | What is actually in the repo and deck at `2dec8be`, plus open FLOPs issue |
| 2 | [Claim-to-evidence map](#2-claim-to-evidence-map) | Which claims need simulation, which need hardware |
| 3 | [Proposed network architecture](#3-proposed-network-architecture) | ESP-first minimal topology, addressing, protocol, emulation limits |
| 4 | [Per-round data flow](#4-per-round-data-flow) | Two ESP client lanes, wire payload, server aggregation, telemetry |
| 5 | [Minimum hardware and BOM](#5-minimum-hardware-and-bom) | 1-board F10 set, optional second board, Pi comparison, costs |
| 6 | [Engineering plan before physical realization](#6-engineering-plan-before-physical-realization) | D3.1 fixes, pre-registered gate, wire format, C core, model training |
| 7 | [Phased execution](#7-phased-execution) | Exact gates from current code to hardware evidence |
| 8 | [Deferred heterogeneous 10-client target](#8-deferred-heterogeneous-10-client-target) | What the 10-node diagram is and why not to buy it now |
| 9 | [Measurement and logging protocol](#9-measurement-and-logging-protocol) | What to measure, repeat count, censoring, `sim_*`/`host_*` |
| 10 | [Risks and mitigations](#10-risks-and-mitigations) | The real failure modes in an ESP-first plan |
| 11 | [File map and reproducibility](#11-file-map-and-reproducibility) | Files, regeneration, checks |
| A | [Appendix A — Models and memory](#appendix-a--models-and-memory) | Verified parameter counts, budgets, storage feasibility |
| B | [Appendix B — Glossary](#appendix-b--glossary) | Terms |
| C | [Appendix C — Repository anchors](#appendix-c--repository-anchors) | Code and report locations |
| D | [Team sign-off note](TEAM_SIGNOFF.md) | Decisions needing approval before code/config changes or purchases |

---

## 0. Executive decision

**Decision proposed: ESP32-S3-first, simulation-first, one board before two, zero boards before the team decisions and software gates pass.**

| Question | Proposed answer |
| :--- | :--- |
| What is the minimum hardware to buy now? | **Nothing yet.** Resolve the decisions in `TEAM_SIGNOFF.md`, starting with the FLOPs/config discrepancy, before using simulation evidence or buying hardware. |
| What is the minimum physical set for the paper? | **1× ESP32-S3-DevKitC-1 N8R8** for proposed F10-equivalent profiling of the UnifiedRD controller and EdgeMLP training (Edge-IIoTset only; 1 of 3 models). This is a proposal; the deck currently names Pi Zero 2 W. |
| When add a second board? | Only for a 2-client transport/aggregation sanity check, after the host C core, frozen payload serializer, acknowledgment protocol, and golden vectors pass. **2× ESP32-S3** total. |
| What about Raspberry Pi Zero 2 W? | **Borrow one** if already available as a Python parity reference; do not buy one for the minimum plan. If used for F10, report it as Pi measurements and do not relabel them as ESP results. |
| What about Flower? | **Do not use it.** The deck drops unused Flower claims; the physical protocol is a small native TCP binary server on the existing laptop. |
| What about INA219/PPK2? | **Not required.** Current paper claims use simulated TX energy; add power meters only if a separate measured-energy claim is added. |
| What about 10 clients / Jetson / switch / SDR? | **Do not buy.** Deferred future-work target; see Section 8. |
| What about network emulation on ESP? | **Not on the client.** ESP32-S3 has no Linux `tc`. If shaping is ever needed, shape at the router/gateway ingress or with ingress IFB on the laptop; shaping laptop/server egress affects downlink/acks, not ESP uplink. Otherwise report observed Wi-Fi timing only. |
| What must change in the deck? | Slides 4, 8, 9, and 10 (including Decision #5/ownership) currently say Pi Zero 2 W for F10. Changing the device and scope to ESP32-S3 + EdgeMLP-only profiling requires **team sign-off**, not an autonomous wording edit. |

**Indicative hardware spend for the minimum plan:** one ESP32-S3-DevKitC-1 N8R8 plus a Micro-USB data cable/5 V supply is roughly **US$10–25**; a second identical board brings the set to roughly **US$20–50**. These are rough purchase ranges, not quotes, and exclude the existing laptop and Wi-Fi AP.

---

## 1. Verified baseline and corrections

### 1.1 Repository and deck checks at `2dec8be`

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Test suite | **42 passed** at the audited baseline | `.venv/bin/python -m pytest -q` |
| Lint | **clean** at the audited baseline | `.venv/bin/ruff check src tests scripts` |
| Types | **clean, 31 files** at the audited baseline | `.venv/bin/mypy src` |
| Active FL loop | In-process native PyTorch; **not distributed** | `src/heterocomp/fl/runner.py` |
| Flower usage | `flwr==1.45.0` declared; no runtime use in `runner.py`; `fl/client.py` is a 29-line telemetry stub | `fl/client.py`, `fl/server.py`, `README.md` |
| Physical profiler | `scripts/profile_sbc.py` imports legacy `JointCompressionController` | `scripts/profile_sbc.py:24,34` |
| Current compression config | `compression.bit_set: [2, 4, 8]`; `compression.unified.sparse_bits: [1, 2, 4, 8]` | `configs/base.yaml` |
| Deck-locked menu | `{sp_1b, sp_2b, sp_4b}`; `sp_8b` drop is **not yet landed** | Deck Slides 4, 7, 9, 10; `AUDIT.md` C3/M4 |
| Config validator gate | `security_spec_v3` requires `compression.bit_set == [2, 4, 8]`; removing the legacy `bit_set` path needs a `config.py` change | `src/heterocomp/config.py:77-79` |
| ESP32 client code | **None** in `src/` or `scripts/`; ESP exists only as simulation config | `configs/base.yaml`, `systems/hardware.py` |
| Wire payload serializer | **No full encode/decode of values + scales + header**; only Golomb-Rice index codec and bit counters exist | `compression/wire_bits.py` |
| Local raw datasets | Absent (`data/` contains only README and `.gitkeep`) | `data/` |
| Model parameter counts | UCI-HAR CNN **22,302**; WISDM CNN **24,534**; Edge-IIoT MLP **15,247** | computed from `models/` |
| Model FLOPs vs config | **Mismatch / open issue** — see §1.4; config assumes 0.20/0.20/0.05 MFLOP/sample while measured forward+backward is 17.63/7.24/0.078 MFLOP/sample | `configs/base.yaml:84-96`, `models/`, `torch.utils.flop_counter` |
| Indicative PyTorch process RSS | **~545 MB RSS** on this x86 host on re-run (535.0 MB in an earlier run); legacy controller, `--dim 1000 --iters 3`, 5 warmups, no model/training | `scripts/profile_sbc.py --dim 1000 --iters 3` (host measurement, not Pi; varies with environment) |

### 1.2 Corrections to the earlier draft

| Earlier statement | Corrected statement |
| :--- | :--- |
| "2× Pi Zero 2 W is the minimum physical testbed." | That is the minimum for a **two-client physical FL loop**, which is not the deck's F10 gate. The minimum for the current paper is **one device profiler**; adding the second board is a sanity check. |
| "Laptop runs Flower server on gRPC `:8080`." | The repo has no Flower runtime and the deck drops Flower claims. Use a **native TCP binary server**; if Flower is ever integrated, it is a separate future change. |
| "INA219 is mandatory on each Pi." | **Not mandatory.** Simulated TX energy is the claim. Power meters are optional and only for a measured-energy claim. |
| "`tc netem` shapes each client's egress." | `tc` requires Linux; it cannot run on ESP32-S3. Use gateway/router ingress shaping or ingress IFB on the laptop; server egress shaping affects downlink, not client uplink. Otherwise report observed Wi-Fi timing. |
| "Wire codec is complete." | Index coding exists; **full payload serialization is missing**, the 2-bit Dual-Init arm has additional scale/centroid fields, and the protocol needs bounded parsing plus acceptance/acknowledgment semantics (Section 6.2.3). Freeze the format before any C port. |
| "Aggregation is `Σ n_i ĝ_i / Σ n_i`." | `fl/server.py` computes `w_{t+1} = w_t − lr_server · clip_scale · Σ n_i δ̂_i/(Σ n_i + ε)` with global norm clip `C_max=10`; an empty active set keeps `w_t`. |
| "Residual is `clip_99.9(g + e)` and EF is committed on send." | The unified path uses `r = Δ + e` with no unconditional pre-clip; quantizers clip/calibrate internally at the configured percentile. EF commits on an **accepted ACK**; rejection/timeout/no-update decays the old residual (`×0.9`). |
| "Edge-IIoT shard is ~34.7 MB/client." | The loader scales to 15 chunks of ~20,000 rows target (10 train chunks for 10 clients): ~**3.7 MB/client** float32 features, not 188,573 rows/client. Verify exact counts on mounted data; microSD is not required by shard size. |
| "The network diagram shows the current architecture." | It shows the **proposed target**. It must not imply existing Flower/gRPC or existing two-client runtime. The figures are labelled accordingly. |

### 1.3 What the deck actually commits to

From `docs/meeting_dec16/dec16_team_sync.md` (Slides 4, 7–10):

1. **D3.1 unification:** promote `UnifiedRDController` to canonical `heterocomp`, one `Budget` object, drop legacy duplicate branch and unused `flwr` claims, lock `sparse_bits: [1, 2, 4]`.
2. **Protocol:** pre-register `200`-round horizon, Gaussian/log-normal CSI error ($\sigma \in \{10\%, 20\%\}$) across backoff $\beta \in \{1.0, 0.90, 0.85\}$, and re-anchor targets.
3. **Pilot v6 kill gate then conditional D3.2:** run the pre-registered 200-round pilot after D3.1; add per-tensor Top-$k$ (D3.2) **only if** UCI-HAR Track B still shows convolution-layer starvation after D3.1. Freeze the algorithm/wire format only after this decision.
4. **5-seed simulation campaign:** seeds $\{13, 29, 47, 71, 101\}$, 3 datasets, Track A + Track B, ablations, dropout stress, Pareto curves with CIs. This is the paper's main evidence and needs **no physical clients**.
5. **F10 physical evidence:** benchmark unified controller + training latency (ms) and peak RSS (MB) on a real Pi Zero 2 W. Slide 10 assigns this to Track 1; Slide 10 Decision #5 assigns a Pi profiling owner. The plan proposes ESP32-S3 + EdgeMLP-only profiling instead, which requires team sign-off.

The deck does **not** require a distributed two-client FL loop, a 10-node testbed, measured energy, real radio, or Jetson hardware. Those were proposed add-ons in the earlier document.

### 1.4 Open repository issue — model FLOPs vs `configs/base.yaml` (requires team sign-off)

This issue is outside `docs/network_arch/`, but it affects the plan's simulator assumptions and must be resolved before simulation evidence is treated as final. No config or model file was changed in this docs revision.

Measured on this host with `torch.utils.flop_counter.FlopCounterMode` (batch 32, multiply-add counted as 2 FLOPs; forward-only and forward+backward including the training loss backward):

| Model | Params | Forward MFLOP/sample | Forward+backward MFLOP/sample | `base.yaml` value |
| :--- | --: | --: | --: | --: |
| UCI-HAR `CNN1DTwoBlock` | 22,302 | 5.937 | 17.632 | 0.20 |
| WISDM `CNN1DTwoBlock` | 24,534 | 2.586 | 7.245 | 0.20 |
| Edge-IIoT `EdgeIIoTMLP` | 15,247 | 0.030 | 0.078 | 0.05 |

`runner.py:299-300,385` computes compute time as `S × batch_size × flops_per_sample / effective_flops` with no backward multiplier. Using the measured forward+backward numbers (and even forward-only for the CNNs):

- **Tier 1 ESP32-S3 (50 MFLOP/s, 0.5 W, $E_{\max}=3$ J):** UCI-HAR ≈ **169 s/round** and ≈ **84.6 J** compute energy; WISDM ≈ **69.6 s/round** and ≈ **34.8 J**. Even forward-only, UCI-HAR ≈ 57 s/≈ 28.4 J and WISDM ≈ 25 s/≈ 12.4 J. Every Tier 1 CNN client would be energy-infeasible before transmission (`energy_exceeded`/no-update).
- **Tier 2 Pi Zero 2 W (1.5 GFLOP/s, 1.2 W, $E_{\max}=8$ J):** UCI-HAR ≈ 5.6 s/≈ 6.8 J compute energy; WISDM ≈ 2.3 s/≈ 2.8 J.
- **Edge-IIoT MLP:** ≈ 0.75 s/≈ 0.38 J on Tier 1 at forward+backward FLOPs (still fits, but differs from the 0.05 config value).

Team decision required: define the FLOPs convention (forward vs forward+backward; FLOPs vs MACs), measure/replace the config values, update the protocol hash/spec, and re-run any affected simulations and targets. If the measured numbers are confirmed as the modeling basis, Tier 1 CNN feasibility and paper claims must be revisited. Details and sign-off boxes are in `TEAM_SIGNOFF.md`.

---

## 2. Claim-to-evidence map

| Claim | Evidence needed | Where it is produced | Hardware needed |
| :--- | :--- | :--- | :--- |
| Compressed updates beat baselines on bytes/accuracy | 5-seed simulation Pareto curves, `bytes_to_target`, CIs | In-process runner on Kaggle/CPU | **None** |
| Method works under Gaussian CSI error and fading deadlines | 200-round pre-registered Pilot v6, then 5-seed campaign | Runner, D3.1 (after FLOPs/config sign-off) | **None** |
| Controller is feasible on target hardware | p50/p95 controller ms, peak memory/RSS | Updated profiler on real device | **1× ESP32-S3** (proposed; deck names Pi Zero 2 W) or 1× borrowed Pi Zero 2 W |
| On-device local training is feasible for a target model | Per-step forward/backward + SGD latency, memory high-water mark | C profiler on real device | **1× ESP32-S3** after C training port; **EdgeMLP only (1 of 3 datasets)** is the minimum target |
| Full training coverage across UCI-HAR/WISDM/Edge-IIoTset models on ESP | C CNN forward/backward + stats/pooling parity and profiling | C profiler on real device | **Not in minimum plan**; requires porting CNN training and team scope decision |
| Two-client upload/aggregate/broadcast works end to end | One round completes with correct wire decode/ack and aggregation | Laptop server + 2 clients | **2× ESP32-S3** (optional sanity check after serializer/server parity) |
| Heterogeneous 3-tier behavior | Per-tier latency/energy/no-update | 10-node physical set or simulation | **Deferred**; requires full C training + wire client |
| Real radio/NB-IoT behavior | RF traces or SDR measurements | None in current plan | **Deferred / separate paper** |
| Measured energy | Power meter traces per client-round | INA219/PPK2 | **Not a current claim** |

**Rules:** never use ESP measurements to support a sentence that says "measured on Raspberry Pi Zero 2 W"; never present simulated Tier 1 numbers as ESP hardware measurements; never present EdgeMLP-only profiling as full-model coverage across all three datasets without team sign-off.

---

## 3. Proposed network architecture

### 3.1 Topology

![Minimum resource testbed network](fig_min_testbed_network.png)

**Minimum physical topology (ESP32-S3-first proposal):**

- **Client #1:** ESP32-S3-DevKitC-1 N8R8 at `192.168.50.31`, C firmware, USB 5 V power, 2.4 GHz Wi-Fi. This one board is sufficient for proposed F10-equivalent profiling of the UnifiedRD controller + EdgeMLP training **only** (1 of 3 datasets; deck/team sign-off required).
- **Client #2 (optional):** identical board at `192.168.50.32`, dashed/secondary. Add only for two-client transport sanity after the full serializer/ack server path passes host tests.
- **Access point:** the existing Wi-Fi router/AP at `192.168.50.1`, isolated from the internet, **2.4 GHz** band (ESP32-S3 is 2.4 GHz only).
- **Server:** existing x86_64 laptop at `192.168.50.10`, running the native Python aggregation server, validation, and telemetry logger over a small bounded binary TCP protocol (proposed port `9000/tcp`).
- **Optional Pi:** one borrowed Raspberry Pi Zero 2 W on the same LAN, used only as a Python parity reference. Not purchased for the minimum plan; reporting Pi results requires separate labels.
- **Not present:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson, 10-node rack, SDR.

### 3.2 Addressing and ports

| Device | Address | Protocol / role |
| :--- | :--- | :--- |
| Laptop server | `192.168.50.10/24` | TCP `9000` binary protocol; SSH for admin/logs |
| AP / router | `192.168.50.1/24` | Isolated LAN, no WAN route, 2.4 GHz for ESP32-S3 |
| ESP32-S3 #1 | `192.168.50.31/24` | Tier 1 C client; proposed controller/training profile |
| ESP32-S3 #2 (optional) | `192.168.50.32/24` | Tier 1 C client for two-client sanity only |
| Optional Pi | `192.168.50.21/24` | Python parity reference, if borrowed |
| Onboard flash / PSRAM | internal | ESP32-S3 N8R8; Edge-IIoT loader shard ≈3.7 MB/client at prepared scale (verify on mounted data); microSD not required by shard size |

### 3.3 Protocol requirement (no Flower)

The deck drops unused Flower claims, and Flower gRPC/protobuf is too heavy for an ESP32-S3 client. The physical testbed protocol is therefore a small native binary protocol over TCP:

- **Frames are length-prefixed and versioned**, with explicit `UPDATE`, `NO_UPDATE`, and server `ACK`/round-response message types.
- **Header:** fixed 384-bit header (48 bytes in current wire accounting): version, message type, round number, client ID, sample count, flags (index mode, guard), arm, `k`, `b`, logical `wire_bits`, scale/metadata fields, and branch-specific index payload (Golomb-Rice bitstream or bitmask) followed by quantized value codes.
- **Byte padding rule:** `wire_bits` is a logical bit count, not necessarily a multiple of 8 (e.g., `NO_UPDATE_WIRE_BITS = 385`; dense 1-bit at `d=22,302` is 22,718 bits). Bytes on the wire are `ceil(wire_bits / 8)` with defined zero padding at the end; `wire_bits` is carried/validated separately.
- **2-bit metadata:** the 2-bit Dual-Init arm needs both centroid/scale values; current accounting reserves 384 header + 32 base scale + extra 32 bits for that arm. The serializer must explicitly carry the packed/defined representation of both values (`c1`, `c2`) rather than only one `scale_a`.
- **Bounds and validation:** freeze a maximum frame length; require `d` to match the frozen model layout, `1 ≤ k ≤ d` for sparse/valid updates, strictly ascending indices in `[0, d)`, `wire_bits ≤ B_max` and `wire_bits ≤ max_frame_bits`, finite scales/α guard values, valid reason codes, and correct round/client IDs. Reject malformed, truncated, duplicate, or stale-round frames without mutating residual or model state.
- **Acceptance/acknowledgment semantics:** after verifying and decoding a client frame, the laptop server replies with a round response indicating `ACCEPT` or `REJECT`/`NO_UPDATE` with a reason code, plus round status. A client commits its EF residual **only after an accepted ACK**; on rejection, timeout/no ACK, or `no_update`, it uses the decayed old residual. `no_update` is an explicit frame with a reason code (385 logical bits in current accounting), not silence; the server logs the reason histogram.
- **Downlink:** the server response includes the next global model as flat float32 parameter bytes in a frozen layout. This downlink is **not** part of current `bytes_to_target` accounting (`deadlines.include_downlink: false`; the runner only counts client uplink bytes). Log uplink and downlink separately; do not present uplink-only accounting as total network traffic. Changing the accounting policy requires team sign-off.

**Before the protocol can exist:** implement the missing full wire serializer/decoder (Section 6.2.3), acknowledgment/validation rules, and server loop. The existing `fl/server.py` aggregation function is reusable; transport is new.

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
| 3 | ESP32-S3 | Add residual: $r_i^t = \Delta_i^t + e_i^{t-1}$. No unconditional pre-quantization clip; quantizers clip/calibrate internally at the configured 99.9 percentile (4/8-bit clipping; 2-bit centroid initialization). | Residual-augmented vector |
| 4 | ESP32-S3 | C `UnifiedRDController` selects a dense 1b/2b arm or sparse $\{1b,2b,4b\}$ arm (across ratio grid and budget-capped $k_{\mathrm{cap}}(b)$) minimizing empirical distortion + rate cost under $B_{\max}$ with $\delta_{\min}=0.05$; depends on D3.1/D3.2 and team budget/FLOPs sign-off. | $(k_i^t,b_i^t)$, arm, `wire_bits ≤ B_max`, controller time |
| 5 | ESP32-S3 | Quantize, pack Golomb-Rice indices or bitmask, optional $\alpha$ guard; send `UPDATE` or `NO_UPDATE` frame over Wi-Fi TCP. **Wait for server ACK** before committing local EF residual. | `payload_i`; EF commit on accepted ACK, otherwise residual decay; `no_update` with reason |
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
(k_i^t,b_i^t) = \arg\min_{k,b} \; D_i(k,b) + \lambda_{\mathrm{rd}} \frac{R_i(k,b)}{32d}
\quad \text{s.t. } R_i(k,b) \le B_{\max,i}^t
$$

- $D_i(k,b)$ is empirical squared distortion between $r_i^t$ and the dequantized reconstruction $\hat{\Delta}_i^t$; $R_i(k,b)$ is exact wire bits including fixed header/scale (and 2-bit extra metadata when applicable).
- $\delta_{\min}=0.05$ is checked against $r$ (relative squared error $\le (1-\delta_{\min})\|r\|^2$); if violated, the controller may try an $\alpha$ guard clamped to $[0,1]$ if the guard bits fit.

**Error feedback:** on an accepted update only,

$$
e_i^t = r_i^t - \hat{\Delta}_i^t .
$$

On rejected/timeout/no-update,

$$
e_i^t = \gamma\, e_i^{t-1}, \qquad \gamma = 0.9 .
$$

The legacy `heterocomp` miss path also applies a residual norm cap, while the unified/bake-off paths currently do not; D3.1 must freeze one unified rule before the C port.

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

**Controller arms/menu:** the current unified controller considers dense `dense_1b`/`dense_2b` arms plus sparse arms over `sparse_ratios` ($0.02, 0.05, 0.10, 0.25$) and exact budget-capped `k_cap(b)` pairs. The planned D3.1 lock is the **sparse** menu `[1, 2, 4]` (dropping `sp_8b` from the controller menu); current defaults still include 8, and legacy `bit_set: [2, 4, 8]` is enforced by `config.py`. Bake-off baseline methods are separate and include other compressors/baseline ladders (e.g., `anycost_rate_map` and `sparse_02_8b_ef` still reference 8-bit paths in code); D3.1 must explicitly decide how those baseline fixtures are handled rather than silently porting an obsolete menu into C.

**`no_update` path:** if the estimated channel/budget is infeasible, residual is zero, validation bounds fail, or the contraction check cannot be satisfied, the client emits an explicit `NO_UPDATE` frame with a reason code (`energy_exceeded`, `deadline_exceeded`, `contraction_infeasible`, `zero_residual`). Current accounting uses `385` logical bits (384-bit header + 1 reason bit; `49` bytes padded) for `no_update`; the residual decays by `0.9` unless a later accepted update replaces it, and the reason histogram is logged. A missed/rejected/ACK-timeout upload follows the same decay rule.

---

## 5. Minimum hardware and BOM

### 5.1 Proposed minimum BOM (ESP32-S3-first)

| Item | Qty | Minimum specification | Why |
| :--- | --: | :--- | :--- |
| ESP32-S3-DevKitC-1 N8R8 | **1** | 8 MB PSRAM, 512 KB SRAM, 2.4 GHz Wi-Fi, USB | Proposed controller + EdgeMLP (1/3 datasets) profiler; verify board revision |
| Micro-USB data cable + 5 V supply | 1 | Data-capable, stable 5 V; standard DevKitC-1 uses Micro-USB (not USB-C; verify board revision) | Flashing and power |
| Existing x86_64 laptop | 1 (existing) | Linux, 8 GB+ RAM, Wi-Fi/LAN | Developer host, aggregation server, telemetry |
| Existing Wi-Fi AP | 1 (existing) | 2.4 GHz, isolated SSID, no WAN | ESP connectivity |
| **Second ESP32-S3 (optional)** | +1 | Identical board | Only for 2-client transport sanity after host C core + full serializer/ACK/server parity |
| Borrowed Pi Zero 2 W (optional) | at most 1 | 512 MB, microSD, 5 V PSU | Only if already available for Python parity/F10 |
| microSD breakout (optional) | at most 1 | SPI microSD + card | Optional only if future data exceeds internal flash; **not required** for Edge-IIoT loader (~3.7 MB/client) |

**Not in the minimum BOM:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson Orin Nano, 10-node set, SDR, extra power banks.

**Indicative spend:** one board + cable ≈ US$10–25; two boards ≈ US$20–50. Verify local availability and prices; hardware estimates are not research results.

### 5.2 Why ESP32-S3-first, honestly

The user's real-world constraint is availability and cost, and ESP32-S3 is the paper's Tier 1 device (60% of the simulated mixture). It is the right **primary** device under that constraint, but the engineering cost and scope change are real:

| Criterion | Pi Zero 2 W | ESP32-S3 |
| :--- | :--- | :--- |
| Hardware cost / availability | Higher; availability can fluctuate | Lower, widely available; **preferred** |
| Runs current Python/PyTorch | Yes, with 512 MB memory risk | No |
| Needs C port before hardware evidence | No controller port; update profiler script | **Yes: controller + training + wire codec/ACK** |
| Time to first host-tested profiler | Hours after D3.1 | Days–weeks (host C + golden tests) |
| Directly matches deck F10 wording | **Yes** (deck names Pi Zero 2 W on Slides 4/8/9/10) | No — requires team sign-off and deck/paper device/scope change |
| Matches Tier 1 claim (60% of paper design) | No (Tier 2) | **Yes** |
| Model coverage in F10-equivalent profile | Could run all PyTorch models if memory/swap allows; verify | **EdgeMLP only (1 of 3 datasets)** unless CNN training is ported |
| Memory constraint | 512 MB total; PyTorch process risk (~545 MB x86 group RSS on legacy d=1000 profile—not a Pi measurement) | 512 KB SRAM + 8 MB PSRAM; model/optimizer state + workspace must be designed carefully; measure high-water |
| Dataset storage | microSD/Linux filesystem | UCI-HAR/WISDM shards fit; Edge-IIoT loader ~20k rows/client ≈3.7 MB float32 fits PSRAM with limited headroom; verify mounted data |

**Proposed policy:** ESP32-S3 is the primary physical-device proposal. If a Pi Zero 2 W is already available at zero cost, run the updated Python profiler too and report Pi results separately; it is useful cross-validation. Do not buy a Pi if none is available; instead obtain team sign-off to update the deck/paper F10 device and scope wording to ESP32-S3.

### 5.3 Walk-away rule

Do not order even one board until the team decisions in `TEAM_SIGNOFF.md` are recorded and the Python unification, host C controller/training core, and golden-vector parity tests pass. For **one-board profiling**, full TCP payload serializer/server parity is not required; it is required before the optional two-client transport phase. A board that cannot talk to a verified protocol should not be used to claim end-to-end results, and buying six boards to display them is never justified.

---

## 6. Engineering plan before physical realization

![Pre-hardware engineering gates](fig_esp_software_stack.png)

This is the core of the plan. Physical realization is the **last** step, not the first.

### 6.1 Gate 0 — Python unification (D3.1)

Files: `configs/base.yaml`, `src/heterocomp/config.py`, `src/heterocomp/fl/runner.py`, `src/heterocomp/compression/unified.py`, `src/heterocomp/compression/controller.py`, `src/heterocomp/compression/wire_bits.py`, `scripts/profile_sbc.py`, `tests/`.

Required changes (code/config changes need team sign-off; this document revision makes none):

1. **Single pipeline:** make `UnifiedRDController` the canonical `heterocomp` implementation. Remove or archive `JointCompressionController` after byte-parity verification on the same inputs; `runner.py` method `heterocomp` must use the same controller as the bake-off path.
2. **Single `Budget` object:** remove the double-reserve inconsistency (`compute_max_payload_bits` subtracts 448 reserved bits, while legacy `heterocomp`/some baselines compare total `wire_bits` including header/scale against that net budget; bake-off methods compare against gross `est_total_bits`). Define one ledger — either both budget and wire bits include fixed overhead, or both exclude it — and record it in `protocol_sha256`. (Audit M1.)
3. **Lock the menu:** set `compression.unified.sparse_bits: [1, 2, 4]` for the controller menu (dropping `sp_8b`). Note: `config.py:77-79` currently requires `compression.bit_set == [2, 4, 8]`; changing/removing the legacy `bit_set`/`sp_8b` path requires a `config.py` validator update plus test changes, and defaults at `unified.py:152,382` plus runner arm/bit counters still mention 8. Follow the distinct `compression.bit_set` contract unless the team approves changing it. Clarify how baseline methods retaining 8-bit code paths (e.g., `anycost_rate_map`) are treated. Do not port the old menu into C.
4. **Protocol preregistration:** implement Gaussian/log-normal CSI estimation error ($\sigma \in \{10\%, 20\%\}$) across backoff $\beta \in \{1.0, 0.90, 0.85\}$ for the 200-round horizon; current code supports only uniform error. Update `protocol_sha256` and re-anchor targets only as the deck pre-registers.
5. **Fix `profile_sbc.py`:** accept `--controller unified`, model/dataset options, warm-ups, at least 50 measured iterations, report median/p95, peak RSS, swap, torch thread count, and device identity. Never import the legacy controller. Label x86/Pi/ESP results separately.
6. **Drop unused Flower claims:** keep the native server path clear; only remove the `flwr` dependency when it is actually unused by code/scripts/tests (currently declared in `pyproject.toml`, `scripts/kaggle_setup.py`, and docs).
7. **Regression gate:** keep all tests passing, ruff clean, mypy clean; add tests for unified path, single budget parity, wire serializer/ACK protocol, bounds validation, Gaussian noise, and profiler output schema.

#### 6.1.1 Pre-registered Pilot v6 gate and conditional D3.2 (before freezing C)

Per the deck's Slide 9 order:

1. After D3.1 unification/menu/CSI fixes, run the pre-registered 200-round **Pilot v6** on the fixed seed protocol (Gaussian/log-normal CSI; no target chasing).
2. Evaluate the kill/reach gate. **Only if** UCI-HAR Track B still shows convolution-layer starvation under `sparse_bits: [1, 2, 4]` at 200 rounds, implement conditional **D3.2** per-tensor Top-$k$; otherwise skip D3.2.
3. Record the decision and freeze the final algorithm plus wire format only after this gate. If D3.2 is triggered, its metadata/format requirements must be included before golden vectors and the C wire serializer are frozen.
4. Resolve the FLOPs/config discrepancy in §1.4 before treating simulation evidence or Tier 1 feasibility results as final.

### 6.2 Compression engineering

#### 6.2.1 Freeze the Python source of truth first

After the D3.1/Pilot v6/D3.2 decision, freeze the exact semantics from `UnifiedRDController`: dense 1/2-bit and sparse `{1,2,4}` arms, ratio grid, `k_cap(b)` budget fallback, clipping/calibration percentile behavior, $\delta_{\min}=0.05$, staleness decay, accepted-vs-rejected EF updates, `no_update` reasons, and rejection/ACK rules. Generate golden vectors from that frozen source; the C port must implement exactly this frozen behavior, not an independently redesigned compressor.

#### 6.2.2 C core API and workspace design

Proposed portable C11 module (kept in repo, built on host x86 first, then cross-compiled with ESP-IDF):

- `wire_bits_*`: exact bit-count functions (header 384, scale 32, optional guard 32, Golomb-Rice or bitmask crossover, $k \cdot b$ value bits, extra 32 bits for 2-bit Dual-Init metadata where applicable).
- `heterocomp_controller_update(state, grad_delta, residual, d, budget_bits, params, output, workspace)`: returns arm, $k$, $b$, `wire_bits`, scale/metadata, quantized update, next residual, reason code; dense and sparse candidates must match the frozen menu.
- `heterocomp_encode_payload(...)` / `heterocomp_decode_payload(...)`: exact bounded binary packet including all scale/centroid fields, logical bit count, byte padding, and round/status/reason fields; Python decoder mirrors it.
- All hot-path buffers preallocated; no `malloc` inside a round.
- Float32 compute plan; integer32/uint32 for indices and bit counts; deterministic reduction order; compile with `-fno-fast-math -ffp-contract=off` (or equivalent).
- Index width: model dimensions are below 65,536 (max verified 24,534), so `uint16_t` indices are sufficient; this reduces workspace versus 32-bit indices.
- Workspace planning must include **model state** (weights, momentum, gradients, activations) as well as controller vectors; at $d=24{,}534$ one float32 vector is ~98 KB, and params+momentum+gradient alone are ~294 KB. PSRAM is mandatory for full training + controller on N8R8; measure actual high-water mark.

#### 6.2.3 Wire serializer gap to fix before the C port

The repo currently has only `golomb_rice_encode_indices` / `decode_indices` and bit-count functions; there is **no complete payload encoder/decoder** for the actual model update and no ACK protocol. In addition, the 2-bit Dual-Init arm uses two centroids (`c1`, `c2`) while `CompressionResult.scale_a` exposes only one scale value; current bit accounting reserves base 32 + extra 32 scale bits for that arm. Before freezing the format:

1. Add explicit fields for all reconstruction metadata (for example packed `c1`/`c2` for 2-bit Dual-Init, or a documented packed representation for both centroids).
2. Define the exact 384-bit header layout: version, message type (`UPDATE`/`NO_UPDATE`/`ACK`), round, client ID, sample count, arm, `k`, `b`, flags (index mode, guard), logical `wire_bits`, reserved bits.
3. Define value code mapping for $b=1$ (sign + scale), $b=2$ (two centroids with signs), $b=4$ (mid-tread integer codes with `clip_a`/reference behavior), and optional $\alpha$ guard; state which quantizers actually clip vs calibrate at 99.9 percentile.
4. Define the padding rule precisely: transmitted bytes = `ceil(wire_bits / 8)` with zero padding; `wire_bits` is the logical count and must not be required to equal `bytes × 8` (e.g., 385-bit `no_update`, 22,718-bit dense 1-bit).
5. Add bounds/validation for frame length, `d`, `k`, indices, finite metadata/guard values, reason codes, and round/client IDs; define server ACK/reject frames and client timeout behavior.
6. Implement Python `encode_payload` / `decode_payload` with round-trip tests: decoded codes reconstruct the dequantized vector; `wire_bits` matches exact bit accounting and padded byte length; malformed/oversize/duplicate-round frames are rejected safely.
7. Freeze the format with a version tag; C encoder and Python server decoder must share it. Include the version and protocol hash in logs.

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
   - controller-only profiling on real gradient/delta vectors at $d \in \{22{,}302, 24{,}534\}$ (proposed F10-equivalent controller evidence);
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

1. Update `scripts/profile_sbc.py` to use `UnifiedRDController` and the same models/datasets; run a lightweight single-client profile without Flower.
2. Run EdgeMLP first; then UCI-HAR/WISDM CNN if memory permits. Set `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, disable CUDA, avoid loading test/val splits, and log `psutil` peak RSS plus swap.
3. **Memory risk is real but measure it:** a local run of the legacy profiler on this x86 host reported ~545 MB RSS on re-run (535 MB earlier) with `--dim 1000 --iters 3` and no model/training. The Pi Zero 2 W has 512 MB total; that x86 number is not a Pi measurement, and the exact configuration must be reported. Test on the actual board and report OOM/swap honestly. If it cannot fit, that is itself a valid finding; do not silently switch hardware and present it as Pi.
4. Do not install or claim Flower for this profiler; the profile covers local training + controller, matching F10's actual wording. If no Pi is used, team sign-off is needed to change deck/paper wording.

### 6.4 Server and logging implementation

- Extend the existing `fl/server.py` aggregation logic with a small length-prefixed TCP server (stdlib `socket`/`struct` or minimal dependency). It receives bounded binary frames, decodes them with the frozen Python codec, validates `wire_bits`, bounds, and round/client state, returns explicit accept/reject ACKs, aggregates accepted updates with sample counts, and returns flat weights in the frozen layout.
- Log per-client and per-round JSONL with `sim_*` and `host_*` names separate. Include device identity, firmware Git commit, model layout hash, protocol hash, run seed/config hash. Log client uplink bytes and server downlink model bytes separately; document that current `bytes_to_target` is uplink-only.
- No changes to `configs/base.yaml` invariants without team sign-off; add ablation/test overrides only under `configs/ablations/`. Per team decision, the FLOPs values and the `bit_set`/protocol contract also require sign-off before editing.

---

## 7. Phased execution

| Phase | Work | Gate to next phase | Hardware spend |
| --: | :--- | :--- | :--- |
| **P0** | Team sign-off (esp. FLOPs/config, F10 scope, accounting); D3.1 unification: single pipeline + `Budget`, menu `[1,2,4]`, Gaussian CSI, config/validator awareness, fix `profile_sbc.py`, versioned serializer/ACK prototype, tests | All tests + ruff + mypy clean; unified x86 profiler runs; wire/ACK round-trip and bounds tests pass; FLOPs decision recorded | **$0** |
| **P0.5** | Pre-registered **Pilot v6** 200-round x86 gate; conditional **D3.2** per-tensor Top-k only if UCI-HAR Track B starvation persists | Pilot decision recorded; if D3.2 triggers, implement/validate it; freeze final algorithm + wire format after decision | **$0** |
| **P1** | Golden vectors + portable C core on x86 + x86 profiler | Bit-exact wire bits/arms/indices/reasons on golden vectors; host tests pass; x86 latency/heap logged; one-board profiling purchase now permitted (not full wire/server parity) | **$0** |
| **P2** | 5-seed simulation campaign (main paper evidence) per deck | Pre-registered protocol + FLOPs/budget decisions finalized; Pareto curves/CIs; no Test access until locked | **$0 compute on Kaggle/CPU** |
| **P3** | ESP-IDF firmware on **1× ESP32-S3**: controller profiler, then EdgeMLP training profile (1 of 3 datasets) | ≥3 repeats; p50/p95 controller/training ms + heap/PSRAM high-water + stack headroom; logs separate from `sim_*`; label partial coverage and no energy claim | **~US$10–25** |
| **P4 (optional)** | Two-client binary FL sanity with **2× ESP32-S3** + laptop server | Requires frozen full serializer/ACK/server parity and P3 board path; one round completes with correct decode/aggregation/ACK; observed Wi-Fi timing logged | **+~US$10–25** |
| **P5** | Finalize 8-page manuscript; team sign-off for deck/paper F10 device/scope wording and claims | Claims match evidence; acceptance gates in Section 9 pass; no unresolved FLOPs/config mismatch | **$0** |
| **Deferred** | 10-client heterogeneous set, Jetson, measured energy, SDR/real radio | Separate scope/funding and full C training port | Do not buy |

**Why this order:** the FLOPs/config sign-off and D3.1/Pilot v6/D3.2 gate determine whether the C port and simulation results are chasing a moving target. P1's host core and golden tests gate the cheap one-board profiling purchase; the full serializer/ACK/server is required only for the optional P4 transport sanity and must not block the single-board F10-equivalent profile. P2 is the paper's main evidence and must not depend on hardware availability.

---

## 8. Deferred heterogeneous 10-client target

![Deferred heterogeneous 10-client testbed](fig_hetero10_testbed.png)

The 10-client figure is retained only as a **future-work target**, not as a purchase list. It shows the deferred native-server target, with no Flower runtime, no mandatory power meters, and shaping (if ever needed) only on the gateway/laptop ingress side.

- **Mixture:** 6× ESP32-S3 (60%) + 3× Pi Zero 2 W (30%) + 1× Jetson Orin Nano 8 GB (10%), matching `configs/base.yaml`.
- **Why 10:** smallest integer set that exactly realizes 60/30/10; gives all three tiers.
- **What it would require:** a complete C training + wire/ACK client for ESP32-S3 (or a full C training port; **TFLite Micro is inference-only and is not a training substitute**), Pi/Jetson Python clients, a native server, per-tier storage/power/cooling, and a reason to claim heterogeneity that simulation cannot provide.
- **What it would still not prove:** convergence (use 35/100-client simulation), real NB-IoT/LTE-M/HaLow radio behavior, or statistical significance without seeds/repeats.
- **Cost indication:** roughly US$650–1,000 excluding the laptop/AP, before engineering time; exact prices vary. Not approved for the current resource envelope.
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
| Upload/downlink bytes | Log separately; `bytes_to_target` currently uses client uplink wire bytes only (`include_downlink: false`) | `host_tx_bytes_uplink`, `host_tx_bytes_downlink`; `sim_round_bytes` |
| Simulated transmit time / energy / miss | Link/energy/deadline model in runner | `sim_tx_time_s`, `sim_energy_j`, `sim_deadline_miss` |
| Accuracy / macro-F1 | Validation metric; Test only after lock | Server validation |
| `bytes_to_target` | Cumulative **uplink** client wire bytes until target reached (current accounting; downlink model broadcast excluded and logged separately) | Wire accounting |
| `not_reached` | Right-censored outcome at horizon | Evaluation |
| `no_update` rate | Fraction of client-rounds with no accepted update; reason histogram; ACK/reject counts | Client/server logs |
| Active set | Clients contributing accepted updates per round | Server log |

### 9.2 Seeds, repeats, censoring

- Simulation seeds: `[13, 29, 47, 71, 101]` from `configs/base.yaml`.
- Hardware profiling: at least **3 independent repeats** per configuration; report all repeats and median/p95, not one lucky run.
- If a target is not reached by the horizon, record `not_reached`; do not impute a round, drop the seed, or relabel.
- A `no_update` is a valid outcome and must be counted with its reason code. Rejected/malformed frames and missing ACKs are logged separately from modeled channel misses.
- Do not report `0.00%` simulated misses as robustness when a bounded CSI/noise construction makes zero misses tautological; test the Gaussian regime per D3.1.
- Keep configuration hashes (`protocol_sha256`, `run_config_sha256`) with every logged result.
- Resolve and record the FLOPs/config convention (§1.4) before the 5-seed campaign; do not mix old and new assumptions in one comparison.

### 9.3 Logging layout

```text
docs/network_arch/                    # committed diagrams + this document + TEAM_SIGNOFF.md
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
- Do not call EdgeMLP-only ESP profiling "F10-equivalent" across all three models unless the team explicitly accepts that scope; do not present uplink-only `bytes_to_target` as total network traffic without stating the downlink exclusion.

---

## 10. Risks and mitigations

| Risk | Why it matters | Mitigation |
| :--- | :--- | :--- |
| **Model FLOPs/config mismatch** | Config assumes 0.20 MFLOP/sample for CNNs vs measured 17.63/7.25 fwd+bwd; Tier 1 CNN clients become energy-infeasible; simulated evidence could be invalid | Team sign-off on FLOPs convention, update config/spec/protocol hash and rerun affected simulations/targets; do not treat Tier 1 numbers as final before resolution (`TEAM_SIGNOFF.md` #1) |
| **Deck/paper claims Pi Zero 2 W F10; plan uses ESP32-S3 + EdgeMLP only** | Reviewer/advisor sees device/scope mismatch; Pi appears on Slides 4, 8, 9, 10 and Slide 10 Decision #5/ownership | Borrow a Pi if available for separate Pi logs, or get team sign-off to update all deck/paper references to ESP32-S3 + explicit 1-of-3 model scope before submission |
| **C port consumes the schedule** | D3.1, Pilot v6, 5-seed campaign, and writing are higher-value paper work | Gate: host C core + golden tests before hardware; port EdgeMLP/controller first; CNN training optional |
| **Wire format incomplete / 2-bit metadata / ACK semantics missing** | Encoder in C and decoder in Python disagree; residual commits on dropped/rejected updates; malformed frames cause unsafe parsing | Implement and freeze bounded serializer/decoder, both centroid fields, padding rule, ACK/reject rules, validation bounds; round-trip/golden tests before firmware |
| **Floating-point/determinism parity drift** | Python uses float64 accumulations and first-wins tie-breaks; same algorithm may choose different arms on x86 vs ESP | Freeze reduction order, float semantics, tie-breaking, and tolerances before C; golden vectors include near-ties; compile with deterministic flags |
| **Gating order / moving target** | D3.2 can alter controller/wire format after C port if not sequenced; premature serializer gate delays cheap profiling | Follow D3.1 → Pilot v6 → conditional D3.2 → freeze wire/C → 5-seed; separate one-board profiling purchase from two-client serializer/server gate |
| **ESP memory/PSRAM bandwidth** | Naive workspace exceeds 512 KB SRAM; params+momentum+gradient ~294 KB at d=24,534 plus activations/controller scratch | In-place buffers, `uint16` indices, preallocated workspace, PSRAM placement, measure heap/PSRAM high-water and stack on board |
| **Pi Zero 2 W OOM/swap** | PyTorch process can exceed 512 MB (indicative ~545 MB x86 legacy d=1000 run; not Pi/training measurement) | If used, test on real Pi with RSS/swap logs; EdgeMLP first; report OOM honestly with exact command/config |
| **Edge-IIoT storage/workspace** | Loader shard is ~3.7 MB/client, not 34.7 MB; it fits 8 MB PSRAM only with limited headroom for training/controller state; exact counts depend on mounted data | Verify row count/features on mounted data offline; keep raw data/splits out of Git; budget PSRAM, measure high-water; microSD not required by shard size |
| **Dataset absence in repo** | No local raw data; physical experiments need prepared shards | Prepare local shards offline; never commit raw data/splits; document generation script |
| **Downlink accounting mismatch** | Server broadcasts full float32 model (~89–98 KB/round at d≈22–25k), much larger than compressed uplink; current `bytes_to_target` excludes it | State uplink-only accounting; log uplink and downlink separately; changing accounting needs team sign-off |
| **Noise/horizon target integrity** | Audit C3/C4/M5: targets moved after failures; bounded noise guarantees zero misses | Follow deck D3.1/Pilot v6 pre-registration; Gaussian/log-normal CSI; frozen protocol hash; 200-round horizon |
| **Measured energy over-scope** | INA219/PPK2 adds hardware and time with no current claim | Keep simulated TX energy only; add meters only for a new pre-registered claim |
| **TFLite Micro misuse** | TFLite Micro is inference-only; cannot demonstrate on-device training | Remove from training-path wording; use C training port; mention only as optional inference tooling if ever needed |

---

## 11. File map and reproducibility

```text
docs/network_arch/
  NETWORK_ARCHITECTURE.md
  TEAM_SIGNOFF.md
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

Run repository checks (baseline at `2dec8be`):

```bash
.venv/bin/python -m pytest -q          # 42 passed
.venv/bin/ruff check src tests scripts # clean
.venv/bin/mypy src                     # 31 files clean
```

**Status:** This corrected document, its figures, and `TEAM_SIGNOFF.md` are committed only under `docs/network_arch/` on branch `bi-network-architecture` (not pushed). No source, config, model, dataset, split, run, or checkpoint files are included. Code/config changes require team sign-off per `TEAM_SIGNOFF.md`.

---

## Appendix A — Models and memory

| Dataset | Model | Params | Verified via | Notes for C port |
| :--- | :--- | --: | :--- | :--- |
| UCI-HAR | `CNN1DTwoBlock`, 1 ch, 6 classes | 22,302 | `build_model("uci_har")` | Conv1d, GroupNorm, MaxPool, AdaptiveAvg/MaxPool, `ch_std`, `ch_peak`, `ch_mean` stats |
| WISDM-W | `CNN1DTwoBlock`, 8 ch, 18 classes, no mean stat | 24,534 | `build_model("wisdm")` | Same kernels + `ch_std`/`ch_peak`, larger channel count |
| Edge-IIoTset | `EdgeIIoTMLP` 46→128→64→15 | 15,247 | `build_model("edge_iiot")` | Linear+ReLU+CE; first C target; only 1 of 3 models unless CNN port added |

**Budget arithmetic (computed under current `base.yaml` assumptions + `budget.py`, `100kbps_tight`, reserved 448 bits; **not** valid under measured CNN FLOPs — see §1.4):**

| Tier | Deadline $T_{\max}$ | Access delay | Example $B_{\max}$ (payload bits, net path) | Approx payload bytes |
| :--- | --: | --: | --: | --: |
| Tier 1 ESP32-S3 | 1.5 s | 0.05 s | 144,552 | ~17.6 KiB |
| Tier 2 Pi Zero 2 W | 2.0 s | 0.05 s | 194,552 | ~23.7 KiB |
| Tier 3 gateway | 2.0 s | 0.05 s | 194,552 | ~23.7 KiB |

These are illustrative at the configured `100kbps_tight` rate and config FLOPs assumption. Current `compute_max_payload_bits` subtracts 448 reserved bits (net path), while bake-off methods use `est_total_bits` (gross path); legacy `heterocomp` compares total `wire_bits` against the net `b_max`, causing the audit's M1 double-reserve inconsistency. D3.1 must define one ledger before using these numbers in C or the paper. Rayleigh fading makes the actual per-round budget random; dense updates fit the example fixed-rate budget but are **not guaranteed** every round.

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

- `configs/base.yaml` — hardware tiers, tier mixture, deadlines, current compression menu (`bit_set: [2,4,8]`, `unified.sparse_bits: [1,2,4,8]`), FLOPs assumptions (see `TEAM_SIGNOFF.md` #1).
- `src/heterocomp/config.py` — spec validator; requires `bit_set == [2,4,8]`; relevant to D3.1 menu changes.
- `src/heterocomp/types.py` — `HardwareTier`, `SimMetrics`, `HostMetrics`, `NoUpdateReason`.
- `src/heterocomp/systems/hardware.py`, `budget.py` — compute-time and `B_max` equations; budget gross/net paths.
- `src/heterocomp/compression/unified.py` — `UnifiedRDController` (dense 1/2-bit + sparse arms), residual/quantizer behavior, float64 accumulation detail.
- `src/heterocomp/compression/quantizer.py` — 1-bit scaled sign, Dual-Init 2-bit Lloyd-Max, mid-tread 4/8-bit quantization/clipping.
- `src/heterocomp/compression/wire_bits.py` — logical bit counts (header 384, scale 32, extra 2-bit 32, guard 32), Golomb-Rice/bitmask index codec; full payload serializer missing.
- `src/heterocomp/fl/runner.py` — in-process PyTorch FL runner; local delta training, budget, deadline, EF/miss handling, uplink byte logging.
- `src/heterocomp/fl/server.py` — active-set aggregation `w − clip_scale·lr·agg`; transport/ACK missing.
- `src/heterocomp/fl/client.py` — telemetry stub (not a Flower runtime).
- `src/heterocomp/data/loaders.py` — Edge-IIoT 15-chunk scaled loader (10 train chunks ≈20k rows each).
- `src/heterocomp/models/cnn1d.py`, `mlp.py` — parameter counts and forward statistics.
- `scripts/profile_sbc.py` — profiler; currently legacy controller; update to `UnifiedRDController`; x86 d=1000 legacy RSS caveat.
- `docs/meeting_dec16/dec16_team_sync.md` — Dec 16 deck and decisions; Slides 4, 7–10 define gates and Pi wording/ownership.
- `docs/meeting_dec16/audit_brief/AUDIT.md` — independent audit findings (C1–C5, M1–M10).
- `experiments/BAKEOFF_V1_REPORT.md`, `experiments/BAKEOFF_V2_REPORT.md` — validation bake-off evidence.
- `docs/network_arch/TEAM_SIGNOFF.md` — decisions requiring team approval before code/config edits or hardware purchase.
